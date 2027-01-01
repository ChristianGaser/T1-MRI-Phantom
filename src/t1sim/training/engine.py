"""The engine: one step of the training, on tinygrad.

tinygrad differentiates the forward pass T1Prep runs
(``t1prep.nn.architectures``), with the losses and the optimiser of this file,
and compiles the step for the device: Metal on Apple silicon, CUDA or AMD on
Linux, or the CPU.

T1Prep found that torch computes wrong results on Apple GPUs, silently, while
another program uses the GPU, and that tinygrad's own Metal kernels stayed exact
under the same load (``t1prep/_device.py``).  A training runs for days on a
computer that somebody uses, so torch has no part in it.  ``tests/
test_training_engine.py`` uses it once, on the CPU, as an independent check of
the gradients.

Adam is written out here and not taken from ``tinygrad.nn.optim``, which changes
between releases.
"""

from __future__ import annotations

import numpy as np

BETA1, BETA2, EPSILON = 0.9, 0.999, 1e-8


# ---------------------------------------------------------------------- losses
def _soft_dice(p, y, axes):
    """1 - Dice of fractions, one value for each of the other axes."""
    return 1 - (2 * (p * y).sum(axes) + 1) / (p.sum(axes) + y.sum(axes) + 1)


def label_loss(p, y):
    """For a label map: the mean absolute error, the loss of deepmriprep-train."""
    return (p - y).abs().mean()


def brain_loss(p, y):
    """For deepbet's two probabilities: cross-entropy and Dice of the brain."""
    brain = p[:, 1:2].clip(1e-6, 1 - 1e-6)
    entropy = -(y * brain.log() + (1 - y) * (1 - brain).log()).mean()
    return entropy + _soft_dice(brain, y, (1, 2, 3, 4)).mean()


def tissue_loss(p, y):
    """For the logits of classes, the first of them the background: cross-entropy and Dice of the others."""
    log = p.log_softmax(1)
    return -(y * log).sum(1).mean() + _soft_dice(log.exp()[:, 1:], y[:, 1:], (2, 3, 4)).mean()


LOSSES = {"label": label_loss, "brain": brain_loss, "tissues": tissue_loss}


# ------------------------------------------------------------------ operations
def _convolution(apply, adjoint):
    """A convolution with a derivative of its own.

    tinygrad differentiates a convolution by taking its sum apart.  The result
    is right and slow: for the input of a 3 x 3 x 3 convolution it reads 64
    voxels where 27 are needed.  That derivative is the transposed convolution
    with the same weights, and the other way round, so it is given here.

    Args:
        apply: ``(x, w) -> y``.
        adjoint: ``(g, w, shape) -> dx``, the gradient of the input of *shape*
            from that of the output.

    Returns:
        ``(x, w) -> y`` for weights in single precision.  In half precision
        everything that is as large as the image is; the gradient of the
        weights, a sum over all its voxels, is single.
    """
    from tinygrad import Tensor
    from tinygrad.function import function

    def backward(gradient, call):
        g, x, w = Tensor(gradient).contiguous(), Tensor(call.src[1]), Tensor(call.src[2])
        single = w.detach()
        dw, = apply(x.detach(), single).gradient(single, gradient=g.cast(single.dtype))
        return adjoint(g, w.cast(x.dtype), x.shape).cast(x.dtype).uop, dw.uop

    return function(lambda x, w: apply(x, w.cast(x.dtype)), grad_fxn=backward)


def _instance_norm():
    """Instance norm with its derivative written down.

    ``dx = r (g - mean(g) - y mean(g y))`` for ``y = r (x - mean(x))``.  In single
    precision inside, and as precise as its input outside.
    """
    from tinygrad import Tensor
    from tinygrad.function import function

    def norm(x):
        x = x.float()
        away = x - x.mean((2, 3, 4), keepdim=True)
        scale = ((away * away).mean((2, 3, 4), keepdim=True) + 1e-5).rsqrt()
        return away * scale, scale

    def backward(gradient, call):
        g, x = Tensor(gradient).contiguous().float(), Tensor(call.src[1])
        y, scale = norm(x)
        both = (g * y).mean((2, 3, 4), keepdim=True)
        return ((g - g.mean((2, 3, 4), keepdim=True) - y * both) * scale).cast(x.dtype).uop,

    return function(lambda x: norm(x)[0].cast(x.dtype), grad_fxn=backward)


def _operations():
    """T1Prep's operations on tinygrad, as a training needs them: the same results, with faster derivatives.

    Results that are used more than once are stored (``contiguous``).  Left to
    itself, tinygrad computes some of them again wherever they are read, 27
    times for a convolution, or stores what the convolution sees, a copy of the
    volume for each of the 27 voxels of its kernel.
    """
    from t1prep.nn.backends.tinygrad_backend import TinygradBackend

    def with_bias(y, b):
        # in single precision, for the gradient of the bias is a sum over the image
        return y if b is None else (y.float() + b.reshape(1, -1, 1, 1, 1)).cast(y.dtype)

    class Operations(TinygradBackend):
        def conv(self, x, w, b=None, stride=1, padding=0):
            def adjoint(g, w, shape):
                over = tuple((n + 2 * padding - k) % stride for n, k in zip(shape[2:], w.shape[2:]))
                return g.conv_transpose2d(w, stride=stride, padding=padding, output_padding=over)

            apply = _convolution(lambda x, w: x.conv2d(w, stride=stride, padding=padding), adjoint)
            return with_bias(apply(x.contiguous(), w), b).contiguous()

        def conv_transpose(self, x, w, b=None, stride=1, padding=0, output_padding=0):
            apply = _convolution(
                lambda x, w: x.conv_transpose2d(w, stride=stride, padding=padding, output_padding=output_padding),
                lambda g, w, shape: g.conv2d(w, stride=stride, padding=padding))
            return with_bias(apply(x.contiguous(), w), b).contiguous()

        def instance_norm(self, x):
            return _instance_norm()(x)

        def softmax(self, x):
            return super().softmax(x.float())

    return Operations()


# ---------------------------------------------------------------------- engine
class Engine:
    """Trains one network.

    A step is captured once (``TinyJit``) and replayed, so all batches have to
    have one shape.

    **Half precision.**  The volumes inside the network are kept in 16 bits, the
    weights, their gradients, the norms and the loss in 32, as it is common for
    U-Nets.  The gradient of a mean over millions of voxels is too small for 16
    bits, so the loss is multiplied by their number before it is differentiated
    and the gradients are divided by it.  An update whose gradients are not
    finite is left out and counted (:attr:`skipped`).  :meth:`predict` is always
    in single precision, as T1Prep runs the networks.

    Args:
        arch: Architecture of T1Prep.
        weights: Its weights, numpy arrays by name.
        loss: One of :data:`LOSSES`.
        device: A device of tinygrad (``"METAL"``, ``"CPU"``, ...); None for its
            default, which is the GPU where there is one.
        half: Train in half precision.
        beam: Width of tinygrad's search for faster kernels; 0 for none.  The
            search can take hours and is kept on disk for the next time.
    """

    def __init__(self, arch: str, weights: dict, loss: str, device: str = None, half: bool = False, beam: int = 0):
        try:
            from tinygrad import Device, Tensor, TinyJit, dtypes
        except ImportError as error:
            raise RuntimeError("the training needs tinygrad: pip install 't1sim[train]' (Python 3.11 or newer): "
                               f"{error}") from error
        from t1prep.nn.architectures import get_architecture
        from t1prep.nn.backends.tinygrad_backend import TinygradBackend

        forward, compute_loss, ops = get_architecture(arch).forward, LOSSES[loss], _operations()
        assert Device.DEFAULT               # found now, for it must not be looked for inside of the functions above
        self.device, self.steps, self.skipped, self.beam = Device.canonicalize(device), 0, 0, beam
        self._calls = {"step": 0, "predict": 0}
        self.weights = {k: self._tensor(v) for k, v in weights.items()}
        self.m = {k: self._tensor(np.zeros_like(v)) for k, v in weights.items()}
        self.v = {k: self._tensor(np.zeros_like(v)) for k, v in weights.items()}

        def step(x, y, lr, scale_m, scale_v):
            answer = forward(ops, self.weights, x.cast(dtypes.half) if half else x).float()
            loss, scale = compute_loss(answer, y), float(y.numel()) if half else 1.0
            gradients = [g / scale for g in (loss * scale).gradient(*self.weights.values())]
            total = sum(g.abs().sum() for g in gradients)
            finite = total < 1e30            # false for inf and for nan; tinygrad simplifies total - total to 0
            changed = []
            for (name, w), g in zip(self.weights.items(), gradients):
                m = BETA1 * self.m[name] + (1 - BETA1) * g
                v = BETA2 * self.v[name] + (1 - BETA2) * g * g
                # the scales correct the bias of the two moments
                new = w - lr * (m * scale_m) / ((v * scale_v).sqrt() + EPSILON)
                changed += [old.assign(finite.where(value, old)) for old, value in
                            ((w, new), (self.m[name], m), (self.v[name], v))]
            out = loss.reshape(1).cat(finite.cast(loss.dtype).reshape(1))
            Tensor.realize(out, *changed)
            return out

        self._step = TinyJit(step)
        # without gradients T1Prep's own operations are as good, and need less memory
        self._predict = TinyJit(lambda x: forward(TinygradBackend(), self.weights, x).realize())

    def _tensor(self, array):
        from tinygrad import Tensor

        return Tensor(np.ascontiguousarray(array, dtype=np.float32), device=self.device).contiguous().realize()

    def step(self, x: np.ndarray, y: np.ndarray, lr: float) -> float:
        """One update from the batch (N, C, X, Y, Z) *x* and its answers *y*; returns the loss before it.

        An update without finite gradients changes nothing and counts as
        :attr:`skipped`.
        """
        self.steps += 1
        numbers = (lr, 1 / (1 - BETA1 ** self.steps), 1 / (1 - BETA2 ** self.steps))
        from tinygrad.helpers import Context

        with Context(BEAM=self.beam):
            out = self._step(self._tensor(x), self._tensor(y), *(self._tensor([n]) for n in numbers))
        loss, finite = out.numpy().tolist()
        self._tidy("step")
        if not finite:
            self.steps -= 1
            self.skipped += 1
        return loss

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The answers of the network."""
        answer = np.array(self._predict(self._tensor(x)).numpy())
        self._tidy("predict")
        return answer

    def _tidy(self, what: str) -> None:
        """Give back what the first two calls leave: tinygrad runs once, captures the graph, and only then replays it.

        Each of the two has intermediate results of another size, and tinygrad
        keeps freed memory for a request of the same size, which never comes.
        """
        from tinygrad import Device

        self._calls[what] += 1
        if self._calls[what] <= 2 and hasattr(Device[self.device].allocator, "free_cache"):
            Device[self.device].allocator.free_cache()

    def memory(self) -> float:
        """GB in use on the device, by this and all other engines."""
        from tinygrad.helpers import GlobalCounters

        return GlobalCounters.mem_used_per_device[self.device] / 2 ** 30

    def state(self) -> dict:
        """Everything a continued training needs: ``weights/<name>``, ``m/<name>``, ``v/<name>`` and ``steps``."""
        return {**{f"{group}/{name}": np.array(value.numpy()) for group in ("weights", "m", "v")
                   for name, value in getattr(self, group).items()}, "steps": np.array([self.steps], dtype=np.int64)}

    def load(self, state: dict) -> None:
        """Go back to a :meth:`state`."""
        for group in ("weights", "m", "v"):
            for name, tensor in getattr(self, group).items():
                # in place: the captured step reads these very buffers
                tensor.assign(self._tensor(state[f"{group}/{name}"])).realize()
        self.steps = int(state["steps"][0])
