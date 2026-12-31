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


# ---------------------------------------------------------------------- engine
class Engine:
    """Trains one network.

    A step is captured once (``TinyJit``) and replayed, so all batches have to
    have one shape.

    Args:
        arch: Architecture of T1Prep.
        weights: Its weights, numpy arrays by name.
        loss: One of :data:`LOSSES`.
        device: A device of tinygrad (``"METAL"``, ``"CPU"``, ...); None for its
            default, which is the GPU where there is one.
    """

    def __init__(self, arch: str, weights: dict, loss: str, device: str = None):
        try:
            from tinygrad import Device, Tensor, TinyJit
        except ImportError as error:
            raise RuntimeError("the training needs tinygrad: pip install 't1sim[train]' (Python 3.11 or newer): "
                               f"{error}") from error
        from t1prep.nn.architectures import get_architecture
        from t1prep.nn.backends import get_backend

        forward, compute_loss, ops = get_architecture(arch).forward, LOSSES[loss], get_backend("tinygrad")
        self.device, self.steps = Device.canonicalize(device), 0
        self.weights = {k: self._tensor(v) for k, v in weights.items()}
        self.m = {k: self._tensor(np.zeros_like(v)) for k, v in weights.items()}
        self.v = {k: self._tensor(np.zeros_like(v)) for k, v in weights.items()}

        def step(x, y, lr, scale_m, scale_v):
            loss = compute_loss(forward(ops, self.weights, x), y)
            changed = []
            for (name, w), g in zip(self.weights.items(), loss.gradient(*self.weights.values())):
                m = BETA1 * self.m[name] + (1 - BETA1) * g
                v = BETA2 * self.v[name] + (1 - BETA2) * g * g
                # the scales correct the bias of the two moments
                new = w - lr * (m * scale_m) / ((v * scale_v).sqrt() + EPSILON)
                changed += [w.assign(new), self.m[name].assign(m), self.v[name].assign(v)]
            Tensor.realize(loss, *changed)
            return loss

        self._step = TinyJit(step)
        self._predict = TinyJit(lambda x: forward(ops, self.weights, x).realize())

    def _tensor(self, array):
        from tinygrad import Tensor

        return Tensor(np.ascontiguousarray(array, dtype=np.float32), device=self.device).contiguous().realize()

    def step(self, x: np.ndarray, y: np.ndarray, lr: float) -> float:
        """One update from the batch (N, C, X, Y, Z) *x* and its answers *y*; returns the loss before it."""
        self.steps += 1
        numbers = (lr, 1 / (1 - BETA1 ** self.steps), 1 / (1 - BETA2 ** self.steps))
        return float(self._step(self._tensor(x), self._tensor(y), *(self._tensor([n]) for n in numbers)).item())

    def predict(self, x: np.ndarray) -> np.ndarray:
        """The answers of the network."""
        return np.array(self._predict(self._tensor(x)).numpy())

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
