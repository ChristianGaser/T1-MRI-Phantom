"""The networks: T1Prep's own, with weights to start from.

An architecture is a function ``forward(ops, weights, x)`` in
``t1prep.nn.architectures``, written once for every backend.  T1Prep runs its
networks with it, and the training differentiates the same function.  So there is
no second definition of a network that could differ from the one in use, and
trained weights are files of T1Prep as they are.  All that is missing there is
where a training starts: the weights of a new network.
"""

from __future__ import annotations

import math

import numpy as np

#: What ``StepActivation`` of deepmriprep-train starts with.
_STEP_FACTOR, _STEP_MARGIN = 10.0, 0.2


def _weight(rng, shape, fan_in: int) -> np.ndarray:
    """Uniform within 1 / sqrt(fan_in), as torch starts convolutions."""
    return rng.uniform(-1, 1, shape).astype(np.float32) / np.float32(math.sqrt(fan_in))


def unet3d(rng, n_in: int = 1, n_out: int = 1, n_ch: int = 8, depth: int = 4) -> dict:
    """Weights of a new ``Unet3d``.

    Args:
        rng: ``numpy.random.Generator``.
        n_in: Channels of the input.
        n_out: Channels of the output: 1 for a label map, which gets the
            ``StepActivation``; more for the logits of classes.
        n_ch: Channels of the first layer; they double at every step down.
        depth: Steps down.
    """
    weights = {}

    def conv(name, channels_in, channels_out, kernel):
        fan_in = channels_in * kernel ** 3
        weights[f"{name}.weight"] = _weight(rng, (channels_out, channels_in, *(kernel,) * 3), fan_in)
        weights[f"{name}.bias"] = _weight(rng, (channels_out,), fan_in)

    def double(name, channels_in, channels_out):
        conv(f"{name}.double_conv.0", channels_in, channels_out, 3)
        conv(f"{name}.double_conv.3", channels_out, channels_out, 3)

    double("unet.inp", n_in, n_ch)
    for i in range(depth):
        double(f"unet.down{i}.conv", n_ch * 2 ** i, n_ch * 2 ** (i + 1))
    for i in range(depth):
        many, few = n_ch * 2 ** (depth - i), n_ch * 2 ** (depth - i - 1)
        # torch counts the fan of a transposed convolution on its output channels
        weights[f"unet.up{i}.up_conv.weight"] = _weight(rng, (many, few, 2, 2, 2), few * 8)
        weights[f"unet.up{i}.up_conv.bias"] = _weight(rng, (few,), few * 8)
        double(f"unet.up{i}.conv", many, few)
    conv("unet.out", n_ch, n_out, 1)
    if n_out == 1:
        weights["act.factor"] = np.array([_STEP_FACTOR], dtype=np.float32)
        weights["act.half_margin"] = np.array([_STEP_MARGIN], dtype=np.float32)
    return weights


def linknet3d(rng, n_in: int = 1, n_out: int = 2, n_ch: int = 16) -> dict:
    """Weights of a new ``LinkNet3d`` of deepbet; *n_ch* are the channels of its first stage."""
    weights = {}

    def conv(name, channels_out, channels_in, kernel, bias=False):
        weights[f"{name}.weight"] = _weight(rng, (channels_out, channels_in, *(kernel,) * 3), channels_in * kernel ** 3)
        if bias:
            weights[f"{name}.bias"] = _weight(rng, (channels_out,), channels_in * kernel ** 3)

    def transposed(name, channels_in, channels_out, kernel, bias=False):
        fan_in = channels_out * kernel ** 3
        weights[f"{name}.weight"] = _weight(rng, (channels_in, channels_out, *(kernel,) * 3), fan_in)
        if bias:
            weights[f"{name}.bias"] = _weight(rng, (channels_out,), fan_in)

    conv("init.0", n_ch, n_in, 7)
    widths = [n_ch, n_ch, 2 * n_ch, 4 * n_ch, 8 * n_ch]
    for i in range(4):
        before, after = widths[i], widths[i + 1]
        conv(f"down{i}.block1.double_conv.0", after, before, 3)
        conv(f"down{i}.block1.double_conv.3", after, after, 3)
        if after != before:
            conv(f"down{i}.block1.downsample.0", after, before, 1)
        conv(f"down{i}.block2.double_conv.0", after, after, 3)
        conv(f"down{i}.block2.double_conv.3", after, after, 3)
    for i in range(4):
        many, few = widths[4 - i], widths[3 - i]
        conv(f"up{i}.conv1.0", many // 4, many, 1)
        transposed(f"up{i}.tp_conv.0", many // 4, many // 4, 3)
        conv(f"up{i}.conv2.0", few, many // 4, 1)
    transposed("tp_conv1.0", n_ch, n_ch // 2, 3, bias=True)
    conv("conv.0", n_ch // 2, n_ch // 2, 3, bias=True)
    transposed("tp_conv2", n_ch // 2, n_out, 2, bias=True)
    return weights


_MAKERS = {"unet3d": unet3d, "linknet3d": linknet3d}


def new(arch: str, seed: int, **options) -> dict:
    """Weights of a new network of an architecture of T1Prep."""
    if arch not in _MAKERS:
        raise ValueError(f"no weights to start {arch!r} from; there are some for {', '.join(_MAKERS)}")
    return _MAKERS[arch](np.random.default_rng(seed), **options)


def with_inputs(weights: dict, n_in: int) -> dict:
    """The weights of a ``Unet3d`` for more channels of input: it ignores the new ones at first."""
    name = "unet.inp.double_conv.0.weight"
    if name not in weights or weights[name].shape[1] >= n_in:
        return weights
    first = weights[name]
    more = np.zeros((first.shape[0], n_in - first.shape[1], *first.shape[2:]), dtype=first.dtype)
    return {**weights, name: np.concatenate([first, more], axis=1)}


def read(path) -> tuple:
    """Architecture and weights of a network file of T1Prep."""
    from t1prep.nn.network import read_network

    architecture, weights = read_network(path)
    return architecture.name, weights
