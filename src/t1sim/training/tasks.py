"""The tasks: what every network of T1Prep sees and what it is to answer.

T1Prep and CAT-Surface run 21 networks, two of deepbet and 19 of deepmriprep.
There are four tasks, and ``coarse_half``, which is ``coarse`` at half the
resolution: an eighth of the work, to learn there what does not need more, and
no network of T1Prep.

============ ============================== ================ ===============================
Task         Networks                       Input            Answer
============ ============================== ================ ===============================
``box``      ``brain_extraction_bbox_model`` head, 128^3     where the brain is, roughly
``brain``    ``brain_extraction_model``     its box, 256^3   the brain mask
``coarse``   ``segmentation_model``         brain, 0.75 mm   the label map
``patches``  ``segmentation_patch_<i>_model`` 128^3 at 0.5 mm the label map, refined
============ ============================== ================ ===============================

A network answers what it was asked in the training, so an image has to be cut,
resized and scaled here exactly as it is when the network is used.  libCAT does
that (``Lib/CAT_BrainNet.c`` of CAT-Surface); the functions below are its steps in
numpy, and ``tests/test_training_tasks.py`` compares them with what libCAT hands
to a network.

The steps are those of deepbet and deepmriprep (https://github.com/wwu-mmll, MIT
License, Copyright (c) 2023, 2024 Medical Machine Learning Lab, University of
Muenster), as libCAT ported them.

Arrays are (x, y, z), towards right, anterior and superior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .._volume import linear_weights
from .generator import State, apply_along

BOX_SIZE, BRAIN_SIZE, PATCH = 128, 256, 128
#: The grid of the coarse network, over the 336 x 384 x 336 voxels of the anatomy.
COARSE = (224, 256, 224)

#: First voxel of every patch.  The last nine mirror the first nine and are seen
#: by the same networks, turned around.
PATCHES = ((27, 27, 0), (16, 16, 104), (34, 34, 174), (18, 124, 0), (15, 128, 104), (23, 128, 185), (20, 228, 0),
           (11, 245, 104), (43, 213, 165), (104, 14, 0), (104, 0, 104), (104, 19, 189), (104, 124, 0),
           (104, 126, 104), (104, 128, 200), (104, 242, 0), (104, 252, 104), (104, 231, 183), (181, 27, 0),
           (192, 16, 104), (174, 34, 174), (190, 124, 0), (193, 128, 104), (185, 128, 185), (188, 228, 0),
           (197, 245, 104), (165, 213, 165))
N_PATCH_MODELS = 18


# --------------------------------------------------------------- as libCAT does
def nearest_index(n_in: int, n_out: int) -> np.ndarray:
    """The voxel of *n_in* that every one of *n_out* voxels takes: ``nearest-exact`` of torch.

    Single precision is part of the definition.
    """
    scale = np.float32(n_in) / np.float32(n_out)
    index = np.floor((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * scale).astype(np.int64)
    return np.minimum(index, n_in - 1)


def take(volume: np.ndarray, index) -> np.ndarray:
    """The voxels of a volume at one list of indices per axis."""
    return volume[np.ix_(*index)]


def standardise(image: np.ndarray, low: float, high: float) -> np.ndarray:
    """deepbet's scaling: clipped to [low, high], standardised, and set to the statistics of ImageNet."""
    image = np.clip((image - low) / (high - low), 0, 1).astype(np.float32)
    sd = image.std(ddof=1, dtype=np.float64)
    if not sd > 0:
        raise ValueError("the image is constant")
    return (0.226 * ((image - image.mean(dtype=np.float64)) / sd) + 0.449).astype(np.float32)


def head_box(head: np.ndarray, shape) -> tuple:
    """The box of the brain on a grid of *shape*, from its mask at 128^3 voxels.

    Along every axis the range of the planes of which more than 2% are brain,
    10% wider on both sides.

    Returns:
        ``(start, size)`` in voxels of that grid.
    """
    start, size = [], []
    for axis, n in enumerate(shape):
        share = head.mean(axis=tuple(a for a in range(3) if a != axis), dtype=np.float64)
        planes = np.flatnonzero(share > 0.02)
        if not planes.size:
            raise ValueError("there is no brain in the mask")
        scale, first, last = np.float32(n) / np.float32(BOX_SIZE), planes[0], planes[-1] + 1
        centre = np.rint(scale * np.float32((last + first) / 2))
        width = np.rint(np.float32(1.2) * (scale * np.float32(last - first)))
        low = max(int(centre - width / 2), 0)
        start.append(low)
        size.append(min(int(centre + width / 2), n) - low)
    return start, size


def scale_intensity(image: np.ndarray) -> np.ndarray:
    """deepmriprep's scaling: the percentiles 0.5 and 99.5 of what is above 0 become 0 and 1, more is compressed."""
    inside = image[image > 0]
    if not inside.size:
        raise ValueError("the image is empty")
    low, high = np.quantile(inside, [0.005, 0.995])
    out = ((image - np.float32(low)) / np.float32(high - low)).astype(np.float32)
    bright = out > 1
    out[bright] = 1 + np.log10(out[bright])
    return out


def resize(volume: np.ndarray, shape) -> np.ndarray:
    """Trilinear resize with the corner voxels on each other."""
    for axis, (n, m) in enumerate(zip(volume.shape, shape)):
        if n != m:
            volume = apply_along(linear_weights(n, np.linspace(0, n - 1, m)), volume, axis)
    return volume


# ------------------------------------------------------------------ preparation
def _label_at(state: State, index) -> np.ndarray:
    """The brain mask at voxels of the image, which may have fewer voxels over the same field of view."""
    there = [np.minimum(((np.asarray(i) + 0.5) * m / n).astype(np.int64), m - 1)
             for i, n, m in zip(index, state.image.shape, state.target.shape[1:])]
    return (take(state.target[0], there) >= 0.5).astype(np.float32)


def prepare_box(state: State, rng) -> tuple:
    """Input and answer of the box network: the whole image at 128^3 voxels."""
    index = [nearest_index(n, BOX_SIZE) for n in state.image.shape]
    seen = take(state.image, index)
    low, high = np.quantile(seen, [0.005, 0.995])
    return standardise(seen, low, high)[None], _label_at(state, index)[None]


def prepare_brain(state: State, rng, miss: float = 0.04) -> tuple:
    """Input and answer of the brain network: the box of the brain at 256^3 voxels.

    Args:
        miss: Standard deviation of the error of every face of the box, as a
            fraction of its size.  Here the box is that of the true mask, in
            use it is that of the box network.
    """
    shape = state.image.shape
    index = [nearest_index(n, BOX_SIZE) for n in shape]
    low, high = np.quantile(take(state.image, index), [0.005, 0.995])
    start, size = head_box(_label_at(state, index), shape)
    index = []
    for first, width, n in zip(start, size, shape):
        error = rng.normal(0, miss * width, 2)
        lower = int(np.clip(round(first + error[0]), 0, n - 8))
        upper = int(np.clip(round(first + width + error[1]), lower + 8, n))
        index.append(lower + nearest_index(upper - lower, BRAIN_SIZE))
    return standardise(take(state.image, index), low, high)[None], _label_at(state, index)[None]


def prepare_segmentation(state: State, rng) -> tuple:
    """Input and answer of the segmentation networks, on the grid of the image."""
    return scale_intensity(state.image)[None], state.target


def prepare_tissues(state: State, rng) -> tuple:
    """The same for a network that answers with classes: the background, then the fraction of every tissue."""
    background = np.maximum(1 - state.target.sum(0, keepdims=True), 0)
    return scale_intensity(state.image)[None], np.concatenate([background, state.target])


def cut_patch(volume: np.ndarray, number: int) -> np.ndarray:
    """Patch *number* (0 to 26) of (C, X, Y, Z), turned around where its network sees it so."""
    x, y, z = PATCHES[number]
    patch = volume[:, x:x + PATCH, y:y + PATCH, z:z + PATCH]
    return patch[:, ::-1] if number >= N_PATCH_MODELS else patch


# ------------------------------------------------------------------------ tasks
@dataclass(frozen=True)
class Task:
    """A task.

    Attributes:
        name, networks: Its name and the networks T1Prep calls it by.
        kind: The kind of anatomy it needs (:data:`t1sim.training.bank.KINDS`).
        target: ``target`` of the :class:`~t1sim.training.generator.Generator`.
        shape: ``shape`` of the generator.
        network: Architecture and options of its weights
            (:mod:`t1sim.training.networks`).
        input_shape: Of one sample as the network sees it.
        loss: The loss (:mod:`t1sim.training.engine`).
        prepare: ``(state, rng) -> (x, y)``.
        steps: Length of a run by default, a starting point.
        config: Options of the augmentations, over their defaults.
        factor: Size of the voxels of the anatomy it is simulated from, in those of the bank
            (:meth:`t1sim.training.bank.Anatomy.reduced`).
    """

    name: str
    networks: tuple
    kind: str
    target: str
    shape: tuple | None
    network: dict
    input_shape: tuple
    loss: str
    prepare: Callable
    steps: int
    config: dict = field(default_factory=dict)
    factor: int = 1


#: A brain in template space, with the size libCAT gives it, stripped with errors.
_SEGMENTATION = {"affine": {"fit_size": True}, "strip": {"p": 1.0}}

#: A head as it comes: any pose, any field of view, any voxels.
_EXTRACTION = {
    "affine": {"size": 0.12, "stretch": 0.06, "rotate": 20.0, "shear": 0.02, "translate": 10.0},
    "deformation": {"strength": (0.0, 4.0)},
    "bias": {"percent": (0.0, 80.0)},
    "resolution": {"voxel_mm": (0.7, 2.0), "slices": 0.3, "native": 0.5},
    "noise": {"snr": (5.0, 100.0)},
    "background": {"p": 1.0},
    "field_of_view": {"p": 0.6},
}

TASKS = {task.name: task for task in (
    Task("box", ("brain_extraction_bbox_model",), "bet", "brain", None, {"arch": "linknet3d"},
         (1, BOX_SIZE, BOX_SIZE, BOX_SIZE), "brain", prepare_box, 20000, _EXTRACTION, factor=2),
    Task("brain", ("brain_extraction_model",), "bet", "brain", None, {"arch": "linknet3d"},
         (1, BRAIN_SIZE, BRAIN_SIZE, BRAIN_SIZE), "brain", prepare_brain, 20000, _EXTRACTION),
    Task("coarse_half", (), "seg", "label", None, {"arch": "unet3d", "n_in": 1},
         (1, *(n // 2 for n in COARSE)), "label", prepare_segmentation, 40000, _SEGMENTATION, factor=3),
    Task("coarse", ("segmentation_model",), "seg", "label", COARSE, {"arch": "unet3d", "n_in": 1},
         (1, *COARSE), "label", prepare_segmentation, 15000, _SEGMENTATION),
    # A step is a volume here, with several updates.  libCAT corrects the bias field between the coarse
    # network and the patches
    Task("patches", tuple(f"segmentation_patch_{i}_model" for i in range(N_PATCH_MODELS)), "seg", "label", None,
         {"arch": "unet3d", "n_in": 2}, (2, PATCH, PATCH, PATCH), "label", prepare_segmentation, 10000,
         {**_SEGMENTATION, "bias": {"percent": (0.0, 20.0)}}),
)}
