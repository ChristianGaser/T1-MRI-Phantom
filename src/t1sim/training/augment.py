"""The augmentations, by name.

An augmentation is a function ``f(state, rng, **options)`` that changes a
:class:`~t1sim.training.generator.State` and returns what it drew, for the
record.  ``@register`` gives it a stage and default options, among them ``p``,
how often it is applied::

    @register("spikes", stage="acquisition", p=0.05, strength=(0.1, 1.0))
    def spikes(state, rng, strength):
        ...
        state.image = ...
        return {"strength": drawn}

From then on a configuration can name it, and nothing else has to know.
Within a stage the augmentations run in the order they are registered in.  A pair
``(low, high)`` in the options is a range a value is drawn from.

What an MR acquisition does comes from the modules of t1sim that do it for the
validation phantoms: the bias field and the noise from
:mod:`t1sim.artefacts`, movement and ringing from :mod:`t1sim.kspace`.  The
voxel size is made here (:func:`resolution`), for speed.
"""

from __future__ import annotations

import inspect
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import ndimage

from .. import artefacts
from . import contrast as contrasts
from .generator import STAGES, State, average_slices, resample_kspace, resample_linear

#: Volume in ml that libCAT gives every brain before the segmentation
#: networks, and the limits of the factor along an axis it does that with
#: (``CAT_BRAINNET_BRAIN_ML`` and ``_SCALE_MIN``, ``_SCALE_MAX`` of
#: CAT-Surface's ``CAT_BrainNet.h``).
NETWORK_BRAIN_ML, NETWORK_SCALE = 1813.0, (0.88, 1.05)


@dataclass(frozen=True)
class Augmentation:
    """A registered augmentation: its stage, its function and its default options."""

    stage: str
    function: Callable
    options: dict


AUGMENTATIONS: dict = {}


def register(name: str, stage: str, **options):
    """Decorator that adds an augmentation; *options* are its defaults, with ``p``."""
    if stage not in STAGES:
        raise ValueError(f"the stages are {', '.join(STAGES)}, not {stage!r}")

    def decorate(function):
        known = set(inspect.signature(function).parameters) - {"state", "rng"}
        if known != set(options) - {"p"} or "p" not in options:
            raise TypeError(f"{name}: the defaults have to be p and {', '.join(sorted(known))}")
        AUGMENTATIONS[name] = Augmentation(stage, function, options)
        return function

    return decorate


def number(name: str) -> int:
    """The number of the random stream of an augmentation: the same in every version that has it."""
    return zlib.crc32(name.encode())


def resolve(config: dict = None) -> dict:
    """The augmentations of a configuration.

    Args:
        config: Augmentation -> a dict of options that replace the defaults;
            None or False switches it off.  Augmentations that are not named
            keep their defaults.

    Returns:
        Stage -> list of ``(name, options)``, in the order they run in.
    """
    config = dict(config or {})
    unknown = set(config) - set(AUGMENTATIONS)
    if unknown:
        raise ValueError(f"unknown augmentation {', '.join(sorted(unknown))}; known: {', '.join(AUGMENTATIONS)}")
    steps = {stage: [] for stage in STAGES}
    for name, known in AUGMENTATIONS.items():
        given = config.get(name, {})
        if given is None or given is False:
            continue
        wrong = set(given) - set(known.options)
        if wrong:
            raise ValueError(f"{name} has no option {', '.join(sorted(wrong))}; it has {', '.join(known.options)}")
        options = {**known.options, **given}
        if not 0 <= options["p"] <= 1:
            raise ValueError(f"{name}: p is a probability, not {options['p']}")
        if options["p"] > 0:
            steps[known.stage].append((name, options))
    return steps


def merge(*configs) -> dict:
    """Configurations one over the other: the options of a later one replace those of an earlier one."""
    out = {}
    for config in configs:
        for name, options in (config or {}).items():
            out[name] = None if options is None or options is False else {**(out.get(name) or {}), **options}
    return out


def read(path) -> dict:
    """A configuration from a JSON file."""
    return json.loads(Path(path).read_text())


def _uniform(rng, limits) -> float:
    return float(rng.uniform(*limits))


def _log_uniform(rng, limits) -> float:
    return float(np.exp(rng.uniform(*np.log(limits))))


# --------------------------------------------------------------------- anatomy
@register("mirror", stage="anatomy", p=0.5)
def mirror(state: State, rng):
    """Left becomes right."""
    from .bank import Anatomy

    old = state.anatomy
    flip = np.diag([-1.0, 1.0, 1.0, 1.0])
    flip[0, 3] = old.shape[0] - 1
    # the template is mirrored with it, so that a place in it keeps its meaning
    across = np.diag([-1.0, 1.0, 1.0, 1.0])
    meta = {**old.meta, "to_template": (across @ np.asarray(old.meta["to_template"]) @ flip).tolist()}
    state.anatomy = Anatomy(old.tissues[:, ::-1], old.structures[::-1], old.scan[::-1], meta)


# -------------------------------------------------------------------- contrast
@register("contrast", stage="contrast", p=1.0,
          weights={"scan": 0.2, "t1w": 0.25, "t2w": 0.1, "flair": 0.1, "pd": 0.05, "random": 0.3})
def contrast(state: State, rng, weights):
    """The intensities of the tissues, the structures, the vessels and the head.

    Options:
        weights: Family of :data:`t1sim.training.contrast.FAMILIES` -> how
            often.
    """
    state.contrast = contrasts.sample(state.anatomy.meta, rng, weights, state.families)
    return {"family": state.contrast.family, "means": state.contrast.means}


# --------------------------------------------------------------------- texture
@register("texture", stage="texture", p=0.7, variation=(0.0, 0.06), scale_mm=(8.0, 30.0), grain=(0.0, 0.04))
def texture(state: State, rng, variation, scale_mm, grain):
    """What the three intensities of a rendered brain lack.

    A slow variation of the intensity within GM and within WM, each its own,
    as myelin and iron make it, and a fine grain that the voxel size blurs
    later, unlike the noise.

    Options:
        variation: Standard deviation of the slow variation, relative to the
            intensity of the brighter of the two tissues.
        scale_mm: Distance over which it changes.
        grain: Standard deviation of the grain, likewise.
    """
    sd, mm, fine = _uniform(rng, variation), _uniform(rng, scale_mm), _uniform(rng, grain)
    shape, reference = state.image.shape, state.contrast.reference
    names = state.anatomy.meta["tissues"]
    if sd > 0:
        coarse = np.maximum(4, np.ceil(np.array(shape) * state.voxel / mm)).astype(int)
        for tissue in ("GM", "WM"):
            slow = rng.normal(0, sd * reference / 255, tuple(coarse)).astype(np.float32)
            state.image += resample_linear(slow, shape) * state.anatomy.tissues[names.index(tissue)]
    if fine > 0:
        state.image += rng.standard_normal(shape, dtype=np.float32) * np.float32(fine * reference)
    np.maximum(state.image, 0, out=state.image)
    return {"variation": sd, "scale_mm": mm, "grain": fine}


# ----------------------------------------------------------------------- space
def _rotation(degrees) -> np.ndarray:
    x, y, z = np.deg2rad(degrees)
    about = [np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]]),
             np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]),
             np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])]
    return about[0] @ about[1] @ about[2]


@register("affine", stage="space", p=1.0, fit_size=False, size=0.04, stretch=0.03, rotate=3.0, shear=0.01,
          translate=3.0)
def affine(state: State, rng, fit_size, size, stretch, rotate, shear, translate):
    """Size and pose of the head.

    Options:
        fit_size: First give the brain the volume libCAT gives every brain
            before the segmentation networks (:data:`NETWORK_BRAIN_ML`).  The
            anatomies of the bank are registered with the whole head and are
            about 5% larger along every axis.
        size: Largest change of the size, as a fraction, the same along all
            axes: the error of that volume, which follows the brain mask.
        stretch: Likewise, for every axis on its own.
        rotate: Largest rotation about every axis in degrees.
        shear: Largest shear.
        translate: Largest shift along every axis in mm.
    """
    fit = 1.0
    if fit_size:
        fit = float(np.clip(np.cbrt(NETWORK_BRAIN_ML / state.anatomy.meta["brain_ml"]), *NETWORK_SCALE))
    zoom = fit * (1 + rng.uniform(-size, size)) * (1 + rng.uniform(-stretch, stretch, 3))
    degrees, shift = rng.uniform(-rotate, rotate, 3), rng.uniform(-translate, translate, 3)
    skew = np.eye(3)
    skew[0, 1], skew[0, 2], skew[1, 2] = rng.uniform(-shear, shear, 3)
    forward = np.eye(4)
    forward[:3, :3] = _rotation(degrees) @ skew @ np.diag(zoom)
    forward[:3, 3] = shift
    state.space.affine = np.linalg.inv(forward) @ state.space.affine
    return {"zoom": zoom.tolist(), "degrees": degrees.tolist(), "shift": shift.tolist()}


@register("deformation", stage="space", p=0.8, strength=(0.0, 3.0), spacing_mm=25.0)
def deformation(state: State, rng, strength, spacing_mm):
    """A smooth random deformation of the anatomy.

    A velocity is drawn for the points of a coarse lattice, interpolated by
    cubic splines and integrated, as SynthSeg does it.  The result has an
    inverse: nothing folds, no sulcus opens or closes.  It makes other shapes
    of the same brain, not another brain (``docs/training.md``).

    Options:
        strength: Standard deviation of the velocity in mm, a range.
        spacing_mm: Distance of the points it is drawn for.
    """
    from ..anatomy import _exponential

    sd = _uniform(rng, strength)
    shape, spacing = state.lattice()
    points = np.maximum(4, np.ceil((np.array(shape) - 1) * spacing / spacing_mm).astype(int) + 1)
    velocity = np.stack([
        ndimage.zoom(rng.normal(0, sd, tuple(points)), np.array(shape) / points, order=3, mode="nearest",
                     grid_mode=False) for _ in range(3)])
    per_point = spacing[:, None, None, None]
    state.displace(_exponential((velocity / per_point).astype(np.float32), steps=6) * per_point.astype(np.float32))
    return {"sd": sd}


@register("b0", stage="space", p=0.3, shift_mm=(0.0, 1.5), width_mm=(10.0, 20.0))
def b0(state: State, rng, shift_mm, width_mm):
    """The distortion by an inhomogeneous main field.

    Off resonance the signal is misplaced along the readout, by the frequency
    offset over the bandwidth of a voxel, and nowhere else, and it is
    compressed or thinned out by as much: the image is multiplied by the
    Jacobian determinant.  Next to the air of the sinuses and of the ear canals
    that is a millimetre or two in an MPRAGE.  The target moves with the image: it
    says what the distorted image shows.

    A model and not a measured field: a Gaussian at every such place.

    Options:
        shift_mm: Largest shift, a range.
        width_mm: Standard deviation of the Gaussians, a range.
    """
    largest, axis, sign = _uniform(rng, shift_mm), int(rng.integers(3)), rng.choice([-1.0, 1.0])
    points, (_, spacing) = state.lattice_points(), state.lattice()
    field = np.zeros(points.shape[1:])
    # template millimetres: above the sphenoid sinus, and the two petrous bones
    for place, weight in (((0, 25, -25), 1.0), ((48, -25, -30), 0.6), ((-48, -25, -30), 0.6)):
        width = _uniform(rng, width_mm)
        away = sum((points[a] - place[a]) ** 2 for a in range(3))
        field += weight * rng.uniform(0.5, 1) * np.exp(-away / (2 * width ** 2))
    shift = sign * largest * field / field.max() if field.max() > 1e-3 else field
    gain = np.clip(1 + np.gradient(shift, spacing[axis], axis=axis), 0.3, 3)
    displacement = np.zeros(points.shape, dtype=np.float32)
    displacement[axis] = shift
    state.displace(displacement, gain.astype(np.float32))
    return {"shift_mm": largest, "axis": axis}


# ------------------------------------------------------------------------ coil
@register("bias", stage="coil", p=0.9, percent=(0.0, 60.0), strength=(1, 4))
def bias(state: State, rng, percent, strength):
    """The bias field of :func:`t1sim.artefacts.simulated_bias_field`.

    Options:
        percent: Peak-to-peak amplitude, a range.
        strength: Local detail of the field, from 1 to 4, a range of whole
            numbers.
    """
    amplitude, detail = _uniform(rng, percent), int(rng.integers(strength[0], strength[1] + 1))
    state.image *= artefacts.simulated_bias_field(state.image.shape, state.voxel, amplitude, detail,
                                                  int(rng.integers(1, 2 ** 31)))
    return {"percent": amplitude, "strength": detail}


# ----------------------------------------------------------------- acquisition
@register("resolution", stage="acquisition", p=0.85, voxel_mm=(0.7, 1.5), slices=0.2, slice_mm=(2.0, 6.0),
          sinc=0.3, native=0.0)
def resolution(state: State, rng, voxel_mm, slices, slice_mm, sinc, native):
    """The voxel size of the acquisition.

    The spectrum of the image is cut at the Nyquist frequency of the new
    voxels along every axis that gets coarser.  With the probability *slices*
    the scan is a stack of thick slices along one axis, and a slice is the mean
    over its thickness.  Afterwards the image is brought back onto its grid,
    as a real scan is before a network sees it.

    Options:
        voxel_mm: Voxel size, a range; one value for all axes, give or take 15%.
        slices: How often the scan is made of thick slices.
        slice_mm: Their thickness, a range.
        sinc: How often the image comes back by filling its spectrum with
            zeros, as scanners do it, and not by linear interpolation.
        native: How often it does not come back at all (for the brain
            extraction, which takes any grid).
    """
    size = _uniform(rng, voxel_mm) * rng.uniform(0.85, 1.15, 3)
    axis = int(rng.integers(3)) if rng.random() < slices else None
    if axis is not None:
        size[axis] = _uniform(rng, slice_mm)
    shape = np.array(state.image.shape)
    new = [int(max(8, round(n))) if v > w * 1.02 else int(m)
           for n, m, v, w in zip(shape * state.voxel / size, shape, size, state.voxel)]
    if axis is not None and new[axis] < shape[axis]:
        state.image = average_slices(state.image, axis, new[axis])
    state.voxel = state.voxel * shape / np.array(new)
    state.image = np.maximum(resample_kspace(state.image, new), 0)
    chance = rng.random()
    state.back = "none" if chance < native else "sinc" if chance < native + (1 - native) * sinc else "linear"
    return {"voxel_mm": state.voxel.tolist(), "slices": axis, "back": state.back}


@register("kspace", stage="acquisition", p=1.0, motion=0.1, severity=(0.5, 2.5), ringing=0.15, strength=(0.5, 2.0),
          notch=0.3)
def kspace(state: State, rng, motion, severity, ringing, strength, notch):
    """Movement and ringing, of :mod:`t1sim.kspace`.

    One augmentation, because the two share one k-space.  The image stays on
    its target: the shift a movement leaves is estimated and removed there.

    Options:
        motion: How often the head moved.
        severity: How much, a range; 1, 2 and 3 are mild, moderate and
            severe.
        ringing: How often the image rings, beyond what its voxel size does.
        strength: How much, a range.
        notch: How often the ringing is the regular ripple of augmentation
            tools instead of a short acquisition matrix.
    """
    moves, rings = rng.random() < motion, rng.random() < ringing
    if not moves and not rings:
        return None
    from .. import kspace as k

    grid, ring = np.diag([*state.voxel, 1.0]), None
    if rings:
        kind = "notch" if rng.random() < notch else "gibbs"
        ring = k.resolve_ringing({"strength": _uniform(rng, strength), "type": kind, "pe": int(rng.integers(3))}, grid)
    if not moves:
        state.image = np.maximum(k.add_ringing(state.image, ring), 0)
        return {"ringing": ring}
    move = k.resolve_motion({"severity": _uniform(rng, severity), "pe": int(rng.integers(3))}, grid, state.image.shape)
    state.image, done = k.add_motion(state.image, move, grid, int(rng.integers(2 ** 31)), ringing=ring, quick=True)
    return {"motion": done["Severity"], "ringing": ring}


@register("noise", stage="acquisition", p=0.9, snr=(10.0, 100.0), gaussian=0.2)
def noise(state: State, rng, snr, gaussian):
    """Noise, white on the grid of the acquisition (:func:`t1sim.artefacts.add_noise`).

    Options:
        snr: Signal-to-noise ratio of the brighter one of GM and WM, a range;
            its logarithm is drawn uniformly.
        gaussian: How often the noise is Gaussian and not Rician, as it is
            after a combination of many coils with the phase kept.
    """
    ratio, rician = _log_uniform(rng, snr), bool(rng.random() >= gaussian)
    state.image = artefacts.add_noise(state.image, state.contrast.reference / ratio, rician=rician, seed=rng)
    return {"snr": ratio, "rician": rician}


# ----------------------------------------------------------------------- image
@register("strip", stage="image", p=0.0, error=0.7, width_mm=1.5, scale_mm=12.0)
def strip(state: State, rng, error, width_mm, scale_mm):
    """Skull-stripping, with the errors of a brain extraction.

    The networks for the segmentation never see a perfect mask.  Its surface
    is moved in and out here by a smooth random distance, so that some dura and
    skull stays, or some cortex goes.  What the mask takes away is 0 in the
    target as well, as libCAT sets it.

    Options:
        error: How often the mask has errors.
        width_mm: Standard deviation of the distance.
        scale_mm: Length over which it changes.
    """
    mask = state.brain
    wrong = rng.random() < error
    if wrong:
        # on half the grid: the mask blurred to a ramp, whose level sets are shifted surfaces
        shape = np.array(mask.shape)
        half = tuple(int(n) for n in np.maximum(shape // 2, 8))
        voxel = state.grid_voxel * shape / np.array(half)
        blur = 3.0                                        # mm; the ramp of a plane is its error function
        ramp = ndimage.gaussian_filter(resample_linear(mask.astype(np.float32), half), blur / voxel, truncate=3)
        points = np.maximum(4, np.ceil(np.array(half) * voxel / scale_mm)).astype(int)
        distance = resample_linear(rng.normal(0, width_mm, tuple(points)).astype(np.float32), half)
        # near the surface the ramp falls by 1 / (sqrt(2 pi) blur) per mm
        mask = resample_linear(ramp + distance / (np.sqrt(2 * np.pi) * blur), mask.shape) >= 0.5
    state.image = np.where(mask, state.image, 0).astype(np.float32)
    state.target = np.where(mask, state.target, 0).astype(np.float32)
    state.brain = mask
    return {"error": bool(wrong)}


@register("background", stage="image", p=0.0, stripped=0.05, clean_air=0.3)
def background(state: State, rng, stripped, clean_air):
    """An input whose background somebody has removed.

    Options:
        stripped: How often everything but the brain is 0: the scan was
            skull-stripped before.
        clean_air: How often the air is 0, as defacing and some scanners
            leave it.
    """
    chance = rng.random()
    if chance >= stripped + clean_air:
        return None
    outside = resample_linear(state.brain.astype(np.float32), state.image.shape) < 0.5
    if chance >= stripped:
        # what is darker than the tissue around it for a few voxels in every direction is air and not CSF or bone
        dark = ndimage.uniform_filter(state.image, 5) < 0.1 * state.contrast.reference
        outside &= dark
    state.image = np.where(outside, 0, state.image).astype(np.float32)
    return "stripped" if chance < stripped else "clean air"


@register("field_of_view", stage="image", p=0.0, cut_mm=60.0, margin_mm=5.0, pad=0.25)
def field_of_view(state: State, rng, cut_mm, margin_mm, pad):
    """Another field of view: less neck, less air, or a border of zeros.

    Options:
        cut_mm: Most that is cut off at every face.
        margin_mm: What stays around the brain at least.
        pad: How often zeros are added instead, up to a quarter of the size.
    """
    # The cut is one of the field of view, so image and target keep each its own number of voxels
    lows, highs = [], []
    pads = rng.random() < pad
    for axis, (n, voxel) in enumerate(zip(state.grid.shape, state.grid_voxel)):
        inside = np.flatnonzero(state.brain.any(tuple(a for a in range(3) if a != axis)))
        low = high = 0.0
        if pads:
            low, high = -rng.uniform(0, 0.25, 2)
        elif inside.size:
            low = min(rng.uniform(0, cut_mm / voxel), max(inside[0] - margin_mm / voxel, 0)) / n
            high = min(rng.uniform(0, cut_mm / voxel), max(n - 1 - inside[-1] - margin_mm / voxel, 0)) / n
        lows.append(low)
        highs.append(high)

    def cut(volume):
        # whole voxels of the image; the target follows by its fraction of the field of view
        for axis in range(3):
            n = volume.shape[axis - 3]
            low, high = int(round(lows[axis] * n)), int(round(highs[axis] * n))
            index = [slice(None)] * volume.ndim
            index[axis - 3] = slice(max(low, 0), n - max(high, 0))
            volume = volume[tuple(index)]
            width = [(0, 0)] * volume.ndim
            width[axis - 3] = (max(-low, 0), max(-high, 0))
            if any(width[axis - 3]):
                volume = np.pad(volume, width)
        return volume

    state.image, state.target, state.brain = cut(state.image), cut(state.target), cut(state.brain)
    return {"low": lows, "high": highs}
