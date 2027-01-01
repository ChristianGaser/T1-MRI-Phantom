"""The generator: an anatomy and a seed become a training image and its target.

It follows a scan from the head to the network::

    anatomy   ->  contrast  ->  texture  ->  space  ->  coil  ->  acquisition  ->  image
    (what is     (how bright    (within      (where     (bias     (voxel size,      (field of view,
     there)       it is)         a tissue)    it is)     field)    k-space, noise)   skull-stripping)

Every step is a *stage*, and every augmentation belongs to one.  The
augmentations live in :mod:`t1sim.training.augment` and are listed by name in a
configuration, a plain dict; the generator only does what lies between the
stages: it renders the image, moves image and target, and brings the image
back from the grid of the acquisition.

**The target stays exact.**  Image and target are rendered from the same
fractions on the grid of the anatomy, and one linear interpolation moves both.
The rendering is linear in the fractions, so the moved image is the image of
the moved fractions: whatever the deformation, a voxel of two tissues is still
the mixture the target says.  All movements are composed first and the volumes
are read once, because every interpolation widens the partial volume.

**A sample follows from its seed alone**, so a run can be stopped and continued,
and a validation sees the same images every time.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import fft as sp_fft

from .. import artefacts
from . import contrast as contrasts
from .bank import Anatomy
from .contrast import OUTSIDE, VESSELS

#: The stages in the order of a scan.
STAGES = ("anatomy", "contrast", "texture", "space", "coil", "acquisition", "image")

#: Planes that are moved at a time: bounds the memory of the coordinates.
_SLAB = 24

#: Distance in mm of the points a deformation is given at.
CONTROL_MM = 4.0


@dataclass
class Grid:
    """The grid an image is made on, inside that of the anatomy.

    Attributes:
        shape: Its size.
        step: Its voxels in voxels of the anatomy; voxel 0 lies on voxel 0.
    """

    shape: tuple
    step: np.ndarray

    @classmethod
    def like(cls, anatomy_shape, shape=None) -> "Grid":
        """A grid of *shape* whose corner voxels are those of the anatomy, as libCAT resizes; None: its own."""
        shape = tuple(anatomy_shape if shape is None else shape)
        return cls(shape, (np.array(anatomy_shape) - 1.0) / (np.array(shape) - 1.0))


@dataclass
class Space:
    """Where the anatomy lies in the image: an affine map and a displacement.

    Both are backward maps in millimetres of the anatomy: they say for a point
    of the image which point of the anatomy is seen there.

    Attributes:
        affine: (4, 4), about the centre of the brain.
        displacement: (3, x, y, z) on a coarse lattice over the image, whose
            corners are those of the image; or None.
        gain: (x, y, z) on that lattice, a factor for the image alone; or
            None.
    """

    affine: np.ndarray = field(default_factory=lambda: np.eye(4))
    displacement: np.ndarray | None = None
    gain: np.ndarray | None = None


@dataclass
class State:
    """A sample on its way: what the augmentations read and change.

    Attributes:
        anatomy: The :class:`~t1sim.training.bank.Anatomy`.
        grid: The :class:`Grid` of the image.
        families: The families its contrast is drawn from.
        contrast: The :class:`~t1sim.training.contrast.Contrast`, from the
            stage of the same name on.
        space: The :class:`Space`.
        image: (X, Y, Z) float32: on the grid of the anatomy at the stage
            ``texture``, on that of the acquisition at ``acquisition``, else on
            :attr:`grid`.
        voxel: Voxel size of :attr:`image` in mm.
        target: (C, X, Y, Z) float32 on :attr:`grid`, from ``coil`` on: the
            label map, or the fractions of every tissue.
        brain: (X, Y, Z) bool on :attr:`grid`, from ``coil`` on.
        back: How the image returns from the grid of the acquisition:
            ``"linear"``, ``"sinc"`` or ``"none"``.
        record: What was drawn, by augmentation.
    """

    anatomy: Anatomy
    grid: Grid
    families: dict = field(default_factory=lambda: contrasts.FAMILIES)
    contrast: contrasts.Contrast | None = None
    space: Space = field(default_factory=Space)
    image: np.ndarray | None = None
    voxel: np.ndarray | None = None
    target: np.ndarray | None = None
    brain: np.ndarray | None = None
    back: str = "linear"
    record: dict = field(default_factory=dict)

    @property
    def grid_voxel(self) -> np.ndarray:
        """Voxel size of :attr:`grid` in mm."""
        return self.grid.step * np.asarray(self.anatomy.meta["voxel"])

    def lattice(self, mm: float = CONTROL_MM) -> tuple:
        """The coarse lattice of a :class:`Space` over the image.

        Returns:
            ``(shape, spacing)``: its size and the distance of its points in
            mm along every axis; its corners are those of the image.
        """
        extent = (np.array(self.grid.shape) - 1) * self.grid_voxel
        shape = np.maximum(4, np.ceil(extent / mm).astype(int) + 1)
        return tuple(int(n) for n in shape), extent / (shape - 1)

    def lattice_points(self, mm: float = CONTROL_MM) -> np.ndarray:
        """(3, x, y, z) positions of that lattice in millimetres of the template."""
        shape, _ = self.lattice(mm)
        axes = [np.linspace(0, (n - 1) * s, m) for n, s, m in zip(self.grid.shape, self.grid.step, shape)]
        voxels = np.stack(np.meshgrid(*axes, indexing="ij"))
        mat = np.asarray(self.anatomy.meta["to_template"])
        return np.einsum("ij,jxyz->ixyz", mat[:3, :3], voxels) + mat[:3, 3][:, None, None, None]

    def displace(self, displacement: np.ndarray, gain: np.ndarray = None) -> None:
        """Add a displacement in mm on :meth:`lattice`, and a gain to those there are."""
        space = self.space
        space.displacement = displacement if space.displacement is None else space.displacement + displacement
        if gain is not None:
            space.gain = gain if space.gain is None else space.gain * gain


# ------------------------------------------------------------------- rendering
def render(anatomy: Anatomy, contrast: contrasts.Contrast) -> np.ndarray:
    """The image of an anatomy in a contrast, (X, Y, Z) float32 on the grid of the anatomy."""
    structures = anatomy.structures
    byte = np.arange(256, dtype=np.float32) / 255
    # the tissues at their plain intensity: a look-up per tissue
    image = np.take(contrast.outside, anatomy.scan)
    image[structures != OUTSIDE] = 0
    for t, fractions in enumerate(anatomy.tissues):
        image += np.take(byte * contrast.table[0, t], fractions)
    # the structures, which are small: what they differ by
    offset = contrast.table - contrast.table[0]
    odd = np.flatnonzero(np.abs(offset).max(1) > 0)
    if odd.size:
        where = np.isin(structures, odd.astype(np.uint8))
        rows = offset[structures[where]]
        image[where] += sum(rows[:, t] * byte[anatomy.tissues[t][where]] for t in range(len(anatomy.tissues)))
    where = structures == VESSELS
    image[where] = contrast.vessels[anatomy.scan[where]]
    return image


def target_volumes(anatomy: Anatomy, kind: str, names: list = None) -> np.ndarray:
    """What the target is read from: (C, X, Y, Z) float32 on the grid of the anatomy.

    Args:
        kind: ``"label"``: the label map; ``"tissues"``: the fraction of every
            tissue; ``"brain"``: the brain mask.
        names: For ``"tissues"``: which, in this order; None for all.  One that
            is not named counts for the tissue that has its label.
    """
    byte = np.arange(256, dtype=np.float32) / 255
    if kind == "label":
        return sum(np.take(byte * np.float32(value), fractions)
                   for value, fractions in zip(anatomy.meta["labels"], anatomy.tissues))[None]
    if kind == "tissues":
        known, labels = list(anatomy.meta["tissues"]), list(anatomy.meta["labels"])
        names = known if names is None else names
        out = [np.take(byte, anatomy.tissues[known.index(name)]) for name in names]
        for name, label, fractions in zip(known, labels, anatomy.tissues):
            if name not in names:
                out[next(i for i, n in enumerate(names) if labels[known.index(n)] == label)] += np.take(byte, fractions)
        return np.stack(out)
    if kind == "brain":
        return anatomy.brain[None].astype(np.float32)
    raise ValueError(f"a target is 'label', 'tissues' or 'brain', not {kind!r}")


def brain_centre(anatomy: Anatomy) -> np.ndarray:
    """The centre of the brain in voxels."""
    brain = anatomy.structures[::4, ::4, ::4] != OUTSIDE
    if not brain.any():
        raise ValueError(f"{anatomy.meta.get('name', 'the anatomy')} holds no brain")
    return np.array([4 * float(i.mean()) for i in np.nonzero(brain)])


def _inverse_map(state: State) -> np.ndarray:
    """(4, 4): from the voxels of the image to those of the anatomy, without the displacement."""
    voxel = np.asarray(state.anatomy.meta["voxel"])
    to_mm = np.diag([*voxel, 1.0])
    to_mm[:3, 3] = -voxel * brain_centre(state.anatomy)
    return np.linalg.inv(to_mm) @ state.space.affine @ to_mm @ np.diag([*state.grid.step, 1.0])


def move(state: State, volumes: np.ndarray) -> tuple:
    """Read volumes of the anatomy where the image looks: one linear interpolation.

    Args:
        state: Its :attr:`~State.space` and :attr:`~State.grid` are used.
        volumes: (C, X, Y, Z) float32 on the grid of the anatomy.

    Returns:
        ``(moved, gain)``: (C, x, y, z) float32 on the grid of the image, 0
        where it looks beyond the anatomy, and the gain of the space on it or
        None.
    """
    space, shape = state.space, state.grid.shape
    mat = _inverse_map(state).astype(np.float32)
    lattice = gain = None
    if space.displacement is not None:
        # The displacement is one of the point in the image; the affine map comes after it
        per_voxel = np.asarray(state.anatomy.meta["voxel"])[:, None]
        lattice = np.einsum("ij,jxyz->ixyz", space.affine[:3, :3] / per_voxel, space.displacement)
        if space.gain is not None:
            lattice = np.concatenate([lattice, space.gain[None]])
            gain = np.empty(shape, dtype=np.float32)
        lattice = lattice.astype(np.float32)
        weights = [artefacts._linear_weights(m, np.linspace(0, m - 1, n)) for m, n in zip(lattice.shape[1:], shape)]
    out = np.empty((volumes.shape[0], *shape), dtype=np.float32)
    x, y, z = (np.arange(n, dtype=np.float32) for n in shape)
    for start in range(0, shape[0], _SLAB):
        slab = slice(start, min(start + _SLAB, shape[0]))
        coords = np.empty((3, slab.stop - start, *shape[1:]), dtype=np.float32)
        for k in range(3):
            coords[k] = ((mat[k, 0] * x[slab] + mat[k, 3])[:, None, None] + (mat[k, 1] * y)[None, :, None]
                         + (mat[k, 2] * z)[None, None, :])
        if lattice is not None:
            here = lattice
            for axis, matrix in enumerate((weights[0][slab], weights[1], weights[2])):
                here = apply_along(matrix, here, axis + 1)
            coords += here[:3]
            if gain is not None:
                gain[slab] = here[3]
        out[:, slab] = interpolate(volumes, coords)
    return out, gain


def interpolate(volumes: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Read (C, X, Y, Z) volumes at (3, x, y, z) places in voxels, linearly; 0 lies around them.

    torch takes a third of the time of scipy, which does the same without it.
    """
    try:
        import torch
    except ImportError:
        from scipy import ndimage

        return np.stack([ndimage.map_coordinates(volume, coords, order=1, mode="grid-constant", cval=0.0)
                         for volume in volumes])
    last = np.asarray(volumes.shape[1:], dtype=np.float32)[:, None, None, None] - 1
    places = np.stack((2 * coords / last - 1)[::-1], axis=-1)               # from -1 to 1, and z first
    return torch.nn.functional.grid_sample(torch.from_numpy(volumes)[None], torch.from_numpy(places)[None],
                                           mode="bilinear", padding_mode="zeros", align_corners=True)[0].numpy()


# ------------------------------------------------------------------ resampling
def resample_kspace(image: np.ndarray, shape) -> np.ndarray:
    """An image with another number of voxels over the same field of view, by its spectrum.

    Fewer voxels cut the spectrum at their Nyquist frequency, which is what a
    smaller acquisition matrix does, Gibbs ringing included; more voxels fill it
    with zeros, the interpolation of a scanner.  The cosine transform takes the
    image as continued by its mirror image, so what touches one end of the field
    of view, the neck, does not ring into the other.
    """
    out = np.asarray(image, dtype=np.float32)
    for axis, (n, m) in enumerate(zip(image.shape, shape)):
        if n == m:
            continue
        spectrum = sp_fft.dct(out, axis=axis, norm="ortho")
        if m < n:
            spectrum = spectrum[tuple(slice(m) if a == axis else slice(None) for a in range(3))]
        out = sp_fft.idct(spectrum, n=m, axis=axis, norm="ortho") * np.float32(np.sqrt(m / n))
    return out


def apply_along(matrix: np.ndarray, image: np.ndarray, axis: int) -> np.ndarray:
    """A matrix (new voxels x old voxels) applied along one axis of an image."""
    return np.moveaxis(np.tensordot(matrix.astype(np.float32), image, axes=(1, axis)), 0, axis)


def average_slices(image: np.ndarray, axis: int, slices: int) -> np.ndarray:
    """Thick slices along an axis: every one the mean over its thickness."""
    n = image.shape[axis]
    low = np.arange(slices)[:, None] * n / slices
    fine = np.arange(n)[None]
    share = np.clip(np.minimum(low + n / slices, fine + 1) - np.maximum(low, fine), 0, None) * slices / n
    return apply_along(share, image, axis)


def resample_linear(image: np.ndarray, shape) -> np.ndarray:
    """An image with another number of voxels over the same field of view, by linear interpolation."""
    out = np.asarray(image, dtype=np.float32)
    for axis, (n, m) in enumerate(zip(image.shape, shape)):
        if n != m:
            out = apply_along(artefacts._linear_weights(n, (np.arange(m) + 0.5) * n / m - 0.5), out, axis)
    return out


# ------------------------------------------------------------------- generator
class Generator:
    """Makes the samples of a task.

    Args:
        config: Augmentation -> its options; what is missing keeps the default
            of :mod:`t1sim.training.augment`, and None switches an augmentation
            off.  ``p`` is the probability of an augmentation.
        shape: Size of the images, over the field of view of the anatomy; None
            for the grid of the anatomy.
        target: What the network learns: ``"label"``, ``"tissues"`` or
            ``"brain"``.
        tissues: Tissues besides those of the bank, for an augmentation of the
            stage ``anatomy`` to fill: name -> ``{"label": value in the label
            map, "ranges": {family: (low, high)}}``, see
            :func:`t1sim.training.contrast.add_tissue`.  Every anatomy gets
            them, empty at first, so all samples have the same tissues.
    """

    def __init__(self, config: dict, shape=None, target: str = "label", tissues: dict = None):
        from . import augment

        self.steps = augment.resolve(config)
        self.shape, self.target, self.tissues = shape, target, dict(tissues or {})
        self.families = contrasts.FAMILIES
        for name, about in self.tissues.items():
            self.families = contrasts.add_tissue(self.families, name, about["ranges"])

    def names(self, meta: dict) -> list:
        """The tissues of the samples from an anatomy with this ``meta``, in the order of the target.

        The hyperintensities of a bank are white matter here, unless the
        settings ask for them: not every anatomy has some, and all samples
        need the same classes.  So the tissues of the settings come last, in
        the order of the settings, whether the bank has them or not.
        """
        labels = meta["labels"]
        own = [name for i, name in enumerate(meta["tissues"])
               if name not in self.tissues and labels[i] not in labels[:i]]

        return [*own, *self.tissues]

    def __call__(self, anatomy: Anatomy, seed) -> State:
        """One sample.

        Args:
            anatomy: The anatomy; it is not changed.
            seed: An integer, or a sequence of integers.

        Returns:
            The :class:`State` after the last stage: ``image`` and ``target``
            before the scaling the network expects
            (:mod:`t1sim.training.tasks`).
        """
        # every augmentation has a stream of its own: one that is switched on or off leaves the others as they were
        root = [int(s) for s in np.atleast_1d(seed)]
        for name, about in self.tissues.items():
            if name not in anatomy.meta["tissues"]:
                anatomy = anatomy.with_tissue(name, about["label"], 0.0)
        if self.tissues:                            # their labels count, also for a tissue the bank has already
            labels = [float(self.tissues[name]["label"]) if name in self.tissues else label
                      for name, label in zip(anatomy.meta["tissues"], anatomy.meta["labels"])]
            anatomy = replace(anatomy, meta={**anatomy.meta, "labels": labels})
        state = State(anatomy, Grid.like(anatomy.shape, self.shape), self.families)
        self._run("anatomy", state, root)
        self._run("contrast", state, root)
        if state.contrast is None:
            raise ValueError("the configuration has no contrast")

        state.image, state.voxel = render(state.anatomy, state.contrast), np.asarray(state.anatomy.meta["voxel"])
        self._run("texture", state, root)
        self._run("space", state, root)
        volumes = [target_volumes(state.anatomy, self.target, self.names(state.anatomy.meta)),
                   target_volumes(state.anatomy, "brain")]
        moved, gain = move(state, np.concatenate([state.image[None], *volumes]))
        state.image, state.target, state.brain = moved[0], moved[1:-1], moved[-1] >= 0.5
        state.voxel = state.grid_voxel
        if gain is not None:
            state.image = state.image * gain

        self._run("coil", state, root)
        self._run("acquisition", state, root)
        if state.image.shape != tuple(state.grid.shape) and state.back != "none":
            resample = resample_kspace if state.back == "sinc" else resample_linear
            state.image = np.maximum(resample(state.image, state.grid.shape), 0)
            state.voxel = state.grid_voxel
        self._run("image", state, root)
        return state

    def _run(self, stage: str, state: State, root: list) -> None:
        from . import augment

        for name, options in self.steps[stage]:
            rng = np.random.default_rng([*root, augment.number(name)])
            if rng.random() < options["p"]:
                options = {key: value for key, value in options.items() if key != "p"}
                state.record[name] = augment.AUGMENTATIONS[name].function(state, rng, **options)
