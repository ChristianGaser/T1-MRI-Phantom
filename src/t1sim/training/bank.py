"""The bank: the anatomies the training images are rendered from.

The front end needs minutes for a scan and an image must be made in seconds,
so the anatomies are made once and stored.  An :class:`Anatomy` holds, for
every voxel, what is needed to render it in any contrast:

- ``tissues``: the fractions of CSF, GM and WM of the cleaned ground truth
  (:mod:`t1sim.cleanup`), and of any tissue added later;
- ``structures``: which structure of :data:`t1sim.training.contrast.STRUCTURES`
  it belongs to, or that it is a vessel or no brain;
- ``scan``: the bias-corrected scan.  It is used where the tissues do not
  describe the voxel: outside the brain and in the vessels.

One run of the front end gives two of them:

- ``seg`` for the segmentation networks, on the 336 x 384 x 336 voxels of
  0.5 mm in template space they see;
- ``bet`` for the brain extraction networks, on the grid of the scan with
  everything it shows, in RAS order.

An anatomy is an ``.npz`` file.  Its ``meta`` says where it is from, how the
tissues looked in the scan, and what the quality check found.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from .. import __version__, atlas, simulate
from .._volume import closing, grid_voxel_size
from . import openneuro
from .contrast import OUTSIDE, SCAN_WHITE, STRUCTURES, VESSELS

#: The kinds of anatomy: what is stored of a scan.
KINDS = ("seg", "bet")

#: The working grid of T1Prep, on which an anatomy for the bank is made.
WORKING_SHAPE = (339, 411, 339)

#: Gaps in the brain up to twice this wide, in mm, are arteries if they are as bright as :data:`BRIGHT` times WM.
GAP_MM, BRIGHT = 2.0, 1.1

#: Clusters of the intensities outside the brain, besides the air.
HEAD_CLUSTERS = 5

#: Limits of the quality check: what an adult or a child from 5 years on has,
#: with room to spare.  It is there to find a segmentation that failed.
LIMITS = {
    "brain_ml": (900.0, 2300.0),        # CSF, GM and WM of the subject
    "gm_share": (0.22, 0.60),           # a brain with a strong atrophy has less than 0.30
    "wm_share": (0.18, 0.50),
    "gm_level": (0.45, 0.93),           # intensity of GM relative to WM
    "csf_level": (0.0, 0.65),
    "likeness": (0.90, 1.0),            # correlation of the rendered image with the scan in the brain
    "cut": (0.0, 0.002),                # share of the brain in the outermost planes of the scan
}


@dataclass
class Anatomy:
    """One anatomy.

    Attributes:
        tissues: (T, X, Y, Z) uint8, fractions times 255 in the order of
            ``meta["tissues"]``; they sum to 255 in the brain and to 0
            outside.
        structures: (X, Y, Z) uint8, numbers of the structures.
        scan: (X, Y, Z) uint8, the bias-corrected scan with white matter at
            :data:`~t1sim.training.contrast.SCAN_WHITE`.
        meta: A dict that JSON can hold: ``name``, ``kind``, ``tissues`` and
            their ``labels``, ``means``, ``nodes`` (clusters outside the
            brain), ``voxel`` (mm), ``to_template`` (4x4, voxel to template
            millimetres), ``brain_ml`` (volume of the brain on this grid),
            ``quality``, ``problems``, and what the list says about the scan.
    """

    tissues: np.ndarray
    structures: np.ndarray
    scan: np.ndarray
    meta: dict

    @property
    def shape(self) -> tuple:
        return self.structures.shape

    @property
    def brain(self) -> np.ndarray:
        """Where the brain is."""
        return self.structures != OUTSIDE

    def with_tissue(self, name: str, label: float, share: np.ndarray, taken_from: str = "WM") -> "Anatomy":
        """The anatomy with one more tissue, a lesion for example.

        Args:
            name: Name of the tissue; the families of the contrasts need a
                range for it (:func:`t1sim.training.contrast.add_tissue`).
            label: Its value in the label map.  3 paints a white matter
                hyperintensity that the network is to call white matter.
            share: (X, Y, Z) from 0 to 1, how much of the tissue
                *taken_from* it replaces; 0 adds an empty tissue.
            taken_from: The tissue it grows in.

        Returns:
            A new anatomy.  A tissue of that name that is there grows.
        """
        names, labels = list(self.meta["tissues"]), list(self.meta["labels"])
        tissues = np.array(self.tissues)
        if name not in names:
            names.append(name)
            labels.append(float(label))
            tissues = np.concatenate([tissues, np.zeros_like(tissues[:1])])
        source = names.index(taken_from)
        amount = np.rint(np.clip(share, 0, 1) * tissues[source]).astype(np.uint8)
        tissues[source] -= amount
        tissues[names.index(name)] += amount
        return Anatomy(tissues, self.structures, self.scan, {**self.meta, "tissues": names, "labels": labels})

    def save(self, path) -> None:
        """Write the anatomy; a run that is stopped leaves no broken file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, partial = tempfile.mkstemp(dir=path.parent, suffix=".npz")
        os.close(handle)
        try:
            np.savez_compressed(partial, tissues=self.tissues, structures=self.structures, scan=self.scan,
                                meta=np.array(json.dumps(self.meta)))
            os.replace(partial, path)
        finally:
            if os.path.exists(partial):
                os.unlink(partial)

    def reduced(self, factor: int) -> "Anatomy":
        """The anatomy with voxels *factor* times as large, each the mean of those it holds."""
        shape = tuple(n // factor for n in self.shape)
        inner = tuple(slice(0, n * factor) for n in shape)

        def mean(volume):
            total = volume[inner]                       # one axis at a time, which is many times as fast
            for axis in (2, 1, 0):
                split = (*total.shape[:axis], shape[axis], factor, *total.shape[axis + 1:])
                total = total.reshape(split).sum(axis + 1, dtype=np.float32)
            return total / factor ** 3

        fractions = np.stack([mean(part) for part in self.tissues], axis=-1) / 255
        brain = fractions.sum(-1) >= 0.5
        structures = self.structures[tuple(slice(factor // 2, n * factor, factor) for n in shape)].copy()
        structures[brain & (structures == OUTSIDE)] = 0
        structures[~brain] = OUTSIDE
        to_old = np.diag([factor, factor, factor, 1.0])
        to_old[:3, 3] = (factor - 1) / 2
        meta = {**self.meta, "voxel": [factor * v for v in self.meta["voxel"]],
                "to_template": (np.asarray(self.meta["to_template"]) @ to_old).tolist()}
        return Anatomy(_bytes(fractions, brain), structures, np.rint(mean(self.scan)).astype(np.uint8), meta)

    @classmethod
    def load(cls, path, factor: int = 1) -> "Anatomy":
        """Read an anatomy; with a *factor* the :meth:`reduced` one, which is kept next to it for the next time."""
        if factor > 1:
            path = Path(path)
            small = path.with_name(f"{path.stem}_x{factor}.npz")
            if not small.is_file() or small.stat().st_mtime < path.stat().st_mtime:
                made = cls.load(path).reduced(factor)
                made.save(small)
                return made
            path = small
        with np.load(path, allow_pickle=False) as data:
            return cls(data["tissues"], data["structures"], data["scan"], json.loads(str(data["meta"])))


def read_meta(path) -> dict:
    """The ``meta`` of an anatomy, without its volumes."""
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"]))


# ---------------------------------------------------------------------- making
def _bytes(fractions: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Fractions (X, Y, Z, T) as (T, X, Y, Z) uint8 that sum to 255 in the brain and to 0 outside.

    A voxel of the brain without fractions becomes the first tissue, CSF.
    """
    total = np.maximum(fractions.sum(-1), 1e-6)
    out = np.zeros((fractions.shape[-1], *brain.shape), dtype=np.uint8)
    left = np.where(brain, 255, 0).astype(np.int16)
    for t in range(fractions.shape[-1] - 1, 0, -1):       # what rounding leaves goes to the first tissue
        value = np.minimum(np.rint(255 * fractions[..., t] / total).astype(np.int16), left)
        out[t] = value
        left -= value
    out[0] = left
    return out


def _with_arteries(brain: np.ndarray, bright: np.ndarray, voxel) -> np.ndarray:
    """The brain without the tunnels the arteries leave in its mask.

    Where blood flows in, an artery is brighter than white matter, and the
    front end counts it as no brain: the middle cerebral arteries were gaps of
    0.2 and 0.4 ml in the mask of one scan.  To the networks they are CSF.

    Args:
        brain: (X, Y, Z) mask of the brain.
        bright: (X, Y, Z) where the scan is as bright as such an artery.
        voxel: Voxel size in mm.
    """
    return ndimage.binary_fill_holes(brain | (closing(brain, GAP_MM, voxel) & bright))


def _clusters(scan: np.ndarray, outside: np.ndarray) -> list:
    """Centres of the clusters of the intensities outside the brain, in units of white matter."""
    values = scan[outside]
    histogram = np.bincount(values, minlength=256)[1:].astype(np.float64)
    levels = np.arange(1, 256, dtype=np.float64)
    total = histogram.sum()
    if total == 0:                                         # a brain without a head
        return (np.linspace(0.2, 1.5, HEAD_CLUSTERS)).tolist()
    # the darkest is the background with its noise; the others start at the quantiles of what is brighter
    bright = np.where(levels > 0.1 * SCAN_WHITE, histogram, 0)
    cumulative = np.cumsum(bright) / max(bright.sum(), 1)
    centres = levels[np.searchsorted(cumulative, (np.arange(HEAD_CLUSTERS) + 0.5) / HEAD_CLUSTERS).clip(0, 254)]
    centres = np.unique(np.r_[4.0, centres])
    for _ in range(50):
        nearest = np.abs(levels[:, None] - centres).argmin(1)
        weight = np.bincount(nearest, weights=histogram, minlength=len(centres))
        sums = np.bincount(nearest, weights=histogram * levels, minlength=len(centres))
        moved = np.where(weight > 0, sums / np.maximum(weight, 1), centres)
        if np.allclose(moved, centres, atol=0.05):
            break
        centres = moved
    # the first stays dark: it is where the curve of a random contrast starts to rise
    return (np.unique(np.round(centres[1:], 1)) / SCAN_WHITE).tolist()


def _quality(truth: dict, bet_tissues: np.ndarray) -> dict:
    """What the quality check looks at (:data:`LIMITS`)."""
    label, voxel_ml = truth["label"], float(np.prod(grid_voxel_size(truth["affine"]))) / 1000
    if truth["space"] == "template":
        voxel_ml /= truth["parameters"]["AffineVolumeScaling"]
    volumes = [float(truth["fractions"][..., t].sum(dtype=np.float64)) * voxel_ml for t in range(3)]
    inside = (slice(None, None, 3),) * 3
    brain = label[inside] > 0
    likeness = float(np.corrcoef(truth["ideal"][inside][brain], truth["corrected"][inside][brain])[0, 1])
    brain = bet_tissues.any(0)
    rim = brain.copy()
    rim[1:-1, 1:-1, 1:-1] = False
    white = truth["means"]["WM"]
    lesions = truth.get("lesions")
    return {"wmh_ml": round(0.0 if lesions is None else float(lesions.sum()) * voxel_ml, 2),
            "brain_ml": round(sum(volumes), 1), "gm_share": round(volumes[1] / sum(volumes), 4),
            "wm_share": round(volumes[2] / sum(volumes), 4), "gm_level": round(truth["means"]["GM"] / white, 4),
            "csf_level": round(truth["means"]["CSF"] / white, 4), "likeness": round(likeness, 4),
            "cut": round(float(rim.sum() / max(brain.sum(), 1)), 5)}


def problems(quality: dict, limits: dict = None) -> list:
    """The entries of a quality check that lie outside their limits."""
    limits = limits or LIMITS
    return [name for name, (low, high) in limits.items() if name in quality and not low <= quality[name] <= high]


def from_truth(truth: dict, name: str, about: dict = None) -> dict:
    """The anatomies of a ground truth.

    Args:
        truth: Result of :func:`t1sim.simulate.ground_truth` with
            ``space="template"``, with any thickness or atrophy.
        name: Name of the anatomy, the start of its file names.
        about: Entries for the ``meta``: the dataset, the subject, the split.

    Returns:
        ``{"seg": Anatomy, "bet": Anatomy}``.
    """
    if truth.get("space") != "template" or truth["label"].shape != WORKING_SHAPE:
        raise ValueError("the bank is made from an anatomy in template space on T1Prep's working grid "
                         "(simulate.ground_truth(scan, space='template'))")
    settings = truth.get("settings", {})
    lesions = truth.get("lesions") if settings.get("Lesions") == "label" else None
    if lesions is not None and settings.get("Atrophy"):
        raise ValueError("the training bank requires lesions='fill' or 'keep' with atrophy")
    white = float(truth["means"]["WM"])
    fractions, image_fractions, label = truth["fractions"], truth["image_fractions"], truth["label"]
    brain = _with_arteries(label > 0, truth["corrected"] > BRIGHT * white, grid_voxel_size(truth["affine"]))
    holes = brain & (label <= 0)
    # what the cleanup made CSF and the image does not show as CSF: vessels and dura
    vessels = holes | (brain & (fractions[..., 0] > 0.999) & (image_fractions[..., 0] < 0.75))
    regions = atlas.to_grid("Neuromorphometrics", truth["iy"], truth["template_mat"])
    numbers = np.zeros(int(regions.max()) + 1, dtype=np.uint8)
    for number, members in STRUCTURES.values():
        numbers[[m for m in members if m < len(numbers)]] = number
    structures = numbers[regions.astype(np.int64)]
    structures[vessels] = VESSELS
    structures[~brain] = OUTSIDE

    def as_bytes(image):
        return np.clip(np.rint(np.nan_to_num(image) * (SCAN_WHITE / white)), 0, 255).astype(np.uint8)

    crop = simulate.DEEPMRIPREP_CROP
    # the hyperintensities are a tissue of their own, as dark as the scan has them and white matter by their label
    lesions = None if lesions is None or not lesions[crop].any() else np.where(
        lesions[crop], np.clip(1 - image_fractions[crop][..., 2], 0, 1), 0)
    seg = {"tissues": _bytes(fractions[crop], brain[crop]), "structures": structures[crop].copy(),
           "scan": as_bytes(truth["corrected"][crop])}
    seg_affine = simulate._crop_affine(truth["affine"], crop)

    # The grid of the scan.  Image and target are both rendered from what is
    # stored, so the fractions only have to be plausible and not the exact mean
    # over a voxel, which would take a minute more
    ras = nib.as_closest_canonical(truth["scan_image"])
    whole, acquisition, _ = simulate._onto_scan({**truth, "scan_image": ras}, truth["corrected"], resolution=None,
                                                contrast=1.0, white=white, bias=None)
    voxel = grid_voxel_size(acquisition.affine)
    width = np.maximum(1, np.rint(voxel / grid_voxel_size(truth["affine"]))).astype(int)

    def there(volume):
        return acquisition.sample(ndimage.uniform_filter(volume.astype(np.float32), size=tuple(width)))

    coarse = np.stack([there(fractions[..., t] + holes if t == 0 else fractions[..., t]) for t in range(3)], axis=-1)
    in_brain = coarse.sum(-1) >= 0.5
    nearest = ndimage.affine_transform(structures, acquisition.linear, offset=acquisition.offset,
                                       output_shape=acquisition.shape, order=0, mode="constant", cval=OUTSIDE)
    nearest[in_brain & (nearest == OUTSIDE)] = 0
    nearest[~in_brain] = OUTSIDE
    bet = {"tissues": _bytes(coarse, in_brain), "structures": nearest, "scan": as_bytes(whole)}
    bet_affine = truth["world"] @ acquisition.affine

    quality = _quality(truth, bet["tissues"])
    out = {}
    for kind, volumes, affine in (("seg", seg, seg_affine), ("bet", bet, bet_affine)):
        size = 0.5 * np.ones(3) if kind == "seg" else voxel
        inside = volumes["structures"] != OUTSIDE
        meta = {**(about or {}), "name": name, "kind": kind, "tissues": ["CSF", "GM", "WM"], "labels": [1.0, 2.0, 3.0],
                "means": {t: round(float(truth["means"][t]) / white, 4) for t in ("CSF", "GM", "WM")},
                "nodes": _clusters(volumes["scan"], ~inside), "voxel": [round(float(v), 5) for v in size],
                "to_template": np.asarray(affine).tolist(),
                "brain_ml": round(float(inside.sum()) * float(np.prod(size)) / 1000, 1),
                "quality": quality, "problems": problems(quality), "anatomy": truth["tags"],
                "volume_scaling": truth["parameters"]["AffineVolumeScaling"], "t1sim": __version__}
        out[kind] = Anatomy(**volumes, meta=meta)
        if kind == "seg" and lesions is not None:
            out[kind] = out[kind].with_tissue("WMH", 3.0, lesions)
            out[kind].meta["means"] = {**meta["means"], "WMH": meta["means"]["GM"]}
    return out


def scan_of(meta: dict) -> str:
    """The scan an anatomy is from, as an exclusion names it: dataset and subject, or its name."""
    return f"{meta['ds']}/{meta['subject']}" if meta.get("ds") and meta.get("subject") else meta["name"]


def path_of(folder, name: str, kind: str) -> Path:
    """The file of an anatomy in a bank."""
    return Path(folder) / f"{name}_{kind}.npz"


def build(scan, folder, name: str = None, about: dict = None, exclude=None, **anatomy) -> dict:
    """Make the anatomies of a scan and store them.

    Args:
        scan: The T1w scan, a file.
        folder: The bank.
        name: Name of the anatomy; default: from the file.
        about: See :func:`from_truth`.
        exclude: Entries of :func:`t1sim.training.openneuro.read_exclusions`;
            a scan they exclude is refused.  None: the exclusions of t1sim.
        **anatomy: ``thickness``, ``atrophy``, ``clean``, ``lesions`` and
            ``template_dir`` of :func:`t1sim.simulate.ground_truth`.  The
            hyperintensities of the scan become the tissue ``WMH``, which is
            white matter for the networks; with an *atrophy*, which does not
            move them along, they are filled.

    Returns:
        The ``meta`` of the segmentation anatomy.
    """
    entry = openneuro.excluded_by(scan, openneuro.read_exclusions() if exclude is None else exclude)
    if entry:
        raise ValueError(f"{scan} is excluded from training ({entry})")
    name = name or Path(scan).name.split(".")[0]
    anatomy.setdefault("lesions", "fill" if anatomy.get("atrophy") else "label")
    truth = simulate.ground_truth(scan, space="template", **anatomy)
    name += f"_{truth['tags']}" if truth["tags"] else ""
    made = from_truth(truth, name, {"source": str(scan), **(about or {})})
    for kind, item in made.items():
        item.save(path_of(folder, item.meta["name"], kind))
    return made["seg"].meta


# --------------------------------------------------------------------- reading
def index(folder, kind: str, split: str = None, with_problems: bool = False) -> list:
    """The anatomies of a bank.

    Args:
        folder: The bank.
        kind: One of :data:`KINDS`.
        split: ``"train"`` or ``"val"``; None for all.  An anatomy that has
            none counts as ``"train"``.
        with_problems: Also those the quality check objects to.

    Returns:
        ``(path, meta)`` of every anatomy, sorted by name.
    """
    if kind not in KINDS:
        raise ValueError(f"kind is one of {', '.join(KINDS)}, not {kind!r}")
    found = [(path, read_meta(path)) for path in sorted(Path(folder).glob(f"*_{kind}.npz"))]
    return [(path, meta) for path, meta in found
            if (split is None or meta.get("split", "train") == split) and (with_problems or not meta["problems"])]
