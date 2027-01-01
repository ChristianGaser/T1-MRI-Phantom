"""Contrasts: how bright every tissue of a training image is.

The image of an anatomy is a sum over its tissue fractions,
``sum_t fraction_t * intensity[structure, t]``.  This module draws the table of
intensities.  A :class:`Family` is a kind of image, a T1w or a FLAIR, given by
a range for every tissue and the order they come in; :data:`FAMILIES` holds
them.  ``scan`` is the contrast of the scan the anatomy was made from, and
``random`` has nothing to do with MRI: most of its images look like no scan,
which is what makes a network ignore the contrast (Billot et al. 2023,
https://doi.org/10.1016/j.media.2023.102789).

Three things besides the tissues have an intensity of their own:

- **Deep grey structures.**  The ground truth reads the thalamus or the
  pallidum as a mixture of GM and WM, because that is their T1w intensity.  In
  another contrast they are not on the line between cortex and white matter:
  the pallidum is darker than both in a T2w image.  In every structure of
  :data:`STRUCTURES` GM and WM are therefore shifted by an offset of its own.
- **Vessels and dura.**  They are CSF in the ground truth and bright in the
  image, and in other contrasts anything.
- **What is not brain.**  The scan itself, its intensities sent through a
  curve.  For a contrast unlike T1w the curve runs through random values at the
  intensities the head has clusters at, so fat, muscle and bone trade places
  while their texture and their partial volume stay.

Without the last two, a random brain inside a real T1w head would teach a
brain extraction to look for the seam.

**A new tissue** needs a range in every family (:func:`add_tissue`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .. import atlas

#: Intensities are relative to the white matter of a T1w image.  The bank
#: stores the scan as bytes with this value for white matter.
SCAN_WHITE = 100

#: Intensity up to which something outside the brain is air.
AIR = 0.1

#: Structures whose tissues have intensities of their own: number in the bank
#: -> the regions of the Neuromorphometrics atlas.
STRUCTURES = {
    "striatum": (1, (23, 30, 36, 37, 57, 58)),
    "pallidum": (2, (55, 56)),
    "thalamus": (3, atlas.THALAMUS),
    "hippocampus": (4, atlas.HIPPOCAMPUS),
    "brainstem": (5, atlas.BRAINSTEM),
    "cerebellum": (6, atlas.CEREBELLUM),
}
#: Numbers of the two that are not described by tissues but by the scan.
VESSELS, OUTSIDE = 254, 255


@dataclass(frozen=True)
class Family:
    """A kind of image.

    Attributes:
        ranges: Tissue -> the lowest and the highest intensity it is drawn
            from; None for the intensities of the scan, give or take 10%.
        order: Tissues from dark to bright; a draw in another order is
            repeated.
        apart: Pairs of tissues that differ by at least *gap*.  Where the
            contrast between two tissues is gone, their border cannot be
            learned from the image.
        gap: See *apart*; also the smallest step of *order*.
        structure_sd: Standard deviation of the offsets of the structures.
        scan_head: How often the head keeps the contrast of the scan, with a
            random gamma.
    """

    ranges: dict | None
    order: tuple = ()
    apart: tuple = (("CSF", "GM"), ("GM", "WM"))
    gap: float = 0.08
    structure_sd: float = 0.05
    scan_head: float = 0.1


#: The families a contrast is drawn from.  The ranges are wide on purpose and
#: do not describe a sequence: they are to contain what scanners give.  WMH are
#: the white matter hyperintensities the bank finds (:mod:`t1sim.lesions`).
FAMILIES = {
    "scan": Family(None, structure_sd=0.01, scan_head=1.0),
    "t1w": Family({"CSF": (0.05, 0.55), "GM": (0.5, 0.92), "WM": (1.0, 1.0), "WMH": (0.5, 0.88)},
                  ("CSF", "GM", "WM"), structure_sd=0.02, scan_head=0.7),
    "t2w": Family({"CSF": (0.75, 1.0), "GM": (0.3, 0.75), "WM": (0.1, 0.6), "WMH": (0.5, 1.0)},
                  ("WM", "GM", "CSF")),
    "flair": Family({"CSF": (0.0, 0.3), "GM": (0.6, 1.0), "WM": (0.35, 0.9), "WMH": (0.9, 1.3)},
                    ("CSF", "WM", "GM")),
    "pd": Family({"CSF": (0.5, 1.0), "GM": (0.7, 1.0), "WM": (0.4, 0.9), "WMH": (0.7, 1.1)},
                 apart=(("GM", "WM"),)),
    "random": Family({"CSF": (0.0, 1.0), "GM": (0.0, 1.0), "WM": (0.0, 1.0), "WMH": (0.0, 1.0)},
                     structure_sd=0.1),
}


def add_tissue(families: dict, name: str, ranges: dict) -> dict:
    """The families with one more tissue.

    Args:
        families: :data:`FAMILIES` or a changed copy.
        name: The tissue, e.g. ``"WMH"``.
        ranges: Family -> (lowest, highest) intensity of the tissue in it;
            every family but ``scan``, which takes that of ``t1w``, needs
            one.
    """
    missing = [family for family, of in families.items() if of.ranges is not None and family not in ranges]
    if missing:
        raise ValueError(f"{name} has no intensities in {', '.join(missing)}")
    return {family: of if of.ranges is None else replace(of, ranges={**of.ranges, name: tuple(ranges[family])})
            for family, of in families.items()}


@dataclass
class Contrast:
    """The intensities of one image.

    Attributes:
        family: The family it was drawn from.
        table: (256, T) float32, the intensity of every tissue in every
            structure.
        outside, vessels: (256,) float32, the intensity for every byte the
            bank stores of the scan, outside the brain and in the vessels.
        means: Tissue -> intensity, without the offsets of the structures.
    """

    family: str
    table: np.ndarray
    outside: np.ndarray
    vessels: np.ndarray
    means: dict = field(default_factory=dict)

    @property
    def reference(self) -> float:
        """The intensity an SNR refers to: that of the brighter one of GM and WM."""
        return max(self.means["GM"], self.means["WM"], 0.05)


def _draw(family: Family, ranges: dict, rng) -> dict:
    """Intensities within *ranges* that keep the order and the gaps of a family."""
    for _ in range(1000):
        means = {tissue: float(rng.uniform(*limits)) for tissue, limits in ranges.items()}
        if all(means[b] - means[a] >= family.gap for a, b in zip(family.order, family.order[1:])) \
                and all(abs(means[a] - means[b]) >= family.gap for a, b in family.apart):
            return means
    raise ValueError(f"no intensities within {ranges} keep a gap of {family.gap} in the order {family.order}")


def sample(meta: dict, rng, weights: dict, families: dict = None) -> Contrast:
    """Draw a contrast for an anatomy.

    Args:
        meta: That of the anatomy (:mod:`t1sim.training.bank`): ``tissues``,
            ``means`` and ``nodes``.
        rng: ``numpy.random.Generator``.
        weights: Family -> how often, on any scale.
        families: The families; default :data:`FAMILIES`.
    """
    families = families or FAMILIES
    unknown = set(weights) - set(families)
    if unknown:
        raise ValueError(f"unknown contrast {', '.join(sorted(unknown))}; known: {', '.join(families)}")
    names = sorted(name for name, weight in weights.items() if weight > 0)
    share = np.array([weights[name] for name in names], dtype=float)
    name = names[int(rng.choice(len(names), p=share / share.sum()))]
    family = families[name]

    ranges = family.ranges
    if ranges is None:
        ranges = {tissue: (0.9 * meta["means"][tissue], 1.1 * meta["means"][tissue]) if tissue in meta["means"]
                  else families["t1w"].ranges[tissue] for tissue in meta["tissues"]}
        # the tissues of a scan of low contrast may lie closer together than the gap
        steps = [abs(meta["means"][a] - meta["means"][b]) for a, b in family.apart]
        family = replace(family, gap=min(family.gap, 0.5 * min(steps)))
    lacking = [tissue for tissue in meta["tissues"] if tissue not in ranges]
    if lacking:
        raise ValueError(f"the contrast {name} has no intensity for {', '.join(lacking)} (contrast.add_tissue)")
    means = _draw(family, {tissue: ranges[tissue] for tissue in meta["tissues"]}, rng)

    table = np.tile(np.array([means[t] for t in meta["tissues"]], dtype=np.float32), (256, 1))
    solid = np.array([t != "CSF" for t in meta["tissues"]])
    for number, _ in STRUCTURES.values():
        offsets = rng.normal(0, family.structure_sd, solid.sum())
        table[number, solid] = np.maximum(table[number, solid] + offsets, 0)

    levels = np.arange(256, dtype=np.float32) / SCAN_WHITE
    if rng.random() < family.scan_head:
        # a lower exponent would lift the noise floor of the air
        exponent = 1.0 if name == "scan" else np.exp(rng.uniform(-0.25, 0.35))
        outside = rng.uniform(0.9, 1.1) * levels ** exponent
    else:
        # Everything takes any intensity but the air, which is dark in every image.  It has a noise floor in the scan:
        # a curve that rose from 0 on would make it grey
        nodes = np.asarray(meta["nodes"], dtype=np.float64)
        air = min(AIR, 0.5 * nodes[0])
        outside = np.interp(levels, np.r_[0, air, nodes], np.r_[0, air * rng.random(), rng.uniform(0, 1.2, len(nodes))])
    if name == "scan":
        vessels = levels.copy()
    else:
        dark = meta["means"]["CSF"]
        share = np.clip((levels - dark) / (1 - dark), 0, None)       # 0 as dark as CSF, 1 as bright as WM
        vessels = np.maximum(means["CSF"] + share * (rng.uniform(0, 1.3) - means["CSF"]), 0)
    return Contrast(name, table, outside.astype(np.float32), vessels.astype(np.float32), means)
