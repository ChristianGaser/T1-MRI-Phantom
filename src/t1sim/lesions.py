"""White matter hyperintensities in the scan: found in the label map and filled.

In a T1w scan a white matter hyperintensity is as dark as grey matter.  The
label map is made from the intensities, so it calls the lesion grey matter,
and so does a ground truth made from it.

**How they are found.**  A lesion and the cortex cannot be told apart by
their intensity.  What differs is the way to them: the cortex is reached from
the CSF around the brain by a way through grey matter, and a lesion lies
behind white matter.  Everything darker than white matter is grown from the
outer CSF for :data:`REACH` mm, and from there on through what is as dark as
grey matter (:data:`SHEET`) without a limit: the sulci of young brains are
closed, and the cortex at their bottom can be centimetres away from any CSF
that is seen.  What is dark and not reached is a lesion.  One that touches the
cortex is reached as well, so where the atlas says that lesions are
:data:`LIKELY`, only the first step counts.  No lesion is

- a deep nucleus, the hippocampus, the brainstem or the cerebellum
  (Neuromorphometrics atlas);
- in a place where lesions do not occur (:data:`ATLAS`, a map of CAT's
  templates of how often they do);
- the choroid plexus, or the layer around a ventricle that mixes CSF and
  white matter, which is thinner than :data:`LAYER` on each side and which the
  cleanup decomposes (:mod:`t1sim.cleanup`);
- smaller than :data:`SMALLEST`.

Ventricles and deep nuclei are no way for the growth, so a lesion at a
ventricle is found as well.  From its dark core a lesion then grows into the
paler tissue around it.

``matlab/mri_simulate.m`` fills them with ``closeWMHholes``, which uses the
partitioning of CAT12; this is another method for the same purpose.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import atlas
from ._volume import bounding_box, closing, dilate, grid_voxel_size, opening

#: How often there is a lesion at a place, from 0 to 1: a map of T1Prep's templates.
ATLAS = "cat_wmh"
#: The least value of it where a lesion is believed.
LEAST = 0.1
#: Label (GM = 2, WM = 3) below which the core of a lesion lies, and below which the tissue around it belongs to it.
CORE, AROUND = 2.6, 2.9
#: How far in mm the cortex reaches at least from the CSF around the brain, along the tissue.
REACH = 6.0
#: Label below which the cortex goes on beyond that.
SHEET = 2.5
#: Value of the atlas from which on it does not.
LIKELY = 0.3
#: How far in mm a lesion goes beyond its core.
GROWTH = 2.0
#: Radius in mm that the layer of mixed voxels at a ventricle does not hold.
LAYER = 1.0
#: The smallest core in mm3.
SMALLEST = 20.0
#: Radius in mm of the closing that puts the choroid plexus into its ventricle.
PLEXUS = 3.0


def atlas_on(seg: dict) -> np.ndarray:
    """The map :data:`ATLAS` on the grid of *seg* (a result of ``frontend.segment(..., deformation=True)``)."""
    return atlas.to_grid(ATLAS, seg["iy"], seg["template_mat"], order=1)


def _steps(mm: float, vx) -> int:
    return int(round(mm / float(np.mean(vx))))


def detect(label: np.ndarray, grid_affine: np.ndarray, regions_on_grid: np.ndarray,
           lesion_atlas: np.ndarray) -> np.ndarray:
    """Find the white matter hyperintensities a label map calls grey matter.

    Args:
        label: (X, Y, Z) label map, CSF = 1, GM = 2, WM = 3, 0 outside the
            brain.
        grid_affine: Voxel-to-world matrix of its grid.
        regions_on_grid: (X, Y, Z) Neuromorphometrics atlas on the grid.
        lesion_atlas: (X, Y, Z) map :data:`ATLAS` on the grid
            (:func:`atlas_on`).

    Returns:
        (X, Y, Z) boolean mask.
    """
    import cat_surf

    vx = grid_voxel_size(grid_affine)
    found = np.zeros(label.shape, dtype=bool)
    if not (label > 0).any():
        return found
    box = bounding_box(label > 0, int(np.ceil(4 / vx.min())))
    lab, regions, prior = np.minimum(label[box], 3), regions_on_grid[box], lesion_atlas[box]

    def grow(mask, region, mm):
        return np.asarray(cat_surf.vol_dilate_geodesic(mask, region=region, iterations=_steps(mm, vx),
                                                       alternate=True), dtype=bool)

    outside, fluid = lab <= 0, (lab > 0) & (lab < 1.5)
    ventricle = np.isin(regions, atlas.VENTRICLES)
    ventricle = grow(fluid & ventricle, fluid & dilate(ventricle, 4.0, vx), 8.0)
    deep = np.isin(regions, atlas.BASAL_GANGLIA + atlas.THALAMUS + atlas.HIPPOCAMPUS)

    wall = dilate(ventricle, 0.75, vx) | dilate(deep, 0.5, vx)
    outer = (fluid & ~dilate(ventricle, 2.0, vx)) | outside
    cortex = grow(outer, ((lab < CORE) & ~wall) | outside, REACH)
    cortex |= grow(cortex, cortex | ((lab > 1.5) & (lab < SHEET) & ~wall), 40.0) & (prior < LIKELY)
    allowed = ((lab > 1.5) & ~cortex & ~dilate(deep, 1.5, vx) & ~closing(ventricle, PLEXUS, vx)
               & (regions > 0) & ~np.isin(regions, atlas.BRAINSTEM + atlas.CEREBELLUM))

    core = allowed & (lab < CORE) & (prior >= LEAST)
    core &= ~dilate(ventricle, 2.5, vx) | opening(core, LAYER, vx)
    islands, count = ndimage.label(core, np.ones((3, 3, 3)))
    if not count:
        return found
    keep = np.bincount(islands.ravel()) * float(np.prod(vx)) >= SMALLEST
    keep[0] = False
    core = keep[islands]
    found[box] = grow(core, core | (allowed & (lab < AROUND)), GROWTH)
    return found


def fill(fractions: np.ndarray, label: np.ndarray, lesions: np.ndarray) -> tuple:
    """Make the lesions white matter.

    Args:
        fractions: (X, Y, Z, 3) fractions of CSF, GM and WM.
        label: (X, Y, Z) label map.
        lesions: Mask of :func:`detect`.

    Returns:
        ``(fractions, label)``, new arrays.
    """
    fractions, label = np.array(fractions, dtype=np.float32), np.array(label, dtype=np.float32)
    fractions[lesions] = (0.0, 0.0, 1.0)
    label[lesions] = 3.0
    return fractions, label
