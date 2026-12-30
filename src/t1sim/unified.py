"""CAT-Surface's unified segmentation, on a grid of one's own choice.

``cat_surf.vol_unified_seg`` is SPM's unified segmentation: a mixture of
Gaussians per class, a smooth bias field and tissue priors, which are a series
of shooting templates with six classes, deformed onto the image.  It segments
on the grid it is given.  Two passes put the result on another one:

1. :func:`register`: the affine registration to the templates, from the scan
   as it came.
2. :func:`segment`: the segmentation of the denoised scan, resampled onto the
   grid through that registration, which is then kept.

``cat_surf.vol_segment``, the whole segmentation of T1Prep, does the same on a
grid in the space of the templates alone, and does not return the mixture of
Gaussians, which the synthesis takes its intensities from.
"""

from __future__ import annotations

import os
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from . import atlas

#: The priors, coarse to fine: GM, WM, CSF, bone, soft tissue and air.
TEMPLATES = tuple(f"Template_{k}_GS.nii.gz" for k in range(5))

#: Voxels of the working grid of T1Prep per voxel of the templates.
_REFINEMENT = 3

#: Posterior of GM, WM and CSF together from which on a voxel is brain.
BRAIN_THRESHOLD = 0.5

#: The setting of T1Prep (``--unified-seg``) and of ``CAT_VolSegment``.  The
#: options are named even where they are the defaults of cat-surf: the ground
#: truth must not move with those.  The scan is denoised before, so the library
#: neither filters it nor adds noise for the estimation.
SETTINGS = {
    "samp": 2.0, "biasfwhm": 45.0, "bias_levels": 2,
    "sanlm": False, "ornlm": False, "est_noise": 0.0,
    "cleanup": 3, "pve_gm_vote": True, "pve_gm_tol": 0.32, "pve_mrf": -1.0,
    "regstr": 1.0, "step_control": True,
}


def cat_surf():
    """The cat-surf package, or an error that says what the front end needs."""
    try:
        import cat_surf
    except ImportError as exc:
        raise RuntimeError(f"The front end of t1sim needs cat-surf >= 1.2.10: {exc}") from exc
    if not hasattr(cat_surf, "vol_vessels"):
        raise RuntimeError(
            "The front end of t1sim needs cat-surf >= 1.2.10, but "
            f"{getattr(cat_surf, '__version__', 'an older version')} is installed: "
            "pip install --upgrade cat-surf")
    return cat_surf


def load_templates(folder=None) -> tuple:
    """The six-class shooting templates.

    Args:
        folder: Folder with the files :data:`TEMPLATES`; default: those of
            T1Prep, which downloads them once.

    Returns:
        ``(templates, affine)``: five float32 arrays (X, Y, Z, 6), and their
        voxel-to-world matrix.
    """
    folder = atlas.template_folder() if folder is None else Path(os.fspath(folder))
    missing = [name for name in TEMPLATES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not found in {folder}")
    images = [nib.load(folder / name) for name in TEMPLATES]
    for image in images:
        if len(image.shape) != 4 or image.shape[3] != 6:
            raise ValueError(f"{image.get_filename()} is no template with six classes: its shape is {image.shape}")
    return [image.get_fdata(dtype=np.float32) for image in images], images[0].affine


def working_grid(shape, affine) -> tuple:
    """The grid of 0.5 mm in the space of the templates on which T1Prep segments.

    It spans the box between the centres of the corner voxels of the
    templates, in RAS order.

    Args:
        shape, affine: The grid of the templates, which has to lie along the
            axes of its space.

    Returns:
        ``(affine, shape)`` of the working grid: 339 x 411 x 339 voxels for
        the templates of T1Prep.
    """
    affine = np.asarray(affine, dtype=np.float64)
    first = affine[:3, 3]
    last = affine[:3, :3] @ (np.asarray(shape[:3]) - 1.0) + first
    fine = tuple(_REFINEMENT * int(n) for n in shape[:3])
    out = np.diag([*(np.abs(last - first) / (np.asarray(fine) - 1.0)), 1.0])
    out[:3, 3] = np.minimum(first, last)
    return out, fine


def register(data, affine, templates, template_affine, verbose: bool = False) -> tuple:
    """The affine registration of a scan to the templates.

    Args:
        data: The unfiltered scan in RAS order, float32.
        affine: Its voxel-to-world matrix.
        templates, template_affine: :func:`load_templates`.
        verbose: Print what the library does.

    Returns:
        ``(world, skullstripped)``: the 4x4 matrix from the millimetres of the
        scan to those of the templates, and whether the scan holds a brain
        alone.
    """
    result = cat_surf().vol_unified_seg(
        data, templates, affine, template_affine, affine_only=True, sanlm=False, ornlm=False,
        affine_weight=True, tpl_affine=1, skullstripped=-1, verbose=int(verbose))
    params = result["params"]
    return np.asarray(params["affine"], dtype=np.float64), bool(params["skullstripped"])


def _voxels_at(to_voxel: np.ndarray, shape) -> np.ndarray:
    """Where the voxels of a grid of *shape* lie: (X, Y, Z, 3) float32, ``to_voxel @ (x, y, z, 1)``."""
    x, y, z = (np.arange(n, dtype=np.float64) for n in shape)
    out = np.empty((*shape, 3), dtype=np.float32)
    for k, (a, b, c, shift) in enumerate(to_voxel[:3]):
        out[..., k] = (a * x + shift)[:, None, None] + (b * y)[None, :, None] + c * z
    return out


def on_grid(denoised, raw, affine, grid_affine, shape) -> np.ndarray:
    """The denoised scan on another grid of its space, by quadratic B-splines.

    Voxels without data in the scan as it came (defaced, skull-stripped or
    filled with zeros) hold none on the grid either: the spline runs out over a
    voxel and a half beside the last voxel with data, and the filter fills
    voxels at that edge as well.  The library would take that rim for tissue.

    Args:
        denoised, raw: The scan in RAS order, filtered and as it came.
        affine: Its voxel-to-world matrix.
        grid_affine, shape: The grid, in the millimetres of the scan.
    """
    voxels = _voxels_at(np.linalg.inv(affine) @ grid_affine, shape)
    data = nib.Nifti1Image((raw != 0).astype(np.uint8), affine)
    has_data = atlas.to_grid(data, voxels, affine) > 0
    # the convention of torch's grid_sample: -1 and 1 are the centres of the
    # corner voxels, and the last axis comes first
    voxels = voxels[..., ::-1]
    voxels *= np.float32(2.0) / (np.asarray(raw.shape[::-1], dtype=np.float32) - 1)
    voxels -= 1
    out = cat_surf().vol_bspline_sample(
        np.ascontiguousarray(denoised), np.ascontiguousarray(voxels), align_corners=True, mask_value=0.0)
    out[~has_data] = 0.0
    return out


def segment(data, affine, templates, template_affine, skullstripped: bool = False,
            deformation: bool = False, verbose: bool = False) -> dict:
    """The segmentation of an image that is registered to the templates.

    Args:
        data: The denoised scan on the grid (:func:`on_grid`).
        affine: Voxel-to-world matrix of the grid in the millimetres of the
            templates.
        templates, template_affine: :func:`load_templates`.
        skullstripped: The scan holds a brain alone.
        deformation: Also return the deformation to the templates.
        verbose: Print the stages of the fit.

    Returns:
        What ``cat_surf.vol_unified_seg`` returns: ``label`` (0 background, 1
        CSF, 2 GM, 3 WM, partial volumes in between), ``corrected`` (the
        bias-corrected image), ``prob`` (posteriors of the six classes times
        255), ``params``, and with *deformation* ``iy`` ((X, Y, Z, 3), for
        every voxel the voxel of the templates it maps to, NaN where
        undefined).
    """
    return cat_surf().vol_unified_seg(
        data, templates, affine, template_affine, affine=np.eye(4), affine_mode="fixed",
        prob=True, label=True, corrected=True, inverse=bool(deformation),
        skullstripped=int(skullstripped), verbose=int(verbose), **SETTINGS)


def brain_mask(prob: np.ndarray) -> np.ndarray:
    """Where GM, WM and CSF together reach :data:`BRAIN_THRESHOLD`.

    The largest component of it, its cavities filled.

    Args:
        prob: (X, Y, Z, 6) posteriors times 255, GM, WM and CSF first.
    """
    brain = prob[..., :3].sum(axis=-1, dtype=np.uint16) >= np.ceil(BRAIN_THRESHOLD * 255)
    if not brain.any():
        raise RuntimeError("the unified segmentation found no brain")
    labels, n = ndimage.label(brain, structure=np.ones((3, 3, 3), dtype=bool))
    if n > 1:
        brain = labels == np.bincount(labels[labels > 0]).argmax()
    return ndimage.binary_fill_holes(brain)
