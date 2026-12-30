"""The front end of t1sim: a real scan becomes a label map and tissue fractions.

The same three steps ``matlab/mri_simulate.m`` takes, with CAT-Surface's
unified segmentation in place of SPM's:

1. SANLM denoising, at the resolution of the scan (``cat_surf.vol_sanlm``);
2. unified segmentation with the six-class shooting templates
   (``cat_surf.vol_unified_seg``, see :mod:`t1sim.unified`), which
   gives the affine to the template, the bias-corrected image, the brain mask
   and a first label map on a grid of 0.5 mm voxels;
3. LAS, the local intensity normalisation (``cat_surf.vol_las``), which maps
   the corrected brain onto the scale CSF = 1, GM = 2, WM = 3.

**The grid.**  By default (``space="scan"``) that grid is the scan itself,
cut into voxels of 0.5 mm along its own axes: the anatomy keeps the size and
the orientation of the subject, every length t1sim is given (a cortical
thickness, the reach of an atrophy) is one of the scan, and an image is
brought back onto the grid of the scan by a resampling along its own axes.
The grid covers the part of the scan T1Prep's working grid covers, where the
templates of the segmentation are.  ``space="template"`` makes the anatomy on
T1Prep's working grid instead, which is affinely registered to
MNI152NLin2009cAsym and scales the head to the template.

The label map is that normalised image, and the tissue fractions are its
triangular decomposition, as in the MATLAB version: the ground truth is a
function of the image it was made from and of nothing else.  No second
segmentation (AMAP, a network) takes part.

Everything is returned on that grid, in RAS order.  The intensities of
the three tissues, which the synthesis needs, are those of the mixture of
Gaussians the segmentation estimated; they are not fitted a second time.

The same holds for the intensity LAS takes for pure GM: it is the GM mean of
that mixture, as ``mri_simulate.m`` hands SPM's to ``cat_main_LASsimple``,
and not the peak LAS would estimate itself.  A voxel as bright as the GM of
the mixture then gets the label 2 and is rendered at that very intensity.
Left to itself LAS put pure GM 6% lower on a 0.75 mm MPRAGE (358 against
380), which moved the GM/WM boundary 0.18 mm outward and made WM 9% larger
than in the label of ``mri_simulate.m``; with the GM mean of the mixture the
boundaries of the two agree to 0.04 mm.  CSF and WM keep LAS's own estimates,
medians over the voxels the first label map calls pure; ``mri_simulate.m``
prefers a median for WM as well, so that white matter hyperintensities do not
pull that anchor down.
"""

from __future__ import annotations

import itertools
import os

import nibabel as nib
import numpy as np

from . import unified
from ._volume import grid_voxel_size

#: Order of the tissue fractions, and their values in the label map.
TISSUES = ("CSF", "GM", "WM")

#: Lowest value of the normalised image inside the brain.  0 is what lies
#: outside of it, and has no fractions.
DARKEST = 0.01

#: Voxel size in mm of the grid the anatomy is made on.
VOXEL = 0.5

#: Voxels of that grid kept beyond the part of the scan the working grid covers.
MARGIN = 4

#: The spaces the anatomy can be made in.
SPACES = ("scan", "template")


def scan_grid(image_affine, image_shape, cover_affine, cover_shape, world, voxel: float = VOXEL) -> tuple:
    """The grid of the scan at *voxel* mm, along its own axes and in its own millimetres.

    The fine voxels start at the first face of the field of view of the
    scan, so a scan voxel whose size is a whole multiple of *voxel* is a
    whole number of fine voxels.  They cover the part of the scan that the
    working grid of T1Prep covers, and :data:`MARGIN` voxels more: beyond it
    the segmentation has no templates.  A header whose axes are not at right
    angles gets a grid that is, through the same first fine voxel; its
    extent is measured along its own axes, so it still holds all that the
    working grid covers of the field of view.

    Args:
        image_affine, image_shape: The scan in RAS order.
        cover_affine, cover_shape: The working grid, in template millimetres.
        world: Scan millimetres to template millimetres.
        voxel: Voxel size of the grid in mm.

    Returns:
        ``(affine, shape)``: the voxel-to-world matrix of the grid, in the
        millimetres of the scan, and its shape.
    """
    mat = np.asarray(image_affine, dtype=np.float64)
    zooms = np.sqrt((mat[:3, :3] ** 2).sum(0))
    step = voxel / zooms                                  # scan voxels per fine voxel
    linear = mat[:3, :3] @ np.diag(step)                  # a fine voxel along the axes of the scan, in mm
    u, _, vt = np.linalg.svd(linear / voxel)
    if not np.allclose(u @ vt, linear / voxel, atol=1e-6):
        linear = (u @ vt) * voxel                         # sheared: at right angles
    base = np.eye(4)                                      # the first fine voxel at the first corner of the scan
    base[:3, :3] = linear
    base[:3, 3] = (mat @ np.append(-0.5 + 0.5 * step, 1.0))[:3]
    to_base = np.linalg.inv(base)

    def faces(to_mm, shape):
        """The corners of a grid, as faces of the fine voxels: 0 is the first face, n the face after voxel n-1."""
        corners = np.array(list(itertools.product(*[(-0.5, n - 0.5) for n in shape[:3]])))
        return (to_base @ to_mm @ np.c_[corners, np.ones(len(corners))].T).T[:, :3] + 0.5

    view = faces(mat, image_shape)
    covered = faces(np.linalg.inv(np.asarray(world, dtype=np.float64)) @ np.asarray(cover_affine, dtype=np.float64),
                    cover_shape)
    low = np.maximum(covered.min(0), view.min(0))
    high = np.minimum(covered.max(0), view.max(0))
    if np.any(high <= low):
        raise ValueError("the scan does not overlap the working grid: is the registration right?")
    first = np.maximum(np.floor(low).astype(int) - MARGIN, np.floor(view.min(0) + 1e-6).astype(int))
    last = np.minimum(np.ceil(high).astype(int) + MARGIN, np.ceil(view.max(0) - 1e-6).astype(int))
    affine = base.copy()
    affine[:3, 3] = base[:3, 3] + linear @ first
    return affine, tuple(int(n) for n in last - first)


def _in_storage_order(data: np.ndarray, affine: np.ndarray, stored) -> nib.Nifti1Image:
    """A volume in RAS order as an image on the grid the scan is stored on.

    Args:
        data: (X, Y, Z) volume in the order of ``nib.as_closest_canonical``.
        affine: Its voxel-to-world matrix.
        stored: The image as it was loaded; its storage order and affine are
            taken.

    Returns:
        The volume with the axes and directions of *stored*, and the NIfTI
        code of the world its affine maps to (:func:`world_code`).
    """
    there = nib.orientations.io_orientation(stored.affine)
    here = nib.orientations.io_orientation(affine)
    data = nib.orientations.apply_orientation(data, nib.orientations.ornt_transform(here, there))
    image = nib.Nifti1Image(np.ascontiguousarray(data), stored.affine)
    image.set_sform(stored.affine, code=world_code(stored))
    return image


def world_code(stored) -> int:
    """The NIfTI code of the world the affine of an image maps to.

    That of the sform if it has one, else that of the qform, which is the
    order in which nibabel takes the affine from them; 1 (scanner) for an
    image that has neither, or no NIfTI header.
    """
    header = getattr(stored, "header", None)
    for field in ("sform_code", "qform_code"):
        try:
            code = int(header[field])
        except (TypeError, KeyError, ValueError):
            continue
        if code > 0:
            return code
    return 1


def fractions_from_label(label: np.ndarray) -> np.ndarray:
    """Triangular decomposition of a label map into CSF, GM and WM.

    ``1 - min(1, |label - c|)`` for c = 1, 2, 3, divided by their sum, as
    ``mri_simulate.m`` does it.  Between two tissues the fractions are their
    linear mixture.  Below 1 and above 3 only one fraction is left, and the
    division makes it 1: a brain voxel darker than CSF is CSF, one brighter
    than WM is WM.  From 4 on, and at 0, all fractions are zero: such a voxel
    is not brain, and the synthesis keeps the image there.  Inside the brain
    this happens to the brightest vessels, which :mod:`t1sim.cleanup` makes
    CSF; :func:`segment` keeps the darkest voxels of the brain above 0.

    Args:
        label: (X, Y, Z) array on the scale CSF = 1, GM = 2, WM = 3.

    Returns:
        (X, Y, Z, 3) float32, in the order of :data:`TISSUES`.
    """
    label = np.asarray(label, dtype=np.float32)
    out = np.empty(label.shape + (3,), dtype=np.float32)
    for k in range(3):
        np.subtract(label, k + 1, out=out[..., k])
        np.abs(out[..., k], out=out[..., k])
        np.clip(1 - out[..., k], 0, 1, out=out[..., k])
    total = out.sum(axis=-1, keepdims=True)
    np.divide(out, total, out=out, where=total > 0)
    return out


def label_from_fractions(fractions: np.ndarray) -> np.ndarray:
    """The label map of tissue fractions: CSF + 2 GM + 3 WM."""
    return fractions[..., 0] + 2 * fractions[..., 1] + 3 * fractions[..., 2]


def tissue_means(params: dict) -> dict:
    """Intensity of CSF, GM and WM in the bias-corrected image.

    Read from the mixture of Gaussians of the unified segmentation
    (``params`` of ``cat_surf.vol_unified_seg``), as ``mri_simulate.m`` reads
    them from SPM's: for GM and WM the mean of their Gaussians weighted by
    the mixing proportions, for CSF its darkest Gaussian -- a second CSF
    Gaussian regularly covers GM, and their mean would be far too bright.

    Args:
        params: ``lkp`` (class of every Gaussian, 0-based in the order of
            ``classes``), ``mg`` (mixing proportions) and ``mn`` (means).

    Returns:
        ``{"CSF": ..., "GM": ..., "WM": ...}``.
    """
    lkp = np.asarray(params["lkp"])
    mg = np.asarray(params["mg"], dtype=np.float64)
    mn = np.asarray(params["mn"], dtype=np.float64)
    classes = list(params["classes"])
    means = {}
    for tissue in TISSUES:
        of_class = lkp == classes.index(tissue)
        if not of_class.any():
            raise ValueError(f"the segmentation has no Gaussian for {tissue}")
        if tissue == "CSF":
            means[tissue] = float(mn[of_class].min())
        else:
            means[tissue] = float(np.sum(mg[of_class] * mn[of_class]) / np.sum(mg[of_class]))
    return means


def segment(t1, template_dir=None, verbose: bool = False, deformation: bool = False,
            space: str = "scan") -> dict:
    """Label map, tissue fractions and corrected image of a real T1w scan.

    Args:
        t1: The scan, a file name or a nibabel image, in any storage order.
        template_dir: Folder with the six-class shooting templates
            (:data:`t1sim.unified.TEMPLATES`); default: those of T1Prep, which
            downloads them once.
        verbose: Print the stages of the segmentation.
        deformation: Also return the deformation to the templates, which
            :mod:`t1sim.atlas` needs to bring an atlas onto the grid.
        space: ``"scan"``: the anatomy is made on the scan at 0.5 mm, along
            its own axes and in its millimetres (:func:`scan_grid`).
            ``"template"``: on T1Prep's working grid, affinely registered to
            MNI152NLin2009cAsym.

    Returns:
        A dict, all volumes on the RAS-ordered grid of the anatomy (``grid``):

        - ``label``: (X, Y, Z) float32, 0 outside the brain, CSF = 1, GM = 2,
          WM = 3 with partial volumes in between;
        - ``fractions``: (X, Y, Z, 3) float32, CSF, GM and WM
          (:func:`fractions_from_label` of the normalised image).  They sum
          to 1 in the brain, except in voxels of 4 or more in ``normalised``,
          the brightest vessels, where they are 0;
        - ``normalised``: (X, Y, Z) float32, the LAS-normalised brain on the
          scale of the label, up to 5 for what is brighter than WM; its 2 is
          the GM mean of the mixture (``means["GM"]``);
        - ``corrected``: the denoised and bias-corrected scan, whole head;
        - ``mask``: the brain mask, boolean;
        - ``means``: :func:`tissue_means`, on the scale of ``corrected``;
        - ``grid``: the grid of the anatomy as an image, its matrix in the
          millimetres of its *space*: those of the scan, or of the template;
          ``space``: which;
        - ``template_affine``: the voxel-to-world matrix of the grid in
          template millimetres; ``template_grid``: ``{"shape", "affine"}``
          of T1Prep's working grid, on which images in template space are
          written;
        - ``world``: the affine registration, from the millimetres of the
          scan to those of the template; ``native_mat`` and
          ``native_shape``: voxel-to-world matrix and shape of the scan in
          RAS order;
        - ``scan``: the denoised scan as an image on its own grid, in the
          storage order of the input.  ``simulate.acquire(grid="scan")``
          writes onto that grid and takes from it what the scan shows beyond
          the working grid;
        - ``params``: the parameters the segmentation estimated;
        - with *deformation*: ``iy``, (X, Y, Z, 3) float32, for every voxel
          the template voxel it maps to (0-based, NaN where undefined), and
          ``template_mat``, the voxel-to-world matrix of the templates.
    """
    if space not in SPACES:
        raise ValueError(f"space is 'scan' or 'template', not {space!r}")
    cat_surf = unified.cat_surf()

    stored = nib.load(os.fspath(t1)) if isinstance(t1, (str, os.PathLike)) else t1
    # RAS storage order: SANLM and the estimation follow the stored lattice
    image = nib.as_closest_canonical(stored)
    raw = np.nan_to_num(np.squeeze(image.get_fdata(dtype=np.float32)))
    if raw.ndim != 3:
        raise ValueError(f"the scan must be a single 3-D volume, not {raw.shape}")
    denoised = np.asarray(cat_surf.vol_sanlm(raw), dtype=np.float32)
    scan = _in_storage_order(denoised, image.affine, stored)

    templates, template_mat = unified.load_templates(template_dir)
    world, skullstripped = unified.register(raw, image.affine, templates, template_mat, verbose=verbose)
    working_affine, working_shape = unified.working_grid(templates[0].shape, template_mat)
    if space == "scan":
        affine, shape = scan_grid(image.affine, raw.shape, working_affine, working_shape, world)
        in_scan, template_affine = affine, world @ affine
    else:
        affine, shape = working_affine, working_shape
        in_scan, template_affine = np.linalg.inv(world) @ affine, affine
    data = unified.on_grid(denoised, raw, image.affine, in_scan, shape)
    seg = unified.segment(data, template_affine, templates, template_mat, skullstripped=skullstripped,
                          deformation=deformation, verbose=verbose)
    del data, templates
    mask = unified.brain_mask(seg.pop("prob"))
    corrected = np.nan_to_num(seg["corrected"]).astype(np.float32, copy=False)
    means = tissue_means(seg["params"])
    # Pure GM is where the mixture has it; CSF and WM (0) are left to LAS, which
    # measures its millimetres on the grid of the anatomy
    las = cat_surf.vol_las(
        np.where(mask, corrected, 0), np.where(mask, seg["label"], 0), tuple(grid_voxel_size(affine)),
        peaks=(0.0, means["GM"], 0.0), hold_peaks=True, strength=1.0, verbose=int(verbose))["las"]
    normalised = 3.0 * np.asarray(las, dtype=np.float32)
    # A brain voxel as dark as the background would get no fractions: it is CSF
    np.maximum(normalised, DARKEST, out=normalised)
    normalised[~mask] = 0.0

    fractions = fractions_from_label(normalised)
    maps = {"iy": seg["iy"], "template_mat": np.asarray(template_mat, dtype=np.float64)} if deformation else {}
    return {
        **maps,
        "label": label_from_fractions(fractions),
        "fractions": fractions,
        "normalised": normalised,
        "corrected": corrected,
        "mask": mask,
        "means": means,
        "grid": nib.Nifti1Image(np.broadcast_to(np.uint8(0), shape), affine),
        "space": space,
        "template_affine": template_affine,
        "template_grid": {"shape": working_shape, "affine": working_affine},
        "world": world,
        "native_mat": np.asarray(image.affine, dtype=np.float64),
        "native_shape": raw.shape,
        "scan": scan,
        "params": seg["params"],
    }
