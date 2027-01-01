"""The files of a simulation: the image, its ground truth and their sidecars.

:func:`write` names them after BIDS (:mod:`t1sim.bids`) and stores them.  The
names do not hold every setting, so the sidecars record what a file was made
with, and a file that was made with other settings is not replaced.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from . import bids, frontend
from ._volume import grid_voxel_size

#: What the names of the files say about the white matter hyperintensities.
_LESION_TAGS = {"label": "WmhLabelled", "fill": "WmhFilled"}


def _image_settings(truth: dict, acquired: dict, settings: dict) -> dict:
    """What an image is made with, as far as its name does not hold it.

    Args:
        truth, acquired: See :func:`write`.
        settings: Those of the ground truth.

    Returns:
        The settings of the acquisition and of the anatomy.  The image
        shows what the cleanup corrects, so that does not count, unless
        the anatomy was changed after it.
    """
    settings = {**settings, **acquired["settings"]}
    if not settings["Atrophy"]:
        settings.pop("Cleanup")
    return settings


def _refuse_another_simulation(path: Path, settings: dict, record: str, what: str, loss: str = "") -> None:
    """Stop before a file of another simulation is replaced.

    The names do not hold every setting.  Images that differ in the
    acquisition alone share the files of one ground truth: replacing it
    with one of another grid or another cleanup would leave the images that
    are already there with a ground truth that is not theirs.  An image of
    another bias field or another movement would be lost.

    Args:
        path: The file that is about to be written.
        settings: What it is made with.
        record: The entry of its sidecar that holds them.
        what, loss: What it is, and who would miss it, for the message.
    """
    if not path.is_file():
        return
    known = (bids.read_sidecar(path) or {}).get(record)
    if known is None:                                   # written without this record: the grid at least
        if tuple(nib.load(str(path)).shape) != tuple(settings["Shape"]):
            raise FileExistsError(f"{path} exists on another grid; write to another folder")
        return
    new = bids.as_json(settings)
    differing = sorted(key for key in set(known) | set(new) if known.get(key) != new.get(key))
    if differing:
        raise FileExistsError(f"{path} is {what} of another simulation of this scan (it differs in "
                              f"{', '.join(differing)}){loss}: write to another folder (out_dir)")


def write(truth: dict, acquired: dict, out_dir=None, derivatives: bool = True,
          save_bias: bool = False, save_jacobian: bool = True, compress: bool = True) -> dict:
    """Store an acquisition and its ground truth.

    Args:
        truth, acquired: Results of :func:`t1sim.simulate.ground_truth` and
            :func:`t1sim.simulate.acquire`.
        out_dir: Folder of the outputs; default: see
            :func:`t1sim.bids.output_folder`.
        derivatives: Used when *out_dir* is None.
        save_bias: Also write the bias field, as ``..._desc-<tags of the
            image>Biasfield_T1w``.
        save_jacobian: Also write the Jacobian determinant of an atrophy.
        compress: Write ``.nii.gz``; False: ``.nii``.

    Returns:
        The files that were written: ``{"T1w": ..., "dseg": ..., "probseg":
        {"CSF": ..., "GM": ..., "WM": ...}, ...}``.

    Raises:
        FileExistsError: The folder holds a ground truth or an image of the
            same name that was made with other settings or on another grid.
    """
    scan = truth["scan"] or "simulation_T1w.nii.gz"
    if out_dir is None:
        folder, pipeline, source = bids.output_folder(scan, derivatives)
    else:
        folder, pipeline, source = Path(out_dir), None, ""
    ext = ".nii.gz" if compress else ".nii"
    affine = acquired["affine"]
    if acquired["parameters"]["Space"] == "scan":
        # as mri_simulate.m names what stays in the space of the scan: no space, and a
        # resolution only if it is not that of the scan
        base = bids.prefix(scan)
        if "AcquisitionVoxelSize" in acquired["parameters"] or acquired["parameters"]["Grid"] != "scan":
            base = f"{bids.prefix(scan, ['res'])}_{bids.resolution_entity(grid_voxel_size(affine))}"
        code = frontend.world_code(truth["scan_image"])
    else:
        base = (f"{bids.prefix(scan, ['space', 'res'])}_space-{bids.SPACE}_"
                f"{bids.resolution_entity(grid_voxel_size(affine))}")
        code = bids.TEMPLATE_CODE
    anat = truth["tags"]
    lesions = truth["settings"].get("Lesions")
    image_desc = acquired["tags"] + anat + _LESION_TAGS.get(lesions, "") or "simu"
    truth_desc = anat + _LESION_TAGS.get(lesions, "") + ("Clean" if truth["cleaned"] else "")
    truth_base = base + (f"_desc-{truth_desc}" if truth_desc else "")
    settings = {**truth["settings"], "Grid": acquired["parameters"]["Grid"],
                "Shape": list(acquired["label"].shape)}
    _refuse_another_simulation(folder / f"{truth_base}_dseg{ext}", settings, "GroundTruthSettings",
                               "the ground truth", ", and the images that belong to it would lose it")
    image_path = folder / f"{base}_desc-{image_desc}_T1w{ext}"
    image_settings = _image_settings(truth, acquired, settings)
    _refuse_another_simulation(image_path, image_settings, "ImageSettings", "the image")
    if pipeline is not None:
        bids.write_dataset_description(pipeline, raw=bool(source))
    common = {"GeneratedBy": [bids.GENERATED_BY]}
    if source:
        common["Sources"] = [source]
    files = {}

    files["T1w"] = bids.save(acquired["image"], affine, image_path, code=code)
    bids.write_sidecar(files["T1w"], {
        **common, "SkullStripped": truth["skullstripped"],
        "SimulationParameters": {**truth["parameters"], **acquired["parameters"]}, "ImageSettings": image_settings})
    # the label map as CAT12 stores it: 16 bit in steps of 1/765
    files["dseg"] = bids.save(acquired["label"], affine, folder / f"{truth_base}_dseg{ext}",
                              scale=1 / 765, dtype=np.int16, code=code)
    bids.write_sidecar(files["dseg"], {
        **common, "Manual": False,
        "Description": "Ground truth partial volume label image. Values are continuous and interpolate "
                       "between the tissue labels, e.g. 2.5 is an equal mixture of GM and WM. The tissue "
                       "fractions it is a view of are the probseg files.",
        "Labels": {"CSF": 1, "GM": 2, "WM": 3}, "SimulationParameters": truth["parameters"],
        "GroundTruthSettings": settings})
    files["probseg"] = {}
    for index, tissue in enumerate(frontend.TISSUES):
        files["probseg"][tissue] = bids.save(
            np.clip(acquired["fractions"][..., index], 0, 1), affine,
            folder / f"{truth_base}_label-{tissue}_probseg{ext}", scale=1 / 255, dtype=np.uint8, code=code)
    if save_bias and acquired["bias"] is not None and acquired["bias"].shape == acquired["image"].shape:
        files["bias"] = bids.save(acquired["bias"], affine,
                                  folder / f"{base}_desc-{acquired['tags'] + anat}Biasfield_T1w{ext}", code=code)
    if save_jacobian and acquired.get("jacobian") is not None:
        files["jacobian"] = bids.save(acquired["jacobian"], affine, folder / f"{truth_base}_jacobian{ext}",
                                      code=code)
        bids.write_sidecar(files["jacobian"], {
            **common,
            "Description": "Jacobian determinant of the deformation that makes the atrophy: the factor by "
                           "which the tissue at a voxel changes its volume, below 1 for a loss. It lies on "
                           "the anatomy BEFORE the atrophy, i.e. on the simulation of this scan without "
                           "atrophy, and not on the label map of the same name, in which that tissue has "
                           "moved by a fraction of a mm.",
            "SimulationParameters": {"Atrophy": truth["parameters"].get("Atrophy")}})
    return files
