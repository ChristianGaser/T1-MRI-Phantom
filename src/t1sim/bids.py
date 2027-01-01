"""Names, folders and sidecars of the outputs, after BIDS.

The scheme is that of ``matlab/mri_simulate.m``, so that tools written for
its output read the output of t1sim as well (``deepmriprep-train`` pairs
every simulated image with its ground truth by these names):

- A file name is the entities of the input, ``space`` and ``res`` of the
  output grid, one ``desc`` label and a suffix.
- The simulated image is a ``T1w``.  Its ``desc`` holds the tags of the
  acquisition (noise, bias field, contrast, movement, ringing) followed by
  the tags of the anatomy (atrophy, thickness).
- The ground truth is a ``dseg`` (the label map; continuous, which its
  sidecar says) and one ``probseg`` per tissue (the fractions).  Their
  ``desc`` holds the tags of the anatomy only, plus ``Clean``: runs that
  differ in the acquisition alone share one ground truth.

BIDS labels are alphanumeric, so a decimal point becomes ``p`` and
everything else that is not a letter or a digit is dropped.

The names do not hold every setting (the strength of the cleanup, the reach
of an atrophy, the output grid), so two simulations can ask for the same
name.  :func:`t1sim.output.write` refuses to replace a ground truth or an
image that was made with other settings.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from . import __version__

GENERATED_BY = {"Name": "t1sim", "Version": __version__}
SPACE = "MNI152NLin2009cAsym"
#: NIfTI code of the coordinates of an image in that space (MNI152).
TEMPLATE_CODE = 4


def label(text) -> str:
    """*text* as a BIDS label: ``p`` for the decimal point, letters and digits only."""
    return re.sub(r"[^a-zA-Z0-9]", "", str(text).replace(".", "p"))


def number(value: float) -> str:
    """A number as short as MATLAB's ``%g`` prints it, as a BIDS label."""
    return label(f"{value:g}")


def thickness_tag(mm) -> str:
    """``Thickness25mm`` for 2.5 mm, ``Thickness15to25mm`` for several values.

    Tenths of a mm, rounded as MATLAB rounds, which is how ``mri_simulate.m``
    and ``thickness_phantom.m`` name their files.  Values less than a tenth
    apart share a name, and so do sets of values with the same extremes.
    """
    tenths = [math.floor(10 * float(value) + 0.5) for value in (mm if hasattr(mm, "__len__") else [mm])]
    if len(tenths) == 1:
        return f"Thickness{tenths[0]:02d}mm"
    return f"Thickness{min(tenths):02d}to{max(tenths):02d}mm"


def strip_extension(name: str) -> str:
    """A file name without ``.nii`` or ``.nii.gz``."""
    for ext in (".nii.gz", ".nii"):
        if name.lower().endswith(ext):
            return name[:-len(ext)]
    return name


def prefix(scan, replaced=()) -> str:
    """The entities of the input that the outputs keep.

    A ``_T1w`` suffix and a ``desc`` entity of the input are dropped; the
    whole name of an input that is not named after BIDS is kept.

    Args:
        scan: The input file.
        replaced: Entities the name of the output gets anew, ``"space"`` or
            ``"res"``: those of the input are dropped as well.
    """
    name = strip_extension(Path(str(scan)).name)
    if name.endswith("_T1w"):
        name = name[:-4]
        for entity in replaced:
            name = re.sub(rf"_{entity}-[a-zA-Z0-9]+", "", name)
        return re.sub(r"_desc-[a-zA-Z0-9]+$", "", name)
    return name


def resolution_entity(voxel) -> str:
    """``res-0p5mm``, or ``res-0p5x0p5x1p5mm`` for voxels that are not isotropic."""
    voxel = [float(f"{v:.2f}") for v in voxel]
    if max(voxel) - min(voxel) < 1e-6:
        return f"res-{number(voxel[0])}mm"
    return "res-" + "x".join(number(v) for v in voxel) + "mm"


def output_folder(scan, derivatives: bool = True) -> tuple:
    """Where the outputs of a scan go.

    Args:
        scan: The input file.
        derivatives: Write into ``derivatives/t1sim-<version>`` of the
            dataset: at the root of a BIDS dataset (the folder above the
            first ``sub-*`` folder), with the folders of subject and session
            kept below it.  For a scan outside a BIDS dataset the
            ``derivatives`` folder lies next to the folder of the scan, and
            the name of that folder is kept below it, so that scans of the
            same name in different folders do not replace each other.
            False: next to the scan.

    Returns:
        ``(folder, pipeline_folder, source)``: the folder of the outputs, the
        folder of the pipeline (None without *derivatives*) and the BIDS URI
        of the scan in the dataset ``raw`` of
        :func:`write_dataset_description` (empty if it is not inside a BIDS
        dataset).
    """
    scan = Path(str(scan)).resolve()
    if not derivatives:
        return scan.parent, None, ""
    pipeline = f"t1sim-{__version__}"
    parts = scan.parent.parts
    subject = next((i for i, part in enumerate(parts) if part.startswith("sub-")), None)
    if subject:
        root = Path(*parts[:subject])
        below = parts[subject:]
        return (root / "derivatives" / pipeline).joinpath(*below), root / "derivatives" / pipeline, \
            "bids:raw:" + "/".join(below + (scan.name,))
    pipeline_folder = scan.parent.parent / "derivatives" / pipeline
    return pipeline_folder / scan.parent.name, pipeline_folder, ""


def write_dataset_description(pipeline_folder, raw: bool = False) -> None:
    """The ``dataset_description.json`` a BIDS derivative needs, unless it is there.

    Args:
        pipeline_folder: The folder of the pipeline (:func:`output_folder`).
        raw: The scans are from the BIDS dataset the folder lies in, which
            gets the name ``raw`` in the URIs of the sidecars.
    """
    path = Path(pipeline_folder) / "dataset_description.json"
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"Name": Path(pipeline_folder).name, "BIDSVersion": "1.8.0",
                                "DatasetType": "derivative", "GeneratedBy": [GENERATED_BY],
                                **({"DatasetLinks": {"raw": "../.."}} if raw else {})}, indent=2))


def as_json(value):
    """*value* as it comes back from a JSON file: to compare with what was written."""
    return json.loads(json.dumps(_plain(value)))


def sidecar_path(image_path) -> Path:
    """The JSON sidecar that belongs to an image."""
    return Path(strip_extension(str(image_path)) + ".json")


def read_sidecar(image_path):
    """The JSON sidecar of an image as a dict, or None if there is none that can be read."""
    try:
        return json.loads(sidecar_path(image_path).read_text())
    except (OSError, ValueError):
        return None


def _plain(value):
    """*value* with numpy types replaced by what json writes."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_sidecar(image_path, content: dict) -> Path:
    """Write the JSON sidecar of an image."""
    path = sidecar_path(image_path)
    path.write_text(json.dumps(_plain(content), indent=2))
    return path


def save(volume: np.ndarray, affine: np.ndarray, path, scale: float = None, dtype=np.float32,
         code: int = TEMPLATE_CODE) -> Path:
    """Write a volume as NIfTI.

    Args:
        volume: The volume.
        affine: Its voxel-to-world matrix.
        path: The file (``.nii.gz`` or ``.nii``).
        scale: Store the volume as integers of *dtype* that are multiplied by
            *scale* when read: 1/255 with uint8 for a fraction, as CAT12
            stores its tissue maps.  None: as *dtype* itself.
        dtype: Type on disk.
        code: NIfTI code of the world the matrix maps to: 4 for the
            template (MNI152), 1 for the scanner, which an image on the grid
            of a scan takes from the scan.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if scale is None:
        data = np.asarray(volume, dtype=dtype)
    else:
        info = np.iinfo(dtype)
        data = np.clip(np.rint(np.asarray(volume, dtype=np.float64) / scale), info.min, info.max).astype(dtype)
    image = nib.Nifti1Image(data, affine)
    image.header.set_data_dtype(dtype)
    if scale is not None:
        image.header.set_slope_inter(scale, 0.0)
    image.header.set_xyzt_units("mm")
    image.set_qform(affine, code=int(code))
    image.set_sform(affine, code=int(code))
    nib.save(image, str(path))
    return path
