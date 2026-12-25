# Development

Part of the [documentation of t1sim](../README.md#documentation).

## Layout of the repository

| Path | Contents |
| --- | --- |
| `src/t1sim/simulate.py` | The pipeline (`ground_truth`, `acquire`, `write`) and the command line |
| `src/t1sim/frontend.py` | The front end: a scan becomes a label map and tissue fractions |
| `src/t1sim/atlas.py` | Atlases and other maps of the template space on the grid of the anatomy |
| `src/t1sim/cleanup.py` | Vessels, dura and periventricular partial volume in the ground truth |
| `src/t1sim/anatomy.py` | Cortical thickness and atrophy |
| `src/t1sim/synthesis.py` | The image of tissue fractions |
| `src/t1sim/artefacts.py` | Contrast, bias field, voxel size, noise |
| `src/t1sim/kspace.py` | Movement artefacts and ringing |
| `src/t1sim/bids.py` | Names, folders and sidecars of the outputs |
| `src/t1sim/phantom.py` | The geometric thickness phantom and its evaluation |
| `src/t1sim/models.py` | Download and check of the model files, for a T1Prep before 0.9.7 |
| `src/t1sim/_volume.py` | Smoothing, distances and morphology in mm, shared by the modules |
| `tests/` | Tests of all modules |
| `docs/` | Documentation of `t1sim`, its figures and the script that makes them |
| `models/` | The model files, once downloaded; ignored by git |
| `matlab/` | The MATLAB tools with their own documentation in `matlab/docs/` |
| `pyproject.toml` | Packaging; the version is `t1sim.__version__` |

## What t1sim takes from other packages

`t1sim` does not copy the segmentation or the vessel detection; it imports them where they are needed:

| Function | Package | Used in | For |
| --- | --- | --- | --- |
| `cat_surf.vol_sanlm` | cat-surf | `frontend` | Denoising |
| `t1prep.unified_seg` (`segment`, `affine_registration`, `unified_templates`, `default_working_grid`, `brain_mask`, `working_grid_maps`) | T1Prep | `frontend` | Unified segmentation on the grid of the anatomy, its affine registration beforehand, brain mask, deformation |
| `t1prep.apply_LAS` | T1Prep | `frontend` | Local intensity normalisation |
| `t1prep.vessels` (`vessel_weight`, `blood_vessel_prior`, `protected_regions`) | T1Prep | `cleanup` | Vessel detection |
| `t1prep.templates` (`folder`), up to T1Prep 0.9.7 `t1prep.utils.TEMPLATE_PATH_T1PREP` | T1Prep | `atlas` | The folder of the atlases |
| `cat_surf.vol_dilate_geodesic` | cat-surf | `cleanup` | Growth through the tissue |
| `cat_surf.vol_thickness_pbt` | cat-surf | `phantom` | Optional: a thickness measure to evaluate |
| torch | torch | `kspace`, `anatomy` | FFT and resampling of the movement, deformations |

These packages are imported where they are needed and not when `t1sim` is: inside the functions of `frontend`, `cleanup`, `atlas`, `anatomy` and `phantom`, and for `kspace`, which needs torch throughout, when `simulate.acquire` is asked for movement or ringing. The rest of the package works without them.

## Tests

```bash
python -m unittest discover tests
```

Neither the model files nor a real scan are used. The download is tested with local files through a `file://` URL, the front end with stand-ins for the denoising, the segmentation and LAS, and everything else on small made-up objects: a ball of white matter in a shell of cortex for the anatomy, the cleanup and the pipeline. In the tests of the pipeline the atlas is a file or a stand-in, and what the cleanup detects is given, so that they need no T1Prep. The tests of the dura and of the bright vessels need cat-surf, and those of the deformations and of the movement need torch.

Stand-ins do not notice when T1Prep changes: T1Prep 0.9.7 renamed its shooting templates, which broke every simulation from a scan while all of these tests passed. `tests/test_t1prep_contract.py` therefore checks the installed T1Prep for the names and arguments `t1sim` uses. It segments nothing, and it is skipped where T1Prep is missing, so run the tests in an environment that has it before relying on a new T1Prep.

What the real chain does to a real scan is in the measurements of the other pages. Those are not automated and not reproducible from the repository: the scans and the scripts are not part of it.

## Figures

`docs/make_figures.py` makes the figures of the documentation from a real scan, all of them with `t1sim` itself:

```bash
python docs/make_figures.py --scan sub-01_T1w.nii.gz --cache slices.npz
```

| Option | Meaning |
| --- | --- |
| `--scan` | The T1w scan the front end runs on |
| `--cache` | Keeps the slices in this file, so that a change of the layout does not run the simulation again (about six minutes) |
| `--out` | Where the figures go (`docs/`) |

It needs matplotlib and scipy in addition to the front end.

| Figure | Shows |
| --- | --- |
| `docs/t1sim-scheme.png` | The path from the scan to the simulated image and to its ground truth |
| `docs/t1sim-frontend.png` | What `frontend.segment` returns: an axial slice and an enlarged detail of each volume |
| `docs/t1sim-examples.png` | A bias field on the whole slice, one detail of the anatomy under every other artefact, and an atrophy with the change of the ground truth |
| `docs/t1sim-scan-grid.png` | The default output on the grid of the scan, next to the scan and with its ground truth |
