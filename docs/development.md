# Development

Part of the [documentation of t1sim](../README.md#documentation).

## Layout of the repository

| Path | Contents |
| --- | --- |
| `src/t1sim/simulate.py` | The pipeline: `ground_truth`, `acquire`, and `simulate` for all of it |
| `src/t1sim/output.py` | The files of a simulation: `write`, which `simulate` has as well |
| `src/t1sim/cli.py` | The command line `t1sim` |
| `src/t1sim/frontend.py` | The front end: a scan becomes a label map and tissue fractions |
| `src/t1sim/unified.py` | The unified segmentation of cat-surf on the grid of the anatomy, and its setting |
| `src/t1sim/atlas.py` | Atlases and other maps of the template space on the grid of the anatomy |
| `src/t1sim/cleanup.py` | Vessels, dura and periventricular partial volume in the ground truth |
| `src/t1sim/lesions.py` | White matter hyperintensities: finding and filling them |
| `src/t1sim/anatomy.py` | Cortical thickness and atrophy |
| `src/t1sim/synthesis.py` | The image of tissue fractions |
| `src/t1sim/artefacts.py` | Contrast, bias field, voxel size, noise |
| `src/t1sim/kspace.py` | Movement artefacts and ringing |
| `src/t1sim/bids.py` | Names, folders and sidecars of the outputs |
| `src/t1sim/phantom/` | The geometric thickness phantom: `build.py` makes it, `evaluate.py` checks it and scores a thickness measure on it |
| `src/t1sim/_volume.py` | Smoothing, distances, morphology in mm, and matrices of grids, shared by the modules |
| `src/t1sim/training/` | The training of T1Prep's networks, see [Training the networks](training.md#what-this-adds-to-t1sim) for its modules |
| `tests/` | Tests of all modules |
| `docs/` | Documentation of `t1sim`, its figures and the script that makes them |
| `matlab/` | The MATLAB tools with their own documentation in `matlab/docs/` |
| `pyproject.toml` | Packaging; the version is `t1sim.__version__` |

## What t1sim takes from other packages

`t1sim` does not copy the segmentation or the vessel detection; it imports them where they are needed:

| Function | Package | Used in | For |
| --- | --- | --- | --- |
| `cat_surf.vol_sanlm` | cat-surf | `frontend` | Denoising |
| `cat_surf.vol_unified_seg` | cat-surf | `unified` | Affine registration and unified segmentation, with the deformation |
| `cat_surf.vol_bspline_sample` | cat-surf | `unified` | The scan on the grid of the anatomy |
| `cat_surf.vol_las` | cat-surf | `frontend` | Local intensity normalisation |
| `cat_surf.vol_vessels` | cat-surf | `cleanup` | Vessel detection |
| `t1prep.templates` (`folder`) | T1Prep | `atlas` | The folder of the templates and the atlases |
| `cat_surf.vol_dilate_geodesic` | cat-surf | `cleanup`, `lesions` | Growth through the tissue |
| `cat_surf.vol_thickness_pbt` | cat-surf | `phantom` | Optional: a thickness measure to evaluate |
| torch | torch | `kspace`, `anatomy` | FFT and resampling of the movement, deformations |
| `t1prep.nn` (`architectures`, `backends`, `weights`, `network`) | T1Prep | `training` | The networks that are trained, and their files |
| tinygrad | tinygrad | `training.engine` | Gradients and the GPU |

These packages are imported where they are needed and not when `t1sim` is: inside the functions of `unified`, `cleanup`, `lesions`, `atlas`, `anatomy` and `phantom`, and for `kspace`, which needs torch throughout, when `simulate.acquire` is asked for movement or ringing. The rest of the package works without them.

## Tests

```bash
python -m unittest discover tests
```

Neither the templates nor a real scan are used. The front end is tested with a stand-in for cat-surf, and everything else on small made-up objects: a ball of white matter in a shell of cortex for the anatomy, the cleanup and the pipeline. In the tests of the pipeline the atlas is a file or a stand-in, and what the cleanup detects is given, so that they need no T1Prep. The tests of the dura and of the bright vessels need cat-surf, and those of the deformations and of the movement need torch.

The tests of the training (`tests/test_training_*.py`) use a made-up head (`tests/training_toys.py`) and small networks. `test_training_tasks.py` lets libCAT call back with the input of every network and compares it with that of the training, so a change of `CAT_BrainNet.c` shows there. `test_training_engine.py` needs tinygrad and T1Prep, and takes torch as an independent check of the gradients.

Stand-ins do not notice when the packages change: T1Prep 0.9.7 renamed its shooting templates and 0.10.0 its vessel detection, which broke every simulation from a scan while all of these tests passed. `tests/test_t1prep_contract.py` therefore checks the installed cat-surf and T1Prep for the names and arguments `t1sim` uses. It segments nothing, and it is skipped where they are missing, so run the tests in an environment that has them before relying on a new version.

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
