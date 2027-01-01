# Installation

Part of the [documentation of t1sim](../README.md#documentation).

## Requirements

- Python 3.9 or newer.
- For the package itself: numpy, scipy and nibabel, which pip installs with it. This is enough for the geometric phantom and the image-domain artefacts.
- For everything that starts from a real scan (the extra `frontend`):
  - [cat-surf](https://pypi.org/project/cat-surf/) 1.2.10 or newer: the SANLM filter, the unified segmentation, the local intensity normalisation (LAS), the detection of blood vessels and the growth through the tissue.
  - [T1Prep](https://github.com/ChristianGaser/T1Prep) 0.10.0 or newer, for the templates of the segmentation and the atlases. T1Prep downloads and checks them; nothing else of it is used.
  - torch, which runs the movement artefacts and the deformations.

- For the [training of the networks](training.md) (the extra `train`): all of the above, Python 3.11 or newer, [tinygrad](https://github.com/tinygrad/tinygrad) in the version T1Prep pins, and matplotlib.

Without them `t1sim` can be imported, but `frontend.segment` stops with an error that names what is missing.

## Installing

`t1sim` is not on PyPI yet. Install it from a clone of the repository:

```bash
git clone https://github.com/ChristianGaser/T1-MRI-Phantom.git
cd T1-MRI-Phantom
pip install -e ".[frontend]"     # with the front end
pip install -e ".[train]"        # with the training of the networks
pip install -e .                 # or with neither
```

## Templates and atlases

The unified segmentation takes its tissue priors from five shooting templates with six classes (GM, WM, CSF, bone, soft tissue, air). `frontend.segment` uses those of the installed T1Prep, so the ground truth is made with the priors T1Prep itself segments with. T1Prep downloads them on the first run, together with the atlases, and keeps them in its own folder.

**The ground truth of a scan depends on the versions** of the templates, of cat-surf and of `t1sim`, which holds the setting of the segmentation (`t1sim.unified.SETTINGS`). Three versions of T1Prep, which held that setting then, gave on one scan (IXI199):

| T1Prep | CSF | GM | WM |
| --- | --- | --- | --- |
| 0.9.6 | 372.5 ml | 573.1 ml | 516.7 ml |
| 0.9.7 (other templates) | 378.5 ml | 577.2 ml | 516.8 ml |
| 0.9.8 (also a smoother bias field) | 378.2 ml | 587.6 ml | 512.2 ml |

From T1Prep 0.10.0 on, and in `t1sim` now, the local intensity normalisation is CAT-Surface's. On another scan, of 1 mm, it moved the boundary between CSF and GM: before the cleanup the ground truth holds 300 / 550 / 485 ml of CSF / GM / WM, against 328 / 523 / 483 ml with T1Prep 0.9.10. Rendered again, the two are about equally far from the scan (RMS 4.2% and 4.0% of the intensity of WM).

Make all images of a study with one set of versions. The measurements in this documentation were not: most were made with T1Prep before 0.9.7, those of the [cleanup](cleanup.md#measured) with T1Prep up to 0.9.10, and those of the [hyperintensities](lesions.md#measured) later.
