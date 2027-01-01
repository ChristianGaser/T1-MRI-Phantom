# White matter hyperintensities

Part of the [documentation of t1sim](../README.md#documentation).

In a T1w scan a white matter hyperintensity is as dark as grey matter, and the [fractions](frontend.md#how-the-fractions-are-made) are made from the intensities. So the front end calls the lesions of an old brain grey matter, and so does the ground truth. `t1sim.lesions` finds them and makes them white matter.

- [Options](#options)
- [How they are found](#how-they-are-found)
- [Measured](#measured)
- [Limits](#limits)

## Options

```python
truth = simulate.ground_truth(scan, lesions="fill")
```

```bash
t1sim sub-01_T1w.nii.gz --lesions fill
```

| `lesions` | Ground truth | Image | For |
| --- | --- | --- | --- |
| `"keep"` (default) | Grey matter | Shows them | Young brains; as before |
| `"label"` | White matter | Shows them | A test whether a segmentation takes lesions for grey matter; the [training](training.md) |
| `"fill"` | White matter | White matter | An anatomy without lesions, e.g. to add others. `closeWMHholes` of `mri_simulate.m` is for this |

The names of the files say `WmhLabelled` or `WmhFilled`, and the sidecar holds the volume of the lesions and how much of it was grey matter (`WhiteMatterHyperintensities`). `truth["lesions"]` is the mask. A [thickness](anatomy.md#cortical-thickness) is made on the anatomy without lesions, which would be cortex to it.

The [bank](training.md) of the training uses `"label"`. There the lesions are a tissue of their own, `WMH`: it has an intensity in every contrast, bright in a FLAIR, and the networks learn that it is white matter.

## How they are found

A lesion and the cortex cannot be told apart by their intensity. What differs is how they are connected.

1. Everything darker than white matter (label below 2.6) is grown from the CSF around the brain for 6 mm along the tissue. That is cortex.
2. From there it goes on without a limit through everything as dark as grey matter (below 2.5). The sulci of young brains are closed, and the cortex at their bottom can be centimetres away from any CSF that is seen.
3. What is dark and was not reached is a lesion, if the map of hyperintensities of CAT's templates (`cat_wmh`) gives it a chance of at least 0.1. Where it gives 0.3 and more, step 2 does not count, so lesions that touch the cortex are found there.
4. From this core the lesion grows by up to 2 mm into the paler tissue around it (below 2.9).

Ventricles and deep nuclei are no way for the growth, so lesions at a ventricle are found too. Left out are the deep nuclei with 1.5 mm around them, the hippocampus, the brainstem and the cerebellum, the choroid plexus, the thin layer around the ventricles that mixes CSF and white matter, which the [cleanup](cleanup.md) decomposes, and cores of less than 20 mm3.

It takes about 10 s. `matlab/mri_simulate.m` uses the partitioning of CAT12 instead, which does not exist outside of MATLAB; the two were not compared.

## Measured

All numbers are ml of the subject, of anatomies made on the scan. "Grey matter" in a lesion is the fraction of grey matter the label map has there. Two brains without lesions (A, B), one with inserted (A) and one with real lesions (a) were used to choose the method and its settings; the others were looked at with the settings fixed, g also with a version before step 2.

**Brains without lesions.** Whatever is filled here is wrong.

| Brain | Grey matter | Filled by mistake | Of that in the cortex |
| --- | --- | --- | --- |
| A, 33 years | 493 | 0.6 | 0.0 |
| B, 25 years | 664 | 0.9 | 0.0 |
| C, 31 years, 1.5 T | 680 | 0.6 | 0.0 |

B is why step 2 exists. With the 6 mm alone 9.6 ml were filled, 3 ml of them in the cortex: the bottom of closed sulci.

**Lesions put into these three scans.** They were darkened in the scan itself, in the white matter, at the ventricles and below the cortex, before the whole front end ran. So the truth is known: the label of the same scan without them.

| Brain | Lesions | Grey matter in them | After filling | Truth | Where the atlas has 0.3 or more | Elsewhere | Taken outside of the lesions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 19.2 | 11.8 | 6.6 | 0.4 | 6.3, then 1.3 | 5.5, then 5.2 | 1.0 |
| B | 7.6 | 3.3 | 0.5 | 0.2 | 2.4, then 0.2 | 0.9, then 0.3 | 1.2 |
| C | 28.9 | 21.4 | 12.8 | 0.5 | 10.2, then 1.9 | 11.2, then 10.9 | 1.1 |

**Real lesions**, of people of 78 and 79 years from the Precision Aging Network ([ds007522](https://openneuro.org/datasets/ds007522)). The reference is what is bright on their FLAIR, which the method does not see, after a rigid registration to the T1w scan.

| Brain | Lesions on the FLAIR | Grey matter in them | After filling | Where the atlas has 0.3 or more | Elsewhere | Taken outside of them | Of that in the cortex |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a | 11.6 | 6.6 | 2.5 | 4.9, then 1.0 | 1.7, then 1.5 | 0.5 | 0.0 |
| b | 41.9 | 11.8 | 3.9 | 10.1, then 2.3 | 1.7, then 1.5 | 0.4 | 0.0 |
| c | 12.0 | 7.0 | 2.8 | 6.2, then 2.0 | 0.8, then 0.8 | 0.8 | 0.0 |
| d | 16.8 | 9.7 | 3.8 | 7.5, then 1.7 | 2.2, then 2.1 | 0.7 | 0.0 |
| e | 6.9 | 4.2 | 2.1 | 2.8, then 0.8 | 1.4, then 1.4 | 0.2 | 0.0 |
| f, hardly any lesions | 2.6 | 1.9 | 1.4 | 0.5, then 0.1 | 1.4, then 1.3 | 0.3 | 0.0 |
| g, hardly any lesions | 1.3 | 1.0 | 1.0 | 0.2, then 0.2 | 0.8, then 0.8 | 0.2 | 0.0 |

- **In the brains with lesions a half to two thirds of the false grey matter goes** (a to e: 49 to 67%). Where the atlas has 0.3 or more it is 68 to 80%, and 79 to 92% of the inserted lesions; most of the false grey matter of b to e lies there (67 to 89%).
- **Elsewhere a lesion that touches the cortex stays**, because nothing tells it from the bottom of a sulcus. Brain C shows what that means with many lesions in unusual places.
- **The cortex is left alone**: at most 0.1 ml of it was taken in any brain.
- **The front end already evens out much.** The worst case has 42 ml of lesions on the FLAIR and 11.8 ml of false grey matter in them, 2.4% of all grey matter: the local intensity normalisation brightens wide lesions.
- **Part of what stays is no lesion.** The FLAIR is bright in the septum between the ventricles and in their lining as well.


## Limits

- **Pale lesions stay.** A lesion whose label is above 2.6 has no core and is not filled. It counts for little: at a label of 2.8 a fifth of it is grey matter. The lesions `mri_simulate.m` adds are of this kind. They are put on top of the white matter, so their intensity is the mean of white matter and grey matter, and after the front end their label was 2.86 (strength 4, one image): 0.02 of 8.9 ml are below 2.6, and none was filled. Real lesions are darker, so a validation with added lesions of that kind says little about real ones.
- **Lesions next to the cortex** are found only where the atlas expects lesions.
- **Lacunes**, which are as dark as CSF, are not touched.
- **The FLAIR is no truth either.** What is bright on it is set by a threshold, and no one has marked the lesions by hand.
- **A few brains.** One study gave all the real lesions.
