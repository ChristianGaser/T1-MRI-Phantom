# Training the networks of T1Prep

Part of the [documentation of t1sim](../README.md#documentation).

`t1sim.training` trains the networks T1Prep runs, deepbet's brain extraction and deepmriprep's segmentation, on images it simulates while it trains. The images are rendered from the tissue fractions of real anatomies in any contrast, as [SynthSeg](https://doi.org/10.1016/j.media.2023.102789) does it from label maps. A network that has seen every contrast has to rely on the anatomy, and segments a T2w image or a FLAIR as it does a T1w one.

- [What this adds to t1sim](#what-this-adds-to-t1sim)
- [Step by step](#step-by-step)
- [The training list](#the-training-list)
- [How long it takes](#how-long-it-takes)
- [Is a deformation of the anatomy useful?](#is-a-deformation-of-the-anatomy-useful)
- [Keeping validation data out](#keeping-validation-data-out)
- [What else a training like this needs](#what-else-a-training-like-this-needs)
- [Contrasts](#contrasts)
- [Augmentations](#augmentations)
- [The tasks](#the-tasks)
- [Adding an augmentation or a tissue](#adding-an-augmentation-or-a-tissue)
- [tinygrad](#tinygrad)
- [What was checked, and what was not](#what-was-checked-and-what-was-not)

For training pairs as files, for the scripts of deepmriprep-train, see [Training data for deepmriprep](training-data.md).

## What this adds to t1sim

`t1sim.simulate` makes one image in seconds to minutes and writes it to disk. A training needs tens of thousands, each another one.

| Part | Module | Does |
| --- | --- | --- |
| Training list | `openneuro` | [484 scans of 116 OpenNeuro datasets](#the-training-list): exclusions, download, checksums |
| Bank | `bank` | Runs the front end once per scan and stores the anatomy, 64 MB each |
| Generator | `generator`, `contrast`, `augment` | An anatomy and a seed become an image and its exact target |
| Tasks | `tasks` | Cuts and scales the image as libCAT does before every network |
| Training | `engine`, `train` | tinygrad; stop and continue; validation with a measure of memorisation |
| Export | `export` | Files T1Prep loads as they are |

![Training images above their targets](t1sim-training.png)

Eight samples for the coarse network, axial and sagittal, each above its target (`t1sim-train preview`).

## Step by step

```bash
pip install -e ".[train]"          # Python 3.11 or newer
```

```bash
t1sim-train overlap /path/to/T1-MRI-Validation --datasets --write my_exclusions.txt
```

```bash
t1sim-train download --exclude my_exclusions.txt --scans data/openneuro
```

```bash
t1sim-train bank --exclude my_exclusions.txt --scans data/openneuro --bank data/bank
```

```bash
t1sim-train preview --task coarse --bank data/bank --out samples.png
```

```bash
t1sim-train benchmark --task coarse
```

```bash
t1sim-train train --task box --bank data/bank --run runs/box
```

```bash
t1sim-train train --task brain --bank data/bank --run runs/brain
```

```bash
t1sim-train train --task coarse_half --bank data/bank --run runs/coarse_half
```

```bash
t1sim-train train --task coarse --init runs/coarse_half --bank data/bank --run runs/coarse
```

```bash
t1sim-train train --task patches --coarse runs/coarse --bank data/bank --run runs/patches
```

```bash
t1sim-train export runs/box runs/brain runs/coarse runs/patches --out networks
```

```bash
T1PREP_MODEL_DIR=$PWD/networks T1Prep sub-01_T1w.nii.gz
```

- **The bank** takes most of the preparation: one run of the front end per scan, 90 s on an M2 for the segmentation alone. It keeps what is there, so it can be stopped. `--part 1/3` splits the work between computers or processes. `--limit 50` takes 50 scans evenly from the list.
- **A run** is stopped with Ctrl-C and continued with the same command. It refuses to continue with other settings or another bank.
- **Settings** that are no options of the command line, above all those of the augmentations, come from a JSON file (`--settings`):

  ```json
  {"steps": 60000, "config": {"noise": {"snr": [15, 60]}, "b0": null, "contrast": {"weights": {"scan": 1, "random": 1}}}}
  ```

- **Disk**: 12.2 GB for the scans and about 31 GB for a bank of all 484.
- **Memory**, which a Mac shares between CPU and GPU:

  | Task | GPU, training / with a validation | Per worker | Per waiting sample, up to two per worker |
  | --- | --- | --- | --- |
  | `box` | 0.2 / 0.3 GB | 1.3 GB | 0.02 GB |
  | `brain` | 1.3 / 1.8 GB | 1.3 GB | 0.13 GB |
  | `coarse` | 5.2 / 7.6 GB | 2.1 GB | 0.10 GB |
  | `patches`, with the coarse network | 3.3 / 3.7 GB | 2.8 GB | 0.33 GB |

  The numbers of the GPU are those tinygrad plans, for half precision; for the first version of the coarse network they were 7.4 GB, and a Mac used 7.3 GB. `--precision single` needs 9.5 / 11.9 GB for `coarse`. If the memory is not enough, use fewer `--workers`; by default they are half the processors, 8 at most, and as many as fit into half the memory with 3 GB each. The first validation makes its images with workers of its own; they are kept in the folder of the run until it is finished, 3.6 GB for `coarse` and 12 GB for `patches`.

## The training list

Most brains on OpenNeuro are young and healthy. Of the 685 scans deepmriprep was trained on (`openneuro_hd.csv`) 44 are of people from 60 years on and 10 from 75 on. The list here turns that around and keeps to scans of good quality.

| Age | Candidates | of these < 0.9 mm | In the list | of these < 0.9 mm |
| --- | --- | --- | --- | --- |
| 5 to 7 | 51 | 0 | 35 | 0 |
| 8 to 12 | 50 | 20 | 35 | 20 |
| 13 to 19 | 60 | 58 | 40 | 40 |
| 20 to 29 | 72 | 70 | 72 | 70 |
| 30 to 44 | 57 | 55 | 57 | 55 |
| 45 to 59 | 70 | 41 | 65 | 41 |
| 60 to 74 | 212 | 179 | 90 | 86 |
| 75 and more | 370 | 27 | 90 | 14 |
| All | 942 | 450 | 484 | 326 |

- **Atrophy comes first.** 80 scans are those with the strongest atrophy of all candidates, whatever the age or diagnosis, with at most 16 of one dataset: the share of CSF in the brain plus that of the ventricles. Half of them have ventricles of more than 84 ml, the largest 147 ml.
- **Voxels below 0.9 mm are preferred**, and 1 mm is the coarsest. Small children and very old people were hardly ever scanned finer than 1 mm.
- **Quality.** The contrast between GM and WM is at least 5.5 times the noise, and the field at most 3 T: of two 7 T scans that were segmented, one had lost so much signal in the temporal lobes and the cerebellum that white matter became CSF. The whole brain is in the image, and the head is there.
- **Left out:** stroke, tumours, brain injury, epilepsy surgery, multiple sclerosis, the validation data, copies of other datasets, computed or filtered images, and MP2RAGE images with noise around the head. A first look at two slices of every candidate took out another 25, one of them with a large cyst.
- **Local gaps filled with CSF are left out, too**, because they point to an old infarct and not to atrophy. Every brain was brought into the space of the template. Two measures were compared with brains of the same age group (below 45, or from 45 on) and a similar amount of CSF, and with the other side of the same brain: the CSF around a place, and the width of the CSF space it lies in. Every scan of the list was then looked at in 12 slices. This took out 39 brains with a clear or doubtful gap or another abnormality, 25 more by the measure alone, and 6 for artefacts, bias or a cropped brain.
- **Borderline brains were checked by the maintainer**, 61 of them. 5 were taken out. The 56 others are marked in `checked` and are drawn before all others.
- **Held out** are 50 scans of 11 datasets, with children, old people and atrophy among them. Datasets of one laboratory that may share people are on the same side.

**Upgrading an existing bank:** Build this revised list into a new, empty bank directory using `t1sim-train bank --bank <new-directory>` with your usual scan and exclusion options, and use that directory for preview and training. Reusing the old directory does not update completed anatomies' splits or remove scans excluded from the new list, so it can mix training and validation datasets.

What the list does not have:

- **Dementia is rare.** OpenNeuro has T1w scans of two people with a diagnosis of Alzheimer's disease; one is in the list, with 10 people with mild cognitive impairment. The atrophy is mostly that of old age, Parkinson's disease and ataxia. Scans of your own close the gap: `t1sim-train bank <scans> --bank data/bank --exclude <your validation data>`.
- **Infarcts can still be among the scans.** A first version of the list had three that two slices per brain did not show. The measures rank those three 9th, 65th and 172nd of 1064 scans, so they sort the brains for a look and do not decide. Small infarcts in the white matter and the basal ganglia are not searched for.
- **Atrophy is measured for some scans and estimated for others.** `atrophy_by` says which: `segmentation` for 99 candidates, `estimate` for 560 more from 45 years on, from the intensities in the space of the template. In brains with both, the estimate explains 90% of the variance (129 brains, each left out of its own fit); its error is 0.021, where the 80 strongest range from 0.36 to 0.48. People below 45 have neither unless a first look found atrophy.

`openneuro_candidates.csv` has all measurements. Another list, with more atrophy for example, is drawn from it with:

```bash
t1sim-train list --atrophied 120 --per-dataset 20 --out my_list.csv
```

## How long it takes

**A step is one update of the weights from one new image.** There is no fixed set of augmented images. Every image is simulated for its step, from the next anatomy in a shuffled order, with a contrast, deformation, bias field, resolution and noise of its own, and never used again. For `patches` a step is one simulated volume, of which 4 patches give 4 updates.

| Task | Steps | Images per anatomy, for 434 | Operations per update | Loaded from memory | CPU time per image |
| --- | --- | --- | --- | --- | --- |
| `box` | 20000 | 46 | 27 billion | 0.02 TB | 0.6 s |
| `brain` | 20000 | 46 | 215 billion | 0.13 TB | 3.8 s |
| `coarse_half` | 40000 | 92 | 329 billion | 0.17 TB | 0.6 s |
| `coarse` | 15000 | 35 | 2630 billion | 1.33 TB | 7.1 s |
| `patches` | 10000, 4 updates each | 23 | 432 billion | 0.22 TB | 14 s |

The time of a run is the steps times the larger of two times: that of the updates on the GPU, which `t1sim-train benchmark` measures, and the CPU time per image divided by the number of workers. The CPU times are those of one core of a server; the log of a run has the real ones. The network that sees the most is the slowest by far: the volume of `coarse` has 6 times as many voxels as a patch.

**Half the resolution first.** `coarse_half` trains the network of `coarse` at 1.5 mm, where an update costs an eighth, and `coarse` goes on from there with `--init`. What a contrast is, and where things are in a brain, can be learned at 1.5 mm. This is measured on a small scale only: small networks, 1.5 mm after 3 mm, five anatomies to train on, a third of the operations spent at the low resolution. The label error on three other anatomies in three contrasts, for two choices of the anatomies:

| | Full resolution only | Half the resolution first |
| --- | --- | --- |
| 120 updates, or as many operations | 0.526 / 0.475 | 0.480 / 0.473 |
| 240 updates, or as many operations | 0.489 / 0.467 | 0.457 / 0.427 |

For the same work the first stage was better four times out of four, and with half the work it was as good as the full resolution alone. These are very short trainings; whether the same holds for long ones was not measured.

**The numbers of steps are not tuned.** deepmriprep-train makes about 41000 updates (60 epochs of 685 scans) for its coarse network, and 40000 was the default here before there was a first stage. 15000 after 40000 at half the resolution are half of that work. Whether that is enough shows `validation.csv`: if the error still falls at the end, go on with `--init runs/coarse` in a new folder; without the first stage take `--steps 40000`.

## Is a deformation of the anatomy useful?

Yes, as an augmentation. It does not do what a separation of training and test data does.

**It is established practice.** SynthSeg deforms every label map by a random diffeomorphism: a velocity drawn for a coarse lattice and integrated. In its ablation the network lost 4.3 Dice points without the deformation, and 3.7 without the bias field ([Billot et al. 2023](https://doi.org/10.1016/j.media.2023.102789)). SynthStrip is trained on synthetic anatomies far beyond the realistic range, too ([Hoopes et al. 2022](https://doi.org/10.1016/j.neuroimage.2022.119474)). `deformation` is SynthSeg's method. deepmriprep-train has its warp switched off (`max_warp=0`). There a deformation would interpolate a real image and its label map separately; here [the target stays exact](#what-was-checked-and-what-was-not), because image and target are rendered from the same fractions.

**It is not what B0 does.** An inhomogeneous main field moves signal along the readout direction and along no other, next to the air of the sinuses and the ear canals, by the frequency offset over the bandwidth of a voxel, and it piles the signal up or thins it out by as much. That is `b0`, an augmentation of its own: at most 1.5 mm by default. The large distortions known from EPI are those along the phase encoding ([Jezzard and Balaban 1995](https://doi.org/10.1002/mrm.1910340111)), which an MPRAGE does not have. A smooth distortion in three dimensions comes from the non-linearity of the gradients ([Jovicich et al. 2006](https://doi.org/10.1016/j.neuroimage.2005.09.046)); `deformation` covers it. Its purpose is another one, though: more shapes of the brain.

**It does not make a training scan a fair test scan.** A diffeomorphism keeps every gyrus and every sulcus; it cannot open a sulcus or add a gyrus. The folding identifies a person ([Wachinger et al. 2015](https://doi.org/10.1016/j.neuroimage.2015.01.032)), and so it does after a deformation. Four anatomies of the training list, each deformed twice and compared with all four by the plain correlation of the grey matter maps, without any registration:

| Standard deviation of the velocity | Displacement, median / 99% | Correlation with the own brain | With the most similar other brain | Recognised |
| --- | --- | --- | --- | --- |
| 1 mm | 1.2 / 2.7 mm | 0.90 | 0.67 | 8 of 8 |
| 2 mm | 2.3 / 5.3 mm | 0.79 | 0.65 | 8 of 8 |
| 3 mm (the largest by default) | 3.5 / 7.9 mm | 0.71 | 0.63 | 8 of 8 |
| 4 mm | 4.6 / 10.5 mm | 0.66 | 0.60 | 8 of 8 |
| 6 mm | 6.8 / 15.3 mm | 0.58 | 0.56 | 8 of 8 |

**What is left of the advantage** was measured on a small scale. Small networks (3 mm voxels, 900 steps) were trained on four anatomies each, so that every one of eight anatomies was seen by one network and unseen by another. The test images were not deformed and had noise and contrasts of their own:

| | Without deformation | With deformation, up to 3 mm |
| --- | --- | --- |
| Label error on anatomies the network has not seen | 0.278 | 0.274 |
| On anatomies it was trained on | 0.262 | 0.260 |
| Advantage | 5.5%, in 8 of 8 | 5.0%, in 8 of 8 |

The deformation made the networks better on new anatomies, which is what it is for. It took away about a tenth of the advantage (0.0017 with a standard error of 0.0007) and left the rest. The advantage grew with the length of the training, from nothing over 3.8% after 600 steps to 5.5%. With hundreds of anatomies it will be smaller; how much was not measured. So the way to a fair test is to [keep the scans apart](#keeping-validation-data-out).

**More anatomies do more than more deformation.** SynthSeg gained 4.7 Dice points on scans of older people from adding automatically segmented anatomies, a variety its authors call "far beyond the capacity of the proposed spatial augmentation alone". That is why the training list is spread over the ages.

**The strength.** With 3 mm the volume of a piece of tissue changes by factors of 0.5 to 1.8 (1st and 99th percentile of the Jacobian determinant), so the cortex gets thinner and thicker as well. With 6 mm they are 0.26 to 2.9, which is no brain any more.

## Keeping validation data out

Whoever validates the networks on scans they were trained on measures what they remember. Four things are there against it.

1. **`t1sim-train overlap <folder>`** compares a folder of validation data with the training list: by MD5 sum, which finds a scan under any name, and by the names of dataset and subject. With `--scans` it also finds copies that were unpacked or packed again. It writes the exclusions.
2. **Exclusions** are refused by the download and by the bank, whatever a list says. HR075, the anatomy of T1Prep's phantom test, is excluded always.
3. **`training.json`** goes with every export and names the scans the networks were trained on. Publish it with the networks: only then can others leave these scans out.
4. **The gap.** Every validation during the training is made twice, on held-out anatomies and on as many of the training, with the same contrasts and noise. The difference between the two errors is printed as `gap`. It holds what the network knows by heart, and also that the people of one group are harder to segment than those of the other. What tells is how it grows during the training; more `--cases` make it more exact.

Exclude whole datasets (`--datasets`) and not only subjects: scans of one scanner resemble each other. The held-out scans of the list are whole datasets, too.

**This concerns the networks T1Prep has now as well.** deepbet was built from 7837 images of 191 OpenNeuro datasets ([Fisch et al. 2024](https://doi.org/10.1016/j.compbiomed.2024.108845)), deepmriprep on the 685 scans of `openneuro_hd.csv`. On validation data from OpenNeuro they have the advantage new networks are denied, and a comparison between old and new is not fair to the new ones.

What no tool here finds: one person scanned for two datasets under two names. For the list of `t1sim` the position of the image in space was compared as well, which shows a copy under another number: no scan lies like one of the 738 scans of the validation datasets. That found `ds002620`, a copy of `ds002366`.

## What else a training like this needs

Points that are easy to miss, and what is done about them.

| Point | Why it matters | Here |
| --- | --- | --- |
| **The head has to change its contrast with the brain** | `t1sim` keeps the real scan outside the brain. A random brain in a real T1w head teaches a brain extraction to find the seam | The scan outside the brain goes through a random curve of its intensities |
| **The size of the brain** | libCAT scales every brain to 1813 ml before the segmentation networks. The anatomies of `t1sim` in template space are larger, 2064 to 2180 ml in eight. The networks are sensitive to it: the white matter the present network finds changed by 6 and 8% with the size on two anatomies | `affine` with `fit_size` |
| **The brain mask of the input is never right** | A segmentation network that has only seen perfect masks is helpless with a rest of dura | `strip` moves the surface of the mask by random distances. It comes after the acquisition, so thick slices mix the cortex with the skull and not with zeros |
| **Vessels and dura** | They are CSF in the ground truth. In a T1w image they look like grey matter, in a T2w image a vessel is black | An intensity of their own |
| **Bright arteries** | The front end does not count an artery with inflow as brain. The middle cerebral arteries of one scan were tunnels in the brain of 0.4 ml | They are filled with CSF |
| **Deep grey nuclei** | The ground truth reads them as mixtures of GM and WM. That is true of their T1w intensity only | An offset of their own per structure |
| **Bias field before and after its correction** | The coarse network sees the image once uncorrected, the patch networks see it corrected | Up to 60% for `coarse`, up to 20% for `patches` |
| **Denoised input** | T1Prep filters the scan before the networks see it | An SNR of up to 100, and one image in ten without noise |
| **Age** | In the tables of deepmriprep-train about two thirds of the people are in their twenties | Eight age groups from 5 years on, 80 brains chosen for their atrophy ([the list](#the-training-list)) |
| **Failed segmentations** | A wrong anatomy with a perfect target is no noise but a bias | A quality check for every anatomy; those that fail are left out |

What is not solved:

- **Scans on OpenNeuro are usually defaced.** A brain extraction trained on them has rarely seen a face. Add scans with faces of your own: `t1sim-train bank scan1.nii.gz scan2.nii.gz --bank data/bank`.
- **The networks learn the front end.** The target is what CAT-Surface's segmentation reads from a T1w scan, with its view of the deep grey nuclei. That is meant to be so, and it means that a validation against the same front end favours them.
- **Contrast-agnostic costs accuracy on T1w.** SynthSeg reached a Dice of 0.88 where networks trained on real T1w scans reached 0.91, on the training domain of the latter. By default 45% of the images are T1w here. If T1w is all that matters, raise their share, or keep the present networks for it.
- **Only the lesions the scans have.** The bank finds their [white matter hyperintensities](lesions.md) and makes them a tissue of their own, so the networks see real lesions in every contrast and learn to call them white matter. Nothing adds more of them yet; [below](#adding-an-augmentation-or-a-tissue) is how to. SynthSeg lost 3.9 Dice points on scans with lesions without them.

## Contrasts

An image is the sum of the tissue fractions times their intensities. `contrast` draws the intensities from one of these families:

| Family | Order | Default share | Head |
| --- | --- | --- | --- |
| `scan` | That of the scan, give or take 10% | 20% | As in the scan |
| `t1w` | CSF < GM < WM | 25% | Mostly as in the scan, with a random gamma |
| `t2w` | WM < GM < CSF | 10% | Random |
| `flair` | CSF < WM < GM | 10% | Random |
| `pd` | GM and WM apart | 5% | Random |
| `random` | Any | 30% | Random |

GM and WM, and GM and CSF, always differ by at least 8% of the intensity of white matter: where a contrast is gone, its border cannot be learned from the image. There is no augmentation by a gamma of the finished image, which is common elsewhere: a gamma changes a voxel of two tissues into something that is not their mixture, and the target would be wrong ([Contrast](artefacts.md#contrast)).

## Augmentations

In the order of a scan. Every one has a random stream of its own, so switching one off leaves the others as they were.

| Name | Does | Default | From |
| --- | --- | --- | --- |
| `mirror` | Left and right | 50% | |
| `contrast` | See above | always | |
| `texture` | Slow variation within GM and WM, and a fine grain | 70%, up to 6% and 4% | |
| `affine` | Size, pose | always; 3 degrees, 4%; for the brain extraction 20 degrees, 12% | |
| `deformation` | Smooth deformation of the anatomy | 80%, up to 3 mm | `t1sim.anatomy` |
| `b0` | Distortion along the readout, with its change of the intensity | 30%, up to 1.5 mm | |
| `bias` | Bias field | 90%, up to 60% | `t1sim.artefacts` |
| `resolution` | Voxel size by a cut of k-space; thick slices | 85%, 0.7 to 1.5 mm; 20% with slices of 2 to 6 mm | |
| `kspace` | Movement, ringing | 10% and 15% | `t1sim.kspace` |
| `noise` | Rician or Gaussian noise on the grid of the acquisition | 90%, SNR 10 to 100 | `t1sim.artefacts` |
| `strip` | Brain mask with errors | segmentation only | |
| `background` | Air set to 0; skull-stripped input | brain extraction only | |
| `field_of_view` | Less neck, less air, a border of zeros | brain extraction only | |

The defaults were chosen by looking at the images and from what SynthSeg uses. They were not tuned: no network has been trained to the end with them.

## The tasks

| Task | Networks | Architecture | Loss | Steps |
| --- | --- | --- | --- | --- |
| `box` | `brain_extraction_bbox_model` | LinkNet3d, 128^3 | Cross-entropy and Dice | 20000 |
| `brain` | `brain_extraction_model` | LinkNet3d, 256^3 | Cross-entropy and Dice | 20000 |
| `coarse_half` | None: what `coarse` starts from | Unet3d, 112 x 128 x 112 | Mean absolute error of the label | 40000 |
| `coarse` | `segmentation_model` | Unet3d, 224 x 256 x 224 | Mean absolute error of the label | 15000 |
| `patches` | `segmentation_patch_0_model` to `_17_model` | Unet3d, 128^3, image and coarse label map | Mean absolute error of the label | 10000 volumes, 4 patches each |

The architectures are not defined here. T1Prep has them as functions that run on several backends, and the training differentiates the very function T1Prep runs.

**Patches.** T1Prep has 18 networks, one per place of the brain. By default one network is trained for all places and exported under all 18 names. `--specialise` trains 18, each on its places; start them from the shared one with `--init`, as deepmriprep-train does. The shared one starts from the coarse network, which has the same architecture and knows the contrasts; the coarse label map, its second input, counts for nothing at first. The patches are cut from a whole simulated volume, because movement and ringing cannot be made in a patch.

**Starting from the present networks.** `--init` takes any network file of T1Prep, e.g. the present `segmentation_model.safetensors`, which should save a good part of the training. Do not do it if the result is to be validated on OpenNeuro data: what the present network remembers comes along, and the exclusions do not reach it. The same goes for a file of T1Prep as the `--coarse` of the patches.

## Adding an augmentation or a tissue

An augmentation is a function in `augment.py`. The decorator gives it a stage (`anatomy`, `contrast`, `texture`, `space`, `coil`, `acquisition` or `image`) and its defaults, and nothing else has to be changed:

```python
@register("spikes", stage="acquisition", p=0.05, strength=(0.2, 1.0))
def spikes(state: State, rng, strength):
    """A wrong point of k-space: stripes over the whole image."""
    spectrum = sp_fft.rfftn(state.image)
    place = tuple(rng.integers(1, n // 2) for n in spectrum.shape)
    spectrum[place] += _uniform(rng, strength) * np.abs(spectrum).max()
    state.image = np.maximum(sp_fft.irfftn(spectrum, s=state.image.shape), 0).astype(np.float32)
```

A tissue needs an intensity in every family of contrasts, a value in the label map, and an augmentation that puts it into the anatomy. White matter hyperintensities (`WMH`) have the first two already, because the bank finds those of the scans. To add others, in `augment.py`:

```python
@register("lesions", stage="anatomy", p=0.5, ...)
def lesions(state: State, rng, ...):
    share = ...                          # (X, Y, Z), 0 to 1: how much of the white matter of a voxel is lesion
    state.anatomy = state.anatomy.with_tissue("WMH", 3, share)
```

Any other tissue gets its intensities in the settings, as `WMH` would for other ranges or a class of its own:

```json
{"tissues": {"WMH": {"label": 3, "ranges": {"t1w": [0.55, 0.85], "t2w": [0.5, 0.95], "flair": [0.9, 1.2],
                                            "pd": [0.7, 1.0], "random": [0.0, 1.0]}}}}
```

- **`"label": 3`** teaches the networks to call a lesion white matter although it looks like grey matter. T1Prep can use such networks as they are.
- **A class of its own** takes the tissue in the settings and `"output": "tissues"`: the network then answers with a background and one class per tissue. That works for `coarse`, and T1Prep cannot use such a network yet.

`tests/test_training_generator.py` does both with a made-up lesion. `matlab/mri_simulate.m` has a model of white matter hyperintensities that could be ported.

## tinygrad

The training runs on tinygrad alone: Metal on Apple silicon, CUDA or AMD elsewhere. T1Prep found that torch computes wrong results on Apple GPUs, silently, while another program uses the GPU, and that tinygrad's Metal kernels stayed exact under the same load. A training runs for days on a computer that somebody uses. torch is still a requirement of T1Prep and of the movement and the deformation in `t1sim`, which run in the workers on the CPU; the process that trains never loads it.

- **Measure first.** `t1sim-train benchmark --task coarse` times an update on the computer at hand, and compares the GPU with the CPU. `--precision both` does so for both precisions.
- **Searching for faster kernels** is possible with `--beam 2`, in the benchmark and in a training. tinygrad then tries many versions of each of the 368 kernels of the coarse network, 9000 in the first of several rounds, and for the other precision of 355 more. This takes far longer than the benchmark itself: on a Mac it was not finished after 20 minutes. What it gains is not known. A kernel that was searched is kept on disk, so nothing is lost by stopping. `TimeoutException` with `Exception ignored` is a version that took more than 10 s to compile and is given up. The search pays only where the GPU is the limit and not the workers.
- **Half precision** is the default. The volumes inside the network are kept in 16 bits; the weights, their gradients, the norms and the loss in 32. On the CPU the gradients correlate with those in single precision by 0.99999 (Unet3d) and 0.9998 (LinkNet3d); the largest difference the benchmark prints for `coarse` is then about 1e-2 of the largest gradient, 1.1e-2 on a CPU and 1.4e-2 on a Mac. Validations and the exported networks are in single precision.
- **Derivatives.** tinygrad differentiates a 3 x 3 x 3 convolution and an instance norm correctly but at twice the cost: `engine.py` gives it their derivatives. An update of the coarse network takes 2630 billion operations instead of 4250, close to the 2400 of the convolutions alone, and loads 1.3 TB from memory instead of 3.7.
- **The log** says how long the GPU waits for samples. If it waits, use more `--workers`.
- **No training on parts of the volume.** U-Nets are often trained on cubes, which are cheap. These networks normalise over the whole volume they see, and a cube has other statistics than a brain with the background around it: networks trained on cubes had an error of 0.7 to 1.3 on whole volumes where one trained on whole volumes had 0.33 for the same number of computed voxels, and still 0.61 after a last fifth on whole volumes (small networks, 3 mm voxels).

## What was checked, and what was not

Checked:

| Claim | How |
| --- | --- |
| The networks see in the training what they see in use | The input of the four tasks that train a network of T1Prep against the arrays libCAT hands to its networks: equal to 2e-5 for the brain extraction, 2e-4 for the segmentation |
| The simulated images look like scans to a network | T1Prep's present networks on images of two anatomies: brain masks with a Dice of 0.98 on the contrast of the scan; the coarse segmentation has a label error of 0.16 there, 0.59 on the FLAIR contrast and 0.87 on the T2w contrast |
| The target is exact under any deformation | The image equals the mixture of the moved fractions to 2e-5 of the intensity of WM |
| The gradients are right | tinygrad against torch, on the CPU, for the three losses: equal to 2e-5 of the largest. Half against single precision: a correlation of 0.9998 or more |
| A run can be stopped | Stopped and continued it ends with the weights of a run that was not |

Not checked:

- **No network has been trained to the end.** This was written on a computer without a GPU. Whether the result is better than the present networks, on T1w or on anything else, is open. `t1sim-train evaluate --task coarse --bank data/bank runs/coarse/ <T1Prep's model folder>` compares them on simulated held-out images; T1Prep's `make phantom` and real scans have the last word.
- **On Apple silicon only the benchmark of `coarse` was run**, on one Mac: 2.16 s per update and 5.5 GB in half precision. The first version took 7.80 s and 7.3 GB; its gradients, in single precision, differed from those of the CPU by 4.4e-4 of the largest, for a reason that was not found. No training has run there yet.
- The numbers of steps, the learning rate and the ranges of the augmentations are starting points.
