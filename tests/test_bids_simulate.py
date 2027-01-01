"""Names and sidecars (:mod:`t1sim.bids`) and the pipeline (:mod:`t1sim.simulate`) on a small made-up brain."""

import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1sim import artefacts, bids, cli, frontend, simulate  # noqa: E402
from t1sim._volume import crop_affine  # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


class TestNames(unittest.TestCase):
    def test_labels_are_alphanumeric(self):
        self.assertEqual(bids.label("snr2.5 Rf-20_A"), "snr2p5Rf20A")
        self.assertEqual(bids.number(40.0), "40")
        self.assertEqual(bids.number(0.75), "0p75")

    def test_the_entities_of_the_input_are_kept(self):
        self.assertEqual(bids.prefix("/d/sub-01_ses-2_acq-mprage_desc-old_T1w.nii.gz"), "sub-01_ses-2_acq-mprage")
        self.assertEqual(bids.prefix("colin27_t1_tal_hires.nii"), "colin27_t1_tal_hires")
        scan = "sub-01_space-orig_res-1p5mm_desc-preproc_T1w.nii.gz"
        self.assertEqual(bids.prefix(scan), "sub-01_space-orig_res-1p5mm")
        self.assertEqual(bids.prefix(scan, ["res"]), "sub-01_space-orig")           # what the output gets anew
        self.assertEqual(bids.prefix(scan, ["space", "res"]), "sub-01")

    def test_the_resolution_entity(self):
        self.assertEqual(bids.resolution_entity([0.497, 0.4976, 0.497]), "res-0p5mm")
        self.assertEqual(bids.resolution_entity([1, 1, 1.5]), "res-1x1x1p5mm")

    def test_the_outputs_of_a_bids_dataset_go_to_its_derivatives(self):
        folder, pipeline, source = bids.output_folder("/data/study/sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz")
        self.assertEqual(pipeline, Path("/data/study/derivatives") / f"t1sim-{bids.GENERATED_BY['Version']}")
        self.assertEqual(folder, pipeline / "sub-01" / "ses-1" / "anat")
        self.assertEqual(source, "bids:raw:sub-01/ses-1/anat/sub-01_ses-1_T1w.nii.gz")

    def test_other_scans_get_a_derivatives_folder_next_to_theirs(self):
        folder, pipeline, source = bids.output_folder("/data/scans/colin.nii")
        self.assertEqual(pipeline, Path("/data/derivatives") / f"t1sim-{bids.GENERATED_BY['Version']}")
        self.assertEqual((folder, source), (pipeline / "scans", ""))
        self.assertEqual(bids.output_folder("/data/scans/colin.nii", derivatives=False)[0], Path("/data/scans"))

    def test_scans_of_one_name_in_two_folders_do_not_share_their_outputs(self):
        first = bids.output_folder("/data/subj01/T1.nii")[0]
        second = bids.output_folder("/data/subj02/T1.nii")[0]
        self.assertNotEqual(first, second)
        self.assertEqual(first.parent, second.parent)

    def test_the_thickness_in_a_name(self):
        self.assertEqual(bids.thickness_tag(2.5), "Thickness25mm")
        self.assertEqual(bids.thickness_tag(np.array([0.8])), "Thickness08mm")
        self.assertEqual(bids.thickness_tag(1.25), "Thickness13mm")       # rounded as MATLAB rounds
        self.assertEqual(bids.thickness_tag([2.5, 1.5, 2.0]), "Thickness15to25mm")


class TestFiles(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name)

    def test_a_fraction_is_stored_in_8_bit_and_read_back_as_a_fraction(self):
        volume = np.linspace(0, 1, 60, dtype=np.float32).reshape(3, 4, 5)
        path = bids.save(volume, np.diag([0.5, 0.5, 0.5, 1]), self.folder / "a" / "x_probseg.nii.gz",
                         scale=1 / 255, dtype=np.uint8)
        image = nib.load(path)
        self.assertEqual(image.get_data_dtype(), np.uint8)
        np.testing.assert_allclose(image.get_fdata(), volume, atol=0.5 / 255 + 1e-6)
        np.testing.assert_allclose(image.affine, np.diag([0.5, 0.5, 0.5, 1]))

    def test_the_sidecar_takes_numpy_values(self):
        path = bids.write_sidecar(self.folder / "x_T1w.nii.gz", {"a": np.float32(1.5), "b": np.arange(3), "c": {"d": np.bool_(True)}})
        self.assertEqual(path.name, "x_T1w.json")
        self.assertEqual(json.loads(path.read_text()), {"a": 1.5, "b": [0, 1, 2], "c": {"d": True}})

    def test_the_sources_are_in_the_dataset_that_is_linked_to(self):
        folder, pipeline, source = bids.output_folder(self.folder / "sub-01" / "anat" / "sub-01_T1w.nii.gz")
        bids.write_dataset_description(pipeline, raw=True)
        links = json.loads((pipeline / "dataset_description.json").read_text())["DatasetLinks"]
        name, path = re.match(r"bids:(\w+):(.*)", source).groups()
        self.assertEqual((pipeline / links[name] / path).resolve(), (self.folder / "sub-01/anat/sub-01_T1w.nii.gz").resolve())

    def test_the_dataset_description_is_written_once(self):
        bids.write_dataset_description(self.folder / "t1sim-x")
        self.assertNotIn("DatasetLinks", (self.folder / "t1sim-x" / "dataset_description.json").read_text())
        text = json.loads((self.folder / "t1sim-x" / "dataset_description.json").read_text())
        self.assertEqual((text["DatasetType"], text["GeneratedBy"][0]["Name"]), ("derivative", "t1sim"))
        (self.folder / "t1sim-x" / "dataset_description.json").write_text("{}")
        bids.write_dataset_description(self.folder / "t1sim-x")
        self.assertEqual((self.folder / "t1sim-x" / "dataset_description.json").read_text(), "{}")


def _seg(shape=(40, 44, 36)):
    """What the front end returns, for a ball of WM in cortex in CSF inside a head."""
    axes = [np.arange(n) - (n - 1) / 2 for n in shape]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    label = (np.clip(8.5 - r, 0, 1) + np.clip(11.5 - r, 0, 1) + np.clip(14.5 - r, 0, 1)).astype(np.float32)
    means = {"CSF": 100.0, "GM": 300.0, "WM": 400.0}
    corrected = np.where(r < 17, 250.0, 5.0).astype(np.float32)          # a "scalp" around the brain
    grid = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij"), -1)
    fractions = frontend.fractions_from_label(label)
    # as in the front end, the label map is that of the fractions: at the rim of the brain a voxel is CSF or nothing
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    return {"label": frontend.label_from_fractions(fractions), "normalised": label.copy(), "fractions": fractions,
            "corrected": corrected, "mask": label > 0, "means": means, "params": {"skullstripped": False},
            "grid": nib.Nifti1Image(np.zeros(shape, np.uint8), affine), "space": "template",
            "template_affine": affine, "template_grid": {"shape": shape, "affine": affine},
            "world": np.eye(4), "scan": nib.Nifti1Image(corrected, affine), "iy": grid, "template_mat": affine}


class TestThePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seg = _seg()
        cls.truth = simulate.ground_truth("/data/sub-07/anat/sub-07_T1w.nii.gz", seg=cls.seg, clean=False)

    def test_the_ideal_image_is_the_fractions_times_the_tissue_intensities(self):
        truth = self.truth
        pure_wm = truth["label"] == 3
        np.testing.assert_allclose(truth["ideal"][pure_wm], 400.0, rtol=1e-5)
        np.testing.assert_allclose(truth["ideal"][truth["label"] == 0], self.seg["corrected"][truth["label"] == 0])
        self.assertIs(truth["image_fractions"], truth["fractions"])       # nothing cleaned

    def test_an_acquisition_has_the_noise_and_the_names_asked_for(self):
        acq = simulate.acquire(self.truth, snr=20, bias_percent=0, grid="working")
        clean = simulate.acquire(self.truth, snr=0, bias_percent=0, grid="working")
        self.assertEqual(acq["tags"], "snr20")
        self.assertEqual(clean["tags"], "")
        wm = self.truth["label"] == 3
        self.assertAlmostEqual(float((acq["image"] - clean["image"])[wm].std()), 20.0, delta=2.0)
        self.assertEqual(acq["parameters"]["NoiseSD"], 20.0)

    def test_every_file_gets_noise_of_its_own_that_is_the_same_in_every_run(self):
        a = simulate.acquire(self.truth, snr=20, bias_percent=0, grid="working")
        b = simulate.acquire(self.truth, snr=20, bias_percent=0, grid="working")
        other = simulate.ground_truth("/data/sub-08/anat/sub-08_T1w.nii.gz", seg=self.seg, clean=False)
        c = simulate.acquire(other, snr=20, bias_percent=0, grid="working")
        np.testing.assert_array_equal(a["image"], b["image"])
        self.assertFalse(np.array_equal(a["image"], c["image"]))
        fixed = simulate.acquire(other, snr=20, bias_percent=0, seed=5, grid="working")
        np.testing.assert_array_equal(fixed["image"], simulate.acquire(self.truth, snr=20, bias_percent=0, seed=5, grid="working")["image"])
        self.assertTrue(fixed["tags"].endswith("Seed5"))
        # a seed of 0 is a seed that was given: its file is not that of the default
        self.assertEqual(simulate.acquire(self.truth, snr=20, bias_percent=0, seed=0, grid="working")["tags"], "snr20Seed0")

    def test_upsample_without_another_voxel_size_changes_nothing(self):
        plain = simulate.acquire(self.truth, snr=20, bias_percent=0, grid="working")
        upsampled = simulate.acquire(self.truth, snr=20, bias_percent=0, grid="working", upsample=True)
        self.assertEqual(upsampled["tags"], plain["tags"])
        self.assertEqual(upsampled["parameters"]["Seed"], plain["parameters"]["Seed"])
        np.testing.assert_array_equal(upsampled["image"], plain["image"])

    def test_scans_of_one_name_in_two_folders_get_noise_and_a_field_of_their_own(self):
        first = simulate.ground_truth("/data/subj01/T1.nii", seg=self.seg, clean=False)
        second = simulate.ground_truth("/data/subj02/T1.nii", seg=self.seg, clean=False)
        a = simulate.acquire(first, snr=20, bias_type=(2, None), grid="working")
        b = simulate.acquire(second, snr=20, bias_type=(2, None), grid="working")
        self.assertNotEqual(a["parameters"]["Seed"], b["parameters"]["Seed"])
        self.assertNotEqual(a["parameters"]["BiasFieldSeed"], b["parameters"]["BiasFieldSeed"])
        self.assertFalse(np.array_equal(a["bias"], b["bias"]))

    def test_the_ground_truth_is_not_changed_by_an_acquisition(self):
        before = {key: self.truth[key].copy() for key in ("fractions", "label", "ideal", "corrected")}
        simulate.acquire(self.truth, snr=20, contrast=0.5, resolution=1.0, grid="working")
        for key, value in before.items():
            np.testing.assert_array_equal(self.truth[key], value)

    def test_the_tags_of_the_acquisition(self):
        acq = simulate.acquire(self.truth, snr=30, bias_percent=-20, bias_type=(3, 0), contrast=0.5, grid="working")
        self.assertEqual(acq["tags"], "snr30RfNeg20T3ConLow")
        self.assertEqual(acq["parameters"]["BiasFieldType"], "T3")
        # another seed of the field is another file
        other = simulate.acquire(self.truth, snr=30, bias_percent=-20, bias_type=(3, 7), contrast=0.5, grid="working")
        self.assertEqual(other["tags"], "snr30RfNeg20T3S7ConLow")
        self.assertEqual((other["parameters"]["BiasFieldType"], other["parameters"]["BiasFieldSeed"]), ("T3", 7))
        acq = simulate.acquire(self.truth, snr=0, noise_percent=3, bias_percent=0, contrast=1.3, grid="working")
        self.assertEqual(acq["tags"], "pn3Con1p3")
        with self.assertRaisesRegex(ValueError, "positive"):
            simulate.acquire(self.truth, contrast=0, grid="working")

    def test_the_snr_refers_to_white_matter_after_a_contrast_change(self):
        acq = simulate.acquire(self.truth, snr=25, bias_percent=0, contrast=0.5, grid="working")
        clean = simulate.acquire(self.truth, snr=0, bias_percent=0, contrast=0.5, grid="working")
        wm = float(np.median(clean["image"][self.truth["label"] == 3]))
        self.assertAlmostEqual(wm, 400.0, delta=0.01)                   # white matter keeps its intensity
        self.assertAlmostEqual(acq["parameters"]["NoiseSD"], wm / 25, delta=0.02)

    def test_a_contrast_change_keeps_a_mixed_voxel_the_mixture_of_its_tissues(self):
        truth = self.truth
        brain = truth["fractions"].sum(-1) > 0.999
        for exponent in (0.5, 1.5):
            with self.subTest(exponent=exponent):
                image = simulate.acquire(truth, snr=0, bias_percent=0, contrast=exponent, grid="working")
                means = [artefacts.change_contrast(truth["means"][t], exponent, 400.0) for t in frontend.TISSUES]
                np.testing.assert_allclose(image["image"][brain], (truth["fractions"] @ np.float32(means))[brain],
                                           rtol=1e-4)
                self.assertEqual(image["parameters"]["TissueIntensities"]["GM"], round(means[1], 3))
                # outside the brain the scan is mapped: 250 of the "scalp"
                scalp = (truth["label"] == 0) & (truth["corrected"] == 250.0)
                np.testing.assert_allclose(image["image"][scalp],
                                           artefacts.change_contrast(250.0, exponent, 400.0), rtol=1e-4)

    def test_a_contrast_change_leaves_the_bias_field_what_was_asked_for(self):
        plain = simulate.acquire(self.truth, snr=0, bias_percent=0, contrast=0.5, grid="working")["image"]
        biased = simulate.acquire(self.truth, snr=0, bias_percent=30, contrast=0.5, grid="working")
        np.testing.assert_allclose(biased["image"], plain * biased["bias"], rtol=1e-4, atol=1e-3)

    def test_another_voxel_size_averages_the_ground_truth(self):
        acq = simulate.acquire(self.truth, snr=0, bias_percent=0, resolution=1.0, grid="working")
        self.assertEqual(acq["image"].shape, (20, 22, 18))
        self.assertEqual(acq["label"].shape, (20, 22, 18))
        np.testing.assert_allclose(np.sqrt((acq["affine"][:3, :3] ** 2).sum(0)), 1.0)
        fine = self.truth["fractions"].sum((0, 1, 2), dtype=np.float64) * 0.125
        np.testing.assert_allclose(acq["fractions"].sum((0, 1, 2), dtype=np.float64), fine, rtol=1e-4)

    def test_back_on_the_grid_the_ground_truth_keeps_its_voxels(self):
        acq = simulate.acquire(self.truth, snr=0, bias_percent=0, resolution=1.0, upsample=True, grid="working")
        self.assertEqual(acq["image"].shape, self.truth["ideal"].shape)
        self.assertIs(acq["label"], self.truth["label"])
        self.assertEqual(acq["tags"], "Acq1mm")
        sharp = simulate.acquire(self.truth, snr=0, bias_percent=0, grid="working")
        edge = lambda image: float(np.abs(np.diff(image, axis=0)).max())
        self.assertLess(edge(acq["image"]), edge(sharp["image"]))          # the resolution is that of 1 mm

    def test_the_files_pair_the_way_the_training_scripts_pair_them(self):
        with tempfile.TemporaryDirectory() as folder:
            files = simulate.write(self.truth, simulate.acquire(self.truth, snr=40, grid="working"), out_dir=folder)
            names = sorted(p.name for p in Path(folder).iterdir())
            base = "sub-07_space-MNI152NLin2009cAsym_res-0p5mm"
            self.assertEqual(files["T1w"].name, f"{base}_desc-snr40Rf30T2_T1w.nii.gz")
            self.assertEqual(files["dseg"].name, f"{base}_dseg.nii.gz")
            self.assertIn(f"{base}_label-GM_probseg.nii.gz", names)
            self.assertIn(f"{base}_desc-snr40Rf30T2_T1w.json", names)
            label = nib.load(files["dseg"]).get_fdata()
            np.testing.assert_allclose(label, self.truth["label"], atol=1 / 765)
            sidecar = json.loads(Path(str(files["T1w"]).replace(".nii.gz", ".json")).read_text())
            self.assertEqual(sidecar["SimulationParameters"]["SNR"], 40.0)
            self.assertEqual(sidecar["GeneratedBy"][0]["Name"], "t1sim")
            # deepmriprep-train: base before desc, the label's tags end the image's
            split = lambda n: re.match(r"^(.*?)(?:_desc-([A-Za-z0-9]+))?_([A-Za-z0-9-]+)$", n[:-7]).groups()
            image, truth = split(files["T1w"].name), split(files["dseg"].name)
            self.assertEqual(image[0], truth[0])
            self.assertTrue(image[1].endswith(truth[1] or ""))

    def test_a_ground_truth_of_other_settings_is_not_replaced(self):
        acquired = simulate.acquire(self.truth, snr=40, grid="working")
        with tempfile.TemporaryDirectory() as folder:
            simulate.write(self.truth, acquired, out_dir=folder)
            simulate.write(self.truth, simulate.acquire(self.truth, snr=20, grid="working"), out_dir=folder)   # the same one
            # the same names, but made with a thickness: the images in the folder would lose their ground truth
            other = dict(self.truth, settings={**self.truth["settings"], "Thickness": [2.5]})
            with self.assertRaisesRegex(FileExistsError, "Thickness"):
                simulate.write(other, acquired, out_dir=folder)
            # and so they would with a ground truth on another grid
            coarse = simulate.acquire(self.truth, snr=40, resolution=1.0, grid="working")
            coarse["affine"] = acquired["affine"]                   # as if the name were the same
            with self.assertRaisesRegex(FileExistsError, "Shape"):
                simulate.write(self.truth, coarse, out_dir=folder)
            # a ground truth that was written without the record of its settings is checked by its grid
            def forget():
                for sidecar in Path(folder).glob("*.json"):
                    sidecar.write_text("{}")

            forget()
            simulate.write(other, acquired, out_dir=folder)
            forget()
            with self.assertRaisesRegex(FileExistsError, "another grid"):
                simulate.write(self.truth, coarse, out_dir=folder)

    def test_an_image_of_other_settings_is_not_replaced(self):
        """Settings the name does not hold: the first image would be lost without a word."""
        def acquire(**options):
            return simulate.acquire(self.truth, grid="working", **{"snr": 0, **options})

        pairs = {"BiasFieldSeed": (dict(bias_type=(2, 0)), dict(bias_type=(2, None)))}
        if HAVE_TORCH:
            pairs["Ringing"] = dict(ringing=1, seed=1), dict(ringing={"strength": 1, "k0": 0.4}, seed=1)
            pairs["Motion"] = dict(motion=1, seed=1), dict(motion={"severity": 1, "pe": "x"}, seed=1)
        for name, (first, second) in pairs.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                files = simulate.write(self.truth, acquire(**first), out_dir=folder)
                written = files["T1w"].read_bytes()
                with self.assertRaisesRegex(FileExistsError, f"the image of another simulation.*{name}"):
                    simulate.write(self.truth, acquire(**second), out_dir=folder)
                self.assertEqual(files["T1w"].read_bytes(), written)
                simulate.write(self.truth, acquire(**first), out_dir=folder)            # the same one again

    def test_the_file_of_a_bias_field_counts(self):
        fields = [np.linspace(0.8, 1.2, 40 * 44 * 36).reshape(40, 44, 36)[::step] for step in (1, -1)]
        with tempfile.TemporaryDirectory() as folder:
            for name, field in zip("ab", fields):
                nib.save(nib.Nifti1Image(field.astype(np.float32), np.diag([0.5, 0.5, 0.5, 1])), Path(folder) / f"rf_{name}.nii")
            one, two = (simulate.acquire(self.truth, bias_type=str(Path(folder) / f"rf_{name}.nii"), grid="working")
                        for name in "ab")
            self.assertEqual(one["tags"], two["tags"])
            simulate.write(self.truth, one, out_dir=folder)
            with self.assertRaisesRegex(FileExistsError, "BiasFieldFile"):
                simulate.write(self.truth, two, out_dir=folder)

    def test_the_sidecar_says_whether_the_image_holds_a_skull(self):
        for stripped in (False, True):
            truth = simulate.ground_truth("x_T1w.nii.gz", seg={**self.seg, "params": {"skullstripped": stripped}}, clean=False)
            with tempfile.TemporaryDirectory() as folder:
                files = simulate.write(truth, simulate.acquire(truth, grid="working"), out_dir=folder)
                self.assertIs(bids.read_sidecar(files["T1w"])["SkullStripped"], stripped)

    def test_entities_are_not_doubled(self):
        scan = "/data/sub-07/anat/sub-07_space-orig_res-1mm_T1w.nii.gz"
        truth = simulate.ground_truth(scan, seg=self.seg, clean=False)
        with tempfile.TemporaryDirectory() as folder:
            files = simulate.write(truth, simulate.acquire(truth, grid="working"), out_dir=folder)
            self.assertEqual(files["dseg"].name, "sub-07_space-MNI152NLin2009cAsym_res-0p5mm_dseg.nii.gz")

    @unittest.skipUnless(HAVE_TORCH, "needs torch")
    def test_a_movement_without_severity_is_none(self):
        still = simulate.acquire(self.truth, grid="working", seed=1)
        for motion in (-1, {"severity": 0}):
            with self.subTest(motion=motion):
                acquired = simulate.acquire(self.truth, grid="working", seed=1, motion=motion)
                np.testing.assert_array_equal(acquired["image"], still["image"])
                self.assertEqual(acquired["tags"], still["tags"])
                self.assertNotIn("Motion", acquired["parameters"])

    def test_wrong_options_are_found_before_the_front_end(self):
        wrong = (["--upsample"], ["--resolution", "1", "1"], ["--snr", "20", "-5"], ["--contrast", "0"],
                 ["--bias-type", "D"], ["--bias-type", "0"], ["--thickness", "2", "3"], ["--atrophy", "Hammers", "28", "-0.9"],
                 *([["--ringing", "-1"]] if HAVE_TORCH else []))
        for options in wrong:
            with self.subTest(options), mock.patch("t1sim.frontend.segment", side_effect=AssertionError("it ran")), \
                    contextlib.redirect_stderr(io.StringIO()) as said:
                with self.assertRaises(SystemExit) as stopped:
                    cli.main(["x_T1w.nii.gz", *options])
                self.assertEqual(stopped.exception.code, 2)
                self.assertIn("t1sim: error: ", said.getvalue())
        with mock.patch("t1sim.frontend.segment", side_effect=AssertionError("it ran")):
            with self.assertRaisesRegex(ValueError, "grid is one of"):
                simulate.simulate("x_T1w.nii.gz", grid="other")
            with mock.patch("t1sim.atlas.template_folder", return_value=Path(__file__).parent):
                with self.assertRaisesRegex(FileNotFoundError, "Hamers"):
                    simulate.ground_truth("x_T1w.nii.gz", atrophy={"atlas": "Hamers", "regions": [28], "change": -0.1})

    def test_an_older_installation_still_finds_the_command_line(self):
        with mock.patch("t1sim.cli.main", return_value=0) as run:
            self.assertEqual(simulate.main(["x_T1w.nii.gz"]), 0)
        run.assert_called_once_with(["x_T1w.nii.gz"])

    def test_a_scan_that_fails_does_not_end_the_run(self):
        def segment(scan, **options):
            if "sub-02" in scan:
                raise ValueError("no brain")
            return self.seg

        with tempfile.TemporaryDirectory() as folder, mock.patch("t1sim.frontend.segment", side_effect=segment), \
                contextlib.redirect_stderr(io.StringIO()) as errors, contextlib.redirect_stdout(io.StringIO()) as said:
            scans = [f"sub-0{i}_T1w.nii.gz" for i in (1, 2, 3)]
            options = ["--no-clean", "--grid", "working", "--out-dir", folder]
            self.assertEqual(cli.main([*scans, *options]), 1)
            self.assertEqual(len(list(Path(folder).glob("*_dseg.nii.gz"))), 2)
            self.assertEqual(cli.main([scans[0], *options]), 0)
        self.assertEqual(errors.getvalue(), "t1sim: sub-02_T1w.nii.gz: ValueError: no brain\n")
        self.assertEqual(len(said.getvalue().splitlines()), 3)

    def test_the_bias_field_is_written_under_the_name_of_its_image(self):
        with tempfile.TemporaryDirectory() as folder:
            files = simulate.write(self.truth, simulate.acquire(self.truth, snr=40, grid="working"), out_dir=folder, save_bias=True)
            self.assertEqual(files["bias"].name,
                             "sub-07_space-MNI152NLin2009cAsym_res-0p5mm_desc-snr40Rf30T2Biasfield_T1w.nii.gz")

    def test_the_bias_type_of_the_command_line(self):
        self.assertEqual(cli._bias_type_argument(["2", "0"]), (2.0, 0))
        self.assertEqual(cli._bias_type_argument(["3"]), (3.0, 0))
        self.assertEqual(cli._bias_type_argument(["2", "scan"]), (2.0, None))
        self.assertEqual(cli._bias_type_argument(["A"]), "A")
        self.assertEqual(cli._bias_type_argument(["/fields/rf.nii"]), "/fields/rf.nii")
        with self.assertRaises(SystemExit):
            cli._bias_type_argument(["A", "0"])

    def test_the_deepmriprep_grid_is_cut_from_the_working_grid_only(self):
        with self.assertRaisesRegex(ValueError, "339 x 411 x 339"):
            simulate.acquire(self.truth, grid="deepmriprep")
        with self.assertRaises(ValueError):
            simulate.acquire(self.truth, grid="other")

    def test_thickness_and_atrophy_exclude_each_other_and_options_are_checked(self):
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            simulate.ground_truth("x", seg=self.seg, thickness=2.5, atrophy={"regions": [28], "change": -0.1})
        with self.assertRaisesRegex(ValueError, "unknown cleanup"):
            simulate.ground_truth("x", seg=self.seg, clean={"vessel": 1})
        with self.assertRaisesRegex(ValueError, "regions"):
            simulate.ground_truth("x", seg=self.seg, clean=False, atrophy={"change": -0.1})

    def test_the_crop_of_the_deepmriprep_grid(self):
        shape = tuple(len(range(*c.indices(n))) for c, n in zip(simulate.DEEPMRIPREP_CROP, (339, 411, 339)))
        self.assertEqual(shape, (336, 384, 336))
        moved = crop_affine(np.diag([0.5, 0.5, 0.5, 1.0]), simulate.DEEPMRIPREP_CROP)
        np.testing.assert_allclose(moved[:3, 3], [0.5, 7.5, 0.0])


def _seg_with_scan():
    """The made-up brain of :func:`_seg`, with the scan it would come from.

    The scan has voxels of 0.7 mm, is stored with its first axis running to
    the left, is turned against the working grid, shows the head 10% smaller
    (the registration to the template enlarged it) and reaches further than
    the working grid.  It is half as bright as the bias-corrected scan.
    """
    from scipy import ndimage

    seg = _seg()
    seg["corrected"] = seg["corrected"].copy()
    seg["corrected"][12:28, 14:30, :8] = 250.0          # a neck that leaves the working grid at its lower end
    a, b = np.deg2rad(8.0), np.deg2rad(-5.0)
    turn = (np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
            @ np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]]))
    world = np.eye(4)                                   # millimetres of the scan -> of the template
    world[:3, :3] = 1.1 * turn
    world[:3, 3] = [0.6, -0.4, 0.3]
    shape = (40, 42, 38)
    centre = np.linalg.solve(world, seg["grid"].affine @ np.append((np.array(seg["label"].shape) - 1) / 2, 1))[:3]
    affine = np.diag([-0.7, 0.7, 0.7, 1.0])
    affine[:3, 3] = centre - affine[:3, :3] @ ((np.array(shape) - 1) / 2)
    to_grid = np.linalg.solve(seg["grid"].affine, world @ affine)
    data = 0.5 * ndimage.affine_transform(seg["corrected"], to_grid[:3, :3], offset=to_grid[:3, 3],
                                          output_shape=shape, order=1, mode="nearest")
    seg["scan"] = nib.Nifti1Image(data.astype(np.float32), affine)
    seg["scan"].header.set_sform(affine, code=1)
    seg["world"] = world
    return seg


def _seg_on_the_scan():
    """The made-up brain of :func:`_seg`, made on the scan as the front end does by default.

    The scan has voxels of 1 mm and is stored with its first axis running to
    the left; the anatomy lies on it at 0.5 mm along the same axes, two by two
    by two to a scan voxel, and covers all of it but two scan voxels at every
    face.  The registration turns the scan and enlarges it by 1.1.
    """
    from scipy import ndimage

    seg = _seg()
    fine_shape = seg["label"].shape                                   # (40, 44, 36)
    shape = tuple(n // 2 + 4 for n in fine_shape)                     # (24, 26, 22)
    scan_affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    scan_affine[:3, 3] = [12.0, -13.0, -11.0]
    to_scan_voxel = np.eye(4)                                         # fine voxel -> scan voxel
    to_scan_voxel[:3, :3] = 0.5 * np.eye(3)
    to_scan_voxel[:3, 3] = 2 - 0.25                                   # two scan voxels in, at their face
    affine = scan_affine @ to_scan_voxel
    a = np.deg2rad(8.0)
    world = np.eye(4)
    world[:3, :3] = 1.1 * np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    world[:3, 3] = [0.6, -0.4, 0.3]
    # the scan: what the head looks like, half as bright as the bias-corrected scan, and a neck below
    corrected = seg["corrected"].copy()
    corrected[12:28, 14:30, :8] = 250.0
    seg["corrected"] = corrected
    to_fine = np.linalg.inv(to_scan_voxel)
    data = 0.5 * ndimage.affine_transform(corrected, to_fine[:3, :3], offset=to_fine[:3, 3], output_shape=shape,
                                          order=1, mode="nearest")
    scan = nib.Nifti1Image(data.astype(np.float32), scan_affine)
    scan.header.set_sform(scan_affine, code=1)
    template_shape = (50, 56, 46)
    centre = world @ affine @ np.append((np.array(fine_shape) - 1) / 2, 1)
    template = np.diag([0.5, 0.5, 0.5, 1.0])
    template[:3, 3] = centre[:3] - 0.5 * (np.array(template_shape) - 1) / 2
    seg.update(grid=nib.Nifti1Image(np.zeros(fine_shape, np.uint8), affine), space="scan", world=world,
               template_affine=world @ affine, template_grid={"shape": template_shape, "affine": template},
               scan=scan)
    return seg


class TestAnAnatomyMadeOnTheScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seg = _seg_on_the_scan()
        cls.truth = simulate.ground_truth("/data/sub-07/anat/sub-07_T1w.nii.gz", seg=cls.seg, clean=False)
        cls.plain = simulate.acquire(cls.truth, snr=0, bias_percent=0)

    def test_the_truth_knows_where_it_was_made(self):
        self.assertEqual(self.truth["space"], "scan")
        np.testing.assert_allclose(self.truth["to_scan"], self.seg["grid"].affine)
        np.testing.assert_allclose(self.truth["template_affine"], self.seg["world"] @ self.seg["grid"].affine)
        self.assertEqual(self.truth["parameters"]["AnatomySpace"], "scan")
        self.assertEqual(self.truth["settings"]["Space"], "scan")

    def test_on_the_scan_every_voxel_is_the_mean_of_two_by_two_by_two(self):
        acq = self.plain
        self.assertEqual(acq["image"].shape, self.seg["scan"].shape)
        np.testing.assert_allclose(acq["affine"], self.seg["scan"].affine)
        fine = self.truth["fractions"]
        blocks = fine.reshape(20, 2, 22, 2, 18, 2, 3).mean((1, 3, 5))
        np.testing.assert_allclose(acq["fractions"][2:-2, 2:-2, 2:-2], blocks, atol=1e-6)
        np.testing.assert_array_equal(acq["fractions"][:2], 0)
        # nothing is lost or made: the volumes are those of the anatomy, in the millimetres of the scan
        np.testing.assert_allclose(acq["fractions"].sum((0, 1, 2), dtype=np.float64),
                                   fine.sum((0, 1, 2), dtype=np.float64) / 8, rtol=1e-6)

    def test_the_image_on_the_scan(self):
        white = self.plain["fractions"][..., 2] > 0.9999
        self.assertGreater(int(white.sum()), 20)
        self.assertAlmostEqual(float(self.plain["image"][white].mean()), 400.0, delta=6.0)
        self.assertGreaterEqual(float(self.plain["image"].min()), 0.0)
        # beyond the grid of the anatomy, at the faces, the scan brought to the corrected intensities
        scan = np.asarray(self.seg["scan"].dataobj)
        outer = np.zeros(scan.shape, bool)
        outer[0], outer[-1] = True, True
        bright = outer & (scan > 50)
        if bright.any():
            np.testing.assert_allclose(self.plain["image"][bright], 2 * scan[bright], rtol=0.1)

    def test_on_the_grid_of_the_anatomy_nothing_is_averaged(self):
        acq = simulate.acquire(self.truth, grid="anatomy", snr=0, bias_percent=0)
        self.assertIs(acq["fractions"], self.truth["fractions"])
        np.testing.assert_allclose(acq["affine"], self.seg["grid"].affine)
        self.assertEqual(acq["parameters"]["Space"], "scan")
        with tempfile.TemporaryDirectory() as folder:
            files = simulate.write(self.truth, simulate.acquire(self.truth, grid="anatomy", snr=40), out_dir=folder)
            # in the space of the scan, but not on its voxels
            self.assertEqual(files["T1w"].name, "sub-07_res-0p5mm_desc-snr40Rf30T2_T1w.nii.gz")
            self.assertEqual(int(nib.load(files["T1w"]).header["sform_code"]), 1)

    def test_in_template_space_the_head_is_larger(self):
        acq = simulate.acquire(self.truth, grid="working", snr=0, bias_percent=0)
        self.assertEqual(acq["image"].shape, (50, 56, 46))
        np.testing.assert_allclose(acq["affine"], self.seg["template_grid"]["affine"])
        self.assertEqual((acq["parameters"]["Space"], acq["parameters"]["AnatomySpace"]),
                         ("MNI152NLin2009cAsym", "scan"))
        on_scan = self.truth["fractions"].sum((0, 1, 2), dtype=np.float64) * 0.5 ** 3
        on_template = acq["fractions"].sum((0, 1, 2), dtype=np.float64) * 0.5 ** 3
        np.testing.assert_allclose(on_template, on_scan * 1.1 ** 3, rtol=2e-3)
        # at a coarser voxel size and back on the 0.5 mm grid, where the ground truth stays
        back = simulate.acquire(self.truth, grid="working", snr=0, bias_percent=0, resolution=1.0, upsample=True)
        self.assertEqual(back["image"].shape, (50, 56, 46))
        self.assertIs(back["fractions"], simulate.acquire(self.truth, grid="working", snr=0, bias_percent=0,
                                                          resolution=1.0, upsample=True)["fractions"])
        np.testing.assert_allclose(back["fractions"], acq["fractions"], atol=1e-6)
        self.assertEqual(back["tags"], "Acq1mm")
        with self.assertRaisesRegex(ValueError, "339 x 411 x 339"):
            simulate.acquire(self.truth, grid="deepmriprep")

    def test_a_thickness_is_one_of_the_scan(self):
        regions = np.full(self.seg["label"].shape, 100, np.uint8)          # all of it one cortical parcel
        with mock.patch("t1sim.simulate.atlas.to_grid", return_value=regions):
            on_scan = simulate.ground_truth("x", seg=self.seg, clean=False, thickness=2.5)
            in_template = simulate.ground_truth("x", seg=_seg_with_scan(), clean=False, thickness=2.5)
        # along a ray of the grid of the anatomy, 0.5 mm of the scan
        centre = tuple(n // 2 for n in on_scan["label"].shape)
        self.assertAlmostEqual(float(on_scan["fractions"][centre[0]:, centre[1], centre[2], 1].sum()) * 0.5,
                               2.5, delta=0.2)
        # and in the image on the grid of the scan, of 1 mm voxels
        acq = simulate.acquire(on_scan, snr=0, bias_percent=0)
        middle = tuple(n // 2 for n in acq["fractions"].shape[:3])
        self.assertAlmostEqual(float(acq["fractions"][middle[0]:, middle[1], middle[2], 1].sum()), 2.5, delta=0.3)
        # made in template space, the same 2.5 mm are 2.5 mm of the template: 2.5 / 1.1 of the subject
        centre = tuple(n // 2 for n in in_template["label"].shape)
        template_mm = float(in_template["fractions"][centre[0]:, centre[1], centre[2], 1].sum()) * 0.5
        self.assertAlmostEqual(template_mm, 2.5, delta=0.2)
        self.assertEqual((on_scan["parameters"]["AnatomySpace"], in_template["parameters"]["AnatomySpace"]),
                         ("scan", "template"))


class TestTheGridOfTheScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seg = _seg_with_scan()
        cls.scan = cls.seg["scan"]
        cls.truth = simulate.ground_truth("/data/sub-07/anat/sub-07_T1w.nii.gz", seg=cls.seg, clean=False)
        cls.plain = simulate.acquire(cls.truth, grid="scan", snr=0, bias_percent=0)

    def test_the_image_and_its_ground_truth_lie_on_the_scan(self):
        acq = self.plain
        self.assertEqual(acq["image"].shape, self.scan.shape)
        self.assertEqual(acq["fractions"].shape, self.scan.shape + (3,))
        np.testing.assert_allclose(acq["affine"], self.scan.affine)
        np.testing.assert_allclose(acq["parameters"]["VoxelSize"], [0.7, 0.7, 0.7], atol=1e-4)
        self.assertEqual((acq["parameters"]["Grid"], acq["parameters"]["Space"]), ("scan", "scan"))
        np.testing.assert_allclose(acq["label"], frontend.label_from_fractions(acq["fractions"]), atol=1e-6)
        # the same object as the scan, voxel by voxel: bright where the scan is bright
        scan = np.asarray(self.scan.dataobj)
        self.assertGreater(float(np.corrcoef(acq["image"].ravel(), scan.ravel())[0, 1]), 0.75)

    def test_the_head_has_the_size_of_the_subject(self):
        on_grid = self.truth["fractions"].sum((0, 1, 2), dtype=np.float64) * 0.5 ** 3
        on_scan = self.plain["fractions"].sum((0, 1, 2), dtype=np.float64) * 0.7 ** 3
        # the registration enlarged the head by 1.1 along every axis
        np.testing.assert_allclose(on_scan, on_grid / 1.1 ** 3, rtol=2e-3)
        self.assertLessEqual(float(self.plain["fractions"].sum(-1).max()), 1 + 1e-5)

    def test_pure_white_matter_has_its_intensity(self):
        white = self.plain["fractions"][..., 2] > 0.9999
        self.assertGreater(int(white.sum()), 200)
        self.assertAlmostEqual(float(self.plain["image"][white].mean()), 400.0, delta=4.0)

    def test_beyond_the_working_grid_the_image_is_the_scan(self):
        from t1sim import artefacts

        truth = self.truth
        lattice = artefacts.ObliqueAcquisition(truth["ideal"].shape, truth["affine"], self.scan.shape,
                                               truth["world"] @ self.scan.affine)
        beyond = lattice.coverage() == 0
        self.assertGreater(float(beyond.mean()), 0.2)
        scan = np.asarray(self.scan.dataobj)
        bright = beyond & (scan > 50)
        self.assertGreater(int(bright.sum()), 500)
        # brought to the intensities of the corrected scan, which is twice as bright here
        np.testing.assert_allclose(self.plain["image"][bright], 2 * scan[bright], rtol=0.05)
        # and with the bias field of the simulation, continued beyond the grid it was made on
        biased = simulate.acquire(truth, grid="scan", snr=0, bias_percent=30)
        self.assertEqual(biased["bias"].shape, self.scan.shape)
        np.testing.assert_allclose(biased["image"][bright], (self.plain["image"] * biased["bias"])[bright], rtol=1e-3)
        self.assertGreater(float(biased["bias"][beyond].min()), 0.7)

    def test_the_noise_is_white_on_the_scan_and_the_ground_truth_is_made_once(self):
        noisy = simulate.acquire(self.truth, grid="scan", snr=20, bias_percent=0)
        white = self.plain["fractions"][..., 2] > 0.9999
        self.assertAlmostEqual(float((noisy["image"] - self.plain["image"])[white].std()), 20.0, delta=2.0)
        again = simulate.acquire(self.truth, grid="scan", snr=40, bias_percent=0)
        self.assertIs(again["fractions"], noisy["fractions"])
        self.assertIs(again["label"], noisy["label"])
        np.testing.assert_array_equal(noisy["fractions"], self.plain["fractions"])

    def test_the_jacobian_of_an_atrophy_comes_along_and_is_one_where_nothing_was_deformed(self):
        # a copy of the ground truth with a Jacobian: what is kept for the scan must not be that of the original
        shrunk = dict(self.truth, jacobian=np.full(self.truth["label"].shape, 0.9, np.float32))
        acq = simulate.acquire(shrunk, grid="scan", snr=0, bias_percent=0)
        self.assertEqual(acq["jacobian"].shape, self.scan.shape)
        brain = acq["fractions"].sum(-1) > 0.999
        np.testing.assert_allclose(acq["jacobian"][brain], 0.9, atol=1e-4)
        np.testing.assert_allclose(acq["jacobian"][0, 0, 0], 1.0, atol=1e-6)        # beyond the working grid
        self.assertIsNone(simulate.acquire(self.truth, grid="scan", snr=0, bias_percent=0)["jacobian"])

    def test_a_copy_with_another_scan_does_not_get_the_ground_truth_of_this_one(self):
        first = simulate.acquire(self.truth, snr=0, bias_percent=0)
        scan = self.scan
        larger = nib.Nifti1Image(np.pad(np.asarray(scan.dataobj), 2), scan.affine @ np.array(
            [[1, 0, 0, -2], [0, 1, 0, -2], [0, 0, 1, -2], [0, 0, 0, 1.0]]))
        other = dict(self.truth, scan_image=larger)                  # shares the kept ground truth
        second = simulate.acquire(other, snr=0, bias_percent=0)
        self.assertEqual(second["fractions"].shape, larger.shape + (3,))
        np.testing.assert_allclose(second["fractions"][2:-2, 2:-2, 2:-2], first["fractions"], atol=1e-6)

    def test_another_voxel_size_stays_on_the_axes_of_the_scan(self):
        coarse = simulate.acquire(self.truth, grid="scan", snr=0, bias_percent=0, resolution=1.4)
        self.assertEqual(coarse["image"].shape, (20, 21, 19))
        np.testing.assert_allclose(coarse["parameters"]["VoxelSize"], [1.4, 1.4, 1.4], atol=1e-4)
        np.testing.assert_allclose(coarse["affine"][:3, :3], 2 * self.scan.affine[:3, :3], atol=1e-6)
        fine = self.plain["fractions"].sum((0, 1, 2), dtype=np.float64) * 0.7 ** 3
        np.testing.assert_allclose(coarse["fractions"].sum((0, 1, 2), dtype=np.float64) * 1.4 ** 3, fine, rtol=5e-3)

    def test_the_names_carry_no_template_space(self):
        with tempfile.TemporaryDirectory() as folder:
            files = simulate.write(self.truth, simulate.acquire(self.truth, grid="scan", snr=40), out_dir=folder)
            self.assertEqual(files["T1w"].name, "sub-07_desc-snr40Rf30T2_T1w.nii.gz")
            self.assertEqual(files["dseg"].name, "sub-07_dseg.nii.gz")
            self.assertEqual(files["probseg"]["GM"].name, "sub-07_label-GM_probseg.nii.gz")
            image = nib.load(files["T1w"])
            self.assertEqual(image.shape, self.scan.shape)
            np.testing.assert_allclose(image.affine, self.scan.affine, atol=1e-5)
            self.assertEqual(int(image.header["sform_code"]), 1)           # the scanner, not the template
            coarse = simulate.acquire(self.truth, grid="scan", snr=40, resolution=1.4)
            self.assertEqual(simulate.write(self.truth, coarse, out_dir=folder)["T1w"].name,
                             "sub-07_res-1p4mm_desc-snr40Rf30T2_T1w.nii.gz")
            # in template space the code stays that of the template
            files = simulate.write(self.truth, simulate.acquire(self.truth, snr=40, grid="working"), out_dir=folder)
            self.assertEqual(int(nib.load(files["T1w"]).header["sform_code"]), 4)
            self.assertIn("_space-MNI152NLin2009cAsym_res-0p5mm_", files["T1w"].name)

    def test_the_grid_of_the_scan_is_the_default(self):
        acq = simulate.acquire(self.truth, snr=0, bias_percent=0)
        self.assertEqual(acq["parameters"]["Grid"], "scan")
        np.testing.assert_array_equal(acq["image"], self.plain["image"])

    def test_nothing_is_below_zero_in_what_is_written(self):
        # the cut of k-space and the splines swing below 0 next to the bright scalp, and so does ringing
        for options in (dict(), dict(ringing=2), dict(resolution=1.4), dict(grid="working", resolution=1.0, upsample=True)):
            with self.subTest(options=options):
                acq = simulate.acquire(self.truth, **{"snr": 0, "bias_percent": 30, **options})
                self.assertGreaterEqual(float(acq["image"].min()), 0.0)
                self.assertGreaterEqual(float(acq["fractions"].min()), 0.0)
                self.assertLessEqual(float(acq["fractions"].sum(-1).max()), 1 + 1e-5)

    def test_what_cannot_be_done_on_the_scan_is_refused(self):
        with self.assertRaisesRegex(ValueError, "upsample"):
            simulate.acquire(self.truth, resolution=1.4, upsample=True)


class TestTheCleanedGroundTruth(unittest.TestCase):
    """The pipeline with a cleanup: what is detected is given, how it is used is tested."""

    def setUp(self):
        self.seg = _seg()
        label = self.seg["label"]
        cortex = np.argwhere(label == 2)
        self.vessel = np.zeros(label.shape, bool)
        self.vessel[tuple(cortex[len(cortex) // 2])] = True
        self.rim = np.zeros(label.shape, bool)
        self.rim[tuple(cortex[len(cortex) // 3])] = True
        nothing = np.zeros(label.shape, bool)
        masks = {"vessels": self.vessel, "dura": nothing, "pve": self.rim, "white": nothing}
        for target, value in (("atlas.to_grid", np.full(label.shape, 100, np.uint8)),      # one cortical parcel
                              ("cleanup.detect", masks)):
            patcher = mock.patch(f"t1sim.simulate.{target}", return_value=value if target == "atlas.to_grid" else None,
                                 side_effect=None if target == "atlas.to_grid" else self.detect)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.masks = masks

    def detect(self, *args, **kwargs):
        return {name: mask.copy() for name, mask in self.masks.items()}

    def test_the_image_shows_what_the_ground_truth_rejects(self):
        truth = simulate.ground_truth("/data/sub-07/anat/sub-07_T1w.nii.gz", seg=self.seg)
        self.assertIsNot(truth["fractions"], truth["image_fractions"])
        # the vessel is CSF in the ground truth and has the intensity of GM in the image
        np.testing.assert_array_equal(truth["fractions"][self.vessel], [[1, 0, 0]])
        self.assertEqual(float(truth["label"][self.vessel][0]), 1.0)
        self.assertAlmostEqual(float(truth["ideal"][self.vessel][0]), 300.0, places=3)
        # the rim is CSF and WM with the intensity of the image: (400 - 300) / (400 - 100) of CSF
        np.testing.assert_allclose(truth["fractions"][self.rim], [[1 / 3, 0, 2 / 3]], atol=1e-6)
        self.assertAlmostEqual(float(truth["label"][self.rim][0]), 3 - 2 / 3, places=5)
        np.testing.assert_allclose(truth["label"], frontend.label_from_fractions(truth["fractions"]), atol=1e-6)
        self.assertEqual(truth["parameters"]["LabelCleanup"]["VolumeMl"]["vessels"], round(0.125 / 1000, 2))
        self.assertTrue(truth["cleaned"])

    def test_the_files_pair_as_deepmriprep_train_pairs_them(self):
        truth = simulate.ground_truth("/data/sub-07/anat/sub-07_T1w.nii.gz", seg=self.seg)
        with tempfile.TemporaryDirectory() as folder:
            files = simulate.write(truth, simulate.acquire(truth, snr=40, grid="working"), out_dir=folder)
            self.assertEqual(files["dseg"].name, "sub-07_space-MNI152NLin2009cAsym_res-0p5mm_desc-Clean_dseg.nii.gz")
            # pair_simulations: the desc of the label without "Clean" ends the desc of the image
            image_desc = re.search(r"_desc-([A-Za-z0-9]+)_T1w", files["T1w"].name).group(1)
            label_desc = re.search(r"_desc-([A-Za-z0-9]+)_dseg", files["dseg"].name).group(1)
            self.assertTrue(label_desc.endswith("Clean"))
            self.assertTrue(image_desc.endswith(label_desc[:-5]))
            self.assertEqual(files["T1w"].name.split("_desc-")[0], files["dseg"].name.split("_desc-")[0])
            np.testing.assert_allclose(nib.load(files["probseg"]["GM"]).get_fdata(), truth["fractions"][..., 1],
                                       atol=0.5 / 255 + 1e-6)
            sidecar = json.loads(Path(str(files["dseg"]).replace(".nii.gz", ".json")).read_text())
            self.assertEqual(sidecar["GroundTruthSettings"]["Cleanup"], {"vessels": True, "dura": 4.0, "pve": True})
            self.assertEqual(sidecar["GroundTruthSettings"]["Grid"], "working")

    def test_a_rebuilt_cortex_is_not_cleaned(self):
        # everything the detection would take lies in the cortex a thickness rebuilds
        self.masks["dura"] = self.seg["label"] == 2
        truth = simulate.ground_truth("x", seg=self.seg, thickness=2.5)
        # 2.5 mm are 5 voxels of cortex along a ray, in the ground truth as in the image
        centre = tuple(n // 2 for n in truth["label"].shape)
        for name in ("fractions", "image_fractions"):
            along = truth[name][centre[0]:, centre[1], centre[2], 1]
            self.assertAlmostEqual(float(along.sum()) * 0.5, 2.5, delta=0.3, msg=name)
        self.assertEqual(truth["tags"], "Thickness25mm")
        self.assertEqual(truth["parameters"]["LabelCleanup"]["VolumeMl"]["dura"], 0.0)

    def test_a_structure_that_a_thickness_keeps_is_still_cleaned(self):
        # one half of the brain is no cortex: it keeps its labels, and with them what the cleanup finds there
        shape = self.seg["label"].shape
        half = np.arange(shape[0])[:, None, None] * np.ones(shape) > shape[0] / 2 + 3
        regions = np.where(half, 36, 100).astype(np.uint8)
        self.masks["dura"] = self.seg["label"] == 2
        with mock.patch("t1sim.simulate.atlas.to_grid", return_value=regions):
            truth = simulate.ground_truth("x", seg=self.seg, thickness=2.5)
        centre = tuple(n // 2 for n in shape)
        kept = (slice(centre[0] + 6, None), centre[1], centre[2], 1)
        rebuilt = truth["fractions"][:centre[0], centre[1], centre[2], 1]
        # the image keeps the 1.5 mm of cortex there; in the ground truth all of it that was pure became CSF
        self.assertAlmostEqual(float(truth["image_fractions"][kept].sum()) * 0.5, 1.5, delta=0.2)
        self.assertLess(float(truth["fractions"][kept].sum()) * 0.5, 0.7)
        self.assertAlmostEqual(float(rebuilt.sum()) * 0.5, 2.5, delta=0.3)


@unittest.skipUnless(HAVE_TORCH, "torch is needed for the deformations")
class TestAtrophyInThePipeline(unittest.TestCase):
    """Two neighbouring regions of an atlas that is given as a file."""

    @classmethod
    def setUpClass(cls):
        cls.seg = _seg()
        shape = cls.seg["label"].shape
        x = np.arange(shape[0])[:, None, None] * np.ones(shape)
        regions = np.where(cls.seg["label"] > 0, np.where(x < shape[0] / 2, 1, 2), 0).astype(np.uint8)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.atlas = str(Path(cls._tmp.name) / "halves.nii.gz")
        nib.save(nib.Nifti1Image(regions, cls.seg["template_mat"]), cls.atlas)
        cls.regions = regions
        cls.both = simulate.ground_truth("/data/sub-07/anat/sub-07_T1w.nii.gz", seg=cls.seg, clean=False,
                                         atrophy={"atlas": cls.atlas, "regions": [1, 2], "change": -0.1})
        cls.one = simulate.ground_truth("/data/sub-07/anat/sub-07_T1w.nii.gz", seg=cls.seg, clean=False,
                                        atrophy={"atlas": cls.atlas, "regions": [1], "change": -0.1})

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_an_image_of_another_deformation_is_not_replaced(self):
        """The deformation follows from the ground truth; its cleanup and its lesions are not in the name of the image."""
        plain = simulate.ground_truth("/data/sub-07/anat/sub-07_T1w.nii.gz", seg=self.seg, clean=False)
        others = ({"Cleanup": {"vessels": True, "dura": 4.0, "pve": True}}, {"Lesions": "label"})
        for truth, refused in ((self.one, True), (plain, False)):
            acquired = simulate.acquire(truth, grid="working")
            for changed in others:
                with self.subTest(changed=changed, refused=refused), tempfile.TemporaryDirectory() as folder:
                    simulate.write(truth, acquired, out_dir=folder)
                    other = dict(truth, settings={**truth["settings"], **changed}, cleaned="Cleanup" in changed)
                    if refused:
                        with self.assertRaisesRegex(FileExistsError, f"the image of .*{next(iter(changed))}"):
                            simulate.write(other, acquired, out_dir=folder)
                    else:                               # one image with two ground truths
                        simulate.write(other, acquired, out_dir=folder)
                        self.assertEqual(len(list(Path(folder).glob("*_dseg.nii.gz"))), 2)
                        self.assertEqual(len(list(Path(folder).glob("*_T1w.nii.gz"))), 1)

    def test_every_region_reaches_what_was_asked_for(self):
        done = self.both["parameters"]["Atrophy"]
        self.assertEqual([step["Region"] for step in done], [1, 2])
        for step in done:
            self.assertAlmostEqual(step["Achieved"], -0.1, delta=0.005)
            self.assertLess(step["ChangeInRegion"], -0.05)
            self.assertLess(step["TissueChangeMl"]["GM"], 0)
            self.assertGreater(step["TissueChangeMl"]["CSF"], 0)

    def test_the_sidecar_holds_the_change_of_the_fractions_that_are_written(self):
        before = self.seg["fractions"].sum((0, 1, 2), dtype=np.float64) * 0.125 / 1000
        after = self.both["fractions"].sum((0, 1, 2), dtype=np.float64) * 0.125 / 1000
        steps = self.both["parameters"]["Atrophy"]
        for index, tissue in enumerate(frontend.TISSUES):
            total = sum(step["TissueChangeMl"][tissue] for step in steps)
            self.assertAlmostEqual(total, after[index] - before[index], delta=0.002)

    def test_the_names(self):
        self.assertEqual(self.one["tags"], "halvesRoi1Thin10")
        self.assertEqual(self.both["tags"], "halvesMulti")
        thicker = simulate.ground_truth("x", seg=self.seg, clean=False,
                                        atrophy={"atlas": self.atlas, "regions": [1], "change": 0.1})
        self.assertEqual(thicker["tags"], "halvesRoi1ThinPlus10")       # not the name of a loss of 10%

    def test_the_jacobian_of_two_regions_is_chained(self):
        jacobian = self.both["jacobian"]
        self.assertEqual(jacobian.shape, self.seg["label"].shape)
        first = self.one["jacobian"]
        # far from the second region the first deformation is all there is
        far = np.zeros(jacobian.shape, bool)
        far[:6] = True
        np.testing.assert_allclose(jacobian[far], first[far], atol=0.02)
        # the grey matter that was there, times the Jacobian, is the grey matter that is left
        gm = self.seg["fractions"][..., 1].astype(np.float64)
        left = float(self.both["fractions"][..., 1].sum(dtype=np.float64))
        self.assertAlmostEqual(float((gm * jacobian).sum()) / left, 1.0, delta=0.03)

    def test_the_jacobian_is_written_with_the_space_it_lies_in(self):
        acquired = simulate.acquire(self.one, snr=40, grid="working")
        with tempfile.TemporaryDirectory() as folder:
            files = simulate.write(self.one, acquired, out_dir=folder)
            self.assertTrue(files["jacobian"].name.endswith("_desc-halvesRoi1Thin10_jacobian.nii.gz"))
            np.testing.assert_allclose(nib.load(files["jacobian"]).get_fdata(), self.one["jacobian"], atol=1e-6)
            sidecar = json.loads(Path(str(files["jacobian"]).replace(".nii.gz", ".json")).read_text())
            self.assertIn("BEFORE the atrophy", sidecar["Description"])
            self.assertEqual(sidecar["SimulationParameters"]["Atrophy"][0]["Region"], 1)
            self.assertNotIn("jacobian", simulate.write(self.one, acquired, out_dir=folder, save_jacobian=False))


if __name__ == "__main__":
    unittest.main()
