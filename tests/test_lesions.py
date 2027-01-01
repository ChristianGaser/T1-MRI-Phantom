"""White matter hyperintensities: which dark places are found, and what becomes of them."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from t1sim import lesions, simulate  # noqa: E402
from test_bids_simulate import _seg  # noqa: E402


def brain():
    """A ball of white matter in 3 mm of cortex and 5 mm of CSF, with a ventricle and a nucleus; 1 mm voxels."""
    x, y, z = np.indices((84, 84, 84)) - 41.5
    radius = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    label = np.select([radius < 7, radius < 30, radius < 33, radius < 38], [1.0, 3.0, 2.0, 1.0], 0.0)
    regions = np.select([radius < 7, radius < 29, radius < 38], [51, 44, 101], 0).astype(np.uint8)
    nucleus = (x + 12) ** 2 + y ** 2 + z ** 2 < 16
    label[nucleus], regions[nucleus] = 2.2, 57
    return label.astype(np.float32), regions, (x, y, z), radius


@unittest.skipUnless(importlib.util.find_spec("cat_surf"), "cat_surf is needed for lesion detection")
class Detection(unittest.TestCase):
    def setUp(self):
        self.label, self.regions, self.at, self.radius = brain()
        self.prior = np.full(self.label.shape, 0.5, dtype=np.float32)

    def find(self, label=None):
        return lesions.detect(self.label if label is None else label, np.eye(4), self.regions, self.prior)

    def ball(self, centre, radius):
        return sum((a - c) ** 2 for a, c in zip(self.at, centre)) < radius ** 2

    def test_a_brain_without_lesions(self):
        self.assertEqual(self.find().sum(), 0)
        self.assertEqual(lesions.detect(np.zeros((9, 9, 9), np.float32), np.eye(4), np.zeros((9, 9, 9), np.uint8),
                                        np.ones((9, 9, 9), np.float32)).sum(), 0)

    def test_an_island_in_the_white_matter(self):
        lesion, around = self.ball((0, 18, 0), 3.5), self.ball((0, 18, 0), 4.6)
        self.label[around] = 2.8
        self.label[lesion] = 2.1
        np.testing.assert_array_equal(self.find(), around)                # with the paler tissue around its core

    def test_at_the_ventricle(self):
        cap = self.ball((0, 9, 0), 4.5) & (self.radius >= 7)
        self.label[cap] = 2.3
        found = self.find()
        self.assertGreater((found & cap).sum(), 0.8 * cap.sum())
        self.assertEqual((found & ~cap).sum(), 0)

    def test_what_is_no_lesion(self):
        cases = {"mixed voxels around the ventricle": ((self.radius >= 7) & (self.radius < 8.2), 2.0),
                 "the plexus in the ventricle": (self.ball((0, 0, 0), 3), 2.0),
                 "a thicker cortex": ((self.radius > 27.5) & (self.radius < 30), 2.0),
                 "a slightly darker place": (self.ball((0, 18, 0), 5), 2.7),
                 "a single voxel": (self.ball((0, 18, 0), 1.2), 2.0),
                 "a lacune": (self.ball((0, 18, 0), 3), 1.0)}
        for name, (where, value) in cases.items():
            with self.subTest(name):
                label = self.label.copy()
                label[where] = value
                self.assertEqual(self.find(label).sum(), 0)

    def test_the_bottom_of_a_closed_sulcus(self):
        """Cortex without CSF in sight, 14 mm below the surface: it hangs on the rest by a sheet of grey matter."""
        x, y, z = self.at
        sulcus = (np.abs(x) < 3) & (np.abs(y) < 9) & (z > 16) & (self.radius < 31)
        self.label[sulcus] = 2.1
        self.prior[:] = 0.2
        self.assertEqual(self.find().sum(), 0)
        cut = sulcus & (z > 22) & (z < 25)                               # without the sheet it is an island
        self.label[cut] = 3
        self.assertGreater(self.find().sum(), 500)

    def test_a_lesion_that_touches_the_cortex(self):
        lesion = self.ball((0, 22, 0), 7) & (self.radius < 31)
        self.label[lesion] = 2.1
        found = self.find()                                              # where lesions are likely
        self.assertGreater((found & lesion & (self.radius < 24)).sum(), 300)
        self.assertEqual((found & (self.radius > 30)).sum(), 0)

    def test_the_atlas_has_a_say(self):
        self.label[self.ball((0, 18, 0), 4)] = 2.1
        self.prior[:] = 0.05
        self.assertEqual(self.find().sum(), 0)


class TheGroundTruth(unittest.TestCase):
    """What is detected is given, how it is used is tested."""

    def setUp(self):
        self.seg = _seg()
        cortex = np.argwhere(self.seg["label"] == 2)
        self.lesion = np.zeros(self.seg["label"].shape, bool)
        self.lesion[tuple(cortex[len(cortex) // 2])] = True
        for target, value in (("atlas.to_grid", np.full(self.lesion.shape, 100, np.uint8)), ("wmh.detect", self.lesion)):
            patcher = mock.patch(f"t1sim.simulate.{target}", return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def truth(self, how, **options):
        return simulate.ground_truth("/data/sub-07/anat/sub-07_T1w.nii.gz", seg=self.seg, clean=False, lesions=how, **options)

    def test_keep_label_fill(self):
        keep, label, fill = (self.truth(how) for how in simulate.LESIONS)
        self.assertEqual(float(keep["label"][self.lesion][0]), 2)
        self.assertIsNone(keep["lesions"])
        self.assertNotIn("Lesions", keep["settings"])                     # so that the files of before still fit
        for truth in (label, fill):
            np.testing.assert_array_equal(truth["fractions"][self.lesion], [[0, 0, 1]])
            self.assertEqual(float(truth["label"][self.lesion][0]), 3)
            np.testing.assert_array_equal(truth["fractions"][~self.lesion], keep["fractions"][~self.lesion])
        np.testing.assert_array_equal(label["ideal"], keep["ideal"])      # the image still shows the lesion
        self.assertEqual(float(fill["ideal"][self.lesion][0]), fill["means"]["WM"])
        self.assertEqual(label["parameters"]["WhiteMatterHyperintensities"]["Handling"], "label")
        with self.assertRaisesRegex(ValueError, "lesions is one of"):
            self.truth("close")

    def test_the_files(self):
        with tempfile.TemporaryDirectory() as folder:
            names = {}
            for how in simulate.LESIONS:                                  # all three in one folder
                truth = self.truth(how)
                files = simulate.write(truth, simulate.acquire(truth, snr=40, grid="working"), out_dir=folder)
                names[how] = (files["T1w"].name, files["dseg"].name)
            self.assertEqual(len({image for image, _ in names.values()}), 3)
            self.assertEqual(len({dseg for _, dseg in names.values()}), 3)
            self.assertIn("WmhFilled", names["fill"][0])
            self.assertIn("WmhLabelled", names["label"][0])
            sidecar = json.loads((Path(folder) / names["label"][1].replace(".nii.gz", ".json")).read_text())
            self.assertEqual(sidecar["GroundTruthSettings"]["Lesions"], "label")

    def test_a_rebuilt_cortex_is_another_image(self):
        """With a thickness the cortex is made without the lesions, so the two images of one name differ."""
        keep, label = (self.truth(how, thickness=1.5) for how in ("keep", "label"))
        self.assertFalse(np.array_equal(keep["ideal"], label["ideal"]))
        with tempfile.TemporaryDirectory() as folder:
            simulate.write(keep, simulate.acquire(keep, grid="working"), out_dir=folder)
            with self.assertRaisesRegex(FileExistsError, "the image of .*Lesions"):
                simulate.write(label, simulate.acquire(label, grid="working"), out_dir=folder)


if __name__ == "__main__":
    unittest.main()
