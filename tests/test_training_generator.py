"""The generator of the training images: contrasts, augmentations, and an exact target."""

import importlib.util
import os
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from training_toys import anatomy  # noqa: E402

from t1sim.training import augment, contrast, generator  # noqa: E402
from t1sim.training.contrast import OUTSIDE, VESSELS  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
#: Everything off but the contrast.
QUIET = {name: None for name in augment.AUGMENTATIONS if name != "contrast"}
STILL = {"p": 1.0, "size": 0.0, "stretch": 0.0, "rotate": 0.0, "shear": 0.0, "translate": 0.0}


def plain(family="t2w"):
    return {**QUIET, "contrast": {"weights": {family: 1.0}}}


class Contrasts(unittest.TestCase):
    def test_families_keep_order_and_gaps(self):
        meta, rng = anatomy().meta, np.random.default_rng(0)
        for name, family in contrast.FAMILIES.items():
            for _ in range(50):
                means = contrast.sample(meta, rng, {name: 1.0}).means
                values = [means[t] for t in family.order]
                self.assertTrue(all(b - a >= family.gap for a, b in zip(values, values[1:])), (name, means))
                if family.ranges is not None:
                    self.assertTrue(all(abs(means[a] - means[b]) >= family.gap for a, b in family.apart))
                    self.assertTrue(all(family.ranges[t][0] <= v <= family.ranges[t][1] for t, v in means.items()))

    def test_the_scan_is_rendered_again(self):
        toy = anatomy()
        state = generator.Generator(plain("scan"))(toy, 1)
        brain = (toy.structures != OUTSIDE)
        level = toy.scan / 100
        # give or take the 10% a tissue is changed by, and the offsets of the structures
        self.assertLess(np.abs(state.image - level)[brain].max(), 0.15)
        self.assertGreater(np.corrcoef(state.image[~brain], level[~brain])[0, 1], 0.999)

    def test_the_head_changes_with_the_brain(self):
        toy, likeness = anatomy(), []
        outside = toy.structures == OUTSIDE
        for seed in range(30):
            state = generator.Generator(plain("random"))(toy, seed)
            likeness.append(np.corrcoef(state.image[outside], toy.scan[outside])[0, 1])
            # but the air stays dark, noise floor and all
            self.assertLess(state.contrast.outside[:8].max(), 0.14)
        self.assertLess(min(likeness), 0.3)

    def test_unknown_names(self):
        with self.assertRaisesRegex(ValueError, "unknown contrast ct"):
            contrast.sample(anatomy().meta, np.random.default_rng(0), {"ct": 1.0})
        with self.assertRaisesRegex(ValueError, "no intensities in"):
            contrast.add_tissue(contrast.FAMILIES, "WMH", {"t1w": (0.5, 0.8)})


class Target(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "needs torch")
    def test_exact_under_any_movement(self):
        """The moved image is the mixture of the moved fractions, voxel by voxel."""
        toy = anatomy()
        toy.structures[toy.structures == VESSELS] = 0           # the vessels are not CSF in the image, on purpose
        toy.structures[toy.structures == 3] = 0                 # and a structure has intensities of its own
        config = {**plain(), "affine": {"p": 1.0, "rotate": 20.0}, "deformation": {"p": 1.0, "strength": [4.0, 4.0]}}
        state = generator.Generator(config, shape=(40, 48, 44), target="tissues")(toy, 3)
        inside = state.target.sum(0) > 1 - 1e-5
        self.assertGreater(inside.sum(), 5000)
        means = state.contrast.means
        mixture = sum(state.target[i] * means[t] for i, t in enumerate(toy.meta["tissues"]))
        np.testing.assert_allclose(state.image[inside], mixture[inside], atol=2e-5)
        mixed = (state.target.max(0) < 0.9) & inside
        self.assertGreater(mixed.sum(), 500)

    def test_the_label_is_the_mixture(self):
        toy = anatomy()
        state = generator.Generator(plain())(toy, 3)
        expected = (toy.tissues * np.array([1, 2, 3])[:, None, None, None]).sum(0) / 255
        np.testing.assert_allclose(state.target[0], expected, atol=1e-5)

    def test_vessels_are_csf_and_not_dark(self):
        toy = anatomy()
        state = generator.Generator(plain("scan"))(toy, 3)
        vessel = toy.structures == VESSELS
        np.testing.assert_allclose(state.target[0][vessel], 1)
        self.assertGreater(state.image[vessel].min(), 1.2)

    def test_mirror(self):
        toy = anatomy()
        state = generator.Generator({**plain(), "mirror": {"p": 1.0}})(toy, 3)
        there = generator.Generator(plain())(toy, 3)
        np.testing.assert_allclose(state.target[0], there.target[0][::-1], atol=1e-5)
        point = np.array([10, 20, 30, 1.0])
        mirrored = np.array([toy.shape[0] - 1 - 10, 20, 30, 1.0])
        before = np.array(toy.meta["to_template"]) @ point
        after = np.array(state.anatomy.meta["to_template"]) @ mirrored
        np.testing.assert_allclose(after, before * [-1, 1, 1, 1])


class Seeds(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "needs torch")
    def test_a_sample_follows_from_its_seed(self):
        toy, make = anatomy(), generator.Generator({"strip": {"p": 1.0}, "field_of_view": {"p": 1.0}})
        one, two, other = make(toy, [1, 7]), make(toy, [1, 7]), make(toy, [1, 8])
        np.testing.assert_array_equal(one.image, two.image)
        self.assertNotEqual(one.record["contrast"]["means"], other.record["contrast"]["means"])

    def test_augmentations_do_not_disturb_each_other(self):
        toy = anatomy()
        one = generator.Generator({**plain("random"), "bias": {"p": 1.0}, "noise": {"p": 1.0}})(toy, 5)
        two = generator.Generator({**plain("random"), "noise": {"p": 1.0}})(toy, 5)
        self.assertEqual(one.record["noise"], two.record["noise"])
        self.assertEqual(one.record["contrast"], two.record["contrast"])


class Augmentations(unittest.TestCase):
    def test_interpolation(self):
        """That of scipy, also at the border and beyond it."""
        from scipy import ndimage

        rng = np.random.default_rng(0)
        volumes = rng.random((3, 20, 31, 24), dtype=np.float32)
        coords = (rng.random((3, 9, 17, 13), dtype=np.float32) * 1.3 - 0.15) * np.array([19, 30, 23])[:, None, None, None]
        coords = coords.astype(np.float32)
        coords[:, 0, 0, :4] = np.array([[0, 19, 19, -1], [0, 30, 0, 3], [0, 23, 23, 3]])
        expected = [ndimage.map_coordinates(v, coords, order=1, mode="grid-constant", cval=0.0) for v in volumes]
        np.testing.assert_allclose(generator.interpolate(volumes, coords), np.stack(expected), atol=2e-5)
        with mock.patch.dict(sys.modules, {"torch": None}):                      # as if it were not installed
            np.testing.assert_array_equal(generator.interpolate(volumes, coords), np.stack(expected))

    def test_fit_size(self):
        for brain_ml in (1700.0, 2100.0):
            toy = anatomy(shape=(120, 140, 120), voxel=1.4)
            true = toy.meta["brain_ml"]
            toy.meta["voxel"] = [1.4 * (brain_ml / true) ** (1 / 3)] * 3
            toy.meta["brain_ml"] = brain_ml
            state = generator.Generator({**plain(), "affine": {**STILL, "fit_size": True}})(toy, 0)
            volume = state.brain.sum() * np.prod(state.voxel) / 1000
            self.assertAlmostEqual(volume / augment.NETWORK_BRAIN_ML, 1, delta=0.02)

    def test_resampling_stays_in_place(self):
        x = np.stack(np.meshgrid(*[np.arange(n) for n in (40, 48, 36)], indexing="ij")).astype(float)
        place = np.array([17.3, 25.1, 14.6])[:, None, None, None]
        image = np.exp(-((x - place) ** 2).sum(0) / (2 * 4.0 ** 2)).astype(np.float32)
        low = generator.resample_kspace(image, (20, 31, 36))
        for back in (generator.resample_kspace, generator.resample_linear):
            again = back(low, image.shape)
            centre = [(again * x[a]).sum() / again.sum() for a in range(3)]
            np.testing.assert_allclose(centre, place.ravel(), atol=0.03)
        np.testing.assert_allclose(generator.resample_kspace(low, image.shape), image, atol=0.01)
        thick = generator.average_slices(image, 2, 9)
        np.testing.assert_allclose(thick[..., 0], image[..., :4].mean(-1), atol=1e-6)
        self.assertAlmostEqual(float(thick.mean()), float(image.mean()), places=6)

    def test_resolution_and_native_grid(self):
        toy = anatomy()
        coarse = {"p": 1.0, "voxel_mm": [7.0, 7.0], "slices": 0.0}
        state = generator.Generator({**plain(), "resolution": coarse})(toy, 1)
        self.assertEqual(state.image.shape, toy.shape)
        state = generator.Generator({**plain(), "resolution": {**coarse, "native": 1.0}})(toy, 1)
        self.assertLess(max(state.image.shape), 40)
        np.testing.assert_allclose(np.array(state.image.shape) * state.voxel, np.array(toy.shape) * 3.5)
        self.assertEqual(state.target.shape[1:], toy.shape)

    def test_b0_moves_signal_and_does_not_make_any(self):
        toy = anatomy(shape=(64, 72, 64), voxel=2.6)
        toy.structures[...] = np.where(toy.structures == OUTSIDE, OUTSIDE, 0)
        still = generator.Generator(plain())(toy, 2)
        moved = generator.Generator({**plain(), "b0": {"p": 1.0, "shift_mm": [5.0, 5.0], "width_mm": [18.0, 18.0]}})(toy, 2)
        axis = moved.record["b0"]["axis"]
        self.assertGreater(np.abs(moved.image - still.image).max(), 0.05)
        lines = still.image.sum(axis), moved.image.sum(axis)
        np.testing.assert_allclose(lines[0], lines[1], atol=0.04 * lines[0].max())
        self.assertGreater(np.abs(moved.target - still.target).max(), 0.3)       # the target moves as well

    def test_strip(self):
        toy = anatomy()
        state = generator.Generator({**plain(), "strip": {"p": 1.0, "error": 1.0, "width_mm": 4.0}})(toy, 4)
        true = toy.structures != OUTSIDE
        self.assertTrue((state.image[~state.brain] == 0).all() and (state.target[0][~state.brain] == 0).all())
        wrong = (state.brain != true).sum() / true.sum()
        self.assertTrue(0.01 < wrong < 0.4, wrong)
        self.assertTrue((state.brain & ~true).any() and (~state.brain & true).any())

    def test_field_of_view_keeps_the_brain(self):
        toy = anatomy()
        for seed in range(12):
            state = generator.Generator({**plain(), "field_of_view": {"p": 1.0}})(toy, seed)
            self.assertEqual(state.brain.sum(), (toy.structures != OUTSIDE).sum())
            self.assertEqual(state.image.shape, state.target.shape[1:])

    def test_everything_at_once(self):
        toy = anatomy()
        everything = {name: {"p": 1.0} for name in augment.AUGMENTATIONS}
        everything["kspace"] = {"p": 1.0, "motion": 1.0, "ringing": 1.0}
        if not HAS_TORCH:
            everything["kspace"] = everything["deformation"] = None
        for seed in range(6):
            state = generator.Generator(everything)(toy, seed)
            self.assertTrue(np.isfinite(state.image).all() and np.isfinite(state.target).all())
            self.assertGreaterEqual(state.image.min(), 0)
            self.assertLessEqual(state.target.max(), 3 + 1e-5)

    def test_configuration(self):
        with self.assertRaisesRegex(ValueError, "unknown augmentation spikes"):
            augment.resolve({"spikes": {}})
        with self.assertRaisesRegex(ValueError, "noise has no option sd"):
            augment.resolve({"noise": {"sd": 1}})
        with self.assertRaisesRegex(ValueError, "probability"):
            augment.resolve({"noise": {"p": 2}})
        merged = augment.merge({"noise": {"p": 0.5, "snr": [5, 6]}, "bias": {"p": 1}}, {"noise": {"p": 0.1}, "bias": None})
        self.assertEqual(merged, {"noise": {"p": 0.1, "snr": [5, 6]}, "bias": None})


class Extending(unittest.TestCase):
    """A new augmentation and a new tissue, as docs/training.md describes it."""

    RANGES = {"t1w": (0.5, 0.85), "t2w": (0.5, 0.95), "flair": (0.9, 1.2), "pd": (0.7, 1.0), "random": (0.0, 1.0)}

    def setUp(self):
        @augment.register("lesions", stage="anatomy", p=0.0, radius_mm=8.0)
        def lesions(state, rng, radius_mm):
            """A round lesion in the white matter."""
            wm = state.anatomy.tissues[state.anatomy.meta["tissues"].index("WM")] == 255
            places = np.argwhere(wm)
            centre = places[rng.integers(len(places))]
            grid = np.indices(wm.shape).transpose(1, 2, 3, 0) - centre
            share = np.linalg.norm(grid * state.anatomy.meta["voxel"], axis=-1) < radius_mm
            state.anatomy = state.anatomy.with_tissue("WMH", 3.0, share)
            return int(share.sum())

        self.addCleanup(augment.AUGMENTATIONS.pop, "lesions")

    def test_white_matter_hyperintensities(self):
        toy, tissues = anatomy(), {"WMH": {"label": 3.0, "ranges": self.RANGES}}
        before = np.array(toy.tissues)
        healthy = generator.Generator(plain("flair"), tissues=tissues)(toy, 2)
        config = {**plain("flair"), "lesions": {"p": 1.0}}
        state = generator.Generator(config, tissues=tissues)(toy, 2)
        lesion = state.anatomy.tissues[3] > 0
        self.assertGreater(lesion.sum(), 20)
        self.assertGreater(state.image[lesion].min(), healthy.image[lesion].max())      # bright in a FLAIR
        np.testing.assert_array_equal(state.target, healthy.target)                      # and still white matter
        classes = generator.Generator(config, target="tissues", tissues=tissues)
        self.assertEqual(classes.names(toy.meta), ["CSF", "GM", "WM", "WMH"])
        np.testing.assert_array_equal(classes(toy, 2).target[3] > 0, lesion)             # or a class of its own
        self.assertEqual(generator.Generator(plain(), target="tissues", tissues=tissues)(toy, 2).target.shape[0], 4)
        np.testing.assert_array_equal(toy.tissues, before)                               # the bank is not changed

    def test_every_anatomy_has_its_tissues_in_one_order(self):
        """Whether the bank has one of the configured tissues or not: a class is the same channel in every sample."""
        toy = anatomy()
        tissues = {name: {"label": 3.0, "ranges": self.RANGES} for name in ("tumour", "WMH")}
        classes = generator.Generator(plain(), target="tissues", tissues=tissues)
        with_one = toy.with_tissue("WMH", 3.0, np.zeros(toy.shape))
        for meta in (toy.meta, with_one.meta):
            self.assertEqual(classes.names(meta), ["CSF", "GM", "WM", "tumour", "WMH"])

    def test_the_settings_decide_about_a_tissue_the_bank_has(self):
        """Order of the classes and label: the same whether an anatomy has the lesions or not."""
        toy = anatomy()
        share = np.zeros(toy.shape)
        share[tuple(np.argwhere(toy.tissues[2] == 255)[100:140].T)] = 1
        old = toy.with_tissue("WMH", 3.0, share)
        old.meta["means"] = {**old.meta["means"], "WMH": old.meta["means"]["GM"]}
        tissues = {"tumour": {"label": 1.0, "ranges": self.RANGES}, "WMH": {"label": 2.0, "ranges": self.RANGES}}
        classes = generator.Generator(plain(), target="tissues", tissues=tissues)
        for name, one in (("healthy", toy), ("with lesions", old)):
            with self.subTest(name):
                self.assertEqual(classes.names(one.meta), ["CSF", "GM", "WM", "tumour", "WMH"])
                target = classes(one, 2).target
                self.assertFalse(target[3].any())
                np.testing.assert_allclose(target[4], share if one is old else 0, atol=1e-5)
        labels = generator.Generator(plain(), tissues=tissues)(old, 2)
        np.testing.assert_allclose(labels.target[0][share > 0], 2, atol=1e-5)
        self.assertEqual(old.meta["labels"], [1.0, 2.0, 3.0, 3.0])                       # the bank is not changed


    def test_the_hyperintensities_of_a_bank(self):
        """They need no settings, and are white matter in a target of three classes."""
        toy = anatomy()
        share = np.zeros(toy.shape)
        share[tuple(np.argwhere(toy.tissues[2] == 255)[100:140].T)] = 1
        old = toy.with_tissue("WMH", 3.0, share)
        old.meta["means"] = {**old.meta["means"], "WMH": old.meta["means"]["GM"]}
        for family in contrast.FAMILIES:
            with self.subTest(family=family):
                state = generator.Generator(plain(family))(old, 5)
                np.testing.assert_allclose(state.target[0][share > 0], 3, atol=1e-5)
        classes = generator.Generator(plain(), target="tissues")
        self.assertEqual(classes.names(old.meta), ["CSF", "GM", "WM"])
        np.testing.assert_allclose(classes(old, 5).target, classes(toy, 5).target, atol=1e-5)
        dark = generator.Generator(plain("scan"))(old, 5).image[share > 0]
        self.assertLess(dark.max(), generator.Generator(plain("scan"))(toy, 5).image[share > 0].min())

    def test_defaults_are_checked(self):
        with self.assertRaises(TypeError):
            augment.register("odd", stage="image", p=1.0, wrong=2)(lambda state, rng, right: None)


if __name__ == "__main__":
    unittest.main()
