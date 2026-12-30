"""The front end (:mod:`t1sim.frontend`): what t1sim adds to the segmentation.

The segmentation itself is CAT-Surface's and is tested there.  Here: the
decomposition of the normalised image into tissue fractions, the tissue
intensities read from the mixture of Gaussians, the grid of the anatomy, and
how the steps are chained.
"""

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1sim import frontend, unified  # noqa: E402

HAVE_CAT_SURF = importlib.util.find_spec("cat_surf") is not None


class FakeCatSurf:
    """cat-surf without its algorithms: a filter that adds 1, a segmentation that calls all of a mask GM.

    Args:
        world: The registration it finds.
        las: What LAS makes of a brain voxel, on its scale (WM 1).
        brain: Function of the shape of a grid that gives the brain on it; default: everything.
    """

    def __init__(self, world=np.eye(4), las=2 / 3, brain=None):
        self.world, self.level = np.asarray(world, dtype=float), las
        self.brain = brain or (lambda shape: np.ones(shape, bool))
        self.passes, self.las_call = [], None

    def vol_sanlm(self, data):
        return data + 1

    def vol_bspline_sample(self, volume, grid, align_corners=True, mask_value=None):
        """Linear instead: a ramp comes out the same, and the convention of the positions is tested."""
        assert align_corners and mask_value == 0
        voxels = (grid[..., ::-1].astype(float) + 1) / 2 * (np.array(volume.shape) - 1)
        return map_coordinates(volume, np.moveaxis(voxels, -1, 0), order=1).astype(np.float32)

    def vol_unified_seg(self, src, templates, mat, template_mat, **options):
        self.passes.append(dict(options, data=src, grid=mat))
        if options.get("affine_only"):
            return {"params": {"affine": self.world.tolist(), "skullstripped": 1}}
        brain = self.brain(src.shape)
        prob = np.zeros((*src.shape, 6), np.uint8)
        prob[brain, 0], prob[~brain, 5] = 255, 255
        out = {"prob": prob, "label": np.where(brain, 2, 0).astype(np.float32),
               "corrected": np.full(src.shape, 7, np.float32), "params": dict(TestTheTissueMeans.params)}
        if options["inverse"]:
            out["iy"] = "iy"
        return out

    def vol_las(self, image, label, voxelsize, **options):
        self.las_call = dict(options, image=image, label=label, voxelsize=voxelsize)
        # 0.9 outside of the brain must not survive
        return {"las": np.where(label > 0, self.level, 0.9).astype(np.float32)}


def templates(shape=(9, 10, 8), voxel=1.5):
    """What ``unified.load_templates`` returns, for made-up templates in the storage order of CAT's (LAS)."""
    affine = np.diag([-voxel, voxel, voxel, 1.0])
    affine[:3, 3] = [voxel * (shape[0] - 1) / 2, -voxel * (shape[1] - 1) / 2, -voxel * (shape[2] - 1) / 2]
    return [np.zeros((*shape, 6), np.float32)] * 5, affine


def segment(scan, fake, **options):
    """``frontend.segment`` with stand-ins for cat-surf and the templates."""
    with mock.patch.object(unified, "cat_surf", return_value=fake), \
            mock.patch.object(unified, "load_templates", return_value=templates()):
        return frontend.segment(scan, **options)


class TestTheFractions(unittest.TestCase):
    def fractions(self, *values):
        return frontend.fractions_from_label(np.array(values, dtype=np.float32).reshape(-1, 1, 1))[:, 0, 0]

    def test_pure_tissues(self):
        np.testing.assert_array_equal(self.fractions(1, 2, 3), np.eye(3, dtype=np.float32))

    def test_a_mixture_is_linear_between_two_tissues(self):
        np.testing.assert_allclose(self.fractions(1.25, 2.5), [[.75, .25, 0], [0, .5, .5]])

    def test_darker_than_csf_is_csf_and_brighter_than_wm_is_wm(self):
        np.testing.assert_allclose(self.fractions(0.3, 3.6), [[1, 0, 0], [0, 0, 1]], atol=1e-6)

    def test_nothing_and_far_too_bright_is_no_brain(self):
        np.testing.assert_array_equal(self.fractions(0, 4, 5), np.zeros((3, 3), np.float32))

    def test_they_sum_to_one_inside_the_brain(self):
        label = np.linspace(0.01, 3.99, 500, dtype=np.float32).reshape(-1, 1, 1)
        np.testing.assert_allclose(frontend.fractions_from_label(label).sum(-1), 1, atol=1e-6)

    def test_the_label_comes_back_between_csf_and_wm(self):
        label = np.linspace(1, 3, 201, dtype=np.float32).reshape(-1, 1, 1)
        back = frontend.label_from_fractions(frontend.fractions_from_label(label))
        np.testing.assert_allclose(back, label, atol=1e-6)


class TestTheTissueMeans(unittest.TestCase):
    params = {
        "classes": ["GM", "WM", "CSF", "bone", "soft tissue", "air"],
        "lkp": [0, 1, 1, 2, 2, 3, 4, 5],
        "mg": [1.0, 0.75, 0.25, 0.6, 0.4, 1.0, 1.0, 1.0],
        "mn": [100.0, 160.0, 200.0, 30.0, 90.0, 10.0, 120.0, 1.0],
    }

    def test_gm_and_wm_are_weighted_by_the_mixing_proportions(self):
        means = frontend.tissue_means(self.params)
        self.assertEqual(means["GM"], 100.0)
        self.assertAlmostEqual(means["WM"], 0.75 * 160 + 0.25 * 200)

    def test_csf_is_its_darkest_gaussian(self):
        self.assertEqual(frontend.tissue_means(self.params)["CSF"], 30.0)

    def test_a_class_without_a_gaussian_is_an_error(self):
        params = dict(self.params, lkp=[0, 1, 1, 3, 3, 3, 4, 5])
        with self.assertRaisesRegex(ValueError, "CSF"):
            frontend.tissue_means(params)


class TestTheChain(unittest.TestCase):
    """SANLM, the two passes of the segmentation and LAS."""

    shape = (12, 14, 10)

    def scan(self, value=1.0):
        affine = np.eye(4)
        affine[:3, 3] = -(np.array(self.shape) - 1) / 2
        return nib.Nifti1Image(np.full(self.shape, value, np.float32), affine)

    @staticmethod
    def half(shape):
        """The brain fills the first half of the grid."""
        brain = np.zeros(shape, bool)
        brain[:shape[0] // 2] = True
        return brain

    def test_the_label_is_the_normalised_image_inside_the_mask(self):
        out = segment(self.scan(), FakeCatSurf(las=2.5 / 3, brain=self.half), space="template")
        mask = self.half(out["mask"].shape)
        np.testing.assert_array_equal(out["mask"], mask)
        np.testing.assert_allclose(out["label"][mask], 2.5, atol=1e-6)
        np.testing.assert_array_equal(out["label"][~mask], 0)
        np.testing.assert_allclose(out["fractions"][mask], [[0, .5, .5]] * mask.sum(), atol=1e-6)
        self.assertEqual(out["means"]["CSF"], 30.0)

    def test_las_gets_the_brain_and_the_gm_mean_and_estimates_the_others(self):
        fake = FakeCatSurf(brain=self.half)
        out = segment(self.scan(), fake, space="template")
        self.assertEqual(out["means"]["GM"], 100.0)
        self.assertEqual(tuple(fake.las_call["peaks"]), (0.0, 100.0, 0.0))
        self.assertTrue(fake.las_call["hold_peaks"])
        np.testing.assert_array_equal(fake.las_call["image"], 7 * out["mask"])
        np.testing.assert_array_equal(fake.las_call["label"], 2 * out["mask"])

    def test_the_first_pass_sees_the_scan_as_it_came_and_the_second_the_denoised_one(self):
        rng = np.random.default_rng(0)
        data = 1 + rng.random(self.shape, np.float32)
        affine = self.scan().affine @ np.diag([-1.0, 1, 1, 1])                       # LAS storage
        affine[0, 3] *= -1
        fake = FakeCatSurf()
        segment(nib.Nifti1Image(data, affine), fake, space="template")
        first, second = fake.passes
        np.testing.assert_array_equal(first["data"], data[::-1])
        self.assertEqual(nib.aff2axcodes(first["grid"]), ("R", "A", "S"))
        self.assertTrue(first["affine_only"])
        self.assertFalse(first["sanlm"] or first["ornlm"] or second["sanlm"] or second["ornlm"])
        self.assertGreaterEqual(float(second["data"][second["data"] > 0].min()), 2.0)        # the filter adds 1
        # the registration and the decision of the first pass hold for the second
        self.assertEqual(second["affine_mode"], "fixed")
        np.testing.assert_array_equal(second["affine"], np.eye(4))
        self.assertEqual(second["skullstripped"], 1)

    def test_the_denoised_scan_comes_back_on_the_grid_it_is_stored_on(self):
        data = 1 + np.arange(np.prod(self.shape), dtype=np.float32).reshape(self.shape)
        stored = nib.Nifti1Image(data, np.diag([-0.8, 0.9, 1.1, 1.0]))     # LAS storage, as many scans
        out = segment(stored, FakeCatSurf(), space="template")
        self.assertEqual(out["scan"].shape, stored.shape)
        np.testing.assert_allclose(out["scan"].affine, stored.affine)
        np.testing.assert_array_equal(np.asarray(out["scan"].dataobj), data + 1)   # the stand-in filter adds 1
        # the same for axes in another order
        swapped = nib.Nifti1Image(np.transpose(data, (1, 2, 0)),
                                  np.array([[0, 0, 0.8, 0], [0.9, 0, 0, 0], [0, 1.1, 0, 0], [0, 0, 0, 1.0]]))
        out = segment(swapped, FakeCatSurf(), space="template")
        self.assertEqual(out["scan"].shape, swapped.shape)
        np.testing.assert_array_equal(np.asarray(out["scan"].dataobj), np.asarray(swapped.dataobj) + 1)

    def test_the_deformation_is_handed_on_when_asked_for(self):
        self.assertNotIn("iy", segment(self.scan(), FakeCatSurf(), space="template"))
        out = segment(self.scan(), FakeCatSurf(), deformation=True, space="template")
        self.assertEqual(out["iy"], "iy")
        np.testing.assert_array_equal(out["template_mat"], templates()[1])

    def test_a_brain_voxel_that_las_maps_to_zero_is_csf_and_no_hole(self):
        out = segment(self.scan(), FakeCatSurf(las=0.0, brain=self.half), space="template")
        mask = out["mask"]
        np.testing.assert_array_equal(np.unique(out["fractions"][mask], axis=0), [[1, 0, 0]])
        np.testing.assert_array_equal(out["label"][mask], 1.0)
        self.assertGreater(float(out["normalised"][mask].min()), 0)
        # outside the brain there is nothing
        self.assertEqual(float(np.abs(out["fractions"][~mask]).max()), 0.0)
        self.assertEqual(float(out["normalised"][~mask].max()), 0.0)

    def test_a_series_is_refused(self):
        with self.assertRaisesRegex(ValueError, "single 3-D volume"):
            segment(nib.Nifti1Image(np.ones(self.shape + (2,), np.float32), np.eye(4)), FakeCatSurf())


class TestOnTheGrid(unittest.TestCase):
    """``unified.on_grid``: the scan on another grid."""

    def setUp(self):
        self.shape = (14, 16, 12)
        x, y, z = np.meshgrid(*[np.arange(n) for n in self.shape], indexing="ij")
        self.data = (10 + x + 2 * y + 3 * z).astype(np.float32)
        self.affine = np.diag([1.0, 1.1, 0.9, 1.0])
        self.affine[:3, 3] = [-7, -8, -5]
        angle = 0.2                                                                    # an oblique grid
        self.grid = np.array([[0.5 * np.cos(angle), -0.5 * np.sin(angle), 0, -3],
                              [0.5 * np.sin(angle), 0.5 * np.cos(angle), 0, -4], [0, 0, 0.5, -3], [0, 0, 0, 1]])

    def expected(self, shape):
        at = np.stack(np.meshgrid(*[np.arange(n) for n in shape], np.ones(1), indexing="ij"), -1)[..., 0, :]
        x, y, z, _ = np.moveaxis(at @ (np.linalg.inv(self.affine) @ self.grid).T, -1, 0)
        return 10 + x + 2 * y + 3 * z

    def test_it_samples_where_the_matrices_point(self):
        with mock.patch.object(unified, "cat_surf", return_value=FakeCatSurf()):
            out = unified.on_grid(self.data, self.data, self.affine, self.grid, (9, 10, 8))
        np.testing.assert_allclose(out, self.expected((9, 10, 8)), atol=1e-3)

    @unittest.skipUnless(HAVE_CAT_SURF, "needs cat-surf")
    def test_so_does_the_spline_of_cat_surf(self):
        out = unified.on_grid(self.data, self.data, self.affine, self.grid, (9, 10, 8))
        # a quadratic spline reproduces a ramp away from the border of the volume
        np.testing.assert_allclose(out[3:-3, 3:-3, 3:-3], self.expected((9, 10, 8))[3:-3, 3:-3, 3:-3], atol=0.05)

    def test_voxels_without_data_in_the_scan_have_none(self):
        raw = self.data.copy()
        raw[:, :, :6] = 0
        with mock.patch.object(unified, "cat_surf", return_value=FakeCatSurf()):
            out = unified.on_grid(self.data, raw, self.affine, self.affine, self.shape)     # the same grid
        np.testing.assert_array_equal(out > 0, raw > 0)


class TestTheBrain(unittest.TestCase):
    def test_the_largest_component_with_its_cavities_filled(self):
        brain = np.zeros((30, 30, 30))
        brain[5:20, 5:20, 5:20] = 1
        expected = brain.astype(bool)
        brain[10:14, 10:14, 10:14] = 0                                                # a cavity
        brain[25:28, 25:28, 25:28] = 1                                                # an island
        prob = np.zeros((30, 30, 30, 6), np.uint8)
        prob[..., 0], prob[..., 1], prob[..., 5] = 100 * brain, 40 * brain, 255 - 140 * brain
        np.testing.assert_array_equal(unified.brain_mask(prob), expected)
        with self.assertRaisesRegex(RuntimeError, "no brain"):
            unified.brain_mask(np.zeros((4, 4, 4, 6), np.uint8))


class TestTheGridOfTheScan(unittest.TestCase):
    """The scan cut into voxels of 0.5 mm along its own axes, where the working grid covers it."""

    @staticmethod
    def cover(size=(400, 400, 400)):
        """A working grid in template millimetres, larger than the scans below unless *size* says otherwise."""
        affine = np.diag([0.5, 0.5, 0.5, 1.0])
        affine[:3, 3] = -0.25 * (np.array(size) - 1)
        return affine, size

    def test_a_scan_of_1_mm_is_cut_into_two_by_two_by_two(self):
        mat = np.diag([1.0, 1.0, 1.0, 1.0])
        mat[:3, 3] = [-20, -25, -15]
        affine, shape = frontend.scan_grid(mat, (40, 50, 30), *self.cover(), np.eye(4))
        self.assertEqual(shape, (80, 100, 60))
        np.testing.assert_allclose(affine[:3, :3], 0.5 * np.eye(3))
        # the first fine voxel fills the first quarter of the first scan voxel: the faces coincide
        np.testing.assert_allclose(affine[:3, 3], mat[:3, 3] - 0.25)

    def test_a_scan_of_0_75_mm_and_another_storage_order(self):
        mat = np.diag([-0.75, 0.75, 0.75, 1.0])                         # first axis to the left
        mat[:3, 3] = [30, -40, -30]
        affine, shape = frontend.scan_grid(mat, (40, 48, 40), *self.cover(), np.eye(4))
        self.assertEqual(shape, (60, 72, 60))
        np.testing.assert_allclose(affine[:3, :3], np.diag([-0.5, 0.5, 0.5]))
        # the field of view is the same: from the outer face of the first voxel to that of the last
        for axis in range(3):
            self.assertAlmostEqual(affine[axis, 3] - affine[axis, axis] / 2, mat[axis, 3] - mat[axis, axis] / 2)

    def test_only_the_part_the_working_grid_covers_is_kept(self):
        mat = np.diag([1.0, 1.0, 1.0, 1.0])
        mat[:3, 3] = [-50, -50, -80]                                      # 100 x 100 x 160 mm, much neck
        world = np.diag([1.1, 1.1, 1.1, 1.0])                             # the template is larger than the head
        cover, size = self.cover(size=(200, 200, 200))                    # 100 mm in template mm: 91 mm of the scan
        affine, shape = frontend.scan_grid(mat, (100, 100, 160), cover, size, world)
        extent = 100 / 1.1
        for axis in range(3):
            self.assertGreaterEqual(shape[axis] * 0.5, extent)
            self.assertLessEqual(shape[axis] * 0.5, extent + 2 * (frontend.MARGIN + 1) * 0.5)
        np.testing.assert_allclose(affine[:3, :3], 0.5 * np.eye(3))
        # still on the lattice of the scan: every fourth face of the fine grid is a face of a scan voxel
        offset = (affine[:3, 3] - 0.25 - (mat[:3, 3] - 0.5)) / 0.5
        np.testing.assert_allclose(offset, np.round(offset), atol=1e-9)

    def test_a_sheared_header_gets_a_grid_at_right_angles(self):
        mat = np.array([[1.0, 0.1, 0, -20], [0, 1.0, 0, -25], [0, 0, 1.0, -15], [0, 0, 0, 1]])
        affine, _ = frontend.scan_grid(mat, (40, 50, 30), *self.cover(), np.eye(4))
        directions = affine[:3, :3] / 0.5
        np.testing.assert_allclose(directions.T @ directions, np.eye(3), atol=1e-9)

    def test_a_sheared_header_still_covers_what_the_working_grid_covers(self):
        # 1 mm voxels whose second axis leans by 6 degrees; the working grid lies inside the scan
        mat = np.array([[1.0, 0.1, 0, -60], [0, 1.0, 0, -70], [0, 0, 1.0, -50], [0, 0, 0, 1]])
        shape = (120, 140, 100)
        cover_affine, size = self.cover(size=(160, 180, 140))       # 80 x 90 x 70 mm about the origin
        world = np.diag([1.1, 1.1, 1.1, 1.0])
        affine, fine_shape = frontend.scan_grid(mat, shape, cover_affine, size, world)
        corners = np.array([[i, j, k, 1.0] for i in (-0.5, size[0] - 0.5) for j in (-0.5, size[1] - 0.5)
                            for k in (-0.5, size[2] - 0.5)])
        inside = np.linalg.solve(affine, np.linalg.solve(world, cover_affine @ corners.T)).T[:, :3]
        # every corner of the working grid lies inside the fine grid, with the margin
        self.assertGreaterEqual(float(inside.min()), frontend.MARGIN - 1.5)
        self.assertLessEqual(float((inside - (np.array(fine_shape) - 1)).max()), -(frontend.MARGIN - 1.5))

    def test_the_front_end_makes_the_anatomy_on_it(self):
        shape = (12, 14, 10)
        affine = np.eye(4)
        affine[:3, 3] = -(np.array(shape) - 1) / 2
        stored = nib.Nifti1Image(np.ones(shape, np.float32), affine)
        world = np.diag([1.1, 1.1, 1.1, 1.0])
        fake = FakeCatSurf(world)
        out = segment(stored, fake)
        cover_affine, cover_shape = unified.working_grid(templates()[0][0].shape, templates()[1])
        planned, planned_shape = frontend.scan_grid(stored.affine, shape, cover_affine, cover_shape, world)
        self.assertEqual(out["space"], "scan")
        self.assertEqual(out["grid"].shape, planned_shape)
        np.testing.assert_allclose(out["grid"].affine, planned)
        # the segmentation got the same grid in the millimetres of the template, and the front end says so
        np.testing.assert_allclose(fake.passes[1]["grid"], world @ planned)
        np.testing.assert_allclose(out["template_affine"], world @ planned)
        self.assertEqual(out["template_grid"]["shape"], cover_shape)
        # the registration is run once
        self.assertEqual(len(fake.passes), 2)
        # LAS measured its millimetres on the scan: voxels of 0.5 mm
        np.testing.assert_allclose(fake.las_call["voxelsize"], (0.5, 0.5, 0.5))
        np.testing.assert_allclose(out["fractions"][..., 1], 1.0, atol=1e-6)          # LAS said 2: grey matter
        with self.assertRaises(ValueError):
            segment(stored, fake, space="mni")

    def test_a_scan_stored_in_another_order(self):
        # 0.75 mm, stored P, I, L, a scanner code: the grid follows RAS, the scan keeps its order and code
        shape = (16, 12, 14)
        affine = np.array([[0, 0, -0.75, 5.0], [-0.75, 0, 0, 6.0], [0, -0.75, 0, 4.0], [0, 0, 0, 1]])
        data = np.random.default_rng(3).random(shape).astype(np.float32)
        stored = nib.Nifti1Image(data, affine)
        stored.header.set_sform(affine, code=1)
        stored.header.set_qform(affine, code=1)
        world = np.diag([1.1, 1.1, 1.1, 1.0])
        out = segment(stored, FakeCatSurf(world))
        canonical = nib.as_closest_canonical(stored)
        cover = unified.working_grid(templates()[0][0].shape, templates()[1])
        planned, planned_shape = frontend.scan_grid(canonical.affine, canonical.shape, *cover, world)
        self.assertEqual(out["grid"].shape, planned_shape)
        np.testing.assert_allclose(out["grid"].affine, planned)
        self.assertTrue(np.all(np.diag(out["grid"].affine)[:3] > 0))          # RAS
        np.testing.assert_array_equal(np.asarray(out["scan"].dataobj), data + 1)     # the stand-in filter adds 1
        np.testing.assert_allclose(out["scan"].affine, affine)
        self.assertEqual(int(out["scan"].header["sform_code"]), 1)


class TestTheScanInItsStorageOrder(unittest.TestCase):
    """The denoised scan goes back to the order, the affine and the NIfTI code it was stored with."""

    def test_order_affine_and_code_are_those_of_the_stored_scan(self):
        data = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
        affine = np.array([[0, 0, -1.0, 10], [-1.0, 0, 0, 20], [0, -1.0, 0, 30], [0, 0, 0, 1]])   # P, I, L
        for sform, qform, expected in ((1, 1, 1), (2, 2, 2), (0, 1, 1), (0, 0, 1), (2, 1, 2)):
            with self.subTest(sform=sform, qform=qform):
                stored = nib.Nifti1Image(data, affine)
                stored.header.set_sform(affine, code=sform)
                stored.header.set_qform(affine, code=qform)
                canonical = nib.as_closest_canonical(stored)
                self.assertFalse(np.allclose(canonical.affine, affine))
                back = frontend._in_storage_order(np.asarray(canonical.dataobj), canonical.affine, stored)
                np.testing.assert_array_equal(np.asarray(back.dataobj), data)
                np.testing.assert_allclose(back.affine, stored.affine)
                self.assertEqual(int(back.header["sform_code"]), expected)
                self.assertEqual(frontend.world_code(back), expected)

    def test_an_image_without_a_nifti_header_is_in_the_scanner(self):
        self.assertEqual(frontend.world_code(object()), 1)


class TestWhatItNeeds(unittest.TestCase):
    def test_a_missing_or_old_cat_surf_is_named(self):
        for module in (None, mock.Mock(spec=["__version__"], __version__="1.2.0")):
            with mock.patch.dict(sys.modules, {"cat_surf": module}), \
                    self.assertRaisesRegex(RuntimeError, r"cat-surf >= 1\.2\.10"):
                unified.cat_surf()

    def test_templates_from_a_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(FileNotFoundError, "Template_0_GS"):
                unified.load_templates(folder)
            for name in unified.TEMPLATES:
                nib.save(nib.Nifti1Image(np.ones((3, 4, 5, 6), np.float32), np.eye(4)), Path(folder, name))
            loaded, affine = unified.load_templates(folder)
            self.assertEqual([t.shape for t in loaded], [(3, 4, 5, 6)] * 5)
            np.testing.assert_array_equal(affine, np.eye(4))
            # CAT12's own hold GM, WM and the background
            nib.save(nib.Nifti1Image(np.ones((3, 4, 5, 3), np.float32), np.eye(4)), Path(folder, unified.TEMPLATES[2]))
            with self.assertRaisesRegex(ValueError, "six classes"):
                unified.load_templates(folder)

    def test_the_working_grid_spans_the_corners_of_the_templates(self):
        affine = np.array([[-1.5, 0, 0, 84], [0, 1.5, 0, -120], [0, 0, 1.5, -72], [0, 0, 0, 1]])
        grid, shape = unified.working_grid((113, 137, 113, 6), affine)
        self.assertEqual(shape, (339, 411, 339))
        np.testing.assert_allclose(grid[:3, 3], [-84, -120, -72])
        np.testing.assert_allclose(grid[:3, :3] @ (np.array(shape) - 1) + grid[:3, 3], [84, 84, 96])


if __name__ == "__main__":
    unittest.main()
