"""What t1sim uses of T1Prep and cat-surf, checked against those that are installed.

The other tests replace them by stand-ins, which go on working when something
is renamed or moved.  Nothing is segmented or downloaded here.
"""

import importlib.util
import inspect
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1sim import atlas, cleanup, lesions, unified  # noqa: E402
from t1sim.training import tasks  # noqa: E402

HAVE_T1PREP = importlib.util.find_spec("t1prep") is not None
HAVE_CAT_SURF = importlib.util.find_spec("cat_surf") is not None


class TestTheFolderOfTheTemplates(unittest.TestCase):
    """:func:`t1sim.atlas.template_folder` with stand-ins for T1Prep."""

    def folder(self, templates):
        package = types.ModuleType("t1prep")
        package.__path__ = []
        with mock.patch.dict(sys.modules, {"t1prep": package, "t1prep.templates": templates}):
            return atlas.template_folder()

    def test_t1prep_says_where_it_is(self):
        module = types.ModuleType("t1prep.templates")
        module.MNI_FOLDER, module.folder = "mni", lambda name: f"/cache/{name}"
        self.assertEqual(self.folder(module), Path("/cache/mni"))

    def test_a_missing_or_old_t1prep_is_named(self):
        for module in (None, types.ModuleType("t1prep.templates")):
            with self.assertRaisesRegex(RuntimeError, "T1Prep >= 0.10.0"):
                self.folder(module)


def takes(test, function, *args, **kwargs):
    """The function can be called like this."""
    try:
        inspect.signature(function).bind(*args, **kwargs)
    except TypeError as exc:
        test.fail(f"{function.__name__}: {exc}")


@unittest.skipUnless(HAVE_CAT_SURF, "needs cat-surf")
class TestTheInstalledCatSurf(unittest.TestCase):
    def test_the_functions_take_what_t1sim_passes(self):
        cat_surf = unified.cat_surf()
        takes(self, cat_surf.vol_sanlm, "scan")
        takes(self, cat_surf.vol_unified_seg, "scan", "templates", "affine", "affine", affine_only=True,
              sanlm=False, ornlm=False, affine_weight=True, tpl_affine=1, skullstripped=-1, verbose=0)
        takes(self, cat_surf.vol_unified_seg, "scan", "templates", "affine", "affine", affine="eye",
              affine_mode="fixed", prob=True, label=True, corrected=True, inverse=True, skullstripped=0,
              verbose=0, **unified.SETTINGS)
        takes(self, cat_surf.vol_bspline_sample, "scan", "grid", align_corners=True, mask_value=0.0)
        takes(self, cat_surf.vol_las, "image", "label", (0.5, 0.5, 0.5), peaks=(0, 1, 0), hold_peaks=True,
              strength=1.0, verbose=0)
        takes(self, cat_surf.vol_vessels, "image", "label", "atlas", (0.5, 0.5, 0.5))
        takes(self, cat_surf.vol_dilate_geodesic, "seeds", region="tissue", iterations=4, alternate=True)
        takes(self, cat_surf.vol_thickness_pbt, "label", voxelsize=[0.5] * 3, correct_thickness=0.0)

    def test_the_library_knows_every_option_of_the_segmentation(self):
        known = unified.cat_surf().vol_unified_seg_defaults()
        self.assertEqual(sorted(set(unified.SETTINGS) - set(known)), [])


@unittest.skipUnless(HAVE_T1PREP, "needs T1Prep")
class TestTheInstalledT1Prep(unittest.TestCase):
    def test_it_has_the_templates_and_the_atlases(self):
        from t1prep.templates import MNI_FOLDER, folder

        takes(self, folder, MNI_FOLDER)
        table = Path(importlib.util.find_spec("t1prep").origin).parent / "data" / "templates.tsv"
        listed = table.read_text()
        for name in (*unified.TEMPLATES, f"{cleanup.VESSEL_ATLAS}.nii.gz", f"{lesions.ATLAS}.nii.gz",
                     "Neuromorphometrics.nii.gz", "Hammers.nii.gz"):
            self.assertIn(f"/{name}", listed)

    def test_it_has_the_networks_and_their_files(self):
        from t1prep.nn.architectures import get_architecture
        from t1prep.nn.network import read_network
        from t1prep.nn.weights import load_safetensors, save_safetensors

        for task in tasks.TASKS.values():
            takes(self, get_architecture(task.network["arch"]).forward, "operations", "weights", "x")
        takes(self, read_network, "file")
        takes(self, load_safetensors, "file")
        takes(self, save_safetensors, "file", "arrays", {"run": "header"})
        self.assertIsNotNone(importlib.util.find_spec("t1prep.nn.backends.tinygrad_backend"))


if __name__ == "__main__":
    unittest.main()
