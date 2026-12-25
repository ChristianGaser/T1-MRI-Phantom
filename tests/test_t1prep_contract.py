"""What t1sim uses of T1Prep, checked against the T1Prep that is installed.

The other tests replace T1Prep by stand-ins, which go on working when T1Prep
renames or moves something.  Nothing is segmented or downloaded here.
"""

import importlib.util
import inspect
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from t1sim import atlas, frontend, models  # noqa: E402

HAVE_T1PREP = all(importlib.util.find_spec(name) for name in ("t1prep", "cat_surf", "torch"))


class TestTheFolderOfTheAtlases(unittest.TestCase):
    """:func:`t1sim.atlas.template_folder` with stand-ins for the T1Prep versions."""

    def folder(self, **modules):
        package = types.ModuleType("t1prep")
        package.__path__ = []
        names = {"t1prep": package, "t1prep.templates": None, "t1prep.utils": None}
        for name, content in modules.items():
            module = types.ModuleType(f"t1prep.{name}")
            module.__dict__.update(content)
            setattr(package, name, module)
            names[f"t1prep.{name}"] = module
        with mock.patch.dict(sys.modules, names):
            return atlas.template_folder()

    def test_a_t1prep_that_downloads_its_templates(self):
        found = self.folder(templates={"MNI_FOLDER": "mni", "folder": lambda name: f"/cache/{name}"})
        self.assertEqual(found, Path("/cache/mni"))

    def test_older_ones(self):
        utils = {"TEMPLATE_PATH_T1PREP": "/package/mni"}
        self.assertEqual(self.folder(utils=utils), Path("/package/mni"))
        # 0.9.7 has a module of that name, for the shooting templates only
        self.assertEqual(self.folder(utils=utils, templates={"template_file": None}), Path("/package/mni"))

    def test_none_is_named(self):
        with self.assertRaisesRegex(RuntimeError, "T1Prep"):
            self.folder()


@unittest.skipUnless(HAVE_T1PREP, "needs T1Prep, cat-surf and torch")
class TestTheInstalledT1Prep(unittest.TestCase):
    def takes(self, function, *args, **kwargs):
        """The function can be called like this."""
        try:
            inspect.signature(function).bind(*args, **kwargs)
        except TypeError as exc:
            self.fail(f"{function.__module__}.{function.__name__}: {exc}")

    def test_the_segmentation(self):
        _, apply_las, unified_seg = frontend._t1prep()
        self.takes(unified_seg.segment, "denoised", "raw", template_dir=None, verbose=False,
                   working_grid=None, deformation=True)
        self.takes(unified_seg.unified_templates, None)
        self.takes(unified_seg.affine_registration, "data", "affine", "templates", "matrix", verbose=False)
        self.takes(unified_seg.default_working_grid)
        self.takes(unified_seg.brain_mask, "prob")
        self.takes(unified_seg.working_grid_maps, "seg", "mask")
        self.takes(apply_las, "brain", "label", verbose=False, peaks=(None, 0.6, None))

    def test_the_vessels(self):
        from t1prep import vessels

        self.takes(vessels.vessel_weight, "image", "label", (0.5, 0.5, 0.5), bv_prior=None, protect=None)
        self.takes(vessels.blood_vessel_prior, "affine", (1, 1, 1))
        self.takes(vessels.protected_regions, "affine", (1, 1, 1))

    def test_the_templates_are_those_it_segments_with(self):
        """The folder t1sim passes holds the files this T1Prep looks for."""
        _, _, unified_seg = frontend._t1prep()
        wanted = [f"{name}.nii.gz" for name in unified_seg.UNIFIED_TEMPLATES]
        self.assertEqual(len(wanted), 5)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(models, "ensure_models", return_value=folder):
            given = frontend.default_templates(unified_seg)
        # None: this T1Prep gets its own; else they have to be those t1sim downloads
        self.assertEqual(given is None, sorted(wanted) != sorted(models.MODEL_FILES))
        if given is None:
            from t1prep import templates

            get = getattr(templates, "folder", None) or templates.template_file
            self.takes(get, wanted[0], verbose=False)

    def test_the_atlases_are_where_t1sim_looks(self):
        try:
            from t1prep.templates import MNI_FOLDER, folder
        except ImportError:                     # up to 0.9.7 they are part of the package
            self.assertTrue((atlas.template_folder() / "IBSR.nii.gz").is_file())
        else:
            self.takes(folder, MNI_FOLDER)


if __name__ == "__main__":
    unittest.main()
