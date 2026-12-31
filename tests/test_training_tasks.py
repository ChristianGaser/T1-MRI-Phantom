"""What a network sees in the training is what libCAT shows it when it is used.

``cat_surf`` calls back to have a network run, so the test looks at the very
arrays it hands over.
"""

import importlib.util
import unittest

import numpy as np

HAS_CAT_SURF = importlib.util.find_spec("cat_surf") is not None
HAS_T1PREP = importlib.util.find_spec("t1prep") is not None


def head(shape, seed=0):
    """A bright ball in noise with a dark shell: ``(image, mask)``."""
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij"))
    radius = np.sqrt((grid[0] / 0.6) ** 2 + ((grid[1] + 0.1) / 0.7) ** 2 + ((grid[2] - 0.2) / 0.5) ** 2)
    image = np.where(radius < 1, 100 + 30 * grid[0], np.where(radius < 1.3, 180, 5))
    return np.maximum(image + rng.normal(0, 4, shape), 0).astype(np.float32), radius < 1


@unittest.skipUnless(HAS_CAT_SURF, "needs cat-surf")
class AgainstLibCAT(unittest.TestCase):
    def test_brain_extraction(self):
        import cat_surf

        from t1sim.training import tasks
        from t1sim.training.generator import Grid, State

        for shape in ((61, 97, 159), (189, 206, 70)):
            with self.subTest(shape=shape):
                image, mask = head(shape)
                seen = {}

                def run(name, x):
                    seen[name] = np.array(x[0])
                    size = x.shape[-1]
                    answer = np.zeros((1, 2, size, size, size), dtype=np.float32)
                    answer[0, 1] = tasks.take(mask, [tasks.nearest_index(n, size) for n in shape]) \
                        if size == tasks.BOX_SIZE else x[0, 0] > 0.4
                    return answer

                cat_surf.vol_brainnet_strip(image, np.eye(4), run)
                state = State(None, Grid.like(shape), image=image, target=mask[None].astype(np.float32))
                x, y = tasks.prepare_box(state, None)
                np.testing.assert_allclose(x, seen["brain_extraction_bbox_model"], atol=2e-5)
                self.assertGreater(y.mean(), 0.02)
                x, y = tasks.prepare_brain(state, np.random.default_rng(0), miss=0)
                np.testing.assert_allclose(x, seen["brain_extraction_model"], atol=2e-5)
                # the answer is the mask at the very voxels the network sees: an image of the mask is its own answer
                state.image = mask.astype(np.float32)
                for prepare in (tasks.prepare_box, tasks.prepare_brain):
                    x, y = prepare(state, np.random.default_rng(0))
                    np.testing.assert_array_equal(x > (x.min() + x.max()) / 2, y > 0.5)

    def test_segmentation(self):
        import cat_surf

        from t1sim.simulate import DEEPMRIPREP_CROP
        from t1sim.training import tasks

        image, mask = head((339, 411, 339))
        image[~mask] = 0
        image[mask] = np.maximum(image[mask], 0.1)
        seen = {}

        def run(name, x):
            seen.setdefault(name, []).append(np.array(x[0]))
            return x if x.shape[1] == 1 else x[:, 1:].copy()

        cat_surf.vol_brainnet_segment(image, (0.5, 0.5, 0.5), run, correct_bias=False)
        scaled = tasks.scale_intensity(image[DEEPMRIPREP_CROP])
        coarse = tasks.resize(scaled, tasks.COARSE)
        np.testing.assert_allclose(coarse[None], seen["segmentation_model"][0], atol=2e-4)
        both = np.stack([scaled, tasks.resize(coarse, scaled.shape)])
        self.assertEqual(sum(len(v) for v in seen.values()), 1 + len(tasks.PATCHES))
        for number in range(len(tasks.PATCHES)):
            model, turn = number % tasks.N_PATCH_MODELS, number // tasks.N_PATCH_MODELS
            np.testing.assert_allclose(tasks.cut_patch(both, number),
                                       seen[f"segmentation_patch_{model}_model"][turn], atol=2e-4)


@unittest.skipUnless(HAS_T1PREP, "needs T1Prep")
class Contract(unittest.TestCase):
    """The names, the shapes and the weights are those T1Prep asks for."""

    def test_networks(self):
        from t1prep.nn import models
        from t1prep.nn.architectures import get_architecture

        from t1sim.training import networks, tasks

        names = {name: task for task in tasks.TASKS.values() for name in task.networks}
        self.assertEqual(set(names), set(models.NETWORKS))
        for name, task in names.items():
            self.assertEqual((1, *task.input_shape), models.INPUT_SHAPES[name])
        for task in tasks.TASKS.values():
            weights = networks.new(seed=0, **task.network)
            architecture = get_architecture(None, weights)
            self.assertEqual(architecture.name, task.network["arch"])


if __name__ == "__main__":
    unittest.main()
