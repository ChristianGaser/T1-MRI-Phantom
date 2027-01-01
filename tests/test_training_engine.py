"""The training on tinygrad: its gradients, a run that is stopped, and what is exported."""

import csv
import contextlib
import dataclasses
import io
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from training_toys import anatomy  # noqa: E402

from t1sim.training import bank, networks, tasks, train  # noqa: E402

READY = all(importlib.util.find_spec(name) for name in ("tinygrad", "t1prep"))
SMALL = {"arch": "unet3d", "n_in": 1, "n_ch": 2, "depth": 1}
SHAPE = (24, 24, 24)


@unittest.skipUnless(READY and importlib.util.find_spec("torch"), "needs tinygrad, T1Prep and torch")
class Gradients(unittest.TestCase):
    """tinygrad's derivative of a network against torch's, on the CPU."""

    def check(self, options, loss, y, n=16):
        import torch
        from t1prep.nn.architectures import get_architecture
        from t1prep.nn.backends import get_backend

        from t1sim.training.engine import LOSSES, Engine

        rng = np.random.default_rng(0)
        x = rng.normal(size=(1, options.get("n_in", 1), n, n, n)).astype(np.float32)
        y = y(x).astype(np.float32)
        weights = networks.new(seed=0, **options)
        engine = Engine(options["arch"], weights, loss, "CPU")
        found = engine.step(x, y, 1e-3)
        there = {k: torch.tensor(v, requires_grad=True) for k, v in weights.items()}
        value = LOSSES[loss](get_architecture(options["arch"]).forward(get_backend("torch"), there, torch.from_numpy(x)),
                             torch.from_numpy(y))
        value.backward()
        self.assertAlmostEqual(found, float(value.detach()), places=5)
        largest = max(float(w.grad.abs().max()) for w in there.values())
        state = engine.state()
        for name, w in there.items():                        # after one step the first moment is a tenth of the gradient
            np.testing.assert_allclose(state[f"m/{name}"] * 10, w.grad.numpy(), atol=2e-5 * largest, err_msg=name)
        # and Adam's first step is one of the size of the learning rate against its sign
        name = "unet.out.weight" if options["arch"] == "unet3d" else "tp_conv2.weight"
        gradient = there[name].grad.numpy()
        clear = np.abs(gradient) > 1e-3 * largest
        np.testing.assert_allclose((state[f"weights/{name}"] - weights[name])[clear], -1e-3 * np.sign(gradient[clear]), rtol=1e-2)

    def test_half_precision(self):
        """The same training but for what 16 bits cannot hold, also of a volume whose mean gradient is below them."""
        from t1sim.training.engine import Engine

        for options, loss, n in ((SMALL, "label", 32), ({"arch": "linknet3d", "n_ch": 4}, "brain", 64)):
            with self.subTest(loss=loss):
                x = np.random.default_rng(0).normal(size=(1, 1, n, n, n)).astype(np.float32)
                y = (x > 0).astype(np.float32) if loss == "brain" else np.clip(x + 1, 0, 3)
                weights, states = networks.new(seed=0, **options), []
                for half in (False, True):
                    engine = Engine(options["arch"], weights, loss, "CPU", half)
                    values = [engine.step(x, y, 1e-3) for _ in range(3)]
                    states.append((values, np.concatenate([v.ravel() for k, v in engine.state().items()
                                                           if k.startswith("m/")])))
                    self.assertEqual(engine.skipped, 0)
                np.testing.assert_allclose(states[1][0], states[0][0], rtol=3e-3)
                self.assertGreater(np.corrcoef(states[0][1], states[1][1])[0, 1], 0.999)
                self.assertEqual(engine.predict(x).dtype, np.float32)

    def test_an_update_without_finite_gradients_changes_nothing(self):
        from t1sim.training.engine import Engine

        x = np.random.default_rng(0).normal(size=(1, 1, 16, 16, 16)).astype(np.float32)
        engine = Engine("unet3d", networks.new(seed=0, **SMALL), "label", "CPU")
        engine.step(x, x, 1e-3)
        before = engine.state()
        broken = x.copy()
        broken[0, 0, 3, 3, 3] = np.inf
        engine.step(broken, x, 1e-3)
        after = engine.state()
        self.assertEqual((engine.skipped, engine.steps), (1, 1))
        for name, value in before.items():
            np.testing.assert_array_equal(after[name], value, err_msg=name)
        self.assertTrue(np.isfinite(engine.step(x, x, 1e-3)))
        self.assertEqual(engine.steps, 2)

    def test_label(self):
        self.check(SMALL, "label", lambda x: np.clip(x + 1, 0, 3))

    def test_tissues(self):
        self.check({**SMALL, "n_out": 3}, "tissues", lambda x: np.concatenate([x < 0, (x >= 0) & (x < 1), x >= 1], 1))

    def test_brain(self):
        self.check({"arch": "linknet3d", "n_ch": 4}, "brain", lambda x: x > 0, n=64)


@unittest.skipUnless(READY, "needs tinygrad and T1Prep")
class Memory(unittest.TestCase):
    """What a step keeps, on the device of tinygrad that computes and allocates nothing."""

    def test_no_copy_for_every_voxel_of_a_kernel(self):
        from tinygrad.helpers import Context

        from t1sim.training.engine import Engine

        with Context(NULL_ALLOW_COPYOUT=1):
            engine = Engine("unet3d", networks.new(seed=0, **SMALL), "label", "NULL")
            x, before = np.zeros((1, 1, 64, 64, 64), dtype=np.float32), engine.memory()
            engine.step(x, x, 1e-3)
            engine.step(x, x, 1e-3)
        volumes = (engine.memory() - before) * 2 ** 30 / x.nbytes
        # It was 139 when the concatenated features were stored once for each of the 27 voxels of a kernel, and the coarse
        # network needed 27 GB instead of 7
        self.assertTrue(10 < volumes < 60, volumes)


@unittest.skipUnless(READY, "needs tinygrad and T1Prep")
class Runs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for i, split in enumerate(("train", "train", "val")):
            toy = anatomy(shape=(30, 34, 30), voxel=5.5, name=f"toy{i}", split=split, ds="ds000009", subject=f"sub-{i:02d}")
            toy.save(bank.path_of(self.root / "bank", toy.meta["name"], "seg"))
        bad = anatomy(shape=(30, 34, 30), name="bad", split="train")
        bad.meta["problems"] = ["likeness"]
        bad.save(bank.path_of(self.root / "bank", "bad", "seg"))
        coarse = dataclasses.replace(tasks.TASKS["coarse"], shape=SHAPE, network=SMALL)
        patched = mock.patch.dict(tasks.TASKS, {"coarse": coarse})
        patched.start()
        self.addCleanup(patched.stop)
        self.settings = train.Settings("coarse", str(self.root / "bank"), steps=6, workers=0, save=2, validate=6, cases=2,
                                       device="CPU", config={"kspace": None, "deformation": None, "noise": {"snr": (20.0, 40.0)}})

    def test_a_stopped_run_continues_as_if_nothing_had_been(self):
        straight, stopped = self.root / "straight", self.root / "stopped"
        lines = []
        found = train.run(self.settings, straight, lines.append)
        self.assertIn("gap", found)
        self.assertIn("2 anatomies, 1 held out", lines[0])                        # the one with a problem is left out

        def stop(line):
            if line.startswith("step 4/"):
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            train.run(self.settings, stopped, stop)
        lines = []
        train.run(self.settings, stopped, lines.append)
        self.assertEqual(lines[0], "continuing at step 4")
        one, _ = train.load_state(straight / "last.safetensors")
        two, header = train.load_state(stopped / "last.safetensors")
        self.assertEqual(header["next"], 6)
        for name, value in one[0].items():
            np.testing.assert_allclose(two[0][name], value, atol=1e-6, err_msg=name)
        with open(stopped / "log.csv", newline="") as handle:
            self.assertEqual([r["step"] for r in csv.DictReader(handle)], ["2", "4", "6"])
        with self.assertRaisesRegex(ValueError, "other settings \\(lr\\)"):
            train.run(dataclasses.replace(self.settings, lr=0.5), stopped, lines.append)

    def test_a_worse_network_does_not_replace_the_best(self):
        """Also after a stop between the best state and the next checkpoint."""
        settings, run = dataclasses.replace(self.settings, steps=8, save=4, validate=2), self.root / "run"
        errors = iter([0.5] * 2 + [0.2] * 2 + [0.4] * 6)              # two groups for every check

        def stop(line):
            if line.startswith("step 6: "):
                raise KeyboardInterrupt

        with mock.patch.object(train, "evaluate", return_value=[]), \
                mock.patch.object(train, "summary", side_effect=lambda rows: {"error": next(errors)}):
            with self.assertRaises(KeyboardInterrupt):
                train.run(settings, run, stop)
            train.run(settings, run, lambda line: None)
        _, header = train.load_state(run / "best.safetensors")
        self.assertEqual((header["best"], header["next"]), (0.2, 4))

    def test_half_the_resolution_first(self):
        small = dataclasses.replace(tasks.TASKS["coarse_half"], shape=(12, 12, 12), network=SMALL, factor=1)
        quick = dataclasses.replace(self.settings, steps=2)
        with mock.patch.dict(tasks.TASKS, {"coarse_half": small}):
            train.run(dataclasses.replace(quick, task="coarse_half"), self.root / "half", lambda line: None)
        learned = train.weights_at(self.root / "half", "coarse")[0]
        started = train._start_weights(dataclasses.replace(quick, init=str(self.root / "half")), SMALL)[0]
        for name, value in learned.items():
            np.testing.assert_array_equal(started[name], value)
        train.run(dataclasses.replace(quick, init=str(self.root / "half")), self.root / "full", lambda line: None)
        self.assertFalse((self.root / "full" / "validation_images").exists())
        from t1sim.training.export import export

        with mock.patch.dict(tasks.TASKS, {"coarse_half": small}), self.assertRaisesRegex(ValueError, "--init"):
            export([self.root / "half"], self.root / "networks")

    def test_the_samples_of_a_run(self):
        """Every anatomy once before one comes again, each time another image, and others for another task."""
        files = [path for path, _ in bank.index(self.root / "bank", "seg", "train")]
        samples = train.Samples(self.settings, files, count=3 * len(files))
        for turn in range(3):
            used = [samples.anatomy_of(turn * len(files) + i) for i in range(len(files))]
            self.assertEqual(sorted(used), sorted(map(str, files)))
        again = next(i for i in range(1, len(samples)) if samples.anatomy_of(i) == samples.anatomy_of(0))
        self.assertGreater(np.abs(samples[again][0] - samples[0][0]).mean(), 0.01)
        np.testing.assert_array_equal(samples[0][0], samples[0][0])
        with mock.patch.dict(tasks.TASKS, {"other": tasks.TASKS["coarse"]}):
            other = train.Samples(dataclasses.replace(self.settings, task="other"), files, count=3)
            self.assertNotEqual(other.seed, samples.seed)

    def test_validation_images_are_made_once(self):
        cases = train.Cases(self.settings, [bank.path_of(self.root / "bank", "toy2", "seg")], ("scan", "t2w"))
        kept = train.Stored(cases, self.root / "kept")
        self.assertFalse(kept.complete)
        first = [kept[i] for i in range(len(kept))]
        self.assertTrue(kept.complete)
        with mock.patch.object(train.Cases, "__getitem__", side_effect=AssertionError("made again")):
            for (x, y), (a, b) in zip(first, (kept[i] for i in range(len(kept)))):
                np.testing.assert_array_equal(x, a)
                np.testing.assert_array_equal(y, b)
        np.testing.assert_allclose(first[1][0], cases[1][0], atol=2e-3)

    def test_export(self):
        from t1prep.nn.network import Network

        from t1sim.training.export import export

        train.run(dataclasses.replace(self.settings, steps=2), self.root / "run", lambda line: None)
        paths = export([self.root / "run"], self.root / "networks")
        self.assertEqual([p.name for p in paths], ["segmentation_model.safetensors"])
        x = np.random.default_rng(0).normal(size=(1, 1, *SHAPE)).astype(np.float32)
        answer = Network(paths[0], "tinygrad", "cpu")(x)
        self.assertEqual(answer.shape, x.shape)
        self.assertTrue(0 <= answer.min() and answer.max() <= 3)
        about = json.loads((self.root / "networks" / "training.json").read_text())["coarse"]
        self.assertEqual(about["trained_on"], ["ds000009/sub-00", "ds000009/sub-01"])
        self.assertEqual(about["held_out"], ["ds000009/sub-02"])

    def small_patches(self):
        """The patch task on the small volumes: 27 places of 16 voxels, the last nine opposite to the first."""
        starts = [(x, y, z) for x in (0, 7) for y in (0, 9, 18) for z in (0, 7, 14)]
        starts += [(14, y, z) for _, y, z in starts[:9]]
        task = dataclasses.replace(tasks.TASKS["patches"], network={**SMALL, "n_in": 2}, input_shape=(2, 16, 16, 16))
        for patched in (mock.patch.multiple(tasks, PATCH=16, PATCHES=tuple(starts), COARSE=SHAPE),
                        mock.patch.dict(tasks.TASKS, {"patches": task})):
            patched.start()
            self.addCleanup(patched.stop)
        return dataclasses.replace(self.settings, task="patches", coarse=str(self.root / "networks/segmentation_model.safetensors"),
                                   steps=2, save=1, validate=2, cases=1, per_volume=3)

    def test_patches_are_put_together_in_place(self):
        settings = self.small_patches()

        class Echo:                                                  # a network that answers with its first input
            def predict(self, x):
                return x[:, :1]

            def state(self):
                return {}

            def load(self, state):
                pass

        patches = train._Patches.__new__(train._Patches)
        patches.engine, patches.specialise, patches.states, patches.active = Echo(), True, {}, None
        patches.both = lambda x: np.concatenate([x, 0 * x])
        x = np.random.default_rng(0).random((1, 30, 34, 30)).astype(np.float32)
        np.testing.assert_allclose(train.answer_with(settings, patches.engine, patches)(x), x, atol=1e-5)

    def test_patches(self):
        from t1prep.nn.network import read_network

        from t1sim.training.export import export

        train.run(dataclasses.replace(self.settings, steps=1), self.root / "coarse", lambda line: None)
        networks_ = self.root / "networks"
        export([self.root / "coarse"], networks_)
        settings = self.small_patches()
        # the folder of the run is as good as the exported file
        train.run(dataclasses.replace(settings, coarse=str(self.root / "coarse")), self.root / "shared", lambda line: None)
        paths = export([self.root / "shared"], networks_)
        self.assertEqual([p.stem for p in paths], [f"segmentation_patch_{i}_model" for i in range(18)])
        first, last = (read_network(paths[i])[1]["unet.out.weight"] for i in (0, 17))
        np.testing.assert_array_equal(first, last)                   # one network for all places
        special = dataclasses.replace(settings, specialise=True, init=str(paths[0]), per_volume=9)
        train.run(special, self.root / "special", lambda line: None)
        states, _ = train.load_state(self.root / "special" / "last.safetensors")
        self.assertEqual(sorted(states), list(range(18)))
        moved = {i: int(s["steps"][0]) for i, s in states.items()}
        self.assertEqual(sum(moved.values()), 18)                    # nine updates for each of two volumes
        self.assertGreater(len(set(moved.values())), 1)
        for i, state in states.items():
            changed = not np.array_equal(state["weights/unet.out.weight"], first)
            self.assertEqual(changed, moved[i] > 0, i)
        paths = export([self.root / "special"], networks_)
        self.assertEqual(len(paths), 18)
        self.assertEqual(set(json.loads((networks_ / "training.json").read_text())), {"coarse", "patches"})

    def test_brain_extraction(self):
        for i, split in enumerate(("train", "val")):
            toy = anatomy(shape=(40, 44, 36), voxel=5.0, kind="bet", name=f"head{i}", split=split)
            toy.save(bank.path_of(self.root / "bank", toy.meta["name"], "bet"))
        small = {"network": {"arch": "linknet3d", "n_ch": 4}}
        with mock.patch.multiple(tasks, BOX_SIZE=64, BRAIN_SIZE=64), mock.patch.dict(
                tasks.TASKS, {name: dataclasses.replace(tasks.TASKS[name], **small) for name in ("box", "brain")}):
            for name in ("box", "brain"):
                found = train.run(dataclasses.replace(self.settings, task=name, steps=1), self.root / name, lambda line: None)
                self.assertTrue(0 <= found["val"]["error"] <= 1)

    def test_it_learns(self):
        settings = dataclasses.replace(self.settings, steps=60, lr=1e-2, save=60, validate=60,
                                       config={name: None for name in ("kspace", "deformation", "strip", "resolution", "b0")}
                                       | {"contrast": {"weights": {"t1w": 1.0}}})
        found = train.run(settings, self.root / "learn", lambda line: None)
        untrained = train.run(dataclasses.replace(settings, steps=1, lr=1e-9), self.root / "not", lambda line: None)
        self.assertLess(found["val"]["error_scan"], 0.6 * untrained["val"]["error_scan"])

    def test_classes(self):
        settings = dataclasses.replace(self.settings, steps=1, output="tissues")
        found = train.run(settings, self.root / "classes", lambda line: None)
        self.assertIn("dice_CSF", found["val"])

    def test_workers_make_the_same_samples(self):
        # In a process of its own: the workers import the main module, and the training is to run without torch
        code = f"""
import sys
import numpy as np
from t1sim.training import train
if __name__ == "__main__":
    s = train.Settings("coarse", {str(self.root / 'bank')!r}, steps=3, config={{"kspace": None, "deformation": None}})
    samples = train.Samples(s, [{str(self.root / 'bank' / 'toy0_seg.npz')!r}], count=3)
    samples.generator.shape = {SHAPE!r}
    import t1sim.training.engine as engine
    e = engine.Engine("unet3d", train.networks.new("unet3d", 0, n_ch=2, depth=1), "label", "CPU")
    made = list(train._batches(samples, 1, 2))
    e.step(*made[0], 1e-3)
    e.predict(made[0][0])
    assert len(made) == 3 and "torch" not in sys.modules, sorted(m for m in sys.modules if m.startswith("torch"))[:3]
    for i, (x, y) in enumerate(made):        # the generator itself may use torch
        a, b = samples[i]
        assert np.array_equal(x[0], a) and np.array_equal(y[0], b)
"""
        script = self.root / "check.py"
        script.write_text(code)
        done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])


@unittest.skipUnless(importlib.util.find_spec("t1prep"), "needs T1Prep")
class WithoutTinygrad(unittest.TestCase):
    """The run around the engine, for which a stand-in does."""

    setUp = Runs.setUp

    class Engine:
        """Learns nothing and answers 0."""

        device, skipped = "none", 0

        def __init__(self, arch, weights, *options):
            self.values = train._fresh(weights)

        def load(self, state):
            self.values = state

        def state(self):
            return self.values

        def step(self, x, y, lr):
            return 1.0

        def predict(self, x):
            return np.zeros_like(x)

    def test_a_run_that_was_stopped_in_its_last_validation(self):
        run = self.root / "run"
        with mock.patch.object(train, "Engine", self.Engine):
            with mock.patch.object(train, "evaluate", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                train.run(self.settings, run, lambda line: None)
            self.assertFalse((run / "best.safetensors").exists())
            found = train.run(self.settings, run, lambda line: None)
        self.assertIn("gap", found)
        _, header = train.load_state(run / "best.safetensors")
        self.assertEqual((header["next"], header["best"]), (6, found["val"]["error"]))


class Settings(unittest.TestCase):
    def test_what_does_not_go_together(self):
        for change, message in (({"task": "warp"}, "tasks are"), ({"precision": "double"}, "half' or 'single"),
                                ({"task": "patches"}, "coarse names its run"), ({"output": "tissues", "task": "box"}, "coarse task"),
                                ({"steps": -1}, "at least 1")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                train.Settings(**{"task": "coarse", "bank": "x", **change}).check()

    def test_every_task_has_its_length(self):
        for name, task in tasks.TASKS.items():
            self.assertEqual(train.Settings(name, "x").steps, task.steps)
            self.assertEqual(train.Settings(name, "x", steps=7).steps, 7)

    def test_more_inputs(self):
        """The patch networks start from the coarse one, which has no second input."""
        one = networks.new("unet3d", 0, n_in=1, n_ch=2, depth=1)
        two = networks.with_inputs(one, 2)
        self.assertEqual({k: v.shape for k, v in two.items()},
                         {k: v.shape for k, v in networks.new("unet3d", 0, n_in=2, n_ch=2, depth=1).items()})
        name = "unet.inp.double_conv.0.weight"
        np.testing.assert_array_equal(two[name][:, :1], one[name])
        self.assertFalse(two[name][:, 1:].any())
        self.assertIs(networks.with_inputs(two, 2), two)

    def test_the_benchmark_searches_last(self):
        """What is quick comes first, and Ctrl-C ends the search without a traceback."""
        from t1sim.training import cli, preview

        calls = []

        def benchmark(task, repeats, device, size, precision, beam, check):
            calls.append((beam, precision, check))
            if beam:
                raise KeyboardInterrupt

        with mock.patch.object(preview, "benchmark", benchmark), contextlib.redirect_stdout(io.StringIO()) as said:
            code = cli.main(["benchmark", "--task", "coarse", "--precision", "both", "--beam", "2", "0"])
        self.assertEqual(calls, [(0, "half", True), (0, "single", True), (2, "half", False)])
        self.assertEqual(code, 130)
        self.assertIn("kept", said.getvalue())

    def test_default_workers(self):
        """Two on a small computer and eight on a large one, whatever the processors; four if the memory is not known."""
        for gigabytes, cores, workers in ((16, 10, 2), (36, 14, 6), (128, 16, 8), (8, 8, 1), (64, 4, 2)):
            sizes = {"SC_PHYS_PAGES": gigabytes * 2 ** 30 // 4096, "SC_PAGE_SIZE": 4096}
            with mock.patch("os.cpu_count", return_value=cores), mock.patch("os.sysconf", side_effect=sizes.__getitem__):
                self.assertEqual(train.default_workers(), workers, (gigabytes, cores))
        with mock.patch("os.cpu_count", return_value=20), mock.patch("os.sysconf", side_effect=ValueError):
            self.assertEqual(train.default_workers(), 4)

    def test_learning_rate(self):
        rates = [train.learning_rate(i, 1000, 1e-3) for i in range(1000)]
        self.assertAlmostEqual(max(rates), 1e-3)
        self.assertEqual(int(np.argmax(rates)), 49)
        self.assertLess(rates[-1], 1.1e-5)
        self.assertTrue(all(r > 0 for r in rates))


class Bank(unittest.TestCase):
    def test_round_trip_and_index(self):
        with tempfile.TemporaryDirectory() as folder:
            toy = anatomy(split="val")
            toy.save(bank.path_of(folder, "toy", "seg"))
            again = bank.Anatomy.load(bank.path_of(folder, "toy", "seg"))
            np.testing.assert_array_equal(again.tissues, toy.tissues)
            self.assertEqual(again.meta, toy.meta)
            self.assertEqual(len(bank.index(folder, "seg", "val")), 1)
            self.assertEqual(bank.index(folder, "seg", "train"), [])
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ["toy_seg.npz"])

    def test_two_scans_of_one_name_are_refused(self):
        """The bank keeps an anatomy by the name of its scan: the second would be left out as made already."""
        from t1sim.training import cli

        with mock.patch.object(bank, "build", side_effect=AssertionError("built")), \
                contextlib.redirect_stderr(io.StringIO()) as said:
            code = cli.main(["bank", "sub-01/T1.nii.gz", "sub-02/T1.nii.gz", "sub-03/other.nii", "--bank", "nowhere"])
        self.assertEqual(code, 1)
        self.assertIn("several are called T1:", said.getvalue())

    def test_reduced(self):
        toy = anatomy(shape=(48, 60, 54), voxel=2.0)
        with tempfile.TemporaryDirectory() as folder:
            path = bank.path_of(folder, "toy", "seg")
            toy.save(path)
            small = bank.Anatomy.load(path, 3)
            self.assertEqual(len(bank.index(folder, "seg")), 1)                      # the copy is no anatomy of its own
            with mock.patch.object(bank.Anatomy, "reduced", side_effect=AssertionError("made again")):
                again = bank.Anatomy.load(path, 3)
            np.testing.assert_array_equal(again.tissues, small.tissues)
        self.assertEqual(small.shape, (16, 20, 18))
        np.testing.assert_allclose(small.meta["voxel"], 6.0)
        np.testing.assert_array_equal(small.tissues.sum(0, dtype=int), np.where(small.brain, 255, 0))
        for t in range(3):                                                           # the volumes of the tissues stay
            self.assertAlmostEqual(small.tissues[t].sum(dtype=float) * 27 / toy.tissues[t].sum(dtype=float), 1, delta=0.08)
        centres = [(np.array(a.meta["to_template"]) @ np.append(np.argwhere(a.brain).mean(0), 1))[:3] for a in (toy, small)]
        np.testing.assert_allclose(*centres, atol=0.5)

    def test_bytes_sum_to_one(self):
        rng = np.random.default_rng(0)
        fractions = rng.dirichlet([0.3, 0.3, 0.3], (12, 12, 12))
        brain = rng.random((12, 12, 12)) > 0.3
        out = bank._bytes(fractions, brain)
        np.testing.assert_array_equal(out.astype(int).sum(0), np.where(brain, 255, 0))
        self.assertLessEqual(np.abs(out / 255 - np.moveaxis(fractions, -1, 0))[:, brain].max(), 1.01 / 255)

    def test_arteries_leave_no_tunnels(self):
        toy = anatomy(shape=(60, 70, 60), voxel=1.0)
        brain, tunnel = toy.brain.copy(), np.zeros(toy.shape, dtype=bool)
        tunnel[29:31, :35, 29:31] = True                               # from the face into the middle of the brain
        opened = brain & ~tunnel
        bright = tunnel | (toy.structures == 255)                      # as bright as the fat of the head
        closed = bank._with_arteries(opened, bright, (1, 1, 1))
        self.assertGreater((brain & tunnel).sum(), 50)
        self.assertLess((brain & ~closed).sum(), 9)                    # but for its mouth
        self.assertLess((closed & ~brain).sum(), 0.01 * brain.sum())   # and the head stays outside
        dark = bank._with_arteries(opened, np.zeros_like(tunnel), (1, 1, 1))
        np.testing.assert_array_equal(dark, opened)

    def test_problems(self):
        good = {"brain_ml": 1400, "gm_share": 0.45, "wm_share": 0.35, "likeness": 0.99, "cut": 0}
        self.assertEqual(bank.problems(good), [])
        self.assertEqual(bank.problems({**good, "likeness": 0.5, "cut": 0.1}), ["likeness", "cut"])

    def test_labelled_lesions_and_an_atrophy_are_refused(self):
        """The mask is that of the anatomy before the atrophy."""
        truth = {"space": "template", "label": np.empty(bank.WORKING_SHAPE), "lesions": np.ones((2, 2, 2), bool),
                 "settings": {"Lesions": "label", "Atrophy": [{"change": -0.1}]}}
        with self.assertRaisesRegex(ValueError, "'fill' or 'keep'"):
            bank.from_truth(truth, "toy")

    def test_from_truth(self):
        """The two anatomies of a ground truth, on a small working grid and an oblique scan."""
        import nibabel as nib

        from t1sim import atlas, simulate, synthesis

        shape = (60, 70, 60)
        toy = anatomy(shape=shape, voxel=3.8)
        fractions = np.moveaxis(toy.tissues, 0, -1).astype(np.float32) / 255
        image_fractions = fractions.copy()
        image_fractions[toy.structures == 254] = (0, 1, 0)                         # the image shows the vessel as GM
        hole = tuple(np.argwhere(toy.tissues[2] == 255)[500])                       # too bright for a label
        fractions[hole] = image_fractions[hole] = 0
        affine = np.array(toy.meta["to_template"])
        means = {"CSF": 90.0, "GM": 225.0, "WM": 300.0}
        corrected = toy.scan.astype(np.float32) * 3
        world = np.eye(4) * [1.1, 1.1, 1.1, 1]
        turn = np.eye(4)
        turn[:2, :2] = [[np.cos(0.1), -np.sin(0.1)], [np.sin(0.1), np.cos(0.1)]]
        scan_affine = np.linalg.inv(world) @ turn @ affine
        scan = nib.Nifti1Image(corrected[::-1].copy(), scan_affine @ np.array(
            [[-1, 0, 0, shape[0] - 1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]))
        truth = {"space": "template", "fractions": fractions, "image_fractions": image_fractions,
                 "label": fractions @ np.array([1, 2, 3], dtype=np.float32), "corrected": corrected, "means": means,
                 "ideal": synthesis.render(image_fractions, means, corrected), "affine": affine,
                 "to_scan": np.linalg.inv(world) @ affine, "world": world, "scan_image": scan, "iy": None, "template_mat": None,
                 "tags": "", "parameters": {"AffineVolumeScaling": 1.331}}
        crop = (slice(2, -2), slice(3, -3), slice(0, 56))
        regions = np.where(toy.structures == 3, 60, 0)
        with mock.patch.object(bank, "WORKING_SHAPE", shape), mock.patch.object(simulate, "DEEPMRIPREP_CROP", crop), \
                mock.patch.object(atlas, "to_grid", return_value=regions):
            made = bank.from_truth(truth, "toy", {"split": "train"})
        seg, bet = made["seg"], made["bet"]
        self.assertEqual(seg.shape, (56, 64, 56))
        toy.structures[hole], toy.tissues[(slice(None), *hole)] = 254, (255, 0, 0)  # is CSF and looks like the scan
        np.testing.assert_array_equal(seg.structures, toy.structures[crop])
        np.testing.assert_array_equal(seg.tissues, toy.tissues[(slice(None), *crop)])
        self.assertEqual(seg.meta["means"], {"CSF": 0.3, "GM": 0.75, "WM": 1.0})
        self.assertEqual(seg.meta["problems"], [])
        self.assertEqual(bet.shape, shape)
        # the brain of both lies at one place of the template
        for item in (seg, bet):
            where = np.argwhere(item.brain).mean(0)
            place = (np.array(item.meta["to_template"]) @ np.append(where, 1))[:3]
            expected = (affine @ np.append(np.argwhere(toy.brain).mean(0), 1))[:3]
            np.testing.assert_allclose(place, expected, atol=1.0)
        # a hyperintensity: as dark as the scan has it, and white matter for the networks
        lesions = np.zeros(shape, dtype=bool)
        lesions[tuple(np.argwhere(toy.tissues[2] == 255)[900])] = True
        image_fractions[lesions] = (0, 0.6, 0.4)
        truth.update(lesions=lesions, settings={"Lesions": "label"})
        with mock.patch.object(bank, "WORKING_SHAPE", shape), mock.patch.object(simulate, "DEEPMRIPREP_CROP", crop), \
                mock.patch.object(atlas, "to_grid", return_value=regions):
            old = bank.from_truth(truth, "toy")["seg"]
        self.assertEqual((old.meta["tissues"], old.meta["labels"]), (["CSF", "GM", "WM", "WMH"], [1.0, 2.0, 3.0, 3.0]))
        np.testing.assert_array_equal(old.tissues[:, lesions[crop]].T, [[0, 0, 102, 153]])
        self.assertEqual(old.meta["means"]["WMH"], old.meta["means"]["GM"])
        self.assertAlmostEqual(bet.meta["brain_ml"] * 1.331 / seg.meta["brain_ml"] * (0.5 / 3.8) ** 3, 1, delta=0.05)


if __name__ == "__main__":
    unittest.main()
