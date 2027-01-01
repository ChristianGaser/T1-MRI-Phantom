"""The training: samples from the bank, updates, checks and checkpoints.

A run is a folder::

    run.json             what was asked for, and the anatomies of the bank
    last.safetensors     the state of the training, to continue from
    best.safetensors     the state with the lowest error on held-out anatomies
    log.csv              the loss
    validation.csv       the errors on held-out and on training anatomies
    validation_images/   the images for that, until the run is finished

The samples are made by worker processes on the CPU while the GPU trains, so on
Apple silicon both have work.

**Two groups are validated**: held-out anatomies, and as many of the training,
with the same contrasts and the same seeds.  Their difference (``gap`` in the
output) holds what the network knows by heart, and also that the people of one
group are harder to segment than those of the other.  With few cases the second
part is not small: look at how the gap grows during the training, and not at its
first value.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import signal
import time
import zlib
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import augment, bank, networks, tasks
from .engine import Engine
from .generator import Generator

#: What a validation image looks like: no deformation, one of three contrasts, a common voxel size and noise.
VALIDATION = {
    "mirror": None, "texture": None, "deformation": None, "b0": None,
    "affine": {"size": 0.0, "stretch": 0.0, "rotate": 0.0, "shear": 0.0, "translate": 0.0},
    "bias": {"p": 1.0, "percent": [20.0, 20.0], "strength": [2, 2]},
    "resolution": {"p": 1.0, "voxel_mm": [1.0, 1.0], "slices": 0.0, "sinc": 0.0, "native": 0.0},
    "kspace": None, "noise": {"p": 1.0, "snr": [30.0, 30.0], "gaussian": 0.0},
    "background": None, "field_of_view": None,
}
VALIDATION_CONTRASTS = ("scan", "t2w", "flair")


def default_workers() -> int:
    """Half the processors, 8 at most, and no more than fit into half the memory with 3 GB each."""
    count = min(8, (os.cpu_count() or 2) // 2)
    try:
        count = min(count, int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 / 3e9))
    except (AttributeError, OSError, ValueError):       # a system that does not say
        count = min(count, 4)
    return max(1, count)


@dataclass
class Settings:
    """What a run is.

    Attributes:
        task: One of :data:`t1sim.training.tasks.TASKS`.
        bank: The folder of the anatomies.
        steps: Updates of the run; 0: the number of the task.  For ``patches``
            a step is a volume, with ``per_volume`` updates.
        batch: Samples per update.
        lr: Largest learning rate.  It rises over the first 5% of the steps
            and falls to a hundredth of it as a cosine.
        config: Augmentations, over those of the task.
        init: What to start from: the folder of a run, whose best state is
            taken, a network file of T1Prep, or for ``patches`` also a folder
            with all 18.  None starts anew, and the patches from the coarse
            network, which knows the contrasts already.
        coarse: For ``patches``: the coarse network, whose label map is the
            second input: the folder of its run, or a network file.
        per_volume: For ``patches``: patches of one volume, each an update.
        specialise: For ``patches``: train 18 networks, each on its own places;
            False: one network for all places.
        output: ``"label"`` for a label map, as T1Prep needs it; ``"tissues"``
            for a class per tissue.
        tissues: Tissues besides those of the bank, see
            :class:`t1sim.training.generator.Generator`.
        seed: Seed of the run.
        workers: Processes that make samples; 0: this one; None: as many as
            :func:`default_workers` finds room for.
        validate, save: Steps between two validations and two checkpoints.
        cases: Anatomies per validation group.
        device: Device of tinygrad; None for its default, the GPU.
        precision: ``"half"`` or ``"single"`` for the volumes inside the network
            while it is trained (:class:`t1sim.training.engine.Engine`).
        beam: Width of tinygrad's search for faster kernels; 0 for none.
    """

    task: str
    bank: str
    steps: int = 0
    batch: int = 1
    lr: float = 1e-3
    config: dict = field(default_factory=dict)
    init: str = None
    coarse: str = None
    per_volume: int = 4
    specialise: bool = False
    output: str = "label"
    tissues: dict = field(default_factory=dict)
    seed: int = 1
    workers: int = None
    validate: int = 2000
    save: int = 250
    cases: int = 6
    device: str = None
    precision: str = "half"
    beam: int = 0

    def __post_init__(self):
        if self.steps == 0 and self.task in tasks.TASKS:
            self.steps = tasks.TASKS[self.task].steps
        if self.workers is None:
            self.workers = default_workers()

    def check(self) -> None:
        """Raise an error for what does not go together."""
        if self.task not in tasks.TASKS:
            raise ValueError(f"the tasks are {', '.join(tasks.TASKS)}, not {self.task!r}")
        if self.steps < 1 or self.batch < 1 or self.per_volume < 1:
            raise ValueError("steps, batch and per_volume are at least 1")
        if self.task == "patches":
            if not self.coarse:
                raise ValueError("the patch networks see the label map of the coarse network: coarse names its run")
            if self.batch != 1:
                raise ValueError("batch is not for the patches, of which every volume gives several")
        if self.precision not in ("half", "single"):
            raise ValueError("precision is 'half' or 'single'")
        if self.output not in ("label", "tissues"):
            raise ValueError("output is 'label' or 'tissues'")
        if self.output == "tissues" and not self.task.startswith("coarse"):
            raise ValueError("classes of tissues are there for the coarse tasks")


def setup(settings: Settings, meta: dict, config: dict = None) -> tuple:
    """Generator, preparation, architecture options and loss of a task.

    Args:
        settings: The settings of the run.
        meta: That of an anatomy of the bank, for its tissues.
        config: Augmentations over those of the task and the run.
    """
    task = tasks.TASKS[settings.task]
    merged = augment.merge(task.config, settings.config, config)
    if settings.output == "tissues":
        generator = Generator(merged, task.shape, "tissues", settings.tissues)
        # the background is a class of its own
        options = {**task.network, "n_out": 1 + len(generator.names(meta))}
        return generator, tasks.prepare_tissues, options, "tissues"
    return Generator(merged, task.shape, task.target, settings.tissues), task.prepare, task.network, task.loss


class Samples:
    """The samples of a run: number *i* is always the same one.

    Every anatomy is used once before one is used again.  The task is part of
    the seed: a run that goes on from that of another task sees new images.
    """

    def __init__(self, settings: Settings, files: list, config: dict = None, first: int = 0, count: int = None):
        self.settings, self.files, self.first = settings, [str(f) for f in files], first
        self.count = settings.steps * settings.batch - first if count is None else count
        self.generator, self.prepare, _, _ = setup(settings, bank.read_meta(files[0]), config)
        self._kept = (None, None)
        self.seed = [settings.seed, zlib.crc32(settings.task.encode())]

    def __len__(self) -> int:
        return self.count

    def anatomy_of(self, number: int) -> str:
        """The file of the anatomy of sample *number*."""
        turn, place = divmod(number, len(self.files))
        order = np.random.default_rng([*self.seed, turn]).permutation(len(self.files))
        return self.files[order[place]]

    def __getitem__(self, i: int) -> tuple:
        number = self.first + i
        return self.make(self.anatomy_of(number), [*self.seed, number])

    def make(self, path: str, seed: list) -> tuple:
        """Input and answer of one sample, (C, X, Y, Z) float32 each."""
        if self._kept[0] != path:
            self._kept = (path, bank.Anatomy.load(path, tasks.TASKS[self.settings.task].factor))
        failure = None
        for attempt in range(3):            # a draw can leave nothing to see: another one instead of the end of a run
            try:
                state = self.generator(self._kept[1], [*seed, attempt])
                x, y = self.prepare(state, np.random.default_rng([*seed, attempt, 1]))
                break
            except ValueError as error:
                failure = error
        else:
            raise RuntimeError(f"no sample from {path} with the seed {seed}: {failure}") from failure
        return np.ascontiguousarray(x, dtype=np.float32), np.ascontiguousarray(y, dtype=np.float32)


class Cases:
    """The images of a validation: every anatomy in every contrast, without the variety of the training."""

    def __init__(self, settings: Settings, files: list, contrasts=VALIDATION_CONTRASTS, seed: int = 0):
        self.samples = {c: Samples(settings, files, {**VALIDATION, "contrast": {"weights": {c: 1.0}}})
                        for c in contrasts}
        self.cases = [(str(path), contrast, [seed, i]) for i, path in enumerate(files) for contrast in contrasts]

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, i: int) -> tuple:
        path, contrast, seed = self.cases[i]
        return self.samples[contrast].make(path, seed)


class Stored:
    """A dataset that keeps its samples in a folder, in 16 bits: each is made once."""

    def __init__(self, samples, folder):
        self.samples, self.folder = samples, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.samples)

    def _file(self, i: int) -> Path:
        return self.folder / f"{i}.npz"

    @property
    def complete(self) -> bool:
        return all(self._file(i).is_file() for i in range(len(self)))

    def __getitem__(self, i: int) -> tuple:
        if not self._file(i).is_file():
            x, y = (part.astype(np.float16) for part in self.samples[i])
            partial = self.folder / f"{i}.part.npz"
            np.savez(partial, x=x, y=y)
            os.replace(partial, self._file(i))
        with np.load(self._file(i)) as data:
            return data["x"].astype(np.float32), data["y"].astype(np.float32)


#: What a worker makes its samples from.
_SAMPLES = None


def _start_worker(samples) -> None:
    global _SAMPLES
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # the run is stopped by the process that trains
    _SAMPLES = samples


def _make(i: int) -> tuple:
    return _SAMPLES[i]


def _ahead(samples, workers: int):
    """The samples of a dataset in their order, made ahead by *workers* processes of one thread each."""
    alone = {f"{name}_NUM_THREADS": "1" for name in ("OMP", "OPENBLAS", "MKL")} | {"VECLIB_MAXIMUM_THREADS": "1"}
    before = {name: os.environ.get(name) for name in alone}
    # A process that uses the GPU must not be forked
    pool = ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), _start_worker, (samples,))
    try:
        os.environ.update(alone)                            # what a new process reads at its start
        waiting = deque(pool.submit(_make, i) for i in range(min(2 * workers, len(samples))))
        for name, value in before.items():
            os.environ.pop(name) if value is None else os.environ.__setitem__(name, value)
        for i in range(len(waiting), len(samples) + len(waiting)):
            sample = waiting.popleft().result()
            if i < len(samples):
                waiting.append(pool.submit(_make, i))
            yield sample
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def batches(samples, batch: int, workers: int):
    """The samples of a dataset in batches of numpy arrays, made ahead by *workers* processes; 0: by this one."""
    pending = []
    for sample in _ahead(samples, workers) if workers > 0 else (samples[i] for i in range(len(samples))):
        pending.append(sample)
        if len(pending) == batch:
            yield tuple(np.stack(part) for part in zip(*pending))
            pending = []


def learning_rate(step: int, steps: int, lr: float) -> float:
    """The learning rate of a step: a linear rise over the first 5%, then a cosine to lr / 100."""
    rise = max(1, round(0.05 * steps))
    if step < rise:
        return lr * (step + 1) / rise
    share = (step - rise) / max(steps - rise, 1)
    return lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * share)))


# ------------------------------------------------------------------ evaluation
def errors(task: str, answer: np.ndarray, truth: np.ndarray, tissues=("CSF", "GM", "WM")) -> dict:
    """The errors of one answer, (C, X, Y, Z).

    Returns:
        For the masks ``error`` = 1 - Dice.  For label maps the mean absolute
        error of the label in the brain as ``error``, and the Dice of the
        fractions of GM and WM the label stands for.  For classes ``error`` = 1 -
        the mean Dice, and the Dice of every tissue.
    """
    def dice(a, b):
        return float(2 * np.minimum(a, b).sum(dtype=np.float64) / max(float((a + b).sum(dtype=np.float64)), 1e-9))

    if task == "brain":
        return {"error": 1 - dice((answer[1] > 0.5).astype(np.float32), truth[0])}
    if task == "tissues":
        share = np.exp(answer - answer.max(0))
        share /= share.sum(0)
        found = {f"dice_{name}": dice(share[i + 1], truth[i + 1]) for i, name in enumerate(tissues)}
        return {"error": 1 - float(np.mean(list(found.values()))), **found}
    answer, truth = answer[0], truth[0]
    inside = (truth > 0) | (answer > 0.5)
    out = {"error": float(np.abs(answer - truth)[inside].mean(dtype=np.float64))}
    for name, value in (("GM", 2), ("WM", 3)):
        share = [np.clip(1 - np.abs(label - value), 0, None) for label in (answer, truth)]
        out[f"dice_{name}"] = dice(*share)
    return out


class Patches:
    """The patch networks at work: the coarse label map as second input, and 1 or 18 states of one engine."""

    def __init__(self, settings: Settings, engine):
        coarse = tasks.TASKS["coarse"]
        self.coarse = Engine(coarse.network["arch"], weights_at(settings.coarse, "coarse")[0], coarse.loss,
                             settings.device)
        self.engine, self.specialise = engine, settings.specialise
        self.states, self.active = {}, None

    def both(self, x: np.ndarray) -> np.ndarray:
        """Image and coarse label map, (2, X, Y, Z), of an image (1, X, Y, Z)."""
        label = self.coarse.predict(tasks.resize(x[0], tasks.COARSE)[None, None])[0, 0]
        return np.stack([x[0], tasks.resize(label, x.shape[1:])])

    def switch(self, number: int) -> None:
        """Give the engine the network of patch *number*."""
        model = number % tasks.N_PATCH_MODELS if self.specialise else 0
        if model != self.active:
            if self.active is not None:
                self.states[self.active] = self.engine.state()
            if model in self.states:
                self.engine.load(self.states[model])
            self.active = model

    def all_states(self) -> dict:
        if self.active is not None:
            self.states[self.active] = self.engine.state()
        return self.states


def evaluate(settings: Settings, answer, files: list, contrasts=VALIDATION_CONTRASTS, seed: int = 0, keep=None) -> list:
    """The errors on some anatomies, each in every contrast.

    Args:
        settings: The settings of the run.
        answer: ``x -> answer`` for (C, X, Y, Z) arrays.
        files: The anatomies.
        contrasts: Families of :mod:`t1sim.training.contrast`.
        seed: Seed of the images; the same for every group and every check.
        keep: A folder to keep the images in, for the next check.

    Returns:
        One dict per image: ``name``, ``contrast`` and the :func:`errors`.
    """
    rows, cases = [], Cases(settings, files, contrasts, seed)
    kind = "tissues" if settings.output == "tissues" else tasks.TASKS[settings.task].loss
    source = cases if keep is None else Stored(cases, keep)
    workers = 0 if keep is not None and source.complete else min(settings.workers, len(cases))
    for (path, contrast, _), (x, y) in zip(cases.cases, batches(source, 1, workers)):
        meta = bank.read_meta(path)
        rows.append({"name": meta["name"], "contrast": contrast,
                     **errors(kind, answer(x[0]), y[0], cases.samples[contrast].generator.names(meta))})
    return rows


def answer_with(settings: Settings, engine, patches: Patches = None):
    """``x -> answer`` of a network in training, for :func:`evaluate`.

    For the patch networks the answer is the label map put together from all 27
    patches, with the Gaussian weights of libCAT.
    """
    if patches is None:
        return lambda x: engine.predict(x[None])[0]

    ramp = np.exp(-0.5 * ((np.arange(tasks.PATCH) - 0.5 * (tasks.PATCH - 1)) / 30.0) ** 2).astype(np.float32)
    gauss = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None, :]

    def answer(x):
        both = patches.both(x)
        total, weight = np.zeros(x.shape, dtype=np.float32), np.zeros(x.shape, dtype=np.float32)
        order = sorted(range(len(tasks.PATCHES)), key=lambda n: n % tasks.N_PATCH_MODELS)
        for number in order:
            patches.switch(number)
            found = engine.predict(tasks.cut_patch(both, number)[None])[0]
            found = found[:, ::-1] if number >= tasks.N_PATCH_MODELS else found
            place = (slice(None), *(slice(s, s + tasks.PATCH) for s in tasks.PATCHES[number]))
            total[place] += found * gauss
            weight[place] += gauss
        return total / np.maximum(weight, 1e-6)

    return answer


def summary(rows: list) -> dict:
    """The mean of every error over images, and of ``error`` per contrast."""
    keys = [k for k in rows[0] if k not in ("name", "contrast")]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    for contrast in dict.fromkeys(r["contrast"] for r in rows):
        out[f"error_{contrast}"] = float(np.mean([r["error"] for r in rows if r["contrast"] == contrast]))
    return out


# ------------------------------------------------------------------- a run
def _save_state(path: Path, states: dict, header: dict) -> None:
    from t1prep.nn.weights import save_safetensors

    arrays = {f"{model}/{name}": value for model, state in states.items() for name, value in state.items()}
    save_safetensors(path, arrays, {"run": json.dumps(header)})


def load_state(path) -> tuple:
    """States by network number, and the header, of a checkpoint."""
    from t1prep.nn.weights import load_safetensors

    arrays, meta = load_safetensors(path)
    states = {}
    for key, value in arrays.items():
        model, name = key.split("/", 1)
        states.setdefault(int(model), {})[name] = value
    return states, json.loads(meta["run"])


def _append(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, list(row), lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


def weights_at(path, task: str) -> dict:
    """Weights by network number of what a run has trained, or T1Prep has.

    Args:
        path: The folder of a run (its best state), a checkpoint, a network file
            of T1Prep, or a folder of those, of which the ones of *task* are
            taken.
        task: One of :data:`t1sim.training.tasks.TASKS`.
    """
    path = Path(path)
    state = path / "best.safetensors" if path.is_dir() else path
    if state.is_file() and state.name in ("best.safetensors", "last.safetensors"):
        return {i: {k[len("weights/"):]: v for k, v in of.items() if k.startswith("weights/")}
                for i, of in load_state(state)[0].items()}
    if path.is_dir():
        return {i: networks.read(path / f"{name}.safetensors")[1] for i, name in enumerate(tasks.TASKS[task].networks)}
    return {0: networks.read(path)[1]}


def _start_weights(settings: Settings, options: dict) -> dict:
    """Weights by network number at the start of a run: new ones, or those of ``init``."""
    init = settings.init or settings.coarse
    if not init:
        return {0: networks.new(seed=settings.seed, **options)}
    wanted, out = networks.new(seed=0, **options), {}
    for i, weights in weights_at(init, settings.task).items():
        weights = networks.with_inputs(weights, options.get("n_in", 1))
        if {k: v.shape for k, v in weights.items()} != {k: v.shape for k, v in wanted.items()}:
            raise ValueError(f"{init} does not hold a network for the task {settings.task}")
        out[i] = weights
    return out


def fresh(weights: dict) -> dict:
    """The state of an engine that starts from *weights*."""
    zeros = {name: np.zeros_like(value) for name, value in weights.items()}
    return {**{f"weights/{k}": v for k, v in weights.items()}, **{f"m/{k}": v for k, v in zeros.items()},
            **{f"v/{k}": v for k, v in zeros.items()}, "steps": np.array([0], dtype=np.int64)}


def spread(files: list, count: int) -> list:
    """At most *count* of the files, evenly from the list, which is sorted by dataset."""
    if len(files) <= count:
        return list(files)
    return [files[i * len(files) // count] for i in range(count)]


def fingerprint(files: list) -> str:
    """A short name for a set of anatomies: the same for the same names."""
    return hashlib.sha256("\n".join(sorted(Path(f).name for f in files)).encode()).hexdigest()[:16]


def run(settings: Settings, folder, report=print) -> dict:
    """Train, or continue a run that is there.

    Args:
        settings: The settings.  For a run that is continued they have to be
            the same, but for ``workers``, ``validate``, ``save``, ``cases``,
            ``device``, ``precision`` and ``beam``.
        folder: The folder of the run.
        report: Called with every line of the progress.

    Returns:
        The last validation: ``{"val": ..., "train": ..., "gap": ...}``.
    """
    settings.check()
    folder, task = Path(folder), tasks.TASKS[settings.task]
    folder.mkdir(parents=True, exist_ok=True)
    groups = {split: bank.index(settings.bank, task.kind, split) for split in ("train", "val")}
    train, held_out = ([path for path, _ in groups[split]] for split in ("train", "val"))
    if not train:
        raise ValueError(f"no anatomies to train on in {settings.bank}: t1sim-train bank makes them")
    header = {"settings": json.loads(json.dumps(asdict(settings))), "anatomies": fingerprint(train),
              "scans": {split: sorted({bank.scan_of(meta) for _, meta in found}) for split, found in groups.items()}}
    free = {"workers", "validate", "save", "cases", "device", "precision", "beam"}

    first, best, last = 0, math.inf, folder / "last.safetensors"
    if last.exists():
        states, old = load_state(last)
        changed = [k for k, v in old["settings"].items() if k not in free and v != header["settings"][k]]
        if changed:
            raise ValueError(f"{folder} holds a run with other settings ({', '.join(changed)}); use another folder")
        if old["anatomies"] != header["anatomies"]:
            raise ValueError(f"{folder} holds a run on other anatomies; use another folder")
        first = old["next"]
        if (folder / "best.safetensors").exists():       # it may be newer than the last checkpoint
            best = load_state(folder / "best.safetensors")[1]["best"]
        report(f"continuing at step {first}")
    else:
        _, _, options, _ = setup(settings, bank.read_meta(train[0]))
        states = {i: fresh(w) for i, w in _start_weights(settings, options).items()}
    (folder / "run.json").write_text(json.dumps(header, indent=1))

    _, _, options, loss = setup(settings, bank.read_meta(train[0]))
    weights = {k[len("weights/"):]: v for k, v in states[min(states)].items() if k.startswith("weights/")}
    engine = Engine(options["arch"], weights, loss, settings.device, settings.precision == "half", settings.beam)
    patches = None
    if settings.task == "patches":
        patches = Patches(settings, engine)
        models = range(tasks.N_PATCH_MODELS) if settings.specialise else (0,)
        # networks that start from a shared one
        patches.states = {i: states.get(i, states[min(states)]) for i in models}
    else:
        engine.load(states[0])
    report(f"{settings.task}: {len(train)} anatomies, {len(held_out)} held out, {settings.steps - first} steps, "
           f"tinygrad on {engine.device}, {sum(w.size for w in weights.values())} parameters")

    images = folder / "validation_images"

    def checkpoint(path, step):
        now = patches.all_states() if patches else {0: engine.state()}
        _save_state(path, now, {**header, "next": step, "best": None if math.isinf(best) else best})

    def check(step):
        nonlocal best
        answer = answer_with(settings, engine, patches)
        groups = {"train": spread(train, settings.cases), "val": spread(held_out, settings.cases)}
        found = {name: summary(evaluate(settings, answer, files, keep=images / f"{name}_{fingerprint(files)}"))
                 for name, files in groups.items() if files}
        for name, values in found.items():
            rounded = {key: round(value, 5) for key, value in values.items()}
            _append(folder / "validation.csv", {"step": step, "group": name, **rounded})
        if "val" in found:
            found["gap"] = found["val"]["error"] - found["train"]["error"]
            report(f"step {step}: error on held-out anatomies {found['val']['error']:.4f}, on those of the training "
                   f"{found['train']['error']:.4f}, gap {found['gap']:+.4f}")
        else:
            report(f"step {step}: error on anatomies of the training {found['train']['error']:.4f}")
        error = found.get("val", found["train"])["error"]
        if error < best:
            best = error
            checkpoint(folder / "best.safetensors", step)
        return found

    samples = Samples(settings, train, first=first * settings.batch)
    # a run that is complete may have been stopped in its last validation
    found = check(first) if first == settings.steps else {}
    losses, began, waited, mark = [], time.time(), 0.0, time.time()
    for step, (x, y) in enumerate(batches(samples, settings.batch, settings.workers), start=first):
        waited += time.time() - mark
        lr = learning_rate(step, settings.steps, settings.lr)
        if patches is None:
            losses.append(engine.step(x, y, lr))
        else:
            rng = np.random.default_rng([settings.seed, step, 3])
            both = patches.both(x[0])
            for number in rng.choice(len(tasks.PATCHES), min(settings.per_volume, len(tasks.PATCHES)), replace=False):
                patches.switch(int(number))
                losses.append(engine.step(tasks.cut_patch(both, number)[None], tasks.cut_patch(y[0], number)[None], lr))
        # half precision may lose an update now and then; a training that diverges loses them all
        if engine.skipped > 10 + 0.01 * (step - first):
            raise RuntimeError(f"{engine.skipped} updates without finite gradients until step {step}; the last "
                               f"checkpoint is {last}.  Try --precision single or a lower --lr")
        done = step + 1
        if done % settings.save == 0 or done == settings.steps:
            checkpoint(last, done)
            losses = [value for value in losses if math.isfinite(value)] or [math.nan]
            _append(folder / "log.csv", {"step": done, "loss": round(float(np.mean(losses)), 6), "lr": f"{lr:.3g}",
                                         "seconds": round((time.time() - began) / (done - first), 3),
                                         "waited": round(waited / (done - first), 3)})
            report(f"step {done}/{settings.steps}: loss {np.mean(losses):.4f}, "
                   f"{(time.time() - began) / (done - first):.2f} s per step, {waited / (done - first):.2f} s of it "
                   "waiting for samples")
            losses = []
        if done % settings.validate == 0 or done == settings.steps:
            found = check(done)
        mark = time.time()
    shutil.rmtree(images, ignore_errors=True)
    return found
