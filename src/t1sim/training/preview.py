"""Looking at a training: its samples, its speed, and its networks against others."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import bank, networks, tasks, train
from .engine import Engine


def preview(settings: train.Settings, path, count: int = 8) -> Path:
    """A picture of training samples: what the network sees above what it is to answer.

    Args:
        settings: The settings of a run.
        path: The PNG file.
        count: Samples; the first of the run.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = [p for p, _ in bank.index(settings.bank, tasks.TASKS[settings.task].kind, "train")]
    if not files:
        raise ValueError(f"no anatomies in {settings.bank}")
    samples = train.Samples(settings, files, count=count)
    figure, axes = plt.subplots(4, count, figsize=(2.2 * count, 9.2), squeeze=False)
    for i, (x, y) in enumerate(train._batches(samples, 1, min(settings.workers, count))):
        x, y = x[0, 0], y[0, 0]
        for row, slices in enumerate(((slice(None), slice(None), x.shape[2] // 2), (x.shape[0] // 2,))):
            for k, volume in enumerate((x, y)):
                axes[2 * row + k, i].imshow(np.rot90(volume[slices]), cmap="gray")
        axes[0, i].set_title(Path(samples.anatomy_of(i)).name.rsplit("_", 1)[0], fontsize=7)
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)
    return Path(path)


def benchmark(task: str, repeats: int = 5, device: str = None, size: int = 0, precision: str = "half", beam: int = 0,
              check: bool = True, report=print) -> dict:
    """Time the updates of a training, and check the device against the CPU.

    The check uses a cube of 64 voxels: the first loss, and the gradient of
    every weight, which the first moment of the optimiser holds after one step,
    against those of the CPU in single precision.

    Args:
        task: One of :data:`t1sim.training.tasks.TASKS`.
        repeats: Updates that are timed, after two that are not.
        device: Device of tinygrad; None for its default.
        size: Edge of a cube instead of the input of the network.
        precision: ``"half"`` or ``"single"``.
        beam: Width of tinygrad's search for faster kernels; 0 for none.
        check: Also compare with the CPU.
        report: Called with every line.

    Returns:
        ``device``, ``seconds`` per update, ``started``, the seconds of the
        first two, ``memory`` in GB, and with the check ``loss_error`` and
        ``gradient_error``.
    """
    if task not in tasks.TASKS:
        raise ValueError(f"the tasks are {', '.join(tasks.TASKS)}, not {task!r}")
    of, half = tasks.TASKS[task], precision == "half"
    rng, weights = np.random.default_rng(0), networks.new(seed=0, **of.network)

    def data(shape):
        x = rng.normal(0.5, 0.3, (1, *shape)).astype(np.float32)
        return x, (x[:, :1] > 0.5).astype(np.float32)

    small = data((of.input_shape[0], 64, 64, 64))
    shape = (of.input_shape[0], *(size,) * 3) if size else of.input_shape
    x, y = data(shape)
    engine = Engine(of.network["arch"], weights, of.loss, device, half, beam)
    began = time.time()
    for _ in range(2):
        engine.step(x, y, 1e-3)
    started, began = time.time() - began, time.time()
    for _ in range(repeats):
        engine.step(x, y, 1e-3)
    seconds, voxels = (time.time() - began) / repeats, "x".join(map(str, shape[1:]))
    report(f"{task} on {engine.device}, {precision} precision, beam {beam}: {seconds:.2f} s per update of {voxels} "
           f"voxels, the first two took {started:.0f} s, {engine.memory():.1f} GB in use")
    out = {"device": engine.device, "seconds": seconds, "started": started, "memory": engine.memory()}
    if check and (engine.device != "CPU" or half):
        del engine
        states = []
        for where, how in ((device, half), ("CPU", False)):
            tested = Engine(of.network["arch"], weights, of.loss, where, how)
            states.append((tested.step(*small, 1e-3), {k: v for k, v in tested.state().items() if k.startswith("m/")}))
        (loss, found), (expected, truth) = states
        largest = max(float(np.abs(v).max()) for v in truth.values())
        out["loss_error"] = abs(loss - expected)
        out["gradient_error"] = max(float(np.abs(found[k] - v).max()) for k, v in truth.items()) / largest
        report(f"against the CPU in single precision: the loss is {out['loss_error']:.1e} apart, the gradients "
               f"{out['gradient_error']:.1e} of the largest one")
    return out


def compare(settings: train.Settings, sources: list, split: str = "val", report=print) -> dict:
    """The errors of networks on the same images, one line per network.

    Args:
        settings: The task, the bank and ``cases``; for ``patches`` also
            ``coarse``.
        sources: Network files of T1Prep, folders of them (the networks of the
            task are taken), or folders of runs (``best.safetensors``).
        split: The anatomies that are used: ``"val"`` or ``"train"``.

    Returns:
        Source -> the :func:`~t1sim.training.train.summary` of its errors.
    """
    from .export import networks_of

    task = tasks.TASKS[settings.task]
    files = train.spread([p for p, _ in bank.index(settings.bank, task.kind, split)], settings.cases)
    if not files:
        raise ValueError(f"no anatomies of the group {split!r} in {settings.bank}")
    out = {}
    for source in map(Path, sources):
        source_file = source / "best.safetensors" if source.is_dir() else source
        if source_file.is_file() and source_file.name in ("best.safetensors", "last.safetensors"):
            found, _ = networks_of(source_file)
            weights = [found[name] for name in task.networks]
        else:
            paths = [source / f"{name}.safetensors" for name in task.networks] if source.is_dir() else [source]
            weights = [networks.read(path)[1] for path in paths]
        engine = Engine(task.network["arch"], weights[0], task.loss, settings.device)
        patches = None
        if settings.task == "patches":
            settings = train.Settings(**{**vars(settings), "specialise": True})
            patches = train._Patches(settings, engine)
            weights *= tasks.N_PATCH_MODELS // len(weights)
            patches.states = {i: train._fresh(w) for i, w in enumerate(weights)}
        out[str(source)] = found = train.summary(
            train.evaluate(settings, train.answer_with(settings, engine, patches), files))
        report(f"{source}: " + ", ".join(f"{key} {value:.4f}" for key, value in found.items()))
    return out
