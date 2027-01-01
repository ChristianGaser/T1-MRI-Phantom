"""Trained networks as files T1Prep loads.

T1Prep reads ``<network>.safetensors`` from the folder ``T1PREP_MODEL_DIR``
names, and CAT-Surface gets the networks from there as ONNX files (``python -m
t1prep.nn.onnx_graph``).

Next to the networks goes ``training.json`` with the scans they were trained on.
Pass it on with them: whoever validates the networks can only then leave those
scans out.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import __version__
from . import tasks
from .train import load_state

def networks_of(checkpoint) -> tuple:
    """The networks of a checkpoint by their name in T1Prep, and its header.

    One network for all patches goes under all 18 names.
    """
    states, header = load_state(checkpoint)
    names = tasks.TASKS[header["settings"]["task"]].networks
    out = {}
    for i, name in enumerate(names):
        state = states.get(i, states[min(states)]) if len(states) in (1, len(names)) else states[i]
        out[name] = {key[len("weights/"):]: value for key, value in state.items() if key.startswith("weights/")}
    return out, header


def export(checkpoints, folder) -> list:
    """Write the networks of finished runs.

    Args:
        checkpoints: Checkpoints, or folders of runs, of which
            ``best.safetensors`` is taken.
        folder: Where the files go; those of the same name are replaced.

    Returns:
        The paths of the network files.
    """
    from t1prep.nn.weights import save_safetensors

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "training.json"
    about = json.loads(record.read_text()) if record.exists() else {}
    written = []
    for checkpoint in map(Path, checkpoints):
        checkpoint = checkpoint / "best.safetensors" if checkpoint.is_dir() else checkpoint
        found, header = networks_of(checkpoint)
        task = tasks.TASKS[header["settings"]["task"]]
        if not task.networks:
            raise ValueError(f"{checkpoint} is of the task {task.name}, which trains no network of T1Prep: go on from "
                             "it with --init")
        if header["settings"]["output"] != "label":
            raise ValueError(f"{checkpoint} answers with classes; T1Prep has no use for such a network yet")
        for name, weights in found.items():
            path = folder / f"{name}.safetensors"
            save_safetensors(path, weights, {
                "arch": task.network["arch"], "source": f"t1sim {__version__}, task {task.name}",
                "steps": header["next"], "anatomies": header["anatomies"]})
            written.append(path)
        about[task.name] = {"settings": header["settings"], "steps": header["next"], "error": header["best"],
                            "trained_on": header["scans"]["train"], "held_out": header["scans"]["val"]}
    record.write_text(json.dumps(about, indent=1))
    return written
