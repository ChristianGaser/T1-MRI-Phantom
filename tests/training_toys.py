"""A made-up head for the tests of the training."""

import numpy as np

from t1sim.training import bank
from t1sim.training.contrast import OUTSIDE, VESSELS


def anatomy(shape=(48, 56, 48), voxel=3.5, kind="seg", name="toy", brain_ml=None, **meta):
    """A ball of WM in a shell of GM in CSF, in a head with fat; soft borders, a thalamus and a vessel."""
    centre = (np.array(shape) - 1) / 2
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")).astype(float)
    # not symmetric, so that a mirrored or shifted volume is another one
    away = (grid - centre[:, None, None, None]) / (np.array(shape) / 2)[:, None, None, None]
    r = np.sqrt(((away[0] - 0.08) / 1.0) ** 2 + (away[1] + 0.05) ** 2 + (away[2] / 0.9) ** 2)
    soft = lambda edge: np.clip((edge - r) * shape[0] / 4 + 0.5, 0, 1)
    wm, inner, all_ = soft(0.40), soft(0.52), r < 0.62
    fractions = np.stack([1 - inner, inner - wm, wm], -1) * all_[..., None]
    structures = np.where(all_, 0, OUTSIDE).astype(np.uint8)
    thalamus = np.sqrt((away[0] - 0.2) ** 2 + away[1] ** 2 + away[2] ** 2) < 0.12
    fractions[thalamus] = (0, 0.5, 0.5)
    structures[thalamus] = 3
    vessel = (np.abs(away[0]) < 0.08) & (np.abs(away[1] - 0.52) < 0.05) & all_
    fractions[vessel] = (1, 0, 0)
    structures[vessel] = VESSELS
    scan = np.where(r < 0.72, 20, np.where(r < 0.82, 180, 0))
    scan = np.where(all_, np.rint(100 * fractions @ np.array([0.3, 0.75, 1.0])), scan)
    scan[vessel] = 130
    to_template = np.diag([voxel] * 3 + [1.0])
    to_template[:3, 3] = -centre * voxel
    volume = float(all_.sum()) * voxel ** 3 / 1000
    return bank.Anatomy(bank._bytes(fractions, all_), structures, scan.astype(np.uint8), {
        "name": name, "kind": kind, "tissues": ["CSF", "GM", "WM"], "labels": [1.0, 2.0, 3.0],
        "means": {"CSF": 0.3, "GM": 0.75, "WM": 1.0}, "nodes": [0.2, 0.7, 1.8], "voxel": [voxel] * 3,
        "to_template": to_template.tolist(), "brain_ml": brain_ml or volume, "quality": {}, "problems": [], **meta})
