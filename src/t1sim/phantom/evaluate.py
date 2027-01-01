"""The evaluation of the phantom, and of a thickness measure on it.

The Python counterpart of ``matlab/thickness_phantom_eval.m``.
:func:`evaluate_phantom` checks two independent things, and the second cannot
be read without the first.  (1) The fidelity of the phantom: the distance
between the two boundaries is recovered from the label image alone, which is
all a thickness pipeline ever sees, and the tissue volumes are compared with
those of the supersampled grid.  (2) The accuracy of a thickness measure on
that label image, CAT-Surface's projection-based thickness or any thickness
map that is passed in.

The readout takes half a sample off the distance to the nearest sample, which
is right for a surface along the grid and too much for an oblique one.  On a
label written down analytically, two concentric spheres with linear ramps, it
reads 0.4 samples of its grid too little: 0.07 mm with the defaults.  In the
geometry bias of the default phantom (-0.018 mm) that and the accuracy of the
label (:mod:`t1sim.phantom.build`) nearly cancel.
"""

from __future__ import annotations

import json
import os
import warnings

import nibabel as nib
import numpy as np

from .. import bids
from .build import LABELS, distance_to, round_half_up


def _along(axis: int, *item) -> tuple:
    """Index of a volume: ``slice(*item)`` along one axis and all of the other two."""
    index = [slice(None)] * 3
    index[axis] = slice(*item)
    return tuple(index)


def _upsample(label: np.ndarray, ss: int) -> np.ndarray:
    """Trilinear interpolation of a volume on a grid that is ``ss`` times finer.

    The fine grid is centred as in :func:`t1sim.phantom.thickness_phantom`: with an odd
    ``ss`` one fine sample sits on every voxel centre.  The interpolation
    adds no geometry, it only lets a distance map resolve the boundaries
    better than the voxel size would allow.  The fine samples beyond the
    outermost voxel centres are 0, i.e. background; the phantom keeps a
    margin to the border, so nothing is lost there.

    Args:
        label: (X, Y, Z) volume.
        ss: Odd supersampling factor.

    Returns:
        (ss X, ss Y, ss Z) float32.
    """
    fine = np.asarray(label, dtype=np.float32)
    half = (ss - 1) // 2
    for axis in range(3):
        n = fine.shape[axis]
        shape = list(fine.shape)
        shape[axis] = n * ss
        out = np.zeros(shape, dtype=np.float32)
        out[_along(axis, half, None, ss)] = fine
        for step in range(1, ss):
            # the fine samples that lie step/ss of the way from a voxel to the next
            weight = np.float32(step / ss)
            out[_along(axis, half + step, half + step + ss * (n - 1), ss)] = (
                (1 - weight) * fine[_along(axis, 0, n - 1)] + weight * fine[_along(axis, 1, n)])
        fine = out
    return fine


def _sample_at_isolevel(fine: np.ndarray, level: float, values: np.ndarray) -> np.ndarray:
    """Read a map on an isosurface of a second map with sub-voxel accuracy.

    Each pair of neighbouring samples along the three axes whose values
    straddle the isolevel holds one crossing.  Its position between the two
    samples follows from linear interpolation, and ``values`` is interpolated
    there as well.

    A layer of voxels around the isosurface would not do: it has a thickness
    of its own, its centres sit a fraction of a sample inside the surface,
    and that fraction depends on the orientation of the surface, which
    biases what is read on it.

    Args:
        fine: (X, Y, Z) map whose isosurface says where to sample.
        level: The isolevel.
        values: (X, Y, Z) map to read.

    Returns:
        float64 vector with one entry per crossing.
    """
    above = fine >= level
    samples = []
    for axis in range(3):
        first, second = _along(axis, 0, -1), _along(axis, 1, None)
        crossing = above[first] != above[second]
        a = fine[first][crossing].astype(np.float64)
        b = fine[second][crossing].astype(np.float64)
        v1 = values[first][crossing].astype(np.float64)
        v2 = values[second][crossing].astype(np.float64)
        # the two values straddle the level, so they differ and the weight lies in [0, 1)
        samples.append(v1 + (level - a) / (b - a) * (v2 - v1))
    return np.concatenate(samples)


def _stats(values, thickness: float) -> dict:
    """Summary of measured thickness values against the known thickness.

    Args:
        values: Measured values in mm; those that are not finite are dropped.
        thickness: Known thickness in mm.

    Returns:
        ``n``, ``mean``, ``median``, ``sd``, ``bias`` (mean - thickness),
        ``rmse``, ``p5`` and ``p95``; NaN if nothing was measured.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    values = np.sort(values[np.isfinite(values)])
    n = values.size
    if n == 0:
        nan = float("nan")
        return {"n": 0, "mean": nan, "median": nan, "sd": nan, "bias": nan, "rmse": nan,
                "p5": nan, "p95": nan}

    def quantile(q):
        # the sample of that rank, as thickness_phantom_eval.m takes it
        return float(values[max(1, round_half_up(q * n)) - 1])

    mean = float(values.mean())
    return {
        "n": n,
        "mean": mean,
        "median": quantile(0.5),
        "sd": float(values.std(ddof=1)) if n > 1 else 0.0,
        "bias": mean - thickness,
        "rmse": float(np.sqrt(np.mean((values - thickness) ** 2))),
        "p5": quantile(0.05),
        "p95": quantile(0.95),
    }


def _each(value, n: int, what: str, shared: bool = False) -> list:
    """One entry of an argument per phantom."""
    if value is None:
        return [None] * n
    if isinstance(value, (list, tuple)) or (shared and np.ndim(value) > 0):
        if len(value) != n:
            raise ValueError(f"{what} has {len(value)} entries but {n} phantoms were given")
        return list(value)
    if n > 1 and not shared:
        raise ValueError(f"{what} has to be a sequence with one entry per phantom")
    return [value] * n


def _read_phantom(source, info, thickness, vx, name: str) -> dict:
    """The label image of one phantom with its voxel size and known thickness.

    An explicit ``thickness`` or ``vx`` wins over ``info``, which wins over
    the sidecar and the header of a file.
    """
    info = info or {}
    job = {"name": name, "thickness": thickness, "vx": vx, "volume_ref": info.get("volume_ref")}
    if job["thickness"] is None:
        job["thickness"] = info.get("thickness")
    if job["vx"] is None:
        job["vx"] = info.get("vx")

    if isinstance(source, (str, os.PathLike)):
        fname = os.fspath(source)
        image = nib.load(fname)
        job["name"] = os.path.basename(fname)
        job["label"] = np.squeeze(np.asarray(image.dataobj, dtype=np.float32))
        sizes = np.sqrt((image.affine[:3, :3] ** 2).sum(axis=0))
        if job["vx"] is None:
            job["vx"] = float(sizes.mean())
            if np.any(np.abs(sizes - job["vx"]) > 1e-6):
                warnings.warn("{} is not isotropic ({:g} {:g} {:g} mm), the mean is used".format(
                    job["name"], *sizes), stacklevel=3)
        if job["thickness"] is None and os.path.isfile(bids.sidecar_path(fname)):
            with open(bids.sidecar_path(fname), encoding="utf-8") as handle:
                job["thickness"] = json.load(handle).get("PhantomParameters", {}).get("Thickness")
    else:
        job["label"] = np.asarray(source, dtype=np.float32)

    if job["label"].ndim != 3:
        raise ValueError(f"{job['name']} must be a single 3-D volume, not {job['label'].shape}")
    if job["vx"] is None:
        raise ValueError("vx is required when the label image is passed directly")
    if job["thickness"] is None or not np.isfinite(job["thickness"]):
        raise ValueError(
            f"the thickness of {job['name']} is unknown: pass thickness or the info of "
            "thickness_phantom, or keep the JSON sidecar next to the label image")
    job["thickness"] = float(job["thickness"])
    job["vx"] = float(job["vx"])
    return job


def _pbt(label: np.ndarray, vx: float, options: dict | None):
    """CAT-Surface's projection-based thickness, or None if it is not installed."""
    try:
        import cat_surf
    except ImportError:
        warnings.warn("cat_surf was not found, the thickness measure is skipped", stacklevel=3)
        return None
    gmt, ppm = cat_surf.vol_thickness_pbt(
        np.ascontiguousarray(label, dtype=np.float32), voxelsize=[vx] * 3, **(options or {}))[:2]
    return np.asarray(gmt), np.asarray(ppm)


def evaluate_phantom(
    label,
    info=None,
    *,
    thickness=None,
    vx: float | None = None,
    supersample: int = 3,
    pbt: bool = True,
    pbt_options: dict | None = None,
    thickness_map=None,
    position_map=None,
    fig=None,
    verbose: bool = False,
):
    """Fidelity of a thickness phantom, and accuracy of a thickness measure on it.

    1. Fidelity of the phantom.  The label image is all a thickness pipeline
       ever sees, so the question is not whether the requested geometry is
       right but whether the label image still carries it at its voxel size.
       The label is supersampled by trilinear interpolation and thresholded
       at 2.5 and at 1.5, the two boundaries of a partial volume label.  The
       Euclidean distance from the WM surface is read on the GM/CSF surface
       at the crossings of the isolevel along the three axes
       (``geom["outer"]``).  This models nothing, so a deviation is an error
       of the phantom and not of a thickness method.

       The opposite direction (``geom["inner"]``) is not redundant.  The
       distance from the WM outwards is the thickness by construction, but
       the distance from the GM/CSF surface back to the WM is only the same
       while there is CSF on the other side of the sulcus.  Where a fold is
       narrower than twice the thickness the two banks of GM touch, the CSF
       is squeezed out, and this direction measures how far away the nearest
       remaining CSF is.  That is the situation in which a thickness measure
       overestimates, so the share of the WM surface that faces such a
       buried sulcus is reported (``geom["buried"]``).

       The tissue volumes of the label are compared with those of the
       supersampled grid the phantom was built on.  They test the partial
       volume label as a whole, including the voxels no boundary passes
       through.

    2. Accuracy of a thickness measure: CAT-Surface's projection-based
       thickness (``cat_surf.vol_thickness_pbt``), which takes exactly this
       kind of label image, or a thickness map that is passed in.  It is
       compared with the known thickness over all GM voxels and, where the
       percentage position is known, on the central surface.

    Args:
        label: The label image: an (X, Y, Z) array, the name of a ``_dseg``
            file of :func:`t1sim.phantom.write_phantom`, or a list of either for a series
            of phantoms.
        info: The ``info`` of :func:`t1sim.phantom.thickness_phantom` (a list for a
            series).  It supplies the thickness, the voxel size and the
            reference volumes.
        thickness: Known thickness in mm (a sequence for a series).  It wins
            over that of ``info``, which wins over the sidecar of a file.
        vx: Isotropic voxel size in mm.  It wins over that of ``info``, which
            wins over the header of a file.
        supersample: Factor of the geometric measurement.  The boundaries
            are recovered from a thresholded image, so that measurement is
            accurate to about half a sample of this grid; on an analytic
            sphere it reads 0.4 samples too little (see the module
            docstring).  An even factor is increased by one.
        pbt: Run ``cat_surf.vol_thickness_pbt`` if no ``thickness_map`` is
            given.  Skipped with a warning if cat_surf is not installed.
        pbt_options: Keyword arguments passed on to it; default: its own
            defaults.  One of them adds 0.25 mm to the thickness for the
            border shift of a real segmentation, which the phantom does not
            have: ``{"correct_thickness": 0.0}`` shows the measure itself.
        thickness_map: (X, Y, Z) thickness map in mm of any other measure on
            the grid of the label, 0 where it is undefined (a list for a
            series).
        position_map: Percentage position map that belongs to
            ``thickness_map``, 0.5 on the central surface (a list for a
            series).
        fig: Name of a QC figure (PNG) with a central slice of each phantom
            and the histograms of the thickness; needs matplotlib.
        verbose: Print the report.

    Returns:
        A dict, or a list of them if ``label`` is a list:

        - ``name``, ``thickness`` and ``vx`` of the phantom;
        - ``geom``: ``outer`` and ``inner``, the statistics of the two
          distances, and ``buried``, the share of the WM surface whose
          distance to the CSF exceeds the thickness by more than half a
          voxel;
        - ``volume``: tissue volumes in ml of the ``label`` and of the
          reference grid (``ref``, None without ``info``);
        - ``measure``: None, or the ``name`` of the measure and its
          statistics over all ``gm`` voxels and on the ``central`` surface
          (None without a position map).

        All statistics hold ``n``, ``mean``, ``median``, ``sd``, ``bias``
        (mean - thickness), ``rmse``, ``p5`` and ``p95``.
    """
    several = isinstance(label, (list, tuple))
    sources = list(label) if several else [label]
    n = len(sources)
    infos = _each(info, n, "info")
    known = _each(thickness, n, "thickness", shared=True)
    maps = _each(thickness_map, n, "thickness_map")
    positions = _each(position_map, n, "position_map")

    ss = max(1, round_half_up(supersample))
    if ss % 2 == 0:
        ss += 1
    if fig is not None:
        # a missing matplotlib should stop the evaluation before it starts, not after
        import matplotlib  # noqa: F401

    jobs, results = [], []
    for i, source in enumerate(sources):
        job = _read_phantom(source, infos[i], known[i], vx,
                            f"label image {i + 1}" if several else "label image")
        y, size, t = job["label"], job["vx"], job["thickness"]
        gmt, ppm, measured_by = maps[i], positions[i], "thickness map"
        if ppm is not None and gmt is None:
            raise ValueError("a position_map needs the thickness_map it belongs to")
        if any(given is not None and np.shape(given) != y.shape for given in (gmt, ppm)):
            raise ValueError(f"the thickness and position maps of {job['name']} must have "
                             f"the shape of the label image, {y.shape}")
        if verbose:
            print("\n{0}\n{1} (thickness {2:.2f} mm, {3:.2f} mm voxels)\n{0}".format(
                "=" * 80, job["name"], t, size))
            print(f"Recover the boundaries at {size / ss:.3f} mm and measure their distance.")

        # The distance map measures between sample centres.  Half a sample
        # less puts the surface on the face of the last object voxel instead
        # of on its centre, which is exact for a surface along the grid only.
        fine = _upsample(y, ss)
        face = 0.5 * size / ss
        outer = _sample_at_isolevel(fine, 1.5, distance_to(fine >= 2.5, size / ss)) - face
        inner = _sample_at_isolevel(fine, 2.5, distance_to(fine < 1.5, size / ss)) - face
        del fine
        buried = float(np.mean(inner > t + 0.5 * size)) if inner.size else float("nan")

        # The label mixes neighbouring tissues linearly, so the fraction of
        # a tissue is the triangular weight around its label
        volume = {}
        for tissue, value in LABELS.items():
            fraction = np.clip(1 - np.abs(y - value), 0, None)
            volume[tissue.lower()] = float(fraction.sum(dtype=np.float64)) * size ** 3 / 1000

        if gmt is None and pbt:
            if verbose:
                print("Run cat_surf.vol_thickness_pbt.")
            estimate = _pbt(y, size, pbt_options)
            if estimate is not None:
                gmt, ppm = estimate
                measured_by = "cat_surf.vol_thickness_pbt"
        measure = None
        if gmt is not None:
            gmt = np.asarray(gmt)
            measure = {"name": measured_by,
                       "gm": _stats(gmt[(gmt > 0) & (y > 1.5) & (y < 2.5)], t),
                       "central": None}
            if ppm is not None:
                ppm = np.asarray(ppm)
                # the central surface is where CAT samples the thickness for
                # the surface based analysis
                measure["central"] = _stats(gmt[(gmt > 0) & (ppm > 0.45) & (ppm < 0.55)], t)

        results.append({
            "name": job["name"],
            "thickness": t,
            "vx": size,
            "geom": {"outer": _stats(outer, t), "inner": _stats(inner, t), "buried": buried},
            "volume": {"label": volume, "ref": job["volume_ref"]},
            "measure": measure,
        })
        if verbose:
            print(_report(results[-1]))
        if fig is not None:
            # the samples are far too many to return them, they are only kept
            # for the histogram of the figure
            jobs.append({"label": y, "map": gmt, "outer": outer})

    if fig is not None:
        _figure(jobs, results, os.fspath(fig))
        if verbose:
            print(f"\nSave {os.fspath(fig)}")
    return results if several else results[0]


def _report(result: dict) -> str:
    """The result of one phantom as a table."""
    lines = ["", f"  Known thickness {result['thickness']:.3f} mm", "",
             "  {:<34} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8}".format(
                 "measure", "n", "mean", "sd", "bias", "rmse", "p5-p95"),
             "  " + "-" * 78]

    def row(name, s):
        lines.append("  {:<34} {:6d} {:8.3f} {:8.3f} {:+8.3f} {:8.3f} {:6.2f}-{:.2f}".format(
            name, s["n"], s["mean"], s["sd"], s["bias"], s["rmse"], s["p5"], s["p95"]))

    row("geometry: WM surf -> GM/CSF surf", result["geom"]["outer"])
    row("geometry: GM/CSF surf -> WM surf", result["geom"]["inner"])
    measure = result["measure"]
    if measure is not None:
        short = measure["name"].split(".")[-1]
        row(f"{short}, all GM", measure["gm"])
        if measure["central"] is not None:
            row(f"{short}, central surf", measure["central"])
    lines += ["", "  {:.1f}% of the WM surface faces a sulcus without CSF (buried sulcus).".format(
        100 * result["geom"]["buried"])]

    volume, ref = result["volume"]["label"], result["volume"]["ref"]
    tissues = ("csf", "gm", "wm")
    lines += ["", "  {:<10} {:>10} {:>10} {:>10}".format("volume/ml", "CSF", "GM", "WM"),
              "  {:<10} {:10.2f} {:10.2f} {:10.2f}".format("label", *(volume[k] for k in tissues))]
    if ref is not None:
        lines += ["  {:<10} {:10.2f} {:10.2f} {:10.2f}".format(
                      "reference", *(ref[k] for k in tissues)),
                  "  {:<10} {:9.2f}% {:9.2f}% {:9.2f}%".format(
                      "error", *(100 * (volume[k] / ref[k] - 1) for k in tissues))]
    return "\n".join(lines)


def _figure(jobs: list, results: list, fname: str) -> None:
    """QC figure: per phantom the label, the thickness map and the histograms.

    A central slice of the label image, of the thickness map where there is
    one, and the histogram of the measured thickness against the known one.
    Drawn on an Agg canvas of its own, so the backend of the caller's
    session is left alone.

    Args:
        jobs: Per phantom the ``label``, the thickness ``map`` (or None) and
            the ``outer`` distances.
        results: The results of :func:`evaluate_phantom`.
        fname: Name of the PNG to write.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    # Crop to the bounding box of the largest phantom, so the slices of a
    # series stay comparable and no space is spent on background
    slices = [job["label"][:, :, round_half_up(job["label"].shape[2] / 2) - 1] for job in jobs]
    boxes = []
    for image in slices:
        rows, cols = np.nonzero(image > 0)
        boxes.append((rows.min(), rows.max(), cols.min(), cols.max()) if rows.size
                     else (0, image.shape[0] - 1, 0, image.shape[1] - 1))
    if len({image.shape for image in slices}) == 1:
        boxes = [(min(b[0] for b in boxes), max(b[1] for b in boxes),
                  min(b[2] for b in boxes), max(b[3] for b in boxes))] * len(jobs)

    def crop(image, box):
        return np.rot90(image[max(0, box[0] - 2):box[1] + 3, max(0, box[2] - 2):box[3] + 3])

    n = len(jobs)
    figure = Figure(figsize=(10, 2.6 * n), dpi=110, facecolor="w")
    FigureCanvasAgg(figure)
    axes = figure.subplots(n, 3, squeeze=False)
    for job, result, image, box, (left, middle, right) in zip(jobs, results, slices, boxes, axes):
        t = result["thickness"]
        measure = result["measure"]

        left.imshow(crop(image, box), cmap="gray", vmin=0, vmax=3)
        left.set_title(f"label, known {t:.2f} mm", fontsize=9)
        left.set_axis_off()

        middle.set_axis_off()
        if job["map"] is None:
            middle.set_title("no thickness map", fontsize=9)
        else:
            # Only where the thickness was estimated, inside the GM band.
            # The background and the WM would otherwise dominate the colour
            # scale and hide the variation that matters.
            estimate = crop(job["map"][:, :, round_half_up(job["map"].shape[2] / 2) - 1], box)
            band = crop(image, box)
            shown = np.ma.masked_where(~((band > 1.25) & (band < 2.75) & (estimate > 0)), estimate)
            mappable = middle.imshow(shown, cmap="jet", vmin=t - 0.4, vmax=t + 0.4)
            figure.colorbar(mappable, ax=middle)
            middle.set_title(measure["name"], fontsize=9)

        edges = t + np.linspace(-0.8, 0.8, 80)
        centres = (edges[:-1] + edges[1:]) / 2
        right.plot(centres, np.histogram(job["outer"], edges)[0] / max(1, job["outer"].size),
                   "k", linewidth=1, label="geometry")
        if job["map"] is not None:
            values = job["map"][(job["map"] > 0) & (job["label"] > 1.5) & (job["label"] < 2.5)]
            right.plot(centres, np.histogram(values, edges)[0] / max(1, values.size),
                       "b", linewidth=1, label=measure["name"].split(".")[-1])
        right.axvline(t, color="r", linestyle="--", label="known")
        right.set_xlim(edges[0], edges[-1])
        right.set_xlabel("thickness (mm)")
        right.set_ylabel("fraction")
        right.legend(loc="upper left", fontsize=7, frameon=False)
        title = f"geometry bias {result['geom']['outer']['bias']:+.3f} mm"
        if measure is not None:
            title = "geometry {:+.3f}, measure {:+.3f} mm".format(
                result["geom"]["outer"]["bias"], measure["gm"]["bias"])
        right.set_title(title, fontsize=9)

    figure.tight_layout()
    figure.savefig(fname, dpi=110)
