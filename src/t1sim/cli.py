"""The command line of the simulation: ``t1sim``."""

from __future__ import annotations

import argparse
import sys

from . import __version__, simulate


def _bias_type_argument(values: list):
    """``--bias-type``: strength and seed of a simulated field, or the name or file of a stored one."""
    try:
        strength = float(values[0])
    except ValueError:
        if len(values) > 1:
            raise SystemExit("t1sim: --bias-type takes a strength and a seed, or one name or file") from None
        return values[0]
    if len(values) > 2:
        raise SystemExit("t1sim: --bias-type takes a strength and a seed, or one name or file")
    seed = values[1] if len(values) > 1 else "0"
    return strength, None if seed == "scan" else int(seed)


def main(argv=None) -> int:
    """Command line: ``t1sim scan.nii.gz [options]``."""
    parser = argparse.ArgumentParser(
        prog="t1sim", description="Simulate T1-weighted images with an exact ground truth from a real scan.")
    parser.add_argument("scans", nargs="+", help="T1w scan(s), NIfTI")
    parser.add_argument("--version", action="version", version=f"t1sim {__version__}")
    out = parser.add_argument_group("output")
    out.add_argument("--out-dir", help="folder of the outputs (default: derivatives/t1sim-<version>)")
    out.add_argument("--no-derivatives", action="store_true", help="write next to the scan")
    out.add_argument("--grid", choices=simulate.GRIDS, default="scan",
                     help="output grid: that of the scan (default); the 0.5 mm grid of the anatomy; the 0.5 mm "
                          "working grid in template space; or the 336x384x336 part of it deepmriprep trains on")
    out.add_argument("--save-bias", action="store_true", help="also write the bias field")
    anat = parser.add_argument_group("anatomy")
    anat.add_argument("--space", choices=("scan", "template"), default="scan",
                      help="where the anatomy is made and its millimetres are measured: on the scan at 0.5 mm "
                           "(default), or on the 0.5 mm grid in template space")
    anat.add_argument("--thickness", type=float, nargs="+", default=[0],
                      help="cortical thickness in mm of the --space: one value, or three (occipital, rest, frontal)")
    anat.add_argument("--atrophy", nargs=3, action="append", metavar=("ATLAS", "REGION", "CHANGE"),
                      help="atrophy of a region, e.g. Hammers 28 -0.1; can be given several times")
    anat.add_argument("--atrophy-mode", choices=("thinning", "volume"), default="thinning")
    anat.add_argument("--no-clean", action="store_true", help="keep vessels and dura in the ground truth")
    anat.add_argument("--lesions", choices=simulate.LESIONS, default="keep",
                      help="white matter hyperintensities of the scan: keep them (default), call them white matter "
                           "in the ground truth (label), or make them white matter in the image as well (fill)")
    acq = parser.add_argument_group("acquisition; several values of --snr or --seed give several images of one ground truth")
    acq.add_argument("--snr", type=float, nargs="+", default=[40.0], help="SNR in white matter, Rician noise (40)")
    acq.add_argument("--noise-percent", type=float, default=0.0, help="Gaussian noise in %% of WM, with --snr 0")
    acq.add_argument("--bias", type=float, default=30.0, help="bias field amplitude in %% (30; 0 for none)")
    acq.add_argument("--bias-type", nargs="+", default=["2", "0"],
                     help="strength and seed of a simulated field (2 0; 'scan' as seed gives every "
                          "scan its own field), or A, B, C or the file of a field in template space")
    acq.add_argument("--contrast", type=float, default=1.0, help="exponent of the contrast change (1)")
    acq.add_argument("--resolution", type=float, nargs="+", help="voxel size of the acquisition in mm")
    acq.add_argument("--upsample", action="store_true",
                     help="bring the acquired image back onto the grid (for training data)")
    acq.add_argument("--motion", type=float, default=0, help="severity of the movement artefacts (0)")
    acq.add_argument("--ringing", type=float, default=0, help="strength of the ringing (0)")
    acq.add_argument("--seed", type=int, nargs="+", default=[None],
                     help="seed of noise and movement (default: every output file its own)")
    parser.add_argument("--verbose", action="store_true")
    if argv is None and len(sys.argv) == 1:
        parser.print_usage(sys.stderr)
        return 1
    args = parser.parse_args(argv)

    resolution = None if not args.resolution else (args.resolution[0] if len(args.resolution) == 1
                                                   else tuple(args.resolution))
    thickness = args.thickness[0] if len(args.thickness) == 1 else tuple(args.thickness)
    try:                                                # all of it before the minutes the front end takes
        acquisition = dict(noise_percent=args.noise_percent, bias_percent=args.bias,
                           bias_type=_bias_type_argument(args.bias_type), contrast=args.contrast,
                           resolution=resolution, upsample=args.upsample, motion=args.motion,
                           ringing=args.ringing, grid=args.grid)
        simulate.check_acquisition(min(args.snr), **acquisition)
        atrophy = [{"atlas": a, "regions": [int(r)], "change": float(c), "mode": args.atrophy_mode}
                   for a, r, c in (args.atrophy or [])]
        simulate.anatomy_options(thickness, atrophy, not args.no_clean, args.lesions)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    failed = 0
    for scan in args.scans:
        try:
            truth = simulate.ground_truth(scan, thickness=thickness, atrophy=atrophy, clean=not args.no_clean,
                                          verbose=args.verbose, space=args.space, lesions=args.lesions)
            for snr in args.snr:
                for seed in args.seed:
                    result = simulate.simulate(scan, out_dir=args.out_dir, derivatives=not args.no_derivatives,
                                               truth=truth, save_bias=args.save_bias, verbose=args.verbose,
                                               snr=snr, seed=seed, **acquisition)
                    print(result["files"]["T1w"])
        except Exception as error:                      # one scan that fails does not end the run
            failed += 1
            print(f"t1sim: {scan}: {type(error).__name__}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
