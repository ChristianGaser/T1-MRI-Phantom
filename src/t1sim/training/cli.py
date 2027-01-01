"""The command line of the training: ``t1sim-train``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

from . import openneuro


def _exclusions(args) -> list:
    """The exclusions of t1sim and those of ``--exclude``."""
    return openneuro.read_exclusions([openneuro.EXCLUSIONS, *(args.exclude or [])])


def _rows(args) -> list:
    rows = openneuro.read_list(args.list, _exclusions(args))
    if args.limit:
        # evenly over the list, which is sorted by dataset
        rows = [rows[round(i * (len(rows) - 1) / max(args.limit - 1, 1))] for i in range(min(args.limit, len(rows)))]
    return rows


# -------------------------------------------------------------------- commands
def _list(args) -> int:
    rows = openneuro.select(args.candidates, _exclusions(args), atrophied=args.atrophied, per_dataset=args.per_dataset,
                            seed=args.seed)
    openneuro.write_list(rows, args.out)
    print(f"{args.out}: {len(rows)} scans of {len({r['ds'] for r in rows})} datasets, "
          f"{sum(int(r['bytes']) for r in rows) / 1e9:.1f} GB, {sum(r['split'] == 'val' for r in rows)} held out")
    return 0


def _overlap(args) -> int:
    rows = openneuro.read_list(args.list, _exclusions(args))
    found = openneuro.overlap(rows, args.folder, args.scans)
    for item in found:
        print(f"{item['why']:13s} {item['file']}  =  {item['t1']}")
    entries = sorted({item["exclude"].split("/")[0] if args.datasets else item["exclude"]
                      for item in found if args.datasets or item["why"] != "same dataset"})
    print(f"{len(found)} files of {args.folder} are in the training list or in one of its datasets")
    if args.write and entries:
        path = Path(args.write)
        there = openneuro.read_exclusions(path) if path.exists() else []
        new = [entry for entry in entries if entry not in there]
        with open(path, "a") as handle:
            handle.writelines(f"{entry}\n" for entry in new)
        print(f"{len(new)} entries added to {path}")
    return 0


def _download(args) -> int:
    done = openneuro.download(_rows(args), args.scans, args.jobs, _exclusions(args))
    print(f"{done['downloaded']} scans downloaded, {done['present']} were there, {len(done['failed'])} failed")
    return 1 if done["failed"] else 0


def _bank(args) -> int:
    from . import bank

    if args.files:
        jobs = [(Path(file), Path(file).name.split(".")[0], {"split": "train"}) for file in args.files]
        names = [name for _, name, _ in jobs]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:                                       # the second would count as made already
            raise ValueError(f"the bank keeps a scan by its name, and several are called {', '.join(twice)}: rename them")
    else:
        rows = _rows(args)
        jobs = [(openneuro.local_path(row, args.scans), row["filename"],
                 {key: row[key] for key in ("ds", "subject", "age", "sex", "split")}) for row in rows]
        missing = [job for job in jobs if not job[0].is_file()]
        if missing:
            print(f"{len(missing)} scans are not in {args.scans} yet, e.g. {missing[0][0].name}: t1sim-train download")
        jobs = [job for job in jobs if job[0].is_file()]
    part, parts = args.part
    jobs, failed = jobs[part - 1::parts], 0
    for i, (scan, name, about) in enumerate(jobs, 1):
        if all(bank.path_of(args.bank, name, kind).is_file() for kind in bank.KINDS):
            continue
        began = time.time()
        try:
            meta = bank.build(scan, args.bank, name, about, _exclusions(args))
        except Exception as error:                      # one scan that cannot be segmented does not end the run
            failed += 1
            print(f"[{i}/{len(jobs)}] {name}: {type(error).__name__}: {error}", flush=True)
            continue
        note = f"left out of the training: {', '.join(meta['problems'])}" if meta["problems"] else "good"
        print(f"[{i}/{len(jobs)}] {name}: {time.time() - began:.0f} s, {note}", flush=True)
    return 1 if failed else 0


def _settings(args):
    from .train import Settings

    given = json.loads(Path(args.settings).read_text()) if args.settings else {}
    names = {f.name for f in dataclasses.fields(Settings)}
    unknown = set(given) - names
    if unknown:
        raise ValueError(f"{args.settings}: unknown settings {', '.join(sorted(unknown))}")
    given.update({name: value for name, value in vars(args).items() if name in names and value is not None})
    return Settings(**given)


def _train(args) -> int:
    from . import train

    try:
        train.run(_settings(args), args.run, report=lambda line: print(line, flush=True))
    except KeyboardInterrupt:
        print(f"stopped; the same command continues from the last checkpoint in {args.run}")
        return 130
    return 0


def _preview(args) -> int:
    from .preview import preview

    print(preview(_settings(args), args.out, args.count))
    return 0


def _benchmark(args) -> int:
    from .preview import benchmark

    precisions = ("half", "single") if args.precision == "both" else (args.precision,)
    beams = sorted(set(args.beam))              # the search comes last: it can take longer than everything else
    try:
        for beam in beams:
            for precision in precisions:
                benchmark(args.task, args.repeats, args.device, args.size, precision, beam, check=beam == beams[0])
    except KeyboardInterrupt:
        print("stopped; the kernels that were searched already are kept for the next time")
        return 130
    return 0


def _evaluate(args) -> int:
    from .preview import compare

    compare(_settings(args), args.networks, args.split)
    return 0


def _export(args) -> int:
    from .export import export

    for path in export(args.runs, args.out):
        print(path)
    print(f"T1Prep takes them with T1PREP_MODEL_DIR={Path(args.out).resolve()} once the folder holds all 21")
    return 0


# ------------------------------------------------------------------- arguments
def _part(text: str) -> tuple:
    try:
        part, parts = (int(n) for n in text.split("/"))
    except ValueError:
        part, parts = 0, 0
    if not 1 <= part <= parts:
        raise argparse.ArgumentTypeError(f"{text!r} is not a part like 1/3")
    return part, parts


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="t1sim-train", description="Train the networks of T1Prep (deepbet and "
                                     "deepmriprep) on images simulated from anatomies.  See docs/training.md.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, function, text):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(function=function)
        return sub

    def scans(sub, limit=True):
        sub.add_argument("--list", help="training list (default: that of t1sim)")
        sub.add_argument("--exclude", action="append", metavar="FILE", help="more scans never to train on; repeatable")
        if limit:
            sub.add_argument("--limit", type=int, default=0, help="only this many scans, evenly from the list")

    def settings(sub, bank_needed=True):
        sub.add_argument("--task", required=True, help="box, brain, coarse_half, coarse or patches")
        sub.add_argument("--bank", required=bank_needed, help="folder of the anatomies")
        sub.add_argument("--settings", metavar="JSON", help="settings of the run, the augmentations under 'config'")
        for name, kind, text in (
                ("steps", int, "updates of the run; patches: volumes"), ("batch", int, "samples per update"),
                ("lr", float, "largest learning rate"), ("init", str, "run or network file to start from"),
                ("coarse", str, "patches: run of the coarse network, or its file"),
                ("per-volume", int, "patches: patches of one volume"),
                ("seed", int, "seed of the run"), ("workers", int, "processes that make samples"),
                ("validate", int, "steps between validations"), ("save", int, "steps between checkpoints"),
                ("cases", int, "anatomies per validation group"),
                ("device", str, "device of tinygrad, e.g. METAL or CPU (default: the GPU)"),
                ("precision", str, "half or single"), ("beam", int, "width of the search for faster kernels")):
            sub.add_argument(f"--{name}", type=kind, help=text)
        sub.add_argument("--specialise", action="store_const", const=True, help="patches: 18 networks, one per place")

    sub = command("list", _list, "Draw another training list from the measured candidates.")
    sub.add_argument("--candidates", nargs="+", metavar="CSV", help="tables of candidates (default: that of t1sim)")
    sub.add_argument("--out", required=True)
    sub.add_argument("--exclude", action="append", metavar="FILE")
    sub.add_argument("--atrophied", type=int, default=openneuro.ATROPHIED, help="scans chosen for their atrophy")
    sub.add_argument("--per-dataset", type=int, default=16)
    sub.add_argument("--seed", type=int, default=1)

    sub = command("overlap", _overlap, "Find what a folder of validation data shares with the training list.")
    sub.add_argument("folder")
    scans(sub, limit=False)
    sub.add_argument("--scans", help="folder of the downloaded scans: also find unpacked or repacked copies")
    sub.add_argument("--datasets", action="store_true", help="exclude whole datasets and not only subjects")
    sub.add_argument("--write", metavar="FILE", help="add what was found to this exclusion file")

    sub = command("download", _download, "Download the scans of the training list from OpenNeuro.")
    scans(sub)
    sub.add_argument("--scans", required=True, help="folder for the scans")
    sub.add_argument("--jobs", type=int, default=4)

    sub = command("bank", _bank, "Make the anatomies of the scans; what is there is kept.")
    sub.add_argument("files", nargs="*", help="scans of your own instead of those of the list")
    scans(sub)
    sub.add_argument("--scans", default="openneuro", help="folder of the downloaded scans")
    sub.add_argument("--bank", required=True, help="folder for the anatomies")
    sub.add_argument("--part", type=_part, default=(1, 1), metavar="I/N", help="part I of N, for several at a time")

    sub = command("preview", _preview, "Write a picture of training samples.")
    settings(sub)
    sub.add_argument("--out", required=True, help="PNG file")
    sub.add_argument("--count", type=int, default=8)

    sub = command("benchmark", _benchmark, "Time a training step on the GPU, and check it against the CPU.")
    sub.add_argument("--task", default="coarse")
    sub.add_argument("--repeats", type=int, default=5)
    sub.add_argument("--device", help="device of tinygrad (default: the GPU)")
    sub.add_argument("--size", type=int, default=0, help="edge of a cube instead of the input of the network")
    sub.add_argument("--precision", choices=("half", "single", "both"), default="half")
    sub.add_argument("--beam", type=int, nargs="+", default=[0], help="search for faster kernels, can take hours: 0 2")

    sub = command("train", _train, "Train a network, or continue a run.")
    settings(sub)
    sub.add_argument("--run", required=True, help="folder of the run")

    sub = command("evaluate", _evaluate, "The errors of finished networks on the anatomies of a bank.")
    settings(sub)
    sub.add_argument("networks", nargs="+", help="network files or folders of T1Prep, or runs")
    sub.add_argument("--split", default="val")

    sub = command("export", _export, "Write trained networks as files of T1Prep.")
    sub.add_argument("runs", nargs="+", help="folders of runs, or checkpoints")
    sub.add_argument("--out", required=True)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.function(args)
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(f"t1sim-train: {error}", file=sys.stderr)
        return 1
    except MemoryError as error:
        print(f"t1sim-train: the memory is not enough: {error}\ndocs/training.md says what every task needs; fewer "
              "--workers and --precision half leave more for the GPU.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
