"""The scans the training anatomies are made from: a list of OpenNeuro files.

``openneuro_train.csv`` next to this file names them, with their size and the
MD5 sum OpenNeuro's bucket reports, so a download can be checked and a scan
is recognised under any other name.  The list was drawn by :func:`select`
from the tables of deepmriprep-train (https://github.com/wwu-mmll/deepmriprep-train,
MIT License), without the files that OpenNeuro no longer has.

**Keeping validation data out.**  A network that has seen an anatomy is no
longer tested by it, and no augmentation changes that (``docs/training.md``).
Three things keep the two apart:

- :func:`read_exclusions`: a text file of datasets, subjects or names that
  are never trained on.  The download and the bank both refuse them.
- :func:`overlap`: compares a folder of validation data with the list, by
  checksum and by name, and says what to exclude.
- The split of the list is by dataset, so the held-out scans come from other
  scanners and not only from other subjects.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import math
import os
import random
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

#: The list that comes with t1sim.
TRAINING_LIST = Path(__file__).with_name("openneuro_train.csv")
#: The exclusions that come with t1sim.
EXCLUSIONS = Path(__file__).with_name("exclude.txt")
#: Where OpenNeuro keeps its files, public and without an account.
BUCKET = "https://s3.amazonaws.com/openneuro.org/"

COLUMNS = ("filename", "ds", "subject", "t1", "age", "sex", "volume", "field", "vendor", "bytes", "md5", "split")

#: Scans per age group of the list (lower limit in years -> number).  The
#: tables hold mostly people in their twenties; the shape of the brain differs
#: more with age than with anything else the list could be balanced for.
AGE_QUOTAS = {5: 60, 13: 60, 20: 120, 30: 80, 45: 80, 60: 100}


# ------------------------------------------------------------------ exclusions
def read_exclusions(path=None) -> list:
    """The entries of an exclusion file: one per line, ``#`` starts a comment.

    Args:
        path: The file; default: the one of t1sim.  Several files as a list.
    """
    paths = [EXCLUSIONS] if path is None else [path] if isinstance(path, (str, os.PathLike)) else list(path)
    entries = []
    for file in paths:
        for line in Path(file).read_text().splitlines():
            line = line.split("#", 1)[0].strip().strip("/")
            if line:
                entries.append(line)
    return entries


def excluded_by(path, entries) -> str | None:
    """The entry that excludes a scan, or None.

    ``ds000030`` excludes a dataset, ``ds000030/sub-10159`` a subject with
    all its sessions.  Any other entry excludes every file with that word in
    its path: ``HR075`` matches ``HR075_MPRAGE.nii`` and not ``HR0751.nii``.
    """
    parts = Path(str(path)).as_posix()
    # deepmriprep's flat names: 0030_sub-10159 for ds000030/sub-10159
    flat = re.search(r"(?:^|/)(\d{4})_(sub-[A-Za-z0-9]+)", parts)
    names = [parts] + ([f"ds00{flat.group(1)}/{flat.group(2)}"] if flat else [])
    for entry in entries:
        # a whole name between two borders, so that sub-1 is not sub-10
        pattern = rf"(?<![A-Za-z0-9]){re.escape(entry)}(?![A-Za-z0-9])"
        if any(re.search(pattern, name) for name in names):
            return entry
    return None


# ------------------------------------------------------------------------ list
def read_list(path=None, exclude=None) -> list:
    """The rows of a training list, without the excluded scans.

    Args:
        path: The list; default: :data:`TRAINING_LIST`.
        exclude: Entries of :func:`read_exclusions`; None takes the
            exclusions of t1sim.
    """
    exclude = read_exclusions() if exclude is None else exclude
    with open(path or TRAINING_LIST, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if excluded_by(row["t1"], exclude) is None]


def write_list(rows: list, path) -> None:
    """Write a training list."""
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _number(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def head(path: str, tries: int = 4) -> tuple:
    """Size in bytes and MD5 of a file of the bucket, or ``(None, None)`` if it is gone.

    The ETag of the bucket is the MD5 of the file unless it was uploaded in
    parts, which its name then shows; no scan of the list was.
    """
    url = BUCKET + urllib.parse.quote(path)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as reply:
                etag = reply.headers["ETag"].strip('"')
                return int(reply.headers["Content-Length"]), etag if "-" not in etag else ""
        except urllib.error.HTTPError as error:
            if error.code in (403, 404):
                return None, None
            failure = error
        except (urllib.error.URLError, OSError) as error:
            failure = error
        time.sleep(1 + attempt)
    raise RuntimeError(f"{url}: {failure}")


def select(tables, exclude=None, quotas: dict = None, per_dataset: int = 12, held_out: float = 0.1,
           seed: int = 1, heads: dict = None) -> list:
    """Draw a training list from the tables of deepmriprep-train.

    Voxels of at most 1.05 mm3, an image quality rating of at least 75 where
    the table has one, a known age from 5 years on, one scan per subject.
    Every age group takes its scans from all of its datasets in turn, so that
    no scanner dominates, and from both sexes in turn.

    Args:
        tables: ``openneuro_total.csv``, ``openneuro_kids.csv`` or others
            with their columns.
        exclude: Entries of :func:`read_exclusions`.
        quotas: Scans per age group (:data:`AGE_QUOTAS`).
        per_dataset: Most scans of one dataset over all age groups.
        held_out: Share of the scans whose datasets are held out for the
            validation during the training.
        seed: Seed of the draw.
        heads: ``{path: (bytes, md5)}`` that is known already; the other
            files are asked for.

    Returns:
        The rows of the list, sorted by path.
    """
    exclude = read_exclusions() if exclude is None else exclude
    quotas = dict(sorted((quotas or AGE_QUOTAS).items()))
    pool = {}
    for table in tables:
        with open(table, newline="") as handle:
            for row in csv.DictReader(handle):
                age, volume = _number(row["age"]), _number(row["volume"])
                rating = _number(row.get("Weighted average (IQR)"))
                subject = re.search(r"sub-[A-Za-z0-9]+", row["t1"])
                if (subject is None or not age >= min(quotas) or not volume <= 1.05 or rating < 75
                        or excluded_by(row["t1"], exclude)):
                    continue
                key = (row["ds"], subject.group())
                if key not in pool or row["t1"] < pool[key]["t1"]:
                    pool[key] = {**row, "subject": subject.group(), "age": age, "volume": round(volume, 4),
                                 "filename": f"{row['ds']}_{subject.group()}"}
    rng = random.Random(seed)
    groups = defaultdict(lambda: defaultdict(list))
    limits = sorted(quotas, reverse=True)
    for row in sorted(pool.values(), key=lambda r: r["t1"]):
        groups[next(low for low in limits if row["age"] >= low)][row["ds"]].append(row)

    known, taken, chosen = dict(heads or {}), Counter(), []
    # the rarest ages choose first
    for low in sorted(quotas, key=lambda g: sum(map(len, groups[g].values())) / quotas[g]):
        waiting = {}
        for ds, rows in groups[low].items():
            rng.shuffle(rows)
            by_sex = [[r for r in rows if r["sex"] == s] for s in ("f", "m")]
            rng.shuffle(by_sex)                          # most datasets give one or two scans: not always women first
            by_sex.append([r for r in rows if r["sex"] not in ("f", "m")])
            waiting[ds] = [r for turn in range(len(rows)) for sex in by_sex for r in sex[turn:turn + 1]]
        found = 0
        while found < quotas[low] and any(waiting.values()):
            for ds in rng.sample(sorted(waiting), len(waiting)):
                while waiting[ds] and taken[ds] < per_dataset and found < quotas[low]:
                    row = waiting[ds].pop(0)
                    if row["t1"] not in known:
                        known[row["t1"]] = head(row["t1"])
                    size, md5 = known[row["t1"]]
                    if size is not None:
                        chosen.append({**row, "bytes": size, "md5": md5})
                        taken[ds] += 1
                        found += 1
                        break
                if taken[ds] >= per_dataset:
                    waiting[ds] = []

    target, val, count = held_out * len(chosen), set(), 0
    for ds in rng.sample(sorted(taken), len(taken)):
        if count < target and taken[ds] <= target / 3:
            val.add(ds)
            count += taken[ds]
    for row in chosen:
        row["split"] = "val" if row["ds"] in val else "train"
    return sorted(chosen, key=lambda r: r["t1"])


# -------------------------------------------------------------------- download
def _md5(path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(row: dict, folder) -> Path:
    """Where the scan of a row of the list is kept: the tree of OpenNeuro below *folder*."""
    return Path(folder) / row["t1"]


def download(rows: list, folder, jobs: int = 4, exclude=None, report=print) -> dict:
    """Get the scans of a list.

    A file that is there with the size and MD5 of the list is kept.  One that
    arrives with others is not: OpenNeuro replaced it, and what the list says
    about it may no longer hold.

    Args:
        rows: Rows of :func:`read_list`.
        folder: Where they go, in the tree of OpenNeuro.
        jobs: Downloads at a time.
        exclude: Entries that are refused, whatever the list says.
        report: Called with a line of text for every file that failed.

    Returns:
        ``{"downloaded": n, "present": n, "failed": [paths]}``.
    """
    exclude = read_exclusions() if exclude is None else exclude
    refused = [row["t1"] for row in rows if excluded_by(row["t1"], exclude)]
    if refused:
        raise ValueError(f"{len(refused)} scans of the list are excluded from training, e.g. {refused[0]}")

    def one(row):
        target = local_path(row, folder)
        if target.is_file() and target.stat().st_size == int(row["bytes"]) and _md5(target) == row["md5"]:
            return "present"
        target.parent.mkdir(parents=True, exist_ok=True)
        failure = None
        for attempt in range(4):
            handle, partial = tempfile.mkstemp(dir=target.parent, suffix=".part")
            try:
                with os.fdopen(handle, "wb") as out, urllib.request.urlopen(
                        BUCKET + urllib.parse.quote(row["t1"]), timeout=60) as reply:
                    for block in iter(lambda: reply.read(1 << 20), b""):
                        out.write(block)
                if _md5(partial) != row["md5"]:
                    failure = "its MD5 is not that of the list"
                else:
                    os.replace(partial, target)
                    return "downloaded"
            except (urllib.error.URLError, OSError) as error:
                failure = error
                if isinstance(error, urllib.error.HTTPError) and error.code in (403, 404):
                    break
            finally:
                if os.path.exists(partial):
                    os.unlink(partial)
            time.sleep(1 + attempt)
        report(f"{row['t1']}: {failure}")
        return "failed"

    with ThreadPoolExecutor(jobs) as pool:
        states = list(pool.map(one, rows))
    return {"downloaded": states.count("downloaded"), "present": states.count("present"),
            "failed": [row["t1"] for row, state in zip(rows, states) if state == "failed"]}


# --------------------------------------------------------------------- overlap
def _payload_md5(path) -> str:
    """MD5 of a NIfTI file without its compression."""
    digest = hashlib.md5()
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def overlap(rows: list, folder, scans=None) -> list:
    """Compare a folder of validation data with a training list.

    Args:
        rows: The training list.
        folder: The validation data, any tree of NIfTI files.
        scans: The folder of the downloaded training scans.  With it the
            files are also compared without their compression, which finds a
            scan that was unpacked or packed again.

    Returns:
        One dict per file of *folder* that is found, or whose dataset is:
        ``file``, ``t1`` (the scan of the list, or its dataset), ``why``
        (``"same file"``, ``"same image"``, ``"same subject"`` or ``"same
        dataset"``) and ``exclude``, the entry for the exclusion file.  A
        subject that was scanned for two datasets under two names is not
        found: no name and no checksum shows that.
    """
    by_md5 = {row["md5"]: row for row in rows if row["md5"]}
    by_subject = {(row["ds"], row["subject"]): row for row in rows}
    datasets = {row["ds"] for row in rows}
    by_payload = {}
    if scans is not None:
        present = [row for row in rows if local_path(row, scans).is_file()]
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            sums = pool.map(lambda row: _payload_md5(local_path(row, scans)), present)
            by_payload = dict(zip(sums, present))
    found = []
    for path in sorted(p for p in Path(folder).rglob("*") if p.name.endswith((".nii", ".nii.gz"))):
        name = path.relative_to(folder).as_posix()
        whole = path.resolve().as_posix()                    # the folder itself may be named after the dataset
        ds = re.search(r"ds\d{6}", name) or re.search(r"ds\d{6}", whole)
        ds = ds.group() if ds else None
        flat = re.search(r"(?:^|/)(\d{4})_sub-", name)
        ds = f"ds00{flat.group(1)}" if ds is None and flat else ds
        subject = re.search(r"sub-[A-Za-z0-9]+", name)
        row, why = by_md5.get(_md5(path)), "same file"
        if row is None and by_payload:
            row, why = by_payload.get(_payload_md5(path)), "same image"
        if row is None and ds and subject:
            row, why = by_subject.get((ds, subject.group())), "same subject"
        if row is not None:
            found.append({"file": name, "t1": row["t1"], "why": why, "exclude": f"{row['ds']}/{row['subject']}"})
        elif ds in datasets:
            found.append({"file": name, "t1": ds, "why": "same dataset", "exclude": ds})
    return found
