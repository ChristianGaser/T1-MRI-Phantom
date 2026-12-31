"""The training list: what is on it, what is kept off it, and how the scans arrive."""

import collections
import csv
import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from t1sim.training import openneuro


def row(ds, subject, content=b"", split="train"):
    return {"filename": f"{ds}_{subject}", "ds": ds, "subject": subject, "t1": f"{ds}/{subject}/anat/{subject}_T1w.nii.gz",
            "age": "30", "sex": "f", "volume": "1", "field": "3.0", "vendor": "siemens", "bytes": str(len(content)),
            "md5": hashlib.md5(content).hexdigest(), "split": split}


class Exclusions(unittest.TestCase):
    def test_entries(self):
        cases = [("ds000030/sub-10159/anat/x.nii.gz", "ds000030/sub-10159", True),
                 ("/data/ds000030/sub-10159/ses-1/x.nii.gz", "ds000030/sub-10159", True),
                 ("ds000030/sub-101590/anat/x.nii.gz", "ds000030/sub-10159", False),
                 ("ds000030/sub-10159/anat/x.nii.gz", "ds000030", True), ("ds0000301/sub-1/x.nii", "ds000030", False),
                 ("t1/0030_sub-10159.nii.gz", "ds000030/sub-10159", True), ("t1/0030_sub-10159.nii.gz", "ds000031", False),
                 ("scans/HR075_MPRAGE.nii", "HR075", True), ("scans/HR0751_MPRAGE.nii", "HR075", False)]
        for path, entry, expected in cases:
            with self.subTest(path=path, entry=entry):
                self.assertEqual(openneuro.excluded_by(path, [entry]) == entry, expected)

    def test_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mine.txt"
            path.write_text("# a comment\nds000001/  # all of it\n\nds000002/sub-01\n")
            self.assertEqual(openneuro.read_exclusions(path), ["ds000001", "ds000002/sub-01"])
        self.assertIn("HR075", openneuro.read_exclusions())

    def test_the_bank_refuses(self):
        from t1sim.training import bank

        with self.assertRaisesRegex(ValueError, "excluded from training"):
            bank.build("somewhere/HR075_MPRAGE.nii", "nowhere")


class TrainingList(unittest.TestCase):
    def test_the_list_of_t1sim(self):
        rows = openneuro.read_list()
        self.assertGreater(len(rows), 400)
        self.assertEqual(len({r["md5"] for r in rows}), len(rows))
        self.assertEqual(len({(r["ds"], r["subject"]) for r in rows}), len(rows))
        splits = collections.defaultdict(set)
        for r in rows:
            splits[r["ds"]].add(r["split"])
            self.assertTrue(r["t1"].startswith(f"{r['ds']}/{r['subject']}/"))
            self.assertLessEqual(float(r["volume"]), 1.05)
        self.assertTrue(all(len(s) == 1 for s in splits.values()), "a dataset is on both sides")
        self.assertEqual(set().union(*splits.values()), {"train", "val"})

    def test_select(self):
        columns = ["filename", "ds", "t1", "age", "sex", "volume", "field", "vendor", "Weighted average (IQR)"]
        table = [dict(zip(columns, (f"{d}_{i}", f"ds00{d:04d}", f"ds00{d:04d}/sub-{i:02d}/anat/sub-{i:02d}_T1w.nii.gz",
                                    20 + 5 * (i % 10), "fm"[i % 2], 1.0, 3.0, "siemens", 60 if i == 0 else 85)))
                 for d in range(8) for i in range(12)]
        table.append({**table[1], "t1": table[1]["t1"].replace("anat/", "ses-2/anat/")})        # a second session
        heads = {r["t1"]: (None, None) if "sub-05" in r["t1"] else (10, r["t1"]) for r in table}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.csv"
            with open(path, "w", newline="") as handle:
                writer = csv.DictWriter(handle, columns)
                writer.writeheader()
                writer.writerows(table)
            rows = openneuro.select([path], ["ds000003", "ds000002/sub-03"], {20: 12, 30: 12, 45: 12}, per_dataset=6,
                                    heads=heads)
        self.assertEqual(len({(r["ds"], r["subject"]) for r in rows}), len(rows))
        names = {f"{r['ds']}/{r['subject']}" for r in rows}
        self.assertFalse({n for n in names if n.startswith("ds000003") or n == "ds000002/sub-03"})       # excluded
        self.assertFalse({n for n in names if n.endswith(("sub-00", "sub-05"))})             # too poor, and gone
        self.assertLessEqual(max(collections.Counter(r["ds"] for r in rows).values()), 6)
        sexes = collections.Counter(r["sex"] for r in rows)
        self.assertLess(abs(sexes["f"] - sexes["m"]), 0.4 * len(rows))


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.contents = {s: gzip.compress(f"scan of {s}".encode(), mtime=0) for s in ("sub-01", "sub-02", "sub-03")}
        self.rows = [row("ds000009", s, c) for s, c in self.contents.items()]
        for r in self.rows:
            path = self.root / "bucket" / r["t1"]
            path.parent.mkdir(parents=True)
            path.write_bytes(self.contents[r["subject"]])
        patched = mock.patch.object(openneuro, "BUCKET", (self.root / "bucket").as_uri() + "/")
        patched.start()
        self.addCleanup(patched.stop)
        sleep = mock.patch.object(openneuro.time, "sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def test_download(self):
        scans, lines = self.root / "scans", []
        done = openneuro.download(self.rows, scans, exclude=[], report=lines.append)
        self.assertEqual((done["downloaded"], done["present"], done["failed"]), (3, 0, []))
        openneuro.local_path(self.rows[0], scans).write_bytes(b"cut off")
        (self.root / "bucket" / self.rows[1]["t1"]).write_bytes(b"replaced since")
        openneuro.local_path(self.rows[1], scans).unlink()
        done = openneuro.download(self.rows, scans, exclude=[], report=lines.append)
        self.assertEqual((done["downloaded"], done["present"], done["failed"]), (1, 1, [self.rows[1]["t1"]]))
        self.assertIn("MD5", lines[0])
        self.assertFalse(openneuro.local_path(self.rows[1], scans).exists())
        self.assertFalse(list(scans.rglob("*.part")))
        with self.assertRaisesRegex(ValueError, "excluded"):
            openneuro.download(self.rows, scans, exclude=["ds000009/sub-02"])

    def test_overlap(self):
        scans, mine = self.root / "scans", self.root / "validation"
        openneuro.download(self.rows, scans, exclude=[])
        mine.mkdir()
        (mine / "patient7.nii.gz").write_bytes(self.contents["sub-01"])                     # renamed
        (mine / "patient8.nii").write_bytes(gzip.decompress(self.contents["sub-02"]))       # unpacked
        (mine / "0009_sub-03.nii.gz").write_bytes(gzip.compress(b"another preprocessing"))                 # the name says it
        (mine / "0009_sub-99.nii.gz").write_bytes(gzip.compress(b"another subject"))
        (mine / "other.nii.gz").write_bytes(gzip.compress(b"something else"))
        found = {f["file"]: (f["why"], f["exclude"]) for f in openneuro.overlap(self.rows, mine, scans)}
        self.assertEqual(found, {"patient7.nii.gz": ("same file", "ds000009/sub-01"),
                                 "patient8.nii": ("same image", "ds000009/sub-02"),
                                 "0009_sub-03.nii.gz": ("same subject", "ds000009/sub-03"),
                                 "0009_sub-99.nii.gz": ("same dataset", "ds000009")})
        without = {f["file"] for f in openneuro.overlap(self.rows, mine)}
        self.assertNotIn("patient8.nii", without)


if __name__ == "__main__":
    unittest.main()
