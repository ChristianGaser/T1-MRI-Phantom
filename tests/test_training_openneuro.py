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

    def test_the_list_has_what_training_data_usually_lacks(self):
        """Old people and atrophy, children, and fine voxels where the age allows them."""
        rows = openneuro.read_list()
        ages = [float(r["age"]) for r in rows]
        self.assertGreater(sum(a >= 60 for a in ages), 0.3 * len(rows))
        self.assertGreater(sum(a >= 75 for a in ages), 0.12 * len(rows))
        self.assertGreater(sum(a < 13 for a in ages), 0.12 * len(rows))
        self.assertGreaterEqual(min(ages), 5)
        self.assertGreater(sum(float(r["edge"]) < 0.9 for r in rows), 0.6 * len(rows))
        self.assertTrue(all(openneuro.good(r) for r in rows))
        held = [r for r in rows if r["split"] == "val"]
        strong = sorted(map(openneuro.atrophy_of, rows))[-80]
        self.assertGreater(strong, 0.35)
        for name, kind in (("children", lambda r: float(r["age"]) < 13), ("old", lambda r: float(r["age"]) >= 75),
                           ("atrophy", lambda r: openneuro.atrophy_of(r) >= strong)):
            self.assertGreaterEqual(sum(map(kind, held)), 0.04 * sum(map(kind, rows)), name)

    def test_the_list_follows_from_the_candidates(self):
        self.assertEqual(openneuro.select(), openneuro.read_list())

    def test_datasets_that_may_share_people_stay_together(self):
        split = {r["ds"]: r["split"] for r in openneuro.read_list()}
        for group in openneuro.RELATED:
            self.assertLessEqual(len({split[ds] for ds in group if ds in split}), 1, group)

    def test_a_strong_field_is_left_out(self):
        scan = {"edge": "0.8", "cnr": "7", "contrast": "0.3"}
        for field, expected in (("3.0", True), ("1.5", True), ("", True), ("5.0", False), ("7.0", False)):
            with self.subTest(field=field):
                self.assertEqual(openneuro.good({**scan, "field": field}), expected)

    def test_a_scan_without_measured_atrophy_has_none(self):
        """NaN has no place in an order: a blank among the measured ones once hid most of the atrophied brains."""
        blank = {"csf_share": "", "ventricles_ml": "", "tiv_ml": "1500"}
        self.assertEqual(openneuro.atrophy_of(blank), 0)
        table = [{**row("ds000001" if i < 10 else "ds000002", f"sub-{i:02d}"), "md5": str(i), "age": 70, "edge": 0.8, "tiv_ml": 1500,
                  "contrast": 0.3, "cnr": 9, "csf_share": "" if i % 3 else 0.2 + 0.01 * i, "ventricles_ml": "" if i % 3 else 60}
                 for i in range(20)]
        rows = self.select(table, [], {60: 3}, atrophied=3)
        self.assertEqual({r["subject"] for r in rows}, {"sub-18", "sub-15", "sub-12"})

    def select(self, table, *args, **options):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.csv"
            openneuro.write_list(table, path)
            return openneuro.select([path], *args, **options)

    def test_select(self):
        table = [{**row(f"ds00{d:04d}", f"sub-{i:02d}"), "md5": f"{d}-{i}", "age": 20 + 5 * (i % 10), "sex": "fm"[i % 2],
                  "edge": 0.8 if d < 3 else 1.0, "tiv_ml": 1400, "csf_share": 0.15, "ventricles_ml": 20, "contrast": 0.3,
                  "cnr": 1 if i == 0 else 9} for d in range(8) for i in range(12)]
        table[17].update(csf_share=0.4, ventricles_ml=150)                                     # ds000001/sub-05
        table[7 * 12 + 11].update(csf_share=0.35, ventricles_ml=90)                            # ds000007/sub-11
        quotas = {20: 12, 30: 12, 45: 12}
        rows = self.select(table, ["ds000003", "ds000002/sub-03"], quotas, atrophied=2, per_dataset=6)
        names = [f"{r['ds']}/{r['subject']}" for r in rows]
        self.assertEqual(len(set(names)), len(names))
        self.assertFalse([n for n in names if n.startswith("ds000003") or n == "ds000002/sub-03"])         # excluded
        self.assertFalse([n for n in names if n.endswith("sub-00")])                                       # too poor
        self.assertTrue({"ds000001/sub-05", "ds000007/sub-11"} <= set(names))                              # atrophied
        self.assertLessEqual(max(collections.Counter(r["ds"] for r in rows).values()), 6)
        for low, high in ((20, 30), (30, 45), (45, 99)):
            self.assertLessEqual(sum(low <= float(r["age"]) < high for r in rows), 12)
        sexes = collections.Counter(r["sex"] for r in rows)
        self.assertLess(abs(sexes["f"] - sexes["m"]), 0.4 * len(rows))

    def test_a_checked_scan_is_always_drawn(self):
        """What an expert kept is in the list, and does not take the place of the strongest atrophy."""
        table = [{**row(f"ds00{d:04d}", f"sub-{i:02d}"), "md5": f"{d}-{i}", "age": 70, "sex": "f", "edge": 1.0 if i == 7 else 0.8,
                  "tiv_ml": 1400, "csf_share": 0.1 + 0.01 * i, "ventricles_ml": 20, "contrast": 0.3, "cnr": 9,
                  "checked": "yes" if i in (0, 7) else ""} for d in range(4) for i in range(12)]
        rows = self.select(table, [], {60: 16}, atrophied=4)
        names = {f"{r['ds']}/{r['subject']}" for r in rows}
        self.assertEqual(len(rows), 16)
        self.assertLessEqual({f"ds00{d:04d}/sub-{i:02d}" for d in range(4) for i in (0, 7, 11)}, names)

    def test_a_scan_less_changes_little(self):
        """What is taken out is replaced, and the rest of the list stays."""
        table = [{**row(f"ds00{d:04d}", f"sub-{i:02d}"), "md5": f"{d}-{i}", "age": 20 + 5 * (i % 10), "sex": "fm"[i % 2],
                  "edge": 0.8, "tiv_ml": 1400, "csf_share": 0.15, "ventricles_ml": 20, "contrast": 0.3, "cnr": 9}
                 for d in range(8) for i in range(12)]
        quotas = {20: 12, 30: 12, 45: 12}
        before = self.select(table, [], quotas, atrophied=0)
        gone = f"{before[0]['ds']}/{before[0]['subject']}"
        after = self.select(table, [gone], quotas, atrophied=0)
        kept = {r["t1"] for r in before} & {r["t1"] for r in after}
        self.assertEqual(len(after), len(before))
        self.assertGreaterEqual(len(kept), len(before) - 4)

    def test_fine_voxels_come_first(self):
        table = [{**row(f"ds00{d:04d}", f"sub-{i:02d}"), "md5": f"{d}-{i}", "age": 30, "sex": "f", "edge": 0.8 if d == 4 else 1.0,
                  "tiv_ml": 1400, "csf_share": 0.15, "ventricles_ml": 20, "contrast": 0.3, "cnr": 9}
                 for d in range(8) for i in range(5)]
        rows = self.select(table, [], {20: 8}, atrophied=0)
        self.assertEqual(sum(r["ds"] == "ds000004" for r in rows), 5)
        self.assertEqual(len(rows), 8)                                                        # and the rest is filled up

    def test_validation_data_is_kept_out(self):
        """The same scans are on OpenNeuro under two numbers."""
        entries = openneuro.read_exclusions()
        for ds in ("ds002366", "ds002620", "ds000228", "ds005270"):
            self.assertEqual(openneuro.excluded_by(f"{ds}/sub-01/anat/sub-01_T1w.nii.gz", entries), ds)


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
