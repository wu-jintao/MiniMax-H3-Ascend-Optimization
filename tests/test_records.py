"""Run with python3 -m unittest discover -s tests from the repository root."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prepare
import verify


class Measurements(unittest.TestCase):
    def test_published_results(self):
        verify.check_files()
        d = verify.report()
        self.assertEqual(d["fastest"], "Wave15A")
        self.assertAlmostEqual(d["tp2"]["out_proj"]["overlapped_ms"], 2.614214375)
        self.assertAlmostEqual(d["decode"]["zh4k-001"]["base"]["median_ms"], 894.4058815)
        self.assertAlmostEqual(d["assembly"]["4096"]["pr_ms"], 8.7234515)

    def test_missing_and_duplicate_rank(self):
        rows = verify.read_csv("two-rank.csv")[:52]
        with self.assertRaises(ValueError):
            verify.decode(rows[:-1])
        altered = copy.deepcopy(rows)
        altered[-1]["rank"] = altered[-2]["rank"]
        with self.assertRaises(ValueError):
            verify.decode(altered)

    def test_nonfinite(self):
        for invalid in ["nan", "-1", "inf", "0"]:
            with self.assertRaises(ValueError):
                verify.timing(invalid)

    def test_missing_tp_slot(self):
        with self.assertRaises(ValueError):
            verify.tp2(verify.read_csv("tp2.csv")[1:])

    def test_altered_assembly(self):
        rows = verify.read_csv("assembly.csv")
        rows[2]["float32_sha256"] = "invalid"
        with self.assertRaises(ValueError):
            verify.assembly(rows)

    def test_inventory(self):
        files = prepare.inventory()
        self.assertEqual(sum(x["target"].endswith(".cpp") for x in files), 8)
        modified = [x["source"] for x in files if x["wave15a_sha256"] != x["result_sha256"]]
        self.assertEqual(modified, ["kernels/h3_vae_postproc.py"])

    def test_relative_paths(self):
        for path in ("../output", "/home/output", "a/../../b", "./../a"):
            with self.assertRaises(ValueError):
                prepare.relative(path)
