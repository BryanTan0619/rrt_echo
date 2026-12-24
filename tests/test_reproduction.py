"""Offline regression checks for the released BindScope study."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts import audit_pairs as audit
from scripts import evaluate

ROOT = Path(__file__).resolve().parents[1]
VIDEO = "A4he6ddvxLI"


def run(script, *args):
    return subprocess.check_output(
        [sys.executable, "-B", "scripts/" + script, *args], cwd=ROOT, text=True
    )


class Reproduction(unittest.TestCase):
    def test_memory_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run("build_memory.py", "--out", root / "default")
            run("build_memory.py", "--out", root / "variants", "--all-variants")
            example = Path(VIDEO) / "hypergraph.json"
            full = json.loads((root / "default" / example).read_text())
            self.assertEqual(full, json.loads((root / "variants/full" / example).read_text()))
            self.assertEqual((len(full["facts"]), len(full["event_hyperedges"])), (56, 5))
            names = {p.name for p in (root / "variants").iterdir()}
            self.assertEqual(names, {p.stem for p in (ROOT / "results/predictions").glob("*.jsonl")})
            for name in names:
                graph = json.loads((root / "variants" / name / example).read_text())
                self.assertTrue(graph["facts"])
                if name.startswith(("binary", "triple", "flat")):
                    self.assertFalse(graph["event_hyperedges"])

    def test_archived_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "audit"
            run("audit_pairs.py", "--dataset", "data/bindscope.jsonl", "--out", report, "results/predictions")
            info = json.loads((report / "manifest.json").read_text())
            self.assertEqual((info["questions"], info["units"], info["common_units"]), (3070, 1535, 1495))
            with (report / "scores.csv").open() as f:
                summary = {r["variant"]: r for r in csv.DictReader(f)
                           if r["scope"] == "fixed" and r["binding_type"] == "Overall"}
            self.assertEqual(len(summary), 12)
            self.assertEqual([int(summary["full"][k]) for k in ("both", "one", "neither")], [792, 515, 228])
            units = evaluate.load_dataset(ROOT / "data/bindscope.jsonl")
            for name, row in summary.items():
                pred = evaluate.load_predictions(ROOT / "results/predictions" / (name + ".jsonl"))
                correct = {q["question_id"]: pred.get(q["question_id"]) == str(q["answer"])
                           for pair in units.values() for q in pair}
                metrics = evaluate.metrics(*evaluate.counts(correct, units, units))
                for key, value in zip(("QAcc", "PairAcc", "BIR"), metrics):
                    self.assertAlmostEqual(float(row[key]), value, places=5)

    def test_duplicate_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.jsonl"
            p.write_text('{"question_id":"q","answer":"A"}\n' * 2)
            with self.assertRaisesRegex(ValueError, "duplicated"):
                audit.load_preds(p, {"q": {"answer": "A", "options": {"A": "example"}}})


if __name__ == "__main__":
    unittest.main()
