import ast
import csv
import json
import math
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Credit_Risk_Intelligence_Final.ipynb"

def read_csv(relative_path):
    with (ROOT / relative_path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

class TestAcademicArtifacts(unittest.TestCase):
    def test_notebook_and_src(self):
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(nb["cells"]), 19)
        self.assertEqual(len(code), 9)
        self.assertIn("Ala Peggy y Moscoso Franz", "".join(nb["cells"][0]["source"]))
        for c in code:
            self.assertIsInstance(c["execution_count"], int)
            self.assertFalse(any(o.get("output_type") == "error" for o in c["outputs"]))
            ast.parse("".join(c["source"]))
        modules = sorted((ROOT / "src").glob("[0-9][0-9]_*.py"))
        self.assertEqual(len(modules), 7)
        for module, cell in zip(modules, code):
            self.assertEqual(module.read_text(encoding="utf-8").strip(), "".join(cell["source"]).strip())
        self.assertNotIn("/mnt/d/MASTER BD/", NOTEBOOK.read_text(encoding="utf-8"))

    def test_dataset_integrity_manifest(self):
        lines = (ROOT / "data/SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual({l.split()[1] for l in lines}, {
            "data/bronze/application_record.csv", "data/bronze/credit_record.csv"})
        for l in lines:
            self.assertRegex(l, r"^[a-f0-9]{64}  data/bronze/[a-z_]+\.csv$")

    def test_target_and_split(self):
        targets = read_csv("outputs/lab02/target_sensitivity.csv")
        target = next(r for r in targets if r["horizon_months"] == "12" and r["threshold_days"] == "60")
        self.assertEqual((int(target["customers"]), int(target["positive"])), (20370, 389))
        self.assertEqual(int(target["positive"]) + int(target["negative"]), 20370)
        splits = read_csv("outputs/lab03/split_summary.csv")
        self.assertEqual({r["split"] for r in splits}, {"train", "validation", "test"})
        self.assertEqual(sum(int(r["customers"]) for r in splits), 20370)
        self.assertEqual(sum(int(r["positive_60"]) for r in splits), 389)
        self.assertEqual(next(int(r["positive_60"]) for r in splits if r["split"] == "test"), 78)

    def test_validation_and_test_metrics(self):
        rows = read_csv("outputs/lab05/model_comparison.csv")
        self.assertEqual(len(rows), 9)
        winner = max(rows, key=lambda r: float(r["average_precision"]))
        self.assertEqual(winner["model"], "catboost")
        m = json.loads((ROOT / "outputs/lab06_07/final_metrics.json").read_text())
        self.assertEqual(m["selected_model"], winner["model"])
        self.assertEqual(m["TP"] + m["FN"], m["positives"])
        self.assertEqual(sum(m[k] for k in ["TP", "FP", "TN", "FN"]), m["customers"])
        self.assertAlmostEqual(m["precision"], m["TP"] / (m["TP"] + m["FP"]))
        self.assertAlmostEqual(m["recall"], m["TP"] / m["positives"])
        self.assertAlmostEqual(m["accuracy"], (m["TP"] + m["TN"]) / m["customers"])
        self.assertAlmostEqual(m["f2"], 5 * m["precision"] * m["recall"] / (4 * m["precision"] + m["recall"]))
        self.assertGreater(m["average_precision"], m["prevalence"])
        self.assertLess(m["roc_auc"], 0.60)
        self.assertGreater(m["brier_calibrated"], m["brier_raw"])

    def test_no_sensitive_tracked_paths(self):
        proc = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=False)
        paths = proc.stdout.decode().split("\0") if proc.returncode == 0 else []
        for path in filter(None, paths):
            self.assertFalse(path.startswith(("data/bronze/", "data/silver/", "data/gold/", "models/", "runs/", "evidencias/", ".venv/")), path)
            self.assertNotRegex(path.lower(), r"(^|/)(kaggle\.json|\.env)(/|$)|\.(joblib|parquet|pickle|pkl|pem|key)$")
            self.assertNotRegex(path, r"(predictions|credit_history_profile|shap_local)")
            self.assertLess((ROOT / path).stat().st_size, 10 * 1024 * 1024, path)

if __name__ == "__main__":
    unittest.main()
