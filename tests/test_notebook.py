"""Headless smoke and regression tests for the fraud notebook.

Run against small synthetic transactions; no downloaded dataset is needed.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

NOTEBOOK = Path(__file__).resolve().parents[1] / "Credit Card Fraud Detection.ipynb"
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]


def transactions(count=400, positives=20):
    rng = np.random.default_rng(42)
    labels = np.zeros(count, dtype=int)
    labels[:positives] = 1
    frame = pd.DataFrame(rng.normal(size=(count, len(FEATURES))), columns=FEATURES)
    frame["Time"] = np.arange(count)
    frame["Amount"] = rng.uniform(0, 300, size=count)
    frame["V1"] += 2 * labels
    frame["Class"] = labels
    return frame


class NotebookTests(unittest.TestCase):
    def run_notebook(self, frame, stop_after=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if frame is not None:
                frame.to_csv(root / "creditcard.csv", index=False)
            previous = Path.cwd()
            scope = {"__name__": "__main__"}
            cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
            try:
                os.chdir(root)
                with contextlib.redirect_stdout(io.StringIO()), patch.object(plt, "show"):
                    for i, cell in enumerate(cells):
                        if cell["cell_type"] == "code":
                            exec(compile("".join(cell["source"]), f"notebook_cell_{i}", "exec"), scope)
                        if i == stop_after:
                            break
            finally:
                os.chdir(previous)
                plt.close("all")
            return scope

    def test_full_notebook_preserves_rare_class_and_evaluation(self):
        frame = transactions()
        frame["unused_column"] = "not a feature"
        result = self.run_notebook(frame)
        self.assertEqual(result["xTrain"].shape, (320, 30))
        self.assertEqual(result["xTest"].shape, (80, 30))
        self.assertEqual(sum(result["yTrain"] == 1), 16)
        self.assertEqual(sum(result["yTest"] == 1), 4)
        self.assertEqual(result["conf_matrix"].shape, (2, 2))
        np.testing.assert_array_equal(result["conf_matrix"], confusion_matrix(
            result["yTest"], result["yPred"], labels=[0, 1]))
        scores = result["rfc"].predict_proba(result["xTest"])[:, list(result["rfc"].classes_).index(1)]
        np.testing.assert_allclose(result["fraud_scores"], scores)
        self.assertAlmostEqual(result["average_precision"], average_precision_score(result["yTest"], scores))
        self.assertAlmostEqual(result["fraud_prevalence"], 0.05)

    def test_missing_dataset_has_actionable_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "creditcard.csv"):
            self.run_notebook(None, stop_after=1)

    def test_missing_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing credit card dataset columns.*V5"):
            self.run_notebook(transactions().drop(columns="V5"), stop_after=1)

    def test_nonfinite_feature_is_rejected(self):
        frame = transactions()
        frame.loc[0, "Amount"] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite numeric values"):
            self.run_notebook(frame, stop_after=1)

    def test_invalid_label_is_rejected(self):
        frame = transactions()
        frame.loc[0, "Class"] = 2
        with self.assertRaisesRegex(ValueError, "Class must contain both"):
            self.run_notebook(frame, stop_after=1)

    def test_holdout_missing_fraud_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Both training and test sets must contain"):
            self.run_notebook(transactions(100, 2), stop_after=7)


if __name__ == "__main__":
    unittest.main()
