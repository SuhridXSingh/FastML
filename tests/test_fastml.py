import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
from typer.testing import CliRunner

import fastml.artifacts as artifacts
from fastml.cli import app
from fastml.loader import _load_from_url, _normalize_json_payload, load_dataset
from fastml.preprocessor import build_preprocessor, prepare_features_and_target


class TestLoader(unittest.TestCase):
    def test_load_csv_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            csv_path = Path(td) / "sample.csv"
            pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(csv_path, index=False)

            df = load_dataset(str(csv_path))
            self.assertEqual(len(df), 2)
            self.assertEqual(list(df.columns), ["a", "b"])

            with self.assertRaises(FileNotFoundError):
                load_dataset(str(Path(td) / "does_not_exist.csv"))

    def test_url_csv_single_http_request(self) -> None:
        mock_resp = MagicMock()
        mock_resp.headers = {"Content-Type": "text/csv"}
        mock_resp.text = "x,y\n1,10\n2,20\n"

        with patch("fastml.loader.requests.get", return_value=mock_resp) as mock_get:
            df = _load_from_url("https://example.com/data.csv")

        self.assertEqual(mock_get.call_count, 1)
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df.columns), ["x", "y"])

    def test_normalize_enveloped_json_payload(self) -> None:
        payload = {"meta": {"total": 2}, "data": [{"id": 1, "val": "a"}, {"id": 2, "val": "b"}]}
        df = _normalize_json_payload(payload)
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df.columns), ["id", "val"])


class TestPreprocessor(unittest.TestCase):
    def test_datetime_extraction_and_cardinality_guards(self) -> None:
        n = 80
        rng = np.random.default_rng(7)
        df = pd.DataFrame(
            {
                "user_id": [f"u_{i}" for i in range(n)],
                "constant_col": ["same"] * n,
                "created_at": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
                "free_text": [f"note_{i}_{rng.integers(10000)}" for i in range(n)],
                "city": [f"city_{i % 30}" for i in range(n)],
                "num": rng.normal(size=n),
                "target": rng.normal(size=n),
            }
        )

        X, y, dropped_cols, dropped_rows = prepare_features_and_target(df, "target")
        self.assertEqual(dropped_rows, 0)
        self.assertIn("user_id", dropped_cols)
        self.assertIn("constant_col", dropped_cols)
        self.assertIn("free_text", dropped_cols)
        self.assertNotIn("created_at", dropped_cols)

        preprocessor, summary = build_preprocessor(X, dropped_cols, dropped_rows)
        self.assertEqual(summary.datetime_cols, ["created_at"])
        self.assertEqual(summary.categorical_cols, ["city"])
        self.assertEqual(summary.numeric_cols, ["num"])

        transformed = preprocessor.fit_transform(X)
        # 1 numeric + 4 datetime parts + 20 capped one-hot categories
        self.assertEqual(transformed.shape, (n, 25))


class TestArtifacts(unittest.TestCase):
    def test_resolve_output_paths(self) -> None:
        out_dir, model_path = artifacts.resolve_output_paths(None, "house price", "joblib")
        self.assertTrue(str(out_dir).startswith(str(Path("artifacts") / "house_price_")))
        self.assertEqual(model_path, out_dir / "model.joblib")

        out_dir2, model_path2 = artifacts.resolve_output_paths(Path("models/v1.pkl"), "price", "joblib")
        self.assertEqual(out_dir2, Path("models"))
        self.assertEqual(model_path2, Path("models/v1.pkl"))

        out_dir3, model_path3 = artifacts.resolve_output_paths(Path("custom_dir"), "price", "pickle")
        self.assertEqual(out_dir3, Path("custom_dir"))
        self.assertEqual(model_path3, Path("custom_dir/model.pkl"))

        with self.assertRaises(ValueError):
            artifacts.resolve_output_paths(None, "price", "invalid")


class TestCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_invalid_format_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            csv_path = Path(td) / "data.csv"
            pd.DataFrame({"x": [1, 2, 3, 4], "y": [0, 1, 0, 1]}).to_csv(csv_path, index=False)

            result = self.runner.invoke(app, ["train", "-d", str(csv_path), "-t", "y", "-f", "bad"])
            self.assertEqual(result.exit_code, 1)
            self.assertIn("Invalid output configuration", result.output)

    def test_train_imbalanced_classification(self) -> None:
        rng = np.random.default_rng(42)
        n = 120
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        x3 = rng.normal(size=n)
        y = (x1 + 0.5 * x2 > 1.2).astype(int)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td_path = Path(td)
            csv_path = td_path / "cls.csv"
            out_dir = td_path / "cls_out"
            pd.DataFrame({"signal": x1, "helper": x2, "noise": x3, "target": y}).to_csv(
                csv_path, index=False
            )

            with patch("fastml.artifacts.get_default_db_path", return_value=td_path / "runs.db"):
                result = self.runner.invoke(
                    app, ["train", "-d", str(csv_path), "-t", "target", "-o", str(out_dir)]
                )

            self.assertEqual(result.exit_code, 0, msg=result.output)
            self.assertTrue((out_dir / "model.joblib").exists())
            self.assertTrue((out_dir / "report.json").exists())

            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["balanced_weights"])
            self.assertIn("roc_auc", report["test_metrics"])
            self.assertEqual(len(report["feature_importances"]), 3)

    def test_train_and_predict_regression_with_datetime(self) -> None:
        rng = np.random.default_rng(11)
        n = 100
        x1 = rng.normal(size=n)
        df = pd.DataFrame(
            {
                "created_at": pd.date_range("2025-01-01", periods=n, freq="D").astype(str),
                "free_text": [f"note_{i}_{rng.integers(10000)}" for i in range(n)],
                "city": [f"city_{i % 25}" for i in range(n)],
                "signal": x1,
                "target": 2.5 * x1 + rng.normal(scale=0.1, size=n),
            }
        )

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            td_path = Path(td)
            csv_path = td_path / "reg.csv"
            out_dir = td_path / "reg_out"
            pred_path = td_path / "preds.csv"
            df.to_csv(csv_path, index=False)

            with patch("fastml.artifacts.get_default_db_path", return_value=td_path / "runs.db"):
                train_res = self.runner.invoke(
                    app, ["train", "-d", str(csv_path), "-t", "target", "-o", str(out_dir), "-m", "ridge"]
                )
            self.assertEqual(train_res.exit_code, 0, msg=train_res.output)

            pred_res = self.runner.invoke(
                app,
                ["predict", "-m", str(out_dir / "model.joblib"), "-d", str(csv_path), "-o", str(pred_path)],
            )
            self.assertEqual(pred_res.exit_code, 0, msg=pred_res.output)
            preds_df = pd.read_csv(pred_path)
            self.assertEqual(len(preds_df), n)
            self.assertIn("prediction", preds_df.columns)


if __name__ == "__main__":
    unittest.main()
