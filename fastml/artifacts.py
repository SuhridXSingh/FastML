import re
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import sqlite3

import joblib
from sklearn.pipeline import Pipeline

from fastml.preprocessor import PreprocessSummary
from fastml.selector import TrainingResult


def resolve_output_paths(out: Path | None, target: str, fmt: str = "joblib") -> tuple[Path, Path]:
    """Resolve the output directory and model file path without overwriting previous runs by default."""
    normalized = fmt.strip().lower()
    if normalized == "joblib":
        ext = ".joblib"
    elif normalized in {"pkl", "pickle"}:
        ext = ".pkl"
    else:
        raise ValueError(f"Unsupported model format '{fmt}'. Use 'joblib' or 'pickle'.")

    # 1. Default: auto-named folder like artifacts/price_20261227_211005/model.joblib
    if out is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_target = re.sub(r"[^a-zA-Z0-9_-]+", "_", target).strip("_") or "model"
        out_dir = Path("artifacts") / f"{safe_target}_{stamp}"
        return out_dir, out_dir / f"model{ext}"

    # 2. Explicit file path: e.g. -o models/house_v1.joblib or -o churn.pkl
    if out.suffix.lower() in {".joblib", ".pkl", ".pickle"}:
        return out.parent, out

    # 3. Custom directory: e.g. -o models/housing
    return out, out / f"model{ext}"

def resolve_prediction_path(out: Path | None) -> Path:
    """Resolve the batch prediction CSV path without overwriting previous runs by default."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if out is None:
        return Path("predictions") / f"predictions_{stamp}.csv"

    if out.suffix.lower() == ".csv":
        return out

    return out / f"predictions_{stamp}.csv"


def save_model(pipeline: Pipeline, model_path: Path) -> Path:
    """Save a fitted Scikit-learn Pipeline to a .joblib or .pkl file."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = model_path.suffix.lower()

    if suffix == ".joblib":
        joblib.dump(pipeline, model_path)
    elif suffix in {".pkl", ".pickle"}:
        with open(model_path, "wb") as f:
            pickle.dump(pipeline, f)
    else:
        raise ValueError(f"Unsupported model extension '{suffix}'. Use .joblib or .pkl.")

    return model_path



def load_model(model_path: Path) -> Pipeline:
    """Load a saved FastML pipeline from a .joblib or .pkl file."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    suffix = model_path.suffix.lower()
    if suffix == ".joblib":
        return joblib.load(model_path)
    if suffix in {".pkl", ".pickle"}:
        with open(model_path, "rb") as f:
            return pickle.load(f)

    raise ValueError(f"Unsupported model file extension '{suffix}'. Expected .joblib or .pkl.")


def save_report(
    out_dir: Path,
    source: str,
    target: str,
    result: TrainingResult,
    prep_summary: PreprocessSummary,
    model_path: Path,
) -> Path:
    """Write a JSON summary of the training run, leaderboard, and metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "target": target,
        "task": result.task,
        "best_model": result.best_model_name,
        "tuned": result.tuned,
        "best_params": result.best_params,
        "balanced_weights": result.balanced_weights,
        "cv_metric": result.cv_metric,
        "test_metrics": result.test_metrics,
        "feature_importances": [asdict(item) for item in result.feature_importances],
        "leaderboard": [asdict(entry) for entry in result.leaderboard],
        "preprocessing": asdict(prep_summary),
        "model_path": str(model_path),
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return report_path


def get_default_db_path() -> Path:
    """Return the global per-user SQLite database path (~/.fastml/runs.db)."""
    db_dir = Path.home() / ".fastml"
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir / "runs.db"


def log_run_to_db(
    source: str,
    target: str,
    result: TrainingResult,
    model_path: Path,
    db_path: Path | None = None,
) -> Path:
    """Record the completed training run in the user's SQLite experiment tracker."""
    db_path = db_path or get_default_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                target TEXT NOT NULL,
                task TEXT NOT NULL,
                best_model TEXT NOT NULL,
                cv_metric TEXT NOT NULL,
                best_cv_score REAL NOT NULL,
                test_metrics_json TEXT NOT NULL,
                model_path TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO runs (
                timestamp, source, target, task, best_model,
                cv_metric, best_cv_score, test_metrics_json, model_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                source,
                target,
                result.task,
                result.best_model_name,
                result.cv_metric,
                result.leaderboard[0].cv_mean,
                json.dumps(result.test_metrics),
                str(model_path.resolve()),
            ),
        )
        conn.commit()

    return db_path


def get_run_history(limit: int = 15, db_path: Path | None = None) -> list[dict]:
    """Fetch the most recent training runs from the SQLite tracker."""
    db_path = db_path or get_default_db_path()
    if not db_path.exists():
        return []

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(
            """
            SELECT id, timestamp, source, target, task, best_model,
                   cv_metric, best_cv_score, test_metrics_json, model_path
            FROM runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()

    history = []
    for row in rows:
        item = dict(row)
        item["test_metrics"] = json.loads(item.pop("test_metrics_json"))
        history.append(item)
    return history
