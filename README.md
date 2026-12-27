# FastML CLI

Automated end-to-end tabular machine learning from the command line.  
FastML automates the kickoff phase of tabular ML projects—loading data from files, URLs, or SQL databases, building a leak-free preprocessing pipeline, benchmarking candidate estimators via cross-validation, auto-tuning the winner, computing feature importances, and saving a ready-to-use scikit-learn pipeline alongside reports, EDA plots, and run history.

---

## Features

- **Multi-source data ingestion:** Local files (`.csv`, `.tsv`, `.json`, `.parquet`, `.xlsx`, `.xls`, `.db`, `.sqlite`, `.sqlite3`), HTTP/HTTPS CSV or JSON REST APIs (including enveloped payloads like `{"data": [...]}`), and SQLAlchemy databases (PostgreSQL, MySQL, SQLite).
- **Leak-free preprocessing:** Drops all-NaN, constant, ID-like, and high-cardinality free-text columns; extracts calendar features (`year`, `month`, `day`, `day_of_week`) from datetime columns; imputes/scales numerics; and one-hot encodes categoricals with `max_categories=20`.
- **Smart-default model selection:**
  - Auto-detects `classification` vs `regression`.
  - Automatically applies `class_weight="balanced"` when class imbalance is detected.
  - Benchmarks 5 candidate models via cross-validation (`f1_weighted` for classification, `r2` for regression).
  - Runs bounded `RandomizedSearchCV` on the top candidate and keeps the tuned model only if it beats the baseline CV score.
  - Evaluates on a held-out 20% test split (including `roc_auc` for binary classification) and computes leak-free permutation feature importances.
  - Refits the winning pipeline on 100% of the data before saving.
- **Artifact & experiment tracking:** Saves the fitted `Pipeline` (`.joblib` or `.pkl`), a JSON `report.json`, optional EDA plots, and logs every run to a global SQLite tracker (`~/.fastml/runs.db`).

---

## Installation

### From GitHub
```bash
pip install git+https://github.com/<your-username>/<your-repo>.git
```

### Local Development
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd FastML
pip install -e .
```

### Optional Data Connectors
```bash
pip install "fastml-cli[postgres]"
pip install "fastml-cli[mysql]"
pip install "fastml-cli[excel]"
pip install "fastml-cli[parquet]"
pip install "fastml-cli[all]"
```

---

## Quick Start

### 1. Train a model
```bash
# Local file (auto-saves to artifacts/<target>_<timestamp>/)
fastml train -d housing.csv -t price

# With EDA plots and custom output path
fastml train -d housing.csv -t price -o models/house_v1.joblib --eda

# From a REST API or SQL database
fastml train -d https://example.com/api/houses.json -t price
fastml train -d sqlite:///local.db -q "SELECT * FROM houses WHERE year >= 2020" -t price
```

### 2. Run predictions
```bash
fastml predict -m artifacts/price_20261227_211005/model.joblib -d new_houses.csv -o predictions.csv
```

### 3. View training history
```bash
fastml history -n 15
```

---

## Architecture & Module Reference

```text
fastml/
├── __init__.py       # Package marker
├── cli.py            # Typer CLI commands and Rich terminal UI
├── loader.py         # Local file, HTTP/HTTPS, and SQL dataset ingestion
├── preprocessor.py   # Data cleaning, datetime extraction, and ColumnTransformer
├── selector.py       # Task detection, CV benchmarking, auto-tuning, and evaluation
├── artifacts.py      # Output path resolution, model/report persistence, SQLite run log
└── eda.py            # Matplotlib/Seaborn exploratory plots
tests/
└── test_fastml.py    # Unit and CLI integration tests
```

### `fastml/cli.py`
Defines the Typer application (`app`) and user-facing CLI commands.

- `train(data, target, out, task, model, fmt, table, query, eda)`: Orchestrates the end-to-end training workflow—resolves output paths, loads the dataset, prepares features/target, builds the preprocessor, runs `select_and_train`, prints Rich tables (Dataset & Preprocessing summary, CV Leaderboard, Held-Out Test Metrics, Top Feature Importances), saves the model and `report.json`, logs the run to SQLite, and optionally generates EDA plots.
- `predict(model, data, out, table, query)`: Loads a saved `.joblib`/`.pkl` pipeline and a new dataset, runs `pipeline.predict(df)`, appends a `prediction` column, and writes the result to CSV.
- `history(limit)`: Fetches recent training runs from `~/.fastml/runs.db` and renders them in a Rich summary table.

### `fastml/loader.py`
Handles dataset ingestion from local files, REST APIs, and SQL databases.

- `_load_from_sql(uri, table=None, query=None)`: Connects via SQLAlchemy (`create_engine`), runs a custom SQL `query` or reads a specified `table` (defaulting to the first table in the database), and raises a helpful `ImportError` if a database driver is missing.
- `_normalize_json_payload(data)`: Normalizes JSON arrays or enveloped REST responses (e.g., `{"data": [...]}` or `{"results": [...]}`) into a flat `pd.DataFrame`.
- `_load_from_url(url)`: Fetches data over HTTP/HTTPS once via `requests.get`, parses JSON responses with `_normalize_json_payload`, or parses CSV responses from `io.StringIO(response.text)`.
- `_load_from_file(path, table=None, query=None)`: Reads `.csv`, `.tsv`, `.json`, `.parquet`, `.xlsx`/`.xls`, or local SQLite (`.db`, `.sqlite`, `.sqlite3`) files.
- `load_dataset(source, table=None, query=None)`: Public entry point that routes `source` to `_load_from_url`, `_load_from_sql`, or `_load_from_file` and validates that the resulting DataFrame is non-empty.

### `fastml/preprocessor.py`
Cleans raw tabular data and builds a leak-free scikit-learn preprocessing pipeline.

- `PreprocessSummary` *(dataclass)*: Stores counts/names of `numeric_cols`, `categorical_cols`, `datetime_cols`, `dropped_cols`, and `dropped_target_rows`.
- `DatetimeFeatureExtractor` *(BaseEstimator, TransformerMixin)*: Scikit-learn-compatible transformer that parses datetime columns and extracts 4 numeric features per column (`year`, `month`, `day`, `day_of_week`).
- `_looks_like_datetime(series)`: Detects `datetime64` columns or string columns that parse cleanly as dates/timestamps (`>= 80%` parse rate, excluding pure numeric strings).
- `_is_id_column(series, col_name)`: Heuristic that detects unique non-float identifier columns (`id`, `uuid`, `guid`, `*_id`, `id_*`, etc.) when `len(series) >= 20`.
- `_is_high_cardinality_text(series)`: Detects non-numeric columns with `> 50` unique values and `> 90%` uniqueness so free-text columns do not cause one-hot memory explosion.
- `prepare_features_and_target(df, target)`: Drops rows with missing `target` values, separates `(X, y)`, and drops all-NaN, constant, ID-like, and high-cardinality free-text feature columns.
- `build_preprocessor(X, dropped_cols, dropped_target_rows)`: Classifies remaining features into numeric, datetime, and categorical columns and builds a `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numerics; `DatetimeFeatureExtractor` + `SimpleImputer` + `StandardScaler` for datetimes; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False)` for categoricals).

### `fastml/selector.py`
Handles task detection, model benchmarking, auto-tuning, evaluation, and feature importance.

- `ModelScore` *(dataclass)*: Holds a candidate model's `name`, `cv_mean`, `cv_std`, and `duration_sec`.
- `FeatureImportance` *(dataclass)*: Holds a `feature` name and its permutation `importance` score.
- `TrainingResult` *(dataclass)*: Bundles `task`, `cv_metric`, `best_model_name`, `best_pipeline`, `leaderboard`, `test_metrics`, `balanced_weights`, `tuned`, `best_params`, and `feature_importances`.
- `detect_task(y, override=None)`: Infers `classification` vs `regression` from target dtype/cardinality (or validates an explicit `--task` override).
- `_is_imbalanced(y)`: Returns `True` when a classification target's minority class is `< 20%` of rows or majority/minority ratio exceeds `3:1`.
- `get_candidate_models(task, model_choice="auto", balanced=False)`: Returns the candidate scikit-learn estimators (`logistic`, `random_forest`, `decision_tree`, `knn`, `gradient_boosting` for classification; `linear`, `ridge`, `random_forest`, `decision_tree`, `gradient_boosting` for regression), optionally applying `class_weight="balanced"`.
- `_to_python_scalar(val)`: Converts NumPy scalar types to native Python primitives for clean JSON serialization.
- `_auto_tune_winner(pipe, task, model_name, X_train, y_train, cv_folds, scoring, baseline_score)`: Runs bounded `RandomizedSearchCV` over `PARAM_DISTRIBUTIONS` on the Stage 1 winner and keeps the tuned pipeline only if it improves CV score.
- `_compute_feature_importances(pipeline, X_test, y_test, scoring, top_n=10)`: Computes leak-free `permutation_importance` on the held-out test split and returns the top `top_n` features.
- `select_and_train(X, y, preprocessor, task_override=None, model_choice="auto")`: Splits data (80/20, stratified for classification when possible), benchmarks all candidates via CV, auto-tunes the winner, evaluates test metrics (including `roc_auc` for binary classification), computes feature importances, and refits `best_pipeline` on 100% of `(X, y)`.

### `fastml/artifacts.py`
Manages output paths, model/report serialization, and the SQLite run history database.

- `resolve_output_paths(out, target, fmt="joblib")`: Resolves `(out_dir, model_path)` from `--out` and `--format`—supporting auto-named `artifacts/<target>_<timestamp>/model.<ext>` defaults, explicit `.joblib`/`.pkl` file paths, or custom directories.
- `save_model(pipeline, model_path)`: Saves a fitted scikit-learn `Pipeline` to `.joblib` or `.pkl`.
- `load_model(model_path)`: Loads a saved `.joblib` or `.pkl` pipeline from disk.
- `save_report(out_dir, source, target, result, prep_summary, model_path)`: Writes `report.json` containing run metadata, tuning info, test metrics, feature importances, leaderboard, and preprocessing summary.
- `get_default_db_path()`: Returns `~/.fastml/runs.db` and ensures its parent directory exists.
- `log_run_to_db(source, target, result, model_path, db_path=None)`: Inserts the completed run into the SQLite `runs` table.
- `get_run_history(limit=15, db_path=None)`: Queries the most recent `limit` runs from SQLite and parses stored test metrics JSON.

### `fastml/eda.py`
Generates exploratory data analysis visualizations when `--eda` is passed.

- `generate_eda_plots(df, target, task, out_dir)`: Saves up to three PNGs under `<out_dir>/eda/`:
  1. `target_distribution.png` (count plot for classification, histogram + KDE for regression)
  2. `correlation_heatmap.png` (when at least 2 numeric columns exist)
  3. `missing_values.png` (when any column has missing values)

---

## Running Tests

```bash
python -m unittest tests/test_fastml.py -v
```
