from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class PreprocessSummary:
    numeric_cols: list[str]
    categorical_cols: list[str]
    dropped_cols: list[str]
    dropped_target_rows: int
    datetime_cols: list[str] = field(default_factory=list)


class DatetimeFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract numeric calendar features (year, month, day, dayofweek) from datetime columns."""

    def fit(self, X: pd.DataFrame, y: object = None) -> "DatetimeFeatureExtractor":
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        df = pd.DataFrame(X)
        features = []
        for col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
            features.append(parsed.dt.year.to_numpy(dtype=float))
            features.append(parsed.dt.month.to_numpy(dtype=float))
            features.append(parsed.dt.day.to_numpy(dtype=float))
            features.append(parsed.dt.day_of_week.to_numpy(dtype=float))
        if not features:
            return np.empty((len(df), 0), dtype=float)
        return np.column_stack(features)


def _looks_like_datetime(series: pd.Series) -> bool:
    """Detect datetime64 columns or string columns that cleanly parse as dates/timestamps."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False

    non_null = series.dropna()
    if non_null.empty:
        return False

    sample = non_null.astype(str).str.strip().head(50)
    # Avoid misclassifying pure numbers stored as strings (e.g. "2021", "100") as timestamps
    if sample.str.fullmatch(r"-?\d+(\.\d+)?").all():
        return False

    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


def _is_id_column(series: pd.Series, col_name: str) -> bool:
    """Heuristic to detect identifier columns that shouldn't be used as features."""
    if len(series) < 20:
        return False
    is_unique = series.nunique(dropna=True) == len(series)
    name_lower = col_name.lower()
    looks_like_id_name = (
        name_lower in {"id", "uuid", "guid"}
        or name_lower.endswith(("_id", "_uuid", "_guid"))
        or name_lower.startswith(("id_", "uuid_"))
    )
    is_non_float = not pd.api.types.is_float_dtype(series)
    return is_unique and is_non_float and looks_like_id_name


def _is_high_cardinality_text(series: pd.Series) -> bool:
    """Detect near-unique non-numeric text columns (e.g. names, URLs, free text) that explode OHE."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    non_null = series.dropna()
    if len(non_null) < 20:
        return False
    nunique = non_null.nunique()
    return nunique > 50 and (nunique / len(non_null)) > 0.90


def prepare_features_and_target(
    df: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.Series, list[str], int]:
    """Drop rows with missing target and remove constant, empty, or ID-like feature columns."""
    initial_rows = len(df)
    df = df.dropna(subset=[target]).copy()
    dropped_target_rows = initial_rows - len(df)

    if df.empty:
        raise ValueError(f"All rows have missing values in target column '{target}'.")

    y = df[target]
    X = df.drop(columns=[target])

    dropped_cols: list[str] = []
    for col in list(X.columns):
        if X[col].isna().all():
            dropped_cols.append(col)
        elif X[col].nunique(dropna=True) <= 1:
            dropped_cols.append(col)
        elif _is_id_column(X[col], col):
            dropped_cols.append(col)
        elif not _looks_like_datetime(X[col]) and _is_high_cardinality_text(X[col]):
            dropped_cols.append(col)

    X = X.drop(columns=dropped_cols)

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after cleaning.")

    return X, y, dropped_cols, dropped_target_rows


def build_preprocessor(
    X: pd.DataFrame, dropped_cols: list[str], dropped_target_rows: int
) -> tuple[ColumnTransformer, PreprocessSummary]:
    """Build a leak-free ColumnTransformer for numeric, datetime, and categorical features."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    remaining = [col for col in X.columns if col not in numeric_cols]
    datetime_cols = [col for col in remaining if _looks_like_datetime(X[col])]
    categorical_cols = [col for col in remaining if col not in datetime_cols]

    transformers = []

    if numeric_cols:
        num_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipeline, numeric_cols))

    if datetime_cols:
        dt_pipeline = Pipeline(
            steps=[
                ("extract", DatetimeFeatureExtractor()),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("dt", dt_pipeline, datetime_cols))

    if categorical_cols:
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", cat_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    summary = PreprocessSummary(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        dropped_cols=dropped_cols,
        dropped_target_rows=dropped_target_rows,
        datetime_cols=datetime_cols,
    )
    return preprocessor, summary