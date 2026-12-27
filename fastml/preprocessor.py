from dataclasses import dataclass
import numpy as np
import pandas as pd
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


def _is_id_column(series: pd.Series, col_name: str) -> bool:
    """Heuristic to detect identifier columns that shouldn't be used as features."""
    if len(series) < 20:
        return False
    is_unique = series.nunique(dropna=True) == len(series)
    name_lower = col_name.lower()
    looks_like_id_name = name_lower == "id" or name_lower.endswith("_id") or name_lower.startswith("id_")
    is_non_float = not pd.api.types.is_float_dtype(series)
    return is_unique and is_non_float and looks_like_id_name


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

    X = X.drop(columns=dropped_cols)

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after cleaning.")

    return X, y, dropped_cols, dropped_target_rows


def build_preprocessor(
    X: pd.DataFrame, dropped_cols: list[str], dropped_target_rows: int
) -> tuple[ColumnTransformer, PreprocessSummary]:
    """Build a leak-free ColumnTransformer for numeric and categorical features."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    transformers = []

    if numeric_cols:
        num_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipeline, numeric_cols))

    if categorical_cols:
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    summary = PreprocessSummary(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        dropped_cols=dropped_cols,
        dropped_target_rows=dropped_target_rows,
    )
    return preprocessor, summary