from dataclasses import asdict, dataclass, field
import math
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@dataclass
class ModelScore:
    name: str
    cv_mean: float
    cv_std: float
    duration_sec: float


@dataclass
class FeatureImportance:
    feature: str
    importance: float


@dataclass
class TrainingResult:
    task: str
    cv_metric: str
    best_model_name: str
    best_pipeline: Pipeline
    leaderboard: list[ModelScore]
    test_metrics: dict[str, float]
    balanced_weights: bool = False
    tuned: bool = False
    best_params: dict[str, object] = field(default_factory=dict)
    feature_importances: list[FeatureImportance] = field(default_factory=list)


def detect_task(y: pd.Series, override: str | None = None) -> str:
    """Auto-detect whether the target column is classification or regression."""
    if override is not None:
        normalized = override.strip().lower()
        if normalized not in {"classification", "regression"}:
            raise ValueError("Invalid --task value. Use 'classification' or 'regression'.")
        return normalized

    if (
        pd.api.types.is_bool_dtype(y)
        or pd.api.types.is_object_dtype(y)
        or pd.api.types.is_string_dtype(y)
        or isinstance(y.dtype, pd.CategoricalDtype)
    ):
        return "classification"

    if pd.api.types.is_integer_dtype(y) and y.nunique(dropna=True) <= 20:
        return "classification"

    return "regression"


def _is_imbalanced(y: pd.Series) -> bool:
    """Detect significant class imbalance in classification targets."""
    counts = y.value_counts(dropna=True)
    if len(counts) < 2:
        return False
    min_ratio = counts.min() / len(y)
    imbalance_ratio = counts.max() / counts.min()
    return bool(min_ratio < 0.20 or imbalance_ratio > 3.0)


def get_candidate_models(
    task: str, model_choice: str = "auto", balanced: bool = False
) -> dict[str, object]:
    """Return the dictionary of candidate Scikit-learn estimators for the given task."""
    class_weight = "balanced" if balanced else None
    if task == "classification":
        registry = {
            "logistic": LogisticRegression(max_iter=1000, random_state=42, class_weight=class_weight),
            "random_forest": RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1, class_weight=class_weight
            ),
            "decision_tree": DecisionTreeClassifier(random_state=42, class_weight=class_weight),
            "knn": KNeighborsClassifier(),
            "gradient_boosting": GradientBoostingClassifier(random_state=42),
        }
    else:
        registry = {
            "linear": LinearRegression(),
            "ridge": Ridge(random_state=42),
            "random_forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            "decision_tree": DecisionTreeRegressor(random_state=42),
            "gradient_boosting": GradientBoostingRegressor(random_state=42),
        }

    choice = model_choice.strip().lower()
    if choice == "auto":
        return registry

    if choice not in registry:
        available = ", ".join(registry.keys())
        raise ValueError(f"Unknown model '{model_choice}' for {task}. Available: {available}")

    return {choice: registry[choice]}


PARAM_DISTRIBUTIONS: dict[tuple[str, str], dict[str, list[object]]] = {
    ("classification", "logistic"): {
        "model__C": [0.01, 0.1, 1.0, 10.0, 50.0],
    },
    ("classification", "random_forest"): {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 6, 12, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    ("classification", "decision_tree"): {
        "model__max_depth": [None, 4, 8, 12, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    ("classification", "knn"): {
        "model__n_neighbors": [3, 5, 7, 11, 15],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    },
    ("classification", "gradient_boosting"): {
        "model__n_estimators": [50, 100, 200],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__max_depth": [2, 3, 5],
        "model__subsample": [0.8, 1.0],
    },
    ("regression", "linear"): {},
    ("regression", "ridge"): {
        "model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    ("regression", "random_forest"): {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 6, 12, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    ("regression", "decision_tree"): {
        "model__max_depth": [None, 4, 8, 12, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    },
    ("regression", "gradient_boosting"): {
        "model__n_estimators": [50, 100, 200],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__max_depth": [2, 3, 5],
        "model__subsample": [0.8, 1.0],
    },
}


def _to_python_scalar(val: object) -> object:
    if isinstance(val, np.generic):
        return val.item()
    return val


def _auto_tune_winner(
    pipe: Pipeline,
    task: str,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    scoring: str,
    baseline_score: float,
) -> tuple[Pipeline, bool, dict[str, object], float, float, float]:
    """Run bounded RandomizedSearchCV on the top candidate and keep it only if it improves CV."""
    param_grid = PARAM_DISTRIBUTIONS.get((task, model_name), {})
    if not param_grid or len(X_train) < 20:
        return pipe, False, {}, baseline_score, 0.0, 0.0

    # Clamp n_neighbors search space to smallest training fold size
    if model_name == "knn":
        max_k = max(1, int(len(X_train) * (cv_folds - 1) / cv_folds))
        valid_k = [k for k in param_grid["model__n_neighbors"] if isinstance(k, int) and k <= max_k]
        if not valid_k:
            return pipe, False, {}, baseline_score, 0.0, 0.0
        param_grid = {**param_grid, "model__n_neighbors": valid_k}

    total_combos = math.prod(len(v) for v in param_grid.values())
    max_iter = 8 if len(X_train) > 20_000 else 12
    n_iter = min(max_iter, total_combos)

    start = time.perf_counter()
    search = RandomizedSearchCV(
        estimator=clone(pipe),
        param_distributions=param_grid,
        n_iter=n_iter,
        cv=cv_folds,
        scoring=scoring,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    duration = time.perf_counter() - start

    if float(search.best_score_) <= baseline_score:
        return pipe, False, {}, baseline_score, 0.0, duration

    best_idx = int(search.best_index_)
    tuned_std = float(search.cv_results_["std_test_score"][best_idx])
    clean_params = {
        k.removeprefix("model__"): _to_python_scalar(v) for k, v in search.best_params_.items()
    }
    return search.best_estimator_, True, clean_params, float(search.best_score_), tuned_std, duration


def _compute_feature_importances(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scoring: str,
    top_n: int = 10,
) -> list[FeatureImportance]:
    """Compute leak-free permutation importance on the held-out test split."""
    if len(X_test) < 5 or X_test.shape[1] == 0:
        return []
    try:
        perm = permutation_importance(
            pipeline,
            X_test,
            y_test,
            scoring=scoring,
            n_repeats=5,
            random_state=42,
            n_jobs=-1,
        )
    except Exception:
        return []

    items = [
        FeatureImportance(feature=str(col), importance=float(imp))
        for col, imp in zip(X_test.columns, perm.importances_mean)
    ]
    items.sort(key=lambda item: item.importance, reverse=True)
    return items[:top_n]


def select_and_train(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor: ColumnTransformer,
    task_override: str | None = None,
    model_choice: str = "auto",
) -> TrainingResult:
    """Split data, benchmark candidates, auto-tune the winner, evaluate, and refit on full data."""
    task = detect_task(y, override=task_override)
    balanced_weights = task == "classification" and _is_imbalanced(y)
    candidates = get_candidate_models(task, model_choice=model_choice, balanced=balanced_weights)

    # Stratify classification splits when every class has at least 2 samples
    stratify = None
    if task == "classification" and y.value_counts().min() >= 2:
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    # Choose a safe number of CV folds even on small datasets
    if task == "classification":
        cv_folds = max(2, min(5, int(y_train.value_counts().min())))
        scoring = "f1_weighted"
    else:
        cv_folds = max(2, min(5, len(X_train)))
        scoring = "r2"

    leaderboard: list[ModelScore] = []
    pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("model", estimator),
            ]
        )
        start = time.perf_counter()
        scores = cross_val_score(pipe, X_train, y_train, cv=cv_folds, scoring=scoring)
        duration = time.perf_counter() - start

        leaderboard.append(
            ModelScore(
                name=name,
                cv_mean=float(np.mean(scores)),
                cv_std=float(np.std(scores)),
                duration_sec=duration,
            )
        )
        pipelines[name] = pipe

    # Rank highest CV score first
    leaderboard.sort(key=lambda item: item.cv_mean, reverse=True)
    best_entry = leaderboard[0]
    best_name = best_entry.name
    best_pipeline = pipelines[best_name]

    # Stage 2: auto-tune the winning model and keep only if CV improves
    best_pipeline, tuned, best_params, tuned_mean, tuned_std, tune_dur = _auto_tune_winner(
        pipe=best_pipeline,
        task=task,
        model_name=best_name,
        X_train=X_train,
        y_train=y_train,
        cv_folds=cv_folds,
        scoring=scoring,
        baseline_score=best_entry.cv_mean,
    )
    if tuned:
        best_entry.cv_mean = tuned_mean
        best_entry.cv_std = tuned_std
        best_entry.duration_sec += tune_dur

    # Fit on training split and evaluate on the held-out test set
    best_pipeline.fit(X_train, y_train)
    preds = best_pipeline.predict(X_test)

    if task == "classification":
        test_metrics = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "f1_weighted": float(f1_score(y_test, preds, average="weighted")),
        }
        if y.nunique(dropna=True) == 2:
            try:
                if hasattr(best_pipeline, "predict_proba"):
                    y_scores = best_pipeline.predict_proba(X_test)[:, 1]
                elif hasattr(best_pipeline, "decision_function"):
                    y_scores = best_pipeline.decision_function(X_test)
                else:
                    y_scores = None
                if y_scores is not None:
                    test_metrics["roc_auc"] = float(roc_auc_score(y_test, y_scores))
            except Exception:
                pass
    else:
        test_metrics = {
            "r2": float(r2_score(y_test, preds)),
            "rmse": float(root_mean_squared_error(y_test, preds)),
            "mae": float(mean_absolute_error(y_test, preds)),
        }

    feature_importances = _compute_feature_importances(
        pipeline=best_pipeline,
        X_test=X_test,
        y_test=y_test,
        scoring=scoring,
    )

    # Refit the winning pipeline on 100% of available data before saving
    best_pipeline.fit(X, y)

    return TrainingResult(
        task=task,
        cv_metric=scoring,
        best_model_name=best_name,
        best_pipeline=best_pipeline,
        leaderboard=leaderboard,
        test_metrics=test_metrics,
        balanced_weights=balanced_weights,
        tuned=tuned,
        best_params=best_params,
        feature_importances=feature_importances,
    )