from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def generate_eda_plots(df: pd.DataFrame, target: str, task: str, out_dir: Path) -> list[Path]:
    """Generate and save EDA plots (target distribution, correlations, missing values)."""
    eda_dir = out_dir / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    saved_plots: list[Path] = []

    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    if task == "classification":
        sns.countplot(data=df, x=target, ax=ax, hue=target, legend=False)
        ax.tick_params(axis="x", rotation=30)
    else:
        sns.histplot(df[target].dropna(), kde=True, ax=ax)
    ax.set_title(f"Target Distribution: {target}")
    target_path = eda_dir / "target_distribution.png"
    fig.tight_layout()
    fig.savefig(target_path, dpi=150)
    plt.close(fig)
    saved_plots.append(target_path)

    # 2. Numeric Correlation Heatmap (only if >= 2 numeric columns)
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] >= 2:
        corr = numeric_df.corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, annot=numeric_df.shape[1] <= 12, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_title("Numeric Feature Correlation Heatmap")
        corr_path = eda_dir / "correlation_heatmap.png"
        fig.tight_layout()
        fig.savefig(corr_path, dpi=150)
        plt.close(fig)
        saved_plots.append(corr_path)

    # 3. Missing Values Bar Chart (only if missing values exist)
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=missing.values, y=missing.index, ax=ax)
        ax.set_title("Missing Values by Column")
        ax.set_xlabel("Missing Count")
        missing_path = eda_dir / "missing_values.png"
        fig.tight_layout()
        fig.savefig(missing_path, dpi=150)
        plt.close(fig)
        saved_plots.append(missing_path)

    return saved_plots