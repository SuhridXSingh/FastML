from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from fastml.artifacts import (
    get_default_db_path,
    get_run_history,
    load_model,
    log_run_to_db,
    resolve_output_paths,
    save_model,
    save_report,
    resolve_prediction_path,
)
from fastml.eda import generate_eda_plots
from fastml.loader import load_dataset
from fastml.preprocessor import build_preprocessor, prepare_features_and_target
from fastml.selector import select_and_train

HELP_EPILOG = """
[bold cyan]Quick Examples:[/bold cyan]
  [dim]# 1. Local file (CSV, TSV, JSON, Excel, Parquet, SQLite)[/dim]
  fastml train -d housing.csv -t price

  [dim]# 2. Online REST API / URL (JSON or CSV)[/dim]
  fastml train -d https://example.com/api/houses.json -t price

  [dim]# 3. PostgreSQL / MySQL / any SQL database[/dim]
  fastml train -d postgresql://user:pass@localhost:5432/mydb --table houses -t price
  fastml train -d sqlite:///local.db -q "SELECT * FROM houses WHERE year >= 2020" -t price

  [dim]# 4. Predict on new unseen data[/dim]
  fastml predict -m artifacts/model.joblib -d new_houses.csv -o predictions.csv

[bold cyan]Optional Data Connectors:[/bold cyan]
  Postgres:  pip install "fastml-cli\\[postgres]"
  MySQL:     pip install "fastml-cli\\[mysql]"
  Excel:     pip install "fastml-cli\\[excel]"
  Parquet:   pip install "fastml-cli\\[parquet]"
  All:       pip install "fastml-cli\\[all]"
"""

app = typer.Typer(
    name="fastml",
    help="FastML: Automated end-to-end tabular ML from the command line.",
    epilog=HELP_EPILOG,
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()


@app.command()
def train(
    data: str = typer.Option(..., "--data", "-d", help="File path, HTTP/HTTPS URL, or SQL connection URI."),
    target: str = typer.Option(..., "--target", "-t", help="Name of the target column to predict."),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Output directory or model file path (.joblib/.pkl). Defaults to artifacts/<target>_<timestamp>/.",
    ),
    task: Optional[str] = typer.Option(None, "--task", help="Force task type: 'classification' or 'regression'."),
    model: str = typer.Option("auto", "--model", "-m", help="Model alias or 'auto' for automatic selection."),
    fmt: str = typer.Option("joblib", "--format", "-f", help="Model save format: 'joblib' or 'pickle'."),
    table: Optional[str] = typer.Option(None, "--table", help="Table name (for SQL databases)."),
    query: Optional[str] = typer.Option(None, "--query", "-q", help="Custom SQL query (for SQL databases)."),
    eda: bool = typer.Option(False, "--eda", help="Generate EDA plots alongside training."),
) -> None:
    """Auto-preprocess data, benchmark models via cross-validation, and save the best pipeline."""
    console.print(Panel.fit("[bold cyan]FastML[/bold cyan] — Automated Tabular ML", border_style="cyan"))

    try:
        df = load_dataset(data, table=table, query=query)
    except Exception as exc:
        console.print(f"[bold red]Error loading data:[/bold red] {exc}")
        raise typer.Exit(code=1)

    if target not in df.columns:
        console.print(
            f"[bold red]Target column '{target}' not found.[/bold red]\n"
            f"Available columns: {', '.join(df.columns)}"
        )
        raise typer.Exit(code=1)

    try:
        out_dir, model_path = resolve_output_paths(out=out, target=target, fmt=fmt)
    except ValueError as exc:
        console.print(f"[bold red]Invalid output configuration:[/bold red] {exc}")
        raise typer.Exit(code=1)

    try:
        X, y, dropped_cols, dropped_rows = prepare_features_and_target(df, target)
        preprocessor, prep_summary = build_preprocessor(X, dropped_cols, dropped_rows)

        with console.status("[bold green]Benchmarking candidate models via cross-validation...[/bold green]"):
            result = select_and_train(
                X=X,
                y=y,
                preprocessor=preprocessor,
                task_override=task,
                model_choice=model,
            )
    except Exception as exc:
        console.print(f"[bold red]Training failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    # 1. Dataset & Preprocessing Summary
    summary = Table(title="Dataset & Preprocessing", show_header=False)
    summary.add_column("Property", style="bold cyan")
    summary.add_column("Value")
    summary.add_row("Source", data)
    summary.add_row("Rows × Features", f"{len(X)} rows × {X.shape[1]} usable features")
    summary.add_row("Detected Task", f"[bold]{result.task.capitalize()}[/bold]")
    if result.balanced_weights:
        summary.add_row("Class Imbalance", "Auto-enabled class_weight='balanced'")
    if result.tuned and result.best_params:
        params_str = ", ".join(f"{k}={v}" for k, v in result.best_params.items())
        summary.add_row("Auto-Tuned Params", params_str)
    summary.add_row(
        "Numeric / Categorical / Datetime",
        f"{len(prep_summary.numeric_cols)} / {len(prep_summary.categorical_cols)} / {len(prep_summary.datetime_cols)}",
    )
    if prep_summary.dropped_cols:
        summary.add_row("Dropped Columns", ", ".join(prep_summary.dropped_cols))
    if prep_summary.dropped_target_rows:
        summary.add_row("Dropped Target NaNs", str(prep_summary.dropped_target_rows))
    console.print(summary)

    # 2. Model Leaderboard
    lb_table = Table(title=f"Cross-Validation Leaderboard ({result.cv_metric})")
    lb_table.add_column("Rank", justify="right", style="cyan")
    lb_table.add_column("Model", style="bold")
    lb_table.add_column("CV Score (Mean ± Std)", justify="right")
    lb_table.add_column("Time (s)", justify="right", style="dim")

    for idx, entry in enumerate(result.leaderboard, start=1):
        if idx == 1:
            tuned_tag = " (tuned)" if result.tuned else ""
            name_display = f"[bold green]★ {entry.name}{tuned_tag}[/bold green]"
        else:
            name_display = entry.name
        lb_table.add_row(
            str(idx),
            name_display,
            f"{entry.cv_mean:.4f} ± {entry.cv_std:.4f}",
            f"{entry.duration_sec:.2f}s",
        )
    console.print(lb_table)

    # 3. Held-Out Test Set Metrics
    metrics_table = Table(title=f"Held-Out Test Metrics ({result.best_model_name})", show_header=False)
    metrics_table.add_column("Metric", style="bold magenta")
    metrics_table.add_column("Score", justify="right")
    for metric_name, value in result.test_metrics.items():
        metrics_table.add_row(metric_name, f"{value:.4f}")
    console.print(metrics_table)

    # 3b. Top Feature Importances
    if result.feature_importances:
        fi_table = Table(title="Top Feature Importances (Permutation)")
        fi_table.add_column("Rank", justify="right", style="cyan")
        fi_table.add_column("Feature", style="bold")
        fi_table.add_column("Importance", justify="right")
        for idx, item in enumerate(result.feature_importances[:8], start=1):
            fi_table.add_row(str(idx), item.feature, f"{item.importance:.4f}")
        console.print(fi_table)

    # 4. Save Artifacts & Log Run
    model_path = save_model(result.best_pipeline, model_path=model_path)
    report_path = save_report(
        out_dir=out_dir,
        source=data,
        target=target,
        result=result,
        prep_summary=prep_summary,
        model_path=model_path,
    )
    db_path = log_run_to_db(source=data, target=target, result=result, model_path=model_path)

    console.print(f"[bold green]✓ Saved model:[/bold green] {model_path}")
    console.print(f"[bold green]✓ Saved report:[/bold green] {report_path}")
    console.print(f"[bold green]✓ Logged run:[/bold green] {db_path}")

    # 5. Optional EDA Plots
    if eda:
        with console.status("[bold cyan]Generating EDA plots...[/bold cyan]"):
            plots = generate_eda_plots(df, target=target, task=result.task, out_dir=out_dir)
        for plot_path in plots:
            console.print(f"[bold cyan]✓ Saved EDA plot:[/bold cyan] {plot_path}")


@app.command()
def predict(
    model: Path = typer.Option(..., "--model", "-m", help="Path to a saved .joblib or .pkl pipeline."),
    data: str = typer.Option(..., "--data", "-d", help="File path, HTTP/HTTPS URL, or SQL connection URI."),
    out: Optional[Path] = typer.Option(
        None,
        "--out",
        "-o",
        help="Output CSV file or folder (default: auto-named file in predictions/).",
    ),
    table: Optional[str] = typer.Option(None, "--table", help="Table name (for SQL databases)."),
    query: Optional[str] = typer.Option(None, "--query", "-q", help="Custom SQL query (for SQL databases)."),
) -> None:
    """Run predictions on new data using a saved FastML pipeline."""
    console.print(Panel.fit("[bold cyan]FastML[/bold cyan] — Inference", border_style="cyan"))

    try:
        pipeline = load_model(model)
        df = load_dataset(data, table=table, query=query)
        preds = pipeline.predict(df)
    except Exception as exc:
        console.print(f"[bold red]Prediction failed:[/bold red] {exc}")
        raise typer.Exit(code=1)

    out_path = resolve_prediction_path(out)
    output_df = df.copy()
    output_df["prediction"] = preds
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(out_path, index=False)

    console.print(f"[bold green]✓ Generated {len(preds)} predictions -> {out_path}[/bold green]")

@app.command()
def history(
    limit: int = typer.Option(15, "--limit", "-n", help="Maximum number of recent runs to display."),
) -> None:
    """Display past FastML training runs stored in your local history."""
    runs = get_run_history(limit=limit)
    db_path = get_default_db_path()

    if not runs:
        console.print(f"[yellow]No training runs recorded yet.[/yellow] [dim](DB: {db_path})[/dim]")
        return

    table = Table(title=f"FastML Training History (Last {len(runs)} Runs)")
    table.add_column("ID", justify="right", style="cyan")
    table.add_column("Date (UTC)", style="dim")
    table.add_column("Source", max_width=28, overflow="ellipsis")
    table.add_column("Target", style="magenta")
    table.add_column("Task")
    table.add_column("Best Model", style="bold green")
    table.add_column("CV Score", justify="right")
    table.add_column("Test Metrics")

    for run in runs:
        short_date = run["timestamp"][:19].replace("T", " ")
        metrics_str = ", ".join(f"{k}={v:.3f}" for k, v in run["test_metrics"].items())
        table.add_row(
            str(run["id"]),
            short_date,
            run["source"],
            run["target"],
            run["task"],
            run["best_model"],
            f"{run['best_cv_score']:.4f} ({run['cv_metric']})",
            metrics_str,
        )

    console.print(table)
    console.print(f"[dim]History DB: {db_path}[/dim]")


if __name__ == "__main__":
    app()