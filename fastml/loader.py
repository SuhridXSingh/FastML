import io
from pathlib import Path
import pandas as pd
import requests
from sqlalchemy import create_engine, inspect


def _load_from_sql(uri: str, table: str | None = None, query: str | None = None) -> pd.DataFrame:
    """Load data from any SQLAlchemy-supported database (Postgres, MySQL, SQLite, etc.)."""
    try:
        engine = create_engine(uri)
    except ModuleNotFoundError as exc:
        raise ImportError(
            f"Missing database driver ({exc.name}). "
            f"Install it first (e.g. 'pip install psycopg2-binary' for Postgres or 'pip install pymysql' for MySQL)."
        ) from exc

    with engine.connect() as conn:
        if query:
            return pd.read_sql_query(query, conn)

        if table is None:
            tables = inspect(engine).get_table_names()
            if not tables:
                raise ValueError("No tables found in the database.")
            table = tables[0]

        return pd.read_sql_table(table, conn)


def _normalize_json_payload(data: object) -> pd.DataFrame:
    """Normalize JSON arrays or enveloped REST payloads (e.g. {'data': [...]}) into a DataFrame."""
    if isinstance(data, dict):
        for key in ("data", "results", "items", "records", "rows", "entries", "values"):
            if isinstance(data.get(key), list):
                return pd.json_normalize(data[key])
        list_values = [v for v in data.values() if isinstance(v, list)]
        if len(list_values) == 1:
            return pd.json_normalize(list_values[0])
    return pd.json_normalize(data)


def _load_from_url(url: str) -> pd.DataFrame:
    """Load CSV or JSON data from an HTTP/HTTPS URL or REST API."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "").lower()
    if "json" in content_type or url.lower().endswith(".json"):
        return _normalize_json_payload(response.json())
    return pd.read_csv(io.StringIO(response.text))


def _load_from_file(path: Path, table: str | None = None, query: str | None = None) -> pd.DataFrame:
    """Load data from local tabular files."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix in {".db", ".sqlite", ".sqlite3"}:
        return _load_from_sql(f"sqlite:///{path.resolve()}", table=table, query=query)

    raise ValueError(
        f"Unsupported format '{suffix}'. Supported: .csv, .tsv, .json, .parquet, .xlsx, .db, URLs, or SQL URIs."
    )


def load_dataset(source: str, table: str | None = None, query: str | None = None) -> pd.DataFrame:
    """Universal dataset loader for local files, REST APIs, and SQL databases."""
    if source.startswith(("http://", "https://")):
        df = _load_from_url(source)
    elif "://" in source:
        df = _load_from_sql(source, table=table, query=query)
    else:
        df = _load_from_file(Path(source), table=table, query=query)

    if df.empty:
        raise ValueError("The loaded dataset is empty.")

    return df