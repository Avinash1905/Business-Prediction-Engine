"""CSV, JSONL, and SQLite dataset loaders and writers using Python stdlib."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

from bpe.core.exceptions import DataIngestionError, ResourceNotFoundError
from bpe.core.models import Dataset
from bpe.data.base import DataConnector

_NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})


def coerce_scalar(value: Any, *, null_tokens: frozenset[str] = _NULL_TOKENS) -> Any:
    """Coerce raw string tokens into ``None``, ``bool``, ``int``, ``float``, or ``str``."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if stripped.lower() in null_tokens:
        return None
    if stripped.lower() == "true":
        return True
    if stripped.lower() == "false":
        return False
    try:
        return int(stripped)
    except ValueError:
        pass
    try:
        return float(stripped)
    except ValueError:
        return stripped


class CSVLoader(DataConnector):
    """Load delimited text files into a ``Dataset`` with optional type inference."""

    source_type = "csv"

    def __init__(
        self,
        path: str | Path,
        *,
        delimiter: str = ",",
        encoding: str = "utf-8",
        infer_types: bool = True,
        name: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.delimiter = delimiter
        self.encoding = encoding
        self.infer_types = infer_types
        self.name = name or self.path.stem

    def health_check(self) -> bool:
        return self.path.is_file()

    def load(self) -> Dataset:
        if not self.path.is_file():
            raise ResourceNotFoundError(
                f"CSV file not found: {self.path}",
                context={"path": str(self.path)},
            )
        try:
            with self.path.open("r", encoding=self.encoding, newline="") as handle:
                reader = csv.DictReader(handle, delimiter=self.delimiter)
                columns = list(reader.fieldnames or [])
                rows: list[dict[str, Any]] = []
                for raw_row in reader:
                    if self.infer_types:
                        rows.append({col: coerce_scalar(raw_row.get(col)) for col in columns})
                    else:
                        rows.append({col: raw_row.get(col) for col in columns})
        except OSError as exc:
            raise DataIngestionError(
                f"Failed to read CSV file {self.path}: {exc}",
                context={"path": str(self.path)},
                cause=exc,
            ) from exc
        return Dataset(
            columns=columns,
            rows=rows,
            name=self.name,
            metadata={"path": str(self.path), "format": "csv"},
        )


class JSONLLoader(DataConnector):
    """Load newline-delimited JSON objects into a ``Dataset``."""

    source_type = "jsonl"

    def __init__(
        self,
        path: str | Path,
        *,
        encoding: str = "utf-8",
        skip_blank: bool = True,
        name: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.encoding = encoding
        self.skip_blank = skip_blank
        self.name = name or self.path.stem

    def health_check(self) -> bool:
        return self.path.is_file()

    def load(self) -> Dataset:
        if not self.path.is_file():
            raise ResourceNotFoundError(
                f"JSONL file not found: {self.path}",
                context={"path": str(self.path)},
            )
        records: list[dict[str, Any]] = []
        try:
            with self.path.open("r", encoding=self.encoding) as handle:
                for line_no, line in enumerate(handle, start=1):
                    text = line.strip()
                    if not text:
                        if self.skip_blank:
                            continue
                        raise ValueError(f"Unexpected blank line at line {line_no}")
                    obj = json.loads(text)
                    if not isinstance(obj, Mapping):
                        raise ValueError(f"Line {line_no} is not a JSON object")
                    records.append(dict(obj))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise DataIngestionError(
                f"Failed to parse JSONL file {self.path}: {exc}",
                context={"path": str(self.path)},
                cause=exc,
            ) from exc
        return Dataset.from_records(
            records,
            name=self.name,
            metadata={"path": str(self.path), "format": "jsonl"},
        )


class SQLiteLoader(DataConnector):
    """Load tabular data from a SQLite database table or parameterized query."""

    source_type = "sqlite"

    def __init__(
        self,
        db_path: str | Path,
        *,
        query: str | None = None,
        table: str | None = None,
        params: Sequence[Any] = (),
        name: str | None = None,
    ) -> None:
        if not query and not table:
            raise ValueError("SQLiteLoader requires either 'query' or 'table'")
        self.db_path = Path(db_path)
        self.table = table
        self.query = query or f'SELECT * FROM "{table}"'
        self.params = tuple(params)
        self.name = name or table or self.db_path.stem

    def health_check(self) -> bool:
        return self.db_path.is_file()

    def load(self) -> Dataset:
        if not self.db_path.is_file():
            raise ResourceNotFoundError(
                f"SQLite database not found: {self.db_path}",
                context={"path": str(self.db_path)},
            )
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(self.query, self.params)
                columns = [desc[0] for desc in cursor.description] if cursor.description else []
                rows = [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as exc:
            raise DataIngestionError(
                f"SQLite query failed on {self.db_path}: {exc}",
                context={"path": str(self.db_path), "query": self.query},
                cause=exc,
            ) from exc
        return Dataset(
            columns=columns,
            rows=rows,
            name=self.name,
            metadata={"path": str(self.db_path), "format": "sqlite"},
        )


def save_csv(
    dataset: Dataset,
    path: str | Path,
    *,
    delimiter: str = ",",
    encoding: str = "utf-8",
) -> Path:
    """Persist a ``Dataset`` as a UTF-8 CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding=encoding, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=dataset.columns, delimiter=delimiter)
        writer.writeheader()
        for row in dataset.rows:
            writer.writerow({col: row.get(col) for col in dataset.columns})
    return target


def save_jsonl(dataset: Dataset, path: str | Path, *, encoding: str = "utf-8") -> Path:
    """Persist a ``Dataset`` as newline-delimited JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding=encoding) as handle:
        for row in dataset.rows:
            ordered = {col: row.get(col) for col in dataset.columns}
            handle.write(json.dumps(ordered, default=str, ensure_ascii=False) + "\n")
    return target


def _sqlite_type(values: Sequence[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "TEXT"
    if all(isinstance(v, bool) or isinstance(v, int) for v in non_null):
        return "INTEGER"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "REAL"
    return "TEXT"


def save_sqlite(
    dataset: Dataset,
    db_path: str | Path,
    *,
    table: str,
    if_exists: str = "replace",
) -> Path:
    """Write a ``Dataset`` to a SQLite table."""
    if if_exists not in {"replace", "append", "fail"}:
        raise ValueError(f"Unsupported if_exists mode: {if_exists!r}")
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    col_defs = ", ".join(
        f'"{col}" {_sqlite_type(dataset.column(col))}' for col in dataset.columns
    )
    quoted_cols = ", ".join(f'"{col}"' for col in dataset.columns)
    placeholders = ", ".join("?" for _ in dataset.columns)
    with sqlite3.connect(str(target)) as conn:
        if if_exists == "replace":
            conn.execute(f'DROP TABLE IF EXISTS "{table}"')
        elif if_exists == "fail":
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if exists:
                raise DataIngestionError(f"Table {table!r} already exists in {target}")
        conn.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({col_defs})')
        conn.executemany(
            f'INSERT INTO "{table}" ({quoted_cols}) VALUES ({placeholders})',
            [tuple(row.get(col) for col in dataset.columns) for row in dataset.rows],
        )
        conn.commit()
    return target


def infer_and_load(path: str | Path, **kwargs: Any) -> Dataset:
    """Select an appropriate loader by file suffix and return the loaded ``Dataset``."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".csv":
        return CSVLoader(target, **kwargs).load()
    if suffix in {".tsv"}:
        return CSVLoader(target, delimiter="\t", **kwargs).load()
    if suffix in {".jsonl", ".ndjson"}:
        return JSONLLoader(target, **kwargs).load()
    if suffix in {".db", ".sqlite", ".sqlite3"}:
        return SQLiteLoader(target, **kwargs).load()
    raise DataIngestionError(
        f"Unsupported dataset file extension: {suffix!r}",
        context={"path": str(target)},
    )


__all__ = [
    "CSVLoader",
    "JSONLLoader",
    "SQLiteLoader",
    "coerce_scalar",
    "infer_and_load",
    "save_csv",
    "save_jsonl",
    "save_sqlite",
]
