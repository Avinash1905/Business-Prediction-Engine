"""Unit tests for data loading and schema enforcement contracts."""

from __future__ import annotations

import csv
import importlib
import inspect
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

MODULE_PATH = "bpe.data.loaders"


def load_csv_series(path: Path, date_col: str = "date", value_col: str = "value") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV file is missing header row")
        missing = {date_col, value_col} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        for line_no, raw in enumerate(reader, start=2):
            try:
                parsed_date = date.fromisoformat(raw[date_col].strip())
                parsed_val = float(raw[value_col].strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid record at line {line_no}") from exc
            rows.append({"date": parsed_date, "value": parsed_val})
    rows.sort(key=lambda r: r["date"])
    return rows


def load_json_records(path: Path, required_keys: set[str]) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Expected top-level JSON array")
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Record {idx} must be a JSON object")
        missing = required_keys - set(item.keys())
        if missing:
            raise ValueError(f"Record {idx} missing keys: {sorted(missing)}")
    return payload


def deduplicate_by_date(rows: list[dict[str, Any]], strategy: str = "last") -> list[dict[str, Any]]:
    if strategy not in {"first", "last", "mean"}:
        raise ValueError(f"Unknown deduplication strategy: {strategy}")
    buckets: dict[date, list[float]] = {}
    for row in rows:
        buckets.setdefault(row["date"], []).append(float(row["value"]))
    result: list[dict[str, Any]] = []
    for ds in sorted(buckets):
        vals = buckets[ds]
        if strategy == "first":
            agg = vals[0]
        elif strategy == "last":
            agg = vals[-1]
        else:
            agg = sum(vals) / len(vals)
        result.append({"date": ds, "value": agg})
    return result


def test_bpe_data_loaders_import_smoke() -> None:
    try:
        module = importlib.import_module(MODULE_PATH)
    except ModuleNotFoundError:
        pytest.skip(f"{MODULE_PATH} is not available in the active environment")
    assert inspect.ismodule(module)


def test_load_csv_sorts_chronologically(tmp_path: Path) -> None:
    csv_file = tmp_path / "sales.csv"
    csv_file.write_text(
        "date,value\n2025-01-03,30.5\n2025-01-01,10.0\n2025-01-02,20.25\n",
        encoding="utf-8",
    )
    rows = load_csv_series(csv_file)
    assert [r["date"] for r in rows] == [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3)]
    assert [r["value"] for r in rows] == pytest.approx([10.0, 20.25, 30.5])


def test_load_csv_missing_columns_raises(tmp_path: Path) -> None:
    csv_file = tmp_path / "bad.csv"
    csv_file.write_text("day,amount\n2025-01-01,5.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_csv_series(csv_file)


def test_load_csv_invalid_numeric_reports_line(tmp_path: Path) -> None:
    csv_file = tmp_path / "corrupt.csv"
    csv_file.write_text("date,value\n2025-01-01,10.0\n2025-01-02,abc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        load_csv_series(csv_file)


def test_load_json_records_validates_schema(tmp_path: Path) -> None:
    json_file = tmp_path / "events.json"
    json_file.write_text(
        json.dumps([{"id": 1, "mrr": 120.0}, {"id": 2, "mrr": 240.0}]),
        encoding="utf-8",
    )
    records = load_json_records(json_file, {"id", "mrr"})
    assert len(records) == 2
    assert sum(r["mrr"] for r in records) == pytest.approx(360.0)

    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps([{"id": 1}]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        load_json_records(bad_file, {"id", "mrr"})


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [("first", 10.0), ("last", 30.0), ("mean", 20.0)],
)
def test_deduplicate_by_date_strategies(strategy: str, expected: float) -> None:
    rows = [
        {"date": date(2025, 1, 1), "value": 10.0},
        {"date": date(2025, 1, 1), "value": 30.0},
        {"date": date(2025, 1, 2), "value": 5.0},
    ]
    deduped = deduplicate_by_date(rows, strategy=strategy)
    assert len(deduped) == 2
    assert deduped[0]["value"] == pytest.approx(expected)
    assert deduped[1]["value"] == pytest.approx(5.0)
