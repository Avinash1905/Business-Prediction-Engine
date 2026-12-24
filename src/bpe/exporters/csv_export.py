"""CSV exporter with deterministic columns and spreadsheet-injection protection."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _escape_cell(value: Any, prevent_formula_injection: bool, float_precision: int) -> str:
    """Format a single CSV cell value safely."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.{float_precision}f}"
    text = str(value)
    if prevent_formula_injection and text and text[0] in _FORMULA_PREFIXES:
        return f"'{text}"
    return text


def infer_columns(rows: Sequence[Mapping[str, Any]]) -> List[str]:
    """Collect column names in stable sorted order across heterogeneous rows."""
    cols: set[str] = set()
    for row in rows:
        cols.update(str(k) for k in row.keys())
    return sorted(cols)


def export_csv_rows(
    rows: Sequence[Mapping[str, Any]],
    columns: Optional[Sequence[str]] = None,
    delimiter: str = ",",
    prevent_formula_injection: bool = True,
    float_precision: int = 4,
    include_header: bool = True,
) -> str:
    """Serialize mapping records into an RFC 4180 CSV string."""
    header = list(columns) if columns is not None else infer_columns(rows)
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=delimiter, lineterminator="\n")
    if include_header and header:
        writer.writerow(header)

    for row in rows:
        writer.writerow(
            [
                _escape_cell(row.get(col), prevent_formula_injection, float_precision)
                for col in header
            ]
        )
    return buffer.getvalue()


def export_forecast_csv(
    periods: Sequence[str],
    point: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> str:
    """Export forecast horizon rows into a canonical CSV table."""
    if not (len(periods) == len(point) == len(lower) == len(upper)):
        raise ValueError("periods, point, lower, and upper must have equal length")
    rows = [
        {"period": p, "point_forecast": y, "lower_bound": lo, "upper_bound": hi}
        for p, y, lo, hi in zip(periods, point, lower, upper)
    ]
    return export_csv_rows(
        rows,
        columns=["period", "point_forecast", "lower_bound", "upper_bound"],
    )


def write_csv_file(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    columns: Optional[Sequence[str]] = None,
) -> Path:
    """Write CSV content to disk with UTF-8 encoding."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(export_csv_rows(rows, columns=columns), encoding="utf-8")
    return target
