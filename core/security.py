"""Input validation, HTML escaping, and CSV-injection sanitization helpers."""

import html
import re

import pandas as pd

_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_text(value: str, max_length: int = 200, default: str = "") -> str:
    """Strip control characters, collapse whitespace, and enforce max length."""
    if not isinstance(value, str):
        return default
    cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return default
    return cleaned[:max_length]


def escape_html(value: str) -> str:
    """Escape HTML special characters before rendering in markup."""
    return html.escape(str(value), quote=True)


def sanitize_csv_cell(value: object) -> object:
    """Neutralize spreadsheet formula injection (CWE-1236) in exported CSV cells."""
    if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of DataFrame with string columns neutralized against CSV injection."""
    if df.empty:
        return df
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(sanitize_csv_cell)
    return out
