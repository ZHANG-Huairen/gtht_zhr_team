from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EPS = 1e-8
KNOWN_HEADER_FIXES = {
    "BidVolum5": "BidVolume5",
    "AskVolum5": "AskVolume5",
}


def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_output_dirs(root: Path | str) -> dict[str, Path]:
    root = ensure_dir(root)
    structure = {
        "root": root,
        "features": ensure_dir(root / "features"),
        "models": ensure_dir(root / "models"),
        "preds": ensure_dir(root / "preds"),
        "reports": ensure_dir(root / "reports"),
        "plots": ensure_dir(root / "plots"),
    }
    return structure


def save_json(path: Path | str, payload: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_fallback),
        encoding="utf-8",
    )


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _json_fallback(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


def safe_divide(
    numerator: pd.Series | np.ndarray | float,
    denominator: pd.Series | np.ndarray | float,
    fill_value: float = 0.0,
) -> pd.Series:
    num = pd.Series(numerator, copy=False)
    den = pd.Series(denominator, index=num.index, copy=False)
    result = (num / den.where(den.abs() > EPS)).replace([np.inf, -np.inf], np.nan)
    return result.fillna(fill_value)


def compute_ic(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    truth = pd.Series(y_true, copy=False)
    pred = pd.Series(y_pred, index=truth.index, copy=False)
    mask = truth.notna() & pred.notna() & np.isfinite(truth) & np.isfinite(pred)
    if mask.sum() < 2:
        return 0.0
    truth = truth[mask]
    pred = pred[mask]
    if truth.std(ddof=0) < EPS or pred.std(ddof=0) < EPS:
        return 0.0
    return float(np.corrcoef(truth, pred)[0, 1])


def time_to_components(time_values: pd.Series | np.ndarray) -> pd.DataFrame:
    time_series = pd.Series(time_values, copy=False).astype(int)
    hour = time_series // 10_000_000
    minute = (time_series // 100_000) % 100
    second = (time_series // 1_000) % 100
    millisecond = time_series % 1_000
    return pd.DataFrame(
        {
            "hour": hour.astype(int),
            "minute": minute.astype(int),
            "second": second.astype(int),
            "millisecond": millisecond.astype(int),
        },
        index=time_series.index,
    )


def time_to_millis(time_values: pd.Series | np.ndarray) -> pd.Series:
    components = time_to_components(time_values)
    millis = (
        ((components["hour"] * 60 + components["minute"]) * 60 + components["second"])
        * 1_000
        + components["millisecond"]
    )
    return millis.astype(int)


def build_session_id(time_values: pd.Series | np.ndarray, gap_ms: int = 60_000) -> pd.Series:
    millis = time_to_millis(time_values)
    return (millis.diff().fillna(0) > gap_ms).cumsum().astype(int)


def build_time_bucket(time_values: pd.Series | np.ndarray) -> pd.Categorical:
    components = time_to_components(time_values)
    minutes = components["hour"] * 60 + components["minute"] + components["second"] / 60.0
    bins = [570, 600, 630, 660, 690, 780, 810, 840, 870, 901]
    labels = [
        "09:30-10:00",
        "10:00-10:30",
        "10:30-11:00",
        "11:00-11:30",
        "11:30-13:00",
        "13:00-13:30",
        "13:30-14:00",
        "14:00-14:30",
        "14:30-15:00",
    ]
    return pd.cut(minutes, bins=bins, labels=labels, right=False, include_lowest=True)
