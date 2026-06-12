import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scaler:
    mean: float
    std: float

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


def _parse_price(value: str) -> float:
    return float(str(value).replace(",", ""))


def load_spy_prices(raw_data_dir: Union[str, Path]) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(raw_data_dir).glob("*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            required = {"Date", "Price", "Open", "High", "Low"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"{path} is missing required columns: {required}")
            for row in reader:
                rows.append(
                    {
                        "date": datetime.strptime(row["Date"], "%m/%d/%Y"),
                        "price": _parse_price(row["Price"]),
                        "open": _parse_price(row["Open"]),
                        "high": _parse_price(row["High"]),
                        "low": _parse_price(row["Low"]),
                        "source": path.name,
                    }
                )
    if not rows:
        raise FileNotFoundError(f"No CSV files found in {raw_data_dir}")
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    if df["date"].duplicated().any():
        dupes = df.loc[df["date"].duplicated(), "date"].dt.strftime("%Y-%m-%d").tolist()[:10]
        raise ValueError(f"Duplicate dates found after stitching: {dupes}")
    if (df[["price", "open", "high", "low"]] <= 0).any().any():
        raise ValueError("Non-positive OHLC price found.")
    df["log_return"] = np.log(df["price"]).diff()
    df["pct_return"] = df["price"].pct_change()
    return df.dropna(subset=["log_return"]).reset_index(drop=True)


def diagnostics(df: pd.DataFrame) -> dict:
    gaps = df["date"].diff().dt.days.dropna()
    max_gap_idx = gaps.idxmax()
    abs_ret = df["log_return"].abs()
    max_ret_idx = abs_ret.idxmax()
    suspicious = df.loc[abs_ret > 0.25, ["date", "log_return", "price"]]
    return {
        "rows": int(len(df)),
        "start_date": df["date"].min().strftime("%Y-%m-%d"),
        "end_date": df["date"].max().strftime("%Y-%m-%d"),
        "duplicate_dates": int(df["date"].duplicated().sum()),
        "max_calendar_gap_days": int(gaps.max()),
        "date_after_max_gap": df.loc[max_gap_idx, "date"].strftime("%Y-%m-%d"),
        "max_abs_log_return": float(abs_ret.max()),
        "date_of_max_abs_log_return": df.loc[max_ret_idx, "date"].strftime("%Y-%m-%d"),
        "suspicious_abs_log_returns_gt_25pct": suspicious.assign(date=suspicious["date"].dt.strftime("%Y-%m-%d")).to_dict("records"),
    }


def fit_scaler(df: pd.DataFrame, start: str, end: Optional[str]) -> Scaler:
    mask = _date_mask(df, start, end)
    values = df.loc[mask, "log_return"].to_numpy(dtype=np.float32)
    std = float(values.std(ddof=1))
    if std <= 0:
        raise ValueError("Training return standard deviation is non-positive.")
    return Scaler(mean=float(values.mean()), std=std)


def _date_mask(df: pd.DataFrame, start: str, end: Optional[str]) -> pd.Series:
    start_ts = pd.Timestamp(start)
    mask = df["date"] >= start_ts
    if end is not None:
        mask &= df["date"] <= pd.Timestamp(end)
    return mask


def make_generation_windows(df: pd.DataFrame, start: str, end: Optional[str], scaler: Scaler, length: int) -> np.ndarray:
    returns = df["log_return"].to_numpy(dtype=np.float32)
    std_returns = scaler.transform(returns).astype(np.float32)
    dates = df["date"].to_numpy()
    x = []
    for i in range(length - 1, len(df)):
        end_date = pd.Timestamp(dates[i])
        if end_date < pd.Timestamp(start) or (end is not None and end_date > pd.Timestamp(end)):
            continue
        x.append(std_returns[i - length + 1 : i + 1])
    return np.asarray(x, dtype=np.float32)[:, None, :]


def make_supervised_windows(
    df: pd.DataFrame,
    start: str,
    end: Optional[str],
    scaler: Scaler,
    context_length: int,
    horizon: int,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    returns = df["log_return"].to_numpy(dtype=np.float32)
    std_returns = scaler.transform(returns).astype(np.float32)
    dates = df["date"].to_numpy()
    x, y, out_dates = [], [], []
    last_context_end = len(df) - horizon - 1
    for i in range(context_length - 1, last_context_end + 1):
        input_end = pd.Timestamp(dates[i])
        target_end = pd.Timestamp(dates[i + horizon])
        if input_end < pd.Timestamp(start):
            continue
        if end is not None and target_end > pd.Timestamp(end):
            continue
        future = returns[i + 1 : i + 1 + horizon]
        rv = np.sqrt(252.0 / horizon * np.sum(future**2))
        x.append(std_returns[i - context_length + 1 : i + 1])
        y.append(np.log(epsilon + rv))
        out_dates.append(input_end.strftime("%Y-%m-%d"))
    return (
        np.asarray(x, dtype=np.float32)[:, :, None],
        np.asarray(y, dtype=np.float32),
        np.asarray(out_dates),
    )


def make_return_forecast_windows(
    df: pd.DataFrame,
    start: str,
    end: Optional[str],
    scaler: Scaler,
    context_length: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    returns = df["log_return"].to_numpy(dtype=np.float32)
    std_returns = scaler.transform(returns).astype(np.float32)
    dates = df["date"].to_numpy()
    x, y, out_dates = [], [], []
    last_context_end = len(df) - horizon - 1
    for i in range(context_length - 1, last_context_end + 1):
        input_end = pd.Timestamp(dates[i])
        target_end = pd.Timestamp(dates[i + horizon])
        if input_end < pd.Timestamp(start):
            continue
        if end is not None and target_end > pd.Timestamp(end):
            continue
        x.append(std_returns[i - context_length + 1 : i + 1])
        y.append(std_returns[i + 1 : i + 1 + horizon])
        out_dates.append(input_end.strftime("%Y-%m-%d"))
    return (
        np.asarray(x, dtype=np.float32)[:, :, None],
        np.asarray(y, dtype=np.float32),
        np.asarray(out_dates),
    )


def save_data_summary(df: pd.DataFrame, out_path: Union[str, Path]) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(diagnostics(df), f, indent=2)
