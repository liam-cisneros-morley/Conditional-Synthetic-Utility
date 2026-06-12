import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.data.preprocess import fit_scaler, load_spy_prices, make_supervised_windows
from src.experiments.run_return_experiment import ProgressReporter
from src.experiments.run_realized_vol_fixed_ratio import (
    SOURCES,
    SYNTHETIC_SOURCES,
    balanced_counts,
    load_source_pools,
    maybe_limit,
    read_json,
    stable_offset,
    write_json,
)
from src.forecasting.train_eval import metrics, predict_forecaster, train_forecaster
from src.utils.config import ensure_dir, load_yaml
from src.utils.seeds import require_cuda, set_seed


def split_pair(config: dict, name: str) -> Tuple[str, Optional[str]]:
    start, end = config["splits"][name]
    return start, end


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def row_key(row: dict) -> tuple[str, str, int]:
    return (str(row["source"]), str(row["model"]), int(row["repeat_index"]))


def random_single_indices(pool_size: int, target_count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    replace = target_count > pool_size
    return rng.choice(pool_size, size=target_count, replace=replace).astype(np.int64)


def random_ensemble_members(pools: dict[str, dict], target_count: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    counts = balanced_counts(target_count, list(SOURCES.keys()))
    selected = {}
    for source, count in counts.items():
        replace = count > len(pools[source]["x"])
        selected[source] = rng.choice(len(pools[source]["x"]), size=count, replace=replace).astype(np.int64)
    return selected


def materialize_members(pools: dict[str, dict], members: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    xs = []
    ys = []
    counts = {}
    for source, idx in members.items():
        idx = np.asarray(idx, dtype=np.int64)
        counts[source] = int(len(idx))
        if len(idx):
            xs.append(pools[source]["x"][idx])
            ys.append(pools[source]["y"][idx])
    if not xs:
        raise ValueError("No synthetic samples selected.")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), counts


def add_source_counts(row: dict, counts: dict[str, int]) -> dict:
    total = sum(counts.values())
    out = dict(row)
    for source in SOURCES:
        count = int(counts.get(source, 0))
        out[f"num_{source}_synthetic"] = count
        out[f"fraction_{source}_synthetic"] = float(count / total) if total else 0.0
    return out


def make_repeat_row(
    cfg: dict,
    args,
    source: str,
    model_name: str,
    repeat_index: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    params: dict,
    counts: dict[str, int],
    epochs: int,
    device,
    early_stopping_patience: Optional[int],
    early_stopping_min_delta: float,
) -> dict:
    model, val_loss = train_forecaster(
        model_name,
        params,
        train_x,
        train_y,
        val_x,
        val_y,
        epochs,
        device,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
    )
    pred = predict_forecaster(model_name, model, test_x, device)
    row = {
        "experiment": "realized_vol_fixed_ratio_random_repeats",
        "base_run_name": args.base_run_name,
        "run_name": args.run_name,
        "profile": args.profile,
        "source": source,
        "model": model_name,
        "method": "random_synthetic",
        "repeat_index": int(repeat_index),
        "ratio": float(args.ratio),
        "num_synthetic": int(len(train_x) - args.final_real_count),
        "target": "forward_5d_log_realized_vol",
        "input_window": int(cfg["data"]["context_length"]),
        "output_window": int(cfg["data"]["horizon"]),
        "final_val_loss": float(val_loss),
        **metrics(test_y, pred),
    }
    return add_source_counts(row, counts)


def summarize(random_rows: list[dict], base_rows: list[dict]) -> list[dict]:
    random_df = pd.DataFrame(random_rows)
    base_df = pd.DataFrame(base_rows)
    real = base_df[base_df["method"] == "real_only"][["model", "mse", "rmse", "mae"]].rename(
        columns={"mse": "real_only_mse", "rmse": "real_only_rmse", "mae": "real_only_mae"}
    )
    utility = base_df[base_df["method"] == "utility_selected"][
        ["model", "source", "mse", "rmse", "mae", "final_val_loss"]
    ].rename(
        columns={
            "mse": "utility_mse",
            "rmse": "utility_rmse",
            "mae": "utility_mae",
            "final_val_loss": "utility_final_val_loss",
        }
    )
    grouped = (
        random_df.groupby(["model", "source"])
        .agg(
            random_mean_mse=("mse", "mean"),
            random_median_mse=("mse", "median"),
            random_std_mse=("mse", "std"),
            random_min_mse=("mse", "min"),
            random_max_mse=("mse", "max"),
            random_mean_rmse=("rmse", "mean"),
            random_mean_mae=("mae", "mean"),
            random_repeats=("mse", "count"),
        )
        .reset_index()
    )
    summary = grouped.merge(utility, on=["model", "source"], how="left").merge(real, on="model", how="left")
    summary["utility_minus_random_mean_mse"] = summary["utility_mse"] - summary["random_mean_mse"]
    summary["utility_minus_random_median_mse"] = summary["utility_mse"] - summary["random_median_mse"]
    summary["random_mean_minus_real_mse"] = summary["random_mean_mse"] - summary["real_only_mse"]
    summary["utility_minus_real_mse"] = summary["utility_mse"] - summary["real_only_mse"]
    summary["utility_beats_random_mean"] = summary["utility_mse"] < summary["random_mean_mse"]
    summary["utility_beats_real"] = summary["utility_mse"] < summary["real_only_mse"]
    summary["random_mean_beats_real"] = summary["random_mean_mse"] < summary["real_only_mse"]
    rows = []
    for row in summary.to_dict("records"):
        ranks = random_df[(random_df["model"] == row["model"]) & (random_df["source"] == row["source"])]["mse"]
        row["utility_random_percentile"] = float((ranks > row["utility_mse"]).mean())
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--profile", choices=["smoke", "pilot", "full"], default="full")
    parser.add_argument("--base-run-name", default="rv_001_fixed_ratio")
    parser.add_argument("--run-name", default="rv_001_fixed_ratio_random_repeats")
    parser.add_argument("--ratio", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    started_at = time.time()
    cfg = load_yaml(args.config)
    profile = cfg[args.profile]
    seed = int(cfg["seed"])
    set_seed(seed)
    device = require_cuda()

    artifacts = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / args.run_name)
    base_artifacts = Path(cfg["paths"]["artifacts_dir"]) / args.base_run_name
    milestone_dir = ensure_dir(Path("results") / "milestones" / args.profile)

    base_results_path = base_artifacts / "final_results.json"
    forecaster_search_path = base_artifacts / "forecaster_search.json"
    if not base_results_path.exists():
        raise FileNotFoundError(f"Missing base final results: {base_results_path}")
    if not forecaster_search_path.exists():
        raise FileNotFoundError(f"Missing base forecaster search: {forecaster_search_path}")
    base_rows = read_json(base_results_path)
    best_forecasters = read_json(forecaster_search_path)["best_params"]

    context = int(cfg["data"]["context_length"])
    horizon = int(cfg["data"]["horizon"])
    epsilon = float(cfg["data"]["epsilon"])
    max_windows = profile.get("max_windows")
    max_windows = None if max_windows is None else int(max_windows)
    epochs = int(profile["forecaster_epochs"])
    early_stopping_patience = cfg["training"].get("early_stopping_patience")
    early_stopping_patience = None if early_stopping_patience is None else int(early_stopping_patience)
    early_stopping_min_delta = float(cfg["training"].get("early_stopping_min_delta", 0.0))

    df = load_spy_prices(cfg["paths"]["raw_data_dir"])
    d_final_start, d_final_end = split_pair(cfg, "diffusion_final_train")
    scaler = fit_scaler(df, d_final_start, d_final_end)
    pools = load_source_pools(cfg, context, horizon, scaler, epsilon)

    f_val_start, f_val_end = split_pair(cfg, "forecaster_search_val")
    final_train_start, final_train_end = split_pair(cfg, "final_train")
    test_start, test_end = split_pair(cfg, "test")
    val_x, val_y, _ = make_supervised_windows(df, f_val_start, f_val_end, scaler, context, horizon, epsilon)
    final_real_x, final_real_y, _ = make_supervised_windows(df, final_train_start, final_train_end, scaler, context, horizon, epsilon)
    test_x, test_y, _ = make_supervised_windows(df, test_start, test_end, scaler, context, horizon, epsilon)
    val_x, val_y = maybe_limit(val_x, val_y, max_windows)
    final_real_x, final_real_y = maybe_limit(final_real_x, final_real_y, max_windows)
    test_x, test_y = maybe_limit(test_x, test_y, max_windows)
    args.final_real_count = len(final_real_x)
    target_count = max(1, int(round(float(args.ratio) * len(final_real_x))))

    repeat_path = artifacts / "random_repeat_results.json"
    if args.force or not repeat_path.exists():
        rows = []
    else:
        rows = read_json(repeat_path)
    completed = {row_key(row) for row in rows}
    expected = {
        (source, model_name, repeat_index)
        for source in SYNTHETIC_SOURCES
        for model_name in best_forecasters
        for repeat_index in range(args.repeats)
    }
    missing = sorted(expected - completed)
    progress = ProgressReporter("rv random repeats", len(missing))
    for source, model_name, repeat_index in missing:
        params = best_forecasters[model_name]
        repeat_seed = seed + stable_offset(source, model_name, "random_repeat", str(repeat_index))
        progress.note(f"repeat {repeat_index + 1}/{args.repeats} {source}/{model_name}")
        if source == "ensemble":
            selected = random_ensemble_members(pools, target_count, repeat_seed)
            syn_x, syn_y, counts = materialize_members(pools, selected)
        else:
            pool = pools[source]
            idx = random_single_indices(len(pool["x"]), target_count, repeat_seed)
            syn_x, syn_y = pool["x"][idx], pool["y"][idx]
            counts = {name: (len(idx) if name == source else 0) for name in SOURCES}
        train_x = np.concatenate([final_real_x, syn_x], axis=0)
        train_y = np.concatenate([final_real_y, syn_y], axis=0)
        rows.append(
            make_repeat_row(
                cfg,
                args,
                source,
                model_name,
                repeat_index,
                train_x,
                train_y,
                val_x,
                val_y,
                test_x,
                test_y,
                params,
                counts,
                epochs,
                device,
                early_stopping_patience,
                early_stopping_min_delta,
            )
        )
        write_json(repeat_path, rows)
        progress.done_units += 1
        progress.note(f"done repeat {repeat_index + 1}/{args.repeats} {source}/{model_name}")

    summary_rows = summarize(rows, base_rows)
    results_csv = milestone_dir / f"{args.run_name}.csv"
    summary_csv = milestone_dir / f"{args.run_name}_summary.csv"
    manifest = {
        "experiment": "realized_vol_fixed_ratio_random_repeats",
        "base_run_name": args.base_run_name,
        "run_name": args.run_name,
        "profile": args.profile,
        "ratio": float(args.ratio),
        "repeats": int(args.repeats),
        "row_count": int(len(rows)),
        "expected_row_count": int(len(expected)),
        "target_synthetic_count": int(target_count),
        "final_real_count": int(len(final_real_x)),
        "seed": seed,
        "artifact_dir": str(artifacts),
        "results_csv": str(results_csv),
        "summary_csv": str(summary_csv),
        "runtime_seconds": float(time.time() - started_at),
    }
    write_csv(results_csv, rows)
    write_csv(summary_csv, summary_rows)
    write_json(artifacts / "summary.json", summary_rows)
    write_json(artifacts / "manifest.json", manifest)
    write_json(milestone_dir / f"{args.run_name}_manifest.json", manifest)
    print(json.dumps({"status": "complete", **manifest}, indent=2), flush=True)


if __name__ == "__main__":
    main()
