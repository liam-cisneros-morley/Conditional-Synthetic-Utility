import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from src.data.preprocess import (
    fit_scaler,
    load_spy_prices,
    make_generation_windows,
    make_return_forecast_windows,
    save_data_summary,
)
from src.diffusion.train import add_sample_rejection_fields, random_search_diffusion, train_diffusion_candidate
from src.forecasting.train_eval import (
    predict_return_forecaster,
    random_search_forecaster,
    return_path_metrics,
    train_forecaster,
)
from src.selection.utility import make_candidate_batches, score_batches, select_utility_indices, synthetic_paths_to_return_supervised
from src.selection.ratio_selection import select_ratio_by_validation, select_ratio_by_validation_repeated
from src.utils.config import ensure_dir, load_yaml
from src.utils.seeds import require_cuda, set_seed


def split_pair(config: dict, name: str) -> Tuple[str, Optional[str]]:
    start, end = config["splits"][name]
    return start, end


def maybe_limit(x: np.ndarray, y: Optional[np.ndarray] = None, max_rows: Optional[int] = None):
    if max_rows is None or len(x) <= max_rows:
        return (x, y) if y is not None else x
    if y is None:
        return x[:max_rows]
    return x[:max_rows], y[:max_rows]


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def synthetic_pool_size(profile: dict, train_count: int, pool_multiple: float) -> int:
    configured = profile.get("synthetic_pool_size")
    if configured is not None:
        return int(configured)
    return int(pool_multiple * train_count)


def forecaster_trials(profile: dict) -> int:
    return max(1, math.ceil(int(profile["forecaster_trials_per_model"]) * 1.5))


def diffusion_search_space(spaces: dict, generator_type: str) -> dict:
    generator_spaces = spaces.get("diffusion_generators")
    if generator_spaces is not None:
        return generator_spaces[generator_type]
    if generator_type != "tcn":
        raise ValueError("Non-TCN generators require a diffusion_generators search-space section.")
    return spaces["diffusion"]


def diffusion_candidate_rows(diffusion_search: dict) -> list[dict]:
    rows = sorted(
        [row for row in diffusion_search.get("rows", []) if not row.get("sample_rejected", False) and np.isfinite(float(row["selection_score"]))],
        key=lambda row: float(row["selection_score"]),
    )
    if not rows:
        return [{"trial": None, "selection_score": None, "params": diffusion_search["best_params"]}]
    return rows


def metadata_row(
    cfg: dict,
    profile_name: str,
    run_name: str,
    generator_type: str,
    model_name: str,
    method: str,
    ratio: float,
    num_synthetic: int,
    best_params: dict,
    best_diff_params: dict,
) -> dict:
    return {
        "experiment": "return_path_forecast",
        "run_name": run_name,
        "profile": profile_name,
        "generator_type": generator_type,
        "model": model_name,
        "method": method,
        "ratio": ratio,
        "num_synthetic": num_synthetic,
        "target": "next_5_standardized_log_returns",
        "input_window": int(cfg["data"]["context_length"]),
        "output_window": int(cfg["data"]["horizon"]),
        "generated_length": int(cfg["data"]["generated_length"]),
        "diffusion_params": json.dumps(best_diff_params, sort_keys=True),
        "forecaster_params": json.dumps(best_params, sort_keys=True),
        "diffusion_search_train_start": cfg["splits"]["diffusion_search_train"][0],
        "diffusion_search_train_end": cfg["splits"]["diffusion_search_train"][1],
        "diffusion_search_val_start": cfg["splits"]["diffusion_search_val"][0],
        "diffusion_search_val_end": cfg["splits"]["diffusion_search_val"][1],
        "diffusion_final_train_start": cfg["splits"]["diffusion_final_train"][0],
        "diffusion_final_train_end": cfg["splits"]["diffusion_final_train"][1],
        "forecaster_search_train_start": cfg["splits"]["forecaster_search_train"][0],
        "forecaster_search_train_end": cfg["splits"]["forecaster_search_train"][1],
        "forecaster_search_val_start": cfg["splits"]["forecaster_search_val"][0],
        "forecaster_search_val_end": cfg["splits"]["forecaster_search_val"][1],
        "final_train_start": cfg["splits"]["final_train"][0],
        "final_train_end": cfg["splits"]["final_train"][1],
        "test_start": cfg["splits"]["test"][0],
        "test_end": cfg["splits"]["test"][1],
    }


def average_metric_rows(rows: list[dict]) -> dict:
    keys = sorted({key for row in rows for key in row.keys() if isinstance(row.get(key), (int, float))})
    out = {}
    for key in keys:
        vals = np.asarray([row[key] for row in rows], dtype=np.float64)
        out[key] = float(vals.mean())
        if key == "mse" and len(vals) > 1:
            out["mse_std"] = float(vals.std(ddof=1))
            out["mse_se"] = float(vals.std(ddof=1) / np.sqrt(len(vals)))
    return out


def model_ratios(profile: dict, model_name: str) -> list[float]:
    ratios_by_model = profile.get("ratios_by_model", {})
    return [float(ratio) for ratio in ratios_by_model.get(model_name, profile["ratios"])]


def find_final_result_row(rows: list[dict], model_name: str, method: str, ratio: float) -> dict:
    for row in rows:
        if row.get("model") == model_name and row.get("method") == method and abs(float(row.get("ratio", 0.0)) - float(ratio)) < 1.0e-12:
            return dict(row)
    raise RuntimeError(f"Missing cached final result for model={model_name}, method={method}, ratio={ratio}.")


def test_regime_features(x: np.ndarray, mu: float, sigma: float) -> dict[str, np.ndarray]:
    context_raw = x[:, :, 0] * sigma + mu
    trailing_20 = context_raw[:, -20:]
    trailing_5 = context_raw[:, -5:]
    return {
        "trailing_20d_realized_vol": np.sqrt(252.0) * trailing_20.std(axis=1),
        "trailing_5d_abs_return": np.mean(np.abs(trailing_5), axis=1),
        "trailing_20d_cumulative_return": trailing_20.sum(axis=1),
    }


def regime_masks(values: np.ndarray) -> list[tuple[str, np.ndarray, float, float]]:
    q1, q2 = np.quantile(values, [1.0 / 3.0, 2.0 / 3.0])
    bins = [
        ("low", values <= q1, float(values.min()), float(q1)),
        ("mid", (values > q1) & (values <= q2), float(q1), float(q2)),
        ("high", values > q2, float(q2), float(values.max())),
    ]
    return [(label, mask, lower, upper) for label, mask, lower, upper in bins if int(mask.sum()) > 0]


def append_regime_rows(
    rows: list[dict],
    meta: dict,
    test_x: np.ndarray,
    test_y: np.ndarray,
    pred: np.ndarray,
    mu: float,
    sigma: float,
) -> None:
    for feature_name, values in test_regime_features(test_x, mu, sigma).items():
        for bin_name, mask, lower, upper in regime_masks(values):
            rows.append(
                {
                    **meta,
                    "regime_feature": feature_name,
                    "regime_bin": bin_name,
                    "regime_min": lower,
                    "regime_max": upper,
                    "regime_count": int(mask.sum()),
                    **return_path_metrics(test_y[mask], pred[mask], mu, sigma),
                }
            )


def average_repeated_regime_rows(rows: list[dict]) -> list[dict]:
    groups = {}
    for row in rows:
        key = (row["regime_feature"], row["regime_bin"])
        groups.setdefault(key, []).append(row)
    averaged = []
    for group in groups.values():
        base = group[0].copy()
        base.update(average_metric_rows(group))
        averaged.append(base)
    return averaged


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


class ProgressReporter:
    def __init__(self, label: str, total_units: int):
        self.label = label
        self.total_units = max(1, int(total_units))
        self.done_units = 0
        self.start_time = time.time()

    def _line(self, message: str) -> None:
        elapsed = time.time() - self.start_time
        rate = self.done_units / elapsed if elapsed > 0 else 0.0
        remaining = (self.total_units - self.done_units) / rate if rate > 0 else 0.0
        print(
            f"[progress] {self.label} {self.done_units}/{self.total_units} "
            f"({100.0 * self.done_units / self.total_units:.1f}%) "
            f"elapsed={format_duration(elapsed)} eta={format_duration(remaining)} | {message}",
            flush=True,
        )

    def note(self, message: str) -> None:
        self._line(message)

    def callback(self, model_name: str, method: str):
        def _callback(event: dict) -> None:
            if event["event"] == "fit_start":
                self._line(
                    f"{model_name}/{method} ratio={event['ratio']:.4g} "
                    f"repeat={event['repeat_index'] + 1}/{event['num_repeats']} "
                    f"n_syn={event['num_synthetic']}"
                )
            elif event["event"] == "fit_end":
                self.done_units += 1
                self._line(
                    f"{model_name}/{method} completed ratio={event['ratio']:.4g} "
                    f"repeat={event['repeat_index'] + 1}/{event['num_repeats']} "
                    f"val_loss={event['val_loss']:.6g}"
                )
            elif event["event"] == "method_done":
                selected = event["selected"]
                self._line(
                    f"{model_name}/{method} selected ratio={float(selected['ratio']):.4g} "
                    f"val_loss={float(selected['selection_val_loss']):.6g}"
                )
        return _callback


def selected_ratio_fit_units(model_names: list[str], profile: dict, include_bootstrap: bool = True) -> int:
    repeats = int(profile["random_repeats"])
    total = 0
    for model_name in model_names:
        ratio_count = len(model_ratios(profile, model_name))
        total += ratio_count
        total += ratio_count * repeats
        if include_bootstrap and model_name == "xgboost":
            total += ratio_count * repeats
    return total


def array_summary(name: str, values: np.ndarray) -> dict:
    flat = values.reshape(-1)
    quantiles = np.quantile(flat, [0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999])
    return {
        f"{name}_mean": float(flat.mean()),
        f"{name}_std": float(flat.std()),
        f"{name}_min": float(flat.min()),
        f"{name}_max": float(flat.max()),
        f"{name}_max_abs": float(np.max(np.abs(flat))),
        f"{name}_q001": float(quantiles[0]),
        f"{name}_q01": float(quantiles[1]),
        f"{name}_q05": float(quantiles[2]),
        f"{name}_q50": float(quantiles[3]),
        f"{name}_q95": float(quantiles[4]),
        f"{name}_q99": float(quantiles[5]),
        f"{name}_q999": float(quantiles[6]),
    }


def pool_plausibility_filter(synthetic_paths: np.ndarray, real_paths: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    synthetic_2d = synthetic_paths.squeeze(1).astype(np.float32)
    real_2d = real_paths.squeeze(1).astype(np.float32)

    path_absmax = np.max(np.abs(synthetic_2d), axis=1)
    path_std = synthetic_2d.std(axis=1)
    real_path_absmax = float(np.max(np.abs(real_2d)))
    real_path_std_q99 = float(np.quantile(real_2d.std(axis=1), 0.99))

    absmax_reject = path_absmax > real_path_absmax
    std_reject = path_std > real_path_std_q99
    keep_mask = ~(absmax_reject | std_reject)
    filtered_paths = synthetic_paths[keep_mask]
    kept_indices = np.flatnonzero(keep_mask).astype(np.int64)

    if len(filtered_paths) == 0:
        raise RuntimeError("Pool plausibility filter rejected all synthetic paths.")

    diagnostics = {
        "pool_filter_enabled": True,
        "pool_filter_reference": "diffusion_final_train_generation_windows",
        "pool_filter_rules": {
            "max_path_absmax": real_path_absmax,
            "max_path_std": real_path_std_q99,
            "path_std_reference_quantile": 0.99,
        },
        "pre_filter_num_synthetic_paths": int(len(synthetic_paths)),
        "post_filter_num_synthetic_paths": int(len(filtered_paths)),
        "num_removed_paths": int(len(synthetic_paths) - len(filtered_paths)),
        "removed_path_fraction": float(1.0 - (len(filtered_paths) / len(synthetic_paths))),
        "num_removed_by_absmax": int(absmax_reject.sum()),
        "num_removed_by_path_std": int(std_reject.sum()),
        "num_removed_by_both": int((absmax_reject & std_reject).sum()),
        "pre_filter_path_absmax_max": float(path_absmax.max()),
        "pre_filter_path_absmax_q99": float(np.quantile(path_absmax, 0.99)),
        "pre_filter_path_std_max": float(path_std.max()),
        "pre_filter_path_std_q99": float(np.quantile(path_std, 0.99)),
        **array_summary("pre_filter_synthetic_path", synthetic_paths),
    }
    filtered_2d = filtered_paths.squeeze(1).astype(np.float32)
    diagnostics.update(
        {
            "post_filter_path_absmax_max": float(np.max(np.abs(filtered_2d))),
            "post_filter_path_absmax_q99": float(np.quantile(np.max(np.abs(filtered_2d), axis=1), 0.99)),
            "post_filter_path_std_max": float(filtered_2d.std(axis=1).max()),
            "post_filter_path_std_q99": float(np.quantile(filtered_2d.std(axis=1), 0.99)),
        }
    )
    return filtered_paths, kept_indices, diagnostics


def write_pool_diagnostics(
    path: Path,
    syn_x: np.ndarray,
    syn_y: np.ndarray,
    synthetic_paths: np.ndarray,
    real_x: np.ndarray,
    real_y: np.ndarray,
    batches: list[np.ndarray],
    filter_diagnostics: Optional[dict] = None,
) -> None:
    batch_means = np.asarray([syn_y[idx].mean() for idx in batches], dtype=np.float32)
    batch_stds = np.asarray([syn_y[idx].std() for idx in batches], dtype=np.float32)
    payload = {
        "num_synthetic_paths": int(len(synthetic_paths)),
        "num_candidate_batches": int(len(batches)),
        "candidate_batch_size": int(len(batches[0])) if batches else 0,
        **array_summary("synthetic_path", synthetic_paths),
        **array_summary("synthetic_x", syn_x),
        **array_summary("synthetic_y", syn_y),
        **array_summary("real_x", real_x),
        **array_summary("real_y", real_y),
        **array_summary("candidate_batch_y_mean", batch_means),
        **array_summary("candidate_batch_y_std", batch_stds),
    }
    if filter_diagnostics is not None:
        payload.update(filter_diagnostics)
    write_json(path, payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--search-space", default="config/return_search_spaces.yaml")
    parser.add_argument("--profile", choices=["smoke", "pilot", "full"], default="pilot")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--generator-type", choices=["tcn", "lstm", "transformer"], default=None)
    parser.add_argument("--stop-after", choices=["candidate-batches"], default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--selected-ratio-only", action="store_true", help="Only run validation-selected ratio search and final selected test evaluation from cached pools/scores.")
    parser.add_argument("--force-selected-ratios", action="store_true", help="Overwrite selected-ratio outputs without forcing upstream artifacts.")
    parser.add_argument("--reuse-forecaster-search", default=None, help="Path to a forecaster_search.json file whose best_params should be reused.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    spaces = load_yaml(args.search_space)
    profile = cfg[args.profile]
    run_name = args.run_name or f"{args.profile}_returns"
    generator_type = args.generator_type or cfg.get("generator", {}).get("type", "tcn")
    set_seed(int(cfg["seed"]))
    device = require_cuda()

    artifacts = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / run_name)
    milestone_dir = ensure_dir(Path("results") / "milestones" / args.profile)
    max_windows = profile.get("max_windows")
    max_windows = None if max_windows is None else int(max_windows)

    context = int(cfg["data"]["context_length"])
    horizon = int(cfg["data"]["horizon"])
    generated_length = int(cfg["data"]["generated_length"])
    seed = int(cfg["seed"])
    early_stopping_patience = int(cfg["training"].get("early_stopping_patience", 0))
    early_stopping_min_delta = float(cfg["training"].get("early_stopping_min_delta", 0.0))

    df = load_spy_prices(cfg["paths"]["raw_data_dir"])
    diagnostics_path = artifacts / "data_diagnostics.json"
    if args.force or not diagnostics_path.exists():
        save_data_summary(df, diagnostics_path)

    diffusion_search_path = artifacts / "diffusion_search.json"
    if args.force or not diffusion_search_path.exists():
        d_train_start, d_train_end = split_pair(cfg, "diffusion_search_train")
        d_val_start, d_val_end = split_pair(cfg, "diffusion_search_val")
        d_search_scaler = fit_scaler(df, d_train_start, d_train_end)
        d_train_x = make_generation_windows(df, d_train_start, d_train_end, d_search_scaler, generated_length)
        d_val_x = make_generation_windows(df, d_val_start, d_val_end, d_search_scaler, generated_length)
        d_train_x = maybe_limit(d_train_x, max_rows=max_windows)
        d_val_x = maybe_limit(d_val_x, max_rows=max_windows)
        best_diff_params, diff_rows = random_search_diffusion(
            d_train_x,
            d_val_x,
            diffusion_search_space(spaces, generator_type),
            trials=int(profile["diffusion_trials"]),
            epochs=int(profile["diffusion_epochs"]),
            seed=seed,
            device=device,
            grad_clip=float(cfg["training"]["grad_clip"]),
            selection=cfg.get("diffusion_selection", {}),
            generator_type=generator_type,
        )
        write_json(diffusion_search_path, {"generator_type": generator_type, "best_params": best_diff_params, "rows": diff_rows})
    diffusion_search = read_json(diffusion_search_path)
    best_diff_params = diffusion_search["best_params"]
    generator_type = diffusion_search.get("generator_type", generator_type)

    synthetic_pool_path = artifacts / "synthetic_pool.npz"
    final_diffusion_path = artifacts / "final_diffusion.pt"
    final_diffusion_metrics_path = artifacts / "final_diffusion_metrics.json"
    d_final_start, d_final_end = split_pair(cfg, "diffusion_final_train")
    final_scaler = fit_scaler(df, d_final_start, d_final_end)
    if args.force or not synthetic_pool_path.exists():
        d_final_x = make_generation_windows(df, d_final_start, d_final_end, final_scaler, generated_length)
        d_final_x = maybe_limit(d_final_x, max_rows=max_windows)
        final_ddpm = None
        final_diff_metrics = None
        for candidate_rank, candidate in enumerate(diffusion_candidate_rows(diffusion_search)):
            candidate_params = candidate["params"]
            candidate_ddpm, candidate_metrics = train_diffusion_candidate(
                d_final_x,
                d_final_x[: min(len(d_final_x), 256)],
                candidate_params,
                epochs=int(profile["diffusion_epochs"]),
                device=device,
                grad_clip=float(cfg["training"]["grad_clip"]),
                generator_type=generator_type,
            )
            candidate_metrics = add_sample_rejection_fields(candidate_metrics)
            candidate_metrics["final_candidate_rank"] = candidate_rank
            candidate_metrics["final_candidate_trial"] = candidate.get("trial")
            candidate_metrics["final_candidate_search_score"] = candidate.get("selection_score")
            candidate_metrics["final_candidate_params"] = candidate_params
            final_diff_metrics = candidate_metrics
            if not candidate_metrics["sample_rejected"]:
                final_ddpm = candidate_ddpm
                best_diff_params = candidate_params
                break
        write_json(final_diffusion_metrics_path, final_diff_metrics)
        if final_ddpm is None:
            raise RuntimeError(f"All final diffusion retrain candidates rejected by sample-stability diagnostics; last reason: {final_diff_metrics['sample_reject_reason']}")
        n_pool = synthetic_pool_size(profile, len(d_final_x), float(cfg["synthetic"]["pool_multiple"]))
        raw_synthetic_paths = final_ddpm.sample(n_pool, generated_length, batch_size=int(best_diff_params["batch_size"])).numpy()
        synthetic_paths, kept_indices, pool_filter_diagnostics = pool_plausibility_filter(raw_synthetic_paths, d_final_x)
        np.savez_compressed(
            synthetic_pool_path,
            paths=synthetic_paths,
            raw_paths=raw_synthetic_paths,
            kept_indices=kept_indices,
            scaler_mean=np.asarray(final_scaler.mean),
            scaler_std=np.asarray(final_scaler.std),
        )
        write_json(artifacts / "pool_filter_diagnostics.json", pool_filter_diagnostics)
        torch.save(
            {
                "model_state_dict": final_ddpm.model.state_dict(),
                "generator_type": generator_type,
                "params": best_diff_params,
                "scaler": {"mean": final_scaler.mean, "std": final_scaler.std},
                "metrics": final_diff_metrics,
            },
            final_diffusion_path,
        )
    pool = np.load(synthetic_pool_path)
    synthetic_paths = pool["paths"]
    syn_x, syn_y = synthetic_paths_to_return_supervised(synthetic_paths, context, horizon)
    pool_filter_diagnostics_path = artifacts / "pool_filter_diagnostics.json"
    pool_filter_diagnostics = read_json(pool_filter_diagnostics_path) if pool_filter_diagnostics_path.exists() else None

    if args.stop_after == "candidate-batches":
        final_train_start, final_train_end = split_pair(cfg, "final_train")
        final_real_x, final_real_y, _ = make_return_forecast_windows(df, final_train_start, final_train_end, final_scaler, context, horizon)
        final_real_x, final_real_y = maybe_limit(final_real_x, final_real_y, max_windows)
        if len(syn_x) < int(profile["candidate_batch_size"]):
            raise RuntimeError(f"Filtered synthetic pool has {len(syn_x)} paths, fewer than candidate_batch_size={profile['candidate_batch_size']}.")
        batches = make_candidate_batches(
            len(syn_x),
            int(profile["candidate_batch_size"]),
            int(profile["num_candidate_batches"]),
            seed=seed,
        )
        write_json(artifacts / "candidate_batches.json", [{"batch_id": i, "batch_indices": idx.tolist()} for i, idx in enumerate(batches)])
        write_pool_diagnostics(artifacts / "synthetic_pool_diagnostics.json", syn_x, syn_y, synthetic_paths, final_real_x, final_real_y, batches, pool_filter_diagnostics)
        print(
            json.dumps(
                {
                    "status": "ok",
                    "profile": args.profile,
                    "run_name": run_name,
                    "generator_type": generator_type,
                    "stopped_after": args.stop_after,
                    "synthetic_paths": int(len(synthetic_paths)),
                    "pre_filter_synthetic_paths": int(pool_filter_diagnostics["pre_filter_num_synthetic_paths"]) if pool_filter_diagnostics else int(len(synthetic_paths)),
                    "removed_synthetic_paths": int(pool_filter_diagnostics["num_removed_paths"]) if pool_filter_diagnostics else 0,
                    "candidate_batches": int(len(batches)),
                },
                indent=2,
            )
        )
        return

    f_train_start, f_train_end = split_pair(cfg, "forecaster_search_train")
    f_val_start, f_val_end = split_pair(cfg, "forecaster_search_val")
    train_x, train_y, _ = make_return_forecast_windows(df, f_train_start, f_train_end, final_scaler, context, horizon)
    val_x, val_y, _ = make_return_forecast_windows(df, f_val_start, f_val_end, final_scaler, context, horizon)
    train_x, train_y = maybe_limit(train_x, train_y, max_windows)
    val_x, val_y = maybe_limit(val_x, val_y, max_windows)

    forecaster_search_path = artifacts / "forecaster_search.json"
    if args.reuse_forecaster_search is not None and (args.force or not forecaster_search_path.exists()):
        source = Path(args.reuse_forecaster_search)
        reused = read_json(source)
        write_json(
            forecaster_search_path,
            {
                "best_params": reused["best_params"],
                "rows": reused.get("rows", []),
                "reused_from": str(source),
            },
        )
    elif args.force or not forecaster_search_path.exists():
        best_forecasters = {}
        all_rows = []
        for offset, (model_name, model_space) in enumerate(spaces["forecasters"].items()):
            best_params, rows = random_search_forecaster(
                model_name,
                model_space,
                trials=forecaster_trials(profile),
                train_x=train_x,
                train_y=train_y,
                val_x=val_x,
                val_y=val_y,
                epochs=int(profile["forecaster_epochs"]),
                seed=seed + offset,
                device=device,
                early_stopping_patience=early_stopping_patience,
                early_stopping_min_delta=early_stopping_min_delta,
            )
            best_forecasters[model_name] = best_params
            all_rows.extend(rows)
        write_json(forecaster_search_path, {"best_params": best_forecasters, "rows": all_rows})
    forecaster_search = read_json(forecaster_search_path)
    best_forecasters = forecaster_search["best_params"]

    batch_scores_path = artifacts / "batch_scores.json"
    if args.force or not batch_scores_path.exists():
        if len(syn_x) < int(profile["candidate_batch_size"]):
            raise RuntimeError(f"Filtered synthetic pool has {len(syn_x)} paths, fewer than candidate_batch_size={profile['candidate_batch_size']}.")
        batches = make_candidate_batches(
            len(syn_x),
            int(profile["candidate_batch_size"]),
            int(profile["num_candidate_batches"]),
            seed=seed,
        )
        all_scores = {}
        for model_name, best_params in best_forecasters.items():
            base_loss, scores = score_batches(
                model_name,
                best_params,
                train_x,
                train_y,
                val_x,
                val_y,
                syn_x,
                syn_y,
                batches,
                epochs=int(profile["forecaster_epochs"]),
                device=device,
                early_stopping_patience=early_stopping_patience,
                early_stopping_min_delta=early_stopping_min_delta,
            )
            all_scores[model_name] = {"real_only_val_loss": base_loss, "scores": scores}
        write_json(batch_scores_path, all_scores)
    batch_scores = read_json(batch_scores_path)

    final_results_path = artifacts / "final_results.json"
    final_regime_path = artifacts / "regime_results.json"
    selected_ratio_path = artifacts / "selected_ratio_results.json"
    selected_ratio_diagnostics_path = artifacts / "selected_ratio_diagnostics.json"
    final_summary_path = milestone_dir / f"{run_name}_final_results.csv"
    final_regime_summary_path = milestone_dir / f"{run_name}_regime_results.csv"
    selected_ratio_summary_path = milestone_dir / f"{run_name}_selected_ratio_results.csv"

    if args.selected_ratio_only:
        if not final_results_path.exists():
            raise FileNotFoundError(f"Missing cached final results for real_only reuse: {final_results_path}")
        if args.force_selected_ratios or not selected_ratio_path.exists():
            final_train_start, final_train_end = split_pair(cfg, "final_train")
            test_start, test_end = split_pair(cfg, "test")
            final_real_x, final_real_y, _ = make_return_forecast_windows(df, final_train_start, final_train_end, final_scaler, context, horizon)
            test_x, test_y, _ = make_return_forecast_windows(df, test_start, test_end, final_scaler, context, horizon)
            final_real_x, final_real_y = maybe_limit(final_real_x, final_real_y, max_windows)
            test_x, test_y = maybe_limit(test_x, test_y, max_windows)
            selected_rows = []
            selected_diagnostics = {}
            cached_final_rows = read_json(final_results_path)
            progress = ProgressReporter(
                f"{run_name} selected-ratio validation",
                selected_ratio_fit_units(list(best_forecasters.keys()), profile),
            )
            progress.note(f"starting selected-ratio search for {len(best_forecasters)} forecasters")
            for model_index, (model_name, best_params) in enumerate(best_forecasters.items(), start=1):
                progress.note(f"forecaster {model_index}/{len(best_forecasters)}: {model_name}")
                scores = batch_scores[model_name]["scores"]
                ratios = model_ratios(profile, model_name)
                random_repeat_count = int(profile["random_repeats"])
                selected_diagnostics[model_name] = {}

                def build_utility_for_ratio(ratio: float):
                    target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
                    util_idx = select_utility_indices(scores, target_count, seed=seed)
                    return syn_x[util_idx], syn_y[util_idx], target_count, {}

                selected_diagnostics[model_name]["utility_selected"] = select_ratio_by_validation(
                    model_name,
                    best_params,
                    train_x,
                    train_y,
                    val_x,
                    val_y,
                    ratios,
                    build_utility_for_ratio,
                    int(profile["forecaster_epochs"]),
                    device,
                    early_stopping_patience,
                    early_stopping_min_delta,
                    progress.callback(model_name, "utility_selected"),
                )

                random_selection_cache = {}

                def build_random_repeats_for_ratio(ratio: float):
                    target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
                    ratio_rng = np.random.default_rng(seed + int(round(float(ratio) * 1_000_000)))
                    idxs = [ratio_rng.choice(len(syn_x), size=target_count, replace=False) for _ in range(random_repeat_count)]
                    random_selection_cache[float(ratio)] = idxs
                    return [(syn_x[idx], syn_y[idx], target_count, {}) for idx in idxs]

                selected_diagnostics[model_name]["random_synthetic"] = select_ratio_by_validation_repeated(
                    model_name,
                    best_params,
                    train_x,
                    train_y,
                    val_x,
                    val_y,
                    ratios,
                    build_random_repeats_for_ratio,
                    int(profile["forecaster_epochs"]),
                    device,
                    early_stopping_patience,
                    early_stopping_min_delta,
                    progress.callback(model_name, "random_synthetic"),
                )

                if model_name == "xgboost":
                    def build_bootstrap_repeats_for_ratio(ratio: float):
                        target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
                        ratio_rng = np.random.default_rng(seed + 1_000_000 + int(round(float(ratio) * 1_000_000)))
                        idxs = [ratio_rng.choice(len(train_x), size=target_count, replace=True) for _ in range(random_repeat_count)]
                        return [(train_x[idx], train_y[idx], target_count, {}) for idx in idxs]

                    selected_diagnostics[model_name]["bootstrap_real"] = select_ratio_by_validation_repeated(
                        model_name,
                        best_params,
                        train_x,
                        train_y,
                        val_x,
                        val_y,
                        ratios,
                        build_bootstrap_repeats_for_ratio,
                        int(profile["forecaster_epochs"]),
                        device,
                        early_stopping_patience,
                        early_stopping_min_delta,
                        progress.callback(model_name, "bootstrap_real"),
                    )

                util_selected = selected_diagnostics[model_name]["utility_selected"]["selected"]
                util_ratio = float(util_selected["ratio"])
                util_target_count = int(util_selected["num_synthetic"])
                util_idx = select_utility_indices(scores, util_target_count, seed=seed)
                util_x = np.concatenate([final_real_x, syn_x[util_idx]], axis=0)
                util_y = np.concatenate([final_real_y, syn_y[util_idx]], axis=0)
                util_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "utility_selected", util_ratio, util_target_count, best_params, best_diff_params)
                progress.note(f"{model_name}/utility_selected final test retrain ratio={util_ratio:.4g}")
                util_model, _ = train_forecaster(model_name, best_params, util_x, util_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                util_pred = predict_return_forecaster(model_name, util_model, test_x, horizon, device)
                selected_rows.append(
                    {
                        **util_meta,
                        "ratio_selection_metric": "validation_mse",
                        "selected_ratio": util_ratio,
                        "selected_val_loss": float(util_selected["selection_val_loss"]),
                        **return_path_metrics(test_y, util_pred, final_scaler.mean, final_scaler.std),
                    }
                )

                rand_selected = selected_diagnostics[model_name]["random_synthetic"]["selected"]
                rand_ratio = float(rand_selected["ratio"])
                rand_target_count = int(rand_selected["num_synthetic"])
                rand_metric_rows = []
                progress.note(f"{model_name}/random_synthetic final test retrain ratio={rand_ratio:.4g} repeats={random_repeat_count}")
                for idx in random_selection_cache.get(rand_ratio, []):
                    rand_x = np.concatenate([final_real_x, syn_x[idx]], axis=0)
                    rand_y = np.concatenate([final_real_y, syn_y[idx]], axis=0)
                    rand_model, _ = train_forecaster(model_name, best_params, rand_x, rand_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                    rand_pred = predict_return_forecaster(model_name, rand_model, test_x, horizon, device)
                    rand_metric_rows.append(return_path_metrics(test_y, rand_pred, final_scaler.mean, final_scaler.std))
                rand_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "random_synthetic", rand_ratio, rand_target_count, best_params, best_diff_params)
                selected_rows.append(
                    {
                        **rand_meta,
                        "ratio_selection_metric": "validation_mse",
                        "selected_ratio": rand_ratio,
                        "selected_val_loss": float(rand_selected["selection_val_loss"]),
                        **average_metric_rows(rand_metric_rows),
                    }
                )

                real_row = find_final_result_row(cached_final_rows, model_name, "real_only", 0.0)
                real_row.update(
                    {
                        "ratio_selection_metric": "none",
                        "selected_ratio": 0.0,
                        "selected_val_loss": float(batch_scores[model_name]["real_only_val_loss"]),
                    }
                )
                selected_rows.append(real_row)

                if model_name == "xgboost":
                    boot_selected = selected_diagnostics[model_name]["bootstrap_real"]["selected"]
                    boot_ratio = float(boot_selected["ratio"])
                    boot_target_count = int(boot_selected["num_synthetic"])
                    boot_metric_rows = []
                    boot_rng = np.random.default_rng(seed + 2_000_000 + int(round(boot_ratio * 1_000_000)))
                    final_boot_indices = [boot_rng.choice(len(final_real_x), size=boot_target_count, replace=True) for _ in range(random_repeat_count)]
                    progress.note(f"{model_name}/bootstrap_real final test retrain ratio={boot_ratio:.4g} repeats={random_repeat_count}")
                    for idx in final_boot_indices:
                        boot_x = np.concatenate([final_real_x, final_real_x[idx]], axis=0)
                        boot_y = np.concatenate([final_real_y, final_real_y[idx]], axis=0)
                        boot_model, _ = train_forecaster(model_name, best_params, boot_x, boot_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                        boot_pred = predict_return_forecaster(model_name, boot_model, test_x, horizon, device)
                        boot_metric_rows.append(return_path_metrics(test_y, boot_pred, final_scaler.mean, final_scaler.std))
                    boot_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "bootstrap_real", boot_ratio, boot_target_count, best_params, best_diff_params)
                    selected_rows.append(
                        {
                            **boot_meta,
                            "ratio_selection_metric": "validation_mse",
                            "selected_ratio": boot_ratio,
                            "selected_val_loss": float(boot_selected["selection_val_loss"]),
                            **average_metric_rows(boot_metric_rows),
                        }
                    )
            write_json(selected_ratio_path, selected_rows)
            write_json(selected_ratio_diagnostics_path, selected_diagnostics)
            write_csv(selected_ratio_summary_path, selected_rows)
            progress.note(f"wrote selected-ratio outputs to {selected_ratio_summary_path}")
        write_json(
            milestone_dir / f"{run_name}_manifest.json",
            {
                "run_name": run_name,
                "profile": args.profile,
                "experiment": "return_path_forecast",
                "generator_type": generator_type,
                "cuda_device": torch.cuda.get_device_name(0),
                "artifact_dir": str(artifacts),
                "summary_csv": str(final_summary_path),
                "regime_summary_csv": str(final_regime_summary_path),
                "selected_ratio_summary_csv": str(selected_ratio_summary_path),
                "num_selected_ratio_rows": len(read_json(selected_ratio_path)),
                "forecaster_trials_per_model": forecaster_trials(profile),
                "reused_forecaster_search": args.reuse_forecaster_search,
                "ratio_selection_mode": "validation_mse",
                "reused_batch_scores": str(batch_scores_path),
                "target": "next_5_standardized_log_returns",
            },
        )
        print(json.dumps({"status": "ok", "profile": args.profile, "run_name": run_name, "selected_ratio_rows": len(read_json(selected_ratio_path)), "selected_ratio_only": True}, indent=2))
        return

    if args.force or not final_results_path.exists() or not final_regime_path.exists() or not selected_ratio_path.exists():
        final_train_start, final_train_end = split_pair(cfg, "final_train")
        test_start, test_end = split_pair(cfg, "test")
        final_real_x, final_real_y, _ = make_return_forecast_windows(df, final_train_start, final_train_end, final_scaler, context, horizon)
        test_x, test_y, _ = make_return_forecast_windows(df, test_start, test_end, final_scaler, context, horizon)
        final_real_x, final_real_y = maybe_limit(final_real_x, final_real_y, max_windows)
        test_x, test_y = maybe_limit(test_x, test_y, max_windows)
        rows = []
        regime_rows = []
        selected_rows = []
        selected_diagnostics = {}
        for model_name, best_params in best_forecasters.items():
            base_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "real_only", 0.0, 0, best_params, best_diff_params)
            real_model, _ = train_forecaster(
                model_name,
                best_params,
                final_real_x,
                final_real_y,
                test_x,
                test_y,
                int(profile["forecaster_epochs"]),
                device,
            )
            real_pred = predict_return_forecaster(model_name, real_model, test_x, horizon, device)
            rows.append({**base_meta, **return_path_metrics(test_y, real_pred, final_scaler.mean, final_scaler.std)})
            append_regime_rows(regime_rows, base_meta, test_x, test_y, real_pred, final_scaler.mean, final_scaler.std)
            scores = batch_scores[model_name]["scores"]
            rng = np.random.default_rng(seed)
            selected_diagnostics[model_name] = {}
            ratios = model_ratios(profile, model_name)

            def build_utility_for_ratio(ratio: float):
                target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
                util_idx = select_utility_indices(scores, target_count, seed=seed)
                return syn_x[util_idx], syn_y[util_idx], target_count, {}

            selected_diagnostics[model_name]["utility_selected"] = select_ratio_by_validation(
                model_name,
                best_params,
                train_x,
                train_y,
                val_x,
                val_y,
                ratios,
                build_utility_for_ratio,
                int(profile["forecaster_epochs"]),
                device,
                early_stopping_patience,
                early_stopping_min_delta,
            )

            random_selection_cache = {}
            random_repeat_count = int(profile["random_repeats"])

            def build_random_repeats_for_ratio(ratio: float):
                target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
                ratio_rng = np.random.default_rng(seed + int(round(float(ratio) * 1_000_000)))
                idxs = [ratio_rng.choice(len(syn_x), size=target_count, replace=False) for _ in range(random_repeat_count)]
                random_selection_cache[float(ratio)] = idxs
                return [(syn_x[idx], syn_y[idx], target_count, {}) for idx in idxs]

            selected_diagnostics[model_name]["random_synthetic"] = select_ratio_by_validation_repeated(
                model_name,
                best_params,
                train_x,
                train_y,
                val_x,
                val_y,
                ratios,
                build_random_repeats_for_ratio,
                int(profile["forecaster_epochs"]),
                device,
                early_stopping_patience,
                early_stopping_min_delta,
            )

            if model_name == "xgboost":
                def build_bootstrap_repeats_for_ratio(ratio: float):
                    target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
                    ratio_rng = np.random.default_rng(seed + 1_000_000 + int(round(float(ratio) * 1_000_000)))
                    idxs = [ratio_rng.choice(len(train_x), size=target_count, replace=True) for _ in range(random_repeat_count)]
                    return [(train_x[idx], train_y[idx], target_count, {}) for idx in idxs]

                selected_diagnostics[model_name]["bootstrap_real"] = select_ratio_by_validation_repeated(
                    model_name,
                    best_params,
                    train_x,
                    train_y,
                    val_x,
                    val_y,
                    ratios,
                    build_bootstrap_repeats_for_ratio,
                    int(profile["forecaster_epochs"]),
                    device,
                    early_stopping_patience,
                    early_stopping_min_delta,
                )

            for ratio in model_ratios(profile, model_name):
                target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
                util_idx = select_utility_indices(scores, target_count, seed=seed)
                util_x = np.concatenate([final_real_x, syn_x[util_idx]], axis=0)
                util_y = np.concatenate([final_real_y, syn_y[util_idx]], axis=0)
                util_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "utility_selected", float(ratio), int(target_count), best_params, best_diff_params)
                util_model, _ = train_forecaster(
                    model_name,
                    best_params,
                    util_x,
                    util_y,
                    test_x,
                    test_y,
                    int(profile["forecaster_epochs"]),
                    device,
                )
                util_pred = predict_return_forecaster(model_name, util_model, test_x, horizon, device)
                rows.append({**util_meta, **return_path_metrics(test_y, util_pred, final_scaler.mean, final_scaler.std)})
                append_regime_rows(regime_rows, util_meta, test_x, test_y, util_pred, final_scaler.mean, final_scaler.std)
                random_metric_rows = []
                random_regime_rows = []
                for _ in range(int(profile["random_repeats"])):
                    rand_idx = rng.choice(len(syn_x), size=target_count, replace=False)
                    rand_x = np.concatenate([final_real_x, syn_x[rand_idx]], axis=0)
                    rand_y = np.concatenate([final_real_y, syn_y[rand_idx]], axis=0)
                    rand_model, _ = train_forecaster(
                        model_name,
                        best_params,
                        rand_x,
                        rand_y,
                        test_x,
                        test_y,
                        int(profile["forecaster_epochs"]),
                        device,
                    )
                    rand_pred = predict_return_forecaster(model_name, rand_model, test_x, horizon, device)
                    random_metric_rows.append(return_path_metrics(test_y, rand_pred, final_scaler.mean, final_scaler.std))
                    random_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "random_synthetic", float(ratio), int(target_count), best_params, best_diff_params)
                    append_regime_rows(random_regime_rows, random_meta, test_x, test_y, rand_pred, final_scaler.mean, final_scaler.std)
                random_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "random_synthetic", float(ratio), int(target_count), best_params, best_diff_params)
                rows.append({**random_meta, **average_metric_rows(random_metric_rows)})
                regime_rows.extend(average_repeated_regime_rows(random_regime_rows))
                if model_name == "xgboost":
                    bootstrap_metric_rows = []
                    bootstrap_regime_rows = []
                    for _ in range(int(profile["random_repeats"])):
                        boot_idx = rng.choice(len(final_real_x), size=target_count, replace=True)
                        boot_x = np.concatenate([final_real_x, final_real_x[boot_idx]], axis=0)
                        boot_y = np.concatenate([final_real_y, final_real_y[boot_idx]], axis=0)
                        boot_model, _ = train_forecaster(
                            model_name,
                            best_params,
                            boot_x,
                            boot_y,
                            test_x,
                            test_y,
                            int(profile["forecaster_epochs"]),
                            device,
                        )
                        boot_pred = predict_return_forecaster(model_name, boot_model, test_x, horizon, device)
                        bootstrap_metric_rows.append(return_path_metrics(test_y, boot_pred, final_scaler.mean, final_scaler.std))
                        bootstrap_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "bootstrap_real", float(ratio), int(target_count), best_params, best_diff_params)
                        append_regime_rows(bootstrap_regime_rows, bootstrap_meta, test_x, test_y, boot_pred, final_scaler.mean, final_scaler.std)
                    bootstrap_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "bootstrap_real", float(ratio), int(target_count), best_params, best_diff_params)
                    rows.append({**bootstrap_meta, **average_metric_rows(bootstrap_metric_rows)})
                    regime_rows.extend(average_repeated_regime_rows(bootstrap_regime_rows))

            util_selected = selected_diagnostics[model_name]["utility_selected"]["selected"]
            util_ratio = float(util_selected["ratio"])
            util_target_count = int(util_selected["num_synthetic"])
            util_idx = select_utility_indices(scores, util_target_count, seed=seed)
            util_x = np.concatenate([final_real_x, syn_x[util_idx]], axis=0)
            util_y = np.concatenate([final_real_y, syn_y[util_idx]], axis=0)
            util_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "utility_selected", util_ratio, util_target_count, best_params, best_diff_params)
            util_model, _ = train_forecaster(model_name, best_params, util_x, util_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
            util_pred = predict_return_forecaster(model_name, util_model, test_x, horizon, device)
            selected_rows.append(
                {
                    **util_meta,
                    "ratio_selection_metric": "validation_mse",
                    "selected_ratio": util_ratio,
                    "selected_val_loss": float(util_selected["selection_val_loss"]),
                    **return_path_metrics(test_y, util_pred, final_scaler.mean, final_scaler.std),
                }
            )

            rand_selected = selected_diagnostics[model_name]["random_synthetic"]["selected"]
            rand_ratio = float(rand_selected["ratio"])
            rand_target_count = int(rand_selected["num_synthetic"])
            rand_metric_rows = []
            for idx in random_selection_cache.get(rand_ratio, []):
                rand_x = np.concatenate([final_real_x, syn_x[idx]], axis=0)
                rand_y = np.concatenate([final_real_y, syn_y[idx]], axis=0)
                rand_model, _ = train_forecaster(model_name, best_params, rand_x, rand_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                rand_pred = predict_return_forecaster(model_name, rand_model, test_x, horizon, device)
                rand_metric_rows.append(return_path_metrics(test_y, rand_pred, final_scaler.mean, final_scaler.std))
            rand_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "random_synthetic", rand_ratio, rand_target_count, best_params, best_diff_params)
            selected_rows.append(
                {
                    **rand_meta,
                    "ratio_selection_metric": "validation_mse",
                    "selected_ratio": rand_ratio,
                    "selected_val_loss": float(rand_selected["selection_val_loss"]),
                    **average_metric_rows(rand_metric_rows),
                }
            )

            selected_rows.append(
                {
                    **base_meta,
                    "ratio_selection_metric": "none",
                    "selected_ratio": 0.0,
                    "selected_val_loss": float(batch_scores[model_name]["real_only_val_loss"]),
                    **return_path_metrics(test_y, real_pred, final_scaler.mean, final_scaler.std),
                }
            )

            if model_name == "xgboost":
                boot_selected = selected_diagnostics[model_name]["bootstrap_real"]["selected"]
                boot_ratio = float(boot_selected["ratio"])
                boot_target_count = int(boot_selected["num_synthetic"])
                boot_metric_rows = []
                boot_rng = np.random.default_rng(seed + 2_000_000 + int(round(boot_ratio * 1_000_000)))
                final_boot_indices = [boot_rng.choice(len(final_real_x), size=boot_target_count, replace=True) for _ in range(random_repeat_count)]
                for idx in final_boot_indices:
                    boot_x = np.concatenate([final_real_x, final_real_x[idx]], axis=0)
                    boot_y = np.concatenate([final_real_y, final_real_y[idx]], axis=0)
                    boot_model, _ = train_forecaster(model_name, best_params, boot_x, boot_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                    boot_pred = predict_return_forecaster(model_name, boot_model, test_x, horizon, device)
                    boot_metric_rows.append(return_path_metrics(test_y, boot_pred, final_scaler.mean, final_scaler.std))
                boot_meta = metadata_row(cfg, args.profile, run_name, generator_type, model_name, "bootstrap_real", boot_ratio, boot_target_count, best_params, best_diff_params)
                selected_rows.append(
                    {
                        **boot_meta,
                        "ratio_selection_metric": "validation_mse",
                        "selected_ratio": boot_ratio,
                        "selected_val_loss": float(boot_selected["selection_val_loss"]),
                        **average_metric_rows(boot_metric_rows),
                    }
                )
        write_json(final_results_path, rows)
        write_json(final_regime_path, regime_rows)
        write_json(selected_ratio_path, selected_rows)
        write_json(selected_ratio_diagnostics_path, selected_diagnostics)
        write_csv(final_summary_path, rows)
        write_csv(final_regime_summary_path, regime_rows)
        write_csv(selected_ratio_summary_path, selected_rows)
    rows = read_json(final_results_path)
    write_json(
        milestone_dir / f"{run_name}_manifest.json",
        {
            "run_name": run_name,
            "profile": args.profile,
            "experiment": "return_path_forecast",
            "generator_type": generator_type,
            "cuda_device": torch.cuda.get_device_name(0),
            "artifact_dir": str(artifacts),
            "summary_csv": str(final_summary_path),
            "regime_summary_csv": str(final_regime_summary_path),
            "num_result_rows": len(rows),
            "forecaster_trials_per_model": forecaster_trials(profile),
            "reused_forecaster_search": args.reuse_forecaster_search,
            "target": "next_5_standardized_log_returns",
        },
    )
    print(json.dumps({"status": "ok", "profile": args.profile, "run_name": run_name, "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
