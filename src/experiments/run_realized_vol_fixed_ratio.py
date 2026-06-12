import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from src.data.preprocess import fit_scaler, load_spy_prices, make_supervised_windows
from src.experiments.run_return_experiment import ProgressReporter
from src.forecasting.train_eval import metrics, predict_forecaster, random_search_forecaster, train_forecaster
from src.selection.utility import make_candidate_batches, select_utility_indices, synthetic_paths_to_supervised
from src.utils.config import ensure_dir, load_yaml
from src.utils.seeds import require_cuda, set_seed


SOURCES = {
    "tcn": "full_011_tcn_filter",
    "lstm": "full_012_lstm_filter",
    "transformer": "full_013_transformer_filter",
}
SYNTHETIC_SOURCES = [*SOURCES.keys(), "ensemble"]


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


def balanced_counts(total: int, names: list[str]) -> dict[str, int]:
    base = total // len(names)
    rem = total % len(names)
    return {name: base + (1 if i < rem else 0) for i, name in enumerate(names)}


def stable_offset(*parts: str) -> int:
    value = 0
    for part in parts:
        for char in part:
            value = (value * 131 + ord(char)) % 1_000_003
    return value


def load_source_pools(cfg: dict, context: int, horizon: int, scaler, epsilon: float) -> dict[str, dict]:
    pools = {}
    artifacts_dir = Path(cfg["paths"]["artifacts_dir"])
    for source, run_name in SOURCES.items():
        pool_path = artifacts_dir / run_name / "synthetic_pool.npz"
        paths = np.load(pool_path)["paths"]
        x, y = synthetic_paths_to_supervised(paths, context, horizon, scaler.mean, scaler.std, epsilon)
        metrics_path = artifacts_dir / run_name / "final_diffusion_metrics.json"
        diffusion_metrics = read_json(metrics_path) if metrics_path.exists() else {}
        pools[source] = {
            "run_name": run_name,
            "pool_path": str(pool_path),
            "paths": paths,
            "x": x,
            "y": y,
            "diffusion_params": diffusion_metrics.get("final_candidate_params", {}),
            "diffusion_metrics": diffusion_metrics,
        }
    return pools


def make_ensemble_batches(pools: dict[str, dict], batch_size: int, num_batches: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    names = list(SOURCES.keys())
    counts = balanced_counts(batch_size, names)
    batches = []
    for batch_id in range(num_batches):
        members = {}
        for name in names:
            replace = counts[name] > len(pools[name]["x"])
            members[name] = rng.choice(len(pools[name]["x"]), size=counts[name], replace=replace).astype(np.int64)
        batches.append({"batch_id": batch_id, "members": members})
    return batches


def materialize_members(pools: dict[str, dict], members: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    xs = []
    ys = []
    counts = {}
    for source, idx in members.items():
        idx = np.asarray(idx, dtype=np.int64)
        if len(idx) == 0:
            counts[source] = 0
            continue
        xs.append(pools[source]["x"][idx])
        ys.append(pools[source]["y"][idx])
        counts[source] = int(len(idx))
    if not xs:
        raise ValueError("No ensemble members were selected.")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), counts


def score_single_source_batches(
    model_name: str,
    params: dict,
    real_train_x: np.ndarray,
    real_train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    syn_x: np.ndarray,
    syn_y: np.ndarray,
    batches: list[np.ndarray],
    base_loss: float,
    epochs: int,
    device,
    early_stopping_patience: Optional[int],
    early_stopping_min_delta: float,
) -> list[dict]:
    scores = []
    for batch_id, idx in enumerate(batches):
        tx = np.concatenate([real_train_x, syn_x[idx]], axis=0)
        ty = np.concatenate([real_train_y, syn_y[idx]], axis=0)
        _, loss = train_forecaster(
            model_name,
            params,
            tx,
            ty,
            val_x,
            val_y,
            epochs,
            device,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
        )
        scores.append(
            {
                "batch_id": batch_id,
                "batch_indices": idx.tolist(),
                "val_loss": float(loss),
                "utility": float(base_loss - loss),
            }
        )
    return scores


def score_ensemble_batches(
    model_name: str,
    params: dict,
    real_train_x: np.ndarray,
    real_train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    pools: dict[str, dict],
    batches: list[dict],
    base_loss: float,
    epochs: int,
    device,
    early_stopping_patience: Optional[int],
    early_stopping_min_delta: float,
) -> list[dict]:
    scores = []
    for batch in batches:
        batch_x, batch_y, counts = materialize_members(pools, batch["members"])
        tx = np.concatenate([real_train_x, batch_x], axis=0)
        ty = np.concatenate([real_train_y, batch_y], axis=0)
        _, loss = train_forecaster(
            model_name,
            params,
            tx,
            ty,
            val_x,
            val_y,
            epochs,
            device,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
        )
        scores.append(
            {
                "batch_id": int(batch["batch_id"]),
                "members": {source: np.asarray(idx, dtype=np.int64).tolist() for source, idx in batch["members"].items()},
                "source_counts": counts,
                "batch_y_mean": float(batch_y.mean()),
                "batch_y_std": float(batch_y.std()),
                "val_loss": float(loss),
                "utility": float(base_loss - loss),
            }
        )
    return scores


def select_ensemble_members(scores: list[dict], target_count: int, seed: int) -> dict[str, np.ndarray]:
    selected: dict[str, list[int]] = {source: [] for source in SOURCES}
    seen = {source: set() for source in SOURCES}
    total = 0
    for row in sorted(scores, key=lambda x: x["utility"], reverse=True):
        for source in SOURCES:
            for idx in row["members"][source]:
                if idx not in seen[source]:
                    selected[source].append(idx)
                    seen[source].add(idx)
                    total += 1
                if total >= target_count:
                    break
            if total >= target_count:
                break
        if total >= target_count:
            break
    if total < target_count:
        raise RuntimeError(f"Only selected {total} ensemble samples, below target_count={target_count}.")
    if total > target_count:
        rng = np.random.default_rng(seed)
        flat = [(source, idx) for source, idxs in selected.items() for idx in idxs]
        keep = set(rng.choice(len(flat), size=target_count, replace=False).tolist())
        selected = {source: [] for source in SOURCES}
        for i, (source, idx) in enumerate(flat):
            if i in keep:
                selected[source].append(idx)
    return {source: np.asarray(idxs, dtype=np.int64) for source, idxs in selected.items()}


def random_ensemble_members(pools: dict[str, dict], target_count: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    counts = balanced_counts(target_count, list(SOURCES.keys()))
    selected = {}
    for source, count in counts.items():
        replace = count > len(pools[source]["x"])
        selected[source] = rng.choice(len(pools[source]["x"]), size=count, replace=replace).astype(np.int64)
    return selected


def add_source_counts(row: dict, counts: dict[str, int]) -> dict:
    out = dict(row)
    total = sum(counts.values())
    for source in SOURCES:
        count = int(counts.get(source, 0))
        out[f"num_{source}_synthetic"] = count
        out[f"fraction_{source}_synthetic"] = float(count / total) if total else 0.0
    return out


def result_key(source: str, model_name: str, method: str, ratio: float) -> tuple[str, str, str, float]:
    return (source, model_name, method, round(float(ratio), 12))


def row_result_key(row: dict) -> tuple[str, str, str, float]:
    return result_key(str(row["source"]), str(row["model"]), str(row["method"]), float(row["ratio"]))


def has_batch_scores(batch_scores: dict, source: str, model_name: str) -> bool:
    model_scores = batch_scores.get(source, {}).get(model_name)
    return isinstance(model_scores, dict) and "real_only_val_loss" in model_scores and "scores" in model_scores


def cached_base_loss(batch_scores: dict, model_name: str) -> Optional[float]:
    for source in SYNTHETIC_SOURCES:
        if has_batch_scores(batch_scores, source, model_name):
            return float(batch_scores[source][model_name]["real_only_val_loss"])
    return None


def metadata_row(
    cfg: dict,
    profile_name: str,
    run_name: str,
    source: str,
    model_name: str,
    method: str,
    ratio: float,
    num_synthetic: int,
    forecaster_params: dict,
    diffusion_params: dict,
) -> dict:
    return {
        "experiment": "realized_vol_fixed_ratio",
        "run_name": run_name,
        "profile": profile_name,
        "source": source,
        "model": model_name,
        "method": method,
        "ratio": float(ratio),
        "num_synthetic": int(num_synthetic),
        "target": "forward_5d_log_realized_vol",
        "input_window": int(cfg["data"]["context_length"]),
        "output_window": int(cfg["data"]["horizon"]),
        "generated_length": int(cfg["data"]["generated_length"]),
        "forecaster_params": json.dumps(forecaster_params, sort_keys=True),
        "diffusion_params": json.dumps(diffusion_params, sort_keys=True),
        "forecaster_search_train_start": cfg["splits"]["forecaster_search_train"][0],
        "forecaster_search_train_end": cfg["splits"]["forecaster_search_train"][1],
        "forecaster_search_val_start": cfg["splits"]["forecaster_search_val"][0],
        "forecaster_search_val_end": cfg["splits"]["forecaster_search_val"][1],
        "final_train_start": cfg["splits"]["final_train"][0],
        "final_train_end": cfg["splits"]["final_train"][1],
        "test_start": cfg["splits"]["test"][0],
        "test_end": cfg["splits"]["test"][1],
    }


def run_forecaster_search(
    spaces: dict,
    profile: dict,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    seed: int,
    device,
    early_stopping_patience: Optional[int],
    early_stopping_min_delta: float,
) -> dict:
    results = {"best_params": {}, "rows": []}
    trials = int(profile["forecaster_trials_per_model"])
    epochs = int(profile["forecaster_epochs"])
    for i, (model_name, space) in enumerate(spaces["forecasters"].items(), start=1):
        print(f"[progress] forecaster search {i}/{len(spaces['forecasters'])}: {model_name}", flush=True)
        best_params, rows = random_search_forecaster(
            model_name,
            space,
            trials,
            train_x,
            train_y,
            val_x,
            val_y,
            epochs,
            seed + stable_offset(model_name),
            device,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
        )
        results["best_params"][model_name] = best_params
        results["rows"].extend(rows)
    return results


def final_eval_row(
    cfg: dict,
    args,
    source: str,
    model_name: str,
    method: str,
    ratio: float,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    params: dict,
    diffusion_params: dict,
    counts: Optional[dict[str, int]],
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
    num_synthetic = max(0, len(train_x) - int(args.final_real_count))
    row = {
        **metadata_row(cfg, args.profile, args.run_name, source, model_name, method, ratio, num_synthetic, params, diffusion_params),
        "final_val_loss": float(val_loss),
        **metrics(test_y, pred),
    }
    if counts is not None:
        row = add_source_counts(row, counts)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--search-space", default="config/return_search_spaces.yaml")
    parser.add_argument("--profile", choices=["smoke", "pilot", "full"], default="smoke")
    parser.add_argument("--run-name", default="rv_001_fixed_ratio")
    parser.add_argument("--ratio", type=float, default=0.05)
    parser.add_argument("--num-candidate-batches", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    started_at = time.time()
    cfg = load_yaml(args.config)
    spaces = load_yaml(args.search_space)
    profile = cfg[args.profile]
    seed = int(cfg["seed"])
    set_seed(seed)
    device = require_cuda()
    artifacts = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / args.run_name)
    milestone_dir = ensure_dir(Path("results") / "milestones" / args.profile)

    context = int(cfg["data"]["context_length"])
    horizon = int(cfg["data"]["horizon"])
    epsilon = float(cfg["data"]["epsilon"])
    max_windows = profile.get("max_windows")
    max_windows = None if max_windows is None else int(max_windows)
    candidate_batch_size = int(profile["candidate_batch_size"])
    candidate_batch_count = (
        int(args.num_candidate_batches)
        if args.num_candidate_batches is not None
        else (50 if args.profile == "full" else int(profile["num_candidate_batches"]))
    )
    forecaster_epochs = int(profile["forecaster_epochs"])
    early_stopping_patience = cfg["training"].get("early_stopping_patience")
    early_stopping_patience = None if early_stopping_patience is None else int(early_stopping_patience)
    early_stopping_min_delta = float(cfg["training"].get("early_stopping_min_delta", 0.0))

    df = load_spy_prices(cfg["paths"]["raw_data_dir"])
    d_final_start, d_final_end = split_pair(cfg, "diffusion_final_train")
    final_scaler = fit_scaler(df, d_final_start, d_final_end)
    pools = load_source_pools(cfg, context, horizon, final_scaler, epsilon)

    f_train_start, f_train_end = split_pair(cfg, "forecaster_search_train")
    f_val_start, f_val_end = split_pair(cfg, "forecaster_search_val")
    final_train_start, final_train_end = split_pair(cfg, "final_train")
    test_start, test_end = split_pair(cfg, "test")
    search_train_x, search_train_y, _ = make_supervised_windows(df, f_train_start, f_train_end, final_scaler, context, horizon, epsilon)
    search_val_x, search_val_y, _ = make_supervised_windows(df, f_val_start, f_val_end, final_scaler, context, horizon, epsilon)
    final_real_x, final_real_y, _ = make_supervised_windows(df, final_train_start, final_train_end, final_scaler, context, horizon, epsilon)
    test_x, test_y, _ = make_supervised_windows(df, test_start, test_end, final_scaler, context, horizon, epsilon)
    search_train_x, search_train_y = maybe_limit(search_train_x, search_train_y, max_windows)
    search_val_x, search_val_y = maybe_limit(search_val_x, search_val_y, max_windows)
    final_real_x, final_real_y = maybe_limit(final_real_x, final_real_y, max_windows)
    test_x, test_y = maybe_limit(test_x, test_y, max_windows)
    args.final_real_count = len(final_real_x)
    target_count = max(1, int(round(float(args.ratio) * len(final_real_x))))

    forecaster_search_path = artifacts / "forecaster_search.json"
    if args.force or not forecaster_search_path.exists():
        forecaster_search = run_forecaster_search(
            spaces,
            profile,
            search_train_x,
            search_train_y,
            search_val_x,
            search_val_y,
            seed,
            device,
            early_stopping_patience,
            early_stopping_min_delta,
        )
        write_json(forecaster_search_path, forecaster_search)
    else:
        forecaster_search = read_json(forecaster_search_path)
    best_forecasters = forecaster_search["best_params"]

    batch_scores_path = artifacts / "batch_scores.json"
    if args.force or not batch_scores_path.exists():
        batch_scores = {}
    else:
        batch_scores = read_json(batch_scores_path)
    missing_score_pairs = [
        (source, model_name)
        for source in SYNTHETIC_SOURCES
        for model_name in best_forecasters
        if not has_batch_scores(batch_scores, source, model_name)
    ]
    if missing_score_pairs:
        needed_models = sorted({model_name for _, model_name in missing_score_pairs})
        base_losses = {}
        total = len(needed_models) + len(missing_score_pairs)
        progress = ProgressReporter("rv batch scoring", total)
        for model_name in needed_models:
            cached_loss = cached_base_loss(batch_scores, model_name)
            if cached_loss is None:
                progress.note(f"baseline {model_name}")
                _, base_loss = train_forecaster(
                    model_name,
                    best_forecasters[model_name],
                    search_train_x,
                    search_train_y,
                    search_val_x,
                    search_val_y,
                    forecaster_epochs,
                    device,
                    early_stopping_patience=early_stopping_patience,
                    early_stopping_min_delta=early_stopping_min_delta,
                )
                base_losses[model_name] = float(base_loss)
            else:
                progress.note(f"reusing cached baseline {model_name}")
                base_losses[model_name] = cached_loss
            progress.done_units += 1
            progress.note(f"done baseline {model_name}")
        for source in SYNTHETIC_SOURCES:
            batch_scores.setdefault(source, {})
            for model_name, params in best_forecasters.items():
                if has_batch_scores(batch_scores, source, model_name):
                    continue
                base_loss = base_losses[model_name]
                progress.note(f"scoring {source}/{model_name}")
                if source == "ensemble":
                    batches = make_ensemble_batches(
                        pools,
                        candidate_batch_size,
                        candidate_batch_count,
                        seed + stable_offset(source, model_name),
                    )
                    scores = score_ensemble_batches(
                        model_name,
                        params,
                        search_train_x,
                        search_train_y,
                        search_val_x,
                        search_val_y,
                        pools,
                        batches,
                        base_loss,
                        forecaster_epochs,
                        device,
                        early_stopping_patience,
                        early_stopping_min_delta,
                    )
                else:
                    source_pool = pools[source]
                    batches = make_candidate_batches(
                        len(source_pool["x"]),
                        candidate_batch_size,
                        candidate_batch_count,
                        seed + stable_offset(source, model_name),
                    )
                    scores = score_single_source_batches(
                        model_name,
                        params,
                        search_train_x,
                        search_train_y,
                        search_val_x,
                        search_val_y,
                        source_pool["x"],
                        source_pool["y"],
                        batches,
                        base_loss,
                        forecaster_epochs,
                        device,
                        early_stopping_patience=early_stopping_patience,
                        early_stopping_min_delta=early_stopping_min_delta,
                    )
                batch_scores[source][model_name] = {
                    "real_only_val_loss": float(base_loss),
                    "scores": scores,
                }
                write_json(batch_scores_path, batch_scores)
                progress.done_units += 1
                progress.note(f"done {source}/{model_name}")

    results_path = artifacts / "final_results.json"
    if args.force or not results_path.exists():
        rows = []
    else:
        rows = read_json(results_path)
    completed_result_keys = {row_result_key(row) for row in rows}
    expected_result_keys = {
        result_key("real", model_name, "real_only", 0.0)
        for model_name in best_forecasters
    }
    expected_result_keys.update(
        result_key(source, model_name, method, args.ratio)
        for source in SYNTHETIC_SOURCES
        for model_name in best_forecasters
        for method in ("utility_selected", "random_synthetic")
    )
    missing_result_keys = expected_result_keys - completed_result_keys
    if missing_result_keys:
        total_units = len(missing_result_keys)
        progress = ProgressReporter("rv final eval", total_units)
        for model_name, params in best_forecasters.items():
            key = result_key("real", model_name, "real_only", 0.0)
            if key not in missing_result_keys:
                continue
            progress.note(f"final real_only/{model_name}")
            rows.append(
                final_eval_row(
                    cfg,
                    args,
                    "real",
                    model_name,
                    "real_only",
                    0.0,
                    final_real_x,
                    final_real_y,
                    search_val_x,
                    search_val_y,
                    test_x,
                    test_y,
                    params,
                    {},
                    {source: 0 for source in SOURCES},
                    forecaster_epochs,
                    device,
                    early_stopping_patience,
                    early_stopping_min_delta,
                )
            )
            completed_result_keys.add(key)
            write_json(results_path, rows)
            progress.done_units += 1
            progress.note(f"done real_only/{model_name}")

        for source in SYNTHETIC_SOURCES:
            for model_name, params in best_forecasters.items():
                utility_key = result_key(source, model_name, "utility_selected", args.ratio)
                random_key = result_key(source, model_name, "random_synthetic", args.ratio)
                if utility_key not in missing_result_keys and random_key not in missing_result_keys:
                    continue
                source_scores = batch_scores[source][model_name]["scores"]
                if source == "ensemble":
                    if utility_key in missing_result_keys:
                        selected = select_ensemble_members(source_scores, target_count, seed + stable_offset(source, model_name, "utility"))
                        utility_x, utility_y, utility_counts = materialize_members(pools, selected)
                    if random_key in missing_result_keys:
                        random_selected = random_ensemble_members(pools, target_count, seed + stable_offset(source, model_name, "random"))
                        random_x, random_y, random_counts = materialize_members(pools, random_selected)
                    diffusion_params = {name: pools[name]["diffusion_params"] for name in SOURCES}
                else:
                    source_pool = pools[source]
                    if utility_key in missing_result_keys:
                        utility_idx = select_utility_indices(source_scores, target_count, seed + stable_offset(source, model_name, "utility"))
                        utility_x, utility_y = source_pool["x"][utility_idx], source_pool["y"][utility_idx]
                        utility_counts = {name: (len(utility_idx) if name == source else 0) for name in SOURCES}
                    if random_key in missing_result_keys:
                        rng = np.random.default_rng(seed + stable_offset(source, model_name, "random"))
                        replace = target_count > len(source_pool["x"])
                        random_idx = rng.choice(len(source_pool["x"]), size=target_count, replace=replace).astype(np.int64)
                        random_x, random_y = source_pool["x"][random_idx], source_pool["y"][random_idx]
                        random_counts = {name: (len(random_idx) if name == source else 0) for name in SOURCES}
                    diffusion_params = source_pool["diffusion_params"]

                method_inputs = []
                if utility_key in missing_result_keys:
                    method_inputs.append(("utility_selected", utility_x, utility_y, utility_counts, utility_key))
                if random_key in missing_result_keys:
                    method_inputs.append(("random_synthetic", random_x, random_y, random_counts, random_key))
                for method, syn_x, syn_y, counts, key in method_inputs:
                    progress.note(f"final {source}/{model_name}/{method}")
                    train_x = np.concatenate([final_real_x, syn_x], axis=0)
                    train_y = np.concatenate([final_real_y, syn_y], axis=0)
                    rows.append(
                        final_eval_row(
                            cfg,
                            args,
                            source,
                            model_name,
                            method,
                            args.ratio,
                            train_x,
                            train_y,
                            search_val_x,
                            search_val_y,
                            test_x,
                            test_y,
                            params,
                            diffusion_params,
                            counts,
                            forecaster_epochs,
                            device,
                            early_stopping_patience,
                            early_stopping_min_delta,
                        )
                    )
                    completed_result_keys.add(key)
                    write_json(results_path, rows)
                    progress.done_units += 1
                    progress.note(f"done {source}/{model_name}/{method}")

    results_csv = milestone_dir / f"{args.run_name}_results.csv"
    scores_json = milestone_dir / f"{args.run_name}_batch_scores.json"
    manifest_path = milestone_dir / f"{args.run_name}_manifest.json"
    write_csv(results_csv, rows)
    write_json(scores_json, batch_scores)
    manifest = {
        "experiment": "realized_vol_fixed_ratio",
        "run_name": args.run_name,
        "profile": args.profile,
        "ratio": float(args.ratio),
        "target": "forward_5d_log_realized_vol",
        "sources": {source: pools[source]["pool_path"] for source in SOURCES},
        "synthetic_sources": SYNTHETIC_SOURCES,
        "forecasters": sorted(best_forecasters.keys()),
        "forecaster_params": best_forecasters,
        "candidate_batch_size": candidate_batch_size,
        "candidate_batch_count": candidate_batch_count,
        "target_synthetic_count": target_count,
        "final_real_count": int(len(final_real_x)),
        "row_count": int(len(rows)),
        "seed": seed,
        "artifact_dir": str(artifacts),
        "results_csv": str(results_csv),
        "batch_scores_json": str(scores_json),
        "runtime_seconds": float(time.time() - started_at),
    }
    write_json(artifacts / "manifest.json", manifest)
    write_json(manifest_path, manifest)
    print(json.dumps({"status": "complete", **manifest}, indent=2), flush=True)


if __name__ == "__main__":
    main()
