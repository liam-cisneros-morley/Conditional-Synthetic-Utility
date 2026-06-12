import argparse
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from src.data.preprocess import fit_scaler, load_spy_prices, make_return_forecast_windows
from src.experiments.run_return_experiment import (
    append_regime_rows,
    average_metric_rows,
    average_repeated_regime_rows,
    find_final_result_row,
    forecaster_trials,
    metadata_row,
    model_ratios,
    ProgressReporter,
    read_json,
    selected_ratio_fit_units,
    split_pair,
    write_csv,
    write_json,
)
from src.forecasting.train_eval import predict_return_forecaster, return_path_metrics, train_forecaster
from src.selection.utility import synthetic_paths_to_return_supervised
from src.selection.ratio_selection import select_ratio_by_validation, select_ratio_by_validation_repeated
from src.utils.config import ensure_dir, load_yaml
from src.utils.seeds import require_cuda, set_seed


SOURCES = {
    "tcn": "full_011_tcn_filter",
    "lstm": "full_012_lstm_filter",
    "transformer": "full_013_transformer_filter",
}


def maybe_limit(x: np.ndarray, y: Optional[np.ndarray] = None, max_rows: Optional[int] = None):
    if max_rows is None or len(x) <= max_rows:
        return (x, y) if y is not None else x
    if y is None:
        return x[:max_rows]
    return x[:max_rows], y[:max_rows]


def balanced_counts(total: int, names: list[str]) -> dict[str, int]:
    base = total // len(names)
    rem = total % len(names)
    return {name: base + (1 if i < rem else 0) for i, name in enumerate(names)}


def load_source_pools(cfg: dict, context: int, horizon: int) -> dict[str, dict]:
    pools = {}
    for source, run_name in SOURCES.items():
        paths = np.load(Path(cfg["paths"]["artifacts_dir"]) / run_name / "synthetic_pool.npz")["paths"]
        x, y = synthetic_paths_to_return_supervised(paths, context, horizon)
        metrics = read_json(Path(cfg["paths"]["artifacts_dir"]) / run_name / "final_diffusion_metrics.json")
        pools[source] = {
            "run_name": run_name,
            "paths": paths,
            "x": x,
            "y": y,
            "diffusion_params": metrics.get("final_candidate_params", {}),
        }
    return pools


def make_ensemble_batches(pools: dict[str, dict], batch_size: int, num_batches: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    names = list(pools.keys())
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
        xs.append(pools[source]["x"][idx])
        ys.append(pools[source]["y"][idx])
        counts[source] = int(len(idx))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), counts


def score_ensemble_batches(
    model_name: str,
    params: dict,
    real_train_x: np.ndarray,
    real_train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    pools: dict[str, dict],
    batches: list[dict],
    epochs: int,
    device,
    early_stopping_patience: Optional[int],
    early_stopping_min_delta: float,
) -> tuple[float, list[dict]]:
    _, base_loss = train_forecaster(
        model_name,
        params,
        real_train_x,
        real_train_y,
        val_x,
        val_y,
        epochs,
        device,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
    )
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
                "members": {source: idx.tolist() for source, idx in batch["members"].items()},
                "source_counts": counts,
                "batch_y_mean": float(batch_y.mean()),
                "batch_y_std": float(batch_y.std()),
                "val_loss": float(loss),
                "utility": float(base_loss - loss),
            }
        )
    return float(base_loss), scores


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
    return {
        source: rng.choice(len(pools[source]["x"]), size=count, replace=False).astype(np.int64)
        for source, count in counts.items()
    }


def materialize_selected(pools: dict[str, dict], selected: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    xs = []
    ys = []
    counts = {}
    for source, idx in selected.items():
        if len(idx) == 0:
            counts[source] = 0
            continue
        xs.append(pools[source]["x"][idx])
        ys.append(pools[source]["y"][idx])
        counts[source] = int(len(idx))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), counts


def add_source_counts(row: dict, counts: dict[str, int]) -> dict:
    total = sum(counts.values())
    out = dict(row)
    for source in SOURCES:
        count = int(counts.get(source, 0))
        out[f"num_{source}_synthetic"] = count
        out[f"fraction_{source}_synthetic"] = float(count / total) if total else 0.0
    return out


def load_best_forecasters() -> dict:
    base = read_json(Path("artifacts/full_011_tcn_filter/forecaster_search.json"))["best_params"]
    transformer = read_json(Path("artifacts/transformer_forecaster_extension/transformer_forecaster_search.json"))["best_params"]
    return {**base, "transformer": transformer}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--profile", choices=["smoke", "full"], default="full")
    parser.add_argument("--run-name", default="full_014_ensemble_filter")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--selected-ratio-only", action="store_true", help="Only run validation-selected ratio search and final selected test evaluation from cached scores.")
    parser.add_argument("--force-selected-ratios", action="store_true", help="Overwrite selected-ratio outputs without forcing upstream artifacts.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    profile = cfg[args.profile]
    seed = int(cfg["seed"])
    set_seed(seed)
    device = require_cuda()
    artifacts = ensure_dir(Path(cfg["paths"]["artifacts_dir"]) / args.run_name)
    milestone_dir = ensure_dir(Path("results") / "milestones" / args.profile)

    context = int(cfg["data"]["context_length"])
    horizon = int(cfg["data"]["horizon"])
    max_windows = profile.get("max_windows")
    max_windows = None if max_windows is None else int(max_windows)
    df = load_spy_prices(cfg["paths"]["raw_data_dir"])
    d_final_start, d_final_end = split_pair(cfg, "diffusion_final_train")
    final_scaler = fit_scaler(df, d_final_start, d_final_end)
    pools = load_source_pools(cfg, context, horizon)
    best_forecasters = load_best_forecasters()

    f_train_start, f_train_end = split_pair(cfg, "forecaster_search_train")
    f_val_start, f_val_end = split_pair(cfg, "forecaster_search_val")
    final_train_start, final_train_end = split_pair(cfg, "final_train")
    test_start, test_end = split_pair(cfg, "test")
    train_x, train_y, _ = make_return_forecast_windows(df, f_train_start, f_train_end, final_scaler, context, horizon)
    val_x, val_y, _ = make_return_forecast_windows(df, f_val_start, f_val_end, final_scaler, context, horizon)
    final_real_x, final_real_y, _ = make_return_forecast_windows(df, final_train_start, final_train_end, final_scaler, context, horizon)
    test_x, test_y, _ = make_return_forecast_windows(df, test_start, test_end, final_scaler, context, horizon)
    train_x, train_y = maybe_limit(train_x, train_y, max_windows)
    val_x, val_y = maybe_limit(val_x, val_y, max_windows)
    final_real_x, final_real_y = maybe_limit(final_real_x, final_real_y, max_windows)
    test_x, test_y = maybe_limit(test_x, test_y, max_windows)

    batches_path = artifacts / "ensemble_candidate_batches.json"
    if args.force or not batches_path.exists():
        batches = make_ensemble_batches(
            pools,
            int(profile["candidate_batch_size"]),
            int(profile["num_candidate_batches"]),
            seed,
        )
        write_json(
            batches_path,
            [
                {"batch_id": batch["batch_id"], "members": {source: idx.tolist() for source, idx in batch["members"].items()}}
                for batch in batches
            ],
        )
    else:
        loaded = read_json(batches_path)
        batches = [
            {"batch_id": row["batch_id"], "members": {source: np.asarray(idx, dtype=np.int64) for source, idx in row["members"].items()}}
            for row in loaded
        ]

    early_stopping_patience = int(cfg["training"].get("early_stopping_patience", 0))
    early_stopping_min_delta = float(cfg["training"].get("early_stopping_min_delta", 0.0))
    scores_path = artifacts / "ensemble_batch_scores.json"
    if args.force or not scores_path.exists():
        all_scores = {}
        for model_name, params in best_forecasters.items():
            base_loss, scores = score_ensemble_batches(
                model_name,
                params,
                train_x,
                train_y,
                val_x,
                val_y,
                pools,
                batches,
                int(profile["forecaster_epochs"]),
                device,
                early_stopping_patience,
                early_stopping_min_delta,
            )
            all_scores[model_name] = {"real_only_val_loss": base_loss, "scores": scores}
        write_json(scores_path, all_scores)
    batch_scores = read_json(scores_path)

    final_results_path = artifacts / "ensemble_final_results.json"
    final_regime_path = artifacts / "ensemble_regime_results.json"
    selected_ratio_path = artifacts / "selected_ratio_results.json"
    selected_ratio_diagnostics_path = artifacts / "selected_ratio_diagnostics.json"
    selected_ratio_summary_path = milestone_dir / f"{args.run_name}_selected_ratio_results.csv"
    if args.selected_ratio_only:
        if not final_results_path.exists():
            raise FileNotFoundError(f"Missing cached final results for real_only reuse: {final_results_path}")
        if args.force_selected_ratios or not selected_ratio_path.exists():
            selected_rows = []
            selected_diagnostics = {}
            ensemble_diff_params = {source: pools[source]["diffusion_params"] for source in SOURCES}
            pool_size = sum(len(pools[source]["x"]) for source in SOURCES)
            cached_final_rows = read_json(final_results_path)
            progress = ProgressReporter(
                f"{args.run_name} selected-ratio validation",
                selected_ratio_fit_units(list(best_forecasters.keys()), profile, include_bootstrap=False),
            )
            progress.note(f"starting selected-ratio search for {len(best_forecasters)} forecasters")
            for model_index, (model_name, params) in enumerate(best_forecasters.items(), start=1):
                progress.note(f"forecaster {model_index}/{len(best_forecasters)}: {model_name}")
                scores = batch_scores[model_name]["scores"]
                ratios = model_ratios(profile, model_name)
                selected_diagnostics[model_name] = {}

                def build_utility_for_ratio(ratio: float):
                    target_count = min(max(1, int(float(ratio) * len(final_real_x))), pool_size)
                    util_members = select_ensemble_members(scores, target_count, seed)
                    util_syn_x, util_syn_y, util_counts = materialize_selected(pools, util_members)
                    return util_syn_x, util_syn_y, target_count, {f"num_{source}_synthetic": util_counts.get(source, 0) for source in SOURCES}

                selected_diagnostics[model_name]["utility_selected"] = select_ratio_by_validation(
                    model_name,
                    params,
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
                random_repeat_count = int(profile["random_repeats"])

                def build_random_repeats_for_ratio(ratio: float):
                    target_count = min(max(1, int(float(ratio) * len(final_real_x))), pool_size)
                    members = [random_ensemble_members(pools, target_count, seed + repeat) for repeat in range(random_repeat_count)]
                    random_selection_cache[float(ratio)] = members
                    candidates = []
                    for selected_members in members:
                        syn_x_selected, syn_y_selected, counts = materialize_selected(pools, selected_members)
                        candidates.append(
                            (
                                syn_x_selected,
                                syn_y_selected,
                                target_count,
                                {f"num_{source}_synthetic": counts.get(source, 0) for source in SOURCES},
                            )
                        )
                    return candidates

                selected_diagnostics[model_name]["random_synthetic"] = select_ratio_by_validation_repeated(
                    model_name,
                    params,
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

                util_selected = selected_diagnostics[model_name]["utility_selected"]["selected"]
                util_ratio = float(util_selected["ratio"])
                util_target_count = int(util_selected["num_synthetic"])
                util_members = select_ensemble_members(scores, util_target_count, seed)
                util_syn_x, util_syn_y, util_counts = materialize_selected(pools, util_members)
                util_x = np.concatenate([final_real_x, util_syn_x], axis=0)
                util_y = np.concatenate([final_real_y, util_syn_y], axis=0)
                util_meta = metadata_row(cfg, args.profile, args.run_name, "ensemble", model_name, "utility_selected", util_ratio, util_target_count, params, ensemble_diff_params)
                progress.note(f"{model_name}/utility_selected final test retrain ratio={util_ratio:.4g}")
                util_model, _ = train_forecaster(model_name, params, util_x, util_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                util_pred = predict_return_forecaster(model_name, util_model, test_x, horizon, device)
                selected_rows.append(
                    add_source_counts(
                        {
                            **util_meta,
                            "ratio_selection_metric": "validation_mse",
                            "selected_ratio": util_ratio,
                            "selected_val_loss": float(util_selected["selection_val_loss"]),
                            **return_path_metrics(test_y, util_pred, final_scaler.mean, final_scaler.std),
                        },
                        util_counts,
                    )
                )

                rand_selected = selected_diagnostics[model_name]["random_synthetic"]["selected"]
                rand_ratio = float(rand_selected["ratio"])
                rand_target_count = int(rand_selected["num_synthetic"])
                rand_metric_rows = []
                rand_counts_accum = []
                progress.note(f"{model_name}/random_synthetic final test retrain ratio={rand_ratio:.4g} repeats={random_repeat_count}")
                for members in random_selection_cache.get(rand_ratio, []):
                    rand_syn_x, rand_syn_y, rand_counts = materialize_selected(pools, members)
                    rand_counts_accum.append(rand_counts)
                    rand_x = np.concatenate([final_real_x, rand_syn_x], axis=0)
                    rand_y = np.concatenate([final_real_y, rand_syn_y], axis=0)
                    rand_model, _ = train_forecaster(model_name, params, rand_x, rand_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                    rand_pred = predict_return_forecaster(model_name, rand_model, test_x, horizon, device)
                    rand_metric_rows.append(return_path_metrics(test_y, rand_pred, final_scaler.mean, final_scaler.std))
                avg_counts = {
                    source: int(round(np.mean([counts.get(source, 0) for counts in rand_counts_accum])))
                    for source in SOURCES
                }
                rand_meta = metadata_row(cfg, args.profile, args.run_name, "ensemble", model_name, "random_synthetic", rand_ratio, rand_target_count, params, ensemble_diff_params)
                selected_rows.append(
                    add_source_counts(
                        {
                            **rand_meta,
                            "ratio_selection_metric": "validation_mse",
                            "selected_ratio": rand_ratio,
                            "selected_val_loss": float(rand_selected["selection_val_loss"]),
                            **average_metric_rows(rand_metric_rows),
                        },
                        avg_counts,
                    )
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
            write_json(selected_ratio_path, selected_rows)
            write_json(selected_ratio_diagnostics_path, selected_diagnostics)
            write_csv(selected_ratio_summary_path, selected_rows)
            progress.note(f"wrote selected-ratio outputs to {selected_ratio_summary_path}")
        write_json(
            milestone_dir / f"{args.run_name}_manifest.json",
            {
                "run_name": args.run_name,
                "profile": args.profile,
                "experiment": "balanced_ensemble_generator_batches",
                "generator_type": "ensemble",
                "source_runs": SOURCES,
                "cuda_device": torch.cuda.get_device_name(0),
                "artifact_dir": str(artifacts),
                "summary_csv": str(milestone_dir / f"{args.run_name}_final_results.csv"),
                "regime_summary_csv": str(milestone_dir / f"{args.run_name}_regime_results.csv"),
                "selected_ratio_summary_csv": str(selected_ratio_summary_path),
                "num_selected_ratio_rows": len(read_json(selected_ratio_path)),
                "ratio_selection_mode": "validation_mse",
                "reused_batch_scores": str(scores_path),
            },
        )
        print(json.dumps({"status": "ok", "profile": args.profile, "run_name": args.run_name, "selected_ratio_rows": len(read_json(selected_ratio_path)), "selected_ratio_only": True}, indent=2))
        return

    if args.force or not final_results_path.exists() or not final_regime_path.exists() or not selected_ratio_path.exists():
        rows = []
        regime_rows = []
        selected_rows = []
        selected_diagnostics = {}
        ensemble_diff_params = {source: pools[source]["diffusion_params"] for source in SOURCES}
        for model_name, params in best_forecasters.items():
            base_meta = metadata_row(cfg, args.profile, args.run_name, "ensemble", model_name, "real_only", 0.0, 0, params, ensemble_diff_params)
            real_model, _ = train_forecaster(model_name, params, final_real_x, final_real_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
            real_pred = predict_return_forecaster(model_name, real_model, test_x, horizon, device)
            rows.append(add_source_counts({**base_meta, **return_path_metrics(test_y, real_pred, final_scaler.mean, final_scaler.std)}, {}))
            append_regime_rows(regime_rows, base_meta, test_x, test_y, real_pred, final_scaler.mean, final_scaler.std)

            scores = batch_scores[model_name]["scores"]
            ratios = model_ratios(profile, model_name)
            selected_diagnostics[model_name] = {}

            def build_utility_for_ratio(ratio: float):
                target_count = min(max(1, int(float(ratio) * len(final_real_x))), sum(len(pools[source]["x"]) for source in SOURCES))
                util_members = select_ensemble_members(scores, target_count, seed)
                util_syn_x, util_syn_y, util_counts = materialize_selected(pools, util_members)
                return util_syn_x, util_syn_y, target_count, {f"num_{source}_synthetic": util_counts.get(source, 0) for source in SOURCES}

            selected_diagnostics[model_name]["utility_selected"] = select_ratio_by_validation(
                model_name,
                params,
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
                target_count = min(max(1, int(float(ratio) * len(final_real_x))), sum(len(pools[source]["x"]) for source in SOURCES))
                members = [random_ensemble_members(pools, target_count, seed + repeat) for repeat in range(random_repeat_count)]
                random_selection_cache[float(ratio)] = members
                candidates = []
                for selected_members in members:
                    syn_x_selected, syn_y_selected, counts = materialize_selected(pools, selected_members)
                    candidates.append(
                        (
                            syn_x_selected,
                            syn_y_selected,
                            target_count,
                            {f"num_{source}_synthetic": counts.get(source, 0) for source in SOURCES},
                        )
                    )
                return candidates

            selected_diagnostics[model_name]["random_synthetic"] = select_ratio_by_validation_repeated(
                model_name,
                params,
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

            for ratio in model_ratios(profile, model_name):
                target_count = min(max(1, int(float(ratio) * len(final_real_x))), sum(len(pools[source]["x"]) for source in SOURCES))

                util_members = select_ensemble_members(scores, target_count, seed)
                util_syn_x, util_syn_y, util_counts = materialize_selected(pools, util_members)
                util_x = np.concatenate([final_real_x, util_syn_x], axis=0)
                util_y = np.concatenate([final_real_y, util_syn_y], axis=0)
                util_meta = metadata_row(cfg, args.profile, args.run_name, "ensemble", model_name, "utility_selected", float(ratio), int(target_count), params, ensemble_diff_params)
                util_model, _ = train_forecaster(model_name, params, util_x, util_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                util_pred = predict_return_forecaster(model_name, util_model, test_x, horizon, device)
                rows.append(add_source_counts({**util_meta, **return_path_metrics(test_y, util_pred, final_scaler.mean, final_scaler.std)}, util_counts))
                append_regime_rows(regime_rows, util_meta, test_x, test_y, util_pred, final_scaler.mean, final_scaler.std)

                random_metric_rows = []
                random_regime_rows = []
                random_counts_accum = []
                for repeat in range(int(profile["random_repeats"])):
                    random_members = random_ensemble_members(pools, target_count, seed + repeat)
                    rand_syn_x, rand_syn_y, rand_counts = materialize_selected(pools, random_members)
                    random_counts_accum.append(rand_counts)
                    rand_x = np.concatenate([final_real_x, rand_syn_x], axis=0)
                    rand_y = np.concatenate([final_real_y, rand_syn_y], axis=0)
                    rand_model, _ = train_forecaster(model_name, params, rand_x, rand_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                    rand_pred = predict_return_forecaster(model_name, rand_model, test_x, horizon, device)
                    random_metric_rows.append(return_path_metrics(test_y, rand_pred, final_scaler.mean, final_scaler.std))
                    random_meta = metadata_row(cfg, args.profile, args.run_name, "ensemble", model_name, "random_synthetic", float(ratio), int(target_count), params, ensemble_diff_params)
                    append_regime_rows(random_regime_rows, random_meta, test_x, test_y, rand_pred, final_scaler.mean, final_scaler.std)
                avg_counts = {
                    source: int(round(np.mean([counts.get(source, 0) for counts in random_counts_accum])))
                    for source in SOURCES
                }
                random_meta = metadata_row(cfg, args.profile, args.run_name, "ensemble", model_name, "random_synthetic", float(ratio), int(target_count), params, ensemble_diff_params)
                rows.append(add_source_counts({**random_meta, **average_metric_rows(random_metric_rows)}, avg_counts))
                regime_rows.extend(average_repeated_regime_rows(random_regime_rows))

            util_selected = selected_diagnostics[model_name]["utility_selected"]["selected"]
            util_ratio = float(util_selected["ratio"])
            util_target_count = int(util_selected["num_synthetic"])
            util_members = select_ensemble_members(scores, util_target_count, seed)
            util_syn_x, util_syn_y, util_counts = materialize_selected(pools, util_members)
            util_x = np.concatenate([final_real_x, util_syn_x], axis=0)
            util_y = np.concatenate([final_real_y, util_syn_y], axis=0)
            util_meta = metadata_row(cfg, args.profile, args.run_name, "ensemble", model_name, "utility_selected", util_ratio, util_target_count, params, ensemble_diff_params)
            util_model, _ = train_forecaster(model_name, params, util_x, util_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
            util_pred = predict_return_forecaster(model_name, util_model, test_x, horizon, device)
            selected_rows.append(
                add_source_counts(
                    {
                        **util_meta,
                        "ratio_selection_metric": "validation_mse",
                        "selected_ratio": util_ratio,
                        "selected_val_loss": float(util_selected["selection_val_loss"]),
                        **return_path_metrics(test_y, util_pred, final_scaler.mean, final_scaler.std),
                    },
                    util_counts,
                )
            )

            rand_selected = selected_diagnostics[model_name]["random_synthetic"]["selected"]
            rand_ratio = float(rand_selected["ratio"])
            rand_target_count = int(rand_selected["num_synthetic"])
            rand_metric_rows = []
            rand_counts_accum = []
            for members in random_selection_cache.get(rand_ratio, []):
                rand_syn_x, rand_syn_y, rand_counts = materialize_selected(pools, members)
                rand_counts_accum.append(rand_counts)
                rand_x = np.concatenate([final_real_x, rand_syn_x], axis=0)
                rand_y = np.concatenate([final_real_y, rand_syn_y], axis=0)
                rand_model, _ = train_forecaster(model_name, params, rand_x, rand_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                rand_pred = predict_return_forecaster(model_name, rand_model, test_x, horizon, device)
                rand_metric_rows.append(return_path_metrics(test_y, rand_pred, final_scaler.mean, final_scaler.std))
            avg_counts = {
                source: int(round(np.mean([counts.get(source, 0) for counts in rand_counts_accum])))
                for source in SOURCES
            }
            rand_meta = metadata_row(cfg, args.profile, args.run_name, "ensemble", model_name, "random_synthetic", rand_ratio, rand_target_count, params, ensemble_diff_params)
            selected_rows.append(
                add_source_counts(
                    {
                        **rand_meta,
                        "ratio_selection_metric": "validation_mse",
                        "selected_ratio": rand_ratio,
                        "selected_val_loss": float(rand_selected["selection_val_loss"]),
                        **average_metric_rows(rand_metric_rows),
                    },
                    avg_counts,
                )
            )

            selected_rows.append(
                add_source_counts(
                    {
                        **base_meta,
                        "ratio_selection_metric": "none",
                        "selected_ratio": 0.0,
                        "selected_val_loss": float(batch_scores[model_name]["real_only_val_loss"]),
                        **return_path_metrics(test_y, real_pred, final_scaler.mean, final_scaler.std),
                    },
                    {},
                )
            )

        write_json(final_results_path, rows)
        write_json(final_regime_path, regime_rows)
        write_json(selected_ratio_path, selected_rows)
        write_json(selected_ratio_diagnostics_path, selected_diagnostics)
        write_csv(milestone_dir / f"{args.run_name}_final_results.csv", rows)
        write_csv(milestone_dir / f"{args.run_name}_regime_results.csv", regime_rows)
        write_csv(selected_ratio_summary_path, selected_rows)

    rows = read_json(final_results_path)
    write_json(
        milestone_dir / f"{args.run_name}_manifest.json",
        {
            "run_name": args.run_name,
            "profile": args.profile,
            "experiment": "balanced_ensemble_generator_batches",
            "generator_type": "ensemble",
            "source_runs": SOURCES,
            "cuda_device": torch.cuda.get_device_name(0),
            "artifact_dir": str(artifacts),
            "summary_csv": str(milestone_dir / f"{args.run_name}_final_results.csv"),
            "regime_summary_csv": str(milestone_dir / f"{args.run_name}_regime_results.csv"),
            "num_result_rows": len(rows),
        },
    )
    print(json.dumps({"status": "ok", "profile": args.profile, "run_name": args.run_name, "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
