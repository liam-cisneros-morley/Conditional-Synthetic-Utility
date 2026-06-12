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
from src.forecasting.train_eval import predict_return_forecaster, random_search_forecaster, return_path_metrics, train_forecaster
from src.selection.ratio_selection import select_ratio_by_validation, select_ratio_by_validation_repeated
from src.selection.utility import make_candidate_batches, score_batches, select_utility_indices, synthetic_paths_to_return_supervised
from src.utils.config import ensure_dir, load_yaml
from src.utils.seeds import require_cuda, set_seed


MILESTONE_DIR = Path("results") / "milestones" / "full"


def maybe_limit(x: np.ndarray, y: Optional[np.ndarray] = None, max_rows: Optional[int] = None):
    if max_rows is None or len(x) <= max_rows:
        return (x, y) if y is not None else x
    if y is None:
        return x[:max_rows]
    return x[:max_rows], y[:max_rows]


def run_generator_pool(
    run_name: str,
    best_params: dict,
    cfg: dict,
    profile: dict,
    df,
    device,
    output_dir: Path,
    seed: int,
    selected_ratio_only: bool,
    force_selected_ratios: bool,
) -> dict:
    artifacts = Path(cfg["paths"]["artifacts_dir"]) / run_name
    pool_path = artifacts / "synthetic_pool.npz"
    if not pool_path.exists():
        raise FileNotFoundError(f"Missing synthetic pool for {run_name}: {pool_path}")

    final_metrics_path = artifacts / "final_diffusion_metrics.json"
    if not final_metrics_path.exists():
        raise FileNotFoundError(f"Missing final diffusion metrics for {run_name}: {final_metrics_path}")
    final_metrics = read_json(final_metrics_path)
    generator_type = final_metrics["generator_type"]
    best_diff_params = final_metrics.get("final_candidate_params", {})

    context = int(cfg["data"]["context_length"])
    horizon = int(cfg["data"]["horizon"])
    max_windows = profile.get("max_windows")
    max_windows = None if max_windows is None else int(max_windows)

    d_final_start, d_final_end = split_pair(cfg, "diffusion_final_train")
    final_scaler = fit_scaler(df, d_final_start, d_final_end)
    final_train_start, final_train_end = split_pair(cfg, "final_train")
    test_start, test_end = split_pair(cfg, "test")
    f_train_start, f_train_end = split_pair(cfg, "forecaster_search_train")
    f_val_start, f_val_end = split_pair(cfg, "forecaster_search_val")

    train_x, train_y, _ = make_return_forecast_windows(df, f_train_start, f_train_end, final_scaler, context, horizon)
    val_x, val_y, _ = make_return_forecast_windows(df, f_val_start, f_val_end, final_scaler, context, horizon)
    final_real_x, final_real_y, _ = make_return_forecast_windows(df, final_train_start, final_train_end, final_scaler, context, horizon)
    test_x, test_y, _ = make_return_forecast_windows(df, test_start, test_end, final_scaler, context, horizon)
    train_x, train_y = maybe_limit(train_x, train_y, max_windows)
    val_x, val_y = maybe_limit(val_x, val_y, max_windows)
    final_real_x, final_real_y = maybe_limit(final_real_x, final_real_y, max_windows)
    test_x, test_y = maybe_limit(test_x, test_y, max_windows)

    synthetic_paths = np.load(pool_path)["paths"]
    syn_x, syn_y = synthetic_paths_to_return_supervised(synthetic_paths, context, horizon)
    if len(syn_x) < int(profile["candidate_batch_size"]):
        raise RuntimeError(f"{run_name} filtered synthetic pool has {len(syn_x)} paths, fewer than candidate_batch_size={profile['candidate_batch_size']}.")

    batches = make_candidate_batches(
        len(syn_x),
        int(profile["candidate_batch_size"]),
        int(profile["num_candidate_batches"]),
        seed=seed,
    )

    run_output_dir = ensure_dir(output_dir / run_name)
    batch_scores_path = run_output_dir / "transformer_batch_scores.json"
    early_stopping_patience = int(cfg["training"].get("early_stopping_patience", 0))
    early_stopping_min_delta = float(cfg["training"].get("early_stopping_min_delta", 0.0))
    if batch_scores_path.exists():
        score_payload = read_json(batch_scores_path)
        base_loss = float(score_payload["real_only_val_loss"])
        scores = score_payload["scores"]
    else:
        base_loss, scores = score_batches(
            "transformer",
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
        write_json(
            batch_scores_path,
            {"real_only_val_loss": base_loss, "scores": scores, "source_run": run_name, "generator_type": generator_type},
        )

    selected_ratio_path = run_output_dir / "transformer_selected_ratio_results.json"
    selected_ratio_diagnostics_path = run_output_dir / "transformer_selected_ratio_diagnostics.json"
    selected_ratio_summary_path = MILESTONE_DIR / f"{run_name}_transformer_forecaster_selected_ratio_results.csv"
    if selected_ratio_only:
        final_results_path = run_output_dir / "transformer_final_results.json"
        if not final_results_path.exists():
            raise FileNotFoundError(f"Missing cached transformer final results for real_only reuse: {final_results_path}")
        if force_selected_ratios or not selected_ratio_path.exists():
            selected_rows = []
            selected_diagnostics = {}
            cached_final_rows = read_json(final_results_path)
            progress = ProgressReporter(
                f"{run_name} transformer-forecaster selected-ratio validation",
                selected_ratio_fit_units(["transformer"], profile),
            )
            progress.note("starting selected-ratio search for transformer forecaster")

            ratios = model_ratios(profile, "transformer")

            def build_utility_for_ratio(ratio: float):
                target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
                util_idx = select_utility_indices(scores, target_count, seed=seed)
                return syn_x[util_idx], syn_y[util_idx], target_count, {}

            selected_diagnostics["utility_selected"] = select_ratio_by_validation(
                "transformer",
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
                progress.callback("transformer", "utility_selected"),
            )

            random_selection_cache = {}
            random_repeat_count = int(profile["random_repeats"])

            def build_random_repeats_for_ratio(ratio: float):
                target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
                ratio_rng = np.random.default_rng(seed + int(round(float(ratio) * 1_000_000)))
                idxs = [ratio_rng.choice(len(syn_x), size=target_count, replace=False) for _ in range(random_repeat_count)]
                random_selection_cache[float(ratio)] = idxs
                return [(syn_x[idx], syn_y[idx], target_count, {}) for idx in idxs]

            selected_diagnostics["random_synthetic"] = select_ratio_by_validation_repeated(
                "transformer",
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
                progress.callback("transformer", "random_synthetic"),
            )

            util_selected = selected_diagnostics["utility_selected"]["selected"]
            util_ratio = float(util_selected["ratio"])
            util_target_count = int(util_selected["num_synthetic"])
            util_idx = select_utility_indices(scores, util_target_count, seed=seed)
            util_x = np.concatenate([final_real_x, syn_x[util_idx]], axis=0)
            util_y = np.concatenate([final_real_y, syn_y[util_idx]], axis=0)
            util_meta = metadata_row(cfg, "full", run_name, generator_type, "transformer", "utility_selected", util_ratio, util_target_count, best_params, best_diff_params)
            progress.note(f"transformer/utility_selected final test retrain ratio={util_ratio:.4g}")
            util_model, _ = train_forecaster("transformer", best_params, util_x, util_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
            util_pred = predict_return_forecaster("transformer", util_model, test_x, horizon, device)
            selected_rows.append(
                {
                    **util_meta,
                    "ratio_selection_metric": "validation_mse",
                    "selected_ratio": util_ratio,
                    "selected_val_loss": float(util_selected["selection_val_loss"]),
                    **return_path_metrics(test_y, util_pred, final_scaler.mean, final_scaler.std),
                }
            )

            rand_selected = selected_diagnostics["random_synthetic"]["selected"]
            rand_ratio = float(rand_selected["ratio"])
            rand_target_count = int(rand_selected["num_synthetic"])
            rand_metric_rows = []
            progress.note(f"transformer/random_synthetic final test retrain ratio={rand_ratio:.4g} repeats={random_repeat_count}")
            for idx in random_selection_cache.get(rand_ratio, []):
                rand_x = np.concatenate([final_real_x, syn_x[idx]], axis=0)
                rand_y = np.concatenate([final_real_y, syn_y[idx]], axis=0)
                rand_model, _ = train_forecaster("transformer", best_params, rand_x, rand_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
                rand_pred = predict_return_forecaster("transformer", rand_model, test_x, horizon, device)
                rand_metric_rows.append(return_path_metrics(test_y, rand_pred, final_scaler.mean, final_scaler.std))
            rand_meta = metadata_row(cfg, "full", run_name, generator_type, "transformer", "random_synthetic", rand_ratio, rand_target_count, best_params, best_diff_params)
            selected_rows.append(
                {
                    **rand_meta,
                    "ratio_selection_metric": "validation_mse",
                    "selected_ratio": rand_ratio,
                    "selected_val_loss": float(rand_selected["selection_val_loss"]),
                    **average_metric_rows(rand_metric_rows),
                }
            )
            real_row = find_final_result_row(cached_final_rows, "transformer", "real_only", 0.0)
            real_row.update(
                {
                    "ratio_selection_metric": "none",
                    "selected_ratio": 0.0,
                    "selected_val_loss": float(base_loss),
                }
            )
            selected_rows.append(real_row)
            write_json(selected_ratio_path, selected_rows)
            write_json(selected_ratio_diagnostics_path, selected_diagnostics)
            write_csv(selected_ratio_summary_path, selected_rows)
            progress.note(f"wrote selected-ratio outputs to {selected_ratio_summary_path}")
        return {"run_name": run_name, "generator_type": generator_type, "selected_ratio_rows": len(read_json(selected_ratio_path)), "selected_ratio_only": True}

    rows = []
    regime_rows = []
    selected_rows = []
    selected_diagnostics = {}
    base_meta = metadata_row(cfg, "full", run_name, generator_type, "transformer", "real_only", 0.0, 0, best_params, best_diff_params)
    real_model, _ = train_forecaster("transformer", best_params, final_real_x, final_real_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
    real_pred = predict_return_forecaster("transformer", real_model, test_x, horizon, device)
    rows.append({**base_meta, **return_path_metrics(test_y, real_pred, final_scaler.mean, final_scaler.std)})
    append_regime_rows(regime_rows, base_meta, test_x, test_y, real_pred, final_scaler.mean, final_scaler.std)

    ratios = model_ratios(profile, "transformer")

    def build_utility_for_ratio(ratio: float):
        target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
        util_idx = select_utility_indices(scores, target_count, seed=seed)
        return syn_x[util_idx], syn_y[util_idx], target_count, {}

    selected_diagnostics["utility_selected"] = select_ratio_by_validation(
        "transformer",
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

    selected_diagnostics["random_synthetic"] = select_ratio_by_validation_repeated(
        "transformer",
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

    rng = np.random.default_rng(seed)
    for ratio in ratios:
        target_count = min(max(1, int(float(ratio) * len(final_real_x))), len(syn_x))
        util_idx = select_utility_indices(scores, target_count, seed=seed)
        util_x = np.concatenate([final_real_x, syn_x[util_idx]], axis=0)
        util_y = np.concatenate([final_real_y, syn_y[util_idx]], axis=0)
        util_meta = metadata_row(cfg, "full", run_name, generator_type, "transformer", "utility_selected", float(ratio), int(target_count), best_params, best_diff_params)
        util_model, _ = train_forecaster("transformer", best_params, util_x, util_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
        util_pred = predict_return_forecaster("transformer", util_model, test_x, horizon, device)
        rows.append({**util_meta, **return_path_metrics(test_y, util_pred, final_scaler.mean, final_scaler.std)})
        append_regime_rows(regime_rows, util_meta, test_x, test_y, util_pred, final_scaler.mean, final_scaler.std)

        random_metric_rows = []
        random_regime_rows = []
        for _ in range(int(profile["random_repeats"])):
            rand_idx = rng.choice(len(syn_x), size=target_count, replace=False)
            rand_x = np.concatenate([final_real_x, syn_x[rand_idx]], axis=0)
            rand_y = np.concatenate([final_real_y, syn_y[rand_idx]], axis=0)
            rand_model, _ = train_forecaster("transformer", best_params, rand_x, rand_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
            rand_pred = predict_return_forecaster("transformer", rand_model, test_x, horizon, device)
            random_metric_rows.append(return_path_metrics(test_y, rand_pred, final_scaler.mean, final_scaler.std))
            random_meta = metadata_row(cfg, "full", run_name, generator_type, "transformer", "random_synthetic", float(ratio), int(target_count), best_params, best_diff_params)
            append_regime_rows(random_regime_rows, random_meta, test_x, test_y, rand_pred, final_scaler.mean, final_scaler.std)
        random_meta = metadata_row(cfg, "full", run_name, generator_type, "transformer", "random_synthetic", float(ratio), int(target_count), best_params, best_diff_params)
        rows.append({**random_meta, **average_metric_rows(random_metric_rows)})
        regime_rows.extend(average_repeated_regime_rows(random_regime_rows))

    util_selected = selected_diagnostics["utility_selected"]["selected"]
    util_ratio = float(util_selected["ratio"])
    util_target_count = int(util_selected["num_synthetic"])
    util_idx = select_utility_indices(scores, util_target_count, seed=seed)
    util_x = np.concatenate([final_real_x, syn_x[util_idx]], axis=0)
    util_y = np.concatenate([final_real_y, syn_y[util_idx]], axis=0)
    util_meta = metadata_row(cfg, "full", run_name, generator_type, "transformer", "utility_selected", util_ratio, util_target_count, best_params, best_diff_params)
    util_model, _ = train_forecaster("transformer", best_params, util_x, util_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
    util_pred = predict_return_forecaster("transformer", util_model, test_x, horizon, device)
    selected_rows.append(
        {
            **util_meta,
            "ratio_selection_metric": "validation_mse",
            "selected_ratio": util_ratio,
            "selected_val_loss": float(util_selected["selection_val_loss"]),
            **return_path_metrics(test_y, util_pred, final_scaler.mean, final_scaler.std),
        }
    )

    rand_selected = selected_diagnostics["random_synthetic"]["selected"]
    rand_ratio = float(rand_selected["ratio"])
    rand_target_count = int(rand_selected["num_synthetic"])
    rand_metric_rows = []
    for idx in random_selection_cache.get(rand_ratio, []):
        rand_x = np.concatenate([final_real_x, syn_x[idx]], axis=0)
        rand_y = np.concatenate([final_real_y, syn_y[idx]], axis=0)
        rand_model, _ = train_forecaster("transformer", best_params, rand_x, rand_y, test_x, test_y, int(profile["forecaster_epochs"]), device)
        rand_pred = predict_return_forecaster("transformer", rand_model, test_x, horizon, device)
        rand_metric_rows.append(return_path_metrics(test_y, rand_pred, final_scaler.mean, final_scaler.std))
    rand_meta = metadata_row(cfg, "full", run_name, generator_type, "transformer", "random_synthetic", rand_ratio, rand_target_count, best_params, best_diff_params)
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
            "selected_val_loss": float(base_loss),
            **return_path_metrics(test_y, real_pred, final_scaler.mean, final_scaler.std),
        }
    )

    write_json(run_output_dir / "transformer_final_results.json", rows)
    write_json(run_output_dir / "transformer_regime_results.json", regime_rows)
    write_json(selected_ratio_path, selected_rows)
    write_json(selected_ratio_diagnostics_path, selected_diagnostics)
    write_csv(MILESTONE_DIR / f"{run_name}_transformer_forecaster_results.csv", rows)
    write_csv(MILESTONE_DIR / f"{run_name}_transformer_forecaster_regime_results.csv", regime_rows)
    write_csv(selected_ratio_summary_path, selected_rows)
    return {"run_name": run_name, "generator_type": generator_type, "rows": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--search-space", default="config/return_search_spaces.yaml")
    parser.add_argument("--output-dir", default="artifacts/transformer_forecaster_extension")
    parser.add_argument("--run-names", nargs="+", default=["full_011_tcn_filter", "full_012_lstm_filter", "full_013_transformer_filter"])
    parser.add_argument("--force-search", action="store_true")
    parser.add_argument("--selected-ratio-only", action="store_true", help="Only run validation-selected ratio search and final selected test evaluation from cached transformer scores.")
    parser.add_argument("--force-selected-ratios", action="store_true", help="Overwrite selected-ratio outputs without forcing search or scoring.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    spaces = load_yaml(args.search_space)
    profile = cfg["full"]
    seed = int(cfg["seed"])
    set_seed(seed)
    device = require_cuda()
    output_dir = ensure_dir(Path(args.output_dir))

    df = load_spy_prices(cfg["paths"]["raw_data_dir"])
    d_final_start, d_final_end = split_pair(cfg, "diffusion_final_train")
    final_scaler = fit_scaler(df, d_final_start, d_final_end)
    context = int(cfg["data"]["context_length"])
    horizon = int(cfg["data"]["horizon"])
    f_train_start, f_train_end = split_pair(cfg, "forecaster_search_train")
    f_val_start, f_val_end = split_pair(cfg, "forecaster_search_val")
    train_x, train_y, _ = make_return_forecast_windows(df, f_train_start, f_train_end, final_scaler, context, horizon)
    val_x, val_y, _ = make_return_forecast_windows(df, f_val_start, f_val_end, final_scaler, context, horizon)

    search_path = output_dir / "transformer_forecaster_search.json"
    early_stopping_patience = int(cfg["training"].get("early_stopping_patience", 0))
    early_stopping_min_delta = float(cfg["training"].get("early_stopping_min_delta", 0.0))
    if args.force_search or not search_path.exists():
        best_params, search_rows = random_search_forecaster(
            "transformer",
            spaces["forecasters"]["transformer"],
            trials=forecaster_trials(profile),
            train_x=train_x,
            train_y=train_y,
            val_x=val_x,
            val_y=val_y,
            epochs=int(profile["forecaster_epochs"]),
            seed=seed + 3,
            device=device,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
        )
        write_json(search_path, {"best_params": best_params, "rows": search_rows})
    search = read_json(search_path)
    best_params = search["best_params"]

    summaries = []
    for run_name in args.run_names:
        summaries.append(
            run_generator_pool(
                run_name,
                best_params,
                cfg,
                profile,
                df,
                device,
                output_dir,
                seed,
                args.selected_ratio_only,
                args.force_selected_ratios,
            )
        )

    write_json(output_dir / "manifest.json", {"status": "ok", "best_params": best_params, "runs": summaries, "ratio_selection_mode": "validation_mse"})
    print(json.dumps({"status": "ok", "runs": summaries}, indent=2))


if __name__ == "__main__":
    main()
