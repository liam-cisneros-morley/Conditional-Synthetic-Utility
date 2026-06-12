from typing import Callable, Optional

import numpy as np

from src.forecasting.train_eval import train_forecaster


def select_ratio_by_validation(
    model_name: str,
    params: dict,
    real_train_x: np.ndarray,
    real_train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    ratios: list[float],
    build_synthetic: Callable[[float], tuple[np.ndarray, np.ndarray, int, dict]],
    epochs: int,
    device,
    early_stopping_patience: Optional[int],
    early_stopping_min_delta: float,
    progress_callback: Optional[Callable[[dict], None]] = None
) -> dict:
    rows = []
    best = None
    for ratio_index, ratio in enumerate(ratios):
        syn_x, syn_y, num_synthetic, extra = build_synthetic(float(ratio))
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "fit_start",
                    "ratio": float(ratio),
                    "ratio_index": ratio_index,
                    "num_ratios": len(ratios),
                    "repeat_index": 0,
                    "num_repeats": 1,
                    "num_synthetic": int(num_synthetic),
                }
            )
        train_x = np.concatenate([real_train_x, syn_x], axis=0)
        train_y = np.concatenate([real_train_y, syn_y], axis=0)
        _, val_loss = train_forecaster(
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
        row = {
            "ratio": float(ratio),
            "num_synthetic": int(num_synthetic),
            "selection_val_loss": float(val_loss),
            **extra,
        }
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "fit_end",
                    "ratio": float(ratio),
                    "ratio_index": ratio_index,
                    "num_ratios": len(ratios),
                    "repeat_index": 0,
                    "num_repeats": 1,
                    "num_synthetic": int(num_synthetic),
                    "val_loss": float(val_loss),
                }
            )
        rows.append(row)
        if best is None or row["selection_val_loss"] < best["selection_val_loss"]:
            best = row
    if progress_callback is not None:
        progress_callback({"event": "method_done", "selected": best})
    return {"selected": best, "rows": rows}


def select_ratio_by_validation_repeated(
    model_name: str,
    params: dict,
    real_train_x: np.ndarray,
    real_train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    ratios: list[float],
    build_synthetic_repeats: Callable[[float], list[tuple[np.ndarray, np.ndarray, int, dict]]],
    epochs: int,
    device,
    early_stopping_patience: Optional[int],
    early_stopping_min_delta: float,
    progress_callback: Optional[Callable[[dict], None]] = None
) -> dict:
    rows = []
    best = None
    for ratio_index, ratio in enumerate(ratios):
        candidates = build_synthetic_repeats(float(ratio))
        if not candidates:
            raise RuntimeError(f"No validation candidates were built for ratio={ratio}.")

        losses = []
        num_synthetic = None
        merged_extra = {}
        for repeat_index, (syn_x, syn_y, candidate_count, extra) in enumerate(candidates):
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "fit_start",
                        "ratio": float(ratio),
                        "ratio_index": ratio_index,
                        "num_ratios": len(ratios),
                        "repeat_index": repeat_index,
                        "num_repeats": len(candidates),
                        "num_synthetic": int(candidate_count),
                    }
                )
            train_x = np.concatenate([real_train_x, syn_x], axis=0)
            train_y = np.concatenate([real_train_y, syn_y], axis=0)
            _, val_loss = train_forecaster(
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
            losses.append(float(val_loss))
            num_synthetic = int(candidate_count)
            merged_extra.update(extra)
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "fit_end",
                        "ratio": float(ratio),
                        "ratio_index": ratio_index,
                        "num_ratios": len(ratios),
                        "repeat_index": repeat_index,
                        "num_repeats": len(candidates),
                        "num_synthetic": int(candidate_count),
                        "val_loss": float(val_loss),
                    }
                )

        row = {
            "ratio": float(ratio),
            "num_synthetic": int(num_synthetic),
            "selection_val_loss": float(np.mean(losses)),
            "selection_val_loss_std": float(np.std(losses)),
            "selection_random_repeats": int(len(candidates)),
            **merged_extra,
        }
        rows.append(row)
        if best is None or row["selection_val_loss"] < best["selection_val_loss"]:
            best = row
    if progress_callback is not None:
        progress_callback({"event": "method_done", "selected": best})
    return {"selected": best, "rows": rows}
