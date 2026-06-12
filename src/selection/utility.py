import numpy as np
from typing import Optional

from src.forecasting.train_eval import train_forecaster


def synthetic_paths_to_supervised(paths: np.ndarray, context_length: int, horizon: int, mu: float, sigma: float, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    arr = paths.squeeze(1).astype(np.float32)
    x = arr[:, :context_length, None]
    future_std = arr[:, context_length : context_length + horizon]
    future_raw = future_std * sigma + mu
    rv = np.sqrt(252.0 / horizon * np.sum(future_raw**2, axis=1))
    y = np.log(epsilon + rv).astype(np.float32)
    return x, y


def synthetic_paths_to_return_supervised(paths: np.ndarray, context_length: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    arr = paths.squeeze(1).astype(np.float32)
    x = arr[:, :context_length, None]
    y = arr[:, context_length : context_length + horizon]
    return x, y.astype(np.float32)


def make_candidate_batches(pool_size: int, batch_size: int, num_batches: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    batches = []
    required = batch_size * num_batches
    if required <= pool_size:
        perm = rng.permutation(pool_size)
        for i in range(num_batches):
            batches.append(perm[i * batch_size : (i + 1) * batch_size])
    else:
        for _ in range(num_batches):
            batches.append(rng.choice(pool_size, size=batch_size, replace=False))
    return batches


def score_batches(
    model_name: str,
    params: dict,
    real_train_x: np.ndarray,
    real_train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    syn_x: np.ndarray,
    syn_y: np.ndarray,
    batches: list[np.ndarray],
    epochs: int,
    device,
    early_stopping_patience: Optional[int] = None,
    early_stopping_min_delta: float = 0.0,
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
    return float(base_loss), scores


def select_utility_indices(scores: list[dict], target_count: int, seed: int) -> np.ndarray:
    selected = []
    seen = set()
    for row in sorted(scores, key=lambda x: x["utility"], reverse=True):
        for idx in row["batch_indices"]:
            if idx not in seen:
                selected.append(idx)
                seen.add(idx)
            if len(selected) >= target_count:
                break
        if len(selected) >= target_count:
            break
    rng = np.random.default_rng(seed)
    if len(selected) > target_count:
        selected = rng.choice(selected, size=target_count, replace=False).tolist()
    return np.asarray(selected, dtype=np.int64)
