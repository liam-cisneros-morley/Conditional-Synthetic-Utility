import random
import json
from typing import Optional

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

from src.forecasting.models import predict_torch, train_torch_forecaster
from src.utils.random_search import sample_space


def flatten(x: np.ndarray) -> np.ndarray:
    return x.reshape(x.shape[0], -1)


def train_xgboost(params: dict, train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray) -> tuple[XGBRegressor, float]:
    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        device="cuda",
        eval_metric="rmse",
        random_state=42,
        **params,
    )
    model.fit(flatten(train_x), train_y, eval_set=[(flatten(val_x), val_y)], verbose=False)
    config = json.loads(model.get_booster().save_config())
    booster_device = config.get("learner", {}).get("generic_param", {}).get("device", "")
    if not str(booster_device).startswith("cuda"):
        raise RuntimeError(f"XGBoost was expected to use CUDA, but booster device is {booster_device!r}.")
    pred = predict_xgboost(model, val_x)
    return model, float(mean_squared_error(val_y, pred))


def make_autoregressive_one_step_data(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    contexts = []
    targets = []
    for step in range(y.shape[1]):
        if step == 0:
            rolled = x[:, :, 0]
        else:
            rolled = np.concatenate([x[:, step:, 0], y[:, :step]], axis=1)
        contexts.append(rolled)
        targets.append(y[:, step])
    return np.concatenate(contexts, axis=0), np.concatenate(targets, axis=0)


def train_xgboost_autoregressive(params: dict, train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray) -> tuple[XGBRegressor, float]:
    one_step_x, one_step_y = make_autoregressive_one_step_data(train_x, train_y)
    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        device="cuda",
        eval_metric="rmse",
        random_state=42,
        **params,
    )
    model.fit(one_step_x, one_step_y, verbose=False)
    config = json.loads(model.get_booster().save_config())
    booster_device = config.get("learner", {}).get("generic_param", {}).get("device", "")
    if not str(booster_device).startswith("cuda"):
        raise RuntimeError(f"XGBoost was expected to use CUDA, but booster device is {booster_device!r}.")
    pred = predict_xgboost_autoregressive(model, val_x, val_y.shape[1])
    return model, float(np.mean((pred - val_y) ** 2))


def predict_xgboost(model: XGBRegressor, x: np.ndarray) -> np.ndarray:
    # train on gpu but predict on cpu, otherwise the sklearn wrapper warns
    # about device mismatch on windows
    model.get_booster().set_param({"device": "cpu"})
    return model.predict(flatten(x))


def predict_xgboost_autoregressive(model: XGBRegressor, x: np.ndarray, horizon: int) -> np.ndarray:
    model.get_booster().set_param({"device": "cpu"})
    context = x[:, :, 0].copy()
    preds = []
    for _ in range(horizon):
        pred = model.predict(context).astype(np.float32)
        preds.append(pred)
        context = np.concatenate([context[:, 1:], pred[:, None]], axis=1)
    return np.stack(preds, axis=1)


def train_forecaster(
    model_name: str,
    params: dict,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    epochs: int,
    device,
    early_stopping_patience: Optional[int] = None,
    early_stopping_min_delta: float = 0.0,
):
    if model_name in {"tcn", "lstm", "transformer"}:
        return train_torch_forecaster(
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
    if model_name == "xgboost":
        if train_y.ndim == 2:
            return train_xgboost_autoregressive(params, train_x, train_y, val_x, val_y)
        return train_xgboost(params, train_x, train_y, val_x, val_y)
    raise ValueError(f"Unknown forecaster: {model_name}")


def predict_forecaster(model_name: str, model, x: np.ndarray, device) -> np.ndarray:
    if model_name in {"tcn", "lstm", "transformer"}:
        return predict_torch(model, x, device)
    if model_name == "xgboost":
        return predict_xgboost(model, x)
    raise ValueError(f"Unknown forecaster: {model_name}")


def predict_return_forecaster(model_name: str, model, x: np.ndarray, horizon: int, device) -> np.ndarray:
    if model_name in {"tcn", "lstm", "transformer"}:
        return predict_torch(model, x, device)
    if model_name == "xgboost":
        return predict_xgboost_autoregressive(model, x, horizon)
    raise ValueError(f"Unknown forecaster: {model_name}")


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def return_path_metrics(y_true_std: np.ndarray, y_pred_std: np.ndarray, mu: float, sigma: float) -> dict:
    err = y_pred_std - y_true_std
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    y_true_raw = y_true_std * sigma + mu
    y_pred_raw = y_pred_std * sigma + mu
    raw_err = y_pred_raw - y_true_raw
    raw_mse = float(np.mean(raw_err**2))
    raw_mae = float(np.mean(np.abs(raw_err)))
    cumulative_true = y_true_raw.sum(axis=1)
    cumulative_pred = y_pred_raw.sum(axis=1)
    out = {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "raw_log_return_mse": raw_mse,
        "raw_log_return_mae": raw_mae,
        "cumulative_5d_log_return_mse": float(np.mean((cumulative_pred - cumulative_true) ** 2)),
        "directional_accuracy_avg": float(np.mean(np.sign(y_pred_raw) == np.sign(y_true_raw))),
        "directional_accuracy_cumulative": float(np.mean(np.sign(cumulative_pred) == np.sign(cumulative_true))),
    }
    for i in range(y_true_std.shape[1]):
        step_err = err[:, i]
        raw_step_err = raw_err[:, i]
        out[f"mse_h{i + 1}"] = float(np.mean(step_err**2))
        out[f"mae_h{i + 1}"] = float(np.mean(np.abs(step_err)))
        out[f"raw_log_return_mse_h{i + 1}"] = float(np.mean(raw_step_err**2))
    out.update(prediction_distribution_metrics(y_true_std, y_pred_std, mu, sigma))
    return out


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def prediction_distribution_metrics(y_true_std: np.ndarray, y_pred_std: np.ndarray, mu: float, sigma: float) -> dict:
    y_true_raw = y_true_std * sigma + mu
    y_pred_raw = y_pred_std * sigma + mu
    cumulative_true = y_true_raw.sum(axis=1)
    cumulative_pred = y_pred_raw.sum(axis=1)
    return {
        "true_std": float(np.std(y_true_std)),
        "pred_std": float(np.std(y_pred_std)),
        "true_abs_mean": float(np.mean(np.abs(y_true_std))),
        "pred_abs_mean": float(np.mean(np.abs(y_pred_std))),
        "pred_true_corr": _safe_corr(y_pred_std.reshape(-1), y_true_std.reshape(-1)),
        "true_raw_std": float(np.std(y_true_raw)),
        "pred_raw_std": float(np.std(y_pred_raw)),
        "true_cumulative_raw_std": float(np.std(cumulative_true)),
        "pred_cumulative_raw_std": float(np.std(cumulative_pred)),
        "pred_true_cumulative_corr": _safe_corr(cumulative_pred, cumulative_true),
    }


def random_search_forecaster(
    model_name: str,
    space: dict,
    trials: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    epochs: int,
    seed: int,
    device,
    early_stopping_patience: Optional[int] = None,
    early_stopping_min_delta: float = 0.0,
) -> tuple[dict, list[dict]]:
    rng = random.Random(seed)
    rows = []
    best = None
    for trial in range(trials):
        params = sample_space(space, rng)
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
        row = {"model": model_name, "trial": trial, "params": params, "val_loss": val_loss}
        rows.append(row)
        if best is None or val_loss < best["val_loss"]:
            best = row
    return best["params"], rows
