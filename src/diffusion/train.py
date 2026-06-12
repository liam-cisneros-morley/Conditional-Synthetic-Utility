import random
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.diffusion.model import DDPM, make_denoiser
from src.utils.random_search import sample_space

DIAGNOSTIC_SAMPLE_SIZE = 1024
MAX_SAMPLE_STD_RATIO = 2.0
MAX_SAMPLE_ABS_RATIO = 10.0


def train_diffusion_candidate(
    train_x: np.ndarray,
    val_x: np.ndarray,
    params: dict,
    epochs: int,
    device: torch.device,
    grad_clip: float,
    generator_type: str = "tcn",
) -> tuple[DDPM, dict]:
    length = train_x.shape[-1]
    model = make_denoiser(generator_type, length, params).to(device)
    ddpm = DDPM(model, int(params["noise_steps"]), params["beta_schedule"], device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    loader = DataLoader(TensorDataset(torch.from_numpy(train_x)), batch_size=int(params["batch_size"]), shuffle=True, drop_last=False)
    for _ in range(epochs):
        model.train()
        for (batch,) in loader:
            x0 = batch.to(device)
            t = torch.randint(0, ddpm.noise_steps, (x0.shape[0],), device=device)
            noise = torch.randn_like(x0)
            xt = ddpm.q_sample(x0, t, noise)
            loss = torch.nn.functional.mse_loss(model(xt, t), noise)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
    val_loss = denoising_loss(ddpm, val_x, int(params["batch_size"]))
    metrics = synthetic_diagnostics(ddpm, train_x, n=min(DIAGNOSTIC_SAMPLE_SIZE, len(train_x)), batch_size=int(params["batch_size"]))
    metrics["val_denoising_loss"] = val_loss
    metrics["generator_type"] = generator_type
    return ddpm, metrics


@torch.no_grad()
def denoising_loss(ddpm: DDPM, val_x: np.ndarray, batch_size: int) -> float:
    ddpm.model.eval()
    losses = []
    loader = DataLoader(TensorDataset(torch.from_numpy(val_x)), batch_size=batch_size, shuffle=False)
    for (batch,) in loader:
        x0 = batch.to(ddpm.device)
        t = torch.randint(0, ddpm.noise_steps, (x0.shape[0],), device=ddpm.device)
        noise = torch.randn_like(x0)
        xt = ddpm.q_sample(x0, t, noise)
        losses.append(torch.nn.functional.mse_loss(ddpm.model(xt, t), noise).item())
    return float(np.mean(losses))


@torch.no_grad()
def synthetic_diagnostics(ddpm: DDPM, train_x: np.ndarray, n: int, batch_size: int) -> dict:
    samples = ddpm.sample(n, train_x.shape[-1], batch_size=batch_size).numpy()
    train_flat = train_x.reshape(-1)
    sample_flat = samples.reshape(-1)
    train_std = float(train_flat.std())
    sample_std = float(sample_flat.std())
    train_max_abs = float(np.max(np.abs(train_flat)))
    max_abs = float(np.max(np.abs(sample_flat)))
    return {
        "train_mean": float(train_flat.mean()),
        "sample_mean": float(sample_flat.mean()),
        "train_std": train_std,
        "sample_std": sample_std,
        "sample_std_ratio": float(sample_std / max(train_std, 1.0e-8)),
        "train_max_abs": train_max_abs,
        "sample_max_abs": max_abs,
        "sample_max_abs_ratio": float(max_abs / max(train_max_abs, 1.0e-8)),
        "diagnostic_sample_size": int(n),
    }


def diffusion_selection_score(metrics: dict, lambda_std: float = 0.0, lambda_mean: float = 0.0, epsilon: float = 1.0e-8) -> float:
    train_std = max(float(metrics["train_std"]), epsilon)
    sample_std = max(float(metrics["sample_std"]), epsilon)
    std_penalty = abs(np.log(sample_std / train_std))
    mean_penalty = abs(float(metrics["sample_mean"]) - float(metrics["train_mean"]))
    return float(metrics["val_denoising_loss"] + lambda_std * std_penalty + lambda_mean * mean_penalty)


def sample_reject_reason(metrics: dict, max_std_ratio: float = MAX_SAMPLE_STD_RATIO, max_abs_ratio: float = MAX_SAMPLE_ABS_RATIO) -> Optional[str]:
    if float(metrics["sample_std_ratio"]) > max_std_ratio:
        return f"sample_std_ratio>{max_std_ratio}"
    if float(metrics["sample_max_abs_ratio"]) > max_abs_ratio:
        return f"sample_max_abs_ratio>{max_abs_ratio}"
    return None


def add_sample_rejection_fields(metrics: dict) -> dict:
    reject_reason = sample_reject_reason(metrics)
    metrics["sample_max_std_ratio"] = MAX_SAMPLE_STD_RATIO
    metrics["sample_max_abs_ratio_threshold"] = MAX_SAMPLE_ABS_RATIO
    metrics["sample_rejected"] = reject_reason is not None
    metrics["sample_reject_reason"] = reject_reason or ""
    return metrics


def random_search_diffusion(
    train_x: np.ndarray,
    val_x: np.ndarray,
    space: dict,
    trials: int,
    epochs: int,
    seed: int,
    device: torch.device,
    grad_clip: float,
    selection: Optional[dict] = None,
    generator_type: str = "tcn",
) -> tuple[dict, list[dict]]:
    rng = random.Random(seed)
    results = []
    best = None
    selection = selection or {}
    lambda_std = float(selection.get("lambda_std", 0.0))
    lambda_mean = float(selection.get("lambda_mean", 0.0))
    epsilon = float(selection.get("epsilon", 1.0e-8))
    for trial in range(trials):
        params = sample_space(space, rng)
        _, metrics = train_diffusion_candidate(train_x, val_x, params, epochs, device, grad_clip, generator_type=generator_type)
        row = add_sample_rejection_fields(
            {
                "trial": trial,
                "params": params,
                **metrics,
                "selection_lambda_std": lambda_std,
                "selection_lambda_mean": lambda_mean,
            }
        )
        row["selection_score"] = (
            float("inf")
            if row["sample_rejected"]
            else diffusion_selection_score(metrics, lambda_std=lambda_std, lambda_mean=lambda_mean, epsilon=epsilon)
        )
        results.append(row)
        if best is None or row["selection_score"] < best["selection_score"]:
            best = row
    if best is None or not np.isfinite(float(best["selection_score"])):
        raise RuntimeError("All diffusion candidates were rejected by sample-stability diagnostics.")
    return best["params"], results
