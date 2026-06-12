from typing import Optional

import numpy as np
import torch
from torch import nn


class TCNForecaster(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int, kernel_size: int, dropout: float, output_dim: int = 1):
        super().__init__()
        layers = [nn.Conv1d(1, hidden_dim, 3, padding=1), nn.SiLU()]
        dilations = [1, 2, 4, 8]
        for i in range(num_layers):
            dilation = dilations[i % len(dilations)]
            pad = dilation * (kernel_size - 1) // 2
            layers.extend(
                [
                    nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=pad, dilation=dilation),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                ]
            )
        self.net = nn.Sequential(*layers)
        self.output_dim = output_dim
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        h = self.net(x).mean(dim=-1)
        out = self.head(h)
        return out.squeeze(-1) if self.output_dim == 1 else out


class LSTMForecaster(nn.Module):
    def __init__(self, hidden_dim: int, num_layers: int, dropout: float, bidirectional: bool = False, output_dim: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        mult = 2 if bidirectional else 1
        self.output_dim = output_dim
        self.head = nn.Linear(hidden_dim * mult, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        pred = self.head(out[:, -1, :])
        return pred.squeeze(-1) if self.output_dim == 1 else pred


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        context_length: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        ff_mult: int,
        pooling: str,
        output_dim: int = 1,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}.")
        if pooling not in {"last", "mean"}:
            raise ValueError(f"Unknown transformer pooling mode: {pooling}")
        self.input_proj = nn.Linear(1, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, context_length, hidden_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * ff_mult,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.pooling = pooling
        self.output_dim = output_dim
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x) + self.pos_embedding[:, : x.shape[1], :]
        h = self.encoder(h)
        pooled = h.mean(dim=1) if self.pooling == "mean" else h[:, -1, :]
        out = self.head(pooled)
        return out.squeeze(-1) if self.output_dim == 1 else out


def make_torch_model(model_name: str, params: dict, output_dim: int = 1) -> nn.Module:
    if model_name == "tcn":
        return TCNForecaster(
            hidden_dim=int(params["hidden_dim"]),
            num_layers=int(params["num_layers"]),
            kernel_size=int(params["kernel_size"]),
            dropout=float(params["dropout"]),
            output_dim=output_dim,
        )
    if model_name == "lstm":
        return LSTMForecaster(
            hidden_dim=int(params["hidden_dim"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
            bidirectional=bool(params.get("bidirectional", False)),
            output_dim=output_dim,
        )
    if model_name == "transformer":
        return TransformerForecaster(
            context_length=int(params.get("context_length", 64)),
            hidden_dim=int(params["hidden_dim"]),
            num_layers=int(params["num_layers"]),
            num_heads=int(params["num_heads"]),
            dropout=float(params["dropout"]),
            ff_mult=int(params["ff_mult"]),
            pooling=str(params["pooling"]),
            output_dim=output_dim,
        )
    raise ValueError(f"Unknown torch forecaster: {model_name}")


def train_torch_forecaster(
    model_name: str,
    params: dict,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    epochs: int,
    device: torch.device,
    early_stopping_patience: Optional[int] = None,
    early_stopping_min_delta: float = 0.0,
) -> tuple[nn.Module, float]:
    output_dim = 1 if train_y.ndim == 1 else train_y.shape[1]
    model = make_torch_model(model_name, params, output_dim=output_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))

    train_x_t = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    train_y_t = torch.as_tensor(train_y, dtype=torch.float32, device=device)
    val_x_t = torch.as_tensor(val_x, dtype=torch.float32, device=device)
    val_y_t = torch.as_tensor(val_y, dtype=torch.float32, device=device)
    batch_size = int(params["batch_size"])
    n_train = train_x_t.shape[0]
    best_loss = float("inf")
    best_state = None
    stale_epochs = 0
    use_early_stopping = early_stopping_patience is not None and early_stopping_patience > 0

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = train_x_t[idx]
            yb = train_y_t[idx]
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

        if use_early_stopping:
            val_loss = evaluate_torch_tensors(model, val_x_t, val_y_t)
            if val_loss < best_loss - early_stopping_min_delta:
                best_loss = val_loss
                best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= early_stopping_patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
        return model, best_loss
    return model, evaluate_torch_tensors(model, val_x_t, val_y_t)


@torch.no_grad()
def evaluate_torch_tensors(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    pred = model(x)
    return float(torch.mean((pred - y) ** 2).detach().cpu().item())


@torch.no_grad()
def evaluate_torch(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    return evaluate_torch_tensors(model, x_t, y_t)


@torch.no_grad()
def predict_torch(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    return model(x_t).detach().cpu().numpy()
