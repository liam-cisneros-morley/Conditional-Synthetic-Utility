import math

import torch
from torch import nn
import torch.nn.functional as F


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000.0) / max(half - 1, 1)))
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, time_dim: int, kernel_size: int, dropout: float, dilation: int):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.time_proj = nn.Linear(time_dim, channels)
        self.net = nn.Sequential(
            nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.Dropout(dropout),
            nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
            nn.SiLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = x + self.time_proj(t_emb)[:, :, None]
        return x + self.net(h)


class TcnDenoiser(nn.Module):
    def __init__(self, length: int, hidden_dim: int, num_res_blocks: int, kernel_size: int, dropout: float, time_embed_dim: int):
        super().__init__()
        self.time_embed_dim = time_embed_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim * 2),
            nn.SiLU(),
            nn.Linear(time_embed_dim * 2, time_embed_dim),
        )
        self.in_conv = nn.Conv1d(1, hidden_dim, 3, padding=1)
        dilations = [1, 2, 4, 8]
        self.blocks = nn.ModuleList(
            [
                ResidualBlock(hidden_dim, time_embed_dim, kernel_size, dropout, dilations[i % len(dilations)])
                for i in range(num_res_blocks)
            ]
        )
        self.out = nn.Sequential(nn.GroupNorm(8 if hidden_dim % 8 == 0 else 1, hidden_dim), nn.SiLU(), nn.Conv1d(hidden_dim, 1, 3, padding=1))
        self.length = length

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_embed_dim))
        h = self.in_conv(x)
        for block in self.blocks:
            h = block(h, t_emb)
        return self.out(h)


class LstmDenoiser(nn.Module):
    def __init__(self, length: int, hidden_dim: int, num_layers: int, dropout: float, bidirectional: bool, time_embed_dim: int):
        super().__init__()
        self.time_embed_dim = time_embed_dim
        self.input_proj = nn.Linear(1, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, length, hidden_dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.embed_norm = nn.LayerNorm(hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        mult = 2 if bidirectional else 1
        self.output_norm = nn.LayerNorm(hidden_dim * mult)
        self.head = nn.Linear(hidden_dim * mult, 1)
        self.length = length

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.input_norm(self.input_proj(x.transpose(1, 2)))
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_embed_dim))[:, None, :]
        h = self.embed_norm(h + self.pos_embedding + t_emb)
        out, _ = self.lstm(h)
        out = self.output_norm(out)
        return self.head(out).transpose(1, 2)


class TransformerDenoiser(nn.Module):
    def __init__(self, length: int, hidden_dim: int, num_layers: int, num_heads: int, dropout: float, ff_mult: int, time_embed_dim: int):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}.")
        self.time_embed_dim = time_embed_dim
        self.input_proj = nn.Linear(1, hidden_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, length, hidden_dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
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
        self.head = nn.Linear(hidden_dim, 1)
        self.length = length

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x.transpose(1, 2))
        t_emb = self.time_mlp(sinusoidal_embedding(t, self.time_embed_dim))[:, None, :]
        h = h + self.pos_embedding + t_emb
        h = self.encoder(h)
        return self.head(h).transpose(1, 2)


def make_denoiser(generator_type: str, length: int, params: dict) -> nn.Module:
    if generator_type == "tcn":
        return TcnDenoiser(
            length=length,
            hidden_dim=int(params["hidden_dim"]),
            num_res_blocks=int(params["num_res_blocks"]),
            kernel_size=int(params["kernel_size"]),
            dropout=float(params["dropout"]),
            time_embed_dim=int(params["time_embed_dim"]),
        )
    if generator_type == "lstm":
        return LstmDenoiser(
            length=length,
            hidden_dim=int(params["hidden_dim"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
            bidirectional=bool(params.get("bidirectional", False)),
            time_embed_dim=int(params["time_embed_dim"]),
        )
    if generator_type == "transformer":
        return TransformerDenoiser(
            length=length,
            hidden_dim=int(params["hidden_dim"]),
            num_layers=int(params["num_layers"]),
            num_heads=int(params["num_heads"]),
            dropout=float(params["dropout"]),
            ff_mult=int(params["ff_mult"]),
            time_embed_dim=int(params["time_embed_dim"]),
        )
    raise ValueError(f"Unknown generator type: {generator_type}")


def make_betas(noise_steps: int, schedule: str, device: torch.device) -> torch.Tensor:
    if schedule == "linear":
        return torch.linspace(1e-4, 0.02, noise_steps, device=device)
    if schedule == "cosine":
        steps = torch.arange(noise_steps + 1, device=device, dtype=torch.float32)
        s = 0.008
        alphas_cumprod = torch.cos(((steps / noise_steps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 1e-4, 0.999)
    raise ValueError(f"Unknown beta schedule: {schedule}")


class DDPM:
    def __init__(self, model: nn.Module, noise_steps: int, beta_schedule: str, device: torch.device):
        self.model = model
        self.noise_steps = noise_steps
        self.device = device
        self.betas = make_betas(noise_steps, beta_schedule, device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a_bar = self.alpha_bars[t].view(-1, 1, 1)
        return torch.sqrt(a_bar) * x0 + torch.sqrt(1.0 - a_bar) * noise

    @torch.no_grad()
    def sample(self, n: int, length: int, batch_size: int = 256) -> torch.Tensor:
        self.model.eval()
        out = []
        for start in range(0, n, batch_size):
            b = min(batch_size, n - start)
            x = torch.randn(b, 1, length, device=self.device)
            for step in reversed(range(self.noise_steps)):
                t = torch.full((b,), step, device=self.device, dtype=torch.long)
                eps = self.model(x, t)
                alpha = self.alphas[t].view(-1, 1, 1)
                alpha_bar = self.alpha_bars[t].view(-1, 1, 1)
                beta = self.betas[t].view(-1, 1, 1)
                z = torch.randn_like(x) if step > 0 else torch.zeros_like(x)
                x = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * eps) + torch.sqrt(beta) * z
            out.append(x.detach().cpu())
        return torch.cat(out, dim=0)
