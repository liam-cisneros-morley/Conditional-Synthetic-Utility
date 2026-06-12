import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this project run, but torch.cuda.is_available() is False.")
    device = torch.device("cuda")
    probe = torch.ones(1, device=device)
    if probe.device.type != "cuda":
        raise RuntimeError("CUDA probe tensor was not allocated on CUDA.")
    return device

