"""Schedule diagnostics and log-SNR coordinates for corrected DDPM."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.baseline_optimized import TrainConfig, make_beta_schedule


@dataclass(frozen=True)
class ScheduleDiagnostics:
    timesteps: int
    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bars: torch.Tensor
    lambdas: torch.Tensor
    edm_sigmas: torch.Tensor

    @property
    def terminal_alpha_bar(self) -> float:
        return float(self.alpha_bars[-1].item())

    def to_frame(self) -> pd.DataFrame:
        t = np.arange(self.timesteps, dtype=int)
        return pd.DataFrame(
            {
                "t": t,
                "beta": self.betas.cpu().numpy(),
                "alpha": self.alphas.cpu().numpy(),
                "alpha_bar": self.alpha_bars.cpu().numpy(),
                "lambda": self.lambdas.cpu().numpy(),
                "edm_sigma": self.edm_sigmas.cpu().numpy(),
            }
        )


def build_schedule_diagnostics(config: TrainConfig, device: torch.device | None = None) -> ScheduleDiagnostics:
    betas = make_beta_schedule(
        config.beta_schedule,
        config.num_timesteps,
        config.beta_start,
        config.beta_end,
    )
    if device is not None:
        betas = betas.to(device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    a = torch.sqrt(alpha_bars)
    sigma = torch.sqrt(1.0 - alpha_bars)
    lambdas = torch.log(alpha_bars / (1.0 - alpha_bars + 1e-12))
    edm_sigmas = sigma / (a + 1e-12)
    return ScheduleDiagnostics(
        timesteps=config.num_timesteps,
        betas=betas,
        alphas=alphas,
        alpha_bars=alpha_bars,
        lambdas=lambdas,
        edm_sigmas=edm_sigmas,
    )


def schedule_hash(indices: list[int]) -> str:
    payload = json.dumps(indices, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def export_schedule_csv(diagnostics: ScheduleDiagnostics, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics.to_frame().to_csv(output_path, index=False)


def assert_schedule_endpoints(indices: list[int], num_timesteps: int, sample_n: int) -> None:
    if len(indices) != sample_n + 1:
        raise ValueError(f"Expected {sample_n + 1} indices for N={sample_n}, got {len(indices)}")
    if indices[0] != num_timesteps - 1:
        raise ValueError(f"First index must be {num_timesteps - 1}, got {indices[0]}")
    if indices[-1] != -1:
        raise ValueError(f"Last index must be virtual clean endpoint -1, got {indices[-1]}")
    if indices[-2] != 0:
        raise ValueError(f"Last model timestep must be 0, got {indices[-2]}")
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate indices in schedule: {indices}")
    for left, right in zip(indices, indices[1:]):
        if left <= right:
            raise ValueError(f"Schedule must strictly decrease: {left} -> {right}")
