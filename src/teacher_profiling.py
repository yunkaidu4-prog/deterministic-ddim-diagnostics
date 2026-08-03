"""Teacher profiling for error- and curvature-aware timestep allocation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.baseline_optimized import BetterUNet, DiffusionProcess, TrainConfig, set_seed
from src.diffusion_schedule import ScheduleDiagnostics, build_schedule_diagnostics
from src.fashion_feature_metrics import load_fashion_csv


@dataclass
class ProfileConfig:
    train_seed: int = 42
    profile_seed: int = 20260802
    profile_n: int = 500
    train_n: int = 3500
    class_label: int = 4
    noise_repeats: int = 1


def split_coat_dataset(
    class_label: int = 4,
    train_n: int = 3500,
    profile_n: int = 500,
    split_seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images, labels = load_fashion_csv("res/csv/fashion-mnist_train.csv")
    mask = labels == class_label
    coat_images = images[mask]
    coat_labels = labels[mask]
    if len(coat_images) < train_n + profile_n:
        raise ValueError(
            f"Need at least {train_n + profile_n} Coat samples, found {len(coat_images)}"
        )
    generator = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(len(coat_images), generator=generator)
    coat_images = coat_images[perm]
    coat_labels = coat_labels[perm]
    train_images = coat_images[:train_n]
    train_labels = coat_labels[:train_n]
    profile_images = coat_images[train_n : train_n + profile_n]
    profile_labels = coat_labels[train_n : train_n + profile_n]
    return train_images, train_labels, profile_images, profile_labels


@torch.no_grad()
def profile_teacher(
    model: nn.Module,
    diffusion: DiffusionProcess,
    diagnostics: ScheduleDiagnostics,
    profile_images: torch.Tensor,
    device: torch.device,
    profile_seed: int = 20260802,
    batch_size: int = 64,
) -> pd.DataFrame:
    model.eval()
    timesteps = diagnostics.timesteps
    lambdas = diagnostics.lambdas.cpu().numpy()
    eps_mse = np.zeros(timesteps, dtype=np.float64)
    x0_disp = np.zeros(timesteps, dtype=np.float64)
    curvature = np.zeros(timesteps, dtype=np.float64)
    clip_fraction = np.zeros(timesteps, dtype=np.float64)
    counts = np.zeros(timesteps, dtype=np.float64)

    loader = DataLoader(TensorDataset(profile_images), batch_size=batch_size, shuffle=False)
    x0_cache: dict[int, list[torch.Tensor]] = {t: [] for t in range(timesteps)}

    for batch_idx, (x0,) in enumerate(loader):
        x0 = x0.to(device)
        generator = torch.Generator(device=device)
        generator.manual_seed(profile_seed + batch_idx)
        noise = torch.randn_like(x0, generator=generator)

        prev_x0_hat: torch.Tensor | None = None
        for t in range(timesteps):
            t_tensor = torch.full((x0.shape[0],), t, dtype=torch.long, device=device)
            xt = diffusion.q_sample(x0, t_tensor, noise)
            pred_eps = model(xt, t_tensor)
            alpha_bar_t = diffusion.alpha_bars[t]
            a_t = torch.sqrt(alpha_bar_t)
            sigma_t = torch.sqrt(1.0 - alpha_bar_t)
            x0_raw = (xt - sigma_t * pred_eps) / a_t
            x0_hat = torch.clamp(x0_raw, -1.0, 1.0)
            x0_cache[t].append(x0_hat.cpu())

            mse = ((pred_eps - noise) ** 2).mean(dim=(1, 2, 3))
            eps_mse[t] += mse.sum().item()
            clip_fraction[t] += (x0_raw != x0_hat).float().mean(dim=(1, 2, 3)).sum().item()
            counts[t] += x0.shape[0]

            if prev_x0_hat is not None and t >= 1:
                disp = ((x0_hat - prev_x0_hat) ** 2).mean(dim=(1, 2, 3))
                x0_disp[t] += disp.sum().item()
            prev_x0_hat = x0_hat

    eps_mse /= np.maximum(counts, 1.0)
    x0_disp /= np.maximum(counts, 1.0)
    clip_fraction /= np.maximum(counts, 1.0)

    for t in range(2, timesteps - 1):
        y_prev: list[torch.Tensor] = []
        y_cur: list[torch.Tensor] = []
        y_next: list[torch.Tensor] = []
        for chunk_prev, chunk_cur, chunk_next in zip(x0_cache[t - 1], x0_cache[t], x0_cache[t + 1]):
            y_prev.append(chunk_prev)
            y_cur.append(chunk_cur)
            y_next.append(chunk_next)
        y_prev_t = torch.cat(y_prev, dim=0)
        y_cur_t = torch.cat(y_cur, dim=0)
        y_next_t = torch.cat(y_next, dim=0)
        dlambda_prev = lambdas[t] - lambdas[t - 1]
        dlambda_next = lambdas[t + 1] - lambdas[t]
        v_prev = (y_cur_t - y_prev_t) / dlambda_prev
        v_cur = (y_next_t - y_cur_t) / dlambda_next
        denom = 0.5 * (lambdas[t + 1] - lambdas[t - 1])
        kappa_val = ((v_cur - v_prev) / denom) ** 2
        curvature[t] = float(kappa_val.mean().item())

    curvature[0] = curvature[1] if timesteps > 1 else 0.0
    curvature[-1] = curvature[-2] if timesteps > 1 else 0.0

    eps = 1e-8
    median_e = float(np.median(eps_mse[1:])) + eps
    median_k = float(np.median(curvature[2:-1])) + eps if timesteps > 3 else eps
    weight_e = (eps_mse + eps) / median_e
    weight_curvature = (curvature + eps) / median_k

    frame = pd.DataFrame(
        {
            "t": np.arange(timesteps, dtype=int),
            "alpha_bar": diagnostics.alpha_bars.cpu().numpy(),
            "alpha": diagnostics.alphas.cpu().numpy(),
            "sigma": torch.sqrt(1.0 - diagnostics.alpha_bars).cpu().numpy(),
            "lambda": lambdas,
            "edm_sigma": diagnostics.edm_sigmas.cpu().numpy(),
            "epsilon_mse_mean": eps_mse,
            "x0_disp_mean": x0_disp,
            "curvature_mean": curvature,
            "clip_fraction_mean": clip_fraction,
            "weight_e": weight_e ** 0.5,
            "weight_curvature": weight_curvature ** 0.25,
        }
    )
    return frame


def load_teacher_checkpoint(checkpoint_path: Path, device: torch.device) -> BetterUNet:
    model = BetterUNet().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model


def run_profiling(
    checkpoint_path: Path,
    config: TrainConfig,
    output_path: Path,
    profile_config: ProfileConfig | None = None,
) -> pd.DataFrame:
    profile_config = profile_config or ProfileConfig()
    set_seed(profile_config.train_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, profile_images, _ = split_coat_dataset(
        class_label=profile_config.class_label,
        train_n=profile_config.train_n,
        profile_n=profile_config.profile_n,
        split_seed=profile_config.train_seed,
    )
    model = load_teacher_checkpoint(checkpoint_path, device)
    diffusion = DiffusionProcess(config, device)
    diagnostics = build_schedule_diagnostics(config, device=device)
    frame = profile_teacher(
        model,
        diffusion,
        diagnostics,
        profile_images,
        device,
        profile_seed=profile_config.profile_seed,
    )
    frame.insert(0, "profile_id", f"seed{profile_config.train_seed}")
    frame.insert(1, "train_seed", profile_config.train_seed)
    frame.insert(2, "profile_seed", profile_config.profile_seed)
    frame["profile_n"] = profile_config.profile_n
    frame["noise_repeats"] = profile_config.noise_repeats
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    return frame
