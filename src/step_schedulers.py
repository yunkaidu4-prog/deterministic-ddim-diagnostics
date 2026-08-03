"""Training-free timestep subsequence builders for few-step sampling."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import torch

from src.diffusion_schedule import ScheduleDiagnostics, assert_schedule_endpoints

ScheduleFamily = Literal["uniform_t", "uniform_lambda", "edm_rho", "error_e", "error_curvature", "error_disp"]


def _finalize_model_times(
    candidates: list[int], num_timesteps: int, sample_n: int
) -> list[int]:
    """Return exactly ``sample_n`` model times plus virtual clean endpoint -1."""
    if sample_n < 2 or sample_n > num_timesteps:
        raise ValueError(
            f"sample_n must be in [2, {num_timesteps}], got {sample_n}"
        )
    model_times = sorted(
        {int(np.clip(idx, 0, num_timesteps - 1)) for idx in candidates},
        reverse=True,
    )
    model_times = sorted(
        set(model_times) | {num_timesteps - 1, 0}, reverse=True
    )
    if len(model_times) > sample_n:
        keep = np.linspace(0, len(model_times) - 1, sample_n, dtype=int)
        model_times = [model_times[i] for i in keep]
        model_times[0] = num_timesteps - 1
        model_times[-1] = 0
    while len(model_times) < sample_n:
        best_gap = 0
        best_pos = 0
        for i in range(len(model_times) - 1):
            gap = model_times[i] - model_times[i + 1]
            if gap > best_gap:
                best_gap = gap
                best_pos = i
        if best_gap <= 1:
            break
        mid = (model_times[best_pos] + model_times[best_pos + 1]) // 2
        model_times.insert(best_pos + 1, mid)
    if len(model_times) != sample_n:
        raise ValueError(
            f"Could not construct {sample_n} unique model timesteps: {model_times}"
        )
    indices = model_times + [-1]
    return indices


def build_uniform_t(num_timesteps: int, sample_n: int) -> list[int]:
    raw = np.linspace(num_timesteps - 1, 0, sample_n)
    indices = _finalize_model_times(
        [int(round(value)) for value in raw], num_timesteps, sample_n
    )
    assert_schedule_endpoints(indices, num_timesteps, sample_n)
    return indices


def build_uniform_lambda(diagnostics: ScheduleDiagnostics, sample_n: int) -> list[int]:
    lambdas = diagnostics.lambdas.cpu().numpy()
    t_max = diagnostics.timesteps - 1
    targets = np.linspace(lambdas[t_max], lambdas[0], sample_n, dtype=np.float64)
    chosen = [
        int(np.argmin(np.abs(lambdas - target)))
        for target in targets
    ]
    indices = _finalize_model_times(chosen, diagnostics.timesteps, sample_n)
    assert_schedule_endpoints(indices, diagnostics.timesteps, sample_n)
    return indices


def build_edm_rho(diagnostics: ScheduleDiagnostics, sample_n: int, rho: float) -> list[int]:
    sigmas = diagnostics.edm_sigmas.cpu().numpy()
    t_max = diagnostics.timesteps - 1
    sigma_max = float(sigmas[t_max])
    sigma_min = float(sigmas[0])
    log_targets = np.linspace(
        sigma_max ** (1.0 / rho),
        sigma_min ** (1.0 / rho),
        sample_n,
        dtype=np.float64,
    )
    target_sigmas = log_targets**rho
    log_sigmas = np.log(sigmas + 1e-12)
    chosen = [
        int(np.argmin(np.abs(log_sigmas - np.log(target + 1e-12))))
        for target in target_sigmas
    ]
    indices = _finalize_model_times(chosen, diagnostics.timesteps, sample_n)
    assert_schedule_endpoints(indices, diagnostics.timesteps, sample_n)
    return indices


def _build_weights(profile: pd.DataFrame, mode: str) -> np.ndarray:
    t_count = len(profile)
    weights = np.ones(t_count, dtype=np.float64)
    if mode == "error_e":
        col = "weight_e"
    elif mode == "error_curvature":
        col = "weight_curvature"
    else:
        raise ValueError(f"Unsupported error-aware mode: {mode}")
    if col not in profile.columns:
        raise KeyError(f"Profile missing column {col}")
    by_t = profile.set_index("t")[col].sort_index()
    for t in range(t_count):
        if t in by_t.index:
            weights[t] = float(by_t.loc[t])
    weights = np.maximum(weights, 1e-8)
    return weights


def build_error_aware(
    diagnostics: ScheduleDiagnostics,
    profile: pd.DataFrame,
    sample_n: int,
    mode: str = "error_curvature",
) -> list[int]:
    lambdas = diagnostics.lambdas.cpu().numpy()
    weights = _build_weights(profile, mode)
    t_max = diagnostics.timesteps - 1
    masses: list[tuple[int, float]] = []
    cumulative = 0.0
    for t in range(t_max, 0, -1):
        w_mid = 0.5 * (weights[t] + weights[t - 1])
        delta = abs(lambdas[t] - lambdas[t - 1])
        cumulative += w_mid * delta
        masses.append((t - 1, cumulative))
    total = cumulative if cumulative > 0 else 1.0
    targets = [j / (sample_n - 1) * total for j in range(1, sample_n - 1)]
    chosen: list[int] = [t_max]
    for target in targets:
        t_star = min(masses, key=lambda item: abs(item[1] - target))[0]
        chosen.append(t_star)
    chosen.append(0)
    indices = _finalize_model_times(chosen, diagnostics.timesteps, sample_n)
    assert_schedule_endpoints(indices, diagnostics.timesteps, sample_n)
    return indices


def build_schedule(
    family: ScheduleFamily,
    diagnostics: ScheduleDiagnostics,
    sample_n: int,
    profile: pd.DataFrame | None = None,
    rho: float = 7.0,
) -> list[int]:
    if family == "uniform_t":
        return build_uniform_t(diagnostics.timesteps, sample_n)
    if family == "uniform_lambda":
        return build_uniform_lambda(diagnostics, sample_n)
    if family == "edm_rho":
        return build_edm_rho(diagnostics, sample_n, rho=rho)
    if family in ("error_e", "error_curvature"):
        if profile is None:
            raise ValueError(f"{family} requires a teacher profile dataframe")
        mode = "error_e" if family == "error_e" else "error_curvature"
        return build_error_aware(diagnostics, profile, sample_n, mode=mode)
    if family == "error_disp":
        if profile is None:
            raise ValueError("error_disp requires a teacher profile dataframe")
        # Legacy displacement proxy: reuse e-like weights from x0_disp if curvature absent.
        proxy = profile.copy()
        if "weight_disp" not in proxy.columns:
            median = float(np.median(proxy["x0_disp_mean"].values)) + 1e-8
            proxy["weight_disp"] = (proxy["x0_disp_mean"] + 1e-8) / median
        proxy["weight_curvature"] = proxy["weight_disp"] ** 0.25
        return build_error_aware(diagnostics, proxy, sample_n, mode="error_curvature")
    raise ValueError(f"Unknown schedule family: {family}")
