"""Deterministic and ancestral few-step samplers for frozen DDPM teachers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from src.baseline_optimized import DiffusionProcess, TrainConfig
from src.diffusion_schedule import assert_schedule_endpoints

SolverName = Literal["ancestral", "ddim", "dpm_solver_pp_2m"]


@dataclass
class SamplingDiagnostics:
    clip_fraction_mean: float
    clip_fraction_p95: float
    x0_raw_abs_mean: float
    nan_count: int
    inf_count: int


def _broadcast_coef(coef: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    while coef.ndim < xt.ndim:
        coef = coef.unsqueeze(-1)
    return coef


def _predict_x0(
    xt: torch.Tensor,
    eps_theta: torch.Tensor,
    alpha_bar_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a_t = _broadcast_coef(torch.sqrt(alpha_bar_t), xt)
    sigma_t = _broadcast_coef(torch.sqrt(1.0 - alpha_bar_t), xt)
    x0_raw = (xt - sigma_t * eps_theta) / a_t
    x0 = torch.clamp(x0_raw, -1.0, 1.0)
    eps_consistent = (xt - a_t * x0) / sigma_t
    return x0, eps_consistent, x0_raw


def _update_clip_stats(stats: list[dict], x0_raw: torch.Tensor, x0: torch.Tensor) -> None:
    clipped = (x0_raw != x0).float().mean(dim=(1, 2, 3))
    stats.append(
        {
            "clip_fraction": float(clipped.mean().item()),
            "clip_fraction_p95": float(torch.quantile(clipped, 0.95).item()),
            "x0_raw_abs_mean": float(x0_raw.abs().mean().item()),
        }
    )


def _finalize_diagnostics(stats: list[dict], samples: torch.Tensor) -> SamplingDiagnostics:
    if not stats:
        return SamplingDiagnostics(0.0, 0.0, 0.0, 0, 0)
    clip_mean = float(sum(item["clip_fraction"] for item in stats) / len(stats))
    clip_p95 = float(max(item["clip_fraction_p95"] for item in stats))
    raw_abs = float(sum(item["x0_raw_abs_mean"] for item in stats) / len(stats))
    return SamplingDiagnostics(
        clip_fraction_mean=clip_mean,
        clip_fraction_p95=clip_p95,
        x0_raw_abs_mean=raw_abs,
        nan_count=int(torch.isnan(samples).sum().item()),
        inf_count=int(torch.isinf(samples).sum().item()),
    )


class FastSampler:
    def __init__(self, config: TrainConfig, device: torch.device):
        self.device = device
        self.config = config
        self.diffusion = DiffusionProcess(config, device)

    @property
    def alpha_bars(self) -> torch.Tensor:
        return self.diffusion.alpha_bars

    @torch.no_grad()
    def _model_eps(self, model: nn.Module, xt: torch.Tensor, t: int) -> torch.Tensor:
        batch_size = xt.shape[0]
        t_tensor = torch.full((batch_size,), t, dtype=torch.long, device=self.device)
        return model(xt, t_tensor)

    @torch.no_grad()
    def ddim_step(
        self,
        model: nn.Module,
        xt: torch.Tensor,
        t_cur: int,
        t_next: int,
        eta: float = 0.0,
    ) -> tuple[torch.Tensor, dict]:
        if not 0.0 <= eta <= 1.0:
            raise ValueError(f"eta must be in [0, 1], got {eta}")
        alpha_bar_r = self.alpha_bars[t_cur]
        alpha_bar_s = (
            self.alpha_bars[t_next]
            if t_next >= 0
            else torch.ones_like(alpha_bar_r)
        )
        eps_theta = self._model_eps(model, xt, t_cur)
        x0, eps_consistent, x0_raw = _predict_x0(xt, eps_theta, alpha_bar_r)
        a_s = _broadcast_coef(torch.sqrt(alpha_bar_s), xt)
        ddim_sigma = eta * torch.sqrt(
            ((1.0 - alpha_bar_s) / (1.0 - alpha_bar_r))
            * torch.clamp(1.0 - alpha_bar_r / alpha_bar_s, min=0.0)
        )
        direction_sigma = torch.sqrt(
            torch.clamp(1.0 - alpha_bar_s - ddim_sigma**2, min=0.0)
        )
        ddim_sigma = _broadcast_coef(ddim_sigma, xt)
        direction_sigma = _broadcast_coef(direction_sigma, xt)
        x_next = a_s * x0 + direction_sigma * eps_consistent
        if eta > 0.0 and t_next >= 0:
            x_next = x_next + ddim_sigma * torch.randn_like(xt)
        return x_next, {"x0_raw": x0_raw, "x0": x0}

    @torch.no_grad()
    def dpm_solver_pp_2m_step(
        self,
        model: nn.Module,
        xt: torch.Tensor,
        t_cur: int,
        t_next: int,
        prev_x0: torch.Tensor | None,
        prev_h: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, float, dict]:
        alpha_bar_r = self.alpha_bars[t_cur]
        alpha_bar_s = (
            self.alpha_bars[t_next]
            if t_next >= 0
            else torch.ones_like(alpha_bar_r)
        )
        a_r = torch.sqrt(alpha_bar_r)
        a_s = torch.sqrt(alpha_bar_s)
        sigma_r = torch.sqrt(1.0 - alpha_bar_r)
        sigma_s = torch.sqrt(1.0 - alpha_bar_s)
        ell_r = torch.log(a_r) - torch.log(sigma_r + 1e-12)
        ell_s = torch.log(a_s) - torch.log(sigma_s + 1e-12)
        h = float((ell_s - ell_r).item())
        if abs(h) < 1e-6:
            raise ValueError(f"DPM-Solver++ step size too small between t={t_cur} and t={t_next}")

        eps_theta = self._model_eps(model, xt, t_cur)
        x0, _, x0_raw = _predict_x0(xt, eps_theta, alpha_bar_r)
        d_r = x0
        if t_next == -1:
            return x0, d_r, h, {"x0_raw": x0_raw, "x0": x0}
        exp_m_h = torch.exp(torch.tensor(-h, device=xt.device, dtype=xt.dtype))
        coef = _broadcast_coef(exp_m_h - 1.0, xt)
        sigma_s = _broadcast_coef(sigma_s, xt)
        sigma_r = _broadcast_coef(sigma_r, xt)
        a_s = _broadcast_coef(a_s, xt)

        if prev_x0 is None or prev_h is None or abs(prev_h) < 1e-6:
            x_next = (sigma_s / sigma_r) * xt - a_s * coef * d_r
        else:
            r0 = prev_h / h
            d1 = (d_r - prev_x0) / r0
            x_next = (sigma_s / sigma_r) * xt - a_s * coef * d_r - 0.5 * a_s * coef * d1
        return x_next, d_r, h, {"x0_raw": x0_raw, "x0": x0}

    @torch.no_grad()
    def ancestral_jump_step(
        self, model: nn.Module, xt: torch.Tensor, t_cur: int, t_next: int
    ) -> tuple[torch.Tensor, dict]:
        if t_next != t_cur - 1 and not (t_cur == 0 and t_next == -1):
            raise ValueError(
                "ancestral_jump_step only supports adjacent DDPM transitions"
            )
        alpha_bar_r = self.alpha_bars[t_cur]
        alpha_bar_s = (
            self.alpha_bars[t_next]
            if t_next >= 0
            else torch.ones_like(alpha_bar_r)
        )
        eps_theta = self._model_eps(model, xt, t_cur)
        x0, _, x0_raw = _predict_x0(xt, eps_theta, alpha_bar_r)

        alpha_r = self.diffusion.alphas[t_cur]
        beta_r = self.diffusion.betas[t_cur]
        mean_coef_x0 = _broadcast_coef(beta_r * torch.sqrt(alpha_bar_s) / (1.0 - alpha_bar_r), xt)
        mean_coef_xt = _broadcast_coef((1.0 - alpha_bar_s) * torch.sqrt(alpha_r) / (1.0 - alpha_bar_r), xt)
        mean = mean_coef_x0 * x0 + mean_coef_xt * xt

        if t_next >= 0:
            var = _broadcast_coef(((1.0 - alpha_bar_s) / (1.0 - alpha_bar_r)) * beta_r, xt)
            mean = mean + torch.sqrt(var) * torch.randn_like(xt)
        return mean, {"x0_raw": x0_raw, "x0": x0}

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        num_images: int,
        time_indices: list[int],
        solver: SolverName = "ddim",
        eta: float = 0.0,
        initial_noise: torch.Tensor | None = None,
        capture_steps: list[int] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[int, torch.Tensor]], SamplingDiagnostics]:
        assert_schedule_endpoints(time_indices, self.config.num_timesteps, len(time_indices) - 1)
        model.eval()
        xt = initial_noise.to(self.device) if initial_noise is not None else torch.randn(
            num_images, 1, 28, 28, device=self.device
        )
        if initial_noise is not None and initial_noise.shape[0] != num_images:
            raise ValueError("initial_noise batch size mismatch")

        trajectory: list[tuple[int, torch.Tensor]] = []
        capture_set = set(capture_steps or [])
        step_stats: list[dict] = []
        prev_x0: torch.Tensor | None = None
        prev_h: float | None = None

        for t_cur, t_next in zip(time_indices[:-1], time_indices[1:]):
            if solver == "ddim":
                xt, meta = self.ddim_step(
                    model, xt, t_cur, t_next, eta=eta
                )
            elif solver == "dpm_solver_pp_2m":
                xt, prev_x0, prev_h, meta = self.dpm_solver_pp_2m_step(
                    model, xt, t_cur, t_next, prev_x0, prev_h
                )
            elif solver == "ancestral":
                xt, meta = self.ancestral_jump_step(model, xt, t_cur, t_next)
            else:
                raise ValueError(f"Unsupported solver: {solver}")
            _update_clip_stats(step_stats, meta["x0_raw"], meta["x0"])
            if t_next in capture_set:
                trajectory.append((t_next, xt.detach().cpu()))

        samples = xt.detach().cpu()
        model.train()
        return samples, trajectory, _finalize_diagnostics(step_stats, samples)


def sample_in_batches(
    sampler: FastSampler,
    model: nn.Module,
    latent_bank: torch.Tensor,
    time_indices: list[int],
    solver: SolverName = "ddim",
    eta: float = 0.0,
    batch_size: int = 128,
    capture_steps: list[int] | None = None,
) -> tuple[torch.Tensor, list[tuple[int, torch.Tensor]], SamplingDiagnostics]:
    """Sample a fixed latent bank without placing every image in one model batch."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    sample_chunks: list[torch.Tensor] = []
    first_trajectory: list[tuple[int, torch.Tensor]] = []
    diagnostics: list[tuple[int, SamplingDiagnostics]] = []
    for start in range(0, len(latent_bank), batch_size):
        noise = latent_bank[start : start + batch_size]
        samples, trajectory, diag = sampler.sample(
            model,
            len(noise),
            time_indices,
            solver=solver,
            eta=eta,
            initial_noise=noise,
            capture_steps=capture_steps if start == 0 else None,
        )
        sample_chunks.append(samples)
        if start == 0:
            first_trajectory = trajectory
        diagnostics.append((len(noise), diag))

    total = sum(size for size, _ in diagnostics)
    combined = SamplingDiagnostics(
        clip_fraction_mean=sum(
            size * diag.clip_fraction_mean for size, diag in diagnostics
        )
        / total,
        clip_fraction_p95=max(diag.clip_fraction_p95 for _, diag in diagnostics),
        x0_raw_abs_mean=sum(
            size * diag.x0_raw_abs_mean for size, diag in diagnostics
        )
        / total,
        nan_count=sum(diag.nan_count for _, diag in diagnostics),
        inf_count=sum(diag.inf_count for _, diag in diagnostics),
    )
    return torch.cat(sample_chunks, dim=0), first_trajectory, combined


def make_latent_bank(num_images: int, sample_seed: int, image_shape: tuple[int, ...] = (1, 28, 28)) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(sample_seed)
    return torch.randn(num_images, *image_shape, generator=generator)
