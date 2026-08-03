import torch
import torch.nn as nn

from src.baseline_optimized import (
    DiffusionProcess,
    TrainConfig,
    build_report_grid,
    make_beta_schedule,
)


def test_linear_beta_schedule_is_monotonic_and_bounded():
    betas = make_beta_schedule("linear", 100, 1e-4, 2e-2)
    assert betas.shape == (100,)
    assert torch.all(betas[1:] >= betas[:-1])
    assert torch.all(betas > 0)
    assert torch.all(betas < 1)


def test_cosine_beta_schedule_is_monotonic_and_bounded():
    betas = make_beta_schedule("cosine", 100, 1e-4, 2e-2)
    assert betas.shape == (100,)
    assert torch.all(betas[1:] >= betas[:-1])
    assert torch.all(betas > 0)
    assert torch.all(betas < 1)


def test_cosine_schedule_reaches_nearly_pure_noise_for_short_schedules():
    for timesteps in (20, 50, 100):
        betas = make_beta_schedule("cosine", timesteps, 1e-4, 2e-2)
        terminal_alpha_bar = torch.cumprod(1.0 - betas, dim=0)[-1]
        assert terminal_alpha_bar < 1e-3


def test_final_reverse_step_clips_predicted_clean_image():
    class ZeroNoiseModel(nn.Module):
        def forward(self, x, t):
            return torch.zeros_like(x)

    diffusion = DiffusionProcess(TrainConfig(num_timesteps=20), torch.device("cpu"))
    xt = torch.full((2, 1, 28, 28), 5.0)
    result = diffusion.p_sample(ZeroNoiseModel(), xt, t=0)
    assert torch.all(result <= 1.0)
    assert torch.all(result >= -1.0)


def test_report_grid_produces_square_layout():
    images = torch.rand(16, 1, 28, 28)
    grid = build_report_grid(images, nrow=4, padding=2)
    assert grid.dim() == 3
    assert grid.shape[0] in (1, 3)
    assert grid.shape[1] > 28
    assert grid.shape[2] > 28
