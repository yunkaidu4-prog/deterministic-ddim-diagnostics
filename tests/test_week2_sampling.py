import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.baseline_optimized import DiffusionProcess, TrainConfig
from src.diffusion_schedule import build_schedule_diagnostics, assert_schedule_endpoints
from src.fast_sampling import FastSampler, make_latent_bank, sample_in_batches
from src.step_schedulers import build_schedule


class DummyModel(nn.Module):
    def forward(self, x, t):
        return torch.zeros_like(x)


class CountingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.timesteps = []

    def forward(self, x, t):
        self.timesteps.extend(t.cpu().tolist())
        return torch.zeros_like(x)


def test_schedule_builders_have_valid_endpoints():
    config = TrainConfig(num_timesteps=100)
    diagnostics = build_schedule_diagnostics(config)
    for family, kwargs in [
        ("uniform_t", {}),
        ("uniform_lambda", {}),
        ("edm_rho", {"rho": 3.0}),
        ("edm_rho", {"rho": 7.0}),
    ]:
        indices = build_schedule(family, diagnostics, sample_n=20, **kwargs)
        assert_schedule_endpoints(indices, 100, 20)
        assert len(indices) == 21
        assert indices[-1] == -1
        assert 0 in indices[:-1]


def test_error_aware_schedule_uses_profile():
    config = TrainConfig(num_timesteps=100)
    diagnostics = build_schedule_diagnostics(config)
    profile = pd.DataFrame(
        {
            "t": np.arange(100),
            "weight_e": np.linspace(1.0, 2.0, 100),
            "weight_curvature": np.linspace(1.0, 3.0, 100),
        }
    )
    indices = build_schedule("error_curvature", diagnostics, sample_n=20, profile=profile)
    assert_schedule_endpoints(indices, 100, 20)


def test_ddim_sampling_is_deterministic_with_fixed_noise():
    config = TrainConfig(num_timesteps=20)
    sampler = FastSampler(config, torch.device("cpu"))
    indices = build_schedule("uniform_t", build_schedule_diagnostics(config), sample_n=10)
    noise = make_latent_bank(4, sample_seed=123)
    out_a, _, _ = sampler.sample(DummyModel(), 4, indices, solver="ddim", initial_noise=noise)
    out_b, _, _ = sampler.sample(DummyModel(), 4, indices, solver="ddim", initial_noise=noise)
    assert torch.allclose(out_a, out_b)


def test_ddim_uses_t_zero_model_call_before_clean_endpoint():
    config = TrainConfig(num_timesteps=20)
    sampler = FastSampler(config, torch.device("cpu"))
    indices = build_schedule(
        "uniform_t", build_schedule_diagnostics(config), sample_n=5
    )
    model = CountingModel()
    sampler.sample(model, 1, indices, solver="ddim")
    assert model.timesteps == indices[:-1]
    assert model.timesteps[-1] == 0
    assert len(model.timesteps) == 5


def test_ddim_clip_consistency_produces_bounded_output():
    class LargeNoiseModel(nn.Module):
        def forward(self, x, t):
            return torch.full_like(x, 10.0)

    config = TrainConfig(num_timesteps=20)
    sampler = FastSampler(config, torch.device("cpu"))
    indices = build_schedule("uniform_t", build_schedule_diagnostics(config), sample_n=5)
    samples, _, diag = sampler.sample(LargeNoiseModel(), 2, indices, solver="ddim")
    assert diag.nan_count == 0
    assert diag.inf_count == 0
    assert diag.clip_fraction_mean > 0.0


def test_latent_bank_reproducible():
    a = make_latent_bank(8, 20260801)
    b = make_latent_bank(8, 20260801)
    assert torch.allclose(a, b)


def test_batched_sampling_matches_single_batch_ddim():
    config = TrainConfig(num_timesteps=20)
    sampler = FastSampler(config, torch.device("cpu"))
    indices = build_schedule(
        "uniform_t", build_schedule_diagnostics(config), sample_n=5
    )
    noise = make_latent_bank(7, sample_seed=456)
    expected, _, _ = sampler.sample(
        DummyModel(), 7, indices, solver="ddim", initial_noise=noise
    )
    actual, _, diagnostics = sample_in_batches(
        sampler,
        DummyModel(),
        noise,
        indices,
        solver="ddim",
        batch_size=3,
    )
    assert torch.allclose(actual, expected)
    assert diagnostics.nan_count == 0


def test_ancestral_sampler_rejects_non_adjacent_jump():
    config = TrainConfig(num_timesteps=20)
    sampler = FastSampler(config, torch.device("cpu"))
    with pytest.raises(ValueError, match="only supports adjacent"):
        sampler.ancestral_jump_step(
            DummyModel(),
            torch.randn(1, 1, 28, 28),
            t_cur=19,
            t_next=15,
        )


def test_adjacent_ddim_eta_one_matches_ancestral_update():
    config = TrainConfig(num_timesteps=20)
    sampler = FastSampler(config, torch.device("cpu"))
    model = DummyModel()
    xt = torch.randn(2, 1, 28, 28)
    torch.manual_seed(789)
    ancestral, _ = sampler.ancestral_jump_step(
        model, xt.clone(), t_cur=10, t_next=9
    )
    torch.manual_seed(789)
    ddim_eta_one, _ = sampler.ddim_step(
        model, xt.clone(), t_cur=10, t_next=9, eta=1.0
    )
    assert torch.allclose(ddim_eta_one, ancestral, atol=1e-6)
