import numpy as np
import torch

from src.fashion_feature_metrics import (
    FashionFeatureCNN,
    benchmark_callable,
    frechet_distance,
    kid_score,
)


def test_frechet_distance_is_zero_for_identical_features():
    rng = np.random.default_rng(42)
    features = rng.normal(size=(128, 16))
    assert abs(frechet_distance(features, features)) < 1e-8


def test_frechet_distance_detects_shifted_features():
    rng = np.random.default_rng(42)
    real = rng.normal(size=(256, 16))
    shifted = real + 1.5
    assert frechet_distance(real, shifted) > 1.0


def test_kid_is_deterministic_and_detects_distribution_shift():
    rng = np.random.default_rng(42)
    real = rng.normal(size=(256, 16))
    nearby = rng.normal(size=(256, 16))
    shifted = nearby + 2.0
    same_1 = kid_score(real, nearby, subset_size=64, num_subsets=5, seed=7)
    same_2 = kid_score(real, nearby, subset_size=64, num_subsets=5, seed=7)
    shifted_score = kid_score(real, shifted, subset_size=64, num_subsets=5, seed=7)
    assert same_1 == same_2
    assert shifted_score["mean"] > same_1["mean"]


def test_feature_model_exposes_fixed_width_embeddings():
    model = FashionFeatureCNN(feature_dim=64)
    logits, features = model(torch.randn(4, 1, 28, 28), return_features=True)
    assert logits.shape == (4, 10)
    assert features.shape == (4, 64)


def test_benchmark_callable_returns_finite_per_item_latency():
    result = benchmark_callable(
        lambda: torch.ones(8, 1, 28, 28),
        items_per_call=8,
        warmup=1,
        repeats=2,
    )
    assert result["mean_seconds_per_call"] > 0
    assert result["mean_seconds_per_item"] > 0
    assert result["repeats"] == 2
