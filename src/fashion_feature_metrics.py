import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import linalg
from torch.utils.data import DataLoader, TensorDataset


class FashionFeatureCNN(nn.Module):
    def __init__(self, feature_dim: int = 128):
        super().__init__()
        self.feature_dim = feature_dim
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, feature_dim),
            nn.SiLU(),
        )
        self.classifier = nn.Linear(feature_dim, 10)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        features = self.embedding(self.features(x))
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits


def _feature_statistics(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("features must have shape [n_samples, n_features] with n_samples >= 2")
    return np.mean(features, axis=0), np.cov(features, rowvar=False)


def frechet_distance(real_features: np.ndarray, fake_features: np.ndarray, eps: float = 1e-6) -> float:
    mu_real, cov_real = _feature_statistics(real_features)
    mu_fake, cov_fake = _feature_statistics(fake_features)
    diff = mu_real - mu_fake

    cov_mean = linalg.sqrtm(cov_real @ cov_fake)
    if not np.isfinite(cov_mean).all():
        offset = np.eye(cov_real.shape[0]) * eps
        cov_mean = linalg.sqrtm((cov_real + offset) @ (cov_fake + offset))
    if np.iscomplexobj(cov_mean):
        cov_mean = cov_mean.real

    distance = diff @ diff + np.trace(cov_real + cov_fake - 2.0 * cov_mean)
    return float(max(distance, 0.0))


def _polynomial_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    feature_dim = x.shape[1]
    return ((x @ y.T) / feature_dim + 1.0) ** 3


def _unbiased_mmd2(x: np.ndarray, y: np.ndarray) -> float:
    k_xx = _polynomial_kernel(x, x)
    k_yy = _polynomial_kernel(y, y)
    k_xy = _polynomial_kernel(x, y)
    n = x.shape[0]
    m = y.shape[0]
    term_x = (k_xx.sum() - np.trace(k_xx)) / (n * (n - 1))
    term_y = (k_yy.sum() - np.trace(k_yy)) / (m * (m - 1))
    return float(term_x + term_y - 2.0 * k_xy.mean())


def kid_score(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    subset_size: int = 100,
    num_subsets: int = 20,
    seed: int = 42,
) -> dict:
    real = np.asarray(real_features, dtype=np.float64)
    fake = np.asarray(fake_features, dtype=np.float64)
    if real.ndim != 2 or fake.ndim != 2 or real.shape[1] != fake.shape[1]:
        raise ValueError("real and fake features must be 2D with matching feature dimensions")
    subset_size = min(subset_size, len(real), len(fake))
    if subset_size < 2:
        raise ValueError("KID requires at least two samples per distribution")

    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(num_subsets):
        real_idx = rng.choice(len(real), size=subset_size, replace=False)
        fake_idx = rng.choice(len(fake), size=subset_size, replace=False)
        scores.append(_unbiased_mmd2(real[real_idx], fake[fake_idx]))
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "subset_size": int(subset_size),
        "num_subsets": int(num_subsets),
    }


def benchmark_callable(
    fn: Callable[[], torch.Tensor],
    items_per_call: int,
    warmup: int = 1,
    repeats: int = 3,
) -> dict:
    for _ in range(warmup):
        fn()

    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        elapsed.append(time.perf_counter() - start)
    mean_seconds = float(np.mean(elapsed))
    return {
        "mean_seconds_per_call": mean_seconds,
        "std_seconds_per_call": float(np.std(elapsed)),
        "mean_seconds_per_item": mean_seconds / items_per_call,
        "items_per_call": int(items_per_call),
        "warmup": int(warmup),
        "repeats": int(repeats),
    }


def load_fashion_csv(csv_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    frame = pd.read_csv(csv_path)
    labels = torch.tensor(frame.iloc[:, 0].values, dtype=torch.long)
    images = torch.tensor(frame.iloc[:, 1:].values, dtype=torch.float32)
    images = (images / 127.5 - 1.0).reshape(-1, 1, 28, 28)
    return images, labels


def train_feature_extractor(
    train_csv: str | Path,
    test_csv: str | Path,
    checkpoint_path: str | Path,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 256,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    train_images, train_labels = load_fashion_csv(train_csv)
    test_images, test_labels = load_fashion_csv(test_csv)
    train_loader = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(test_images, test_labels),
        batch_size=batch_size,
        shuffle=False,
    )

    model = FashionFeatureCNN().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * images.shape[0]

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                predictions = model(images).argmax(dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.numel()
        row = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_loader.dataset),
            "test_accuracy": correct / total,
        }
        history.append(row)
        print(
            f"Feature CNN epoch {epoch:02d}/{epochs} "
            f"loss={row['train_loss']:.4f} accuracy={row['test_accuracy']:.4f}"
        )

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    with open(checkpoint_path.with_suffix(".json"), "w", encoding="utf-8") as file:
        json.dump({"history": history, "feature_dim": model.feature_dim}, file, indent=2)
    return {"model": model, "history": history}


@torch.no_grad()
def extract_embeddings(
    model: FashionFeatureCNN,
    images: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(images), batch_size=batch_size, shuffle=False)
    embeddings = []
    for (batch,) in loader:
        _, features = model(batch.to(device), return_features=True)
        embeddings.append(features.cpu())
    return torch.cat(embeddings, dim=0).numpy()
