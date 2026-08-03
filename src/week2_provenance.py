"""Reproducibility metadata for Week 2 diagnostic and confirmatory runs."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_provenance(
    *,
    checkpoint_paths: dict[str, Path],
    feature_model_path: Path,
    source_paths: list[Path],
    sample_seed: int,
    n_generated: int,
    train_seeds: list[int],
) -> dict:
    source_files = {
        str(path): sha256_file(path)
        for path in sorted(source_paths, key=lambda item: str(item))
    }
    source_digest = hashlib.sha256()
    for path, digest in source_files.items():
        source_digest.update(path.encode("utf-8"))
        source_digest.update(digest.encode("ascii"))
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoints": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in sorted(checkpoint_paths.items())
        },
        "feature_model": {
            "path": str(feature_model_path),
            "sha256": sha256_file(feature_model_path),
        },
        "source_files": source_files,
        "sampler_source_sha256": source_digest.hexdigest(),
        "sample_seed": int(sample_seed),
        "n_generated": int(n_generated),
        "train_seeds": [int(seed) for seed in train_seeds],
    }
