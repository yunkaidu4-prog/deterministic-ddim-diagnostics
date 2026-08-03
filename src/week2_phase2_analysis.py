"""Pure aggregation and reporting helpers for Week 2 Phase 2."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REQUIRED_METHODS = ("M20-lambda", "M20-EA")
ROUTE_A_METHODS = ("B100", "D0", "B20", "D1")


def normalize_corrected_baselines(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert the existing corrected-results schema to the Week 2 run schema."""
    required = {
        "num_timesteps",
        "seed",
        "feature_fid",
        "feature_kid_mean",
        "latency_seconds_per_image",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Corrected baseline CSV missing columns: {sorted(missing)}")

    normalized = pd.DataFrame(
        {
            "train_seed": frame["seed"].astype(int),
            "method_id": "B" + frame["num_timesteps"].astype(int).astype(str),
            "train_T": frame["num_timesteps"].astype(int),
            "sample_N": frame["num_timesteps"].astype(int),
            "feature_fid": frame["feature_fid"].astype(float),
            "feature_kid": frame["feature_kid_mean"].astype(float),
            "latency_mean_sec_per_img": frame["latency_seconds_per_image"].astype(float),
        }
    )
    return normalized.sort_values(["method_id", "train_seed"]).reset_index(drop=True)


def build_paired_deltas(frame: pd.DataFrame) -> pd.DataFrame:
    """Pair M20-EA and M20-lambda by training seed and compute EA-minus-lambda deltas."""
    required = {
        "train_seed",
        "method_id",
        "feature_fid",
        "feature_kid",
        "latency_mean_sec_per_img",
        "nfe",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Phase 2 run metrics missing columns: {sorted(missing)}")

    methods = frame[frame["method_id"].isin(REQUIRED_METHODS)].copy()
    duplicates = methods.duplicated(["train_seed", "method_id"], keep=False)
    if duplicates.any():
        duplicate_keys = methods.loc[duplicates, ["train_seed", "method_id"]].to_dict("records")
        raise ValueError(f"Duplicate paired Phase 2 runs: {duplicate_keys}")

    observed = methods.groupby("train_seed")["method_id"].agg(set)
    incomplete = {
        int(seed): sorted(set(REQUIRED_METHODS) - present)
        for seed, present in observed.items()
        if set(REQUIRED_METHODS) - present
    }
    if incomplete or methods.empty:
        raise ValueError(f"Missing paired Phase 2 methods: {incomplete or 'no runs'}")

    rows: list[dict] = []
    for seed, seed_rows in methods.groupby("train_seed"):
        by_method = seed_rows.set_index("method_id")
        lam = by_method.loc["M20-lambda"]
        ea = by_method.loc["M20-EA"]
        fid_lambda = float(lam["feature_fid"])
        fid_ea = float(ea["feature_fid"])
        rows.append(
            {
                "train_seed": int(seed),
                "fid_lambda": fid_lambda,
                "fid_ea": fid_ea,
                "delta_fid": fid_ea - fid_lambda,
                "relative_fid_gain_pct": (fid_lambda - fid_ea) / fid_lambda * 100.0,
                "kid_lambda": float(lam["feature_kid"]),
                "kid_ea": float(ea["feature_kid"]),
                "delta_kid": float(ea["feature_kid"] - lam["feature_kid"]),
                "latency_lambda": float(lam["latency_mean_sec_per_img"]),
                "latency_ea": float(ea["latency_mean_sec_per_img"]),
                "latency_ratio": float(
                    ea["latency_mean_sec_per_img"] / lam["latency_mean_sec_per_img"]
                ),
                "nfe_lambda": int(lam["nfe"]),
                "nfe_ea": int(ea["nfe"]),
            }
        )
    return pd.DataFrame(rows).sort_values("train_seed").reset_index(drop=True)


def summarize_hypotheses(
    paired: pd.DataFrame,
    baselines: pd.DataFrame,
    practical_threshold_pct: float = 5.0,
) -> dict:
    """Apply the preregistered H1/H2 decision rules."""
    expected_seeds = set(paired["train_seed"].astype(int))
    if len(expected_seeds) != 3:
        raise ValueError(f"Expected exactly three paired train seeds, got {sorted(expected_seeds)}")

    ea_non_worse = int((paired["delta_fid"] <= 0.0).sum())
    mean_lambda = float(paired["fid_lambda"].mean())
    mean_ea = float(paired["fid_ea"].mean())
    mean_gain_pct = (mean_lambda - mean_ea) / mean_lambda * 100.0
    kid_non_conflicting = float(paired["kid_ea"].mean()) <= float(paired["kid_lambda"].mean())
    latency_within_five_pct = bool((paired["latency_ratio"] <= 1.05).all())
    nfe_equal = bool((paired["nfe_lambda"] == paired["nfe_ea"]).all())
    h1_supported = bool(
        ea_non_worse == 3
        and mean_gain_pct >= practical_threshold_pct
        and kid_non_conflicting
        and latency_within_five_pct
        and nfe_equal
    )

    b20 = baselines[baselines["method_id"] == "B20"][
        ["train_seed", "feature_fid", "feature_kid"]
    ].rename(
        columns={"feature_fid": "fid_b20", "feature_kid": "kid_b20"}
    )
    h2_pairs = paired[["train_seed", "fid_lambda", "fid_ea"]].merge(
        b20, on="train_seed", how="left", validate="one_to_one"
    )
    if h2_pairs["fid_b20"].isna().any():
        missing = h2_pairs.loc[h2_pairs["fid_b20"].isna(), "train_seed"].astype(int).tolist()
        raise ValueError(f"Missing B20 baseline for seeds: {missing}")
    lambda_better = int((h2_pairs["fid_lambda"] < h2_pairs["fid_b20"]).sum())
    ea_better = int((h2_pairs["fid_ea"] < h2_pairs["fid_b20"]).sum())

    return {
        "practical_threshold_pct": practical_threshold_pct,
        "h1": {
            "supported": h1_supported,
            "ea_non_worse_seeds": ea_non_worse,
            "total_seeds": 3,
            "mean_fid_lambda": mean_lambda,
            "mean_fid_ea": mean_ea,
            "mean_relative_fid_gain_pct": mean_gain_pct,
            "kid_non_conflicting": kid_non_conflicting,
            "latency_within_five_pct": latency_within_five_pct,
            "nfe_equal": nfe_equal,
        },
        "h2": {
            "supported_by_lambda_majority": lambda_better >= 2,
            "supported_by_ea_majority": ea_better >= 2,
            "lambda_better_than_b20_seeds": lambda_better,
            "ea_better_than_b20_seeds": ea_better,
            "total_seeds": 3,
            "mean_fid_b20": float(h2_pairs["fid_b20"].mean()),
        },
    }


def write_phase2_artifacts(
    method_runs: pd.DataFrame,
    corrected_baselines: pd.DataFrame,
    output_dir: Path,
    practical_threshold_pct: float = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """Write paired CSV, combined summary CSV, decision JSON, and delta plot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paired = build_paired_deltas(method_runs)
    baselines = normalize_corrected_baselines(corrected_baselines)
    decision = summarize_hypotheses(paired, baselines, practical_threshold_pct)

    paired.to_csv(output_dir / "phase2_paired_deltas.csv", index=False)
    combined = pd.concat(
        [
            baselines.assign(source="corrected_baseline"),
            method_runs.assign(source="phase2"),
        ],
        ignore_index=True,
        sort=False,
    )
    combined.to_csv(output_dir / "phase2_all_results.csv", index=False)
    (output_dir / "phase2_hypothesis_decisions.json").write_text(
        json.dumps(decision, indent=2),
        encoding="utf-8",
    )

    x = np.arange(len(paired))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#0f766e" if value <= 0 else "#b91c1c" for value in paired["delta_fid"]]
    ax.bar(x, paired["delta_fid"], color=colors)
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_xticks(x, [f"seed {seed}" for seed in paired["train_seed"]])
    ax.set_ylabel("Delta FID (EA - uniform-lambda)")
    ax.set_title("Paired Phase 2 FID differences")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "phase2_paired_delta_fid.png", dpi=160)
    plt.close()
    return paired, decision


def build_route_a_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Pair the two Route A mechanism comparisons by training seed."""
    required = {"train_seed", "method_id", "feature_fid"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Route A metrics missing columns: {sorted(missing)}")
    selected = frame[frame["method_id"].isin(ROUTE_A_METHODS)].copy()
    if selected.duplicated(["train_seed", "method_id"]).any():
        raise ValueError("Route A metrics contain duplicate seed/method rows")
    rows: list[dict] = []
    for seed, seed_rows in selected.groupby("train_seed"):
        by_method = seed_rows.set_index("method_id")
        absent = set(ROUTE_A_METHODS) - set(by_method.index)
        if absent:
            raise ValueError(
                f"Missing Route A methods for seed {int(seed)}: {sorted(absent)}"
            )
        fid = {
            method: float(by_method.loc[method, "feature_fid"])
            for method in ROUTE_A_METHODS
        }
        rows.append(
            {
                "train_seed": int(seed),
                "fid_b100": fid["B100"],
                "fid_d0": fid["D0"],
                "delta_fid_d0_minus_b100": fid["D0"] - fid["B100"],
                "relative_d0_degradation_pct": (
                    (fid["D0"] - fid["B100"]) / fid["B100"] * 100.0
                ),
                "fid_b20": fid["B20"],
                "fid_d1": fid["D1"],
                "delta_fid_d1_minus_b20": fid["D1"] - fid["B20"],
                "relative_d1_degradation_pct": (
                    (fid["D1"] - fid["B20"]) / fid["B20"] * 100.0
                ),
            }
        )
    if len(rows) != 3:
        raise ValueError(f"Expected three Route A seed pairs, got {len(rows)}")
    return pd.DataFrame(rows).sort_values("train_seed").reset_index(drop=True)


def summarize_route_a(paired: pd.DataFrame) -> dict:
    """Summarize direction and magnitude without significance claims."""
    return {
        "scope": "route_a_three_seed_1024_confirmatory",
        "total_seeds": int(len(paired)),
        "d0_worse_than_b100_seeds": int(
            (paired["delta_fid_d0_minus_b100"] > 0.0).sum()
        ),
        "d1_worse_than_b20_seeds": int(
            (paired["delta_fid_d1_minus_b20"] > 0.0).sum()
        ),
        "mean_fid_b100": float(paired["fid_b100"].mean()),
        "std_fid_b100": float(paired["fid_b100"].std(ddof=1)),
        "mean_fid_d0": float(paired["fid_d0"].mean()),
        "std_fid_d0": float(paired["fid_d0"].std(ddof=1)),
        "mean_relative_d0_degradation_pct": float(
            paired["relative_d0_degradation_pct"].mean()
        ),
        "mean_fid_b20": float(paired["fid_b20"].mean()),
        "std_fid_b20": float(paired["fid_b20"].std(ddof=1)),
        "mean_fid_d1": float(paired["fid_d1"].mean()),
        "std_fid_d1": float(paired["fid_d1"].std(ddof=1)),
        "mean_relative_d1_degradation_pct": float(
            paired["relative_d1_degradation_pct"].mean()
        ),
    }


def write_route_a_artifacts(
    frame: pd.DataFrame,
    output_dir: Path,
    provenance: dict,
) -> tuple[pd.DataFrame, dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paired = build_route_a_pairs(frame)
    summary = summarize_route_a(paired)
    paired.to_csv(output_dir / "route_a_paired_results.csv", index=False)
    frame.to_csv(output_dir / "route_a_run_metrics.csv", index=False)
    (output_dir / "route_a_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    (output_dir / "route_a_provenance.json").write_text(
        json.dumps(provenance, indent=2),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(paired))
    axes[0].bar(x - 0.18, paired["fid_b100"], width=0.36, label="B100")
    axes[0].bar(x + 0.18, paired["fid_d0"], width=0.36, label="D0 eta=0")
    axes[1].bar(x - 0.18, paired["fid_b20"], width=0.36, label="B20")
    axes[1].bar(x + 0.18, paired["fid_d1"], width=0.36, label="D1 eta=0")
    for ax, title in zip(
        axes,
        ("Full-chain deterministic transfer", "N=20 task boundary"),
    ):
        ax.set_xticks(x, [f"seed {seed}" for seed in paired["train_seed"]])
        ax.set_ylabel("Feature FID")
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "route_a_fid_comparison.png", dpi=160)
    plt.close()
    return paired, summary
