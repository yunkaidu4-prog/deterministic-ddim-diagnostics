"""Week 2 experiment runner: Phase 0 audit, teacher profiling, and Phase 1 sampling matrix."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchvision.utils import save_image

from src.baseline_optimized import TrainConfig, build_report_grid, train
from src.diffusion_schedule import (
    build_schedule_diagnostics,
    export_schedule_csv,
    schedule_hash,
)
from src.fast_sampling import FastSampler, make_latent_bank, sample_in_batches
from src.fashion_feature_metrics import (
    FashionFeatureCNN,
    benchmark_callable,
    extract_embeddings,
    frechet_distance,
    kid_score,
    load_fashion_csv,
)
from src.step_schedulers import ScheduleFamily, build_schedule
from src.teacher_profiling import ProfileConfig, run_profiling, split_coat_dataset
from src.week2_phase2_analysis import (
    write_phase2_artifacts,
    write_route_a_artifacts,
)
from src.week2_provenance import build_provenance


@dataclass
class Week2Config:
    output_dir: str = "src/results_Week2"
    corrected_schedule_dir: str = "src/results_Corrected_Schedule"
    train_seed: int = 42
    sample_seed: int = 20260801
    profile_seed: int = 20260802
    sample_n: int = 20
    n_generated: int = 1024
    smoke_n: int = 64
    sample_batch_size: int = 128
    class_label: int = 4


PHASE1_GROUPS: list[dict] = [
    {"group_id": "S2", "solver": "ddim", "schedule_family": "uniform_t", "rho": None},
    {"group_id": "S3", "solver": "ddim", "schedule_family": "uniform_lambda", "rho": None},
    {"group_id": "S4", "solver": "ddim", "schedule_family": "edm_rho", "rho": 3.0},
    {"group_id": "S5", "solver": "ddim", "schedule_family": "edm_rho", "rho": 7.0},
    {"group_id": "S6", "solver": "ddim", "schedule_family": "error_e", "rho": None},
    {"group_id": "S7", "solver": "ddim", "schedule_family": "error_curvature", "rho": None},
    {"group_id": "S8", "solver": "ddim", "schedule_family": "error_disp", "rho": None},
    {"group_id": "S9", "solver": "dpm_solver_pp_2m", "schedule_family": "uniform_lambda", "rho": None},
    {"group_id": "S10", "solver": "dpm_solver_pp_2m", "schedule_family": "error_curvature", "rho": None},
]


def phase2_groups() -> list[dict]:
    """Return the preregistered Phase 2 methods in fixed order."""
    return [
        {
            "group_id": "M20-lambda",
            "method_id": "M20-lambda",
            "solver": "ddim",
            "schedule_family": "uniform_lambda",
            "rho": None,
        },
        {
            "group_id": "M20-EA",
            "method_id": "M20-EA",
            "solver": "ddim",
            "schedule_family": "error_curvature",
            "rho": None,
        },
    ]


def phase2_baseline_groups() -> list[dict]:
    """Return full-chain corrected ancestral baselines."""
    return [
        {
            "group_id": f"B{train_t}",
            "method_id": f"B{train_t}",
            "solver": "ancestral",
            "schedule_family": "uniform_t",
            "rho": None,
            "train_T": train_t,
            "sample_N": train_t,
        }
        for train_t in (100, 50, 20)
    ]


def diagnostic_groups() -> list[dict]:
    """Return the two preregistered seed-42 DDIM diagnostic controls."""
    return [
        {
            "group_id": "D0",
            "method_id": "D0",
            "solver": "ddim",
            "schedule_family": "uniform_t",
            "rho": None,
            "train_T": 100,
            "sample_N": 100,
        },
        {
            "group_id": "D1",
            "method_id": "D1",
            "solver": "ddim",
            "schedule_family": "uniform_t",
            "rho": None,
            "train_T": 100,
            "sample_N": 20,
        },
        {
            "group_id": "D2",
            "method_id": "D2",
            "solver": "ddim",
            "schedule_family": "uniform_t",
            "rho": None,
            "eta": 1.0,
            "train_T": 100,
            "sample_N": 100,
        },
    ]


def eta_sweep_groups() -> list[dict]:
    """Return a fixed N=20 stochasticity sweep for diagnostic use only."""
    groups = []
    for eta in (0.0, 0.25, 0.5, 0.75, 1.0):
        eta_label = int(round(eta * 100))
        groups.append(
            {
                "group_id": f"ETA{eta_label:03d}",
                "method_id": f"ETA{eta_label:03d}",
                "solver": "ddim",
                "schedule_family": "uniform_t",
                "rho": None,
                "eta": eta,
                "train_T": 100,
                "sample_N": 20,
            }
        )
    return groups


def route_a_groups() -> list[dict]:
    """Return the fixed confirmatory mechanism matrix for Route A."""
    return [
        {
            "group_id": "B100",
            "method_id": "B100",
            "solver": "ancestral",
            "schedule_family": "uniform_t",
            "rho": None,
            "train_T": 100,
            "sample_N": 100,
        },
        {
            "group_id": "D0",
            "method_id": "D0",
            "solver": "ddim",
            "schedule_family": "uniform_t",
            "rho": None,
            "eta": 0.0,
            "train_T": 100,
            "sample_N": 100,
        },
        {
            "group_id": "B20",
            "method_id": "B20",
            "solver": "ancestral",
            "schedule_family": "uniform_t",
            "rho": None,
            "train_T": 20,
            "sample_N": 20,
        },
        {
            "group_id": "D1",
            "method_id": "D1",
            "solver": "ddim",
            "schedule_family": "uniform_t",
            "rho": None,
            "eta": 0.0,
            "train_T": 100,
            "sample_N": 20,
        },
    ]


def summarize_ddim_diagnostics(
    frame: pd.DataFrame,
    relative_tolerance: float = 0.15,
) -> dict:
    """Classify the D0/D1 smoke result before any formal Phase 2 run."""
    required = {"method_id", "feature_fid"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Diagnostic metrics missing columns: {sorted(missing)}")
    by_method = frame.set_index("method_id")
    expected = {"B100", "B20", "D0", "D1", "D2"}
    absent = expected - set(by_method.index)
    if absent:
        raise ValueError(f"Missing diagnostic methods: {sorted(absent)}")
    if by_method.index.duplicated().any():
        raise ValueError("Diagnostic metrics contain duplicate method rows")

    fid = {
        method: float(by_method.loc[method, "feature_fid"])
        for method in sorted(expected)
    }
    d0_ratio = fid["D0"] / fid["B100"]
    d1_ratio = fid["D1"] / fid["B20"]
    d2_ratio = fid["D2"] / fid["B100"]
    eta_one_matches = d2_ratio <= 1.0 + relative_tolerance
    if d0_ratio > 1.0 + relative_tolerance and eta_one_matches:
        decision = "deterministic_ddim_teacher_mismatch"
        next_action = (
            "DDIM eta=1 agrees with ancestral quality but eta=0 full chain fails; "
            "do not run formal deterministic Phase 2. Compare controlled eta values "
            "or report this epsilon-teacher limitation."
        )
        run_formal = False
    elif d0_ratio > 1.0 + relative_tolerance:
        decision = "full_chain_ddim_abnormal"
        next_action = (
            "Stop formal sampling; compare full-chain DDIM and ancestral "
            "trajectories, variance semantics, EMA checkpoint, and time indices."
        )
        run_formal = False
    elif d1_ratio > 1.0 + relative_tolerance:
        decision = "short_trajectory_degradation"
        next_action = (
            "DDIM full chain is plausible but N=20 is weak; compare uniform-t, "
            "uniform-lambda, and EDM-rho smoke schedules before error-aware runs."
        )
        run_formal = False
    else:
        decision = "ddim_diagnostics_plausible"
        next_action = (
            "Complete the S2-S7 geometric/error-aware smoke matrix, inspect grids, "
            "then decide whether 1024-sample Phase 2 is warranted."
        )
        run_formal = False

    return {
        "scope": "seed42_n64_smoke_diagnostic",
        "relative_tolerance": relative_tolerance,
        "fid": fid,
        "d0_over_b100_ratio": d0_ratio,
        "d1_over_b20_ratio": d1_ratio,
        "d2_over_b100_ratio": d2_ratio,
        "eta_one_matches_ancestral_quality": eta_one_matches,
        "decision": decision,
        "run_formal_phase2": run_formal,
        "next_action": next_action,
    }


def resolve_checkpoint_for_seed(
    base_dir: Path, train_t: int, seed: int
) -> Path:
    """Resolve both legacy seed-42 and explicit seeded checkpoint layouts."""
    candidates = [
        base_dir
        / "runs"
        / f"Corrected_T{train_t}_E40_seed{seed}"
        / "optimized_model_ema.pth",
    ]
    if seed == 42:
        candidates.append(
            base_dir
            / "runs"
            / f"Corrected_T{train_t}_E40"
            / "optimized_model_ema.pth"
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    checked = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"Missing corrected checkpoint for train_T={train_t}, seed={seed}; checked: {checked}"
    )


def _checkpoint_for_seed(base_dir: Path, train_t: int, seed: int) -> Path:
    return resolve_checkpoint_for_seed(base_dir, train_t, seed)


def _load_feature_model(feature_dir: Path, device: torch.device) -> FashionFeatureCNN:
    checkpoint = feature_dir / "fashion_feature_cnn.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing feature extractor checkpoint: {checkpoint}")
    model = FashionFeatureCNN().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model


def phase0_audit(output_dir: Path, train_t: int = 100) -> pd.DataFrame:
    config = TrainConfig(num_timesteps=train_t)
    diagnostics = build_schedule_diagnostics(config)
    schedule_csv = output_dir / "phase0" / f"schedule_{train_t}.csv"
    export_schedule_csv(diagnostics, schedule_csv)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    t = np.arange(train_t)
    axes[0].plot(t, diagnostics.alpha_bars.cpu().numpy())
    axes[0].set_title("alpha_bar")
    axes[0].set_xlabel("t")
    axes[0].grid(alpha=0.3)
    axes[1].plot(t, diagnostics.lambdas.cpu().numpy())
    axes[1].set_title("lambda = log-SNR")
    axes[1].set_xlabel("t")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "phase0" / f"schedule_{train_t}_curves.png", dpi=150)
    plt.close()
    return diagnostics.to_frame()


def phase0_timing(output_dir: Path, seed: int, epochs: int = 1) -> dict:
    result_dir = output_dir / "phase0" / f"timing_seed{seed}_E{epochs}"
    config = TrainConfig(
        epochs=epochs,
        num_timesteps=100,
        max_samples=3500,
        seed=seed,
        results_dir=str(result_dir),
    )
    start = time.perf_counter()
    report = train(config)
    elapsed = time.perf_counter() - start
    row = {
        "run_id": f"timing_seed{seed}",
        "train_seed": seed,
        "train_T": 100,
        "epochs": epochs,
        "n_train": 3500,
        "batch_size": config.batch_size,
        "device": report["device"],
        "elapsed_seconds": elapsed,
        "seconds_per_epoch": elapsed / epochs,
        "status": "ok",
    }
    pd.DataFrame([row]).to_csv(output_dir / "phase0" / "training_timing.csv", index=False)
    return row


def plot_teacher_profile(profile: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    lam = profile["lambda"].values
    ax.plot(lam, profile["epsilon_mse_mean"], label="e_t (epsilon MSE)")
    ax.plot(lam, profile["x0_disp_mean"], label="c_disp")
    ax.plot(lam, profile["curvature_mean"], label="kappa_t")
    ax.set_xlabel("lambda = log-SNR")
    ax.set_ylabel("profile value")
    ax.set_title("Teacher error profile vs log-SNR")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_schedule_rug(
    schedules: dict[str, list[int]],
    diagnostics,
    output_path: Path,
) -> None:
    lambdas = diagnostics.lambdas.cpu().numpy()
    fig, ax = plt.subplots(figsize=(10, 1.2 + 0.5 * len(schedules)))
    for row, (name, indices) in enumerate(schedules.items()):
        model_indices = [index for index in indices if index >= 0]
        y = [row] * len(model_indices)
        ax.scatter([lambdas[i] for i in model_indices], y, s=20, label=name)
    ax.set_xlabel("lambda")
    ax.set_yticks([])
    ax.set_title("Timestep allocation rug plot")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def evaluate_sampling_run(
    *,
    group: dict,
    config: TrainConfig,
    checkpoint_path: Path,
    profile: pd.DataFrame | None,
    real_features: np.ndarray,
    feature_model: FashionFeatureCNN,
    latent_bank: torch.Tensor,
    output_dir: Path,
    device: torch.device,
    n_generated: int,
    sample_seed: int,
    sample_n: int,
    sample_batch_size: int = 128,
) -> dict:
    from src.baseline_optimized import BetterUNet

    diagnostics = build_schedule_diagnostics(config, device=device)
    family: ScheduleFamily = group["schedule_family"]
    rho = group.get("rho") or 7.0
    eta = float(group.get("eta", 0.0))
    indices = build_schedule(family, diagnostics, sample_n, profile=profile, rho=rho)
    assert len(indices) - 1 == sample_n

    model = BetterUNet().to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    sampler = FastSampler(config, device)

    method_id = group.get("method_id", group["group_id"])
    run_dir = (
        output_dir
        / "runs"
        / f"seed{config.seed}_{method_id}_{family}_N{sample_n}_n{n_generated}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    noise = latent_bank[:n_generated]
    torch.manual_seed(sample_seed)
    samples, trajectory, diag = sample_in_batches(
        sampler,
        model,
        noise,
        indices,
        solver=group["solver"],
        eta=eta,
        batch_size=sample_batch_size,
        capture_steps=sorted(set(indices[:: max(1, len(indices) // 8)] + [0])),
    )
    save_image(build_report_grid(samples[:64], nrow=8), run_dir / "grid.png")

    fake_features = extract_embeddings(feature_model, samples, device)
    fid = frechet_distance(real_features, fake_features)
    kid = kid_score(real_features, fake_features, subset_size=min(100, n_generated), num_subsets=20, seed=sample_seed)

    latency_noise = make_latent_bank(256, sample_seed + 99)
    latency = benchmark_callable(
        lambda: sampler.sample(
            model,
            256,
            indices,
            solver=group["solver"],
            eta=eta,
            initial_noise=latency_noise,
        )[0],
        items_per_call=256,
        warmup=1,
        repeats=3,
    )

    row = {
        "run_id": f"{method_id}_seed{config.seed}",
        "method_id": method_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checkpoint_path": str(checkpoint_path),
        "train_seed": config.seed,
        "sample_seed": sample_seed,
        "profile_seed": 20260802,
        "train_T": config.num_timesteps,
        "sample_N": sample_n,
        "nfe": sample_n,
        "solver": group["solver"],
        "eta": eta,
        "schedule_family": family,
        "rho": group.get("rho"),
        "schedule_indices": json.dumps(indices),
        "schedule_hash": schedule_hash(indices),
        "terminal_alpha_bar": float(diagnostics.terminal_alpha_bar),
        "n_generated": n_generated,
        "feature_fid": fid,
        "feature_kid": kid["mean"],
        "feature_kid_std": kid["std"],
        "latency_mean_sec_per_img": latency["mean_seconds_per_item"],
        "latency_std_sec_per_img": latency["std_seconds_per_call"] / 256,
        "clip_fraction_mean": diag.clip_fraction_mean,
        "clip_fraction_p95": diag.clip_fraction_p95,
        "x0_raw_abs_mean": diag.x0_raw_abs_mean,
        "nan_count": diag.nan_count,
        "inf_count": diag.inf_count,
        "output_min": float(samples.min().item()),
        "output_max": float(samples.max().item()),
        "grid_path": str(run_dir / "grid.png"),
        "status": "ok" if diag.nan_count == 0 and diag.inf_count == 0 else "numerical_failed",
        "notes": "",
    }
    with open(run_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)
    return row


def run_phase1(week2: Week2Config, groups: list[dict] | None = None, smoke: bool = False) -> pd.DataFrame:
    output_dir = Path(week2.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corrected_dir = Path(week2.corrected_schedule_dir)
    checkpoint = _checkpoint_for_seed(corrected_dir, 100, week2.train_seed)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing teacher checkpoint {checkpoint}. Run corrected_schedule_repeats first."
        )

    config = TrainConfig(num_timesteps=100, seed=week2.train_seed, max_samples=3500)
    profile_path = output_dir / "phase0" / f"teacher_profile_seed{week2.train_seed}.csv"
    if not profile_path.exists():
        run_profiling(checkpoint, config, profile_path, ProfileConfig(train_seed=week2.train_seed))
    profile = pd.read_csv(profile_path)
    plot_teacher_profile(profile, output_dir / "phase0" / "teacher_profile_curves.png")

    feature_model = _load_feature_model(corrected_dir, device)
    test_images, test_labels = load_fashion_csv("res/csv/fashion-mnist_test.csv")
    real_features = extract_embeddings(feature_model, test_images[test_labels == week2.class_label], device)

    n_generated = week2.smoke_n if smoke else week2.n_generated
    latent_bank = make_latent_bank(n_generated, week2.sample_seed)

    diagnostics = build_schedule_diagnostics(config)
    schedule_preview: dict[str, list[int]] = {}
    rows: list[dict] = []
    groups = groups or PHASE1_GROUPS
    for group in groups:
        family = group["schedule_family"]
        if family.startswith("error") and profile is None:
            continue
        if group["group_id"] in {"S8", "S9", "S10"} and smoke:
            continue
        rho = group.get("rho") or 7.0
        indices = build_schedule(
            family,
            diagnostics,
            week2.sample_n,
            profile=profile if family.startswith("error") else None,
            rho=rho,
        )
        schedule_preview[group["group_id"]] = indices
        row = evaluate_sampling_run(
            group=group,
            config=config,
            checkpoint_path=checkpoint,
            profile=profile if family.startswith("error") else None,
            real_features=real_features,
            feature_model=feature_model,
            latent_bank=latent_bank,
            output_dir=output_dir,
            device=device,
            n_generated=n_generated,
            sample_seed=week2.sample_seed,
            sample_n=week2.sample_n,
            sample_batch_size=week2.sample_batch_size,
        )
        rows.append(row)
        print(
            f"{group['group_id']} {family} solver={group['solver']} "
            f"FID={row['feature_fid']:.2f} latency={row['latency_mean_sec_per_img']:.4f}s/img"
        )

    plot_schedule_rug(schedule_preview, diagnostics, output_dir / "phase0" / "schedule_rug.png")
    frame = pd.DataFrame(rows)
    csv_path = output_dir / ("run_metrics_smoke.csv" if smoke else "run_metrics.csv")
    frame.to_csv(csv_path, index=False)
    return frame


def _phase2_run_dir(
    output_dir: Path,
    train_seed: int,
    group: dict,
    sample_n: int,
    n_generated: int,
) -> Path:
    method_id = group["method_id"]
    family = group["schedule_family"]
    return (
        output_dir
        / "runs"
        / f"seed{train_seed}_{method_id}_{family}_N{sample_n}_n{n_generated}"
    )


def assert_formal_phase2_allowed(
    output_dir: Path,
    force: bool = False,
) -> None:
    """Require a passing diagnostic decision before a formal 1024-sample run."""
    if force:
        return
    decision_path = (
        output_dir / "diagnostics" / "ddim_diagnostic_decision.json"
    )
    if not decision_path.exists():
        raise RuntimeError(
            "Run --phase ddim-diagnostics before formal Phase 2, "
            "or pass --force-formal to override."
        )
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if not decision.get("run_formal_phase2", False):
        raise RuntimeError(
            "Formal Phase 2 blocked by diagnostic decision "
            f"{decision.get('decision', 'unknown')}; inspect {decision_path}."
        )


def run_phase2(
    week2: Week2Config,
    seeds: tuple[int, ...] = (42, 123, 777),
    smoke: bool = False,
    force_formal: bool = False,
) -> pd.DataFrame:
    """Run comparable B100/B50/B20 and M20 methods for all training seeds."""
    output_dir = Path(week2.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not smoke:
        assert_formal_phase2_allowed(output_dir, force=force_formal)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corrected_dir = Path(week2.corrected_schedule_dir)
    feature_model = _load_feature_model(corrected_dir, device)
    test_images, test_labels = load_fashion_csv("res/csv/fashion-mnist_test.csv")
    real_features = extract_embeddings(
        feature_model,
        test_images[test_labels == week2.class_label],
        device,
    )
    n_generated = week2.smoke_n if smoke else week2.n_generated
    latent_bank = make_latent_bank(n_generated, week2.sample_seed)
    metrics_path = output_dir / (
        "phase2_run_metrics_smoke.csv" if smoke else "phase2_run_metrics.csv"
    )
    rows: list[dict] = []

    for seed in seeds:
        profile_path = output_dir / "phase0" / f"teacher_profile_seed{seed}.csv"
        teacher_checkpoint = resolve_checkpoint_for_seed(corrected_dir, 100, seed)
        teacher_config = TrainConfig(
            num_timesteps=100,
            seed=seed,
            max_samples=3500,
        )
        if not profile_path.exists():
            run_profiling(
                teacher_checkpoint,
                teacher_config,
                profile_path,
                ProfileConfig(
                    train_seed=seed,
                    profile_seed=week2.profile_seed,
                ),
            )
        profile = pd.read_csv(profile_path)

        groups = phase2_baseline_groups() + phase2_groups()
        for group in groups:
            train_t = int(group.get("train_T", 100))
            sample_n = int(group.get("sample_N", week2.sample_n))
            checkpoint = resolve_checkpoint_for_seed(corrected_dir, train_t, seed)
            config = TrainConfig(
                num_timesteps=train_t,
                seed=seed,
                max_samples=3500,
            )
            run_dir = _phase2_run_dir(
                output_dir,
                seed,
                group,
                sample_n,
                n_generated,
            )
            report_path = run_dir / "report.json"
            if report_path.exists():
                row = json.loads(report_path.read_text(encoding="utf-8"))
                print(f"Skipping completed {row['run_id']}")
            else:
                family = group["schedule_family"]
                row = evaluate_sampling_run(
                    group=group,
                    config=config,
                    checkpoint_path=checkpoint,
                    profile=profile if family.startswith("error") else None,
                    real_features=real_features,
                    feature_model=feature_model,
                    latent_bank=latent_bank,
                    output_dir=output_dir,
                    device=device,
                    n_generated=n_generated,
                    sample_seed=week2.sample_seed,
                    sample_n=sample_n,
                    sample_batch_size=week2.sample_batch_size,
                )
                print(
                    f"{row['run_id']} FID={row['feature_fid']:.2f} "
                    f"latency={row['latency_mean_sec_per_img']:.4f}s/img"
                )
            rows.append(row)
            pd.DataFrame(rows).to_csv(metrics_path, index=False)

    frame = pd.DataFrame(rows)
    expected_runs = len(seeds) * (
        len(phase2_baseline_groups()) + len(phase2_groups())
    )
    if len(frame) != expected_runs:
        raise RuntimeError(
            f"Phase 2 incomplete: expected {expected_runs} runs, got {len(frame)}"
        )

    method_runs = frame[frame["method_id"].isin(["M20-lambda", "M20-EA"])]
    baseline_runs = frame[frame["method_id"].str.startswith("B")].rename(
        columns={
            "method_id": "config_name",
            "train_T": "num_timesteps",
            "train_seed": "seed",
            "feature_kid": "feature_kid_mean",
            "latency_mean_sec_per_img": "latency_seconds_per_image",
        }
    )
    artifact_dir = output_dir / ("phase2_smoke" if smoke else "phase2")
    write_phase2_artifacts(method_runs, baseline_runs, artifact_dir)
    return frame


def _plot_diagnostic_grids(frame: pd.DataFrame, output_path: Path) -> None:
    methods = ["B100", "B20", "D0", "D1", "D2"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 11))
    by_method = frame.set_index("method_id")
    for ax, method in zip(axes.flat, methods):
        image = plt.imread(by_method.loc[method, "grid_path"])
        ax.imshow(image)
        ax.set_title(
            f"{method}: FID={float(by_method.loc[method, 'feature_fid']):.2f}, "
            f"clip={float(by_method.loc[method, 'clip_fraction_mean']):.3f}"
        )
        ax.axis("off")
    axes.flat[-1].axis("off")
    fig.suptitle("Seed 42, shared 64-latent DDIM diagnostic", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def run_ddim_diagnostics(week2: Week2Config) -> pd.DataFrame:
    """Run B100/B20/D0/D1 on seed 42 and write a decision artifact."""
    output_dir = Path(week2.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corrected_dir = Path(week2.corrected_schedule_dir)
    feature_model = _load_feature_model(corrected_dir, device)
    test_images, test_labels = load_fashion_csv("res/csv/fashion-mnist_test.csv")
    real_features = extract_embeddings(
        feature_model,
        test_images[test_labels == week2.class_label],
        device,
    )
    latent_bank = make_latent_bank(week2.smoke_n, week2.sample_seed)
    groups = [
        phase2_baseline_groups()[0],
        phase2_baseline_groups()[2],
        *diagnostic_groups(),
    ]
    rows: list[dict] = []
    for group in groups:
        train_t = int(group["train_T"])
        sample_n = int(group["sample_N"])
        checkpoint = resolve_checkpoint_for_seed(corrected_dir, train_t, 42)
        config = TrainConfig(
            num_timesteps=train_t,
            seed=42,
            max_samples=3500,
        )
        run_dir = _phase2_run_dir(
            output_dir,
            42,
            group,
            sample_n,
            week2.smoke_n,
        )
        report_path = run_dir / "report.json"
        if report_path.exists():
            row = json.loads(report_path.read_text(encoding="utf-8"))
            print(f"Skipping completed {row['run_id']}")
        else:
            row = evaluate_sampling_run(
                group=group,
                config=config,
                checkpoint_path=checkpoint,
                profile=None,
                real_features=real_features,
                feature_model=feature_model,
                latent_bank=latent_bank,
                output_dir=output_dir,
                device=device,
                n_generated=week2.smoke_n,
                sample_seed=week2.sample_seed,
                sample_n=sample_n,
                sample_batch_size=week2.sample_batch_size,
            )
            print(
                f"{row['run_id']} FID={row['feature_fid']:.2f} "
                f"clip={row['clip_fraction_mean']:.3f}"
            )
        rows.append(row)

    frame = pd.DataFrame(rows)
    diagnostic_dir = output_dir / "diagnostics"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(diagnostic_dir / "ddim_diagnostic_metrics.csv", index=False)
    decision = summarize_ddim_diagnostics(frame)
    decision["provenance"] = build_provenance(
        checkpoint_paths={
            "seed42_T100": resolve_checkpoint_for_seed(
                corrected_dir, 100, 42
            ),
            "seed42_T20": resolve_checkpoint_for_seed(corrected_dir, 20, 42),
        },
        feature_model_path=corrected_dir / "fashion_feature_cnn.pth",
        source_paths=[
            Path(__file__),
            Path(__file__).with_name("fast_sampling.py"),
            Path(__file__).with_name("step_schedulers.py"),
            Path(__file__).with_name("diffusion_schedule.py"),
        ],
        sample_seed=week2.sample_seed,
        n_generated=week2.smoke_n,
        train_seeds=[42],
    )
    (diagnostic_dir / "ddim_diagnostic_decision.json").write_text(
        json.dumps(decision, indent=2),
        encoding="utf-8",
    )
    _plot_diagnostic_grids(
        frame,
        diagnostic_dir / "ddim_diagnostic_grid_comparison.png",
    )
    return frame


def run_eta_sweep(week2: Week2Config) -> pd.DataFrame:
    """Run the seed-42 N=20 eta sweep without changing formal H1/H2 results."""
    output_dir = Path(week2.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corrected_dir = Path(week2.corrected_schedule_dir)
    feature_model = _load_feature_model(corrected_dir, device)
    test_images, test_labels = load_fashion_csv("res/csv/fashion-mnist_test.csv")
    real_features = extract_embeddings(
        feature_model,
        test_images[test_labels == week2.class_label],
        device,
    )
    latent_bank = make_latent_bank(week2.smoke_n, week2.sample_seed)
    checkpoint = resolve_checkpoint_for_seed(corrected_dir, 100, 42)
    config = TrainConfig(num_timesteps=100, seed=42, max_samples=3500)
    rows: list[dict] = []
    for group in eta_sweep_groups():
        run_dir = _phase2_run_dir(
            output_dir,
            42,
            group,
            20,
            week2.smoke_n,
        )
        report_path = run_dir / "report.json"
        if report_path.exists():
            row = json.loads(report_path.read_text(encoding="utf-8"))
            print(f"Skipping completed {row['run_id']}")
        else:
            row = evaluate_sampling_run(
                group=group,
                config=config,
                checkpoint_path=checkpoint,
                profile=None,
                real_features=real_features,
                feature_model=feature_model,
                latent_bank=latent_bank,
                output_dir=output_dir,
                device=device,
                n_generated=week2.smoke_n,
                sample_seed=week2.sample_seed,
                sample_n=20,
                sample_batch_size=week2.sample_batch_size,
            )
            print(
                f"{row['run_id']} eta={row['eta']:.2f} "
                f"FID={row['feature_fid']:.2f}"
            )
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values("eta")
    diagnostic_dir = output_dir / "diagnostics"
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(diagnostic_dir / "eta_sweep_n20_seed42.csv", index=False)

    b20_report = (
        output_dir
        / "runs"
        / f"seed42_B20_uniform_t_N20_n{week2.smoke_n}"
        / "report.json"
    )
    b20_fid = None
    if b20_report.exists():
        b20_fid = float(
            json.loads(b20_report.read_text(encoding="utf-8"))["feature_fid"]
        )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(frame["eta"], frame["feature_fid"], marker="o", label="T100, N20 DDIM")
    if b20_fid is not None:
        ax.axhline(
            b20_fid,
            color="#b91c1c",
            linestyle="--",
            label=f"B20 ancestral ({b20_fid:.2f})",
        )
    ax.set_xlabel("DDIM eta")
    ax.set_ylabel("Feature FID (n=64)")
    ax.set_title("Seed 42 stochasticity diagnostic at N=20")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(diagnostic_dir / "eta_sweep_n20_seed42.png", dpi=160)
    plt.close()
    return frame


def run_route_a_confirmatory(
    week2: Week2Config,
    seeds: tuple[int, ...] = (42, 123, 777),
) -> pd.DataFrame:
    """Run the independent three-seed confirmatory negative-result matrix."""
    output_dir = Path(week2.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corrected_dir = Path(week2.corrected_schedule_dir)
    feature_model = _load_feature_model(corrected_dir, device)
    test_images, test_labels = load_fashion_csv("res/csv/fashion-mnist_test.csv")
    real_features = extract_embeddings(
        feature_model,
        test_images[test_labels == week2.class_label],
        device,
    )
    latent_bank = make_latent_bank(week2.n_generated, week2.sample_seed)
    result_dir = output_dir / "route_a"
    result_dir.mkdir(parents=True, exist_ok=True)
    partial_path = result_dir / "route_a_run_metrics_partial.csv"
    rows: list[dict] = []
    checkpoint_paths: dict[str, Path] = {}

    for seed in seeds:
        for group in route_a_groups():
            train_t = int(group["train_T"])
            sample_n = int(group["sample_N"])
            checkpoint = resolve_checkpoint_for_seed(corrected_dir, train_t, seed)
            checkpoint_paths[f"seed{seed}_T{train_t}"] = checkpoint
            config = TrainConfig(
                num_timesteps=train_t,
                seed=seed,
                max_samples=3500,
            )
            run_dir = _phase2_run_dir(
                output_dir,
                seed,
                group,
                sample_n,
                week2.n_generated,
            )
            report_path = run_dir / "report.json"
            if report_path.exists():
                row = json.loads(report_path.read_text(encoding="utf-8"))
                print(f"Skipping completed {row['run_id']}")
            else:
                row = evaluate_sampling_run(
                    group=group,
                    config=config,
                    checkpoint_path=checkpoint,
                    profile=None,
                    real_features=real_features,
                    feature_model=feature_model,
                    latent_bank=latent_bank,
                    output_dir=output_dir,
                    device=device,
                    n_generated=week2.n_generated,
                    sample_seed=week2.sample_seed,
                    sample_n=sample_n,
                    sample_batch_size=week2.sample_batch_size,
                )
                print(
                    f"{row['run_id']} FID={row['feature_fid']:.2f} "
                    f"latency={row['latency_mean_sec_per_img']:.4f}s/img"
                )
            rows.append(row)
            pd.DataFrame(rows).to_csv(partial_path, index=False)

    frame = pd.DataFrame(rows)
    expected = len(seeds) * len(route_a_groups())
    if len(frame) != expected:
        raise RuntimeError(
            f"Route A incomplete: expected {expected} runs, got {len(frame)}"
        )
    provenance = build_provenance(
        checkpoint_paths=checkpoint_paths,
        feature_model_path=corrected_dir / "fashion_feature_cnn.pth",
        source_paths=[
            Path(__file__),
            Path(__file__).with_name("fast_sampling.py"),
            Path(__file__).with_name("step_schedulers.py"),
            Path(__file__).with_name("diffusion_schedule.py"),
            Path(__file__).with_name("week2_phase2_analysis.py"),
        ],
        sample_seed=week2.sample_seed,
        n_generated=week2.n_generated,
        train_seeds=list(seeds),
    )
    write_route_a_artifacts(frame, result_dir, provenance)
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Week 2 few-step sampling experiments")
    parser.add_argument(
        "--phase",
        choices=[
            "audit",
            "timing",
            "profile",
            "phase1",
            "phase1-smoke",
            "phase2",
            "phase2-smoke",
            "ddim-diagnostics",
            "eta-sweep-smoke",
            "route-a-confirmatory",
        ],
        required=True,
    )
    parser.add_argument("--output-dir", default="src/results_Week2")
    parser.add_argument(
        "--corrected-schedule-dir",
        default="src/results_Corrected_Schedule",
    )
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 777])
    parser.add_argument("--sample-n", type=int, default=20)
    parser.add_argument("--n-generated", type=int, default=1024)
    parser.add_argument("--sample-batch-size", type=int, default=128)
    parser.add_argument(
        "--force-formal",
        action="store_true",
        help="Override a missing or failed DDIM diagnostic gate.",
    )
    parser.add_argument("--timing-epochs", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    week2 = Week2Config(
        output_dir=args.output_dir,
        corrected_schedule_dir=args.corrected_schedule_dir,
        train_seed=args.train_seed,
        sample_n=args.sample_n,
        n_generated=args.n_generated,
        sample_batch_size=args.sample_batch_size,
    )
    output_dir = Path(week2.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "audit":
        phase0_audit(output_dir, train_t=100)
        print("Phase 0 audit complete.")
    elif args.phase == "timing":
        row = phase0_timing(output_dir, seed=args.train_seed, epochs=args.timing_epochs)
        print(json.dumps(row, indent=2))
    elif args.phase == "profile":
        corrected_dir = Path(week2.corrected_schedule_dir)
        checkpoint = _checkpoint_for_seed(corrected_dir, 100, args.train_seed)
        config = TrainConfig(num_timesteps=100, seed=args.train_seed)
        profile_path = output_dir / "phase0" / f"teacher_profile_seed{args.train_seed}.csv"
        run_profiling(checkpoint, config, profile_path, ProfileConfig(train_seed=args.train_seed))
        plot_teacher_profile(pd.read_csv(profile_path), output_dir / "phase0" / "teacher_profile_curves.png")
        print(f"Profile saved to {profile_path}")
    elif args.phase == "phase1-smoke":
        run_phase1(week2, groups=PHASE1_GROUPS[:7], smoke=True)
    elif args.phase == "phase1":
        run_phase1(week2, groups=PHASE1_GROUPS[:7], smoke=False)
    elif args.phase == "phase2-smoke":
        run_phase2(week2, seeds=tuple(args.seeds), smoke=True)
    elif args.phase == "phase2":
        run_phase2(
            week2,
            seeds=tuple(args.seeds),
            smoke=False,
            force_formal=args.force_formal,
        )
    elif args.phase == "ddim-diagnostics":
        run_ddim_diagnostics(week2)
    elif args.phase == "eta-sweep-smoke":
        run_eta_sweep(week2)
    elif args.phase == "route-a-confirmatory":
        run_route_a_confirmatory(week2, seeds=tuple(args.seeds))


if __name__ == "__main__":
    main()
