import pandas as pd
import pytest

from src.week2_experiment_suite import (
    assert_formal_phase2_allowed,
    diagnostic_groups,
    eta_sweep_groups,
    phase2_groups,
    resolve_checkpoint_for_seed,
    route_a_groups,
    summarize_ddim_diagnostics,
)
from src.week2_phase2_analysis import (
    build_paired_deltas,
    build_route_a_pairs,
    normalize_corrected_baselines,
    summarize_route_a,
    summarize_hypotheses,
)
from src.week2_provenance import build_provenance, sha256_file


def _method_runs() -> pd.DataFrame:
    rows = []
    for seed, fid_lambda, fid_ea in [
        (42, 120.0, 108.0),
        (123, 110.0, 103.0),
        (777, 130.0, 120.0),
    ]:
        rows.extend(
            [
                {
                    "train_seed": seed,
                    "method_id": "M20-lambda",
                    "feature_fid": fid_lambda,
                    "feature_kid": 190.0,
                    "latency_mean_sec_per_img": 0.02,
                    "nfe": 20,
                },
                {
                    "train_seed": seed,
                    "method_id": "M20-EA",
                    "feature_fid": fid_ea,
                    "feature_kid": 180.0,
                    "latency_mean_sec_per_img": 0.0205,
                    "nfe": 20,
                },
            ]
        )
    return pd.DataFrame(rows)


def _baseline_runs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "config_name": [
                "Corrected_T20_E40",
                "Corrected_T20_E40_seed123",
                "Corrected_T20_E40_seed777",
            ],
            "num_timesteps": [20, 20, 20],
            "seed": [42, 123, 777],
            "feature_fid": [134.0, 135.0, 140.0],
            "feature_kid_mean": [193.0, 194.0, 220.0],
            "latency_seconds_per_image": [0.016, 0.0165, 0.015],
        }
    )


def test_phase2_matrix_is_pre_registered():
    groups = phase2_groups()
    assert [group["method_id"] for group in groups] == ["M20-lambda", "M20-EA"]
    assert groups[0]["schedule_family"] == "uniform_lambda"
    assert groups[1]["schedule_family"] == "error_curvature"
    assert all(group["solver"] == "ddim" for group in groups)


def test_diagnostic_matrix_contains_full_chain_and_uniform_t_ddim():
    groups = diagnostic_groups()
    assert [group["method_id"] for group in groups] == ["D0", "D1", "D2"]
    assert [group["sample_N"] for group in groups] == [100, 20, 100]
    assert all(group["train_T"] == 100 for group in groups)
    assert all(group["solver"] == "ddim" for group in groups)
    assert all(group["schedule_family"] == "uniform_t" for group in groups)
    assert groups[2]["eta"] == 1.0


def test_eta_sweep_uses_fixed_teacher_schedule_and_nfe():
    groups = eta_sweep_groups()
    assert [group["eta"] for group in groups] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert all(group["train_T"] == 100 for group in groups)
    assert all(group["sample_N"] == 20 for group in groups)
    assert all(group["schedule_family"] == "uniform_t" for group in groups)


def test_route_a_matrix_is_fixed_and_excludes_d2():
    groups = route_a_groups()
    assert [group["method_id"] for group in groups] == [
        "B100",
        "D0",
        "B20",
        "D1",
    ]
    assert [group["sample_N"] for group in groups] == [100, 100, 20, 20]
    assert "D2" not in {group["method_id"] for group in groups}


def test_route_a_summary_pairs_each_seed_and_reports_direction():
    rows = []
    for seed in (42, 123, 777):
        rows.extend(
            [
                {"train_seed": seed, "method_id": "B100", "feature_fid": 100.0},
                {"train_seed": seed, "method_id": "D0", "feature_fid": 150.0},
                {"train_seed": seed, "method_id": "B20", "feature_fid": 120.0},
                {"train_seed": seed, "method_id": "D1", "feature_fid": 160.0},
            ]
        )
    paired = build_route_a_pairs(pd.DataFrame(rows))
    summary = summarize_route_a(paired)
    assert paired["delta_fid_d0_minus_b100"].tolist() == [50.0, 50.0, 50.0]
    assert paired["delta_fid_d1_minus_b20"].tolist() == [40.0, 40.0, 40.0]
    assert summary["d0_worse_than_b100_seeds"] == 3
    assert summary["d1_worse_than_b20_seeds"] == 3
    assert summary["mean_relative_d0_degradation_pct"] == 50.0


def test_provenance_hashes_inputs(tmp_path):
    checkpoint = tmp_path / "teacher.pth"
    feature = tmp_path / "feature.pth"
    source = tmp_path / "sampler.py"
    checkpoint.write_bytes(b"checkpoint")
    feature.write_bytes(b"feature")
    source.write_text("sampler = 1\n", encoding="utf-8")
    provenance = build_provenance(
        checkpoint_paths={"seed42_T100": checkpoint},
        feature_model_path=feature,
        source_paths=[source],
        sample_seed=20260801,
        n_generated=1024,
        train_seeds=[42, 123, 777],
    )
    assert provenance["checkpoints"]["seed42_T100"]["sha256"] == sha256_file(
        checkpoint
    )
    assert provenance["feature_model"]["sha256"] == sha256_file(feature)
    assert provenance["sample_seed"] == 20260801
    assert provenance["n_generated"] == 1024


def test_diagnostic_summary_selects_full_chain_failure_branch():
    frame = pd.DataFrame(
        [
            {"method_id": "B100", "feature_fid": 120.0},
            {"method_id": "B20", "feature_fid": 135.0},
            {"method_id": "D0", "feature_fid": 180.0},
            {"method_id": "D1", "feature_fid": 220.0},
            {"method_id": "D2", "feature_fid": 180.0},
        ]
    )
    summary = summarize_ddim_diagnostics(frame, relative_tolerance=0.15)
    assert summary["decision"] == "full_chain_ddim_abnormal"
    assert summary["run_formal_phase2"] is False


def test_diagnostic_summary_selects_short_trajectory_branch():
    frame = pd.DataFrame(
        [
            {"method_id": "B100", "feature_fid": 120.0},
            {"method_id": "B20", "feature_fid": 135.0},
            {"method_id": "D0", "feature_fid": 125.0},
            {"method_id": "D1", "feature_fid": 180.0},
            {"method_id": "D2", "feature_fid": 125.0},
        ]
    )
    summary = summarize_ddim_diagnostics(frame, relative_tolerance=0.15)
    assert summary["decision"] == "short_trajectory_degradation"
    assert summary["run_formal_phase2"] is False


def test_diagnostic_summary_isolates_eta_zero_mismatch():
    frame = pd.DataFrame(
        [
            {"method_id": "B100", "feature_fid": 120.0},
            {"method_id": "B20", "feature_fid": 135.0},
            {"method_id": "D0", "feature_fid": 180.0},
            {"method_id": "D1", "feature_fid": 220.0},
            {"method_id": "D2", "feature_fid": 122.0},
        ]
    )
    summary = summarize_ddim_diagnostics(frame, relative_tolerance=0.15)
    assert summary["decision"] == "deterministic_ddim_teacher_mismatch"
    assert summary["eta_one_matches_ancestral_quality"] is True


def test_formal_phase2_is_blocked_by_failed_diagnostics(tmp_path):
    diagnostic_dir = tmp_path / "diagnostics"
    diagnostic_dir.mkdir()
    (diagnostic_dir / "ddim_diagnostic_decision.json").write_text(
        '{"run_formal_phase2": false, "decision": "deterministic_ddim_teacher_mismatch"}',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="deterministic_ddim_teacher_mismatch"):
        assert_formal_phase2_allowed(tmp_path)


def test_formal_phase2_requires_diagnostics_unless_forced(tmp_path):
    with pytest.raises(RuntimeError, match="Run --phase ddim-diagnostics"):
        assert_formal_phase2_allowed(tmp_path)
    assert_formal_phase2_allowed(tmp_path, force=True) is None


def test_checkpoint_resolution_supports_legacy_seed42_name(tmp_path):
    legacy = tmp_path / "runs" / "Corrected_T100_E40"
    legacy.mkdir(parents=True)
    checkpoint = legacy / "optimized_model_ema.pth"
    checkpoint.touch()
    assert resolve_checkpoint_for_seed(tmp_path, train_t=100, seed=42) == checkpoint


def test_checkpoint_resolution_rejects_missing_seed(tmp_path):
    with pytest.raises(FileNotFoundError, match="seed=123"):
        resolve_checkpoint_for_seed(tmp_path, train_t=100, seed=123)


def test_paired_deltas_use_ea_minus_lambda_sign():
    paired = build_paired_deltas(_method_runs())
    assert paired["train_seed"].tolist() == [42, 123, 777]
    assert paired["delta_fid"].tolist() == [-12.0, -7.0, -10.0]
    assert paired["relative_fid_gain_pct"].round(3).tolist() == [10.0, 6.364, 7.692]


def test_paired_deltas_reject_missing_method_pair():
    incomplete = _method_runs().query(
        "not (train_seed == 777 and method_id == 'M20-EA')"
    )
    with pytest.raises(ValueError, match="Missing paired Phase 2"):
        build_paired_deltas(incomplete)


def test_h1_requires_three_of_three_and_five_percent_mean_gain():
    paired = build_paired_deltas(_method_runs())
    baselines = normalize_corrected_baselines(_baseline_runs())
    summary = summarize_hypotheses(paired, baselines, practical_threshold_pct=5.0)
    assert summary["h1"]["supported"] is True
    assert summary["h1"]["ea_non_worse_seeds"] == 3
    assert summary["h1"]["mean_relative_fid_gain_pct"] >= 5.0
    assert summary["h2"]["lambda_better_than_b20_seeds"] == 3


def test_baseline_normalization_preserves_seed_pairing():
    normalized = normalize_corrected_baselines(_baseline_runs())
    assert normalized["method_id"].tolist() == ["B20", "B20", "B20"]
    assert normalized["train_seed"].tolist() == [42, 123, 777]
