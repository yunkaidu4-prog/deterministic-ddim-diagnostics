import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.baseline_optimized import TrainConfig, train
from src.corrected_schedule_suite import evaluate_checkpoint
from src.fashion_feature_metrics import (
    FashionFeatureCNN,
    extract_embeddings,
    load_fashion_csv,
)


def load_feature_model(output_dir: Path, device: torch.device) -> FashionFeatureCNN:
    checkpoint = output_dir / "fashion_feature_cnn.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Missing {checkpoint}; run src.corrected_schedule_suite first."
        )
    model = FashionFeatureCNN().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()
    return model


def aggregate_and_plot(output_dir: Path, frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby(["num_timesteps", "epochs"], as_index=False)
        .agg(
            runs=("seed", "count"),
            final_loss_mean=("final_train_loss", "mean"),
            final_loss_std=("final_train_loss", "std"),
            feature_fid_mean=("feature_fid", "mean"),
            feature_fid_std=("feature_fid", "std"),
            feature_kid_mean=("feature_kid_mean", "mean"),
            feature_kid_std_across_runs=("feature_kid_mean", "std"),
            latency_mean=("latency_seconds_per_image", "mean"),
            latency_std=("latency_seconds_per_image", "std"),
        )
        .sort_values("num_timesteps", ascending=False)
    )
    summary.to_csv(output_dir / "corrected_three_seed_summary.csv", index=False)
    labels = [f"T={int(t)}" for t in summary["num_timesteps"]]
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(x, summary["feature_fid_mean"], yerr=summary["feature_fid_std"], capsize=5)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Fashion-feature FID")
    axes[0].set_title("Feature FID across 3 seeds (lower is better)")
    axes[1].bar(
        x,
        summary["feature_kid_mean"],
        yerr=summary["feature_kid_std_across_runs"],
        capsize=5,
        color="#0f766e",
    )
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Fashion-feature KID")
    axes[1].set_title("Feature KID across 3 seeds (lower is better)")
    plt.tight_layout()
    plt.savefig(output_dir / "plot_three_seed_fid_kid.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        summary["latency_mean"],
        summary["feature_fid_mean"],
        xerr=summary["latency_std"],
        yerr=summary["feature_fid_std"],
        fmt="o",
        markersize=9,
        capsize=5,
    )
    for _, row in summary.iterrows():
        plt.annotate(
            f"T={int(row['num_timesteps'])}",
            (row["latency_mean"], row["feature_fid_mean"]),
            xytext=(7, 5),
            textcoords="offset points",
        )
    plt.xlabel("CPU seconds per image")
    plt.ylabel("Fashion-feature FID")
    plt.title("Three-seed Quality–Latency Frontier")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "plot_three_seed_quality_latency.png", dpi=160)
    plt.close()
    return summary


def run_repeats(
    output_dir: Path,
    seeds: list[int],
    epochs: int,
    max_samples: int,
    eval_samples: int,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_model = load_feature_model(output_dir, device)
    test_images, test_labels = load_fashion_csv("res/csv/fashion-mnist_test.csv")
    real_features = extract_embeddings(
        feature_model,
        test_images[test_labels == 4],
        device,
    )

    base = pd.read_csv(output_dir / "corrected_results.csv")
    rows = base.to_dict("records")
    for seed in seeds:
        for timesteps in (100, 50, 20):
            config_name = f"Corrected_T{timesteps}_E{epochs}_seed{seed}"
            result_dir = output_dir / "runs" / config_name
            config = TrainConfig(
                epochs=epochs,
                num_timesteps=timesteps,
                beta_schedule="cosine",
                max_samples=max_samples,
                seed=seed,
                sample_every=epochs,
                results_dir=str(result_dir),
            )
            report_path = result_dir / "report.json"
            if report_path.exists() and (result_dir / "repeat_evaluation.json").exists():
                print(f"Skipping completed {config_name}")
                report = json.loads(report_path.read_text())
                evaluation = json.loads((result_dir / "repeat_evaluation.json").read_text())
            else:
                print(f"\n=== Training {config_name} ===")
                report = train(config)
                evaluation = evaluate_checkpoint(
                    result_dir,
                    config,
                    feature_model,
                    real_features,
                    device,
                    eval_samples,
                )
                (result_dir / "repeat_evaluation.json").write_text(
                    json.dumps(evaluation, indent=2),
                    encoding="utf-8",
                )

            rows.append(
                {
                    "config_name": config_name,
                    "num_timesteps": timesteps,
                    "epochs": epochs,
                    "seed": seed,
                    "final_train_loss": report["final_train_loss"],
                    "terminal_alpha_bar": report["schedule_diagnostics"]["terminal_alpha_bar"],
                    "terminal_signal_coefficient": report["schedule_diagnostics"][
                        "terminal_signal_coefficient"
                    ],
                    **evaluation,
                    "result_dir": str(result_dir),
                }
            )
            pd.DataFrame(rows).to_csv(
                output_dir / "corrected_all_seed_results_partial.csv",
                index=False,
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "corrected_all_seed_results.csv", index=False)
    summary = aggregate_and_plot(output_dir, frame)
    best = summary.loc[summary["feature_fid_mean"].idxmin()]
    result = {
        "seeds": sorted(frame["seed"].astype(int).unique().tolist()),
        "recommended_timesteps_by_mean_fid": int(best["num_timesteps"]),
        "mean_feature_fid": float(best["feature_fid_mean"]),
        "std_feature_fid": float(best["feature_fid_std"]),
        "runs_per_configuration": int(best["runs"]),
    }
    (output_dir / "corrected_three_seed_recommendation.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add repeated corrected-schedule runs.")
    parser.add_argument("--output-dir", default="src/results_Corrected_Schedule")
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 777])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--max-samples", type=int, default=4000)
    parser.add_argument("--eval-samples", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_repeats(
        Path(args.output_dir),
        args.seeds,
        args.epochs,
        args.max_samples,
        args.eval_samples,
    )


if __name__ == "__main__":
    main()
