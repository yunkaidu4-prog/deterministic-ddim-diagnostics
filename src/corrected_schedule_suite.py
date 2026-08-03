import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchvision.utils import save_image

from src.baseline_optimized import (
    BetterUNet,
    DiffusionProcess,
    TrainConfig,
    build_report_grid,
    train,
)
from src.fashion_feature_metrics import (
    FashionFeatureCNN,
    benchmark_callable,
    extract_embeddings,
    frechet_distance,
    kid_score,
    load_fashion_csv,
    train_feature_extractor,
)


def load_or_train_feature_model(output_dir: Path, device: torch.device) -> tuple[FashionFeatureCNN, dict]:
    checkpoint = output_dir / "fashion_feature_cnn.pth"
    metadata_path = checkpoint.with_suffix(".json")
    if checkpoint.exists():
        model = FashionFeatureCNN().to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        return model, metadata

    result = train_feature_extractor(
        "res/csv/fashion-mnist_train.csv",
        "res/csv/fashion-mnist_test.csv",
        checkpoint,
        device,
        epochs=5,
    )
    return result["model"], {"history": result["history"]}


def evaluate_checkpoint(
    result_dir: Path,
    config: TrainConfig,
    feature_model: FashionFeatureCNN,
    real_features: np.ndarray,
    device: torch.device,
    eval_samples: int,
) -> dict:
    model = BetterUNet().to(device)
    model.load_state_dict(torch.load(result_dir / "optimized_model_ema.pth", map_location=device))
    diffusion = DiffusionProcess(config, device)

    torch.manual_seed(config.seed + 10_000)
    fake_samples, _ = diffusion.sample(model, eval_samples)
    save_image(
        build_report_grid(fake_samples[:64], nrow=8, padding=2),
        result_dir / "evaluation_grid.png",
    )
    fake_features = extract_embeddings(feature_model, fake_samples, device)
    fid = frechet_distance(real_features, fake_features)
    kid = kid_score(
        real_features,
        fake_features,
        subset_size=min(100, eval_samples),
        num_subsets=20,
        seed=config.seed,
    )

    torch.manual_seed(config.seed + 20_000)
    latency = benchmark_callable(
        lambda: diffusion.sample(model, 32)[0],
        items_per_call=32,
        warmup=1,
        repeats=3,
    )
    return {
        "feature_fid": fid,
        "feature_kid_mean": kid["mean"],
        "feature_kid_std": kid["std"],
        "latency_seconds_per_image": latency["mean_seconds_per_item"],
        "latency_seconds_per_batch": latency["mean_seconds_per_call"],
        "eval_samples": eval_samples,
    }


def plot_results(frame: pd.DataFrame, output_dir: Path) -> None:
    labels = frame["config_name"].tolist()
    x = np.arange(len(labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(labels, frame["feature_fid"], color="#2563eb")
    axes[0].set_title("Fashion-feature FID (lower is better)")
    axes[0].set_ylabel("FID")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(labels, frame["feature_kid_mean"], color="#0f766e")
    axes[1].errorbar(
        x,
        frame["feature_kid_mean"],
        yerr=frame["feature_kid_std"],
        fmt="none",
        ecolor="black",
        capsize=4,
    )
    axes[1].set_title("Fashion-feature KID (lower is better)")
    axes[1].set_ylabel("KID")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(output_dir / "plot_feature_fid_kid.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.8))
    plt.bar(labels, frame["latency_seconds_per_image"], color="#dc8b25")
    plt.ylabel("Seconds per generated image")
    plt.title("Measured CPU Sampling Latency")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "plot_sampling_latency.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.scatter(
        frame["latency_seconds_per_image"],
        frame["feature_fid"],
        s=100,
        c=frame["num_timesteps"],
        cmap="viridis",
    )
    for _, row in frame.iterrows():
        plt.annotate(
            row["config_name"],
            (row["latency_seconds_per_image"], row["feature_fid"]),
            xytext=(6, 5),
            textcoords="offset points",
        )
    plt.xlabel("Seconds per generated image (lower is faster)")
    plt.ylabel("Fashion-feature FID (lower is better)")
    plt.title("Corrected Schedule: Quality–Latency Frontier")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "plot_quality_latency_frontier.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4.8))
    plt.semilogy(labels, frame["terminal_alpha_bar"], marker="o", linewidth=2)
    plt.axhline(1e-3, color="#9f3a38", linestyle="--", label="terminal-noise target")
    plt.ylabel("Terminal alpha_bar (log scale)")
    plt.title("Terminal Forward-Process Signal")
    plt.xticks(rotation=20, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "plot_terminal_alpha_bar.png", dpi=160)
    plt.close()


def run_suite(output_dir: Path, epochs: int, max_samples: int, eval_samples: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_model, feature_metadata = load_or_train_feature_model(output_dir, device)
    feature_model.eval()

    test_images, test_labels = load_fashion_csv("res/csv/fashion-mnist_test.csv")
    real_coats = test_images[test_labels == 4]
    real_features = extract_embeddings(feature_model, real_coats, device)

    rows = []
    for timesteps in (100, 50, 20):
        config_name = f"Corrected_T{timesteps}_E{epochs}"
        result_dir = output_dir / "runs" / config_name
        config = TrainConfig(
            epochs=epochs,
            num_timesteps=timesteps,
            beta_schedule="cosine",
            max_samples=max_samples,
            seed=42,
            sample_every=epochs,
            results_dir=str(result_dir),
        )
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
        row = {
            "config_name": config_name,
            "num_timesteps": timesteps,
            "epochs": epochs,
            "seed": config.seed,
            "final_train_loss": report["final_train_loss"],
            "terminal_alpha_bar": report["schedule_diagnostics"]["terminal_alpha_bar"],
            "terminal_signal_coefficient": report["schedule_diagnostics"][
                "terminal_signal_coefficient"
            ],
            **evaluation,
            "result_dir": str(result_dir),
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(output_dir / "corrected_results_partial.csv", index=False)

    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "corrected_results.csv", index=False)
    plot_results(frame, output_dir)

    classifier_accuracy = None
    history = feature_metadata.get("history", [])
    if history:
        classifier_accuracy = history[-1].get("test_accuracy")
    best_quality = frame.loc[frame["feature_fid"].idxmin()]
    fastest = frame.loc[frame["latency_seconds_per_image"].idxmin()]
    summary = {
        "device": str(device),
        "feature_classifier_test_accuracy": classifier_accuracy,
        "best_feature_fid_config": best_quality["config_name"],
        "best_feature_fid": float(best_quality["feature_fid"]),
        "fastest_config": fastest["config_name"],
        "fastest_seconds_per_image": float(fastest["latency_seconds_per_image"]),
        "limitations": [
            "Corrected schedule comparison currently uses one random seed.",
            "Feature FID/KID use a Fashion-MNIST classifier, not ImageNet Inception.",
        ],
    }
    (output_dir / "corrected_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Corrected cosine schedule experiment suite.")
    parser.add_argument("--output-dir", default="src/results_Corrected_Schedule")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--max-samples", type=int, default=4000)
    parser.add_argument("--eval-samples", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_suite(Path(args.output_dir), args.epochs, args.max_samples, args.eval_samples)


if __name__ == "__main__":
    main()
