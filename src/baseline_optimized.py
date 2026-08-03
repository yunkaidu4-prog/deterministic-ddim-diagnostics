import argparse
import copy
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision.utils import make_grid, save_image
from tqdm import tqdm


@dataclass
class TrainConfig:
    image_size: int = 28
    batch_size: int = 128
    learning_rate: float = 2e-4
    epochs: int = 40
    num_timesteps: int = 100
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    beta_schedule: str = "cosine"
    max_samples: int = 6000
    ema_decay: float = 0.995
    num_generate: int = 64
    sample_every: int = 10
    seed: int = 42
    class_label: int = 4
    results_dir: str = "src/results_Baseline_Optimized"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def load_data(config: TrainConfig) -> DataLoader:
    csv_path = Path("res/csv/fashion-mnist_train.csv")
    df = pd.read_csv(csv_path)
    class_mask = df.iloc[:, 0] == config.class_label
    x = df.loc[class_mask].iloc[:, 1:].values
    y = df.loc[class_mask].iloc[:, 0].values

    if config.max_samples > 0:
        x = x[: config.max_samples]
        y = y[: config.max_samples]

    x = x / 127.5 - 1.0
    x = torch.tensor(x, dtype=torch.float32).reshape(-1, 1, 28, 28)
    y = torch.tensor(y, dtype=torch.int64)
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=True)


def make_beta_schedule(name: str, timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    if name == "linear":
        return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
    if name == "cosine":
        steps = timesteps + 1
        t = torch.linspace(0, timesteps, steps, dtype=torch.float32) / timesteps
        s = 0.008
        alpha_bar = torch.cos(((t + s) / (1 + s)) * math.pi * 0.5) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
        return torch.clamp(betas, min=beta_start, max=0.999)
    raise ValueError(f"Unsupported beta schedule: {name}")


def build_report_grid(images: torch.Tensor, nrow: int = 8, padding: int = 2) -> torch.Tensor:
    images = torch.clamp((images + 1.0) / 2.0, 0.0, 1.0)
    return make_grid(images, nrow=nrow, padding=padding)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat((torch.sin(emb), torch.cos(emb)), dim=-1)
        return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(8, out_ch),
            nn.SiLU(),
        )
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.block1(x)
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.block2(h)
        return h + self.shortcut(x)


class BetterUNet(nn.Module):
    def __init__(self, time_dim: int = 128, base_ch: int = 32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.down1 = ResBlock(1, base_ch, time_dim)
        self.down2 = ResBlock(base_ch, base_ch * 2, time_dim)
        self.pool = nn.AvgPool2d(2)
        self.mid = ResBlock(base_ch * 2, base_ch * 2, time_dim)
        self.up = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.up_block = ResBlock(base_ch * 2, base_ch, time_dim)
        self.out = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        h1 = self.down1(x, t_emb)
        h2 = self.pool(h1)
        h2 = self.down2(h2, t_emb)
        h_mid = self.mid(h2, t_emb)
        h_up = self.up(h_mid)
        h = torch.cat([h_up, h1], dim=1)
        h = self.up_block(h, t_emb)
        return self.out(h)


class DiffusionProcess:
    def __init__(self, config: TrainConfig, device: torch.device):
        self.device = device
        self.timesteps = config.num_timesteps
        self.betas = make_beta_schedule(
            config.beta_schedule,
            config.num_timesteps,
            config.beta_start,
            config.beta_end,
        ).to(device)
        self.alphas = (1.0 - self.betas).to(device)
        self.alpha_bars = torch.cumprod(self.alphas, dim=0).to(device)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        sqrt_alpha_bar = torch.sqrt(self.alpha_bars[t])[:, None, None, None]
        sqrt_one_minus_alpha_bar = torch.sqrt(1 - self.alpha_bars[t])[:, None, None, None]
        return sqrt_alpha_bar * x0 + sqrt_one_minus_alpha_bar * noise

    @torch.no_grad()
    def p_sample(self, model: nn.Module, xt: torch.Tensor, t: int) -> torch.Tensor:
        batch_size = xt.shape[0]
        t_tensor = torch.full((batch_size,), t, dtype=torch.long, device=self.device)
        eps_theta = model(xt, t_tensor)

        alpha_t = self.alphas[t]
        alpha_bar_t = self.alpha_bars[t]
        beta_t = self.betas[t]
        alpha_bar_prev = self.alpha_bars[t - 1] if t > 0 else torch.ones_like(alpha_bar_t)
        pred_x0 = (xt - torch.sqrt(1 - alpha_bar_t) * eps_theta) / torch.sqrt(alpha_bar_t)
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)
        mean_coef_x0 = beta_t * torch.sqrt(alpha_bar_prev) / (1 - alpha_bar_t)
        mean_coef_xt = (1 - alpha_bar_prev) * torch.sqrt(alpha_t) / (1 - alpha_bar_t)
        mean = mean_coef_x0 * pred_x0 + mean_coef_xt * xt

        if t > 0:
            var = ((1 - alpha_bar_prev) / (1 - alpha_bar_t)) * beta_t
            noise = torch.randn_like(xt)
            return mean + torch.sqrt(var) * noise
        return mean

    @torch.no_grad()
    def sample(self, model: nn.Module, num_images: int, capture_steps=None):
        model.eval()
        xt = torch.randn(num_images, 1, 28, 28, device=self.device)
        trajectory = []
        capture_set = set(capture_steps or [])
        for t in reversed(range(self.timesteps)):
            xt = self.p_sample(model, xt, t)
            if t in capture_set:
                trajectory.append((t, xt.detach().cpu()))
        model.train()
        return xt.detach().cpu(), trajectory


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)


def compute_generation_metrics(samples: torch.Tensor) -> dict:
    x = torch.clamp((samples + 1.0) / 2.0, 0.0, 1.0).view(samples.shape[0], -1)
    mean_intensity = x.mean().item()
    std_intensity = x.std().item()
    diversity = torch.pdist(x, p=2).mean().item() if x.shape[0] > 1 else 0.0
    saturation = ((x < 0.02) | (x > 0.98)).float().mean().item()
    return {
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
        "pairwise_l2_diversity": diversity,
        "saturation_ratio": saturation,
    }


def plot_training_curve(losses: list[float], out_path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    plt.plot(losses, label="Train loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE noise prediction loss")
    plt.title("Optimized DDPM Baseline Training Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_beta_schedule(betas: torch.Tensor, out_path: Path) -> None:
    plt.figure(figsize=(8, 4.5))
    plt.plot(betas.cpu().numpy(), linewidth=2)
    plt.xlabel("Timestep")
    plt.ylabel("beta_t")
    plt.title("Noise Schedule (beta_t)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_denoise_trajectory(trajectory: list[tuple[int, torch.Tensor]], out_path: Path) -> None:
    if not trajectory:
        return
    imgs = []
    labels = []
    for t, tensor in sorted(trajectory, key=lambda x: x[0], reverse=True):
        imgs.append(torch.clamp((tensor[0] + 1) / 2, 0, 1))
        labels.append(f"t={t}")

    fig, axes = plt.subplots(1, len(imgs), figsize=(2 * len(imgs), 2.5))
    if len(imgs) == 1:
        axes = [axes]
    for ax, img, label in zip(axes, imgs, labels):
        ax.imshow(img.squeeze(0).numpy(), cmap="gray")
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.suptitle("Denoising Trajectory (Single Sample)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_metric_bars(metrics: dict, out_path: Path) -> None:
    keys = list(metrics.keys())
    values = [metrics[k] for k in keys]
    plt.figure(figsize=(9, 4.5))
    plt.bar(keys, values)
    plt.xticks(rotation=20, ha="right")
    plt.title("Generated Sample Diagnostics (Optimized Baseline)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def train(config: TrainConfig) -> dict:
    set_seed(config.seed)
    os.makedirs(config.results_dir, exist_ok=True)
    results_path = Path(config.results_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = load_data(config)
    model = BetterUNet(time_dim=128, base_ch=32).to(device)
    ema_model = copy.deepcopy(model).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    criterion = nn.MSELoss()
    diffusion = DiffusionProcess(config, device)

    losses = []
    for epoch in range(1, config.epochs + 1):
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.epochs}", leave=False)
        for images, _ in pbar:
            images = images.to(device)
            batch_size = images.shape[0]
            t = torch.randint(0, config.num_timesteps, (batch_size,), device=device, dtype=torch.long)
            noise = torch.randn_like(images)
            xt = diffusion.q_sample(images, t, noise)

            pred_noise = model(xt, t)
            loss = criterion(pred_noise, noise)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            update_ema(ema_model, model, config.ema_decay)

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = epoch_loss / len(train_loader)
        losses.append(avg_loss)
        print(f"Epoch {epoch:03d} | avg_loss={avg_loss:.6f}")

        if epoch % config.sample_every == 0 or epoch == config.epochs:
            samples, _ = diffusion.sample(ema_model, 16)
            grid = build_report_grid(samples, nrow=4, padding=2)
            save_image(grid, results_path / f"samples_epoch_{epoch:03d}.png")

    final_samples, trajectory = diffusion.sample(
        ema_model,
        config.num_generate,
        capture_steps=[config.num_timesteps - 1, 75, 50, 25, 10, 0],
    )
    final_grid = build_report_grid(final_samples, nrow=8, padding=2)
    save_image(final_grid, results_path / "optimized_final_grid.png")

    torch.save(model.state_dict(), results_path / "optimized_model.pth")
    torch.save(ema_model.state_dict(), results_path / "optimized_model_ema.pth")

    plot_training_curve(losses, results_path / "analysis_loss_curve.png")
    pd.DataFrame(
        {"epoch": list(range(1, len(losses) + 1)), "train_loss": losses}
    ).to_csv(results_path / "loss_history.csv", index=False)
    plot_beta_schedule(diffusion.betas, results_path / "analysis_beta_schedule.png")
    plot_denoise_trajectory(trajectory, results_path / "analysis_denoise_trajectory.png")
    metrics = compute_generation_metrics(final_samples)
    plot_metric_bars(metrics, results_path / "analysis_metric_bars.png")
    terminal_alpha_bar = diffusion.alpha_bars[-1].item()

    report = {
        "config": asdict(config),
        "device": str(device),
        "final_train_loss": losses[-1],
        "schedule_diagnostics": {
            "terminal_alpha_bar": terminal_alpha_bar,
            "terminal_signal_coefficient": math.sqrt(terminal_alpha_bar),
            "terminal_noise_coefficient": math.sqrt(1.0 - terminal_alpha_bar),
            "max_beta": diffusion.betas.max().item(),
        },
        "generation_metrics": metrics,
        "loss_history": losses,
        "artifacts": {
            "final_grid": str(results_path / "optimized_final_grid.png"),
            "loss_curve": str(results_path / "analysis_loss_curve.png"),
            "loss_history_csv": str(results_path / "loss_history.csv"),
            "beta_schedule": str(results_path / "analysis_beta_schedule.png"),
            "denoise_trajectory": str(results_path / "analysis_denoise_trajectory.png"),
            "metric_bars": str(results_path / "analysis_metric_bars.png"),
        },
    }
    with open(results_path / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Optimized DDPM baseline training and report visuals.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["linear", "cosine"])
    parser.add_argument("--results-dir", type=str, default="src/results_Baseline_Optimized")
    args = parser.parse_args()

    return TrainConfig(
        epochs=args.epochs,
        num_timesteps=args.timesteps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_samples=args.max_samples,
        beta_schedule=args.schedule,
        results_dir=args.results_dir,
    )


def main() -> None:
    config = parse_args()
    report = train(config)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
