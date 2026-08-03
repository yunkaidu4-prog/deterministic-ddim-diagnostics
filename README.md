# Deterministic DDIM Diagnostics

A controlled Fashion-MNIST study of corrected DDPM baselines, few-step scheduling, and deterministic DDIM transfer in a small epsilon-prediction diffusion model.

This repository is maintained by **Yunkai Du**. His contributions centered on experimental analysis, corrected-baseline/DDIM comparison, Feature-FID/KID organization, and interpretation across multiple training seeds. See the [submitted report](docs/report.pdf) for the original group authorship and complete project narrative.

## Research question

Can a frozen DDPM noise-prediction model be sampled faster by selecting fewer reverse timesteps, without retraining the model and without losing generation quality?

The project follows three connected stages:

1. **Repair the baseline.** A truncated cosine schedule originally left too much signal at the terminal timestep. The corrected schedule caps each beta at `0.999`, so the final cumulative signal coefficient is below `1e-3` for 20, 50, and 100 steps.
2. **Search for a 20-step schedule.** Uniform log-SNR and error-aware schedules were tested with frozen 100-step teachers. The preregistered smoke comparison did not support the proposed error-aware advantage, and both deterministic 20-step methods were worse than the separately trained 20-step DDPM baseline.
3. **Diagnose the sampler boundary.** D0, D1, and D2 controls isolate whether the problem comes from timestep compression or from the deterministic reverse path itself. A three-seed confirmatory matrix then measures the negative result at 1,024 samples per method.

## Methods

- Dataset: Fashion-MNIST, class 4 (coat), 28 x 28 grayscale images.
- Teacher: compact residual U-Net trained to predict Gaussian noise.
- Baselines: corrected ancestral DDPM with 100, 50, or 20 reverse steps.
- Fast samplers: DDIM and DPM-Solver++(2M), with uniform-t, uniform-log-SNR, EDM-rho, and teacher-error-aware timestep schedules.
- Evaluation: Fashion-MNIST-specific Feature-FID, Feature-KID, latency, clipping diagnostics, and fixed latent banks.
- Confirmatory protocol: training seeds 42, 123, and 777; sample seed 20260801; 1,024 generated images per method.

### Diagnostic controls

| ID | Teacher | NFE | Sampler | Purpose |
|---|---:|---:|---|---|
| B100 | T=100 | 100 | ancestral DDPM | full-chain reference |
| B20 | T=20 | 20 | ancestral DDPM | independently trained short-chain reference |
| D0 | T=100 | 100 | DDIM, eta=0 | test determinism without step compression |
| D1 | T=100 | 20 | DDIM, eta=0 | test deterministic 20-step transfer |
| D2 | T=100 | 100 | DDIM, eta=1 | verify the stochastic update against DDPM |

## Results

### Corrected DDPM baseline

These runs use three training seeds and 256 evaluation samples per run.

| Steps | Feature-FID (mean +/- std) | Seconds per image |
|---:|---:|---:|
| 100 | 116.99 +/- 9.40 | 0.0823 |
| 50 | **116.66 +/- 8.46** | 0.0391 |
| 20 | 136.09 +/- 3.24 | **0.0159** |

![Corrected DDPM quality and latency](figures/plot_three_seed_quality_latency.png)

### Formal deterministic-DDIM comparison

Lower Feature-FID is better. Every deterministic comparison was worse for all three paired training seeds.

| Comparison | Stochastic baseline | Deterministic DDIM | Relative degradation |
|---|---:|---:|---:|
| B100 vs D0, NFE=100 | 114.83 +/- 10.04 | 182.28 +/- 20.96 | +58.55% |
| B20 vs D1, NFE=20 | 132.23 +/- 10.11 | 187.83 +/- 19.60 | +41.90% |

![Formal Feature-FID comparison](figures/route_a_fid_comparison.png)

![Paired results across training seeds](figures/route_a_paired_fid.png)

The seed-42 D2 smoke control produced Feature-FID 139.1936, compared with 139.1918 for B100. This near match supports the implementation of the stochastic DDIM update and localizes the observed failure to the deterministic (`eta=0`) teacher-sampler pairing in this setting. It does **not** establish that DDIM fails universally.

![D0, D1, and D2 diagnostic grids](figures/ddim_diagnostic_grid_comparison.png)

The fixed NFE=20 eta sweep is diagnostic rather than confirmatory. Its non-monotonic small-sample curve shows that restoring stochasticity eventually improves this teacher's samples, but it does not identify a universally optimal eta.

![DDIM stochasticity sweep](figures/eta_sweep_n20_seed42.png)

## Metric boundary

Feature-FID and Feature-KID are computed from embeddings produced by a CNN trained on Fashion-MNIST. They are consistent for controlled comparisons inside this project, but they are **not directly comparable** with standard ImageNet Inception FID/KID or with values obtained using different preprocessing, feature extractors, sample counts, or class distributions.

## Repository map

```text
src/
  baseline_optimized.py          residual U-Net, DDPM training and ancestral sampling
  corrected_schedule_suite.py    corrected 20/50/100-step baseline suite
  corrected_schedule_repeats.py  additional training-seed runs
  fashion_feature_metrics.py     feature CNN, Feature-FID/KID and latency
  diffusion_schedule.py          alpha-bar, log-SNR and schedule diagnostics
  fast_sampling.py               DDIM, ancestral and DPM-Solver++(2M) updates
  step_schedulers.py             uniform, EDM and error-aware timestep builders
  teacher_profiling.py           frozen-teacher error profiles
  week2_experiment_suite.py      D0/D1/D2, eta sweep and confirmatory runner
  week2_phase2_analysis.py       paired analysis and decision artifacts
  week2_provenance.py            SHA-256 provenance records
tests/                            baseline, metric, schedule and sampler tests
results/                          compact CSV/JSON results and provenance
figures/                          report-ready diagnostic and confirmatory figures
docs/report.pdf                   submitted final report
```

## Reproduction

Use Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Place the Fashion-MNIST CSV files at:

```text
res/csv/fashion-mnist_train.csv
res/csv/fashion-mnist_test.csv
```

Each CSV must contain the class label in its first column followed by 784 pixel columns. The dataset is not committed to this repository.

Run the unit tests:

```bash
pytest -q
```

Train the corrected seed-42 baselines and feature extractor, then add seeds 123 and 777:

```bash
python -m src.corrected_schedule_suite --epochs 40 --max-samples 4000 --eval-samples 256
python -m src.corrected_schedule_repeats --seeds 123 777 --epochs 40 --max-samples 4000 --eval-samples 256
```

Run the diagnostic sequence:

```bash
python -m src.week2_experiment_suite --phase ddim-diagnostics
python -m src.week2_experiment_suite --phase eta-sweep-smoke
```

Re-run the schedule-search smoke matrix and the formal Route A comparison:

```bash
python -m src.week2_experiment_suite --phase phase2-smoke --seeds 42 123 777
python -m src.week2_experiment_suite --phase route-a-confirmatory --seeds 42 123 777 --n-generated 1024
```

Model checkpoints are intentionally excluded because of repository size. The commands above regenerate them before running the sampling experiments. Exact latency and bitwise outputs can vary with hardware and software versions; the committed result tables and hashes preserve the submitted experiment record.

## License

Code is released under the [MIT License](LICENSE). The report and figures remain project artifacts with their original authorship intact.
