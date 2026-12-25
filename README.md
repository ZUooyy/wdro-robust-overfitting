<div align="center">

# Quantifying and Bounding Robust Overfitting in Data-Driven Wasserstein DRO

**数据驱动 Wasserstein 分布鲁棒优化中鲁棒过拟合的度量与泛化上界**

[English](README.md) | [简体中文](README_CN.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![LaTeX](https://img.shields.io/badge/Paper-XeLaTeX%20PDF-008080.svg)](paper/main.pdf)
[![Reproducibility](https://img.shields.io/badge/CPU%20Runtime-~280s-brightgreen.svg)](src/run_full_experiments.py)

</div>

---

## Overview

Data-driven **Wasserstein Distributionally Robust Optimization (WDRO)** provides finite-sample statistical guarantees against distributional shifts, yet iterative first-order training under noisy or overparameterized regimes frequently suffers from **robust overfitting**: while the empirical worst-case risk steadily decreases, the test worst-case risk and robust classification accuracy rebound sharply after an early-to-mid optimum.

This repository contains the complete **theoretical analysis**, **LaTeX manuscript & PDF**, **validation-free online monitoring algorithms (`ROM-ES`, `ROM-Reg`)**, and **100% CPU-reproducible benchmark suite** for smooth quadratic-cost $W_2$-WDRO.

### Key Highlights

- **Exact Schur-Complement Curvature Amplification (Lemmas 1–2)**  
  Derives the exact Hessian identity for the Moreau-type adversarial surrogate loss $\varphi_\gamma(\theta; z)$:
  $$\nabla^2_{\theta\theta}\varphi_\gamma(\theta; z_0) = \nabla^2_{\theta\theta}\ell(\theta; z_\gamma^*) + \nabla^2_{\theta x}\ell(\theta; z_\gamma^*)\big(\gamma I_d - \nabla^2_{xx}\ell(\theta; z_\gamma^*)\big)^{-1}\nabla^2_{x\theta}\ell(\theta; z_\gamma^*)$$
  showing that the **inner strong-concavity ratio** $\rho_{\mathrm{conc}, t} = L_{xx, t}/\gamma$ simultaneously governs both outer-loop curvature blow-up and inner $K$-step gradient-ascent contraction rate.

- **Trajectory-Dependent High-Probability Generalization Bounds (Theorems 1–2, Corollaries 1–2)**  
  Establishes algorithmic-stability generalization bounds for both Lagrangian and primal radius-constrained $W_2$-WDRO (via 1D dual $\nu$-covering without curse of dimensionality), recovering classic ERM stability bounds as $\gamma \to \infty$ and characterizing the phase transition from $\widetilde{O}(T/n + 1/\sqrt{n})$ to exponential instability across $\eta_t L_{\varphi, t}(\gamma) = 2$.

- **Two-Phase Separation in Overparameterized Noisy Logistic WDRO (Proposition 1)**  
  Provides explicit non-asymptotic high-probability bounds proving that when $(d-1)/n$ exceeds a threshold, the empirical minimizer necessarily crosses the strong-concavity threshold $\|w\|_2 = 2\sqrt{\gamma}$, driving empirical risk exponentially to zero while population risk diverges—strictly proving the existence of a finite optimal early-stopping step $T^*$, as well as explaining quadratic coercivity and post-threshold non-concave bifurcation oscillations.

- **Validation-Free Online Metric & Mitigation Algorithms (`ROM-ES` & `ROM-Reg`)**  
  - Uses vectorized per-sample gradients via `torch.func.vmap(grad(...))` to eliminate the $\sqrt{n}$ scale bias introduced by batch-averaged gradients, maintaining a dimensionally consistent log-domain online bound $\widehat{\mathrm{ROM}}_t$ / $\widetilde{\mathrm{ROM}}_t = \ln(1 + \widehat{\mathrm{ROM}}_t)$.
  - **`ROM-ES`**: Validation-free early stopping minimizing $\widehat{U}_t = \widehat{F}_\gamma(\theta_t; S) + c_0 \widetilde{\mathrm{ROM}}_t$ with a single universal constant $c_0 = 0.20$.
  - **`ROM-Reg`**: Adaptive curvature-barrier regularization that keeps optimization inside the strongly concave non-expansive regime without discarding high-loss tail samples.

---

## Experimental Results

All benchmarks are evaluated across **5 datasets** (2 controlled high-dimensional synthetic tasks + 3 UCI real-world datasets) and **6 methods** (`ERM`, `Std WDRO`, `Static L2-WDRO`, `SR-WDRO (KL)`, `ROM-Reg`, `ROM-ES`, plus `Oracle ES` reference).

### Main Benchmark Summary

| Benchmark | Model | Spearman ($\widetilde{\mathrm{ROM}}, \Delta_{\mathrm{rob}}$) | `ROM-ES` vs. Oracle Risk Gap | `ROM-Reg` Acc Gap Reduction | `ROM-Reg` Risk Overfitting Reduction |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Synth-A** (Logistic, $d=280$) | Linear Logistic | $0.8940 \pm 0.0865$ | $+0.0316$ | **50.5%** | **90.8%** |
| **Synth-B** (High-Leverage Outliers) | 2-Layer Softplus MLP | $0.9999 \pm 0.0001$ | $+0.0761$ | 8.0% | **67.2%** |
| **Real-1** (UCI Breast Cancer) | 2-Layer Softplus MLP | $0.9870 \pm 0.0184$ | $+0.0045$ | 47.4% | **90.8%** |
| **Real-2** (UCI Digits 3 vs. 8) | 2-Layer Softplus MLP | $1.0000 \pm 0.0000$ | $+0.0051$ | **62.9%** | **78.6%** |
| **Real-3** (UCI Digits 4 vs. 9) | 2-Layer Softplus MLP | $1.0000 \pm 0.0000$ | $+0.0011$ | **75.7%** | **64.1%** |
| **Average across 5 benchmarks** | — | **0.9762** | **+0.0237** | **48.9%** | **78.3%** |

- Across all 5 benchmarks, $\widetilde{\mathrm{ROM}}_t$ tracks the true out-of-sample WDRO generalization gap with a mean Spearman rank correlation of **0.976**.
- **`ROM-Reg`** achieves the **lowest final test WDRO risk on every benchmark**, cutting WDRO risk overfitting by **64.1%–90.8%** without the severe tail-risk degradation seen in KL-reweighted `SR-WDRO`.
- **`ROM-ES`** (with fixed $c_0 = 0.20$, zero validation data) closely matches the hindsight Oracle stopping point on all public benchmarks and provides strong complementary protection on low-SNR nonlinear outlier tasks (`Synth-B`).

### Visual Highlights

<p align="center">
  <img src="results/fig1_main_trajectories.png" width="95%" alt="Main WDRO training/test trajectories and ROM tracking" />
  <br />
  <em>Figure 1: Training/test WDRO risk trajectories, online metric tracking, and ROM-ES vs. Oracle early-stopping positions.</em>
</p>

<p align="center">
  <img src="results/fig4_method_comparison.png" width="95%" alt="Method comparison across 5 benchmarks" />
  <br />
  <em>Figure 2: Final robust accuracy (left) and test WDRO risk overfitting increment (right) across 5 benchmarks and 6 methods.</em>
</p>

<details>
<summary><b>Click to view Scaling Law Verification & Phase-Transition Ablation Figures</b></summary>

<p align="center">
  <img src="results/fig2_scaling_laws.png" width="95%" alt="3-axis scaling law verification" />
  <br />
  <em>3-axis log-log scaling verification along sample size n, dual penalty &gamma;, and iteration steps T.</em>
</p>

<p align="center">
  <img src="results/fig3_phase_ablations.png" width="95%" alt="Overparameterization, label noise, and c0 ablations" />
  <br />
  <em>Overparameterization interpolation peak (d/n), label-noise sensitivity (p_flip), and ROM-ES c0 plateau stability.</em>
</p>

</details>

---

## Repository Structure

```text
.
├── README.md                              # English documentation (this file)
├── README_CN.md                           # Chinese documentation (简体中文说明)
├── requirements.txt                       # Python dependencies
├── paper/
│   ├── main.tex                           # Full XeLaTeX manuscript source (anonymized)
│   ├── main.pdf                           # Compiled manuscript PDF
│   └── references.bib                     # BibTeX bibliography (18 references)
├── src/
│   ├── wdro_core.py                       # Core W2-WDRO solvers, exact/vmap ROM, ROM-ES, ROM-Reg
│   ├── run_full_experiments.py            # Complete multi-seed benchmark, scaling & ablation suite
│   └── wdro_stage1_baseline.py            # Stage-1 exploratory baseline script
├── results/
│   ├── fig1_main_trajectories.png         # Training/test trajectories & online ROM tracking
│   ├── fig2_scaling_laws.png              # 3-axis (n, gamma, T) scaling-law verification
│   ├── fig3_phase_ablations.png           # d/n phase transition, noise & c0 ablations
│   ├── fig4_method_comparison.png         # Cross-benchmark method comparison bar charts
│   ├── experiment_tables.md               # Markdown summary tables of all benchmark metrics
│   ├── full_experiments_summary.json      # Raw aggregated JSON results
│   └── stage1_summary.json                # Stage-1 summary JSON
├── 01_开题综述与第一阶段理论框架.md         # Stage-1 literature survey & theoretical framework notes
├── 02_理论证明补全_高概率界与命题2.md       # Complete technical proofs (high-probability bounds & Prop. 1)
└── 鲁棒优化期末论文要求.md                  # Problem background & open-problem taxonomy notes
```

---

## Quick Start & Reproducibility

### 1. Environment Setup

Python 3.10+ is recommended. All experiments run deterministically on CPU with fixed seeds (no GPU required).

```bash
pip install -r requirements.txt
```

### 2. Run the Full Experimental Suite

```bash
python src/run_full_experiments.py
```

- **Runtime**: ~280 seconds on a standard desktop CPU.
- **Outputs**: Automatically regenerates `results/fig1_main_trajectories.png` through `results/fig4_method_comparison.png`, `results/full_experiments_summary.json`, and `results/experiment_tables.md`.

To run the earlier Stage-1 exploratory script:

```bash
python src/wdro_stage1_baseline.py
```

### 3. Compile the Paper (LaTeX)

The manuscript is written for **XeLaTeX** (compatible with both local MiKTeX / TeX Live and Overleaf):

```bash
cd paper
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

The precompiled PDF is also directly available at [`paper/main.pdf`](paper/main.pdf).

---

## Detailed Theoretical Proofs

For readers interested in step-by-step matrix calculus verifications and full non-asymptotic high-probability concentration proofs (including Hoeffding, Davidson–Szarek minimal singular value lower bounds, and Laurent–Massart $\chi^2$ tail bounds for the two-phase separation theorem), please refer to:
- [`01_开题综述与第一阶段理论框架.md`](01_开题综述与第一阶段理论框架.md)
- [`02_理论证明补全_高概率界与命题2.md`](02_理论证明补全_高概率界与命题2.md)
