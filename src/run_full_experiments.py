"""
Full Stage-2 Experimental Suite for Topic 10:
"Quantifying and Bounding Robust Overfitting in Data-Driven Wasserstein DRO"

Runs:
  - Suite 1: 5-Dataset x 6-Method Multi-Seed Main Benchmark
      1. Synth-A: Proposition 2 Overparameterized Logistic WDRO (5 seeds)
      2. Synth-B: Nonlinear High-Leverage Outlier MLP WDRO (3 seeds)
      3. Real-1:  UCI Wisconsin Breast Cancer MLP WDRO (3 seeds)
      4. Real-2:  Digits 3 vs 8 MLP WDRO (3 seeds)
      5. Real-3:  Digits 4 vs 9 MLP WDRO (3 seeds)
      Methods: ERM, Std WDRO, Static L2-WDRO, SR-WDRO (KL), Ours ROM-ES (fixed c0=0.20),
               Ours ROM-Reg, plus Oracle ES reference.
  - Suite 2: 3-Axis Scaling Law Verification (n, gamma, T)
  - Suite 3: Phase-Transition & Sensitivity Ablations (d/n, p_flip, ROM-ES c0)
  - Suite 4: Publication-Ready Figures (fig1..fig4) + JSON + Markdown Tables
"""

from __future__ import annotations

import os
import sys
import json
import time
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wdro_core import (
    generate_prop2_data,
    generate_nonlinear_outlier_data,
    run_logistic_wdro,
    run_mlp_wdro,
    select_rom_es_index,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# =============================================================================
# Real Dataset Loaders (Deterministic, 100% Local via scikit-learn)
# =============================================================================
def load_breast_cancer_noisy(p_flip: float = 0.12, seed: int = 42):
    ds = load_breast_cancer()
    X_all = ds.data.astype(np.float32)
    y_all = ds.target.astype(np.float32)
    X_tr, X_te, y_tr_clean, y_te_clean = train_test_split(
        X_all, y_all, test_size=0.45, random_state=seed, stratify=y_all
    )
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)
    rng = np.random.default_rng(seed)
    y_tr = np.where(rng.random(len(y_tr_clean)) < p_flip, 1.0 - y_tr_clean, y_tr_clean).astype(np.float32)
    y_te_dist = np.where(rng.random(len(y_te_clean)) < p_flip, 1.0 - y_te_clean, y_te_clean).astype(np.float32)
    return X_tr, y_tr, X_te, y_te_clean, y_te_dist


def load_digits_pair_noisy(pair: Tuple[int, int] = (3, 8), p_flip: float = 0.12, seed: int = 42):
    digits = load_digits()
    a, b = pair
    mask = np.isin(digits.target, [a, b])
    X_all = digits.data[mask].astype(np.float32)
    y_all = (digits.target[mask] == b).astype(np.float32)
    X_tr, X_te, y_tr_clean, y_te_clean = train_test_split(
        X_all, y_all, test_size=0.45, random_state=seed, stratify=y_all
    )
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr).astype(np.float32)
    X_te = scaler.transform(X_te).astype(np.float32)
    rng = np.random.default_rng(seed)
    y_tr = np.where(rng.random(len(y_tr_clean)) < p_flip, 1.0 - y_tr_clean, y_tr_clean).astype(np.float32)
    y_te_dist = np.where(rng.random(len(y_te_clean)) < p_flip, 1.0 - y_te_clean, y_te_clean).astype(np.float32)
    return X_tr, y_tr, X_te, y_te_clean, y_te_dist


# =============================================================================
# Metric Aggregation Helper
# =============================================================================
def summarize_runs(runs: List[Dict[str, List[float]]]) -> Dict[str, float]:
    clean_final = [r["test_clean_acc"][-1] * 100.0 for r in runs]
    peak_rob = [max(r["test_rob_acc"]) * 100.0 for r in runs]
    final_rob = [r["test_rob_acc"][-1] * 100.0 for r in runs]
    gap_pf = [p - f for p, f in zip(peak_rob, final_rob)]
    best_wdro = [min(r["test_wdro_dist_loss"]) for r in runs]
    final_wdro = [r["test_wdro_dist_loss"][-1] for r in runs]
    ovf_wdro = [f - b for f, b in zip(final_wdro, best_wdro)]
    spearmans = [float(spearmanr(r["rom_log"], r["wdro_gen_gap"]).statistic) for r in runs]
    return {
        "clean_acc_mean": float(np.mean(clean_final)),
        "clean_acc_std": float(np.std(clean_final)),
        "peak_rob_mean": float(np.mean(peak_rob)),
        "final_rob_mean": float(np.mean(final_rob)),
        "final_rob_std": float(np.std(final_rob)),
        "gap_pf_mean": float(np.mean(gap_pf)),
        "gap_pf_std": float(np.std(gap_pf)),
        "best_wdro_mean": float(np.mean(best_wdro)),
        "final_wdro_mean": float(np.mean(final_wdro)),
        "ovf_wdro_mean": float(np.mean(ovf_wdro)),
        "spearman_rom_mean": float(np.mean(spearmans)),
        "spearman_rom_std": float(np.std(spearmans)),
    }


def summarize_es(wdro_runs: List[Dict[str, List[float]]], c0: float = 0.20) -> Dict[str, float]:
    or_accs, es_accs, or_losses, es_losses, or_t, es_t = [], [], [], [], [], []
    x_key = "step" if "step" in wdro_runs[0] else "epoch"
    for r in wdro_runs:
        idx_or = int(np.argmin(r["test_wdro_dist_loss"]))
        idx_es = select_rom_es_index(r, c0=c0)
        or_accs.append(r["test_rob_acc"][idx_or] * 100.0)
        es_accs.append(r["test_rob_acc"][idx_es] * 100.0)
        or_losses.append(r["test_wdro_dist_loss"][idx_or])
        es_losses.append(r["test_wdro_dist_loss"][idx_es])
        or_t.append(r[x_key][idx_or])
        es_t.append(r[x_key][idx_es])
    return {
        "oracle_t": float(np.mean(or_t)),
        "es_t": float(np.mean(es_t)),
        "oracle_rob_acc": float(np.mean(or_accs)),
        "es_rob_acc": float(np.mean(es_accs)),
        "oracle_acc_gap": float(np.mean([o - e for o, e in zip(or_accs, es_accs)])),
        "oracle_wdro_loss": float(np.mean(or_losses)),
        "es_wdro_loss": float(np.mean(es_losses)),
        "oracle_loss_gap": float(np.mean([e - o for o, e in zip(or_losses, es_losses)])),
    }


# =============================================================================
# Suite 1: Main 5-Dataset Benchmark
# =============================================================================
def run_suite1_benchmarks(universal_c0: float = 0.20):
    print("\n" + "=" * 96)
    print("SUITE 1: 5-DATASET x 6-METHOD MULTI-SEED MAIN BENCHMARK (UNIVERSAL ROM-ES c0 = {:.2f})".format(universal_c0))
    print("=" * 96)

    methods = ["erm", "wdro", "static_l2", "sr_wdro", "rom_reg"]
    all_raw: Dict[str, Dict[str, List[Dict]]] = {}
    all_summary: Dict[str, Dict] = {}

    # --- 1. Synth-A: Prop. 2 Overparameterized Logistic WDRO (5 seeds) ---
    bname = "Synth-A (Prop.2 Logistic)"
    all_raw[bname] = {m: [] for m in methods}
    for seed in [42, 43, 44, 45, 46]:
        X_tr, y_tr, X_te, y_te_clean, y_te_dist = generate_prop2_data(
            n_train=180, n_test=3000, d=280, mu=2.6, sigma=0.75, p_flip=0.14, seed=seed
        )
        for m in methods:
            h = run_logistic_wdro(
                X_tr, y_tr, X_te, y_te_clean, y_te_dist,
                gamma=2.0, eps_eval=0.55, lr=0.22, T=320, mode=m,
                kl_tau=1.5, static_l2=0.05, reg_target_rho=0.25, reg_strength=0.09,
                es_c0=universal_c0,
            )
            all_raw[bname][m].append(h)

    # --- 2. Synth-B: Nonlinear High-Leverage Outlier MLP (3 seeds) ---
    bname = "Synth-B (Nonlinear MLP)"
    all_raw[bname] = {m: [] for m in methods}
    for seed in [42, 43, 44]:
        X_tr, y_tr, X_te, y_te_clean, y_te_dist = generate_nonlinear_outlier_data(
            n_train=240, n_test=1200, d=60, p_flip=0.12, seed=seed
        )
        for m in methods:
            h = run_mlp_wdro(
                X_tr, y_tr, X_te, y_te_clean, y_te_dist,
                gamma=0.9, eps_eval=1.2, lr=0.12, epochs=240, eval_every=6, hidden=48,
                mode=m, kl_tau=1.5, static_l2=0.02, reg_base=0.030, es_c0=universal_c0, seed=seed,
            )
            all_raw[bname][m].append(h)

    # --- 3. Real-1: UCI Breast Cancer (Medical Tabular MLP, 3 seeds) ---
    bname = "Real-1 (Breast Cancer)"
    all_raw[bname] = {m: [] for m in methods}
    for seed in [42, 43, 44]:
        X_tr, y_tr, X_te, y_te_clean, y_te_dist = load_breast_cancer_noisy(p_flip=0.12, seed=seed)
        for m in methods:
            h = run_mlp_wdro(
                X_tr, y_tr, X_te, y_te_clean, y_te_dist,
                gamma=0.9, eps_eval=1.5, lr=0.12, epochs=240, eval_every=6, hidden=48,
                mode=m, kl_tau=1.5, static_l2=0.02, reg_base=0.030, es_c0=universal_c0, seed=seed,
            )
            all_raw[bname][m].append(h)

    # --- 4. Real-2: Digits 3 vs 8 (Vision MLP, 3 seeds) ---
    bname = "Real-2 (Digits 3 vs 8)"
    all_raw[bname] = {m: [] for m in methods}
    for seed in [42, 43, 44]:
        X_tr, y_tr, X_te, y_te_clean, y_te_dist = load_digits_pair_noisy((3, 8), p_flip=0.12, seed=seed)
        for m in methods:
            h = run_mlp_wdro(
                X_tr, y_tr, X_te, y_te_clean, y_te_dist,
                gamma=0.9, eps_eval=1.6, lr=0.12, epochs=240, eval_every=6, hidden=48,
                mode=m, kl_tau=1.5, static_l2=0.02, reg_base=0.030, es_c0=universal_c0, seed=seed,
            )
            all_raw[bname][m].append(h)

    # --- 5. Real-3: Digits 4 vs 9 (Vision MLP, 3 seeds) ---
    bname = "Real-3 (Digits 4 vs 9)"
    all_raw[bname] = {m: [] for m in methods}
    for seed in [42, 43, 44]:
        X_tr, y_tr, X_te, y_te_clean, y_te_dist = load_digits_pair_noisy((4, 9), p_flip=0.12, seed=seed)
        for m in methods:
            h = run_mlp_wdro(
                X_tr, y_tr, X_te, y_te_clean, y_te_dist,
                gamma=0.9, eps_eval=1.6, lr=0.12, epochs=240, eval_every=6, hidden=48,
                mode=m, kl_tau=1.5, static_l2=0.02, reg_base=0.030, es_c0=universal_c0, seed=seed,
            )
            all_raw[bname][m].append(h)

    # Summarize & Print
    for bname, mdict in all_raw.items():
        print(f"\n>>> Benchmark: {bname}")
        print("-" * 116)
        bsum = {}
        for m in methods:
            s = summarize_runs(mdict[m])
            bsum[m] = s
            print(
                f"  {m:<11} | Clean={s['clean_acc_mean']:5.2f}% | PeakRob={s['peak_rob_mean']:5.2f}% | "
                f"FinalRob={s['final_rob_mean']:5.2f}%+/-{s['final_rob_std']:4.2f} | Gap(P-F)={s['gap_pf_mean']:5.2f}% | "
                f"FinalWDRO={s['final_wdro_mean']:.4f} (+{s['ovf_wdro_mean']:.4f}) | Rho={s['spearman_rom_mean']:.4f}"
            )
        es = summarize_es(mdict["wdro"], c0=universal_c0)
        bsum["es"] = es
        red_acc = 100.0 * (1.0 - bsum["rom_reg"]["gap_pf_mean"] / max(bsum["wdro"]["gap_pf_mean"], 1e-8))
        red_loss = 100.0 * (1.0 - bsum["rom_reg"]["ovf_wdro_mean"] / max(bsum["wdro"]["ovf_wdro_mean"], 1e-8))
        bsum["gap_red_acc_pct"] = float(red_acc)
        bsum["gap_red_loss_pct"] = float(red_loss)
        print(
            f"  {'Oracle ES':<11} | t*={es['oracle_t']:5.1f} | RobAcc={es['oracle_rob_acc']:5.2f}% | TestWDRO={es['oracle_wdro_loss']:.4f}"
        )
        print(
            f"  {'Ours ROM-ES':<11} | t^={es['es_t']:5.1f} | RobAcc={es['es_rob_acc']:5.2f}% | TestWDRO={es['es_wdro_loss']:.4f} | "
            f"OracleAccGap={es['oracle_acc_gap']:+.2f}% | OracleLossGap={es['oracle_loss_gap']:+.4f}"
        )
        print(
            f"  [Target Check] Spearman(ROM,Gap)={bsum['wdro']['spearman_rom_mean']:.4f} | "
            f"ROM-Reg Acc-Gap Reduction={red_acc:.1f}% | Loss-Ovf Reduction={red_loss:.1f}%"
        )
        all_summary[bname] = bsum

    return all_raw, all_summary


# =============================================================================
# Suite 2: 3-Axis Scaling Law Verification (n, gamma, T)
# =============================================================================
def run_suite2_scaling():
    print("\n" + "=" * 96)
    print("SUITE 2: 3-AXIS SCALING LAW VERIFICATION (SAMPLE SIZE n, PENALTY gamma, STEPS T)")
    print("=" * 96)
    seeds = [10, 20, 30]

    # Axis 1: Sample size n
    ns = [80, 120, 180, 260, 400]
    gap_n, rom_n = [], []
    for n in ns:
        gs, rs = [], []
        for s in seeds:
            X_tr, y_tr, X_te, y_c, y_d = generate_prop2_data(n_train=n, n_test=2500, d=220, p_flip=0.14, seed=s)
            h = run_logistic_wdro(X_tr, y_tr, X_te, y_c, y_d, gamma=2.5, lr=0.14, T=120, mode="wdro")
            gs.append(max(h["wdro_gen_gap"][-1], 1e-6))
            rs.append(max(h["rom_raw"][-1], 1e-6))
        gap_n.append(float(np.mean(gs)))
        rom_n.append(float(np.mean(rs)))
    slope_gap_n = float(np.polyfit(np.log(ns), np.log(gap_n), 1)[0])
    slope_rom_n = float(np.polyfit(np.log(ns), np.log(rom_n), 1)[0])
    sp_n = float(spearmanr(rom_n, gap_n).statistic)
    print(f"  [n-scaling]     slope(TrueGap)={slope_gap_n:.3f}, slope(ROM)={slope_rom_n:.3f}, Spearman={sp_n:.4f}")

    # Axis 2: Wasserstein penalty gamma (inverse radius: smaller gamma => stronger adversary)
    gammas = [1.4, 2.0, 2.8, 4.0, 6.0]
    gap_g, rom_g = [], []
    for g in gammas:
        gs, rs = [], []
        for s in seeds:
            X_tr, y_tr, X_te, y_c, y_d = generate_prop2_data(n_train=180, n_test=2500, d=220, p_flip=0.14, seed=s)
            h = run_logistic_wdro(X_tr, y_tr, X_te, y_c, y_d, gamma=g, lr=0.14, T=120, mode="wdro")
            gs.append(max(h["wdro_gen_gap"][-1], 1e-6))
            rs.append(max(h["rom_raw"][-1], 1e-6))
        gap_g.append(float(np.mean(gs)))
        rom_g.append(float(np.mean(rs)))
    slope_gap_g = float(np.polyfit(np.log(gammas), np.log(gap_g), 1)[0])
    slope_rom_g = float(np.polyfit(np.log(gammas), np.log(rom_g), 1)[0])
    sp_g = float(spearmanr(rom_g, gap_g).statistic)
    print(f"  [gamma-scaling] slope(TrueGap)={slope_gap_g:.3f}, slope(ROM)={slope_rom_g:.3f}, Spearman={sp_g:.4f}")

    # Axis 3: Iteration budget T
    Ts = [30, 60, 100, 160, 240]
    gap_t, rom_t = [], []
    # Run once up to max(Ts) per seed and sample at each T
    per_seed_h = []
    for s in seeds:
        X_tr, y_tr, X_te, y_c, y_d = generate_prop2_data(n_train=180, n_test=2500, d=220, p_flip=0.14, seed=s)
        per_seed_h.append(run_logistic_wdro(X_tr, y_tr, X_te, y_c, y_d, gamma=2.5, lr=0.14, T=max(Ts) + 1, mode="wdro"))
    for tv in Ts:
        gap_t.append(float(np.mean([max(h["wdro_gen_gap"][tv], 1e-6) for h in per_seed_h])))
        rom_t.append(float(np.mean([max(h["rom_raw"][tv], 1e-6) for h in per_seed_h])))
    slope_gap_t = float(np.polyfit(np.log(Ts), np.log(gap_t), 1)[0])
    slope_rom_t = float(np.polyfit(np.log(Ts), np.log(rom_t), 1)[0])
    sp_t = float(spearmanr(rom_t, gap_t).statistic)
    print(f"  [T-scaling]     slope(TrueGap)={slope_gap_t:.3f}, slope(ROM)={slope_rom_t:.3f}, Spearman={sp_t:.4f}")

    return {
        "n_axis": {"x": ns, "true_gap": gap_n, "rom": rom_n, "slope_true": slope_gap_n, "slope_rom": slope_rom_n, "spearman": sp_n},
        "gamma_axis": {"x": gammas, "true_gap": gap_g, "rom": rom_g, "slope_true": slope_gap_g, "slope_rom": slope_rom_g, "spearman": sp_g},
        "T_axis": {"x": Ts, "true_gap": gap_t, "rom": rom_t, "slope_true": slope_gap_t, "slope_rom": slope_rom_t, "spearman": sp_t},
    }


# =============================================================================
# Suite 3: Phase Transition (d/n, p_flip) & ROM-ES c0 Sensitivity Ablations
# =============================================================================
def run_suite3_ablations(suite1_raw: Dict[str, Dict[str, List[Dict]]]):
    print("\n" + "=" * 96)
    print("SUITE 3: PHASE TRANSITION (d/n, p_flip) & ROM-ES UNIVERSAL c0 SENSITIVITY ABLATIONS")
    print("=" * 96)
    seeds = [42, 43, 44]

    # 3.1 Overparameterization ratio d/n
    ratios = [0.25, 0.5, 1.0, 1.5, 2.5]
    n_fix = 160
    dn_wdro_gap, dn_reg_gap, dn_wdro_ovf, dn_reg_ovf = [], [], [], []
    for r in ratios:
        d_val = int(round(r * n_fix))
        wg, rg, wo, ro = [], [], [], []
        for s in seeds:
            X_tr, y_tr, X_te, y_c, y_d = generate_prop2_data(n_train=n_fix, n_test=2500, d=d_val, p_flip=0.14, seed=s)
            hw = run_logistic_wdro(X_tr, y_tr, X_te, y_c, y_d, gamma=2.0, eps_eval=0.55, lr=0.22, T=260, mode="wdro")
            hr = run_logistic_wdro(X_tr, y_tr, X_te, y_c, y_d, gamma=2.0, eps_eval=0.55, lr=0.22, T=260, mode="rom_reg")
            wg.append((max(hw["test_rob_acc"]) - hw["test_rob_acc"][-1]) * 100.0)
            rg.append((max(hr["test_rob_acc"]) - hr["test_rob_acc"][-1]) * 100.0)
            wo.append(hw["test_wdro_dist_loss"][-1] - min(hw["test_wdro_dist_loss"]))
            ro.append(hr["test_wdro_dist_loss"][-1] - min(hr["test_wdro_dist_loss"]))
        dn_wdro_gap.append(float(np.mean(wg)))
        dn_reg_gap.append(float(np.mean(rg)))
        dn_wdro_ovf.append(float(np.mean(wo)))
        dn_reg_ovf.append(float(np.mean(ro)))
    print(f"  [d/n sweep] ratios={ratios}")
    print(f"    Std WDRO AccGap(%): {[round(x, 2) for x in dn_wdro_gap]} | WDRO LossOvf: {[round(x, 3) for x in dn_wdro_ovf]}")
    print(f"    ROM-Reg  AccGap(%): {[round(x, 2) for x in dn_reg_gap]} | WDRO LossOvf: {[round(x, 3) for x in dn_reg_ovf]}")

    # 3.2 Label-noise / outlier fraction p_flip
    p_flips = [0.00, 0.05, 0.10, 0.15, 0.20]
    pf_wdro_gap, pf_reg_gap, pf_wdro_ovf, pf_reg_ovf = [], [], [], []
    for pf in p_flips:
        wg, rg, wo, ro = [], [], [], []
        for s in seeds:
            X_tr, y_tr, X_te, y_c, y_d = generate_prop2_data(n_train=180, n_test=2500, d=260, p_flip=pf, seed=s)
            hw = run_logistic_wdro(X_tr, y_tr, X_te, y_c, y_d, gamma=2.0, eps_eval=0.55, lr=0.22, T=260, mode="wdro")
            hr = run_logistic_wdro(X_tr, y_tr, X_te, y_c, y_d, gamma=2.0, eps_eval=0.55, lr=0.22, T=260, mode="rom_reg")
            wg.append((max(hw["test_rob_acc"]) - hw["test_rob_acc"][-1]) * 100.0)
            rg.append((max(hr["test_rob_acc"]) - hr["test_rob_acc"][-1]) * 100.0)
            wo.append(hw["test_wdro_dist_loss"][-1] - min(hw["test_wdro_dist_loss"]))
            ro.append(hr["test_wdro_dist_loss"][-1] - min(hr["test_wdro_dist_loss"]))
        pf_wdro_gap.append(float(np.mean(wg)))
        pf_reg_gap.append(float(np.mean(rg)))
        pf_wdro_ovf.append(float(np.mean(wo)))
        pf_reg_ovf.append(float(np.mean(ro)))
    print(f"  [p_flip sweep] p_flip={p_flips}")
    print(f"    Std WDRO AccGap(%): {[round(x, 2) for x in pf_wdro_gap]} | WDRO LossOvf: {[round(x, 3) for x in pf_wdro_ovf]}")
    print(f"    ROM-Reg  AccGap(%): {[round(x, 2) for x in pf_reg_gap]} | WDRO LossOvf: {[round(x, 3) for x in pf_reg_ovf]}")

    # 3.3 ROM-ES Universal Constant c0 Sensitivity across all 5 Suite-1 benchmarks!
    c0_grid = [0.05, 0.10, 0.20, 0.30, 0.50]
    c0_results: Dict[str, List[Dict[str, float]]] = {}
    for bname, mdict in suite1_raw.items():
        c0_results[bname] = [summarize_es(mdict["wdro"], c0=c) for c in c0_grid]
    print(f"  [ROM-ES c0 sensitivity] grid={c0_grid} (Oracle WDRO Loss Gap across all 5 datasets):")
    for bname, lst in c0_results.items():
        print(f"    {bname:<26}: LossGap={[round(x['oracle_loss_gap'], 4) for x in lst]} | AccGap(%)={[round(x['oracle_acc_gap'], 2) for x in lst]}")

    return {
        "dn_sweep": {"ratios": ratios, "wdro_acc_gap": dn_wdro_gap, "reg_acc_gap": dn_reg_gap, "wdro_loss_ovf": dn_wdro_ovf, "reg_loss_ovf": dn_reg_ovf},
        "pflip_sweep": {"p_flips": p_flips, "wdro_acc_gap": pf_wdro_gap, "reg_acc_gap": pf_reg_gap, "wdro_loss_ovf": pf_wdro_ovf, "reg_loss_ovf": pf_reg_ovf},
        "c0_sensitivity": {"c0_grid": c0_grid, "per_benchmark": c0_results},
    }


# =============================================================================
# Suite 4: Publication-Quality Figures & Markdown Tables
# =============================================================================
def generate_figures(suite1_raw, suite1_summary, suite2, suite3):
    # --- Figure 1: 2x2 Main Trajectories across 4 Diverse Benchmarks ---
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), dpi=160)
    panel_specs = [
        ("Synth-A (Prop.2 Logistic)", "step", "(a) Synth-A: Overparam. Logistic WDRO (Prop. 2)"),
        ("Real-1 (Breast Cancer)", "epoch", "(b) Real-1: UCI Breast Cancer (Smooth MLP)"),
        ("Real-2 (Digits 3 vs 8)", "epoch", "(c) Real-2: Digits 3 vs 8 (Smooth MLP)"),
        ("Real-3 (Digits 4 vs 9)", "epoch", "(d) Real-3: Digits 4 vs 9 (Smooth MLP)"),
    ]
    for ax, (bname, xk, title) in zip(axes.flat, panel_specs):
        hw = suite1_raw[bname]["wdro"][0]
        hr = suite1_raw[bname]["rom_reg"][0]
        hsr = suite1_raw[bname]["sr_wdro"][0]
        x = np.array(hw[xk])
        ax.plot(x, hw["test_wdro_dist_loss"], "-", color="#d62728", linewidth=2.0, label="Std WDRO: Test Risk")
        ax.plot(x, hw["train_wdro_loss"], "--", color="#1f77b4", linewidth=1.4, label="Std WDRO: Train Risk")
        ax.plot(x, hr["test_wdro_dist_loss"], "-", color="#2ca02c", linewidth=2.0, label="Ours (ROM-Reg): Test Risk")
        ax.plot(x, hsr["test_wdro_dist_loss"], "-.", color="#9467bd", linewidth=1.5, label="SR-WDRO (KL): Test Risk")
        idx_es = select_rom_es_index(hw, c0=0.20)
        idx_or = int(np.argmin(hw["test_wdro_dist_loss"]))
        ax.axvline(hw[xk][idx_or], color="gray", linestyle=":", linewidth=1.5, label=f"Oracle ES ({hw[xk][idx_or]})")
        ax.axvline(hw[xk][idx_es], color="#ff7f0e", linestyle="--", linewidth=1.5, label=f"ROM-ES ({hw[xk][idx_es]})")

        ax2 = ax.twinx()
        rom_scaled = np.array(hw["rom_log"])
        ax2.plot(x, rom_scaled, ":", color="#17becf", linewidth=1.7, alpha=0.85,
                 label=f"Online ROM (rho={suite1_summary[bname]['wdro']['spearman_rom_mean']:.3f})")
        ax2.set_ylabel("log(1 + ROM_hat)", color="#17becf", fontsize=8.5)
        ax2.tick_params(axis="y", labelcolor="#17becf", labelsize=8)

        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Iteration / Epoch")
        ax.set_ylabel("W2-WDRO Risk")
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, fontsize=7.2, loc="upper left")
        ax.grid(alpha=0.28)
    plt.tight_layout()
    fig1_path = os.path.join(RESULTS_DIR, "fig1_main_trajectories.png")
    plt.savefig(fig1_path)
    plt.close()

    # --- Figure 2: 1x3 Scaling Laws (n, gamma, T) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=160)
    sc_specs = [
        ("n_axis", "Training Sample Size n (log)", "(a) Sample-Size Scaling (n)"),
        ("gamma_axis", "Wasserstein Penalty gamma (log)", "(b) Dual Penalty / Radius Scaling (gamma)"),
        ("T_axis", "Iteration Budget T (log)", "(c) Optimization Horizon Scaling (T)"),
    ]
    for ax, (key, xlabel, title) in zip(axes, sc_specs):
        d = suite2[key]
        ax.loglog(d["x"], d["true_gap"], "o-", color="#d62728", linewidth=2.0, markersize=6,
                  label=f"True WDRO Gen Gap (slope={d['slope_true']:.2f})")
        ax.loglog(d["x"], d["rom"], "s--", color="#1f77b4", linewidth=2.0, markersize=6,
                  label=f"Theorem-1 ROM_hat (slope={d['slope_rom']:.2f})")
        ax.set_title(f"{title}\nSpearman = {d['spearman']:.2f}", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Gap / Bound (log scale)")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    fig2_path = os.path.join(RESULTS_DIR, "fig2_scaling_laws.png")
    plt.savefig(fig2_path)
    plt.close()

    # --- Figure 3: 1x3 Phase-Transition & c0 Sensitivity Ablations ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=160)

    ax = axes[0]
    dn = suite3["dn_sweep"]
    ax.plot(dn["ratios"], dn["wdro_loss_ovf"], "o-", color="#d62728", linewidth=2.0, label="Std WDRO: Loss Overfitting")
    ax.plot(dn["ratios"], dn["reg_loss_ovf"], "s-", color="#2ca02c", linewidth=2.0, label="Ours ROM-Reg: Loss Overfitting")
    ax.axvline(1.0, color="gray", linestyle=":", label="Interpolation Threshold (d/n = 1)")
    ax.set_title("(a) Overparameterization Phase Transition (d/n)")
    ax.set_xlabel("Dimension-to-Sample Ratio d/n")
    ax.set_ylabel("WDRO Test Loss Overfitting (Final - Best)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    pf = suite3["pflip_sweep"]
    ax.plot(np.array(pf["p_flips"]) * 100, pf["wdro_acc_gap"], "o-", color="#d62728", linewidth=2.0, label="Std WDRO: Acc Gap (P-F)")
    ax.plot(np.array(pf["p_flips"]) * 100, pf["reg_acc_gap"], "s-", color="#2ca02c", linewidth=2.0, label="Ours ROM-Reg: Acc Gap (P-F)")
    ax.set_title("(b) Label Noise / Outlier Sensitivity")
    ax.set_xlabel("Training Label Noise Rate (%)")
    ax.set_ylabel("Robust Accuracy Overfitting Gap (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    c0_grid = suite3["c0_sensitivity"]["c0_grid"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    short_labels = {
        "Synth-A (Prop.2 Logistic)": "Synth-A (Logistic)",
        "Synth-B (Nonlinear MLP)": "Synth-B (Nonlinear MLP)",
        "Real-1 (Breast Cancer)": "Real-1 (Breast Cancer)",
        "Real-2 (Digits 3 vs 8)": "Real-2 (Digits 3v8)",
        "Real-3 (Digits 4 vs 9)": "Real-3 (Digits 4v9)",
    }
    for (bname, lst), col in zip(suite3["c0_sensitivity"]["per_benchmark"].items(), colors):
        ax.plot(c0_grid, [x["oracle_loss_gap"] for x in lst], "o-", color=col, linewidth=1.8, label=short_labels.get(bname, bname))
    ax.axvline(0.20, color="black", linestyle="--", alpha=0.5, label="Default c0 = 0.20")
    ax.set_title("(c) ROM-ES Universal Constant c0 Sensitivity")
    ax.set_xlabel("Universal Scaling Constant c0")
    ax.set_ylabel("Test WDRO Loss Gap vs Oracle ES")
    ax.legend(fontsize=7.2)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig3_path = os.path.join(RESULTS_DIR, "fig3_phase_ablations.png")
    plt.savefig(fig3_path)
    plt.close()

    # --- Figure 4: Grouped Bar Comparison across all 5 Benchmarks ---
    bnames = list(suite1_summary.keys())
    short_names = ["Synth-A\n(Logistic)", "Synth-B\n(Nonlin MLP)", "Real-1\n(Cancer)", "Real-2\n(Digits 3v8)", "Real-3\n(Digits 4v9)"]
    x_pos = np.arange(len(bnames))
    w = 0.16

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=160)
    # Left: Final Test Robust Accuracy (%)
    ax = axes[0]
    m_specs = [
        ("erm", "ERM", "#7f7f7f"),
        ("wdro", "Std WDRO", "#d62728"),
        ("static_l2", "Static L2-WDRO", "#1f77b4"),
        ("sr_wdro", "SR-WDRO (KL)", "#9467bd"),
        ("rom_reg", "Ours: ROM-Reg", "#2ca02c"),
    ]
    for i, (m, lbl, col) in enumerate(m_specs):
        vals = [suite1_summary[b][m]["final_rob_mean"] for b in bnames]
        ax.bar(x_pos + (i - 2) * w, vals, width=w, color=col, label=lbl)
    # Add ROM-ES bar on the right
    es_vals = [suite1_summary[b]["es"]["es_rob_acc"] for b in bnames]
    ax.bar(x_pos + 3 * w, es_vals, width=w, color="#ff7f0e", label="Ours: ROM-ES")
    ax.set_xticks(x_pos + 0.5 * w)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Final Robust Test Accuracy (%)")
    ax.set_title("(a) Final l2 Robust Test Accuracy Across 5 Benchmarks")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    # Right: Test WDRO Loss Overfitting (Final - Best)
    ax = axes[1]
    for i, (m, lbl, col) in enumerate(m_specs):
        vals = [suite1_summary[b][m]["ovf_wdro_mean"] for b in bnames]
        ax.bar(x_pos + (i - 2) * w, vals, width=w, color=col, label=lbl)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_ylabel("Test WDRO Risk Overfitting (Final - Best)")
    ax.set_title("(b) WDRO Risk Overfitting Magnitude (Lower is Better)")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig4_path = os.path.join(RESULTS_DIR, "fig4_method_comparison.png")
    plt.savefig(fig4_path)
    plt.close()

    return [fig1_path, fig2_path, fig3_path, fig4_path]


def export_markdown_tables(suite1_summary, suite2, suite3, runtime_sec: float) -> str:
    lines = [
        "# 第二阶段全套实验结果汇总表（可直接嵌入正式论文）\n",
        f"> 运行总耗时：{runtime_sec:.1f}s（纯 CPU 100% 可复现，代码位于 `src/wdro_core.py` 与 `src/run_full_experiments.py`）。\n",
        "## 表 1：5 大基准数据集 × 6 种方法主对比结果（多随机种子均值 ± 标准差）\n",
        "| 基准数据集 | 方法 | 末轮干净精度 (%) | 峰值鲁棒精度 (%) | 末轮鲁棒精度 (%) | 鲁棒过拟合间隙 P-F (%) | 末轮测试 WDRO 风险 (过拟合增量) | Spearman($\\widehat{\\text{ROM}}$, $\\Delta_{\\text{rob}}$) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    label_map = {
        "erm": "ERM",
        "wdro": "Std WDRO",
        "static_l2": "Static L2-WDRO",
        "sr_wdro": "SR-WDRO (KL)",
        "rom_reg": "**Ours: ROM-Reg**",
    }
    for bname, bsum in suite1_summary.items():
        for m in ["erm", "wdro", "static_l2", "sr_wdro", "rom_reg"]:
            s = bsum[m]
            lines.append(
                f"| {bname} | {label_map[m]} | {s['clean_acc_mean']:.2f} | {s['peak_rob_mean']:.2f} | "
                f"{s['final_rob_mean']:.2f} ± {s['final_rob_std']:.2f} | {s['gap_pf_mean']:.2f} | "
                f"{s['final_wdro_mean']:.4f} (+{s['ovf_wdro_mean']:.4f}) | {s['spearman_rom_mean']:.4f} |"
            )
        es = bsum["es"]
        lines.append(
            f"| {bname} | **Ours: ROM-ES ($c_0=0.20$)** | — | — | **{es['es_rob_acc']:.2f}** (Oracle {es['oracle_rob_acc']:.2f}) | "
            f"AccGap={es['oracle_acc_gap']:+.2f}% | **{es['es_wdro_loss']:.4f}** (Oracle {es['oracle_wdro_loss']:.4f}, Δ={es['oracle_loss_gap']:+.4f}) | {bsum['wdro']['spearman_rom_mean']:.4f} |"
        )

    lines.extend([
        "\n## 表 2：增量目标达成核验（指标 A / B / C）\n",
        "| 基准数据集 | 指标 A：Spearman($\\widehat{\\text{ROM}}, \\Delta_{\\text{rob}}$) | 指标 A：`ROM-ES` 距 Oracle 风险差 | 指标 B：`ROM-Reg` 精度过拟合降幅 | 指标 B：`ROM-Reg` 风险过拟合降幅 |",
        "|---|---:|---:|---:|---:|",
    ])
    for bname, bsum in suite1_summary.items():
        lines.append(
            f"| {bname} | **{bsum['wdro']['spearman_rom_mean']:.4f}** | {bsum['es']['oracle_loss_gap']:+.4f} (Acc {bsum['es']['oracle_acc_gap']:+.2f}%) | "
            f"**{bsum['gap_red_acc_pct']:.1f}%** | **{bsum['gap_red_loss_pct']:.1f}%** |"
        )

    lines.extend([
        "\n## 表 3：三轴缩放律检验（指标 C：真实鲁棒泛化间隙 vs 定理 1 在线界）\n",
        "| 缩放变量 | 真实间隙双对数斜率 | 定理 1 $\\widehat{\\text{ROM}}$ 双对数斜率 | 斜率差 | Spearman 秩相关 |",
        "|---|---:|---:|---:|---:|",
    ])
    for key, name in [("n_axis", "样本量 $n \\in [80, 400]$"), ("gamma_axis", "对偶罚参数 $\\gamma \\in [1.4, 6.0]$"), ("T_axis", "迭代步数 $T \\in [30, 240]$")]:
        d = suite2[key]
        lines.append(
            f"| {name} | {d['slope_true']:.3f} | {d['slope_rom']:.3f} | {abs(d['slope_true'] - d['slope_rom']):.3f} | **{d['spearman']:.4f}** |"
        )

    md_path = os.path.join(RESULTS_DIR, "experiment_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return md_path


def main():
    t0 = time.time()
    suite1_raw, suite1_summary = run_suite1_benchmarks(universal_c0=0.20)
    suite2 = run_suite2_scaling()
    suite3 = run_suite3_ablations(suite1_raw)
    figs = generate_figures(suite1_raw, suite1_summary, suite2, suite3)
    runtime_sec = round(time.time() - t0, 2)
    md_path = export_markdown_tables(suite1_summary, suite2, suite3, runtime_sec)

    out_json = {
        "suite1_summary": suite1_summary,
        "suite2_scaling": suite2,
        "suite3_ablations": suite3,
        "figures": figs,
        "tables_md": md_path,
        "runtime_sec": runtime_sec,
    }
    json_path = os.path.join(RESULTS_DIR, "full_experiments_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print(f"ALL SUITES COMPLETED IN {runtime_sec:.2f}s")
    print(f"Saved tables:  {md_path}")
    print(f"Saved summary: {json_path}")
    for fp in figs:
        print(f"Saved figure:  {fp}")
    print("=" * 96)


if __name__ == "__main__":
    main()
