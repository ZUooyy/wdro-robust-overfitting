<div align="center">

# 数据驱动 Wasserstein 分布鲁棒优化中鲁棒过拟合的度量与泛化上界

**Quantifying and Bounding Robust Overfitting in Data-Driven Wasserstein DRO**

[English](README.md) | [简体中文](README_CN.md)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![LaTeX](https://img.shields.io/badge/Paper-XeLaTeX%20PDF-008080.svg)](paper/main.pdf)
[![Reproducibility](https://img.shields.io/badge/CPU%20耗时-~280s-brightgreen.svg)](src/run_full_experiments.py)

</div>

---

## 项目简介

数据驱动 **Wasserstein 分布鲁棒优化（WDRO）** 通过在经验分布周围构造 Wasserstein 模糊集来抵御样本外分布偏移，但在过参数化或含噪有限样本下，一阶迭代训练常出现显著的**鲁棒过拟合（Robust Overfitting）**：训练集最坏情况风险持续下降，测试集最坏情况风险与鲁棒分类精度却在早中期触底后快速反弹。

本仓库完整包含针对连续特征空间光滑二次代价 $W_2$-WDRO 的**理论推导与证明笔记**、**完整论文 LaTeX 源码与编译 PDF**、**无验证集在线过拟合度量与缓解算法（`ROM-ES`、`ROM-Reg`）**，以及**纯 CPU 可 100% 复现的多基准实验代码与结果**。

### 核心贡献

- **精确 Schur 补曲率放大恒等式与内层近似误差（引理 1–2）**  
  导出 Moreau 型对抗代理损失 $\varphi_\gamma(\theta; z)$ 的精确二阶 Hessian 恒等式：
  $$\nabla^2_{\theta\theta}\varphi_\gamma(\theta; z_0) = \nabla^2_{\theta\theta}\ell(\theta; z_\gamma^*) + \nabla^2_{\theta x}\ell(\theta; z_\gamma^*)\big(\gamma I_d - \nabla^2_{xx}\ell(\theta; z_\gamma^*)\big)^{-1}\nabla^2_{x\theta}\ell(\theta; z_\gamma^*)$$
  阐明参数范数膨胀如何推高**内层强凹临界比** $\rho_{\mathrm{conc}, t} = L_{xx, t}/\gamma \to 1^-$，从而同步引发外层曲率奇异放大与内层 $K$ 步梯度上升收敛退化。

- **路径依赖的期望与高概率鲁棒泛化上界（定理 1–2、推论 1–2）**  
  基于算法稳定性、McDiarmid 集中不等式与高阶指数矩技术，建立拉格朗日型及原始半径约束型 $W_2$-WDRO（经一维对偶 $\nu$-网覆盖，无维度灾难）的路径依赖高概率泛化上界；在 $\gamma \to \infty$ 时精确退化为经典 ERM 稳定性界，并在 $\eta_t L_{\varphi, t}(\gamma) = 2$ 两侧刻画由 $\widetilde{O}(T/n + 1/\sqrt{n})$ 向指数失稳区的相变跃迁。

- **过参数化含噪 Logistic WDRO 的双阶段分离定理（命题 1）**  
  给出显式非渐近高概率界，证明当过参数化比 $(d-1)/n$ 超过阈值时，经验极小解必然越过强凹临界半径 $\|w\|_2 = 2\sqrt{\gamma}$，导致经验风险指数趋近于零而总体风险反向发散，严格确立有限临界早停步数 $T^*$ 的存在性，并揭示了 $W_2$-WDRO 的二次矫顽下界与内层非凹分岔锯齿震荡机理。

- **无验证集在线度量 $\widehat{\mathrm{ROM}}_t$ 与两种干预算法（`ROM-ES`、`ROM-Reg`）**  
  - 指出批平均梯度对逐样本稳定性界造成的 $\sqrt{n}$ 倍量纲低估问题，通过 `torch.func.vmap(grad(...))` 精确计算逐样本均方根梯度范数，并在对数域通过 Log-Sum-Exp 递推维护与经验风险严格同量纲的在线度量 $\widehat{\mathrm{ROM}}_t$ 与 $\widetilde{\mathrm{ROM}}_t = \ln(1 + \widehat{\mathrm{ROM}}_t)$。
  - **`ROM-ES`**：基于广义结构风险代理 $\widehat{U}_t = \widehat{F}_\gamma(\theta_t; S) + c_0 \widetilde{\mathrm{ROM}}_t$ 的无验证集早停算法，全部 5 组异构基准统一使用单一固定常数 $c_0 = 0.20$。
  - **`ROM-Reg`**：基于内层强凹裕度的自适应曲率屏障正则化，在不丢弃高损失尾部样本的前提下将优化轨迹锚定在强凹安全区内。

---

## 核心实验结果

实验覆盖 **5 组基准数据集**（2 组高维合成基准 + 3 组 UCI 公开真实数据集）与 **6 种对比方法**（`ERM`、`Std WDRO`、`Static L2-WDRO`、`SR-WDRO (KL)`、`ROM-Reg`、`ROM-ES`，辅以事后最优早停 `Oracle ES` 上限）。

### 主基准汇总对比

| 基准数据集 | 模型架构 | Spearman ($\widetilde{\mathrm{ROM}}, \Delta_{\mathrm{rob}}$) | `ROM-ES` 距 Oracle 风险差 | `ROM-Reg` 精度间隙降幅 | `ROM-Reg` 风险过拟合降幅 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Synth-A**（高维含噪 Logistic, $d=280$） | 线性 Logistic | $0.8940 \pm 0.0865$ | $+0.0316$ | **50.5%** | **90.8%** |
| **Synth-B**（高杠杆离群非线性边界） | 两层 Softplus MLP | $0.9999 \pm 0.0001$ | $+0.0761$ | 8.0% | **67.2%** |
| **Real-1**（UCI Breast Cancer） | 两层 Softplus MLP | $0.9870 \pm 0.0184$ | $+0.0045$ | 47.4% | **90.8%** |
| **Real-2**（UCI Digits 3 vs. 8） | 两层 Softplus MLP | $1.0000 \pm 0.0000$ | $+0.0051$ | **62.9%** | **78.6%** |
| **Real-3**（UCI Digits 4 vs. 9） | 两层 Softplus MLP | $1.0000 \pm 0.0000$ | $+0.0011$ | **75.7%** | **64.1%** |
| **5 组基准均值** | — | **0.9762** | **+0.0237** | **48.9%** | **78.3%** |

- 仅依赖训练集计算的 $\widetilde{\mathrm{ROM}}_t$ 与真实测试泛化间隙的 Spearman 秩相关均值为 **0.976**。
- **`ROM-Reg`** 在全部 5 组基准上一致取得最低末轮测试 WDRO 风险，将风险过拟合增量压低 **64.1% 至 90.8%**，同时避免了 KL 重加权方法（`SR-WDRO`）因丢弃尾部样本导致的测试 WDRO 风险恶化。
- **`ROM-ES`** 在固定全局常数 $c_0 = 0.20$、零验证集的条件下紧贴事后 Oracle 谷底，并在极低信噪比非线性离群任务（`Synth-B`）上与 `ROM-Reg` 形成显著互补。

### 关键实验可视化

<p align="center">
  <img src="results/fig1_main_trajectories.png" width="95%" alt="主基准训练/测试轨迹与在线度量追踪" />
  <br />
  <em>图 1：代表性基准上的 WDRO 训练/测试风险轨迹、在线度量追踪曲线与 ROM-ES / Oracle 早停位置对比。</em>
</p>

<p align="center">
  <img src="results/fig4_method_comparison.png" width="95%" alt="跨基准方法综合性能对比" />
  <br />
  <em>图 2：5 组基准数据集与 6 种方法的末轮鲁棒测试精度（左）与测试 WDRO 风险过拟合增量（右）对比。</em>
</p>

<details>
<summary><b>点击展开：三轴缩放律检验与相变/噪声/超参数消融实验图</b></summary>

<p align="center">
  <img src="results/fig2_scaling_laws.png" width="95%" alt="三轴缩放律双对数检验" />
  <br />
  <em>样本量 n、对偶罚参数 &gamma; 与迭代步数 T 三轴双对数缩放律检验。</em>
</p>

<p align="center">
  <img src="results/fig3_phase_ablations.png" width="95%" alt="过参数化相变与敏感度消融" />
  <br />
  <em>过参数化比 d/n 插值相变峰、标签噪声率敏感度与 ROM-ES 通用常数 c0 平台稳定性消融。</em>
</p>

</details>

---

## 仓库目录结构

```text
.
├── README.md                              # 英文版说明文档
├── README_CN.md                           # 中文版说明文档（本文件）
├── requirements.txt                       # Python 依赖清单
├── paper/
│   ├── main.tex                           # 论文完整 XeLaTeX 源码（已脱敏）
│   ├── main.pdf                           # 编译生成的论文 PDF
│   └── references.bib                     # BibTeX 参考文献库（18 篇）
├── src/
│   ├── wdro_core.py                       # W2-WDRO 核心求解器、vmap 逐样本度量、ROM-ES 与 ROM-Reg
│   ├── run_full_experiments.py            # 全套多随机种子主基准、三轴缩放与消融实验脚本
│   └── wdro_stage1_baseline.py            # 第一阶段探索性基线实验脚本
├── results/
│   ├── fig1_main_trajectories.png         # 主基准风险轨迹与在线度量追踪图
│   ├── fig2_scaling_laws.png              # 三轴（n, gamma, T）缩放律检验图
│   ├── fig3_phase_ablations.png           # d/n 相变、标签噪声与 c0 敏感度消融图
│   ├── fig4_method_comparison.png         # 跨基准方法性能柱状对比图
│   ├── experiment_tables.md               # 实验结果汇总 Markdown 表格
│   ├── full_experiments_summary.json      # 全套实验原始 JSON 汇总数据
│   └── stage1_summary.json                # 第一阶段实验 JSON 汇总
├── 01_开题综述与第一阶段理论框架.md         # 开题文献综述与第一阶段理论框架笔记
├── 02_理论证明补全_高概率界与命题2.md       # 完整技术证明补充（高概率稳定性界与命题 1 证明）
└── 鲁棒优化期末论文要求.md                  # 开放问题分类与研究定位说明
```

---

## 快速开始与实验复现

### 1. 环境配置

推荐使用 Python 3.10+，全部实验固定随机种子并在纯 CPU 环境下 100% 可复现（无需 GPU）：

```bash
pip install -r requirements.txt
```

### 2. 运行全套数值实验

```bash
python src/run_full_experiments.py
```

- **总耗时**：普通桌面 CPU 约 280 秒。
- **产出**：自动重新生成 `results/fig1_main_trajectories.png` 至 `results/fig4_method_comparison.png`、`results/full_experiments_summary.json` 与 `results/experiment_tables.md`。

如需运行第一阶段探索性基线脚本：

```bash
python src/wdro_stage1_baseline.py
```

### 3. 编译论文 PDF（XeLaTeX）

论文源码兼容本地 MiKTeX / TeX Live 与 Overleaf（编译器请选择 **XeLaTeX**）：

```bash
cd paper
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
```

已编译好的公开脱敏版论文可直接查阅 [`paper/main.pdf`](paper/main.pdf)。

---

## 详细理论证明文档

如需查阅两类模型光滑常数的完整矩阵微分推导、内层梯度上升线性收敛证明，以及命题 1 双阶段分离定理的完整非渐近高概率证明（含 Hoeffding、Davidson–Szarek 随机矩阵极小奇异值下界及 Laurent–Massart 卡方上尾界），请参阅：
- [`01_开题综述与第一阶段理论框架.md`](01_开题综述与第一阶段理论框架.md)
- [`02_理论证明补全_高概率界与命题2.md`](02_理论证明补全_高概率界与命题2.md)
