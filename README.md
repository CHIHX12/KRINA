# KRINA

**Separating Physics Sampling from On-Manifold 3D Spatial Consensus Enables Millisecond Sub-Angstrom Docking and Virtual Screening**

<p align="center">
  <img src="assets/Fig1_KRINA_Overview.png" width="96%" alt="KRINA Architecture Overview"/>
</p>

## Overview

**KRINA** is a modular three-layer structure-based drug discovery framework built on a strict **separation of concerns** between hardware-accelerated physics and on-manifold geometric deep learning:

1. **KRINA-Dock (`bin/krina-engine*`)**: Hardware-refactored OpenCL GPU physics docking engine (derived from AutoDock-Vina-GPU 2.1 / Vina 1.2.5) cutting per-thread private memory by **58.2%** and peak GPU VRAM nearly fivefold (**2.59 GB -> 0.53 GB** on an NVIDIA RTX 4090), scaling from **263.1 ms/ligand** (`accurate`) down to **8.3 ms/ligand** (**10.4 million ligands/day**, `turbo`) with **0.00047 kcal/mol** numerical parity to AutoDock Vina 1.2.5.
2. **KRINA-Phys (`interaction_pattern/`)**: GPU-vectorized exact per-residue six-term physical interaction engine (van der Waals, screened electrostatics, directional 12-10 hydrogen bonds, 71-element metal coordination, pi-stacking/pi-cation, and ionic salt bridges; energy conservation residual `< 10^-6 kcal/mol`) and zero-training ligand-efficiency virtual screener.
3. **KRINA-Select (`krina/`)**: Strictly on-manifold SE(3)-invariant 3D atomic-pair geometric encoder (**KRINA-Geo3D**) coupled with parameter-free **3D Minimum-Bayes-Risk (MBR) spatial kernel consensus** ($\sigma = 1.5\text{ \AA}$), Bondi van der Waals steric filtering (**PB-Gate**), and prospective three-tier confidence calibration (**HIGH / MEDIUM / LOW**).

---

## Key Verified Benchmarks

| Benchmark | Sample Size | Baseline | KRINA Result | Key Advantage |
|---|---:|---|---|---|
| **GPU Speed & VRAM** (RTX 4090) | 64 CA2 / 100 Post-2021 | Vina-GPU 2.1: 549 ms, 2.59 GB | **8.3–263.1 ms**, **0.53 GB VRAM** | Up to **10.4M lig/day**; Fast KRINA beats Accurate Vina at 5.5x speed |
| **Post-2021 Vina Holdout** (unfiltered) | n = 1,139 | Vina rank-1: 67.4% (≤1 Å: 44.1%) | **82.5%** (0-par 3D MBR); **55.9%** ≤1 Å | McNemar p = 2.11e-25; **HIGH tier = 97.0%** |
| **Post-2021 GNINA Cross-Engine** | n = 1,110 | GNINA 3D CNN: 74.6% | **80.5%** (5-way 3D MBR; 83.2% cov.) | McNemar p = 1.94e-8; **HIGH tier = 94.9%** |
| **CASF-2016 Forward Screening** | 57 targets (16,245 poses) | Vina: EF1% 7.32; #2 ML: 11.48 | **#1 of 35**: EF1% **13.69** (14.38 100p) | Zero ML training; Top-1% **56.1%** |
| **CASF-2016 Reverse Off-Target** | 285 drugs x 57 targets | Vina Raw: Top-1 13.7%, Top-5% 22.8% | **#1 of 35** (Target-Z): **21.8% / 31.9%** | MRR **0.3098** (p = 4.70e-4 vs. Vina) |
| **ChEMBL CA2 Metalloenzyme** | 4,946 compounds | Vina (no Zn): AUC 0.657, EF1% 0.99 | **AUC 0.760** (Phys); **EF1% 1.63** (+Geo3D) | Explicit catalytic Zn2+ coordination |
| **Anti-Memorization (Double-Hard)** | <30% seq & <0.4 Tan | Vina 76.6%; GNINA CNN 71.1% | **87.2%** (Vina); **80.0%** (GNINA MBR) | Erases neural generalization drop |
| **Official PoseBusters 18-Check** | n = 308 (289 clean) | Vina clean: 63.0% (≤2 Å & PB) | **98.96% PB-Valid**, **79.24%** ≤2 Å & PB | Zero-training Bondi vdW PB-Gate |
| **Official LIT-PCBA Unbiased HTS** | 20,120 compounds (60,360 docks) | 1-Conf Vina: EF1% 3.99, BEDROC 0.060 | **EF1% 6.94 (+74%)**, **BEDROC 0.114 (+91%)** | 3-Conf KRINA-Phys LE + 12.5s Geo3D cascade |
| **Non-Native Cross-Docking** | n = 47 (4 families, rec != native) | 1-Rec Vina: 36.2% (med 3.66 Å) | **55.3%** ≤2 Å, **med 1.62 Å** | 5-Conf Unified KRINA-Ensemble (p = 0.0117) |
| **Merck FEP+ Congeneric Ranking** | 8 pharma targets (n = 264) | Glide Dock +0.248; Prime MM-GBSA +0.404 | **Mean rho = +0.502** (med **+0.561**) | Surpasses Prime MM-GBSA via bridging waters |

---

## Repository Structure

```text
KRINA/
├── bin/                   # Precompiled single-complex Academic Evaluation GPU binary (krina-engine)
├── krina/                 # Precompiled KRINA-Select modules (.so), Ed25519 guard & pre-2021 weights (17 MB)
├── interaction_pattern/   # Precompiled KRINA-Phys 6-term GPU physics engine (.so)
├── docking/               # Precompiled receptor/ligand preparation utilities (.so)
├── examples/demo_complex/ # Self-contained PDB 7A1L demo complex
├── scripts/               # End-to-end verification script (verify_demo.py)
├── benchmark_data/        # Source_Data_KRINA.xlsx & complete locked benchmark CSVs
├── assets/                # High-resolution architecture overview figure
├── LICENSE                # Academic Non-Commercial License (PolyForm Noncommercial 1.0.0)
├── LICENSE-WEIGHTS        # Model Weights License (CC BY-NC 4.0)
└── NOTICE                 # Upstream Apache-2.0 attribution for AutoDock-Vina-GPU 2.1
```

---

## Quick Start (Linux x86_64, Python 3.10, CUDA/OpenCL GPU)

### 1. Clone and install dependencies
```bash
git clone https://github.com/CHIHX12/KRINA.git
cd KRINA
conda create -n krina python=3.10 -y
conda activate krina
pip install -r requirements.txt
```

### 2. Set the Academic Peer-Review Evaluation Key and run the demo (~2.5 s on RTX 4090)
This public repository distributes the **KRINA Academic Evaluation Edition** (single-complex evaluation, 1 run per 10 minutes; high-throughput batch virtual screening, macrocycle XL/XXL engines, 65-receptor Safety Profiling SaaS, and 6-pair Isoform Selectivity are exclusive to **KRINA-Pro**).

For *npj Drug Discovery* editors and peer reviewers, a **180-day peer-review evaluation key** (valid through **2027-06-17**) is provided directly below:

```bash
export KRINA_LICENSE_KEY="KRINA-PRO-eyJjdXN0b21lciI6Im5waiBEcnVnIERpc2NvdmVyeSBQZWVyIFJldmlldyBFdmFsdWF0aW9uIiwiZW1haWwiOiJyZXZpZXdlcnNAbmF0dXJlLmNvbSIsImV4cGlyZXNfYXQiOiIyMDI3LTA2LTE3VDE3OjA3OjI1WiIsImlzc3VlZF9hdCI6IjIwMjYtMTItMTlUMTc6MDc6MjVaIiwibGljX2lkIjoiS1AtMjAyNjEyMTktRUJENzVFMkMiLCJtYWNoaW5lX2lkIjoiKiIsIm1heF9qb2JzX2RheSI6MTAwLCJtb2R1bGVzIjpbImRvY2siLCJpc29mb3JtIl0sInRpZXIiOiJBQ0FERU1JQyIsInYiOjF9.kVh71a_7nwI3jI5WwhDjLgzPvlZrNutuNr7GkSGBGTIn34Js7gJmW2S5qtyY2YQBxjrf-mG15Mf6h17HdYK8AA"
python scripts/verify_demo.py
```

After peer review, academic researchers may request a free 90-day institutional evaluation key using an academic email address. This runs `KRINA-Dock` GPU sampling, `KRINA-Phys` exact six-term per-residue energy decomposition, and `KRINA-Select` on-manifold 3D consensus pose selection on the bundled demo complex (`examples/demo_complex/`).

### 3. Reproducing Manuscript Source Data
All underlying benchmark tables and per-target RMSD/enrichment datasets for **Figs. 2–7** and **Supplementary Figs. S1–S5** are provided directly in [`benchmark_data/Source_Data_KRINA.xlsx`](benchmark_data/Source_Data_KRINA.xlsx) and accompanying CSV files.

---

## Licensing & KRINA-Pro Commercial SaaS / Enterprise Platform

- **Academic Evaluation Edition (This Repository, Free Non-Commercial):** Single-complex evaluation (`1 run / 10 min`, Ed25519 evaluation key) under the **PolyForm Noncommercial License 1.0.0** (`LICENSE`) and **CC BY-NC 4.0** (`LICENSE-WEIGHTS`). Please cite our manuscript when publishing results obtained with KRINA.
- **KRINA-Pro Commercial Platform (Cloud Safety Profiling SaaS & Enterprise On-Premise):**
  Unlimited high-throughput GPU virtual screening (`--ligand_directory`, macrocycle XL/XXL engines), **65-receptor clinical Safety & Off-Target Profiling SaaS** (hERG, 5x CYP450, 13x nuclear receptors, 22x kinases, 10x Safety44 GPCRs, 14x enzymes/metalloenzymes), **6-pair Isoform Selectivity**, REST API, and hardware-locked on-premise Enterprise deployments are available under commercial license. Contact:
  - **Chih-Yang Cheng** (`radiumxtitanium@smail.nchu.edu.tw`)
  - **Yi-Huan Wu** (`m1090008@rocma.edu.tw`)
  - **Feng-Yin Li** (`feng64@nchu.edu.tw`)

---

## Citation

If you use KRINA or its benchmark data in academic research, please cite:

> Cheng, C.-Y., Wu, Y.-H. & Li, F.-Y. Separating Physics Sampling from On-Manifold 3D Spatial Consensus Enables Millisecond Sub-Angstrom Docking and Virtual Screening. *Submitted to npj Drug Discovery* (2026).
