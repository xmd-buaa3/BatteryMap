# (AAAI 2027) BatteryMap

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027%20Accepted-blue)](https://aaai.org/)
[![arXiv](https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b)](#citation)
[![Dataset](https://img.shields.io/badge/Dataset-BatteryLife-green)](https://huggingface.co/datasets/Battery-Life/BatteryLife_Processed)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C)](requirements.txt)

This is the official repository for **BatteryMap: Physics-Prioritized Feature Extraction and Adaptive Selection for Heterogeneous Battery Early-Stage Lifetime Prediction** (accepted at **AAAI 2027**).

If you find this repository useful, we would appreciate citations to our paper (and the underlying datasets) and stars to this repository.

:triangular_flag_on_post: **News** (2026.12) **BatteryMap** has been accepted by **AAAI 2027**!  
:triangular_flag_on_post: **News** (Upcoming) The arXiv preprint link and updated BibTeX entry will be added soon.

---

## Highlights

![BatteryMap framework](figures/pipeline.png)

- **Physics-Prioritized & Semantically Consistent Feature Extraction:** Maps heterogeneous battery cycling records across diverse chemistries and protocols into six unified physical categories—*energy*, *kinetics*, *thermal*, *differential curves (IC/DV)*, *geometric/statistical descriptors*, and *metadata/condition*—with chemistry-aware adaptation and explicit fallback rules.
- **TrackFS (4-Layer Adaptive Evidence-Tracking Selector):** Combines (1) correlation-based redundancy component discovery, (2) five-level physics-priority and mutual-information ranking, (3) dataset-specific incremental validation gates (Target Gate & Residual Gate), and (4) LightGBM-SHAP Top-$K$ attribution refinement.
- **Cross-Chemistry Predictive Insights:** SHAP attribution analysis across battery systems reveals a shared predictive backbone alongside chemistry-specific fingerprints.
- **Strong Empirical Gains:** Under the unified BatteryLife benchmark setup, BatteryMap reduces MAPE by **9.3%**, **29.8%**, **36.5%**, and **23.6%** over the strongest curve-based baseline on **Li-ion**, **Na-ion**, **Zn-ion**, and **CALB**, respectively.

---

## Benchmark Results (MAPE)

Comparison of early-stage lifetime prediction MAPE (lower is better; fractions reported as mean $\pm$ std) across four battery systems. **Features** denotes TrackFS-selected features; **Curves<sub>S</sub>** denotes single-dataset curve evaluation; **Curves<sub>ML</sub>** denotes pooled MIX-Large Li-ion evaluation; **CP** denotes Cycle-Patch curve models; `n/a` indicates inapplicable architecture–input pairs; `---` indicates non-convergence.

| Model | Li-ion (Features) | Li-ion (Curves<sub>S</sub>) | Li-ion (Curves<sub>ML</sub>) | Na-ion (Features) | Na-ion (Curves) | Zn-ion (Features) | Zn-ion (Curves) | CALB (Features) | CALB (Curves) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DLinear | 0.226 ± 0.163 | 0.229 ± 0.188 | 0.586 ± 0.028 | 0.367 ± 0.187 | 0.319 ± 0.031 | 0.617 ± 0.170 | 0.814 ± 0.026 | 0.279 ± 0.123 | 0.164 ± 0.049 |
| MLP | 0.167 ± 0.098 | 0.239 ± 0.176 | 0.233 ± 0.010 | 0.194 ± 0.054 | 0.281 ± 0.067 | **0.327 ± 0.052** | 0.805 ± 0.103 | 0.109 ± 0.064 | 0.149 ± 0.014 |
| CPMLP | n/a | 0.172 ± 0.129 | 0.179 ± 0.003 | n/a | 0.274 ± 0.026 | n/a | 0.558 ± 0.034 | n/a | 0.140 ± 0.009 |
| Transformer | 0.177 ± 0.104 | --- | --- | 0.196 ± 0.009 | --- | 0.503 ± 0.112 | --- | 0.254 ± 0.097 | --- |
| CPTransformer | n/a | 0.188 ± 0.144 | 0.184 ± 0.003 | n/a | 0.255 ± 0.036 | n/a | 0.515 ± 0.067 | n/a | 0.149 ± 0.005 |
| Autoformer | 0.188 ± 0.104 | 0.618 ± 0.816 | 0.437 ± 0.093 | 0.202 ± 0.059 | 0.372 ± 0.047 | 0.459 ± 0.036 | 0.987 ± 0.243 | 0.616 ± 0.429 | 0.761 ± 0.061 |
| iTransformer | 0.165 ± 0.088 | 0.197 ± 0.148 | 0.209 ± 0.015 | **0.179 ± 0.063** | 0.321 ± 0.087 | 0.451 ± 0.128 | 0.690 ± 0.110 | 0.121 ± 0.048 | 0.164 ± 0.020 |
| PatchTST | 0.200 ± 0.110 | 0.205 ± 0.155 | 0.288 ± 0.042 | 0.246 ± 0.032 | 0.396 ± 0.094 | 0.452 ± 0.097 | 0.716 ± 0.024 | 0.198 ± 0.060 | 0.347 ± 0.045 |
| TimeBridge | 0.226 ± 0.124 | 0.320 ± 0.343 | 0.509 ± 0.000 | 0.230 ± 0.015 | 0.400 ± 0.039 | 0.560 ± 0.145 | 0.939 ± 0.088 | 0.479 ± 0.155 | 0.455 ± 0.043 |
| IC2ML | 0.183 ± 0.102 | 0.243 ± 0.203 | 0.430 ± 0.000 | 0.233 ± 0.021 | 0.299 ± 0.045 | 0.544 ± 0.069 | 0.762 ± 0.061 | 0.319 ± 0.131 | 0.392 ± 0.145 |
| BatteryMFormer | 0.172 ± 0.097 | 0.228 ± 0.237 | 0.207 ± 0.000 | 0.248 ± 0.042 | 0.272 ± 0.042 | 0.530 ± 0.012 | 0.775 ± 0.207 | 0.153 ± 0.027 | 0.607 ± 0.130 |
| CNN | 0.178 ± 0.112 | 0.215 ± 0.175 | 0.337 ± 0.068 | 0.257 ± 0.040 | 0.307 ± 0.047 | 0.401 ± 0.114 | 0.928 ± 0.093 | 0.108 ± 0.056 | 0.278 ± 0.011 |
| MICN | 0.207 ± 0.121 | 0.186 ± 0.133 | 0.249 ± 0.004 | 0.193 ± 0.065 | 0.305 ± 0.040 | 0.425 ± 0.101 | 0.579 ± 0.101 | 0.276 ± 0.059 | 0.233 ± 0.050 |
| GRU | **0.156 ± 0.095** | --- | --- | 0.188 ± 0.054 | --- | 0.393 ± 0.103 | --- | 0.109 ± 0.015 | --- |
| CPGRU | n/a | 0.233 ± 0.258 | 0.189 ± 0.008 | n/a | 0.298 ± 0.063 | n/a | 0.616 ± 0.049 | n/a | 0.141 ± 0.012 |
| CPBiGRU | n/a | 0.183 ± 0.138 | 0.190 ± 0.001 | n/a | 0.282 ± 0.055 | n/a | 0.774 ± 0.202 | n/a | 0.160 ± 0.015 |
| LSTM | 0.160 ± 0.091 | --- | --- | 0.215 ± 0.073 | --- | 0.383 ± 0.091 | --- | **0.107 ± 0.015** | --- |
| CPLSTM | n/a | 0.187 ± 0.146 | 0.196 ± 0.006 | n/a | 0.272 ± 0.051 | n/a | 0.932 ± 0.227 | n/a | 0.156 ± 0.073 |
| CPBiLSTM | n/a | 0.177 ± 0.137 | 0.191 ± 0.007 | n/a | 0.299 ± 0.043 | n/a | 0.645 ± 0.049 | n/a | 0.173 ± 0.075 |
| **Improvement** | **9.3%** | -- | -- | **29.8%** | -- | **36.5%** | -- | **23.6%** | -- |

---

## Data Availability

### Processed Datasets

BatteryMap builds on the standardized processed datasets released by **BatteryLife**, which can be downloaded from:

1. **Hugging Face:** [Battery-Life/BatteryLife_Processed](https://huggingface.co/datasets/Battery-Life/BatteryLife_Processed) (or [Hongwxx/BatteryLife_processed](https://huggingface.co/datasets/Hongwxx/BatteryLife_processed/tree/main))
2. **Zenodo:** [BatteryLife Processed Datasets](https://zenodo.org/records/19688272)

### Raw Datasets

All underlying raw datasets are publicly available from their original sources:

- **Zn-ion, Na-ion, and CALB:** [Zenodo](https://zenodo.org/records/17960956) | [Hugging Face](https://huggingface.co/datasets/Hongwxx/BatteryLife_Raw/tree/main)
- **CALCE:** [CALCE Battery Data](https://calce.umd.edu/battery-data)
- **MATR:** [Three batches](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204) and [Batch 9](https://data.matr.io/1/projects/5d80e633f405260001c0b60a/batches/5dcef1fe110002c7215b2c94)
- **HUST:** [Mendeley Data](https://data.mendeley.com/datasets/nsc7hnsg4s/2)
- **RWTH:** [RWTH Publications](https://publications.rwth-aachen.de/record/818642/files/Rawdata.zip)
- **ISU-ILCC:** [Figshare](https://iastate.figshare.com/articles/dataset/_b_ISU-ILCC_Battery_Aging_Dataset_b_/22582234)
- **XJTU:** [Zenodo](https://zenodo.org/records/10963339)
- **Tongji:** [Zenodo](https://zenodo.org/records/6405084)
- **Stanford / Stanford_2:** [data.matr.io](https://data.matr.io/8/)
- **HNEI, SNL, MICH, MICH_EXP, and UL_PUR:** [BatteryArchive](https://www.batteryarchive.org/index.html)

---

## Quick Start

### Installation

```bash
pip install -r requirements.txt
# BatteryML (https://github.com/microsoft/BatteryML) is required by the BatteryLife data loader.
```

All published model hyperparameters (including Cycle-Patch curve baselines from BatteryLife) and best selected feature counts (`n_selected`) are stored in `configs/` and automatically loaded by the experiment scripts.

### Data Preparation

Place the downloaded processed BatteryLife datasets under `datasets/`.

*(Optional additional datasets supported by feature extraction: `Stanford_2/`, `UL_PUR/`.)*

Label JSON files required for feature selection and evaluation are already provided in `data_provider/labels/`. Point all data-consuming scripts to your dataset root via:

```bash
export BATTERY_DATA_ROOT="$PWD/datasets"
```

### 1. Feature Extraction

Extract all six categories of physical features across all supported datasets:

```bash
python run.py extraction
```

Per-cycle feature CSV files are written to `results/features/<dataset>/`. To process specific datasets only:

```bash
python run.py extraction --dataset_id HUST,Stanford
```

### 2. TrackFS Feature Selection

Run TrackFS across all 12 Li-ion source datasets and the 3-seed splits of CALB, Na-ion, and Zn-ion:

```bash
bash train_eval_scripts/run_trackfs_feature_selection.sh
```

The dataset-specific TrackFS configurations used in the paper are built into `run_feature_selection.py`:

| Dataset | Layer 1 ($\tau_c$) | Layer 2 ($w_{\text{MI}}$) | Layer 3 (Target Gate, Residual Gate) |
| :--- | :---: | :---: | :---: |
| Li-ion | 0.95 | 1 | ON, OFF |
| Na-ion | 0.85 | 1 | OFF, ON |
| Zn-ion | 0.85 | 1 | ON, OFF |
| CALB | 0.75 | 1 | OFF, ON |

Selected, standardized per-cell CSVs are written to `datasets/trackfs/{liion,calb,naion,znion}/`, and selection reports/SHAP rankings are written to `results/feature_reports/trackfs/`.

### 3. Early-Lifetime Prediction Benchmark

Run the main benchmark experiments on TrackFS-selected features and curve baselines:

```bash
bash train_eval_scripts/run_prediction_validation.sh features
bash train_eval_scripts/run_prediction_validation.sh curves
```

- `features` mode automatically loads each model/dataset family's optimal `n_selected` from `configs/features_best_n_selected.json` and model hyperparameters from `configs/<model>_best_hparams.json`.
- `curves` mode supports Cycle-Patch (`CPMLP`, `CPTransformer`, `CPGRU`, `CPBiGRU`, `CPLSTM`, `CPBiLSTM`) and standard curve backbones using the configs in `configs/`.
- Each setting runs 3 repeats by default. Override `MODELS`, `REPEATS`, `GPU`, `DRY_RUN`, or `BATTERY_DATA_ROOT` via environment variables, e.g.:

```bash
MODELS="GRU LSTM MLP iTransformer" GPU=0 bash train_eval_scripts/run_prediction_validation.sh features
```

---

## Acknowledgement

This repository is built upon the following open-source projects:

- [BatteryLife](https://github.com/Ruifeng-Tan/BatteryLife)
- [BatteryML](https://github.com/microsoft/BatteryML)
- [Time-Series-Library](https://github.com/thuml/Time-Series-Library)

---

## Citation

### BatteryMap

If you find **BatteryMap** useful in your research, please consider citing our AAAI 2027 paper *(arXiv preprint coming soon)*:

```bibtex
@inproceedings{xiao2027batterymap,
  title     = {BatteryMap: Physics-Prioritized Feature Extraction and Adaptive Selection for Heterogeneous Battery Early-Stage Lifetime Prediction},
  author    = {Xiao, Maodong and Huang, Xiaolan and Qin, Hongyu and Weng, Wenchao and Kong, Xiangjie and Wang, Lei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027},
  note      = {To appear}
}
```

> **Note:** This BibTeX entry will be updated with the arXiv identifier, proceedings page numbers, and DOI once available.

### Benchmark & Datasets

Because BatteryMap relies on the **BatteryLife** benchmark, **BatteryML** preprocessing utilities, **BatteryArchive**, and the underlying public cycling datasets, please also cite the corresponding benchmark and original dataset papers when using these datasets:

1. **BatteryLife** (integrated benchmark and **CALB**, **Na-ion**, **Zn-ion** datasets):
   ```bibtex
   @inproceedings{tan2025batterylife,
     title     = {BatteryLife: A Comprehensive Dataset and Benchmark for Battery Life Prediction},
     author    = {Tan, Ruifeng and Hong, Weixiang and Tang, Jiayue and Lu, Xibin and Ma, Ruijun and Zheng, Xiang and Li, Jia and Huang, Jiaqiang and Zhang, Tong-Yi},
     booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
     pages     = {5789--5800},
     year      = {2025},
     doi       = {10.1145/3711896.3737372}
   }
   ```
2. **BatteryML** (preprocessing for **CALCE**, **MATR**, **HUST**, **HNEI**, **RWTH**, **SNL**, and **UL_PUR**):
   ```bibtex
   @inproceedings{zhang2024batteryml,
     title     = {BatteryML: An Open-Source Platform for Machine Learning on Battery Degradation},
     author    = {Zhang, Han and Gui, Xiaofan and Zheng, Shun and Lu, Ziheng and Li, Yuqi and Bian, Jiang},
     booktitle = {The Twelfth International Conference on Learning Representations (ICLR)},
     year      = {2024}
   }
   ```
3. **BatteryArchive** (data repository for **HNEI**, **SNL**, **MICH**, **MICH_EXP**, and **UL_PUR**): [https://www.batteryarchive.org/index.html](https://www.batteryarchive.org/index.html)
4. **Original Source Datasets:**
   - **CALCE:** Center for Advanced Life Cycle Engineering (CALCE), University of Maryland — [CALCE Battery Data](https://calce.umd.edu/battery-data).
   - **MATR:** Severson, K. A., et al., *Data-driven prediction of battery cycle life before capacity degradation*, Nature Energy, 4(5): 383–391, 2019.
   - **HUST:** Ma, G., et al., *Real-time personalized health status prediction of lithium-ion batteries using deep transfer learning*, Energy & Environmental Science, 15(10): 4083–4094, 2022.
   - **RWTH:** Li, W., et al., *One-shot battery degradation trajectory prediction with deep learning*, Journal of Power Sources, 506: 230024, 2021.
   - **ISU-ILCC:** Li, T., et al., *Predicting battery lifetime under varying usage conditions from early aging data*, Cell Reports Physical Science, 5: 101891, 2024.
   - **XJTU:** Wang, F., et al., *Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis*, Nature Communications, 15(1): 4332, 2024.
   - **Tongji:** Zhu, J., et al., *Data-driven capacity estimation of commercial lithium-ion batteries from voltage relaxation*, Nature Communications, 13(1): 2261, 2022.
   - **Stanford / Stanford_2:** Jiang, B., et al., *Bayesian learning for rapid prediction of lithium-ion battery-cycling protocols*, Joule, 5(12): 3187–3203, 2021; Cui, X., et al., *Data-driven analysis of battery formation reveals the role of electrode utilization in extending cycle life*, Joule, 8(11): 3072–3087, 2024.
   - **SNL:** Preger, Y., et al., *Degradation of Commercial Lithium-Ion Cells as a Function of Chemistry and Cycling Conditions*, Journal of The Electrochemical Society, 167(12): 120532, 2020.
   - **HNEI:** Devie, A., Baure, G., and Dubarry, M., *Intrinsic variability in the degradation of a batch of commercial 18650 lithium-ion cells*, Energies, 11(5): 1031, 2018 (via BatteryArchive).
   - **MICH / MICH_EXP:** Mohtat, P., et al., *Reversible and Irreversible Expansion of Lithium-Ion Batteries Under a Wide Range of Stress Factors*, Journal of The Electrochemical Society, 168(10): 100520, 2021 (via BatteryArchive).
   - **UL_PUR:** Juarez-Robles, D., et al., *Degradation-Safety Analytics in Lithium-Ion Cells: Part I* & *Part III*, Journal of The Electrochemical Society, 167(16): 160510, 2020 & 168(11): 110501, 2021 (via BatteryArchive).
