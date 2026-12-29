# HpGP Foundation: *Helicobacter pylori* Genome Foundation Model & Cross-Continent OOD Gastric Cancer Prediction

[![CI & M1 GC OOD Benchmark](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/workflows/ci-and-m1-benchmark.yml/badge.svg)](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/workflows/ci-and-m1-benchmark.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **研究机构 / 支持单位**：**贝能达医养康研究院**（转化医学 AI 与微生物基因组学研究方向）

面向转化医学 AI 与微生物基因组学的开源研究与教学项目：**从 0.93 AUROC 的随机划分泡沫，到基于 `ProkBERT-mini` / `ESM-2` 靶向位点（`hopQII`/`hopQI`/`mutY`）与 8-oxoG 氧化损伤突变谱的跨大洲 OOD 泛化闭环**。

- 完整实验记录本（含 5 幕科研避坑教学主线与每一步 GitHub Actions Run 溯源）：[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)
- 完整研究方案与近两年文献综述（`HpGP` / `PMC12922380` / `HpRS` / `DNABERT-2` / `ProkBERT` / `Evo 2` / `BacFormer`）：[RESEARCH_PLAN.md](RESEARCH_PLAN.md)

---

## 核心实验结果一览（全部可由 GitHub Actions 一键复现）

### 1. 为什么随机 5 折 `0.934` AUROC 跨大洲会崩塌？（M1 & M2）

在 1,362 株公开 *H. pylori* 胃癌/非胃癌队列（`PMC12922380`）上，530 维人工基因组特征在随机 5 折划分下可达 **0.925–0.934**，但在严格 **留一大洲（Leave-One-Continent-Out, LOCO）** 下纯基因组模型暴跌至 **0.451–0.548**（亚洲最差域 `0.330`），且 5 类常规域泛化/去混淆算法（RankNorm / 不变特征筛选 / GroupDRO / PyTorch DANN-GRL）均无法挽救。

![OOD Collapse](docs/figures/fig1_ood_collapse.png)

### 2. 逐基因位点 `ProkBERT-mini` 跨大洲归因（M4b，553 株 NCBI 基因组 × 16 基因 = 8,173 条序列）

使用真实原核 DNA 基础模型 **`neuralbioinfo/prokbert-mini` (20.5M)** 对 12 个毒力基因与 4 个 8-oxoG 氧化 DNA 修复基因做单基因独立 LOCO 评测，精准锁定 **HopQ–CEACAM 致癌注射门控轴**（`#1 hopQII` = **0.592**，四大洲全 >0.575；`#2 hopQI` = **0.552**）与 **8-oxoG 修复酶 `#3 mutY_HP0142` (`0.511`)**，且在严格嵌套折内验证（Inner-LOCO）中 **4/4 个大洲训练折全部自动将 `hopQII` 排在首位**。

![Per-Locus ProkBERT Ranking](docs/figures/fig2_perlocus_prokbert_ranking.png)

### 3. 稀疏机制融合刷新跨大洲 LOCO 纪录（M5）

剔除 13 个谱系噪声位点后，融合 `hopQII`/`hopQI`（+ `mutY`）`ProkBERT-mini` 表征、15 维谱系不变 8-oxoG 归一化突变谱与宿主年龄/性别：
- **纯细菌侧新高（`hopq_axis_fm_mutspec`，零人口学）**：LOCO Overall **0.603** / Macro **0.653** / Worst **0.582**（较 530 维最差域 `0.250` **+0.332**）；
- **全模型 Overall 新高（`hopq_axis_fm_mutspec_demo`）**：LOCO **0.682** `[0.642, 0.727]` / AUPRC **0.483**；
- **全模型最稳健（`hopq_muty_fm_mutspec_demo`, `hgb`）**：Macro **0.685** / Worst Continent **0.615**（四大洲全部 >0.615，较 530 维最差域 **+0.365**）。

![M5 Sparse Fusion Finale](docs/figures/fig4_m5_sparse_fusion_finale.png)

### 4. DNA 基础模型 vs 蛋白语言模型 `ESM-2-35M`（M6，6/6 基因全胜，Macro 突破 `0.712`）

将 6 个核心基因翻译为氨基酸序列以剥离密码子第 3 位同义谱系漂移后，**`facebook/esm2_t12_35M_UR50D` 在全部 6/6 基因上全面击败 `ProkBERT-mini`**（`vacAs1m1` +0.098、`cagA` +0.079、`hopQI` +0.034）：
- **纯 3 蛋白零人口学（`esm2_hopq_only`）**：LOCO **0.626** / AUPRC **0.453** / Macro **0.659**；
- **`esm2_mutspec_demo` (`logreg_l2`)**：Overall **0.681** / AUPRC **0.486** / **Macro 0.702** / **Worst Continent 0.637**（四大洲全 >0.637）；
- **`hybrid_dna_prot_mutspec_demo` (`rf`)**：**Macro 0.712** / Worst **0.633** / ECE **0.085**。

![M6 DNA FM vs Protein LM](docs/figures/fig6_m6_dna_vs_protein_fm.png)

---

## 目录结构

```text
hpylori-hpgp-foundation/
├── .github/workflows/               # M1–M5 全链路云端可复现 GitHub Actions
├── configs/
│   ├── dataset_manifest.yaml        # 已核实的 Zenodo/NCBI DOI、MD5 与标签审计
│   └── baseline.yaml                # 模型与评测默认配置
├── docs/figures/                    # 5 张 300 DPI 高清结果图
├── data/raw/metadata/               # 轻量公开元数据表 (<430 KB，MD5 已校验)
├── scripts/
│   ├── verify_and_fetch_metadata.py # HpGP Phase 1 与 NCBI PRJNA529500 对齐审计
│   ├── fetch_external_bundles.py    # 自动拉取校验 HP_ML + HpGP BGC 轻量包
│   ├── prepare_external_cohorts.py  # 清洗外部队列并划分特征组
│   ├── run_gc_baseline.py           # M1: 60 组防泄漏胃癌 OOD 基线
│   ├── diagnose_and_deconfound.py   # M2: 捷径特征 ANOVA-F 诊断 + 5 类去混淆/DANN-GRL
│   ├── m3_hprs_and_mutspec.py       # M3: HpRS 审计 + 8-oxoG 归一化突变谱 LOCO
│   ├── m4a_locus_dna_fm.py          # M4a: 200 株靶向位点 DNA FM + MultimodalFusionNet
│   ├── m4b_perlocus_full554.py      # M4b: 全量 553 株逐位点 ProkBERT 归因与出图
│   ├── m5_sparse_locus_fusion.py    # M5: 嵌套选位点 + 稀疏机制融合 + 注意力门控网络
│   ├── download_genomes.sh          # HpGP >2 GB 全基因组安全下载脚本（默认 dry-run）
│   └── run_openi_gpu.sh             # OpenI / GPU 节点一键全量启动脚本
├── src/hpgp/                        # 可复用 Python 包（schema / baselines / models / eval）
├── tests/test_smoke.py              # 端到端冒烟测试
├── EXPERIMENT_LOG.md                # 实验总账与视频教学分镜索引
├── RESEARCH_PLAN.md                 # 详细研究方案与文献基准
└── LICENSE                          # MIT License
```

## 快速复现

```bash
git clone https://github.com/natureLanguageQing/hpylori-hpgp-foundation.git
cd hpylori-hpgp-foundation
pip install -e ".[gbdt,dev]"

# 1. 校验 HpGP 元数据并拉取轻量外部数据集 (HP_ML + HpGP BGC)
python scripts/verify_and_fetch_metadata.py
python scripts/fetch_external_bundles.py
python scripts/prepare_external_cohorts.py

# 2. 运行单元测试
PYTHONPATH=src pytest -v

# 3. 也可直接 Fork 本仓库，在 GitHub Actions 页面手动触发 M1–M5 任意一条工作流！
```

## 数据、文献与机构致谢

- **研究与开源支持**：本项目由 **贝能达医养康研究院** 发起并开源维护，面向科研协作与青年学者/学弟学妹的转化医学 AI 教学实践。
- Thorell et al., *Nature Communications* 14:8184 (2023), `doi:10.1038/s41467-023-43562-y`, Zenodo `10.5281/zenodo.10048320`, NCBI `PRJNA529500`
- Narasimhan et al., *BMC Gastroenterology* (2026), `doi:10.1186/s12876-025-04595-3` (`PMC12922380`), `HP_ML` Zenodo `10.5281/zenodo.17085927`
- Song et al., *PNAS* 123(24) (2026), `doi:10.1073/pnas.2603926123` (`HpRS`, `PRJNA1419121`)
- Ligeti et al., `ProkBERT` (`neuralbioinfo/prokbert-mini`, 2024)
