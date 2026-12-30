# HpGP Foundation: *Helicobacter pylori* Genome Foundation Model & Cross-Continent OOD Gastric Cancer Prediction

[![CI & M1 GC OOD Benchmark](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/workflows/ci-and-m1-benchmark.yml/badge.svg)](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/workflows/ci-and-m1-benchmark.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **研究机构 / 支持单位**：**贝能达医养康研究院**（转化医学 AI 与微生物基因组学研究方向）

面向转化医学 AI 与微生物基因组学的开源研究与教学项目：**从 0.93 AUROC 的随机划分泡沫，到基于 `ProkBERT-mini` / `ESM-2` 靶向位点（`hopQII`/`hopQI`/`mutY`）与 8-oxoG 氧化损伤突变谱的跨大洲 OOD 泛化闭环**。

- **科研全链路深度复盘（方法 → 坑点 → 现象 → 推导 → 架构进化，强烈推荐先看！）**：**[METHODOLOGY_AND_STORY.md](METHODOLOGY_AND_STORY.md)**
- **完整学术论文初稿（IMRaD 结构，汇总 M0–M11 全部实证与 10 张 300 DPI 图）**：**[MANUSCRIPT_DRAFT.md](MANUSCRIPT_DRAFT.md)** | **[LaTeX 源码](manuscript/main.tex)** | **[10 页 bioRxiv 预印本 PDF（v1.2.0 Release 直下）](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/releases/download/v1.2.0/Benengda_Hpylori_ESM2_HopQ_CEACAM1_Preprint_v1.2.0.pdf)**
- 完整手把手复现教程（零基础、支持纯 GitHub 网页免费跑 & 本地/OpenI 命令行跑）：**[TUTORIAL.md](TUTORIAL.md)**
- 官方技术分享视频制作脚本（7 分钟逐字口播 + 分镜 + 封面方案 + 剪辑素材表）：**[VIDEO_PRODUCTION_SCRIPT.md](VIDEO_PRODUCTION_SCRIPT.md)**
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

### 5. `ESM-2` 缩放定律（`8M → 35M → 150M`）与 6 蛋白校准集成（M7，最差大洲突破 `0.663`、AUPRC `0.491`）

在 553 株 NCBI 基因组的 6 个核心蛋白上验证 `ESM-2 8M → 35M → 150M` 缩放曲线，揭示**小样本跨大洲 OOD 倒 U 型规律**：
- **单基因新纪录**：高多态黏附素 **`hopQI` 在 `ESM-2-150M` 达 LOCO `0.630 [0.581, 0.678]`（AUPRC `0.471`）**；而保守修复酶 `mutY`/`nth` 在 `35M` 见顶、`150M` 回落；
- **多蛋白 `35M` 甜蜜点（全项目最差大洲新纪录）**：`esm235m_6prot_mutspec_demo` (`logreg_l2`) 达 Overall **0.671** / AUPRC **0.484** / **Worst Continent `0.663`**（四大洲全部 ≥ 0.663，较 530 维最差域 `0.250` **+0.413**）；
- **校准软投票集成（`LR + RF + HGB`）**：`ensemble_35m_6prot_demo` 达 **ECE `0.079` / Macro `0.696` / Worst `0.641`**；`ensemble_hybrid_35m_150m_prok` 创全项目最高 **AUPRC = `0.491`**（亚洲 AUROC **0.808** / AUPRC **0.697**）。

![M7 ESM-2 Scaling Law](docs/figures/fig7_m7_esm2_scaling_law.png)

### 6. 多态性匹配异构尺度融合 & `HopQ` 残基级机制归因（M8，AUPRC `0.497`、跨洲残基相关 ρ = `0.677`）

按蛋白多态性分配模型容量（`hopQI`/`vacA` 用 `150M`，`hopQII`/`mutY`/`nth` 用 `35M`，`cagA` 用 `8M`），并在 48 株跨 4 大洲样本上执行 `Gradient × Input` 残基级归因：
- **纯细菌零人口学新高（`poly_matched_3prot_mutspec`）**：LOCO Overall **0.627** / Worst **0.601**（四大洲全 >0.60）；
- **全模型再破 2 项纪录**：`poly_matched_6prot_demo` 创全项目最高 **AUPRC = `0.497`**（北美 **0.748**）；`ensemble_poly_matched_demo` 达 Overall **0.681** / **最低集成 ECE `0.076`** / Worst `Asia` **0.615**；
- **残基级分子机制实锤**：`hopQI` (`150M`) 与 `hopQII` (`35M`) 跨四大洲残基显著性 Spearman 相关分别高达 **ρ = `0.677`** 与 **`0.622`**，在亚/欧/北美菌株中反复独立锁定同一保守功能基序 **`TTINCGGSTN`** 与 **`PKNITQPHNL`**。

![M8 Heterogeneous Scale & Residue Saliency](docs/figures/fig8_m8_hetero_scale_and_residue_saliency.png)

### 7. 三维结构生物学零样本验证：PDB `6AW2`（HopQ–CEACAM1 晶体复合物）精准命中 `3.23 Å` 结合口袋（M9）

将 M8 的 `ESM-2-150M` 残基显著性谱映射至实验解析的 ***H. pylori* HopQ-I / 人源 CEACAM1 晶体复合物（PDB `6AW2`**, 350/353 残基对齐，90.0% 序列一致性）：
- **Top-10 最高显著残基 8/10 直落 `< 8 Å` 宿主 CEACAM1 结合口袋（4.7× 富集）**：主峰 **`B:240 M`（显著性 `2.723`）距人源 CEACAM1 仅 `3.70 Å`**，**`B:243 A`（`2.262`）仅 `3.23 Å`**；
- **跨四大洲保守二硫键环 `TTINCGGSTN`（`B:128–137`）距 CEACAM1 仅 `2.81 Å`**（直接氢键接触）。

![M9 HopQ-CEACAM1 3D Crystal Mapping](docs/figures/fig9_m9_hopq_ceacam1_3d_mapping.png)

### 8. 全量 1,006 株 HpGP Phase 1 全球零样本外推与 `cagA` 盲测共进化验证（M11）

将纯细菌 3 蛋白模型（`hopQI` `150M` + `hopQII`/`mutY` `35M`，**零人口学、零 `cagA` 输入**）零样本外推至 **1,006 株未见过的 HpGP Phase 1 完整基因组**（17 个全球 fineSTRUCTURE 亚群，BLAST 检出率 100.0%）：
- **独立 `cagA` 盲测共进化验证**：模型从未见过 `cagA`，却在 1,006 株全球菌株上呈单调阶梯区分 `cagA-` (中位 `0.337`) → `cagA(+)` (`0.355`) → `cagA+` (`0.417`)，**AUROC = `0.678`（$p = 1.21 \times 10^{-18}$）**；
- **PDB `6AW2` 界面基序全球验证**：2.81 Å 氢键基序 `TTINCGGSTN` 携带株（2.1%）预测风险高达 **`0.600` vs `0.406`（$p = 2.47 \times 10^{-7}$）**，`CPMLIAK` 口袋全球保守率 **63.5%**；
- **17 亚群全球风险图谱**：Kruskal–Wallis $H = 135.05$（$p = 2.06 \times 10^{-22}$），非致病祖先谱系 **`HpAfrica2`（0% `cagA+`）最低（`0.244`）**，同时揭示了欧美训练集基率对东亚绝对概率截距的偏移（需区域校准）。

![M11 HpGP 1006 Global Risk Atlas](docs/figures/fig10_m11_hpgp1012_global_risk_atlas.png)

### 9. 无标签 HpGP-1006 全球参考流形与亚群去残差反向迁移（M12，连破 3 项历史纪录！）

利用 M11 提取的 **1,006 株无标签 HpGP 全球基因组**作为零泄漏参考流形（无监督匹配最近 fineSTRUCTURE 亚群中心并减去亚群均值，进一步剥离**非同义谱系漂移**）：
- **全模型历史新高（`hpgp_subpop_res10_full`, `logreg_l2`）**：Overall LOCO **`0.690`** `[0.648, 0.734]`、**全项目首次突破 0.50 的 AUPRC = `0.509`**、Macro **`0.688`**、Worst **`0.606`**；
- **纯细菌零人口学历史新高（`hpgp_subpop_res10_pure`, `logreg_l2`）**：Overall **`0.647`** `[0.603, 0.696]`（+0.020）、AUPRC **`0.469`**（+0.041）、**Worst `Asia` = `0.628`（零年龄/性别下四大洲全部 ≥ 0.628！）**；
- **无监督白化流形集成新高（`hpgp_global_whiten_full`）**：Ensemble Overall **`0.686`**（AUPRC `0.495`，ECE `0.108`），显著优于噪声伪标签自训练（`0.671`）。

![M12 HpGP-1006 Unsupervised Manifold Transfer](docs/figures/fig11_m12_hpgp1006_manifold_transfer.png)

### 10. 留一进化超群（`LOSO`）极限压力测试与折内 Platt 临床级校准（M13）

将 HpGP-1006 参考流形扩展至全 6 蛋白并引入最严苛的 **Leave-One-Superpopulation-Out（`LOSO`：直接留出整支未见细菌进化超群）** 与折内 3 折 Platt Sigmoid 校准：
- **跨整支进化超群依然稳健（`loso_3p_res10_full`）**：**LOSO Overall = `0.687` `[0.638, 0.736]`**、**AUPRC = `0.501`**、Worst Clade `hpAfrica1` = **`0.590`**；纯细菌零人口学 **`0.627`**；
- **临床级概率校准突破**：折内 Platt 校准双流形堆叠将 **LOCO ECE 压低至 `0.047`**（纯细菌 **`0.009`**，亚洲 `0.712` / 欧洲 `0.704`），`LOSO` 双流形堆叠达 **`0.680`（ECE `0.065`）**；
- **精简机制原则再验证**：3 蛋白 HopQ–MutY 核心（`0.690`）优于含 30% 缺失 `cagA` 的 6 蛋白残差（`0.662`）。

![M13 6-Protein HpGP Residual & LOSO Stress Test](docs/figures/fig12_m13_6prot_hpgp_residual_and_loso.png)

---

## 目录结构

```text
hpylori-hpgp-foundation/
├── .github/workflows/               # M1–M13 全链路云端可复现 GitHub Actions
├── configs/
│   ├── dataset_manifest.yaml        # 已核实的 Zenodo/NCBI DOI、MD5 与标签审计
│   └── baseline.yaml                # 模型与评测默认配置
├── docs/figures/                    # 12 张 300 DPI 高清结果图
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
│   ├── m6_dna_vs_protein_fm.py      # M6: DNA FM (ProkBERT) vs 蛋白 LM (ESM-2-35M) 对决
│   ├── m7_esm2_scaling_law.py       # M7: ESM-2 8M→35M→150M 缩放定律与 6 蛋白校准集成
│   ├── m8_hetero_scale_and_attribution.py # M8: 多态性匹配异构融合 + HopQ 残基级机制归因
│   ├── m9_structural_ceacam1_mapping.py   # M9: PDB 6AW2 HopQ-CEACAM1 三维结构映射验证
│   ├── m11_hpgp1012_global_atlas.py       # M11: 全量 1,006 株 HpGP 零样本全球图谱与 cagA 盲测
│   ├── m12_hpgp1006_manifold_transfer.py  # M12: HpGP-1006 无监督参考流形与亚群去残差 LOCO 迁移
│   ├── m13_6prot_hpgp_residual_and_loso.py # M13: 6 蛋白 HpGP 扩展 + Platt 校准 + LOSO 超群测试
│   ├── download_genomes.sh          # HpGP >2 GB 全基因组安全下载脚本（默认 dry-run）
│   └── run_openi_gpu.sh             # OpenI / GPU 节点一键全量启动脚本
├── src/hpgp/                        # 可复用 Python 包（schema / baselines / models / eval）
├── tests/test_smoke.py              # 端到端冒烟测试
├── EXPERIMENT_LOG.md                # 实验总账与视频教学分镜索引
├── RESEARCH_PLAN.md                 # 详细研究方案与文献基准
└── LICENSE                          # MIT License
```

## 手把手复现指南（两种方式任选，完整排错与代码导读见 [TUTORIAL.md](TUTORIAL.md)）

### 方式 A：零配置、不花钱、不用自己电脑（推荐快速体验！）

直接用 GitHub 免费云端服务器（4 核 CPU / 16 GB RAM）一键跑完全套 M1–M6：
1. 点击本页右上角 **Fork** 到你自己的 GitHub 账号；
2. 打开你 Fork 后的仓库 → 点击顶部 **Actions** → 启用 Workflows；
3. 按顺序在左侧选中工作流并点击 **Run workflow**：
   - `CI & M1 GC OOD Benchmark`（约 10 分钟，跑 60 组胃癌 OOD 消融）
   - `M2 Shortcut Diagnosis & Deconfounding LOCO`（约 8 分钟，捷径诊断 + 5 类去混淆）
   - `M3 HpRS Audit & Mutational-Spectrum LOCO`（约 8 分钟，8-oxoG 归一化突变谱）
   - `M4b Full-554 Per-Locus ProkBERT Attribution & Figures`（约 28 分钟，下载 553 株基因组并出 `fig1–fig3`；跑完记下 URL 末尾的 **Run ID**）
   - `M5 Sparse-Locus & Attention Fusion LOCO`（填入你的 M4b Run ID，约 5 分钟，出 `fig4–fig5`）
   - `M6 DNA FM vs Protein LM (ESM-2) & HpRS Audit`（填入你的 M4b Run ID，约 14 分钟，出 `fig6`）
   - `M7 ESM-2 Scaling Law (8M/35M/150M) & Calibrated Ensemble`（填入你的 M4b 与 M6 Run ID，约 54 分钟，出 `fig7`）
   - `M8 Polymorphism-Matched Heterogeneous-Scale Fusion & HopQ Residue Attribution`（填入 M4b/M6/M7 Run ID，约 8 分钟，出 `fig8`）
   - `M9 3D Structural Mapping onto HopQ-CEACAM1 Crystal Complex (PDB 6AW2)`（填入 M8 Run ID，约 1 分钟，出 `fig9`）
4. 每次运行完成后，在页面 **Summary** 直接看表格，在底部 **Artifacts** 一键下载全部报告与 300 DPI 高清图！

### 方式 B：本机 / Linux 服务器 / OpenI 命令行逐步骤复现

```bash
# 1. 克隆并安装依赖（Python 3.10–3.12）
git clone https://github.com/natureLanguageQing/hpylori-hpgp-foundation.git
cd hpylori-hpgp-foundation
pip install -e ".[gbdt,dev]"
pip install torch "transformers>=4.44,<5" einops

# 2. M0：校验 HpGP 元数据 + 拉取轻量外部数据集 (HP_ML 36.6 MB + HpGP BGC 0.19 MB) + 冒烟测试
python scripts/verify_and_fetch_metadata.py
python scripts/fetch_external_bundles.py
python scripts/prepare_external_cohorts.py
PYTHONPATH=src pytest -v

# 3. M1–M3：OOD 坍塌复现 → 捷径诊断与去混淆 → 8-oxoG 归一化突变谱（普通电脑可跑，无需大硬盘）
python scripts/run_gc_baseline.py --n-bootstrap 300 --include-optional
python scripts/diagnose_and_deconfound.py --n-bootstrap 300
python scripts/m3_hprs_and_mutspec.py --n-bootstrap 300

# 4. M4b–M6：真实 DNA/蛋白基础模型（需安装 blastn 与 NCBI datasets CLI；国内建议先 export HF_ENDPOINT=https://hf-mirror.com）
python scripts/m4b_perlocus_full554.py --model-id neuralbioinfo/prokbert-mini --n-bootstrap 300
python scripts/m5_sparse_locus_fusion.py \
  --embeddings-npz outputs/m4b_perlocus_554/perlocus_embeddings_554.npz \
  --ranking-csv outputs/m4b_perlocus_554/perlocus_ranking.csv --n-bootstrap 300
python scripts/m6_dna_vs_protein_fm.py \
  --m4b-npz outputs/m4b_perlocus_554/perlocus_embeddings_554.npz --n-bootstrap 300
```

> 详细的环境安装命令、每步预期输出自检点、核心代码导读、如何套用到你自己的菌株数据集以及常见报错排错，请直接阅读 **[TUTORIAL.md](TUTORIAL.md)**。

## 数据、文献与机构致谢

- **研究与开源支持**：本项目由 **贝能达医养康研究院** 发起并开源维护，面向转化医学 AI 与微生物基因组学领域的科研同行与开发者开放复现。
- Thorell et al., *Nature Communications* 14:8184 (2023), `doi:10.1038/s41467-023-43562-y`, Zenodo `10.5281/zenodo.10048320`, NCBI `PRJNA529500`
- Narasimhan et al., *BMC Gastroenterology* (2026), `doi:10.1186/s12876-025-04595-3` (`PMC12922380`), `HP_ML` Zenodo `10.5281/zenodo.17085927`
- Song et al., *PNAS* 123(24) (2026), `doi:10.1073/pnas.2603926123` (`HpRS`, `PRJNA1419121`)
- Ligeti et al., `ProkBERT` (`neuralbioinfo/prokbert-mini`, 2024)
