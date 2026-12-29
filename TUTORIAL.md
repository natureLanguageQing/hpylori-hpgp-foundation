# 手把手零基础复现教程：无需显卡，亲手跑通幽门螺杆菌 DNA & 蛋白基础模型全套实验

> **机构支持**：**贝能达医养康研究院**  
> **适合人群**：生物信息学 / 医学 AI / 计算机专业本科生、研究生及初入转化医学 AI 的学弟学妹  
> **核心原则**：**不需要买 GPU、不需要 100 GB 硬盘、不需要自己写复杂下载脚本**——跟着本教程，你可以选择 **【路线一：纯网页点按钮，用 GitHub 免费云端算力跑完 M1–M6】**，也可以选择 **【路线二：在本机 / 实验室服务器 / OpenI 启智社区从零命令行复现】**。

---

## 目录

1. [实验全景图：这 6 步（M1–M6）到底在做什么？](#1-实验全景图这-6-步m1m6到底在做什么)
2. [路线一（最推荐）：纯 GitHub Actions 网页零配置复现（0 元 / 不占本机空间）](#2-路线一最推荐纯-github-actions-网页零配置复现0-元--不占本机空间)
3. [路线二：本机 / Linux 服务器 / OpenI 命令行逐步骤复现](#3-路线二本机--linux-服务器--openi-命令行逐步骤复现)
4. [核心代码导读：想改算法看哪几个文件？](#4-核心代码导读想改算法看哪几个文件)
5. [怎么套用到你自己的细菌 / 临床课题？](#5-怎么套用到你自己的细菌--临床课题)
6. [常见报错与国内网络排错手册（FAQ）](#6-常见报错与国内网络排错手册faq)

---

## 1. 实验全景图：这 6 步（M1–M6）到底在做什么？

在动手之前，先花 1 分钟看懂整个实验的逻辑链条（每一步都是一个独立脚本 + 一条 GitHub Actions 工作流）：

| 步骤 | 对应脚本 | 回答的核心科学问题 | 预计耗时（GitHub 云端） | 你会得到什么产出 |
|---|---|---|---:|---|
| **M0** | `scripts/verify_and_fetch_metadata.py` | HpGP 公开数据集到底有没有胃癌标签？ | ~5 秒 | 元数据对齐表 + 审计报告（证实 Phase 1 无疾病标签） |
| **M1** | `scripts/run_gc_baseline.py` | 文献里 `0.95` AUROC 的胃癌预测，跨大洲还能用吗？ | ~10 分钟 | 60 组消融表（揭示随机划分 0.934 → 跨大洲暴跌至 0.548） |
| **M2** | `scripts/diagnose_and_deconfound.py` | 为什么跨大洲会崩？常见去混淆/DANN-GRL 能救吗？ | ~8 分钟 | 530 维捷径特征 ANOVA-F 排名 + 5 类去混淆基准 + 发现 8-oxoG 信号 |
| **M3** | `scripts/m3_hprs_and_mutspec.py` | 把突变计数归一化为比例（消除进化距离混淆）能反杀吗？ | ~8 分钟 | 15 维/26 维突变谱反超 530 维表 + `HpRS` 亚洲队列审计 |
| **M4b** | `scripts/m4b_perlocus_full554.py` | 下载 553 株真实基因组，用原核 DNA 基础模型 `ProkBERT-mini` 逐基因打分，到底哪个基因最关键？ | ~28 分钟 | **16 个基因独立 LOCO 排名**（锁定 `hopQII` / `hopQI` / `mutY`）+ `.npz` 嵌入 + `fig1–fig3` |
| **M5** | `scripts/m5_sparse_locus_fusion.py` | 剔除 13 个噪声基因、只融合机制核心位点 + 8-oxoG 突变谱 + 年龄性别，能提升多少？ | ~5 分钟 | 嵌套折内零泄漏验证 + 稀疏机制融合（LOCO 0.682 / Worst 0.615）+ `fig4–fig5` |
| **M6** | `scripts/m6_dna_vs_protein_fm.py` | DNA 基础模型 vs 蛋白语言模型 `ESM-2-35M`（剥离密码子第 3 位同义漂移），谁跨大洲更强？ | ~14 分钟 | **ESM-2 在 6/6 基因全胜**，Macro 突破 **0.712**、Worst **0.637** + `fig6` |

---

## 2. 路线一（最推荐）：纯 GitHub Actions 网页零配置复现（0 元 / 不占本机空间）

> GitHub 给每个公开仓库都提供 **免费云端 Ubuntu 服务器（4 核 CPU / 16 GB 内存）**。你甚至不需要在自己电脑上装 Python！

### 第 1 步：Fork 本仓库
1. 登录你的 GitHub 账号，打开本仓库主页：  
   `https://github.com/natureLanguageQing/hpylori-hpgp-foundation`
2. 点击页面右上角的 **Fork** → 点击 **Create fork**，把仓库复制到你自己的账号下。

### 第 2 步：开启 GitHub Actions
1. 进入你刚刚 Fork 出来的仓库，点击顶部导航栏的 **Actions**；
2. 如果看到绿色按钮 **"I understand my workflows, go ahead and enable them"**，点击启用。

### 第 3 步：依次点击运行 M1 → M2 → M3 → M4b → M5 → M6
在左侧 Workflows 列表中，点击任意一条工作流 → 点击右侧 **Run workflow** 蓝色按钮即可启动：

1. **跑 M1（60 组胃癌 OOD 基线 + 单元测试）**：
   - 左侧选 **`CI & M1 GC OOD Benchmark`** → **Run workflow** → `run_full_m1` 保持默认 `true` → 点击运行。
2. **跑 M2（捷径特征诊断 + 5 类去混淆/DANN-GRL）**：
   - 左侧选 **`M2 Shortcut Diagnosis & Deconfounding LOCO`** → **Run workflow** → `n_bootstrap` 保持 `300` → 运行。
3. **跑 M3（`HpRS` 审计 + 8-oxoG 归一化突变谱）**：
   - 左侧选 **`M3 HpRS Audit & Mutational-Spectrum LOCO`** → **Run workflow** → 运行。
4. **跑 M4b（全量 553 株 NCBI 下载 + `blastn` + `ProkBERT-mini` 逐基因归因 + `fig1–fig3`）**：
   - 左侧选 **`M4b Full-554 Per-Locus ProkBERT Attribution & Figures`** → **Run workflow** → `model_id` 保持 `neuralbioinfo/prokbert-mini` → 运行（约 28 分钟）。
   - **重要**：M4b 跑完后，点进那次绿色的运行记录，看浏览器地址栏末尾的那串数字，例如：  
     `https://github.com/<你的用户名>/hpylori-hpgp-foundation/actions/runs/52536939784`  
     记下这串 **`Run ID`**（比如 `52536939784`），下一步 M5 和 M6 会直接复用它算好的嵌入，帮你省下 25 分钟！
5. **跑 M5（稀疏机制融合 + 注意力网络 + `fig4–fig5`）**：
   - 左侧选 **`M5 Sparse-Locus & Attention Fusion LOCO`** → **Run workflow** → 把 `m4b_run_id` 改成**你自己的 M4b Run ID** → 运行（仅约 5 分钟！）。
6. **跑 M6（`ProkBERT-mini` vs `ESM-2-35M` 蛋白语言模型对决 + `fig6`）**：
   - 左侧选 **`M6 DNA FM vs Protein LM (ESM-2) & HpRS Audit`** → **Run workflow** → 把 `m4b_run_id` 改成**你自己的 M4b Run ID** → 运行（约 14 分钟）。

### 第 4 步：查看结果表与下载高清图
每次运行变成绿色对勾 ✅ 后，点进该次 Run：
- **直接看表格**：页面下方的 **Summary** 区域已经把完整 `REPORT.md` 渲染成了网页表格；
- **下载高清图和嵌入文件**：拉到页面最底部的 **Artifacts** 区域，点击下载压缩包（如 `m4b-perlocus-554-report.zip`、`m5-sparse-fusion-report.zip`、`m6-dna-vs-protein-report.zip`），解压即可拿到 `REPORT.md`、`summary.json`、`.npz` 嵌入矩阵和全部 300 DPI PNG 图！

---

## 3. 路线二：本机 / Linux 服务器 / OpenI 命令行逐步骤复现

如果你想改代码、换基因位点或换自己的模型，推荐在 Linux 服务器 / macOS / OpenI 启智社区命令行运行。

### 3.1 环境准备（5 分钟）

- **硬件与磁盘需求**：
  - 仅复现 **M0–M3**：任意普通笔记本即可，磁盘 `< 300 MB`，内存 `>= 4 GB`；
  - 复现 **M4a / M4b / M5 / M6**：推荐 Linux 服务器或 Mac（内存 `>= 8 GB`，磁盘 `>= 3 GB`），如有 NVIDIA GPU 速度可快 10–30 倍；
  - 全量下载 HpGP Phase 1（3.34 GB 原始压缩包）：需要 `>= 15 GB` 剩余空间（推荐在 OpenI 启智社区）。

```bash
# 1. 克隆仓库
git clone https://github.com/natureLanguageQing/hpylori-hpgp-foundation.git
cd hpylori-hpgp-foundation

# 2. 创建干净的 Python 3.12 虚拟环境（conda 或 venv 均可）
conda create -n hpgp python=3.12 -y
conda activate hpgp

# 3. 安装核心包 + XGBoost/LightGBM + PyTorch + Transformers
pip install --upgrade pip
pip install -e ".[gbdt,dev]"
# 如果有 NVIDIA GPU，请按 CUDA 版本安装 PyTorch；仅 CPU 可用下面这行：
pip install torch "transformers>=4.44,<5" einops
```

> **仅跑 M4a / M4b / M6 需要额外安装两个生信命令行工具（`blastn` 与 NCBI `datasets` CLI）**：
> - **Ubuntu / Debian / OpenI**：
>   ```bash
>   sudo apt-get update && sudo apt-get install -y ncbi-blast+
>   curl -sSL https://ftp.ncbi.nlm.nih.gov/pub/datasets/command-line/v2/linux-amd64/datasets -o datasets
>   chmod +x datasets && sudo mv datasets /usr/local/bin/datasets
>   ```
> - **macOS (Homebrew)**：
>   ```bash
>   brew install blast ncbi-datasets-cli
>   ```

---

### 3.2 逐阶段命令与预期结果自检

#### Step M0：元数据核查与外部轻量数据集准备（约 1 分钟）
```bash
# 1. 核查 HpGP Phase 1 (1,012) 与 NCBI PRJNA529500 (1,240 BioSamples) 对齐情况
python scripts/verify_and_fetch_metadata.py

# 2. 从 Zenodo 拉取轻量外部包（HP_ML 36.6 MB + HpGP BGC 0.19 MB，自动做 MD5 校验）
python scripts/fetch_external_bundles.py

# 3. 清洗生成标准化队列 data/interim/hpml_gc_cohort.tsv (1,362 株) 与 BGC 合并表
python scripts/prepare_external_cohorts.py

# 4. 跑单元测试自检（应看到 6 passed）
PYTHONPATH=src pytest -v
```
- **预期自检点**：
  - `data/interim/metadata_audit_summary.json` 中 `phase1_host_disease_non_missing: 0`、`phase1_unmapped_macro_regions: []`；
  - `data/interim/external_cohort_audit.json` 中 `hpml_clean_rows: 1362`、`hpml_gc_positive: 415`、`hpml_direct_id_overlap_with_hpgp: 0`。

---

#### Step M1：复现 0.934 随机划分 vs 跨大洲 LOCO 坍塌（约 5–10 分钟）
```bash
python scripts/run_gc_baseline.py --n-bootstrap 300 --include-optional
```
- **产出位置**：`outputs/m1_gc_baseline/REPORT.md`、`outputs/m1_gc_baseline/summary.json`
- **预期关键数字**：
  - `stratified` + `combined_no_geo` + `lightgbm`：**AUROC ≈ 0.934**
  - `loco` + `genomic_all` + `lightgbm`/`xgboost`/`hgb`：**AUROC ≈ 0.529–0.548**（亚洲最差域 ≈ `0.330–0.395`）
  - `loco` + `virulence_11`：**AUROC ≈ 0.511–0.530**（经典 11 毒力基因单用接近随机）

---

#### Step M2：地理捷径特征诊断 + 5 类去混淆/DANN-GRL 基线（约 5–8 分钟）
```bash
python scripts/diagnose_and_deconfound.py --n-bootstrap 300
```
- **产出位置**：`outputs/m2_deconfound/REPORT.md`、`outputs/m2_deconfound/continent_shortcut_diagnosis.csv`
- **预期关键数字**：
  - Top 地理捷径特征：`missense_variant`（大洲 ANOVA F ≈ 710.8）；
  - 低混淆跨洲同向特征：`G>T`（F ≈ 0.9, 大洲内 d ≈ +0.515, 一致率 1.00）、`C>A`（F ≈ 1.8, d ≈ +0.467, 一致率 1.00）；
  - 5 类去混淆方法 LOCO 均 ≤ `0.548`，证实不能仅靠后处理算法挽救全基因组汇总表。

---

#### Step M3：8-oxoG 归一化突变谱 LOCO 测试 + `HpRS` 审计（约 5–8 分钟）
```bash
python scripts/m3_hprs_and_mutspec.py --n-bootstrap 300
```
- **产出位置**：`outputs/m3_hprs_mutspec/REPORT.md`
- **预期关键数字**：
  - 26 维 `mutspec_plus_vir11` (`logreg`)：LOCO Overall ≈ **0.550**、Macro ≈ **0.649**（较 530 维 +0.099）、Worst ≈ **0.537**；
  - 17 维 `mutspec_plus_age_sex` (`logreg`)：LOCO Overall ≈ **0.644**、Macro ≈ **0.663**、Worst ≈ **0.599**。

---

#### Step M4b：全量 553 株 NCBI 基因组 `ProkBERT-mini` 逐基因归因 + 出图（CPU 约 25 分钟 / GPU 约 3 分钟）
> **国内下载 HuggingFace 模型加速提示**：执行前先设置镜像环境变量：
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> ```
```bash
# 快速冒烟（仅 200 株，CPU 约 10 分钟）：
# python scripts/m4a_locus_dna_fm.py --max-genomes 200 --model-id neuralbioinfo/prokbert-mini

# 正式全量 553 株逐基因归因 + 生成 fig1~fig3：
python scripts/m4b_perlocus_full554.py --model-id neuralbioinfo/prokbert-mini --n-bootstrap 300
```
- **产出位置**：
  - `outputs/m4b_perlocus_554/REPORT.md`
  - `outputs/m4b_perlocus_554/perlocus_ranking.csv`
  - `outputs/m4b_perlocus_554/perlocus_embeddings_554.npz`（下一步 M5/M6 直接复用！）
  - `outputs/m4b_perlocus_554/figures/fig1~fig3.png`
- **预期关键数字**：
  - 单基因排名 #1 **`hopQII`**（LOCO ≈ **0.592**, Macro ≈ **0.623**, Worst ≈ **0.575**）、#2 **`hopQI`**（≈ **0.552**）、#3 **`mutY_HP0142`**（≈ **0.511**）。

---

#### Step M5：稀疏机制融合 + 嵌套折内零泄漏选位点 + 注意力网络（约 3–5 分钟）
```bash
python scripts/m5_sparse_locus_fusion.py \
  --embeddings-npz outputs/m4b_perlocus_554/perlocus_embeddings_554.npz \
  --ranking-csv outputs/m4b_perlocus_554/perlocus_ranking.csv \
  --n-bootstrap 300
```
- **产出位置**：`outputs/m5_sparse_fusion/REPORT.md`、`outputs/m5_sparse_fusion/figures/fig4~fig5.png`
- **预期关键数字**：
  - 折内嵌套 Inner-LOCO 在 **4/4 折全部自动选出 `hopQII` 第 1**；
  - 纯细菌 `hopq_axis_fm_mutspec` (`logreg_l2`)：LOCO ≈ **0.603** / Macro ≈ **0.653** / Worst ≈ **0.582**；
  - `hopq_axis_fm_mutspec_demo` (`logreg_l2`)：LOCO ≈ **0.682** / AUPRC ≈ **0.483**；
  - `hopq_muty_fm_mutspec_demo` (`hgb`)：Macro ≈ **0.685** / Worst ≈ **0.615**。

---

#### Step M6：DNA 基础模型 vs 蛋白语言模型 `ESM-2-35M` 终极对决（CPU 约 12 分钟 / GPU 约 2 分钟）
```bash
python scripts/m6_dna_vs_protein_fm.py \
  --m4b-npz outputs/m4b_perlocus_554/perlocus_embeddings_554.npz \
  --n-bootstrap 300
```
- **产出位置**：`outputs/m6_dna_vs_protein/REPORT.md`、`outputs/m6_dna_vs_protein/figures/fig6_m6_dna_vs_protein_fm.png`
- **预期关键数字**：
  - `ESM-2-35M` 在 **6/6 核心基因上全面超越 `ProkBERT-mini`**；
  - 纯 3 蛋白 `esm2_hopq_only` (`logreg_l2`)：LOCO ≈ **0.626** / AUPRC ≈ **0.453** / Macro ≈ **0.659**；
  - `esm2_mutspec_demo` (`logreg_l2`)：Overall ≈ **0.681** / AUPRC ≈ **0.486** / **Macro ≈ 0.702** / **Worst ≈ 0.637**；
  - `hybrid_dna_prot_mutspec_demo` (`rf`)：**Macro ≈ 0.712** / ECE ≈ **0.085**。

---

#### （进阶）在 OpenI 启智社区 GPU 节点跑全量 HpGP（1,012 + 255 株）
```bash
# 确保目标盘有 >=15 GB 剩余空间后一键运行：
bash scripts/run_openi_gpu.sh --model-id "neuralbioinfo/prokbert-mini"
```

---

## 4. 核心代码导读：想改算法看哪几个文件？

| 你想做什么二次开发 | 直接改这个文件 | 关键函数 / 类 |
|---|---|---|
| 新增你关心的候选基因位点（如 `babA`/`dupA`/耐药基因） | `scripts/m4a_locus_dna_fm.py` | `HP26695_REPAIR_LOCI` 与 `build_query_locus_panel()` |
| 更换 DNA 或蛋白基础模型（如 `ESM-2 150M` / `DNABERT-2`） | `scripts/m6_dna_vs_protein_fm.py` | `esm_id = "facebook/esm2_t30_150M_UR50D"` |
| 替换/新增表格分类器或防泄漏特征守卫 | `src/hpgp/baselines/virulence_tabular.py` | `build_tabular_model()`、`evaluate_tabular_baseline()` |
| 调整 OOD 划分方式（留一大洲 / 留一亚型 / 聚类 GroupKFold） | `src/hpgp/eval/ood_eval.py` | `make_splits()`、`evaluate_ood_predictions()` |
| 修改多模态门控融合网络或梯度归因审计 | `src/hpgp/models/multimodal_fusion.py` | `MultimodalFusionNet`、`attribute_modalities()` |

---

## 5. 怎么套用到你自己的细菌 / 临床课题？

只要把你的数据整理成一张 **TSV 表格**（哪怕只有几百株菌），满足下面 4 列，就能直接复用本项目全套防泄漏 OOD 评测与 DNA/蛋白基础模型流水线：

1. `Genome_ID`：菌株 ID（如果是 NCBI Assembly 如 `GCA_...`，`datasets` CLI 会自动下载 FASTA）；
2. `macro_region`（或医院/中心/进化簇列名）：用于做 `LOCO` 或 `group_kfold`，**严禁只做随机划分**；
3. 二分类或多分类目标列（如 `gastric_cancer`、`amr_resistant`、`severity`）；
4. 可选的宿主协变量（如 `Age`, `Sex`）与突变谱/毒力特征列。

然后照着 `scripts/run_gc_baseline.py` 和 `scripts/m6_dna_vs_protein_fm.py` 替换 `--cohort` 路径和目标列名即可。

---

## 6. 常见报错与国内网络排错手册（FAQ）

1. **Q：国内机器下载 `ProkBERT-mini` 或 `ESM-2-35M` 卡住/超时怎么办？**  
   **A**：运行前先执行 `export HF_ENDPOINT=https://hf-mirror.com`，或直接使用**路线一（GitHub Actions 云端自带高速海外网络，零代理烦恼）**。
2. **Q：在 GitHub Actions 跑 M5 或 M6 时报错 `no artifact named m4b-perlocus-554-report`？**  
   **A**：每个 Fork 仓库只能下载**自己仓库里跑出来的 Artifact**。请先在自己的 Fork 里跑完一次 `M4b`，把那次运行的 URL 末尾数字填到 M5/M6 的 `m4b_run_id` 输入框里即可。
3. **Q：NCBI E-utilities 偶发 `HTTP Error 429: Too Many Requests` 怎么办？**  
   **A**：NCBI 匿名限速为每秒 3 次请求；重试即可，或在脚本请求 URL 后追加免费的 `&api_key=<你的NCBI_API_KEY>`（限速提升至每秒 10 次）。
4. **Q：为什么我复现时不同随机种子下小数点后第 3 位有 ±0.005 波动？**  
   **A**：Bootstrap 95% CI 采样与树模型/PyTorch 线程调度在不同 CPU 架构（x86 vs Apple Silicon）上存在微小浮点差异，属于正常现象，所有核心结论（如 `ESM-2` 6/6 胜出、530 维 LOCO 坍塌）在 95% CI 范围内完全稳定。
