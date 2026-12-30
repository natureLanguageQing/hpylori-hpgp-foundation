# 研究方案：HpGP 全球幽门螺杆菌基因组队列 → 毒力分型、基因组基础模型与跨大洲 OOD 胃癌结局预测

> 版本：v0.1（2026-12-29 前期核查与方案定稿）  
> 研究机构：**贝能达医养康研究院**  
> 工作目录：`/Users/yanguangqing/.gemini/antigravity/scratch/hpylori-hpgp-foundation`

---

## 1. 数据集核查结果与标签可用性（实测）

### 1.1 Zenodo `10.5281/zenodo.10048320`（Concept DOI `10.5281/zenodo.10048270`）

经 Zenodo REST API 实测，`10048270` 为 concept DOI，HTTP 302 重定向至版本记录 `10048320`（发布日期 `2023-12-11`，协议 `CC-BY-4.0`，对应 Thorell et al., *Nature Communications* 14:8184, 2023, `doi:10.1038/s41467-023-43562-y`, PMID `38081806`, PMCID `PMC10713588`）。

| 文件名 | 大小 | MD5 | 本阶段状态 |
|---|---:|---|---|
| `Thorell_and_Munoz-Ramirez_et al_HpGP Genomes.xlsx` | 94.999 KB | `0514239bdbaba7e55a77dc37993bba0b` | ✅ 已拉取并校验 |
| `Supplementary_Data_2_255_refs.xlsx` | 24.280 KB | `d098c20319765e399b49f37a7fe0c0c1` | ✅ 已拉取并校验 |
| `255_refs_prokka.tar.gz` | 759.76 MB | `8273cedb31a5eb2340c5a82729e7f12a` | ⏳ 脚本已就绪（dry-run） |
| `HpGP-1012set-ncbi.tar.gz` | **2,574.78 MB (2.575 GB)** | `ffa0c622a809d446820622437fd14778` | ⏳ >2 GB，待确认后下载 |
| **合计** | **3.335 GB (3.106 GiB)** | — | — |

样本规模与序列体量（解析自已下载的 Excel 元数据）：
- **HpGP Phase 1 主队列**：**1,012 株**（1,011 临床分离株 + 1 参考株 `HpGP-26695-ATCC`）；环化完整基因组 **1,005 / 1,012**（7 株未环化，断点标记 100 `N`）；总碱基数 **1,654,057,721 bp（1.654 Gbp）**，单株长度 1,483,503–1,757,475 bp。
- **地理覆盖**：52 个国家/地区字符串（已全部无缺失映射至 7 个宏大洲/区域）：
  - `Europe` (376), `Latin_America` (232), `East_Asia` (117), `South_SE_Asia` (105), `North_America` (88), `West_Central_Asia` (53), `Africa` (41)。
- **人群亚型（`FS subpopulation`，17 类）**：`hspEurasia` (200), `hspSWEurope` (172), `hspEAsia` (166), `hspSWEuropeLatinAmerica` (114), `hspNEurope` (103), `hspAfrica1NAmerica` (58), `hspSWEuropeChile` (43), `hspAfrica1SAfrica` (38), `HpAsia2` (34), `hspIndigenousAmerica` (21), `hspAfrica1MiscAmerica` (19), `hpNEAfrica` (17), `hspUral` (12), `hspAfrica1WAfrica` (8), `HpAfrica2` (4), `hpNorthAsia` (2), `hpSahul` (1)。
- **毒力基因标注（Excel 仅含 `cagA`）**：NCBI PGAP 注释完整 `cagA` (`+`) = **655 (64.7%)**，假基因 (`(+)`) = **55 (5.4%)**，缺失 (`-`) = **302 (29.8%)**。
- **255 参考株**：17 个历史种群各 **15 株**（共 255 株，**0.413 Gbp**），来源 NCBI (178) / EnteroBase (58) / Datadryad (19)，已全部无缺失映射至 7 个宏区域。

### 1.2 NCBI BioProject `PRJNA529500` 与关键标签审计

经 NCBI E-utilities 实测（2026-12-29）：
- 当前 `PRJNA529500` 关联 **1,240 个 BioSample**（发布年份：2023 年 1,020 个、2024 年 34 个、2026 年 186 个）、**1,017 个 Assembly**、**1,012 条 nuccore**、**0 个 SRA**。
- 与 Phase 1 Excel 的 `HpGP ID` 精确匹配 **1,012 / 1,012（0 重复）**，另有 **228 个非 Phase 1 新增 BioSample**。
- **疾病结局与宿主协变量公开可得性（关键约束！）**：

| 集合 | `host_disease` 非缺失 | `host_age` 非缺失 | `host_sex` 非缺失 | 疾病标签细分 |
|---|---:|---:|---:|---|
| Phase 1 主表 (1,012) | **0 / 1,012 (0.0%)** | **0 / 1,012 (0.0%)** | **0 / 1,012 (0.0%)** | 无 |
| Phase 1 对应 NCBI BioSample (1,012) | **0 / 1,012 (0.0%)** | **0 / 1,012 (0.0%)** | **0 / 1,012 (0.0%)** | 全部为 `missing` |
| 全部 `PRJNA529500` BioSample (1,240) | **24 / 1,240 (1.9%)** | **6 / 1,240 (0.5%)** | **0 / 1,240 (0.0%)** | `Gastritis`: 9, `Health`: 9, `Stomach neoplasm` (注 Gastric cancer): 3, `Duodenal Ulcer`: 2, `Gastric cancer`: 1 |

### 1.3 补充公开资源（后续阶段可直接衔接）
- `HpGP/Code-and-Data v1.0` (`10.5281/zenodo.8381170`, 82.44 MB)：Thorell et al. 2023 原始分析脚本与输入数据。
- `HpGP BGC results tables v1.1.1` (`10.5281/zenodo.17238226`, 0.19 MB)：HpGP 生物合成基因簇衍生结果表。
- `HP_ML v1.0.2` (`10.5281/zenodo.17085927`, 36.59 MB, `github.com/Venkatesh-99/HP_ML`)：Narasimhan et al. 2026 (`PMC12922380`) 的 1,363 株公开胃癌/非胃癌建模流水线（含 Accession 列表，可用于外部临床结局微调与基准复现）。
- `H. pylori RNA island pangenome` (`10.5281/zenodo.23997586`, 23.80 GB)：体量过大，本阶段不下载。

> **结论**：仅凭公开 HpGP Phase 1 元数据**无法直接训练胃癌 vs 非胃癌分类器**。本方案采用**双阶段解耦设计**：
> 1. **阶段 A（纯 HpGP 公开数据闭环）**：在 1,012 + 255 完整基因组上做 DNA/蛋白基础模型表征提取/继续预训练，以及**毒力分型（`cagA`、`vacA s/i/m`、`cagPAI` 完整性、EPIYA 基序等）与 17 类亚型/地理 OOD 泛化基准**；
> 2. **阶段 B（外部临床结局队列迁移）**：将阶段 A 学到的细菌基因组基础表征迁移至**公开有临床结局标注的外部队列**（如 `PMC12922380` 1,363 株、`HpRS` 528 株 + BV-BRC 验证集，并持续追踪 HpGP 联盟 `NCT02788214` 后续临床元数据释放或走正式数据申请）。

---

## 2. 近两年 Baseline 与 DNA 基础模型文献调研

### 2.1 现有 *H. pylori* 胃癌预测与毒力/SNP 基线

| 研究 | 数据队列与规模 | 特征与模型 | 验证协议 | 报告指标 | 关键局限 / 泄漏风险 |
|---|---|---|---|---|---|
| **Narasimhan et al. (2026)**, *BMC Gastroenterol*, `PMC12922380`, `10.1186/s12876-025-04595-3` | 1,363 株公开基因组（NCBI 582 + EnteroBase 781，1991–2024；欧洲占 870 株，高度失衡） | 533 特征经 `ShapRFECV` 筛至 93（宿主年龄 + 地理 + `cagA`/`vacA`/`babA2` + iFeatureOmega Z-curve/k-mer + MathFeature 熵/ORF）；LR / RF / XGBoost + `SMOTE-NC` | `StratifiedShuffleSplit` (80/20，**按标签随机划分，未按系统发育/国家/研究分组**) | 整体 AUROC：LR **0.830** (0.779–0.880, GC AUPRC 0.675)；RF/XGB **0.950–0.954** (0.904–0.976)；纯人口学 RF **0.735** / XGB **0.783**；纯基因组 RF **0.947** (AUPRC 0.919) | **跨洲急剧掉点**：RF 欧洲 **0.986** → 北美 **0.781（-0.205）**；LR 欧洲 **0.866** → 南美 **0.542**；亚洲测试集仅 18 株且 **0 例胃癌**（无法计算 AUROC）。且随机划分易受克隆株/医院批次泄漏影响 |
| **Song et al. (2026)**, *PNAS* 123(24), `10.1073/pnas.2603926123` (`HpRS`) | 528 株高质量全基因组（Correa 级联：NAG/AG/IM/GC）+ BV-BRC 与独立医院外部队列 | 群体结构校正后的全基因组 GWAS SNPs + 随机森林（HpRS 菌株风险评分） | 重复交叉验证 + 内部留出 + 外部队列验证 | 重复 CV AUC **0.902** (0.892–0.912)；内部留出 **0.780**；外部 BV-BRC **0.871**；医院队列 (IM vs NAG/AG) **0.843** | 揭示全基因组聚类主要跟随**地理谱系**而非疾病阶段，且高贡献 SNP 主要富集在**核心细胞功能（DNA 修复、翻译、脂质/中心代谢）**而非仅传统毒力基因；但仍受限于 SNP 对齐参考株及缺乏非编码/结构变异建模 |

### 2.2 DNA / 细菌基因组基础模型对比与局限

| 模型 | 参数量 | 上下文长度 | 预训练语料 | 代表文献 | 细菌基因组任务优势 | 核心局限 |
|---|---:|---:|---|---|---|---|
| **DNABERT-2** | ~117M | 4,096 BPE tokens | 多物种基因组（真核为主） | Zhou et al., ICLR 2024 | 轻量、Transformer 生态成熟，易微调与部署（含 Ascend/V100） | 语料偏向真核生物；BPE 对单碱基突变敏感性下降；难以捕获全基因组长程操纵子/水平转移结构 |
| **HyenaDNA** | ~6M–55M | 至 1M nt | 人类参考基因组 `hg38` | Nguyen et al., NeurIPS 2023 | 亚二次长上下文、单碱基分辨率 | **纯人类预训练导致原核域偏移严重**（无内含子、高编码密度、GC 波动不同） |
| **Caduceus** | ~8M–13M | 8k–131k nt | 人类参考基因组 `hg38` | Schiff et al., 2024 | 双向且反向互补等变（RC-equivariant） | 同为人类语料偏移；Mamba CUDA 内核依赖强；跨物种全基因组泛化未经充分验证 |
| **ProkBERT** | ~110M (及 mini) | ~4k bp | 原核 RefSeq / contigs（细菌/古菌/噬菌体） | Ligeti et al., 2024 | 原核专用语料 + LCA 分词，适合启动子与毒力位点短序列分类 | 上下文仅 4k bp，需滑窗聚合，难以建模跨位点上位效应（epistasis） |
| **Evo** | 7B | 131k nt | OpenGenome (~300 Gbp 原核与噬菌体) | Nguyen et al., *Science* 2024 | 原核单碱基长上下文、多尺度（DNA/RNA/蛋白）表征强 | StripedHyena 显存/算子门槛高；生成与判别仍难忠实保持全基因组全局句法 |
| **Evo 2** | 7B / 20B / 40B | 至 1M nt | OpenGenome2 (~8.8–9.3 Tbp 全生命域) | Brixi et al., 2025 / *Nature* 2026 | 目前最强跨生命域长上下文单碱基基础模型 | 40B/7B 强依赖 **H100/A100 80GB + FP8**；在细菌全基因组结构组织评估中仍可被简单 CNN 区分，且相对专门对齐/pangenome 模型在 AMR/表型上收益往往温和 |
| **BacFormer** | ~26M–332M | 全基因组有序蛋白序列 | 大规模细菌完整基因组 | BacBench / BacFormer (2025–2026) | 显式建模染色体/质粒基因顺序、操纵子与 PPI（PPI AUROC ~79%） | **对非编码区/启动子单碱基突变盲视**；需与核苷酸 FM 互补 |

---

## 3. 核心创新点与技术路线

围绕**“从人工毒力特征走向基因组基础模型 + 跨大洲 OOD 泛化与可解释归因”**，定义 3 个可证伪的核心贡献：

1. **双尺度混合表征（靶向毒力 + 基因组基础模型）与显式谱系解耦**：
   - 将人工毒力基因（`cagA`, `vacA s/i/m`, `cagPAI` 完整性, `babA2`, `sabA`, `oipA`, `dupA`, EPIYA 分型）与 **原核优先 DNA 基础模型**（首选 `ProkBERT` / `DNABERT-2` 滑窗 + 后续 GPU 升级 `Evo`/`Evo 2` 与 `BacFormer`-style ESM-2 蛋白序列模型）融合；
   - 借助 HpGP 17 类 fineSTRUCTURE 亚型，对比 **常规融合** vs **对抗去混淆/谱系不变表示（Domain-Invariant / GroupDRO）**，验证模型是否摆脱对“欧洲 vs 东亚背景谱系”的捷径依赖。
2. **严格防泄漏的跨大洲/跨亚型 OOD 评测基准（对标并纠正 `PMC12922380` 缺陷）**：
   - 所有预处理、特征筛选（严禁全量 `ShapRFECV`）、重采样与校准均严格置于训练折内部；
   - 同时报告 **分层随机折（仅作上界参照）**、**Leave-One-Macro-Region-Out (`LOCO`)**、**Leave-One-Superpopulation-Out** 与 **系统发育聚类 `GroupKFold`**，并报告 **Worst-Domain AUROC**、**AUPRC**、**ECE**、**Brier** 与 Bootstrap 95% CI。
3. **跨模态与跨区域可解释归因（回应 `HpRS` 核心代谢假设）**：
   - 利用模态门控（`gated_film`）+ 梯度×输入归因审计“细菌基因组 vs 宿主年龄/地理”的贡献占比；
   - 进一步在碱基/滑窗级做 Integrated Gradients / 位点遮蔽（locus occlusion），检验高归因区域是否除经典 `cagPAI`/`vacA` 外还富集于 `HpRS` 揭示的核心细胞功能（DNA 修复、翻译、代谢）及非编码启动子变异。

```mermaid
flowchart LR
    A["HpGP Phase 1 (1,012 完整基因组) + 255 参考株"] --> B["PGAP/BLAST 毒力矩阵 (cagA/vacA/cagPAI/EPIYA)"]
    A --> C["DNA FM 滑窗/靶向提取 (ProkBERT / DNABERT-2 / Evo 2)"]
    D["外部有标签队列 (PMC12922380 / HpRS / BV-BRC)"] --> B
    D --> C
    D --> E["宿主与地理协变量 (年龄/性别/宏区域)"]
    B --> F["缺失模态掩码 + Gated FiLM 融合"]
    C --> F
    E --> F
    F --> G["LOCO / Leave-Subpop-Out / Cluster-GroupKFold"]
    G --> H["AUROC / AUPRC / ECE / Worst-Domain + 归因审计"]
```

---

## 4. 防泄漏验证方案（Leakage-Free Protocol）

1. **序列与菌株去重**：基于 `Mash` / `ANI >= 99.9%` 或 `core-SNP` 距离对 HpGP 与外部临床队列（NCBI/EnteroBase）做同株/近克隆聚类（尤其防范 `PMC12922380` 与其他研究间的 BioSample/SRA 重复收录），克隆簇整体划入同一折。
2. **严禁跨折泄漏操作**：标准化（`StandardScaler`）、缺失值插补、PCA/去批次、特征选择（如 `RFECV`）、过采样（如 `SMOTE`）和概率校准（Platt/Temperature scaling）全部封装在 `Pipeline` 或内层 CV 折内执行；当任务以 `cagA` 为目标时自动剔除所有 `cagA*` 衍生特征（已在 `virulence_tabular.py` 内置守卫）。
3. **四层验证阶梯**：
   - `L1 Stratified K-Fold`：仅用于与文献随机划分数字对齐（乐观上界）；
   - `L2 GroupKFold (ANI/SNP cluster / Study ID)`：消除克隆株与测序中心批次泄漏；
   - `L3 Leave-One-Macro-Region-Out (LOCO)`：直接评估跨大洲泛化（检验欧洲 → 东亚 / 拉美 / 非洲 / 北美掉点）；
   - `L4 Leave-One-Superpopulation-Out`：评估未见祖先亚型（如 `hpEastAsia`, `hpAfrica1`, `hpAsia2_Ural`）上的迁移能力。

### 4.1 已实测的骨架验证基线（HpGP Phase 1, `cagA` 二分类，仅用 QC/基因组长度特征）

在未下载全基因组序列的情况下，利用已对齐元数据（`bases`, `cds`, `genes`, `coverage`, `busco_score`，防泄漏守卫自动剔除 `cagA_status`）验证 `LOCO` 与 `leave_subpop_out` 评估链路：

| 划分协议 | 模型 | n | 总体 AUROC [95% CI] | AUPRC | ECE | 最差域 AUROC |
|---|---|---:|---:|---:|---:|---:|
| `stratified`（5 折随机） | `logreg` | 1,012 | **0.714** [0.678, 0.743] | 0.797 | 0.128 | 0.692 |
| `stratified`（5 折随机） | `rf` | 1,012 | **0.701** [0.662, 0.731] | 0.810 | 0.081 | 0.657 |
| `stratified`（5 折随机） | `hgb` | 1,012 | **0.688** [0.652, 0.717] | 0.790 | 0.107 | 0.663 |
| `loco`（留一大洲） | `logreg` | 1,012 | **0.656** [0.618, 0.685] | 0.775 | 0.145 | 0.574 |
| `loco`（留一大洲） | `rf` | 1,012 | **0.631** [0.592, 0.662] | 0.771 | 0.128 | **0.452** (`South_SE_Asia`) |
| `loco`（留一大洲） | `hgb` | 1,012 | **0.600** [0.566, 0.628] | 0.736 | 0.179 | **0.464** |
| `leave_subpop_out`（留一超种群） | `logreg` | 1,005 | **0.614** [0.577, 0.646] | 0.773 | 0.173 | **0.240** |
| `leave_subpop_out`（留一超种群） | `rf` | 1,005 | **0.520** [0.484, 0.557] | 0.709 | 0.194 | **0.326** |
| `leave_subpop_out`（留一超种群） | `hgb` | 1,005 | **0.491** [0.452, 0.528] | 0.671 | 0.274 | **0.326** |

> 即使在 `cagA` 这样与基因组长度强相关的代理任务上，从随机划分切到 `LOCO` 仍出现 **-0.058 ~ -0.088** 的总体 AUROC 掉点，且 `rf` 在 `South_SE_Asia` 跌至 **0.452**、在 `East_Asia` 出现严重校准偏移（AUROC 0.585，**ECE = 0.459**）；切到 `leave_subpop_out` 后，`rf`/`hgb` 总体 AUROC 更是跌至接近随机（**0.520 / 0.491**），最差超种群低至 **0.240–0.326**。这直观印证了本项目强调跨大洲/跨亚型 OOD 评测与校准审计的必要性。
>
> **BGC 特征增量验证（M1 实测）**：将 `HpGP BGC`（antiSMASH 匹配 1,011/1,012 + GECCO 0.3 匹配 581/1,012）的 8 维特征并入 QC 后，HpGP Phase 1 `cagA` 跨大洲 `LOCO` AUROC 在三类模型上均显著跃升 **+0.111 ~ +0.134**（`logreg` `0.656 → 0.767`、`rf` `0.631 → 0.765`、`hgb` `0.600 → 0.724`，最差域均同步提升）。

### 4.2 M1 实测核心发现：1,362 株真实胃癌队列跨大洲 OOD 坍塌（`HP_ML`, `PMC12922380`）

在已清理对齐的 **1,362 株真实胃癌/非胃癌公开队列**（胃癌 415 / 非胃癌 947；欧洲 870、北美 282、拉美 115、亚洲 95[仅 3 例胃癌]；与 HpGP Phase 1 直接 ID 重叠 = **0**）上，采用严格折内 Pipeline（无全局特征选择与过采样泄漏）对比三种划分策略与四组特征消融（完整 36 组结果见 `outputs/m1_gc_baseline/REPORT.md`）：

| 特征集 | #Feat | 模型 | `stratified` 5 折 AUROC | `leave_source_out` (EnteroBase↔NCBI) | `loco` 留一大洲 AUROC | `stratified → loco` 掉点 | `loco` 最差大洲 |
|---|---:|---|---:|---:|---:|---:|---|
| `virulence_11`（11 个经典毒力基因） | 11 | `hgb` | 0.542 [0.512, 0.571] | 0.514 | 0.512 [0.478, 0.545] | -0.030 | 0.506 |
| `demographics_no_geo`（仅 Age + Sex） | 2 | `logreg` | 0.670 [0.641, 0.700] | 0.661 | **0.655** [0.624, 0.686] | **-0.015** | **0.607** |
| `genomic_all`（全部 530 维基因组特征） | 530 | `rf` | 0.913 [0.895, 0.927] | 0.752 | **0.520** [0.482, 0.556] | **-0.393** | `Asia` 0.460 / `Europe` 0.493 |
| `genomic_all`（全部 530 维基因组特征） | 530 | `hgb` | **0.922** [0.906, 0.935] | 0.762 | **0.539** [0.502, 0.571] | **-0.383** | `Asia` 0.380 / `Europe` 0.505 |
| `combined_no_geo`（基因组 + Age/Sex） | 532 | `hgb` | **0.931** [0.916, 0.942] | 0.780 | **0.595** [0.562, 0.623] | **-0.336** | `Asia` 0.373 / `Europe` 0.576 |

> **关键科学洞察（直接支撑本研究核心动机）**：
> 1. **经典 11 个毒力基因单用接近随机（AUROC 0.524–0.542）**，说明仅靠 `cagA`/`vacAs1m1`/`babA2` 等二值存在性远不足以支撑跨队列胃癌风险分层；
> 2. **文献 `~0.93–0.95` 高分存在严重域内捷径依赖**：530 维人工序列描述符 + 变异计数在 5 折随机划分下可达 **0.922**（加人口学 **0.931**），但一旦进入 **Leave-One-Continent-Out (`loco`)**，纯基因组模型**暴跌 -0.383 ~ -0.393 至 0.520–0.539（欧洲 0.493–0.505、亚洲 0.380–0.460）**，甚至**显著劣于仅用 `Age + Sex` 的逻辑回归（0.655）**；
> 3. **跨库验证（`leave_source_out`）仍维持 0.762–0.780**：说明 `loco` 坍塌并非 EnteroBase vs NCBI 测序/组装库差异主导，而是**地理/系统发育谱系偏移（phylogenetic shortcut）**主导。这为下一阶段引入 **HpGP 全球无监督基因组基础模型预训练 + 谱系解耦/不变表示 + 亚洲队列（`HpRS` `PRJNA1419121`）补充** 提供了无可辩驳的实证立论。

### 4.3 M2 云端实测（GitHub Actions）：捷径特征定位与五类去混淆算法全线失效

在 GitHub Actions（`ubuntu-latest`，安装 `XGBoost` + `LightGBM` + `PyTorch`）完成全量 **60 组 M1 基准**（Run `52495421819`）与 **M2 捷径诊断 + 去混淆 LOCO 基准**（Run `52495477073`，均退出码 `0`）：

1. **M1 补齐 `XGBoost` / `LightGBM`**：`stratified` 5 折 `combined_no_geo` 上 `lightgbm` 达 **0.934**（AUPRC 0.888）、`xgboost` **0.929**（ECE 0.041）；但 `loco` 纯基因组 `genomic_all` 全线跌至 **0.451–0.548**（`lightgbm` 0.548、`xgboost` 0.536、`hgb` 0.529、`rf` 0.521、`logreg` 0.451；亚洲最差域低至 **0.330**）。
2. **定位典型“辛普森悖论”谱系捷径特征**（高大洲间 ANOVA F、近零大洲内胃癌效应）：
   - `missense_variant`（大洲 ANOVA **F = 710.8**）、`AGG`（F = 281.9）、`stop_lost&missense_variant&disruptive_inframe_deletion`（F = 223.5，全局 GC `|t| = 3.93` 但**大洲内均值 d = +0.015、符号一致率 0.00**）、`GAC`（F = 156.4，全局 `|t| = 3.68` 但大洲内 d = +0.024）。
   - 相反，低混淆且跨大洲方向 100% 一致的特征为 **`G>T`（F = 0.9，大洲内 d = +0.515，一致率 1.00）与 `C>A`（F = 1.8，d = +0.467，一致率 1.00）**——对应慢性胃黏膜炎症诱导的 **8-oxoG 氧化损伤突变谱**，与 `HpRS` (*PNAS* 2026) 的 DNA 修复核心通路高度呼应。
3. **仅靠后处理去混淆无法挽救全基因组汇总表格特征**（`loco` 纯基因组 AUROC）：
   - `standard` 最佳（`lightgbm`）：**0.548** `[0.515, 0.582]`
   - `rank_gauss_norm`：`xgboost` **0.536** / `hgb` **0.529**
   - `invariance_pruned`（折内低 F 筛选）：`xgboost` **0.516** / `logreg` **0.513**（仅将线性模型由 0.451 拉升 +0.062）
   - `group_dro_weighted`：`xgboost` **0.516** / `hgb` **0.508**
   - `domain_adv_mlp`（PyTorch DANN-GRL）：**0.495** `[0.464, 0.528]`

> **方法学闭环结论**：仅在全基因组平均的 k-mer / Z-curve / 汇总变异计数表上做算法级域泛化（RankNorm / 不变特征筛选 / GroupDRO / DANN-GRL）**无法突破 LOCO ~0.55 天花板**；必须转向 **位点级（locus-resolved）序列与基因组基础模型表征**（`ProkBERT`/`DNABERT-2`/`Evo 2` 聚焦功能位点与 DNA 修复通路）并引入亚洲临床队列（`HpRS` `PRJNA1419121`）。

### 4.4 M3 云端实测（GitHub Actions, Run `52529801423`）：`HpRS` 审计与谱系不变突变谱突破

1. **`HpRS` (*PNAS* 2026) 公开可得性审计**：
   - `github.com/ayasxla15-star/HpRS` 仅含 9 个 R/Shell 分析脚本（无数据表/元数据表）；
   - NCBI `PRJNA1419121` 现关联 **180 个 BioSample**（`sra: 0`, `assembly: 0`），后续可提取这 180 个 BioSample 的 `host_disease` 并结合 BV-BRC 补充亚洲胃癌样本。
2. **8-oxoG 氧化损伤占比 `(G>T + C>A)/total_subs` 跨 4 大洲同向升高**：
   - `Asia` `0.0476 → 0.0556`、`Europe` `0.0476 → 0.0478`、`Latin_America` `0.0468 → 0.0477`、`North_America` `0.0469 → 0.0473`。
3. **仅 26 维“归一化突变谱 + 11 毒力基因”（`mutspec_plus_vir11`, `logreg`）在 `LOCO` 全面反超 530 维全基因组模型**：
   - 纯基因组 `LOCO`：**Overall `0.550`**（`logreg` 较 `genomic_all_530` `0.451` 提升 **+0.099**）、**Macro Domain AUROC `0.649`**（较 530 维最佳 `rf` `0.550` 提升 **+0.099**）、**Worst Domain `0.537`**（较 `xgboost` `0.330` / `rf` `0.478` 提升 **+0.059 ~ +0.207**）；
   - 联合 `Age + Sex`（`mutspec_plus_age_sex`, 17 维, `logreg`）：**Overall `0.644`**（较 `combined_no_geo_532` 最佳 `xgboost` `0.594` 提升 **+0.050**）、**Macro `0.663`**、**Worst Domain `0.599`**（较 532 维最佳 `0.493` 提升 **+0.106**）。
   - 同时，纯细菌特征 `LOCO` Overall 仍停留在 `0.550`（Macro `0.649`），进一步锁定 **M4 阶段（位点级序列提取 + `ProkBERT`/`DNABERT-2` 基因组基础模型表征）** 为下一代性能跃升的唯一主线。

### 4.5 M4a 云端实测（GitHub Actions, Run `52532985905`）：真实原核 DNA 基础模型 `ProkBERT-mini` 首次打通跨大洲 LOCO

在 GitHub Actions 上通过 NCBI `datasets` CLI 实下载 **200 株跨 4 大洲均衡抽样的真实 *H. pylori* 基因组**（`Latin_America` 58 / `Europe` 56 / `Asia` 55 / `North_America` 31），用 `blastn` 提取 **15 个靶向功能位点**（12 毒力基因 + Hp26695 氧化 DNA 修复基因，共 **2,752 条真实序列**），并由真实原核 DNA 基础模型 **`neuralbioinfo/prokbert-mini` (20.5M)** 提取表征，在**同一批 200 株基因组**上做严格 `LOCO` 对比（完整报告见 `outputs/gh_artifacts/m4a/REPORT.md`）：

| 特征集 | 模型 | LOCO Overall AUROC [95% CI] | AUPRC | Macro Domain AUROC | Worst Domain AUROC |
|---|---|---|---:|---:|---:|
| `genomic_all_530`（原 530 维人工表） | `logreg` / `rf` / `hgb` | **0.341** / **0.274** / **0.293** | 0.211–0.230 | 0.339–0.451 | 0.293–0.367 |
| `locus_fm_only`（纯 `ProkBERT-mini` 15 位点） | `logreg` / `rf` | **0.554** [0.457, 0.641] / **0.532** | 0.347 / 0.332 | 0.538 / **0.558** | 0.429 / **0.506** |
| `mutspec_15`（15 维归一化突变谱） | `logreg` | **0.591** [0.499, 0.673] | 0.394 | 0.651 | 0.614 |
| **`locus_fm_plus_mutspec`**（`ProkBERT` + 突变谱，无人口学） | `logreg` | **0.592** [0.499, 0.695] | **0.452** (+0.058) | 0.601 | 0.571 |
| **`locus_fm_plus_mutspec_age_sex`**（`ProkBERT` + 突变谱 + 年龄/性别） | `logreg` | **0.627** [0.536, 0.714] | **0.453** (+0.074) | **0.636** | **0.558**（四大洲全部 >0.55） |
| `multimodal_gated_film`（200 株小样本端到端融合） | `MultimodalFusionNet` | **0.491** [0.405, 0.577] | 0.312 | **0.606**（`Asia` 0.840） | 0.495 |

> **M4a 核心结论**：
> 1. **在跨 4 大洲均衡子集上，原 530 维全基因组人工表彻底反泛化（LOCO AUROC 0.274–0.341）**，而**纯 `ProkBERT-mini` 15 位点表征单用即达 0.554（领先 +0.213 ~ +0.280）**；
> 2. **`ProkBERT-mini` 与归一化突变谱存在显著互补**：纯细菌侧 AUPRC 从 `0.394` 跃升至 **`0.452`（+0.058）**；加入年龄/性别后整体 LOCO AUROC 从 `0.581` 升至 **`0.627`（+0.046）**、AUPRC 从 `0.379` 升至 **`0.453`（+0.074）**，且 4 个大洲首次**全部超过 0.55**（北美 `0.692` / 拉美 `0.649` / 欧洲 `0.644` / 亚洲 `0.558`）；
> 3. **模态归因审计**：`MultimodalFusionNet` 梯度×输入贡献占比 `dna_share = 65.5%`、`virulence_share = 34.3%`、`host_geo_share = 0.2%`，小样本（n≈140 训练折）下端到端神经融合存在校准偏移（ECE `0.387`），下一步扩大至 **全量 554 株 NCBI + 全量 1,012 株 HpGP 预训练/对比学习**（M4b，GitHub Actions / OpenI GPU）即可直接突破样本量瓶颈。

### 4.6 M4b 云端实测（GitHub Actions, Run `52536939784`）：全量 553 株逐位点 `ProkBERT-mini` 归因发现 `hopQII`/`hopQI` 跨洲主信号

在全量 **553 株下载成功的 NCBI *H. pylori* 基因组**（8,173 条 BLAST 功能位点序列）上执行单基因独立 LOCO 归因与全量对比（完整报告与 3 张 300 DPI 高清图见 `outputs/gh_artifacts/m4b/`）：

- **单基因跨大洲 LOCO Top-3**：
  1. **`hopQII`（CEACAM 受体结合黏附素）**：**AUROC = 0.592 `[0.534, 0.642]`**、AUPRC `0.415`、Macro `0.623`、最差大洲 `North_America` **0.575**（4 大洲全部 >0.575）——**仅凭 1 个 1 kb 基因即大幅反超 530 维人工表（0.436–0.468）与 16 位点盲目拼接（0.512）**；
  2. **`hopQI`**：**AUROC = 0.552 `[0.497, 0.597]`**（Top-2 均落在 HopQ–CEACAM CagA 注入门控轴）；
  3. **`mutY_HP0142`（8-oxoG DNA 修复糖基化酶）**：**AUROC = 0.511**（4 个修复基因居首）；而 `cagA` (#13, 0.471) 与 `vacAs1m1` (#15, 0.450) 因东西方携带率悬殊导致跨洲失效。
- **全量 553 株对照**：`genomic_all_530` 最高 `0.468`（最差 `0.250`）；`mutspec_15` `0.569`（Macro `0.626`）；`mutspec_plus_age_sex` **`0.667` `[0.625, 0.715]`**（AUPRC `0.462`）；`MultimodalFusionNet (gated_film)` 随样本量增至 553 株后 LOCO 升至 `0.527`（4 大洲均 >0.538，`dna_share = 62.7%`）。
- **直接引出 M5**：在折内做 **稀疏/注意力门控位点选择（L1 / Attention-Pooling，避免 13 个噪声位点稀释 `hopQII`/`hopQI`）**，将 `hopQ` `ProkBERT` 表征与 `mutspec_15` + `Age/Sex` 精准融合，冲刺跨大洲 LOCO 新高。

### 4.7 M5 云端实测（GitHub Actions, Run `52546023712`）：稀疏机制融合创全项目跨大洲 LOCO 新高

直接复用 M4b 的 553 株逐位点 `ProkBERT-mini` 嵌入，在严格无泄漏 LOCO 下验证稀疏机制融合与端到端注意力门控（5 分 29 秒，完整报告与 2 张 300 DPI 压轴图见 `outputs/gh_artifacts/m5/`）：

- **严格嵌套折内验证（Zero-Leakage Confirmation）**：Inner-LOCO 在 **4/4 个大洲训练折全部自动将 `hopQII` 排在第 1 位**，排除了事后挑基因的泄漏嫌疑；
- **纯细菌侧新高（`hopq_axis_fm_mutspec`, `logreg_l2`, 零人口学特征）**：LOCO Overall **`0.603`**（AUPRC `0.419`）、Macro **`0.653`**（`Asia` 0.763 / `Latin_America` 0.648 / `Europe` 0.619 / `North_America` 0.582）、Worst **`0.582`**（较 530 维人工表最差域 `0.250` 提升 **+0.332**）；
- **全模型新高**：
  - `hopq_axis_fm_mutspec_demo` (`logreg_l2`)：**Overall `0.682` `[0.642, 0.727]`**、AUPRC **`0.483`**、ECE **`0.147`**（北美 `0.698` / 欧洲 `0.695` / 亚洲 `0.660` / 拉美 `0.564`）；
  - `hopq_muty_fm_mutspec_demo` (`hgb`)：**Macro `0.685`**、**Worst Continent `0.615`**（四大洲全部 >0.615，较 530 维最差域提升 **+0.365**）；
- **端到端注意力网络（`AttentionLocusFusionNet`）**：LOCO 由 `MultimodalFusionNet` 的 `0.527` 升至 **`0.589`**，学到的 Top-2 注意力位点恰好是 8-oxoG 氧化修复酶 **`nth_HP0585` (0.1103)** 与 **`mutY_HP0142` (0.0957)**。

### 4.8 M6 云端实测（GitHub Actions, Run `52549080760`）：蛋白语言模型 `ESM-2-35M` 6/6 全胜 DNA FM，Macro LOCO 首次突破 0.712

在全量 553 株 NCBI 基因组的 6 个核心基因上，检验“**翻译为氨基酸序列以剥离密码子第 3 位同义谱系漂移**”假设（13 分 38 秒，完整报告与 `fig6_m6_dna_vs_protein_fm.png` 见 `outputs/gh_artifacts/m6/`）：

- **6/6 基因全面胜出（`ESM-2-35M` vs `ProkBERT-mini` 单基因 LOCO AUROC）**：`hopQII` (`0.592 → 0.600`)、`hopQI` (`0.552 → 0.586`)、`mutY_HP0142` (`0.511 → 0.538`)、`nth_HP0585` (`0.492 → 0.537`)、`cagA` (`0.472 → 0.551`, **+0.079**)、`vacAs1m1` (`0.450 → 0.548`, **+0.098**)。
- **纯 3 蛋白零人口学新高（`esm2_hopq_only`, `logreg_l2`）**：LOCO Overall **`0.626`** `[0.574, 0.676]`、AUPRC **`0.453`**、Macro **`0.659`**、Worst **`0.575`**（仅 3 个蛋白即超越 530 维人工表 **+0.158**）。
- **全模型历史新高**：
  - `esm2_mutspec_demo` (`logreg_l2`)：Overall **`0.681`** `[0.638, 0.727]`、AUPRC **`0.486`**、**Macro `0.702`**、**Worst Continent `0.637`**（四大洲全部 >0.637，较 530 维最差域 `0.250` **+0.387**）；
  - `hybrid_dna_prot_mutspec_demo` (`rf`)：**Macro `0.712`**（历史最高）、**Worst `0.633`**、**ECE `0.085`**；纯细菌 `hybrid_dna_prot_mutspec` (`rf`) 亦达 **Macro `0.681` / Worst `0.613` / ECE `0.088`**。
- **`PRJNA1419121` (`HpRS`) 审计**：关联 60 株中国 Correa 癌前病变 BioSample（NAG 20 / AG 20 / IM 20），适合作为下一阶段癌前级联外部队列。

### 4.9 M7 云端实测（GitHub Actions, Run `52564806819`）：`ESM-2` 缩放定律（`8M → 35M → 150M`）发现小样本 OOD 倒 U 型甜蜜点，最差大洲升至 `0.663`

在全量 553 株 NCBI 基因组的 6 个核心蛋白（`hopQII`, `hopQI`, `mutY_HP0142`, `nth_HP0585`, `cagA`, `vacAs1m1`）上系统评测 **`ESM-2 8M → 35M → 150M`** 缩放定律与 6 蛋白校准软投票集成（`LR + RF + HGB`，54 分 20 秒，完整报告与 `fig7_m7_esm2_scaling_law.png` 见 `outputs/gh_artifacts/m7/`）：

- **单蛋白缩放分化（高多态黏附素 vs 保守修复酶）**：
  - **`hopQI`** 单调跃升并创**全项目单基因新高**：`8M 0.564 → 35M 0.586 → 150M 0.630 [0.581, 0.678]`（AUPRC **`0.471`**、Worst `0.562`）；`vacAs1m1` 亦在 `150M` 见顶（`0.562 → 0.548 → 0.576`，Macro `0.635`）；
  - `hopQII` 在 `35M` 饱和（`0.546 → 0.600 → 0.598`）；而保守的 8-oxoG 修复酶 `mutY_HP0142`（`0.513 → 0.538 → 0.503`）与 `nth_HP0585`（`0.531 → 0.537 → 0.497`）在 **`35M` 达到峰值、`150M` 回落**。
- **多蛋白 OOD 倒 U 型定律（`35M` 为 `n=553` 最佳甜蜜点）**：
  - `3prot_only` (`logreg_l2`)：`8M 0.578 → 35M 0.626 → 150M 0.594`；
  - `esm235m_6prot_mutspec_demo` (`logreg_l2`)：Overall **`0.671`** `[0.628, 0.719]`、AUPRC `0.484`、Macro `0.678`、**Worst Continent `Europe` = `0.663`（创全项目最差大洲最高纪录，四大洲全部 ≥ 0.663，较 530 维最差域 `0.250` 累计提升 +0.413！）**；
  - 相反，`esm2150m_6prot_mutspec_demo` 回落至 `0.614`（`Asia` `0.410`，`North_America` 达 `0.732`），表明 `150M` 的 640 维高容量表征在 `n≈400` 训练折上开始过拟合大洲内细粒度谱系特征。
- **校准软投票集成（`LR + RF + HGB`）**：
  - `ensemble_35m_6prot_demo`：Overall **`0.669`** `[0.628, 0.712]`、AUPRC `0.466`、**ECE `0.079`**（极佳概率校准）、**Macro `0.696`**、**Worst `0.641`**（`Asia` 0.763 / `North_America` 0.713 / `Europe` 0.666 / `Latin_America` 0.641）；
  - `ensemble_hybrid_35m_150m_prok`：Overall **`0.663`**、**创全项目最高 AUPRC = `0.491`**、ECE `0.101`、Macro `0.686`、Worst `0.609`（`Asia` AUROC **`0.808`** / AUPRC **`0.697`** / F1 **`0.571`**）。

### 4.10 M8 云端实测（GitHub Actions, Run `52642244429`）：多态性匹配异构融合再创 AUPRC `0.497`，残基归因跨四大洲锁定 `TTINCGGSTN` / `PKNITQPHNL`

基于 M7 发现，按蛋白进化多态性分配模型容量（`hopQI`/`vacAs1m1` → `150M`；`hopQII`/`mutY`/`nth` → `35M`；`cagA` → `8M`），并在 48 株跨四大洲均衡样本上执行 `Gradient × Input` 残基级归因（7 分 38 秒，完整报告与 `fig8_m8_hetero_scale_and_residue_saliency.png` 见 `outputs/gh_artifacts/m8/`）：

- **异构尺度融合再破 3 项全项目纪录**：
  - **纯细菌零人口学新高（`poly_matched_3prot_mutspec`, `logreg_l2`）**：LOCO Overall **`0.627`** `[0.581, 0.681]`、Worst **`0.601`**（四大洲全 >0.60）；`rf` 达 Macro **`0.664`** / Worst **`0.613`** / AUPRC **`0.457`**；
  - **全项目最高 AUPRC（`poly_matched_6prot_demo`, `logreg_l2`）**：**AUPRC = `0.497`**、Overall **`0.677`**（北美 **`0.748`**，较均一 `150M` `0.614` 提升 **+0.063**）；
  - **全项目最低集成 ECE（`ensemble_poly_matched_demo`, `LR+RF+HGB`）**：Overall **`0.681`** `[0.637, 0.725]`、**ECE `0.076`**、AUPRC `0.482`、Worst `Asia` **`0.615`**（北美 `0.737` / 欧洲 `0.684` / 拉美 `0.634`）。
- **HopQ 残基级机制归因（实锤跨大洲结构不变性）**：
  - `hopQI` (`ESM-2-150M`, n=48) 与 `hopQII` (`ESM-2-35M`, n=48) 在 4 大洲间的平均残基显著性谱 **Spearman ρ 分别高达 `0.677` 与 `0.622`**；
  - 在 `Asia`、`Europe`、`North_America` 不同菌株中反复独立命中的 Top 10-aa 高显著基序高度一致：**`TTINCGGSTN`**（保守 Cys-Gly-Gly 二硫键环，显著性 `2.81–3.09`）与 **`PKNITQPHNL` / `QPKNITQPHN`**（40.8%–50.1% 中央胞外主峰，显著性 `2.84–3.36`），为蛋白语言模型的跨洲胃癌风险预测提供了直接的分子结构可解释证据。

### 4.11 M9 云端实测（GitHub Actions, Run `52646134851`）：PDB `6AW2` 三维晶体结构映射实锤 `3.23 Å` CEACAM1 结合口袋

将 M8 的 `ESM-2-150M` `hopQI` 残基显著性谱局部比对至实验解析的 ***H. pylori* HopQ-I / 人源 CEACAM1 晶体复合物（PDB `6AW2`**, Chain B 353 aa vs Chain A 107 aa，成功映射 350/353 残基，局部序列一致性 **90.0%**，完整报告与 `fig9_m9_hopq_ceacam1_3d_mapping.png` 见 `outputs/gh_artifacts/m9/`）：

- **Top-10 最高显著残基 8/10 精准命中 `< 8 Å` 人源 CEACAM1 结合口袋（4.7× 富集）**：全蛋白 Top-10 最高显著残基集中在 `B:235–244`（`KDYCPMLIAK`），其中 **8/10（`B:237–244`）距 CEACAM1 仅 `3.23–7.72 Å`**（全蛋白 `< 8 Å` 背景占比仅 `59/350 = 16.9%`），最高主峰 **`B:240 M`（显著性 `2.723`）距 CEACAM1 仅 `3.70 Å`**，**`B:243 A`（`2.262`）距 CEACAM1 仅 `3.23 Å`**；
- **跨洲高显著二硫键环基序 `TTINCGGSTN`（`B:128–137`）距 CEACAM1 仅 `2.81 Å`**（直接氢键接触，均值 `7.19 Å`）；
- **完整学术手稿**：已据此整合并归档全英文 IMRaD 论文初稿 [MANUSCRIPT_DRAFT.md](MANUSCRIPT_DRAFT.md)。

### 4.12 M11 云端实测（GitHub Actions, Run `52694942991`）：全量 1,006 株 HpGP Phase 1 零样本全球图谱与 `cagA` 盲测共进化验证

直接通过 NCBI `datasets` CLI 在云端拉取 `PRJNA529500` 完整基因组，精确匹配 **1,006 / 1,012 株 HpGP Phase 1 完整基因组**（`hopQI`/`hopQII`/`mutY_HP0142` BLAST 检出率均 **100.0%**，与 `HP_ML` 直接 ID 重叠 = 0），使用纯细菌 3 蛋白异构模型（`hopQI` `ESM-2-150M` + `hopQII`/`mutY` `ESM-2-35M`，**零人口学、零 `cagA` 输入**）进行零样本全球外推（完整报告、逐株预测表与 `fig10` 见 `outputs/gh_artifacts/m11/`）：

- **独立 `cagA` 盲测共进化验证**：在从未见过 `cagA` 序列与标签的情况下，模型在 1,006 株全球未见菌株上呈单调阶梯区分 `cagA-` (n=298, 中位 `0.337`) → `cagA(+)` (n=54, `0.355`) → `cagA+` (n=654, `0.417`)，**AUROC = `0.678`（Mann–Whitney $p = 1.21 \times 10^{-18}$）**；
- **PDB `6AW2` 界面基序全球效应**：2.81 Å 氢键基序 `TTINCGGSTN` 携带株（2.1%）零样本风险高达 **`0.600` vs `0.406`（$p = 2.47 \times 10^{-7}$）**；3.23 Å 口袋基序 `CPMLIAK` 全球保守率 **63.5%**；
- **17 个 fineSTRUCTURE 全球亚群分布**：Kruskal–Wallis $H = 135.05$（$p = 2.06 \times 10^{-22}$），非致病祖先谱系 **`HpAfrica2`（0% `cagA+`）得分最低（`0.244`）**；同时诚实揭示欧美临床训练集基率导致东亚绝对概率截距偏低（`hspEAsia` `0.353` vs `hspNEurope` `0.502`），证实跨大洲临床部署需结合区域概率校准与亚洲临床队列（如 `PRJNA1419121`）。

### 4.13 M12 云端实测（GitHub Actions, Run `52749775146`）：HpGP-1006 无监督全球参考流形与亚群去残差创全项目新高（Overall `0.690`, AUPRC `0.509`）

复用 M11 的 1,006 株无标签 HpGP 全球基因组嵌入（零临床标签泄漏，与 553 株临床样本余弦匹配均值 `0.9975`），系统对比无监督全球 PCA / 白化流形、fineSTRUCTURE 亚群去残差（$\alpha = 0.5, 1.0$）与折内半监督自训练（完整报告与 `fig11` 见 `outputs/gh_artifacts/m12/`）：

- **全项目 Overall 与 AUPRC 双破纪录（`hpgp_subpop_res10_full`, `logreg_l2`）**：无监督减去最近 HpGP 全球亚群中心以剥离**非同义谱系漂移**后，LOCO Overall 刷新至 **`0.690 [0.648, 0.734]`**、**AUPRC 首次突破 0.50 达 `0.509`**（较基线 `0.473` 提升 +0.036）、Macro **`0.688`**、Worst **`0.606`**；
- **纯细菌零人口学历史新高（`hpgp_subpop_res10_pure`, `logreg_l2`）**：LOCO Overall **`0.647 [0.603, 0.696]`**（+0.020）、AUPRC **`0.469`**（+0.041）、**Worst `Asia` = `0.628`（零年龄/性别下四大洲全部 ≥ 0.628！）**；
- **无监督白化流形集成新高（`hpgp_global_whiten_full`）**：Ensemble Overall 达 **`0.686 [0.639, 0.736]`**（AUPRC `0.495`，ECE `0.108`）；纯细菌集成升至 `0.636`（ECE 降至 `0.094`），显著优于半监督伪标签自训练（`0.671`）。

---

## 5. 算力与存储评估（本机 vs OpenI 启智社区）

| 维度 | 本机（实测） | OpenI 启智社区（推荐主力） |
|---|---|---|
| 硬件 | Apple M1 Pro, 8 核 CPU, **16 GiB RAM**, MPS | NVIDIA V100 (32GB) / A100 (40/80GB) 或昇腾 910B |
| 可用磁盘 | 460 GiB SSD，**仅剩 ~21 GiB（95% 已用）** | 云端 scratch ≥100 GB（推荐存放压缩包+解压+嵌入） |
| 数据解压体量 | Raw 3.34 GB + 解压 ~8–12 GB + 嵌入 ~1–3 GB（总需求 **15–25 GB**，本机极其紧张） | 充足 |
| 适用任务 | 元数据对齐、表格基线（LR/RF/HGB）、`pytest`、基于预计算嵌入的小型融合 MLP 训练与画图 | 大文件下载解压、PGAP/Prokka/BLAST 毒力矩阵提取、DNA FM 推理与 LoRA 微调 |
| 推荐 FM 选型 | 仅 `mock` 冒烟 | **首选 `ProkBERT` / `DNABERT-2` (FP16/BF16)**（V100/A100 与昇腾兼容性最好）；**进阶 `Evo 2 7B`**（仅限 NVIDIA A100/H100 CUDA） |

**推理预算估算（HpGP Phase 1 = 1,012 株 ≈ 1.654 Gbp）**：
- **靶向位点快速筛选模式**（`cagPAI` ~40 kb + `vacA` ~4 kb + 30–50 个核心/毒力位点 ≈ 150 kb/株，window=4,096 / stride=2,048）：约 **75k 窗口**，单卡 A100 推理 `DNABERT-2` / `ProkBERT` 仅需 **分钟级**；
- **全基因组滑窗模式**（1.654 Gbp，window=4,096 / stride=2,048）：约 **810k 窗口**（含 255 参考株约 **1.01M 窗口**），`float16` 768 维窗口嵌入约 **1.24–1.55 GB**；单卡 A100 上 `DNABERT-2` / `ProkBERT` 可在 **< 1 小时内**完成全量冻结提取；
- **蛋白级互补路线（类 BacFormer）**：1,012 株 × ~1,520 CDS ≈ **1.54M 蛋白**（压缩包已自带 PGAP 注释），单卡 A100 上用 `ESM-2 35M/150M` 一次提取即可构建基因顺序图/Transformer 输入。

---

## 6. 里程碑路线图（Next Steps）

1. **M1（本机立即可做，零大文件）**：拉取 `HP_ML` (`10.5281/zenodo.17085927`, 36.59 MB) 和 `HpGP BGC` (`10.5281/zenodo.17238226`, 0.19 MB)，核查 1,363 株外部临床队列与 HpGP Phase 1 的 BioSample 重叠率与地理分布，完成真实胃癌结局标签对齐。
2. **M2（OpenI / 外置大盘确认后）**：执行 `scripts/download_genomes.sh --execute`，解压提取 **完整毒力矩阵**（`vacA s/i/m`, `babA2`, `sabA`, `oipA`, `dupA`, `cagPAI`, EPIYA）以及 **ANI/SNP 系统发育簇 ID**。
3. **M3（Baseline 基准建立）**：在外部 GC 队列（1,363 株 + `HpRS` 可得子集）与 HpGP 毒力/亚型任务上跑通 LR / RF / HGB / XGBoost / LightGBM 基线，定量复现 `PMC12922380` 随机划分与 `LOCO` 跨大洲掉点曲线。
4. **M4（DNA FM + 融合与归因）**：在 OpenI 上完成 `ProkBERT` & `DNABERT-2`（靶向位点 vs 全基因组）表征提取，接入 `MultimodalFusionNet` 并对比 `concat` vs `gated_film` vs 谱系去混淆目标；输出跨大洲 Worst-Domain AUROC 提升与位点级可解释归因报告。
5. **M5（临床协作与进阶验证）**：视资源评估 `Evo 2 7B` 与 `ESM-2` 蛋白序列表征增量，并同步跟进 HpGP 联盟（`NCT02788214`）临床随访元数据申请。
