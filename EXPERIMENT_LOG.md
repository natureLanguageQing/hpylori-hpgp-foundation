# 实验记录本（视频与教学素材总账）

> 项目：**幽门螺杆菌全球基因组队列（HpGP）→ 毒力分型、基因组基础模型与跨大洲 OOD 胃癌结局预测**  
> 研究机构：**贝能达医养康研究院**  
> GitHub 仓库：https://github.com/natureLanguageQing/hpylori-hpgp-foundation  
> 记录原则：**所有实验编号、Run ID、样本量、指标与坑点全部来自真实运行日志，方便直接转化为科研教学视频分镜与 PPT**。

---

## 视频故事主线建议（贝能达医养康研究院官方技术分享 5 幕结构）

1. **第一幕（M0 数据核查避坑）**：别一上来就 `wget` 3.34 GB！先查 Zenodo API 和 NCBI BioSample——发现 HpGP Phase 1 公开表里**根本没有胃癌标签（0 / 1,012）**，果断切换“双阶段架构”。
2. **第二幕（M1 戳破 0.95 AUROC 泡沫）**：在 1,362 株真实胃癌队列（`PMC12922380`）上复现了 **0.934** 的随机划分高分，但只要换成 **留一大洲（LOCO）**，纯基因组模型瞬间暴跌到 **0.548**（亚洲跌至 **0.330**）——甚至不如只用年龄+性别（**0.655**）！
3. **第三幕（M2 抓出“辛普森悖论”真凶）**：用 ANOVA F 检验抓出模型偷懒背诵的地理谱系捷径（`missense_variant` F=710.8），并证明常规域泛化算法（RankNorm / 不变特征筛选 / GroupDRO / DANN-GRL）**全部救不了全基因组汇总表**；但意外挖出跨 4 大洲 100% 同向的 **8-oxoG 氧化 DNA 损伤突变谱（`G>T`, `C>A`）**。
4. **第四幕（M3 生物学先验反杀）**：仅用 **26 维**归一化突变谱 + 11 经典毒力基因，在 LOCO 宏平均 AUROC 上从 **0.550 → 0.649（+0.099）**，全面反超 530 维人工表！
5. **第五幕（M4a & M4b 真实原核 DNA 基础模型落地）**：在 GitHub Actions 上零本地算力跑通真实原核 DNA 基础模型 **`ProkBERT-mini` (20.5M)**，用 `blastn` 提取毒力 + 8-oxoG 修复位点，在全量 554 株 NCBI 基因组上给出**逐基因位点可解释排名**与跨大洲融合增益。

---

## 实验总账（M0 – M13）

| 阶段 | 日期 | 执行环境 | GitHub Actions Run / Commit | 队列与样本量 | 核心结果 | 方法学启示 |
|---|---|---|---|---|---|---|
| **M0** | 2026-12-29 | 本机轻量核查 | `d839197` | HpGP Phase 1 (`1,012`) + `255` refs + `PRJNA529500` (`1,240` BioSamples) | Zenodo 总大小 **3.335 GB**；确认 Phase 1 `host_disease = 0/1,012`（全部 1,240 仅 24 例） | **先查标签再下大数据**：10 分钟 API 审计省下数天无效下载 |
| **M1** | 2026-12-29 | GitHub Actions (`ubuntu-latest`) | [Run 52495421819](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52495421819) | `HP_ML` (`1,362` 株：GC 415 / 非 GC 947) + `HpGP BGC` (`1,011/1,012`) | `stratified` 最高 **0.934** (`lightgbm`)；`leave_source_out` **0.785**；**`loco` 纯基因组暴跌至 0.451–0.548**（最差亚洲 **0.330**）；11 毒力基因单用 **0.511–0.544** | **随机 80/20 划分在微生物组/基因组中极易造假高分**，必须做跨洲/跨谱系 OOD 评测 |
| **M2** | 2026-12-29 | GitHub Actions (`ubuntu-latest`) | [Run 52495477073](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52495477073) | `HP_ML` 纯基因组 530 维 (`n=1,362`) | 5 类去混淆（`rank_gauss` / `invariance_pruned` / `group_dro` / `DANN-GRL`）LOCO 均 ≤ **0.536**；定位高 F 地理捷径（`missense_variant` F=710.8）与跨洲 100% 同向信号 **`G>T`/`C>A`** | **烂特征换再花的域泛化算法也救不回来**；误差诊断比盲目调参更有价值 |
| **M3** | 2026-12-29 | GitHub Actions (`ubuntu-latest`) | [Run 52529801423](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52529801423) | `HP_ML` (`1,362`) + `HpRS` (*PNAS* 2026, `PRJNA1419121`) 审计 | 8-oxoG 占比 4 大洲全同向升高；**26 维 `mutspec_plus_vir11` LOCO Macro 达 0.649（+0.099）、Worst 0.537**；17 维加年龄/性别达 **0.644 / Macro 0.663 / Worst 0.599** | **做“归一化比例”消除进化距离混淆**，26 维生物学先验反杀 530 维黑盒表 |
| **M4a** | 2026-12-29 | GitHub Actions (`ubuntu-latest`) | [Run 52532985905](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52532985905) | 200 株跨 4 大洲真实 NCBI 基因组（15 位点，2,752 条序列） | 同批 200 株上原 530 维反泛化（**0.274–0.341**）；纯 `ProkBERT-mini` 达 **0.554**；**`ProkBERT` + 突变谱 AUPRC 0.452（+0.058）**；加年龄/性别 **LOCO 0.627（4 大洲全 >0.55）** | **位点级原核 DNA 基础模型**首次在真实基因组上与突变谱形成互补 |
| **M4b** | 2026-12-29 | GitHub Actions (`ubuntu-latest`) | [Run 52536939784](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52536939784) | 全量 **553 株 NCBI 基因组**（16 活跃位点，**8,173 条序列**） | **惊艳生物学发现**：单基因 `ProkBERT-mini` LOCO 排名 **#1 `hopQII`（AUROC 0.592 [0.534, 0.642]，AUPRC 0.415，Macro 0.623，最差大洲 0.575）**、**#2 `hopQI`（0.552）**、**#3 `mutY_HP0142`（0.511，8-oxoG 修复酶）**，而 `cagA` (#13, 0.471) 与 `vacAs1m1` (#15, 0.450) 跨洲失效；单基因 `hopQII` 全面击败 530 维人工表（0.436–0.468）及 16 位点盲目拼接（0.512）；`mutspec_plus_age_sex` 达 **0.667 [0.625, 0.715]** | **“特征不是越多越好”**：16 基因盲目拼接会被 13 个谱系噪声基因淹没；单基因归因精准揪出 **HopQ–CEACAM 致癌注射轴** 与 **MutY 氧化修复轴** |
| **M5** | 2026-12-29 | GitHub Actions (`ubuntu-latest`) | [Run 52546023712](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52546023712) | 复用 M4b 553 株逐位点 `ProkBERT-mini` 嵌入（5 分 29 秒） | **全项目最高纪录 & 无泄漏复现**：① 严格折内嵌套 Inner-LOCO 在 **4/4 个大洲折全部自动选出 `hopQII` 第 1**；② 纯细菌 `hopq_axis_fm_mutspec` 突破 **LOCO 0.603 / Macro 0.653 / Worst 0.582**（四大洲全 >0.58，较 530 维最差域 **+0.332**）；③ 联合年龄/性别 `hopq_axis_fm_mutspec_demo` (`logreg_l2`) 达 **LOCO 0.682 [0.642, 0.727] / AUPRC 0.483**（北美 0.698 / 欧洲 0.695 / 亚洲 0.660）；④ `hopq_muty_fm_mutspec_demo` (`hgb`) 创最高 **Macro 0.685 & 最差大洲 0.615**（四大洲全部 >0.615，较 530 维最差域 **+0.365**）；⑤ `AttentionLocusFusionNet` 升至 **0.589**（注意力前 2 位正是 `nth_HP0585` 与 `mutY_HP0142`） | **完美科研闭环**：从 0.468 OOD 坍塌 → 机制聚焦（HopQ–CEACAM + 8-oxoG MutY）→ 跨 4 大洲全部稳定突破 0.615–0.698 |
| **M6** | 2026-12-29 | GitHub Actions (`ubuntu-latest`) | [Run 52549080760](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52549080760) | 全量 553 株 × 6 核心位点：**DNA FM (`ProkBERT-mini`) vs 蛋白 LM (`ESM-2-35M`)** + `PRJNA1419121` 审计 | **假设 6/6 全胜验证**：翻译为氨基酸剥离同义突变谱系漂移后，**`ESM-2-35M` 在全部 6/6 基因上全面击败 `ProkBERT-mini`**（`vacAs1m1` +0.098、`cagA` +0.079、`nth` +0.045、`hopQI` +0.034、`mutY` +0.027、`hopQII` +0.008）；纯 3 蛋白 `esm2_hopq_only` 达 **LOCO 0.626 / AUPRC 0.453 / Macro 0.659**；**`esm2_mutspec_demo` 创全项目新高峰：Overall 0.681 / AUPRC 0.486 / Macro 0.702 / Worst 0.637**（四大洲全 >0.637，较 530 维最差域 **+0.387**）；`hybrid_dna_prot_mutspec_demo` (`rf`) **Macro 达 0.712（ECE 0.085）**；另核实 `PRJNA1419121` 含 60 株中国 Correa 癌前病变（NAG 20 / AG 20 / IM 20） | **最硬核的生物计算洞见**：细菌基因组跨大洲泛化的本质障碍是**同义密码子谱系漂移**；蛋白语言模型（ESM-2）天然对同义漂移不变，单靠 3 个蛋白即超越 530 维全基因组特征 +0.158 |
| **M7** | 2026-12-30 | GitHub Actions (`ubuntu-latest`) | [Run 52564806819](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52564806819) | 全量 553 株 × 6 核心蛋白：**`ESM-2` 缩放定律 (`8M → 35M → 150M`)** + 6 蛋白校准软投票集成 | **发现小样本 OOD 倒 U 型缩放定律 & 连破 3 项纪录**：① 单基因 **`hopQI` 在 `150M` 创全项目单基因新高 `0.630 [0.581, 0.678]`（AUPRC `0.471`）**，高多态表面黏附素受益于更大模型，而保守修复酶 `mutY`/`nth` 在 `35M` 见顶、`150M` 回落；② 多蛋白融合 **`35M` 为明显 OOD 甜蜜点**：`esm235m_6prot_mutspec_demo` (`logreg_l2`) 创全项目最高 **Worst Continent = `0.663`（四大洲全 ≥ 0.663，较 530 维 +0.413！）**，而 `150M` 因 640 维在 `n≈400` 训练折过拟合谱系细节回落至 `0.614`；③ 校准软投票集成 `ensemble_35m_6prot_demo` 达 **ECE `0.079` / Macro `0.696` / Worst `0.641`**，`ensemble_hybrid_35m_150m_prok` 创全项目最高 **AUPRC = `0.491`**（亚洲 AUROC **`0.808`** / AUPRC **`0.697`**） | **小样本跨大洲 OOD 并非参数越大越好**：高多态毒力蛋白吃 `150M` 容量，多基因 OOD 泛化则由 **`ESM-2-35M` + 校准集成**取得最优偏差–方差平衡 |
| **M8** | 2026-12-30 | GitHub Actions (`ubuntu-latest`) | [Run 52642244429](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52642244429) | 全量 553 株多态性匹配异构融合 + 48 株跨 4 大洲 `hopQI`/`hopQII` 残基级归因 | **异构尺度融合再破 3 项纪录 + 残基级机制实锤**：① 纯细菌零人口学 `poly_matched_3prot_mutspec` 创 **Overall `0.627` / Worst `0.601`**（四大洲全 >0.60，`rf` 达 Macro `0.664` / AUPRC `0.457`）；② `poly_matched_6prot_demo` 创全项目最高 **AUPRC = `0.497`**（Overall `0.677`、北美 `0.748`），校准集成 `ensemble_poly_matched_demo` 达 **Overall `0.681` / 最低集成 ECE `0.076` / Worst `0.615`**；③ **`hopQI` (`150M`) 与 `hopQII` (`35M`) 跨四大洲残基显著性 Spearman 相关分别高达 ρ = `0.677` 与 `0.622`**，在亚/欧/北美菌株中反复独立锁定同一保守功能基序 **`TTINCGGSTN`**（二硫键环）与 **`PKNITQPHNL`**（40.8% 中央主峰） | **首次打通“模型尺度规律 → 异构架构 → 残基级分子机制”全闭环**：证明蛋白语言模型跨大洲预测真正读懂的是保守功能基序，而非系统发育捷径 |
| **M9** | 2026-12-30 | GitHub Actions (`ubuntu-latest`) | [Run 52646134851](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52646134851) | **PDB `6AW2`（HopQ-I / 人源 CEACAM1 晶体复合物）**三维结构原子距离验证（350/353 残基，90.0% 一致性） | **零样本原子级结构实锤**：① 全蛋白 Top-10 最高显著残基中 **8/10（`B:237–244`, `YCPMLIAK`, 显著性 `2.11–2.72`）直接落在人源 CEACAM1 结合口袋 `< 8 Å` 原子接触界面（最近 `3.23 Å`，主峰 `B:240 M` 显著性 `2.723` 距 CEACAM1 仅 `3.70 Å`，较全蛋白 16.9% 背景富集 4.7 倍！）**；② 跨大洲保守二硫键环基序 **`TTINCGGSTN` (`B:128–137`) 距人源 CEACAM1 仅 `2.81 Å`**（直接氢键接触）；同步完成完整英文论文初稿 `MANUSCRIPT_DRAFT.md` | **无需任何三维结构训练，仅凭 1D 细菌序列与跨大洲胃癌标签，`ESM-2-150M` 零样本精准复现了 HopQ–CEACAM1 3.23 Å 结合口袋与 2.81 Å 氢键界面** |
| **M10** | 2026-12-30 | GitHub Actions (`ubuntu-latest`) | [Run 52646997694](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52646997694) | `manuscript/main.tex` + `references.bib` + 全部 9 张 300 DPI 图 | 零报错自动编译 **9 页出版级 bioRxiv 预印本 PDF**（3.3 MB，含 3 张主表、9 张图与 9 篇参考文献），并同步产出第二期 1080p 官方技术视频（[Run 52656142155](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52656142155)） | 实现从代码实验到论文 PDF 与技术视频的全云端可复现出版闭环 |
| **M11** | 2026-12-30 | GitHub Actions (`ubuntu-latest`) | [Run 52694942991](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52694942991) | **全量 1,006 / 1,012 株 HpGP Phase 1 完整基因组**（`PRJNA529500`，17 个全球亚群，0 直接 ID 重叠） | **全量 HpGP 零样本外部实证**：① `hopQI`/`hopQII`/`mutY` BLAST 检出率全 **100.0%**；② **独立 `cagA` 盲测验证（模型从未见过 `cagA`！）**：在 1,006 株未见菌株上呈单调阶梯区分 `cagA-` (中位 `0.337`) → `cagA(+)` (`0.355`) → `cagA+` (`0.417`)，**AUROC = `0.678`，Mann–Whitney $p = 1.21 \times 10^{-18}$**；③ PDB `6AW2` 2.81 Å 氢键基序 `TTINCGGSTN` 携带株（2.1%）风险高达 **`0.600` vs `0.406`（$p = 2.47 \times 10^{-7}$）**；④ 17 亚群 Kruskal–Wallis $H=135.05$ ($p=2.06 \times 10^{-22}$)，非致病祖先谱系 **`HpAfrica2` 垫底（`0.244`）**，同时诚实暴露欧美训练集基率对东亚绝对概率截距的偏移 | **真正闭环回归 1,012 株 HpGP 全球队列**：在零 `cagA` 输入下实证 HopQ–CagA 共进化轴，并为下一阶段区域概率校准与亚洲临床队列纳入提供直接依据 |
| **M12** | 2026-12-30 | GitHub Actions (`ubuntu-latest`) | [Run 52749775146](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52749775146) | **1,006 株无标签 HpGP → 553 株临床 LOCO 反向迁移**（无监督全球参考流形 + 亚群去残差 + 半监督自训练） | **连破 3 项全项目历史最高纪录**：① 无监督减去最近 HpGP 全球亚群均值（剥离**非同义谱系漂移**）后，**`hpgp_subpop_res10_full` (`logreg_l2`) 创全项目最高 Overall LOCO = `0.690 [0.648, 0.734]`、首次突破 0.50 的 AUPRC = `0.509`**（Macro `0.688` / Worst `0.606`）；② **纯细菌零人口学 `hpgp_subpop_res10_pure` 创历史新高 Overall `0.647` / AUPRC `0.469` / Worst `Asia` `0.628`（四大洲全 ≥ 0.628！）**；③ 无监督白化流形 `hpgp_global_whiten_full` 集成创最高 **Ensemble Overall `0.686`**（纯细菌集成 `0.636`, ECE 降至 `0.094`），显著优于伪标签自训练（`0.671`） | **两级进化不变性彻底贯通**：M6 靠蛋白 LM 剥离**同义漂移**，M12 靠 1,006 株无标签 HpGP 全球参考亚群剥离**非同义谱系漂移**，首次用无标签 HpGP 实质推高跨大洲胃癌 OOD 上限 |
| **M13** | 2026-12-30 | GitHub Actions (`ubuntu-latest`) | [Run 52754567493](https://github.com/natureLanguageQing/hpylori-hpgp-foundation/actions/runs/52754567493) | 全量 6 蛋白 HpGP-1006 扩展 + 折内 Platt 校准 + **留一进化超群 `LOSO` 极限压力测试** | **通过最严苛“留一整支进化超群”压力测试 + 临床级校准**：① 在直接留出整支未见细菌进化超群（`hpEastAsia` / `hpNEAfrica` / `hpAsia2_Ural` / `hpAfrica1`）的 `LOSO` 测试中，3 蛋白亚群去残差模型依然高达 **`0.687 [0.638, 0.736]`（AUPRC `0.501`、最差超群 `0.590`）**，纯细菌零人口学稳居 **`0.627`**；② 折内 3 折 Platt 校准将双流形堆叠 **ECE 压低至 `0.047`（纯细菌 `0.009`）**，亚洲 `0.712` / 欧洲 `0.704`；③ 证明 **3 蛋白精简核心（`0.690`）显著优于含 30% 缺失 `cagA` 的 6 蛋白残差（`0.662`）** | 证实泛化能力不仅跨地理大洲，更跨越整支细菌进化超群；且确立“3 蛋白 HopQ–MutY 核心 + 折内 Platt 校准”为最优临床部署架构 |

---

## M4b 逐基因位点排名速查（视频第二/五幕核心金句素材）

| 排名 | 基因位点 | 功能类别 | 检出数 | 单基因 `ProkBERT-mini` LOCO AUROC | Macro AUROC | 最差大洲 | 生物学解读（可直接念稿） |
|---:|---|---|---:|---:|---:|---|---|
| **1** | **`hopQII`** | 毒力黏附素 | 553 (100%) | **0.592** `[0.534, 0.642]` | **0.623** | `North_America` (**0.575**) | 结合宿主 CEACAM 受体、介导 CagA 注入上皮细胞的“门控钥匙”，四大洲全 >0.575 |
| **2** | **`hopQI`** | 毒力黏附素 | 553 (100%) | **0.552** `[0.497, 0.597]` | 0.528 | `Asia` (0.506) | `hopQII` 姊妹等位基因，Top-2 全落在 HopQ–CEACAM 通路 |
| **3** | **`mutY_HP0142`** | 8-oxoG 修复 | 553 (100%) | **0.511** `[0.459, 0.563]` | 0.506 | `Latin_America` (0.423) | 专门修复 `G>T`/`C>A` 氧化损伤的糖基化酶，在 4 个修复基因中居首 |
| 13 | `cagA` | 经典毒力 | 394 (71%) | 0.471 | 0.481 | `Asia` (0.417) | 东亚 >90% 阳性 vs 欧洲 ~60%，被地理谱系严重混淆 |
| 15 | `vacAs1m1` | 经典毒力 | 553 (100%) | 0.450 | 0.534 | `Europe` (0.431) | 同受区域谱系频率偏移影响，单独跨洲泛化失效 |

---

## 视频图表素材清单（M4b 已自动生成并拉回，300 DPI）

已保存于 `outputs/gh_artifacts/m4b/figures/`（可直接拖入剪映/PR/PPT）：
1. `fig1_ood_collapse.png`：**《0.93 AUROC 泡沫如何破灭》**——对比随机 5 折 vs 跨库 vs 留一大洲（LOCO）柱状图。
2. `fig2_perlocus_prokbert_ranking.png`：**《到底是哪些基因在真正预测胃癌？》**——16 个毒力基因（红）vs 8-oxoG DNA 修复基因（蓝）的 `ProkBERT-mini` 单基因跨大洲 LOCO 排名图。
3. `fig3_model_progression_loco.png`：**《四代方案进化史》**——530 维人工表 → 15 维 8-oxoG 突变谱 → `ProkBERT-mini` 逐位点嵌入 → 多模态融合（Overall / Macro / Worst 三柱对比）。
4. `outputs/gh_artifacts/m5/figures/fig4_m5_sparse_fusion_finale.png`：**《压轴逆袭图：从 0.468 坍塌到 0.682 机制稀疏融合》**——带 95% CI 误差棒与最差大洲折线。
5. `outputs/gh_artifacts/m5/figures/fig5_attention_locus_weights.png`：**《注意力网络自动学会了看哪些基因？》**——16 个基因的平均注意力权重排名（`nth_HP0585` 与 `mutY_HP0142` 居前二）。
6. `docs/figures/fig6_m6_dna_vs_protein_fm.png`：**《DNA FM vs 蛋白语言模型 ESM-2 终极对决》**——剥离同义突变漂移后，Macro AUROC 首次突破 **0.702–0.712**、最差大洲升至 **0.637**。
7. `docs/figures/fig7_m7_esm2_scaling_law.png`：**《ESM-2 8M → 35M → 150M 跨大洲缩放定律与 6 蛋白校准集成》**——揭示 `hopQI` 单基因 `150M` 达 **0.630** 与多蛋白 `35M` 倒 U 型甜蜜点（最差大洲 **0.663**、混合集成 AUPRC **0.491**）。
8. `docs/figures/fig8_m8_hetero_scale_and_residue_saliency.png`：**《多态性匹配异构融合 & HopQ 跨四大洲残基级机制归因》**——AUPRC 刷新至 **0.497**、集成 ECE 低至 **0.076**，跨洲残基显著性相关 ρ = **0.677**，精准锁定 `TTINCGGSTN` 与 `PKNITQPHNL` 功能基序。
9. `docs/figures/fig9_m9_hopq_ceacam1_3d_mapping.png`：**《HopQ–CEACAM1 晶体复合物（PDB 6AW2）三维结构映射》**——Top-10 最高显著残基中 8/10（`B:237–244`, `YCPMLIAK`）直落 **3.23–7.72 Å** CEACAM1 结合口袋，`TTINCGGSTN` 距 CEACAM1 仅 **2.81 Å**。
10. `docs/figures/fig10_m11_hpgp1012_global_risk_atlas.png`：**《全量 1,006 株 HpGP Phase 1 全球亚群风险图谱与 `cagA` 盲测验证》**——零 `cagA` 输入区分 `cagA+`/`cagA-` 达 **AUROC `0.678`（$p = 1.21 \times 10^{-18}$）**，`HpAfrica2` 最低（`0.244`），`TTINCGGSTN` 携带株显著升高至 `0.600`。
11. `docs/figures/fig11_m12_hpgp1006_manifold_transfer.png`：**《无标签 HpGP-1006 全球参考流形与亚群去残差反向迁移》**——剥离非同义谱系漂移后，Overall 刷新至 **`0.690`**、AUPRC 首破 **`0.509`**、纯细菌零人口学跃升至 **`0.647`**（四大洲全 ≥ 0.628）。
12. `docs/figures/fig12_m13_6prot_hpgp_residual_and_loso.png`：**《3 蛋白 vs 6 蛋白 HpGP 残差、Platt 校准与留一进化超群 `LOSO` 压力测试》**——留出整支未见细菌超群仍达 **`0.687`（AUPRC `0.501`）**，折内 Platt 校准将 ECE 压至 **`0.047`**（纯细菌 **`0.009`**）。
