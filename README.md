# HpGP Foundation: Global *Helicobacter pylori* Virulence Subtyping & OOD Gastric Cancer Prediction

前期筹备与 Baseline 代码骨架（【方向3：HpGP 全球基因组队列 → 毒力分型与胃癌结局预测】）。

> **核心核查结论（2026-12-29 实测）**：
> - Zenodo `10.5281/zenodo.10048320`（concept DOI `10.5281/zenodo.10048270` 302 重定向至此）共 **4 个文件，总计 3.335 GB（3.106 GiB）**。
> - **HpGP Phase 1 公开元数据不含胃癌/疾病结局标签**；NCBI `PRJNA529500` 现关联 **1,240 个 BioSample**（其中 1,012 与 Phase 1 完全对齐，另有 228 个 2024/2026 新增菌株）：
>   - Phase 1（1,012 株）匹配 BioSample 中 `host_disease` 非缺失 = **0 / 1,012**；
>   - 全部 `PRJNA529500`（1,240 株）中 `host_disease` 非缺失 = **24 / 1,240（1.9%）**，`host_age` 非缺失 = **6 / 1,240**，`host_sex` = **0 / 1,240**。
> - 因此：**Phase 1 公开标签可直接支持 `cagA` 毒力状态（655 `+` / 55 `(+)` / 302 `-`）、17 类 `FS subpopulation` 与跨大洲 OOD 基准、以及 1.654 Gbp（+255 参考株共 2.067 Gbp）细菌基因组自监督/继续预训练**；胃癌 vs 非胃癌结局预测需接入外部公开标注队列（如 Narasimhan et al. 2026 `PMC12922380` 的 1,363 株或 Song et al. 2026 `PNAS` `HpRS` 队列）或申请 HpGP 联盟临床元数据。

详细研究方案、近两年文献基准对比、防泄漏验证协议与算力评估见 [RESEARCH_PLAN.md](RESEARCH_PLAN.md)。

## 目录结构

```text
hpylori-hpgp-foundation/
├── configs/
│   ├── dataset_manifest.yaml        # 已核实的 Zenodo/NCBI DOI、文件清单、MD5 与标签审计结果
│   └── baseline.yaml                # Tabular Baseline / DNA FM / Fusion / OOD 默认配置
├── data/
│   ├── raw/metadata/                # 已拉取并通过 MD5 校验的轻量元数据表
│   ├── interim/                     # verify_and_fetch_metadata.py 生成的对齐表与审计摘要
│   └── processed/                   # 预留：全基因组毒力矩阵与 DNA FM 嵌入 (.npz)
├── scripts/
│   ├── verify_and_fetch_metadata.py # 校验 MD5、可选刷新 Zenodo/NCBI 元数据并输出对齐表
│   ├── prepare_external_cohorts.py  # 清洗对齐 HP_ML (1,362 株胃癌队列) 与 HpGP BGC 特征表
│   ├── run_gc_baseline.py           # 1,362 株真实胃癌队列 36 组防泄漏 OOD 消融基线
│   └── download_genomes.sh          # >2 GB 基因组压缩包安全下载脚本（默认 dry-run + 磁盘与 MD5 校验）
├── src/hpgp/
│   ├── data/schema.py               # 国家标准化、宏大洲/超种群映射与 cagA 标签编码
│   ├── baselines/virulence_tabular.py # 毒力基因 + QC + 宿主/地理表格 Baseline（防泄漏保护 + 分组消融）
│   ├── models/dna_fm_extractor.py   # 滑窗/靶向位点 DNA FM 表征提取（mock / DNABERT-2 / ProkBERT / HyenaDNA / Evo 2 接口）
│   ├── models/multimodal_fusion.py  # DNA FM + 毒力 + 宿主/地理多模态融合（gated_film / concat + 缺失模态掩码 + 归因）
│   └── eval/ood_eval.py             # LOCO / Leave-Subpopulation-Out / GroupKFold + AUROC/AUPRC/ECE/Brier/CI
├── tests/test_smoke.py              # 端到端冒烟测试
├── RESEARCH_PLAN.md                 # 完整研究方案
└── README.md
```

## 快速开始

```bash
# 1. 校验并对齐轻量元数据（离线可跑；加 --refresh 可从 Zenodo/NCBI 重新拉取）
python3 scripts/verify_and_fetch_metadata.py

# 2. 运行端到端冒烟测试（覆盖真实对齐表 + 合成胃癌队列消融 + mock DNA FM + 多模态融合 + OOD 评测）
PYTHONPATH=src pytest -v

# 3. 查看 >2 GB 全基因组下载计划（默认 dry-run，不会下载大文件）
bash scripts/download_genomes.sh
# 确认目标磁盘空间 >=15 GiB 后（推荐在 OpenI 或外置盘运行）：
# bash scripts/download_genomes.sh --execute --dest /path/to/large/disk
```

## 可选依赖

基础环境仅需 `numpy`, `pandas`, `scipy`, `scikit-learn`, `openpyxl`, `PyYAML`（当前本机均已安装，且含 `torch`, `transformers`, `shap`, `pytest`）。如需在表格基线中启用 `xgboost` / `lightgbm`：

```bash
pip install -e ".[gbdt,fm,dev]"
```

## 引用

- Thorell et al., *Nature Communications* 14:8184 (2023), `doi:10.1038/s41467-023-43562-y`
- HpGP Phase 1 & 255 refs dataset: `doi:10.5281/zenodo.10048320` (concept `10.5281/zenodo.10048270`), NCBI BioProject `PRJNA529500`
