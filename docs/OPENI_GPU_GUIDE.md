# OpenI 启智社区 GPU 全量预训练启动指南（M14：`HpGP-ESM2`）

> **研究机构**：贝能达医养康研究院  
> **目标**：利用 **HpGP Phase 1 全部 1,012 株完整基因组 + 255 株参考株（共 ~190 万条幽门螺杆菌蛋白质序列）**，在 OpenI 启智社区 GPU 节点上对 `ESM-2-35M` / `ESM-2-150M` 进行 **领域自适应掩码语言模型预训练（DAPT-MLM）**，产出专属开源权重 **`HpGP-ESM2-35M` / `HpGP-ESM2-150M`**，并与 M12/M13 的 `0.690` / `0.687` 基准做端到端对比。

---

## 1. 硬件选型与耗时/显存预算

| OpenI GPU 规格 | 推荐任务 | `batch_size × grad_accum` | 1 Epoch 预计耗时（~150 万条去重蛋白） | 显存占用 |
|---|---|---|---:|---:|
| **NVIDIA V100 (32 GB)** | `ESM-2-35M` LoRA (`r=16`, FP16) | `32 × 2` | **~1.5 – 2.2 小时** | ~14 GB |
| **NVIDIA V100 (32 GB)** | `ESM-2-150M` LoRA (`r=16`, FP16) | `16 × 4` | **~4.5 – 6.0 小时** | ~22 GB |
| **NVIDIA A100 (40/80 GB)** | `ESM-2-35M` 全参数 (`--full-finetune`, BF16) | `64 × 2` | **~45 – 70 分钟** | ~24 GB |
| **NVIDIA A100 (40/80 GB)** | `ESM-2-150M` LoRA (`r=16`, BF16) | `32 × 2` | **~2.0 – 2.8 小时** | ~28 GB |

- **磁盘要求**：≥ 30 GB 云端空闲空间（`HpGP-1012set-ncbi.tar.gz` 2.57 GB + `255_refs_prokka.tar.gz` 0.76 GB，脚本支持**流式读取 tar.gz 中的 `.faa` 蛋白文件，无需全量解压 12 GB 磁盘！**）。

---

## 2. OpenI 启智社区一键启动步骤（调试任务 / WebIDE）

1. 登录 [OpenI 启智社区](https://openi.pcl.ac.cn/) → 新建项目或打开已有项目 → **云脑 → 调试任务（选择 NVIDIA V100 32G 或 A100，PyTorch 2.x + CUDA 12.x 镜像）**；
2. 进入 JupyterLab Terminal，拉取本仓库并一键启动（内置国内 `hf-mirror.com` 与清华 PyPI 源加速）：

```bash
git clone https://github.com/natureLanguageQing/hpylori-hpgp-foundation.git
cd hpylori-hpgp-foundation

# 方案 A（推荐首选，V100 32G ~2 小时）：HpGP-ESM2-35M LoRA DAPT
bash scripts/run_openi_gpu.sh \
  --model-id facebook/esm2_t12_35M_UR50D \
  --batch-size 32 --grad-accum 2 --epochs 1

# 方案 B（进阶，A100 ~2.5 小时）：HpGP-ESM2-150M LoRA DAPT（专攻高多态 hopQI）
bash scripts/run_openi_gpu.sh \
  --model-id facebook/esm2_t30_150M_UR50D \
  --out-dir outputs/m14_hpgp_esm2_150m_dapt \
  --batch-size 16 --grad-accum 4 --epochs 1
```

> **提示（断点续跑 / 数据集挂载）**：若你已在 OpenI「数据集」页面预先上传了 `HpGP-1012set-ncbi.tar.gz`，只需传入 `--data-root /tmp/dataset` 即可跳过 Zenodo 下载直接开训！

---

## 3. 训练完成后的自动产出与下游验证

1. **融合后的标准 HuggingFace 权重**（自动合并 LoRA 适配器，开箱即用）：
   - `outputs/m14_hpgp_esm2_dapt/hpgp_esm2_adapted/`
2. **留出菌株 MLM 困惑度对比报告**：
   - `outputs/m14_hpgp_esm2_dapt/dapt_metrics.json`（记录 DAPT 前后在 5% 未见 HpGP 菌株上的 `val_perplexity_before` vs `val_perplexity_after` 及完整 loss 曲线）。
3. **直接接入 M12/M13 跨大洲 LOCO & LOSO 评测**：
   - 权重目录可直接传给 `AutoModel.from_pretrained("outputs/m14_hpgp_esm2_dapt/hpgp_esm2_adapted")` 替换原版 `ESM-2`，检验能否将当前 **Overall LOCO `0.690` / AUPRC `0.509` / LOSO `0.687`** 推破 **`0.70+`**！
