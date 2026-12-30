#!/usr/bin/env bash
# One-command OpenI (启智社区) GPU full-scale Domain-Adaptive Pretraining (DAPT) launcher (M14).
# Adapts ESM-2 (35M / 150M) on the complete HpGP Phase 1 proteome (~1.54M H. pylori proteins, 1,012 genomes).
#
# Usage on OpenI GPU node (NVIDIA V100 32GB / A100 40GB / 80GB, >=30 GB free disk):
#   bash scripts/run_openi_gpu.sh                                       # Default: ESM-2-35M LoRA DAPT
#   bash scripts/run_openi_gpu.sh --model-id facebook/esm2_t30_150M_UR50D --batch-size 16 --grad-accum 4
#   bash scripts/run_openi_gpu.sh --full-finetune --epochs 2            # Full-parameter 35M DAPT on A100

set -euo pipefail

MODEL_ID="facebook/esm2_t12_35M_UR50D"
DATA_ROOT="${DATA_ROOT:-./data/raw/genomes}"
OUT_DIR="${OUT_DIR:-./outputs/m14_hpgp_esm2_dapt}"
BATCH_SIZE=32
GRAD_ACCUM=2
EPOCHS=1
LR="2e-4"
EXTRA_ARGS=()

# China domestic acceleration defaults (override if running outside China)
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --grad-accum) GRAD_ACCUM="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --full-finetune) EXTRA_ARGS+=(--full-finetune); shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

echo "============================================================"
echo "[OPENI M14] HpGP-1012 Full-Proteome ESM-2 DAPT Launcher"
echo "  Model      : $MODEL_ID"
echo "  HF_ENDPOINT: $HF_ENDPOINT"
echo "  DATA_ROOT  : $DATA_ROOT"
echo "  OUT_DIR    : $OUT_DIR"
echo "============================================================"
nvidia-smi || echo "[WARN] No NVIDIA GPU detected; running on CPU."

# 1. Install dependencies (fast domestic mirror)
pip install -i "$PIP_INDEX" -q -e ".[gbdt,dev]"
pip install -i "$PIP_INDEX" -q "transformers>=4.44,<5" peft accelerate einops

# 2. Download full HpGP Phase 1 (1,012 + 255 refs = 3.34 GB) with MD5 verification
if [[ ! -f "$DATA_ROOT/HpGP-1012set-ncbi.tar.gz" ]]; then
  bash scripts/download_genomes.sh --execute --dest "$DATA_ROOT" --min-free-gb 15
else
  echo "[OK] Found existing $DATA_ROOT/HpGP-1012set-ncbi.tar.gz"
fi

# 3. Stage 1 & 2: Extract ~1.54M H. pylori proteins & run Mixed-Precision MLM DAPT
python3 scripts/m14_openi_hpgp_dapt.py \
  --stage all \
  --archives "$DATA_ROOT/HpGP-1012set-ncbi.tar.gz" "$DATA_ROOT/255_refs_prokka.tar.gz" \
  --corpus-dir data/interim/hpgp_proteome_corpus \
  --model-id "$MODEL_ID" \
  --out-dir "$OUT_DIR" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --epochs "$EPOCHS" \
  --lr "$LR" \
  "${EXTRA_ARGS[@]}"

echo ""
echo "[OPENI M14 DONE] Merged HuggingFace checkpoint saved at:"
echo "  $OUT_DIR/hpgp_esm2_adapted"
echo "Next: pass --model-id $OUT_DIR/hpgp_esm2_adapted into M6/M7/M12/M13 evaluation!"
