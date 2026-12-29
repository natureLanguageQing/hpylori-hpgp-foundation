#!/usr/bin/env bash
# One-command launcher for full-scale GPU execution on OpenI (启智社区) / A100 / V100.
# Runs:
#   1. Full HpGP Phase 1 (1,012 + 255 refs, 3.34 GB) download & MD5 verification
#   2. Full HP_ML NCBI Assembly (all 554 genomes) targeted-locus DNA FM extraction
#   3. Optional whole-genome sliding-window DNA FM extraction on HpGP Phase 1
#
# Usage (on OpenI GPU node with >=30 GB free disk):
#   bash scripts/run_openi_gpu.sh --model-id "neuralbioinfo/prokbert-mini"

set -euo pipefail

MODEL_ID="InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
DATA_ROOT="${DATA_ROOT:-./data/raw/genomes}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

echo "[OPENI] GPU check:"
nvidia-smi || echo "[WARN] No NVIDIA GPU detected; will run on CPU/NPU."

pip install -e ".[gbdt,fm,dev]"
python3 scripts/verify_and_fetch_metadata.py
python3 scripts/fetch_external_bundles.py
python3 scripts/prepare_external_cohorts.py

# Step 1: Download full HpGP Phase 1 (3.34 GB) onto cloud disk
bash scripts/download_genomes.sh --execute --dest "$DATA_ROOT" --min-free-gb 15

# Step 2: Run full 554-genome targeted-locus DNA FM + MultimodalFusionNet LOCO benchmark on GPU
python3 scripts/m4a_locus_dna_fm.py \
  --max-genomes 554 \
  --model-id "$MODEL_ID" \
  --out-dir outputs/m4b_openi_gpu_full \
  --n-bootstrap 500

echo "[OPENI] Done. See outputs/m4b_openi_gpu_full/REPORT.md"
