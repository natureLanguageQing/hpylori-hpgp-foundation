#!/usr/bin/env bash
# Safe, checksum-verified downloader for HpGP Phase 1 genome archives (>2 GB total).
# Default mode is DRY-RUN so large files are never downloaded accidentally.
#
# Usage:
#   bash scripts/download_genomes.sh                     # dry-run (default)
#   bash scripts/download_genomes.sh --execute           # download both archives (3.34 GB)
#   bash scripts/download_genomes.sh --execute --only-refs
#   bash scripts/download_genomes.sh --execute --dest /path/to/large/disk --min-free-gb 15

set -euo pipefail

DEST="data/raw/genomes"
EXECUTE=0
ONLY_REFS=0
MIN_FREE_GB=15
INCLUDE_RELATED=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) EXECUTE=1; shift ;;
    --only-refs) ONLY_REFS=1; shift ;;
    --include-related) INCLUDE_RELATED=1; shift ;;
    --dest) DEST="$2"; shift 2 ;;
    --min-free-gb) MIN_FREE_GB="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$DEST"

# Check available disk space (in GB)
AVAIL_KB=$(df -k "$DEST" | awk 'NR==2 {print $4}')
AVAIL_GB=$(( AVAIL_KB / 1024 / 1024 ))
echo "[INFO] Destination: $DEST"
echo "[INFO] Available disk space: ~${AVAIL_GB} GiB (required minimum: ${MIN_FREE_GB} GiB)"

URLS=(
  "255_refs_prokka.tar.gz|https://zenodo.org/api/records/10048320/files/255_refs_prokka.tar.gz/content|8273cedb31a5eb2340c5a82729e7f12a|759761942"
)
if [[ "$ONLY_REFS" -eq 0 ]]; then
  URLS+=(
    "HpGP-1012set-ncbi.tar.gz|https://zenodo.org/api/records/10048320/files/HpGP-1012set-ncbi.tar.gz/content|ffa0c622a809d446820622437fd14778|2574779137"
  )
fi
if [[ "$INCLUDE_RELATED" -eq 1 ]]; then
  URLS+=(
    "HpGP-Code-and-Data-v1.0.zip|https://zenodo.org/api/records/8381170/files/HpGP%2FCode-and-Data-v1.0.zip/content|cff62ce4b0c78b366c64e66b0eef5747|82440000"
    "bgc-hpylori-analysis-v1.1.1.zip|https://zenodo.org/api/records/17238226/files/liu-yanyun%2Fbgc-hpylori-analysis-v1.1.1.zip/content|01594fbebb3f0b149156f03b6f59f335|190000"
  )
fi

echo "[PLAN] Archives configured:"
for entry in "${URLS[@]}"; do
  IFS='|' read -r fname url md5 size <<< "$entry"
  mb=$(awk -v s="$size" 'BEGIN {printf "%.2f", s/1000000}')
  echo "  - $fname (~${mb} MB, md5=${md5})"
done

if [[ "$EXECUTE" -eq 0 ]]; then
  echo ""
  echo "[DRY-RUN] No files were downloaded. Re-run with --execute on a machine/disk with >=${MIN_FREE_GB} GiB free."
  echo "[TIP] For local 21 GiB free disk, consider running this script on OpenI / cloud storage or passing --dest /Volumes/<ext-disk>."
  exit 0
fi

if [[ "$AVAIL_GB" -lt "$MIN_FREE_GB" ]]; then
  echo "[ERROR] Insufficient free disk space (${AVAIL_GB} GiB < ${MIN_FREE_GB} GiB). Aborting." >&2
  exit 2
fi

verify_md5() {
  local file="$1"
  local expected="$2"
  local actual
  if command -v md5sum >/dev/null 2>&1; then
    actual=$(md5sum "$file" | awk '{print $1}')
  else
    actual=$(md5 -q "$file")
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "[ERROR] MD5 mismatch for $file: expected=$expected actual=$actual" >&2
    return 1
  fi
  echo "[OK] MD5 verified: $file ($actual)"
}

for entry in "${URLS[@]}"; do
  IFS='|' read -r fname url md5 size <<< "$entry"
  out="${DEST}/${fname}"
  echo "[DOWNLOAD] $fname -> $out"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$out" "$url"
  verify_md5 "$out" "$md5"
done

echo "[DONE] All requested archives downloaded and verified."
echo "[NEXT] Extract selectively (e.g., tar -tzf $DEST/HpGP-1012set-ncbi.tar.gz | head) before full extraction."
