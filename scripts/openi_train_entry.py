#!/usr/bin/env python3
"""OpenI CloudBrain Training Task Python Entrypoint (Huawei Ascend 910B NPU / NVIDIA GPU).

Designed to be set directly as `启动文件` (`scripts/openi_train_entry.py`) in OpenI 训练任务.
Automatically:
  1. Configures domestic mirrors (`HF_ENDPOINT=https://hf-mirror.com`, Tsinghua PyPI).
  2. Installs `transformers` & `peft` WITHOUT overwriting preinstalled `torch` / `torch_npu`.
  3. Downloads HpGP Phase 1 archives (3.34 GB, MD5-verified) if not already mounted in `/tmp/dataset`.
  4. Runs M14 `HpGP-ESM2` Domain-Adaptive Pretraining (BF16 on Ascend 910B NPU or NVIDIA GPU).
  5. Saves merged HuggingFace checkpoint & `dapt_metrics.json` to OpenI's persistent `/tmp/output`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str], env: dict | None = None) -> None:
    print(f"[OPENI-ENTRY] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenI Training Task Entrypoint for M14 HpGP-ESM2 DAPT.")
    parser.add_argument("--model_id", type=str, default="facebook/esm2_t12_35M_UR50D")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--full_finetune", action="store_true")
    parser.add_argument("--max_steps", type=int, default=0)
    # Ignore any extra OpenI-injected CLI args (e.g. --data_url, --train_url)
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[OPENI-ENTRY] Ignored platform args: {unknown}", flush=True)

    env = os.environ.copy()
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    pip_index = env.get("PIP_INDEX", "https://pypi.tuna.tsinghua.edu.cn/simple")

    # 1. Hardware check
    for tool in ("npu-smi", "nvidia-smi"):
        try:
            subprocess.run([tool, "info"] if tool == "npu-smi" else [tool], check=False)
        except FileNotFoundError:
            pass

    # 2. Install lightweight NLP deps without touching preinstalled torch / torch_npu
    run_cmd(
        [
            sys.executable, "-m", "pip", "install", "-q", "-i", pip_index,
            "transformers>=4.44,<5", "peft", "accelerate", "einops", "numpy",
        ],
        env=env,
    )

    # 3. Resolve data & persistent output directories on OpenI
    repo_root = Path(__file__).resolve().parents[1]
    data_root = Path("/tmp/dataset") if Path("/tmp/dataset/HpGP-1012set-ncbi.tar.gz").exists() else (repo_root / "data/raw/genomes")
    out_dir = Path("/tmp/output/m14_hpgp_esm2_dapt") if Path("/tmp/output").is_dir() else (repo_root / "outputs/m14_hpgp_esm2_dapt")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 4. Download HpGP Phase 1 archives (3.34 GB) if not mounted
    if not (data_root / "HpGP-1012set-ncbi.tar.gz").exists():
        run_cmd(
            ["bash", str(repo_root / "scripts/download_genomes.sh"), "--execute", "--dest", str(data_root), "--min-free-gb", "10"],
            env=env,
        )

    # 5. Launch M14 DAPT pretraining
    dapt_cmd = [
        sys.executable, str(repo_root / "scripts/m14_openi_hpgp_dapt.py"),
        "--stage", "all",
        "--archives", str(data_root / "HpGP-1012set-ncbi.tar.gz"), str(data_root / "255_refs_prokka.tar.gz"),
        "--corpus-dir", str(repo_root / "data/interim/hpgp_proteome_corpus"),
        "--model-id", args.model_id,
        "--out-dir", str(out_dir),
        "--batch-size", str(args.batch_size),
        "--grad-accum", str(args.grad_accum),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--lora-r", str(args.lora_r),
        "--max-steps", str(args.max_steps),
    ]
    if args.full_finetune:
        dapt_cmd.append("--full-finetune")

    run_cmd(dapt_cmd, env=env)
    print(f"[OPENI-ENTRY DONE] Outputs persisted in: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
