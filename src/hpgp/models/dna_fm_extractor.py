"""Sliding-window & targeted-locus DNA foundation model embedding extractor.

Supports pluggable HuggingFace / Evo 2 adapters plus a deterministic 'mock' backend
for offline pipeline validation and smoke testing on CPU / Apple Silicon.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# Recommended verified model identifiers for OpenI / GPU cloud execution.
SUPPORTED_BACKENDS: dict[str, dict[str, object]] = {
    "mock": {
        "default_model": "mock-kmer-sketch",
        "max_context_bp": 4096,
        "recommended_hardware": "CPU / Apple M1 Pro (smoke test only)",
    },
    "dnabert2": {
        "default_model": "zhihan1996/DNABERT-2-117M",
        "max_context_bp": 4096,
        "recommended_hardware": "NVIDIA V100/A100 16-40GB (BF16/FP16)",
    },
    "prokbert": {
        "default_model": "neuralbioinfo/prokbert-mini-long",
        "max_context_bp": 4096,
        "recommended_hardware": "NVIDIA T4/V100/A100 16GB+",
    },
    "hyenadna": {
        "default_model": "LongSafari/hyenadna-medium-160k-seqlen-hf",
        "max_context_bp": 160000,
        "recommended_hardware": "NVIDIA A100 40-80GB (CUDA)",
    },
    "evo2": {
        "default_model": "arcinstitute/evo2_7b_base",
        "max_context_bp": 1000000,
        "recommended_hardware": "NVIDIA H100/A100 80GB (FP8/BF16, evo2 runtime)",
    },
}

_BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
_RC_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


@dataclass
class DNAFMConfig:
    backend: str = "mock"
    model_name: str | None = None
    window_size: int = 4096
    stride: int = 2048
    max_windows_per_genome: int = 64
    pooling: str = "mean_max"  # mean | mean_max | cls
    batch_size: int = 4
    precision: str = "fp16"  # fp16 | bf16 | fp32
    device: str = "auto"
    include_reverse_complement: bool = False
    embedding_dim_mock: int = 128

    def resolved_model_name(self) -> str:
        if self.model_name:
            return self.model_name
        if self.backend not in SUPPORTED_BACKENDS:
            raise ValueError(f"Unsupported backend {self.backend!r}. Choose from {sorted(SUPPORTED_BACKENDS)}.")
        return str(SUPPORTED_BACKENDS[self.backend]["default_model"])


def reverse_complement(seq: str) -> str:
    return seq.translate(_RC_TABLE)[::-1]


def read_fasta_records(fasta_path: str | Path) -> list[tuple[str, str]]:
    """Minimal FASTA parser returning [(contig_id, uppercase_sequence), ...]."""
    records: list[tuple[str, str]] = []
    header = None
    chunks: list[str] = []
    with Path(fasta_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks).upper()))
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if header is not None:
            records.append((header, "".join(chunks).upper()))
    return records


def slice_windows(
    sequence: str,
    window_size: int = 4096,
    stride: int = 2048,
    max_windows: int | None = None,
) -> list[tuple[int, int, str]]:
    """Slice a genome/contig sequence into deterministic (start, end, subseq) windows.

    If max_windows is set and fewer windows are budgeted than total length covers,
    windows are uniformly sampled across the full contig to avoid 5'-end bias.
    """
    seq = sequence.upper()
    n = len(seq)
    if n == 0:
        return []
    if n <= window_size:
        return [(0, n, seq)]

    starts = list(range(0, n - window_size + 1, stride))
    if starts[-1] + window_size < n:
        starts.append(n - window_size)

    if max_windows is not None and len(starts) > max_windows:
        idxs = np.linspace(0, len(starts) - 1, num=max_windows, dtype=int)
        starts = [starts[i] for i in idxs]

    return [(s, s + window_size, seq[s : s + window_size]) for s in starts]


def _mock_embed_windows(windows: Sequence[str], dim: int) -> np.ndarray:
    """Deterministic 3-mer frequency projection for smoke tests without GPU weights."""
    raw_dim = 64  # 4^3 trinucleotides
    feats = np.zeros((len(windows), raw_dim), dtype=np.float32)
    for row_i, seq in enumerate(windows):
        if len(seq) < 3:
            continue
        for i in range(len(seq) - 2):
            a = _BASE_TO_IDX.get(seq[i])
            b = _BASE_TO_IDX.get(seq[i + 1])
            c = _BASE_TO_IDX.get(seq[i + 2])
            if a is not None and b is not None and c is not None:
                feats[row_i, a * 16 + b * 4 + c] += 1.0
        total = feats[row_i].sum()
        if total > 0:
            feats[row_i] /= total
    if dim == raw_dim:
        return feats
    rng = np.random.default_rng(2026)
    proj = rng.standard_normal((raw_dim, dim), dtype=np.float32) / np.sqrt(raw_dim)
    return feats @ proj


class DNAFMExtractor:
    """Unified genome embedding extractor across DNA foundation model backends."""

    def __init__(self, config: DNAFMConfig | None = None) -> None:
        self.config = config or DNAFMConfig()
        if self.config.backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unknown backend {self.config.backend!r}. Expected one of {sorted(SUPPORTED_BACKENDS)}."
            )
        self._tokenizer = None
        self._model = None
        self._device = None

    def _resolve_device(self) -> str:
        if self.config.device != "auto":
            return self.config.device
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _lazy_load_hf_model(self) -> None:
        if self._model is not None:
            return
        if self.config.backend == "evo2":
            raise NotImplementedError(
                "Evo 2 (7B/40B StripedHyena-2) requires the dedicated `evo2` package and "
                "CUDA H100/A100 FP8/BF16 hardware. Run on OpenI/cloud GPU via the Evo 2 SDK."
            )
        import torch
        from transformers import AutoModel, AutoTokenizer

        model_id = self.config.resolved_model_name()
        self._device = self._resolve_device()
        dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        torch_dtype = dtype_map.get(self.config.precision, torch.float32)
        if self._device == "cpu":
            torch_dtype = torch.float32

        self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self._model = AutoModel.from_pretrained(
            model_id, trust_remote_code=True, torch_dtype=torch_dtype
        ).to(self._device)
        self._model.eval()

    def embed_windows(self, windows: Sequence[str]) -> np.ndarray:
        """Encode a list of DNA sequence windows -> shape (num_windows, hidden_dim)."""
        if not windows:
            raise ValueError("Cannot embed an empty window list.")
        if self.config.backend == "mock":
            return _mock_embed_windows(windows, dim=self.config.embedding_dim_mock)

        import torch

        self._lazy_load_hf_model()
        assert self._model is not None and self._tokenizer is not None and self._device is not None

        outs: list[np.ndarray] = []
        bs = self.config.batch_size
        with torch.no_grad():
            for i in range(0, len(windows), bs):
                batch = list(windows[i : i + bs])
                toks = self._tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.config.window_size,
                )
                toks = {k: v.to(self._device) for k, v in toks.items()}
                model_out = self._model(**toks)
                hidden = model_out[0] if isinstance(model_out, tuple) else model_out.last_hidden_state
                mask = toks.get("attention_mask")
                if self.config.pooling == "cls":
                    pooled = hidden[:, 0, :]
                elif mask is not None:
                    mask_f = mask.unsqueeze(-1).type_as(hidden)
                    pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
                else:
                    pooled = hidden.mean(dim=1)
                outs.append(pooled.float().cpu().numpy())
        return np.vstack(outs)

    def pool_genome_embeddings(self, window_embs: np.ndarray) -> np.ndarray:
        """Aggregate window-level embeddings (W, D) into a single genome representation."""
        if self.config.pooling == "mean_max":
            return np.concatenate([window_embs.mean(axis=0), window_embs.max(axis=0)], axis=-1)
        return window_embs.mean(axis=0)

    def embed_sequence(self, sequence: str) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Slice a full sequence/locus, embed windows (optionally RC-averaged), and pool."""
        windows = slice_windows(
            sequence,
            window_size=self.config.window_size,
            stride=self.config.stride,
            max_windows=self.config.max_windows_per_genome,
        )
        coords = [(s, e) for s, e, _ in windows]
        seqs = [sub for _, _, sub in windows]
        embs = self.embed_windows(seqs)
        if self.config.include_reverse_complement:
            rc_embs = self.embed_windows([reverse_complement(s) for s in seqs])
            embs = 0.5 * (embs + rc_embs)
        return self.pool_genome_embeddings(embs).astype(np.float32), coords

    def export_genome_embeddings(
        self,
        genome_ids: Iterable[str],
        fasta_paths: Iterable[str | Path],
        out_npz: str | Path,
        *,
        save_dtype: str = "float16",
    ) -> Path:
        """Batch-extract pooled genome embeddings and save as compressed .npz."""
        ids: list[str] = []
        vectors: list[np.ndarray] = []
        for gid, fpath in zip(genome_ids, fasta_paths):
            records = read_fasta_records(fpath)
            concat_seq = ("N" * 50).join(seq for _, seq in records)
            vec, _ = self.embed_sequence(concat_seq)
            ids.append(gid)
            vectors.append(vec)
        arr = np.vstack(vectors).astype(save_dtype)
        out_path = Path(out_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            genome_ids=np.array(ids, dtype=object),
            embeddings=arr,
            backend=np.array(self.config.backend),
            model_name=np.array(self.config.resolved_model_name()),
        )
        return out_path
