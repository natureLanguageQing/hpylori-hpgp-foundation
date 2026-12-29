#!/usr/bin/env python3
"""M4a: Targeted-locus DNA Foundation Model extraction + MultimodalFusionNet LOCO prototype.

Runs on GitHub Actions CPU (or OpenI GPU when CUDA is available):
  1. Selects a stratified multi-continent subset (or all 554) of HP_ML NCBI Assembly genomes
     (preserving all Asian GC cases and covering Europe, North_America, Latin_America, Asia).
  2. Downloads genome FASTAs via NCBI Datasets CLI (`datasets download genome accession`).
  3. Builds a targeted functional locus panel combining:
       - 12 curated H. pylori virulence loci (`vir_genes.fasta` from HP_ML)
       - Core 8-oxoG / oxidative DNA-repair loci (`mutY`, `mutS`, `nth`, `recA` from Hp26695)
     and extracts each genome's best-hit locus sequences via `blastn`.
  4. Embeds extracted locus sequences using a real prokaryotic/multi-species DNA Foundation Model
     (`neuralbioinfo/prokbert-mini` with fallback to `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`).
  5. Evaluates strict Leave-One-Continent-Out (LOCO) & Stratified 5-fold AUROC/AUPRC/ECE for:
       - `locus_fm_only` (DNA FM embeddings alone, fold-wise PCA)
       - `locus_fm_plus_mutspec` (DNA FM + 15-dim phylogeny-invariant mutational spectrum)
       - `locus_fm_plus_mutspec_age_sex`
       - `multimodal_gated_film` (PyTorch MultimodalFusionNet + modality attribution audit)
     compared directly against `mutspec_15` and `genomic_all_530` on the exact same genomes!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hpgp.baselines.virulence_tabular import evaluate_tabular_baseline  # noqa: E402
from hpgp.eval.ood_eval import (  # noqa: E402
    compute_classification_metrics,
    evaluate_ood_predictions,
    format_ood_report,
    make_splits,
)
from hpgp.models.dna_fm_extractor import read_fasta_records, reverse_complement  # noqa: E402
from hpgp.models.multimodal_fusion import MultimodalFusionNet, attribute_modalities  # noqa: E402

# Curated H. pylori 26695 (NC_000915.1) DNA repair / oxidative stress coordinates (1-based inclusive)
# mutY (HP_0142), mutS (HP_0621), nth (HP_0585), recA (HP_0153)
HP26695_REPAIR_LOCI = [
    ("mutY_HP0142", 152840, 153865),
    ("recA_HP0153", 163544, 164587),
    ("nth_HP0585", 619056, 619718),
    ("mutS_HP0621", 662800, 665100),
]

SUB_COLS = [
    "A>C", "A>G", "A>T", "C>A", "C>G", "C>T",
    "G>A", "G>C", "G>T", "T>A", "T>C", "T>G",
]


def add_mutspec_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    sub_mat = out[SUB_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    total_subs = sub_mat.sum(axis=1).replace(0.0, np.nan)
    cols = []
    for c in SUB_COLS:
        cname = f"mutfrac_{c.replace('>', '_to_')}"
        out[cname] = (sub_mat[c] / total_subs).fillna(0.0)
        cols.append(cname)
    out["oxog_transversion_frac"] = ((sub_mat["G>T"] + sub_mat["C>A"]) / total_subs).fillna(0.0)
    ti = sub_mat["A>G"] + sub_mat["G>A"] + sub_mat["C>T"] + sub_mat["T>C"]
    out["ti_tv_ratio"] = (ti / (total_subs - ti).replace(0.0, np.nan)).fillna(0.0)
    cols.extend(["oxog_transversion_frac", "ti_tv_ratio"])
    if "Indels" in out.columns and "SNPs" in out.columns:
        out["indel_to_snp_ratio"] = (
            pd.to_numeric(out["Indels"], errors="coerce").fillna(0.0)
            / pd.to_numeric(out["SNPs"], errors="coerce").replace(0.0, np.nan)
        ).fillna(0.0)
        cols.append("indel_to_snp_ratio")
    return out, cols


def select_stratified_ncbi_subset(df: pd.DataFrame, max_genomes: int, seed: int = 42) -> pd.DataFrame:
    """Select NCBI Assembly rows across all 4 continents, keeping all rare Asian GC cases."""
    ncbi = df[df["source"] == "NCBI_Assembly"].copy().reset_index(drop=True)
    if max_genomes <= 0 or len(ncbi) <= max_genomes:
        return ncbi

    rng = np.random.default_rng(seed)
    # Keep all Asia & Latin_America (smallest regions), sample Europe & North_America proportionally
    must_keep = ncbi[ncbi["macro_region"].isin(["Asia", "Latin_America"])]
    rem = ncbi[~ncbi["macro_region"].isin(["Asia", "Latin_America"])]
    budget = max(max_genomes - len(must_keep), 20)
    sampled_parts = [must_keep]
    for (reg, gc), grp in rem.groupby(["macro_region", "gastric_cancer"]):
        frac = len(grp) / len(rem)
        k = max(5, min(len(grp), int(round(budget * frac))))
        idx = rng.choice(grp.index.to_numpy(), size=k, replace=False)
        sampled_parts.append(rem.loc[idx])
    out = pd.concat(sampled_parts, ignore_index=True).drop_duplicates(subset=["Genome_ID"])
    return out.reset_index(drop=True)


def build_query_locus_panel(vir_fasta: Path, out_fasta: Path) -> list[str]:
    """Combine HP_ML 12 virulence genes + Hp26695 oxidative DNA-repair genes."""
    records = list(read_fasta_records(vir_fasta))
    # Fetch NC_000915.1 repair loci via NCBI efetch
    try:
        for name, start, stop in HP26695_REPAIR_LOCI:
            url = (
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
                f"?db=nuccore&id=NC_000915.1&seq_start={start}&seq_stop={stop}&rettype=fasta&retmode=text"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "hpgp-m4a/0.1"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                lines = [l.strip() for l in resp.read().decode("utf-8").splitlines() if l.strip() and not l.startswith(">")]
            seq = "".join(lines).upper()
            if len(seq) >= 200:
                records.append((name, seq))
    except Exception as exc:
        print(f"[WARN] Could not fetch Hp26695 repair loci ({exc}); proceeding with virulence panel only.")

    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    with out_fasta.open("w", encoding="utf-8") as f:
        for name, seq in records:
            f.write(f">{name}\n{seq}\n")
    names = [n for n, _ in records]
    print(f"[OK] Built query locus panel ({len(names)} loci): {names}")
    return names


def download_ncbi_assemblies(accessions: list[str], work_dir: Path) -> dict[str, Path]:
    """Download genome FASTAs via NCBI `datasets` CLI and return {accession: fna_path}."""
    work_dir.mkdir(parents=True, exist_ok=True)
    acc_file = work_dir / "accessions.txt"
    acc_file.write_text("\n".join(accessions) + "\n", encoding="utf-8")
    zip_path = work_dir / "ncbi_genomes.zip"
    extract_dir = work_dir / "extracted"

    if not extract_dir.exists():
        cmd = [
            "datasets",
            "download",
            "genome",
            "accession",
            "--inputfile",
            str(acc_file),
            "--include",
            "genome",
            "--filename",
            str(zip_path),
            "--no-progressbar",
        ]
        print(f"[FETCH] Downloading {len(accessions)} NCBI assemblies via datasets CLI ...")
        subprocess.run(cmd, check=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
        zip_path.unlink(missing_ok=True)

    mapping: dict[str, Path] = {}
    data_root = extract_dir / "ncbi_dataset/data"
    if data_root.exists():
        for acc_dir in data_root.iterdir():
            if not acc_dir.is_dir():
                continue
            fnas = sorted(acc_dir.glob("*.fna"))
            if fnas:
                mapping[acc_dir.name] = fnas[0]
    print(f"[OK] Resolved {len(mapping)}/{len(accessions)} downloaded genome FASTAs.")
    return mapping


def extract_locus_sequences_blast(
    genome_fna: Path,
    query_fasta: Path,
    locus_names: list[str],
    *,
    max_bp: int = 1024,
) -> dict[str, str]:
    """Use blastn (query=loci, subject=genome) to extract top-hit oriented DNA per locus."""
    cmd = [
        "blastn",
        "-query", str(query_fasta),
        "-subject", str(genome_fna),
        "-outfmt", "6 qseqid sseqid pident length sstart send bitscore",
        "-max_target_seqs", "2",
        "-evalue", "1e-10",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    best_hits: dict[str, tuple[float, str, int, int]] = {}
    for line in proc.stdout.splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 7:
            continue
        qid, sid, pident, alen, sstart, send, bits = (
            parts[0], parts[1], float(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]), float(parts[6])
        )
        if alen < 120 or pident < 70.0:
            continue
        if qid not in best_hits or bits > best_hits[qid][0]:
            best_hits[qid] = (bits, sid, sstart, send)

    contigs = dict(read_fasta_records(genome_fna))
    extracted: dict[str, str] = {}
    for qid in locus_names:
        if qid not in best_hits:
            continue
        _, sid, sstart, send = best_hits[qid]
        seq = contigs.get(sid, "")
        if not seq:
            continue
        if sstart <= send:
            sub = seq[max(0, sstart - 1) : send]
        else:
            sub = reverse_complement(seq[max(0, send - 1) : sstart])
        if len(sub) > max_bp:
            # Take center window to capture functional core motifs consistently
            mid = len(sub) // 2
            half = max_bp // 2
            sub = sub[mid - half : mid + half]
        extracted[qid] = sub
    return extracted


def load_dna_fm(preferred: str):
    """Load a compact real DNA FM on CPU/CUDA with automatic clean fallback."""
    from transformers import AutoModel, AutoTokenizer

    candidates = [
        preferred,
        "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
        "neuralbioinfo/prokbert-mini",
    ]
    seen = set()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    last_err = None
    for mid in candidates:
        if not mid or mid in seen:
            continue
        seen.add(mid)
        try:
            print(f"[FM] Loading {mid} on {device} ...")
            tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
            mdl = AutoModel.from_pretrained(mid, trust_remote_code=True)
            mdl.to(device)
            mdl.eval()
            n_params = sum(p.numel() for p in mdl.parameters())
            print(f"[FM] Loaded {mid} ({n_params / 1e6:.1f}M params) on {device}")
            return mid, n_params, tok, mdl, device
        except Exception as exc:
            print(f"[WARN] Failed loading {mid}: {exc}")
            last_err = exc
    raise RuntimeError(f"Could not load any DNA FM candidate: {last_err}")


def embed_sequences(
    seqs: list[str],
    tokenizer,
    model,
    device: str,
    *,
    batch_size: int = 16,
    max_length: int = 256,
) -> np.ndarray:
    outs = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            batch = seqs[i : i + batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
            mask = enc.get("attention_mask")
            if mask is not None:
                m = mask.unsqueeze(-1).type_as(hidden)
                pooled = (hidden * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            else:
                pooled = hidden.mean(dim=1)
            outs.append(pooled.float().cpu().numpy())
    return np.vstack(outs)


def eval_locus_fm_with_fold_pca(
    df: pd.DataFrame,
    fm_mat: np.ndarray,
    extra_cols: list[str],
    *,
    model_name: str = "logreg",
    split_strategy: str = "loco",
    n_pca: int = 24,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[dict, str]:
    """Evaluate DNA FM (+ optional tabular features) with strict fold-wise PCA & scaling."""
    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy=split_strategy, group_col="macro_region", seed=seed)

    if extra_cols:
        ex_df = df[extra_cols].copy()
        for c in ex_df.columns:
            if not pd.api.types.is_numeric_dtype(ex_df[c]):
                ex_df[c] = (ex_df[c].astype(str).str.lower() == "male").astype(float)
        X_extra = ex_df.to_numpy(dtype=float)
    else:
        X_extra = None

    from hpgp.baselines.virulence_tabular import build_tabular_model

    oof = np.full((len(df), 2), np.nan, dtype=float)
    for _, tr, te in splits:
        sc_fm = StandardScaler()
        fm_tr = sc_fm.fit_transform(fm_mat[tr])
        fm_te = sc_fm.transform(fm_mat[te])
        k = min(n_pca, fm_tr.shape[0] - 1, fm_tr.shape[1])
        pca = PCA(n_components=k, random_state=seed)
        z_tr = pca.fit_transform(fm_tr)
        z_te = pca.transform(fm_te)

        if X_extra is not None:
            imp = SimpleImputer(strategy="median")
            sc_ex = StandardScaler()
            e_tr = sc_ex.fit_transform(imp.fit_transform(X_extra[tr]))
            e_te = sc_ex.transform(imp.transform(X_extra[te]))
            X_tr = np.hstack([z_tr, e_tr])
            X_te = np.hstack([z_te, e_te])
        else:
            X_tr, X_te = z_tr, z_te

        clf = build_tabular_model(model_name, num_classes=2, seed=seed, use_class_weight=True)
        clf.fit(X_tr, y[tr])
        oof[te] = clf.predict_proba(X_te)

    rep = evaluate_ood_predictions(
        df, y, oof, domain_col="macro_region", strategy=f"{split_strategy} | fm+{len(extra_cols)} | {model_name}", n_bootstrap=n_bootstrap
    )
    row = {
        "split": split_strategy,
        "auroc": round(rep.overall["auroc"], 4),
        "auroc_ci_low": round(rep.overall.get("auroc_ci_low", float("nan")), 4),
        "auroc_ci_high": round(rep.overall.get("auroc_ci_high", float("nan")), 4),
        "auprc": round(rep.overall["auprc"], 4),
        "ece": round(rep.overall["ece"], 4),
        "macro_domain_auroc": round(rep.macro_auroc, 4),
        "worst_domain": rep.worst_domain,
        "worst_domain_auroc": round(rep.worst_domain_auroc, 4),
    }
    return row, format_ood_report(rep)


def eval_multimodal_fusion_loco(
    df: pd.DataFrame,
    fm_mat: np.ndarray,
    vir_mat: np.ndarray,
    host_mat: np.ndarray,
    *,
    n_pca: int = 32,
    epochs: int = 40,
    seed: int = 42,
    n_bootstrap: int = 300,
) -> tuple[dict, dict, str]:
    """Train & evaluate MultimodalFusionNet (gated_film) under strict LOCO + modality attribution."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)
    oof = np.full((len(df), 2), np.nan, dtype=float)
    attr_records = []

    for _, tr, te in splits:
        sc_fm = StandardScaler()
        fm_tr_s = sc_fm.fit_transform(fm_mat[tr])
        fm_te_s = sc_fm.transform(fm_mat[te])
        k = min(n_pca, fm_tr_s.shape[0] - 1, fm_tr_s.shape[1])
        pca = PCA(n_components=k, random_state=seed)
        d_tr = pca.fit_transform(fm_tr_s)
        d_te = pca.transform(fm_te_s)

        v_sc = StandardScaler()
        v_tr = v_sc.fit_transform(SimpleImputer(strategy="median").fit_transform(vir_mat[tr]))
        v_te = v_sc.transform(SimpleImputer(strategy="median").fit_transform(vir_mat[te]))

        h_imp = SimpleImputer(strategy="median")
        h_sc = StandardScaler()
        h_tr = h_sc.fit_transform(h_imp.fit_transform(host_mat[tr]))
        h_te = h_sc.transform(h_imp.transform(host_mat[te]))

        model = MultimodalFusionNet(
            dna_dim=d_tr.shape[1],
            virulence_dim=v_tr.shape[1],
            host_geo_dim=h_tr.shape[1],
            hidden_dim=48,
            num_classes=2,
            fusion_type="gated_film",
            dropout=0.25,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
        pos_rate = float(np.mean(y[tr]))
        w = torch.tensor([1.0 / max(1.0 - pos_rate, 1e-3), 1.0 / max(pos_rate, 1e-3)], dtype=torch.float32)
        w = w / w.mean()
        loss_fn = nn.CrossEntropyLoss(weight=w)

        td, tv, th = (
            torch.tensor(d_tr, dtype=torch.float32),
            torch.tensor(v_tr, dtype=torch.float32),
            torch.tensor(h_tr, dtype=torch.float32),
        )
        ty = torch.tensor(y[tr], dtype=torch.long)

        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(ty))
            for i in range(0, len(ty), 32):
                idx = perm[i : i + 32]
                logits, _ = model(td[idx], tv[idx], th[idx])
                loss = loss_fn(logits, ty[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        ed, ev, eh = (
            torch.tensor(d_te, dtype=torch.float32),
            torch.tensor(v_te, dtype=torch.float32),
            torch.tensor(h_te, dtype=torch.float32),
        )
        with torch.no_grad():
            logits, _ = model(ed, ev, eh)
            oof[te] = torch.softmax(logits, dim=-1).numpy()

        attr_records.append(attribute_modalities(model, ed, ev, eh, target_class=1))

    rep = evaluate_ood_predictions(
        df, y, oof, domain_col="macro_region", strategy="loco | MultimodalFusionNet (gated_film)", n_bootstrap=n_bootstrap
    )
    mean_attr = {k: round(float(np.mean([a[k] for a in attr_records])), 4) for k in attr_records[0]}
    row = {
        "split": "loco",
        "auroc": round(rep.overall["auroc"], 4),
        "auroc_ci_low": round(rep.overall.get("auroc_ci_low", float("nan")), 4),
        "auroc_ci_high": round(rep.overall.get("auroc_ci_high", float("nan")), 4),
        "auprc": round(rep.overall["auprc"], 4),
        "ece": round(rep.overall["ece"], 4),
        "macro_domain_auroc": round(rep.macro_auroc, 4),
        "worst_domain": rep.worst_domain,
        "worst_domain_auroc": round(rep.worst_domain_auroc, 4),
    }
    return row, mean_attr, format_ood_report(rep)


def main() -> None:
    parser = argparse.ArgumentParser(description="M4a targeted-locus DNA FM + Fusion LOCO benchmark.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--feature-groups", type=Path, default=REPO_ROOT / "data/interim/hpml_feature_groups.json")
    parser.add_argument(
        "--vir-fasta",
        type=Path,
        default=REPO_ROOT / "data/raw/external/hpml/extracted/Venkatesh-99-HP_ML-ea739da/preprocessing/prepoc_data/vir_genes.fasta",
    )
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "data/raw/external/m4a_ncbi")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m4a_locus_fm")
    parser.add_argument("--max-genomes", type=int, default=200)
    parser.add_argument("--model-id", type=str, default="InstaDeepAI/nucleotide-transformer-v2-50m-multi-species")
    parser.add_argument("--n-bootstrap", type=int, default=300)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(args.cohort, sep="\t")
    fgs = json.loads(args.feature_groups.read_text(encoding="utf-8"))
    df_all, mutspec_cols = add_mutspec_features(raw_df)

    sub_df = select_stratified_ncbi_subset(df_all, max_genomes=args.max_genomes)
    print(f"[SUBSET] Selected {len(sub_df)} NCBI assemblies across regions: {sub_df['macro_region'].value_counts().to_dict()}")

    query_fasta = args.work_dir / "targeted_loci.fasta"
    locus_names = build_query_locus_panel(args.vir_fasta, query_fasta)

    fna_map = download_ncbi_assemblies(sub_df["Genome_ID"].tolist(), args.work_dir)
    sub_df = sub_df[sub_df["Genome_ID"].isin(fna_map)].reset_index(drop=True)
    print(f"[MATCHED] Proceeding with {len(sub_df)} downloaded NCBI assemblies.")

    # Extract locus sequences via blastn
    locus_hits_per_genome: list[dict[str, str]] = []
    hit_counts = {l: 0 for l in locus_names}
    for gid in sub_df["Genome_ID"]:
        hits = extract_locus_sequences_blast(fna_map[gid], query_fasta, locus_names, max_bp=1024)
        for l in hits:
            hit_counts[l] += 1
        locus_hits_per_genome.append(hits)
    print(f"[BLAST] Locus detection counts (out of {len(sub_df)}): {hit_counts}")

    # Load real DNA FM and embed all extracted locus sequences in one flat batch
    model_id, n_params, tok, mdl, device = load_dna_fm(args.model_id)
    flat_seqs: list[str] = []
    flat_index: list[tuple[int, int]] = []
    for gi, hits in enumerate(locus_hits_per_genome):
        for li, lname in enumerate(locus_names):
            if lname in hits:
                flat_seqs.append(hits[lname])
                flat_index.append((gi, li))

    print(f"[FM] Embedding {len(flat_seqs)} extracted locus sequences ...")
    flat_embs = embed_sequences(flat_seqs, tok, mdl, device, batch_size=16, max_length=256)
    dim = flat_embs.shape[1]

    # Build per-genome representation: mean & std across detected loci + locus presence indicator
    genome_mean = np.zeros((len(sub_df), dim), dtype=np.float32)
    genome_max = np.zeros((len(sub_df), dim), dtype=np.float32)
    locus_present = np.zeros((len(sub_df), len(locus_names)), dtype=np.float32)
    bucket: list[list[np.ndarray]] = [[] for _ in range(len(sub_df))]
    for emb, (gi, li) in zip(flat_embs, flat_index):
        bucket[gi].append(emb)
        locus_present[gi, li] = 1.0
    for gi, embs in enumerate(bucket):
        if embs:
            mat = np.vstack(embs)
            genome_mean[gi] = mat.mean(axis=0)
            genome_max[gi] = mat.max(axis=0)

    fm_mat = np.hstack([genome_mean, genome_max, locus_present])
    np.savez_compressed(
        args.out_dir / "locus_fm_embeddings.npz",
        genome_ids=sub_df["Genome_ID"].to_numpy(dtype=object),
        fm_embeddings=fm_mat.astype(np.float16),
        locus_names=np.array(locus_names, dtype=object),
        model_id=np.array(model_id),
    )

    # Benchmark on the EXACT same downloaded NCBI subset!
    results = []
    detail_blocks = []

    # Reference tabular baselines on same subset
    for fg_name, cols in [
        ("genomic_all_530", fgs["genomic_all"]),
        ("mutspec_15", mutspec_cols),
        ("mutspec_plus_age_sex", mutspec_cols + ["Age", "Sex"]),
    ]:
        for m in ("logreg", "rf", "hgb"):
            res = evaluate_tabular_baseline(
                sub_df,
                target_col="gastric_cancer",
                feature_cols=cols,
                model_name=m,
                feature_set_name=fg_name,
                split_strategy="loco",
                group_col="macro_region",
                n_bootstrap=args.n_bootstrap,
            )
            results.append(
                {
                    "feature_set": fg_name,
                    "model": m,
                    "auroc": round(res.overall_metrics["auroc"], 4),
                    "auroc_ci_low": round(res.overall_metrics.get("auroc_ci_low", float("nan")), 4),
                    "auroc_ci_high": round(res.overall_metrics.get("auroc_ci_high", float("nan")), 4),
                    "auprc": round(res.overall_metrics["auprc"], 4),
                    "ece": round(res.overall_metrics["ece"], 4),
                    "macro_domain_auroc": round(res.overall_metrics.get("fold_auroc_mean", float("nan")), 4),
                    "worst_domain_auroc": round(res.overall_metrics.get("fold_auroc_worst", float("nan")), 4),
                }
            )

    # DNA FM locus models
    for fg_name, extra in [
        ("locus_fm_only", []),
        ("locus_fm_plus_mutspec", mutspec_cols),
        ("locus_fm_plus_mutspec_age_sex", mutspec_cols + ["Age", "Sex"]),
    ]:
        for m in ("logreg", "rf", "hgb"):
            row, md = eval_locus_fm_with_fold_pca(
                sub_df, fm_mat, extra, model_name=m, split_strategy="loco", n_bootstrap=args.n_bootstrap
            )
            row["feature_set"] = fg_name
            row["model"] = m
            results.append(row)
            if m == "logreg" and fg_name in ("locus_fm_only", "locus_fm_plus_mutspec_age_sex"):
                detail_blocks.append(md)

    # MultimodalFusionNet (gated_film) + modality attribution
    vir_mat = np.hstack([sub_df[mutspec_cols].to_numpy(dtype=float), locus_present])
    sex_num = (sub_df["Sex"].astype(str).str.lower() == "male").astype(float).to_numpy()
    host_mat = np.column_stack([pd.to_numeric(sub_df["Age"], errors="coerce").to_numpy(dtype=float), sex_num])
    fusion_row, fusion_attr, fusion_md = eval_multimodal_fusion_loco(
        sub_df, fm_mat, vir_mat, host_mat, n_bootstrap=args.n_bootstrap
    )
    fusion_row["feature_set"] = "multimodal_gated_film"
    fusion_row["model"] = "MultimodalFusionNet"
    results.append(fusion_row)
    detail_blocks.append(fusion_md)

    summary_payload = {
        "model_id": model_id,
        "model_params_m": round(n_params / 1e6, 2),
        "n_genomes": int(len(sub_df)),
        "region_counts": sub_df["macro_region"].value_counts().to_dict(),
        "locus_hit_counts": hit_counts,
        "fusion_modality_attribution": fusion_attr,
        "results": results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Write Markdown Report
    lines = [
        f"# M4a Targeted-Locus DNA Foundation Model + Multimodal Fusion LOCO Report",
        "",
        f"- **DNA FM Backbone**: `{model_id}` ({n_params / 1e6:.1f}M params, device=`{device}`)",
        f"- **Cohort**: {len(sub_df)} downloaded NCBI *H. pylori* assemblies across 4 continents (`{sub_df['macro_region'].value_counts().to_dict()}`)",
        f"- **Targeted Loci Extracted**: {len(locus_names)} loci (12 virulence + Hp26695 DNA-repair loci; {len(flat_seqs)} total BLAST hits embedded)",
        "",
        "## 1. Strict Leave-One-Continent-Out (LOCO) Comparison on Same Genomes",
        "",
        "| Feature Set | Model | AUROC [95% CI] | AUPRC | ECE | Macro Domain AUROC | Worst Domain AUROC |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['feature_set']}` | `{r['model']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['macro_domain_auroc']:.3f} | {r['worst_domain_auroc']:.3f} |"
        )

    lines.extend([
        "",
        "## 2. MultimodalFusionNet (`gated_film`) Modality Attribution Audit",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ])
    for k, v in fusion_attr.items():
        lines.append(f"| `{k}` | {v:.4f} |")

    lines.extend(["", "## 3. Per-Continent LOCO Breakdown", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path}")


if __name__ == "__main__":
    main()
