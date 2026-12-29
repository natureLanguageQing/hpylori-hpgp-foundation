#!/usr/bin/env python3
"""M6: Cross-Paradigm Biological Foundation Model Benchmark (DNA FM vs Protein LM)
+ PRJNA1419121 (HpRS PNAS 2026) 180 BioSample clinical-label audit.

Hypothesis tested on the full 553 NCBI H. pylori cohort (strict Leave-One-Continent-Out):
  Nucleotide DNA FMs still see synonymous (3rd-codon) substitutions that track bacterial
  geography/phylogeny. Translating key functional loci (`hopQII`, `hopQI`, `mutY_HP0142`,
  `nth_HP0585`, `cagA`, `vacAs1m1`) into their longest coding amino-acid frame and embedding
  with a Protein Language Model (`facebook/esm2_t12_35M_UR50D`) strips synonymous drift by
  construction.

Compares 3 distinct foundation model paradigms on the EXACT same 553 genomes & 6 key loci:
  1. Prokaryotic DNA FM   : `neuralbioinfo/prokbert-mini` (20.5M, reused from M4b artifact)
  2. Multi-species DNA FM : `InstaDeepAI/nucleotide-transformer-v2-50m-multi-species` (50M)
  3. Protein LM (pLM)     : `facebook/esm2_t12_35M_UR50D` (35M, translated AA sequences)
  4. Hybrid Fusion        : ProkBERT + ESM-2 + 8-oxoG MutSpec (+ Age/Sex)

Runs entirely on GitHub Actions (zero local compute).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hpgp.baselines.virulence_tabular import build_tabular_model  # noqa: E402
from hpgp.eval.ood_eval import evaluate_ood_predictions, format_ood_report, make_splits  # noqa: E402
from m4a_locus_dna_fm import (  # noqa: E402
    add_mutspec_features,
    build_query_locus_panel,
    download_ncbi_assemblies,
    embed_sequences,
    extract_locus_sequences_blast,
)

KEY_LOCI = ["hopQII", "hopQI", "mutY_HP0142", "nth_HP0585", "cagA", "vacAs1m1"]
HOPQ_MUTY = ["hopQII", "hopQI", "mutY_HP0142"]

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "AGT": "S", "AGC": "S", "CCT": "P", "CCC": "P",
    "CCA": "P", "CCG": "P", "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A",
    "GCA": "A", "GCG": "A", "TAT": "Y", "TAC": "Y", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R", "AGA": "R",
    "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G", "TAA": "*", "TAG": "*", "TGA": "*",
}


def translate_best_frame(dna: str) -> str:
    """Translate oriented DNA sequence in 3 forward frames and return longest stop-free peptide."""
    s = dna.upper()
    best_pep = ""
    for frame in range(3):
        aa = []
        for i in range(frame, len(s) - 2, 3):
            codon = s[i : i + 3]
            aa.append(CODON_TABLE.get(codon, "X"))
        full = "".join(aa)
        for seg in full.split("*"):
            if len(seg) > len(best_pep):
                best_pep = seg
    return best_pep if len(best_pep) >= 20 else "M" * 20


def audit_prjna1419121_biosamples() -> dict:
    """Fetch all BioSamples linked to PRJNA1419121 (HpRS PNAS 2026) and audit clinical labels."""
    out: dict = {"bioproject": "PRJNA1419121", "n_biosamples": 0, "attributes": {}, "host_disease_counts": {}}
    try:
        req = urllib.request.Request(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi?dbfrom=bioproject&db=biosample&id=1419121&retmode=json",
            headers={"User-Agent": "hpgp-m6/0.1"},
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            d = json.loads(resp.read())
        ids = d["linksets"][0]["linksetdbs"][0]["links"]
        out["n_biosamples"] = len(ids)
        attr_nonmissing = Counter()
        disease_counts = Counter()
        geo_counts = Counter()
        missing = {"", "missing", "not collected", "not applicable", "na", "n/a", "none", "unknown"}

        for i in range(0, len(ids), 100):
            chunk = ",".join(map(str, ids[i : i + 100]))
            req2 = urllib.request.Request(
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=biosample&id={chunk}&retmode=xml",
                headers={"User-Agent": "hpgp-m6/0.1"},
            )
            with urllib.request.urlopen(req2, timeout=30) as resp2:
                root = ET.fromstring(resp2.read())
            for bs in root.findall(".//BioSample"):
                for a in bs.findall(".//Attribute"):
                    k = a.attrib.get("harmonized_name") or a.attrib.get("attribute_name") or "unknown"
                    v = (a.text or "").strip()
                    if v.lower() not in missing:
                        attr_nonmissing[k] += 1
                        if k == "host_disease":
                            disease_counts[v] += 1
                        if k == "geo_loc_name":
                            geo_counts[v.split(":")[0].strip()] += 1
            time.sleep(0.4)
        out["attributes"] = dict(attr_nonmissing.most_common(20))
        out["host_disease_counts"] = dict(disease_counts.most_common(20))
        out["geo_counts"] = dict(geo_counts.most_common(10))
    except Exception as exc:
        out["error"] = str(exc)
    return out


def load_hf_encoder(model_id: str):
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[MODEL] Loading {model_id} on {device} ...")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModel.from_pretrained(model_id, trust_remote_code=True)
    mdl.to(device)
    mdl.eval()
    n_params = sum(p.numel() for p in mdl.parameters())
    print(f"[MODEL] Loaded {model_id} ({n_params / 1e6:.1f}M params)")
    return n_params, tok, mdl, device


def build_locus_emb_dict(
    n_genomes: int,
    hits_list: list[dict[str, str]],
    loci: list[str],
    tokenizer,
    model,
    device: str,
    *,
    translate_to_protein: bool = False,
    batch_size: int = 32,
    max_length: int = 256,
) -> dict[str, np.ndarray]:
    flat_seqs: list[str] = []
    flat_idx: list[tuple[int, str]] = []
    for gi, hits in enumerate(hits_list):
        for lname in loci:
            if lname in hits:
                seq = translate_best_frame(hits[lname]) if translate_to_protein else hits[lname]
                flat_seqs.append(seq)
                flat_idx.append((gi, lname))
    print(f"[EMBED] Encoding {len(flat_seqs)} {'protein' if translate_to_protein else 'DNA'} sequences ...")
    flat_embs = embed_sequences(flat_seqs, tokenizer, model, device, batch_size=batch_size, max_length=max_length)
    dim = flat_embs.shape[1]
    out = {l: np.zeros((n_genomes, dim), dtype=np.float32) for l in loci}
    for emb, (gi, lname) in zip(flat_embs, flat_idx):
        out[lname][gi] = emb
    return out


def eval_multi_backbone_loco(
    df: pd.DataFrame,
    emb_blocks: list[np.ndarray],
    extra_cols: list[str],
    *,
    model_name: str = "logreg_l2",
    pca_per_block: int = 6,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[dict, str]:
    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)

    if extra_cols:
        ex_df = df[extra_cols].copy()
        for c in ex_df.columns:
            if not pd.api.types.is_numeric_dtype(ex_df[c]):
                ex_df[c] = (ex_df[c].astype(str).str.lower() == "male").astype(float)
        X_extra = ex_df.to_numpy(dtype=float)
    else:
        X_extra = None

    oof = np.full((len(df), 2), np.nan, dtype=float)
    for _, tr, te in splits:
        tr_parts, te_parts = [], []
        for mat in emb_blocks:
            sc = StandardScaler()
            m_tr = sc.fit_transform(mat[tr])
            m_te = sc.transform(mat[te])
            k = min(pca_per_block, m_tr.shape[0] - 1, m_tr.shape[1])
            pca = PCA(n_components=k, random_state=seed)
            tr_parts.append(pca.fit_transform(m_tr))
            te_parts.append(pca.transform(m_te))
        if X_extra is not None:
            imp = SimpleImputer(strategy="median")
            sc_e = StandardScaler()
            tr_parts.append(sc_e.fit_transform(imp.fit_transform(X_extra[tr])))
            te_parts.append(sc_e.transform(imp.transform(X_extra[te])))

        X_tr = np.hstack(tr_parts)
        X_te = np.hstack(te_parts)
        if model_name == "logreg_l2":
            clf = LogisticRegression(max_iter=2000, C=0.25, class_weight="balanced", random_state=seed)
        else:
            clf = build_tabular_model(model_name, num_classes=2, seed=seed, use_class_weight=True)
        clf.fit(X_tr, y[tr])
        oof[te] = clf.predict_proba(X_te)

    rep = evaluate_ood_predictions(
        df, y, oof, domain_col="macro_region", strategy=f"loco | {model_name}", n_bootstrap=n_bootstrap
    )
    row = {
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


def make_m6_figure(fig_dir: Path, results: list[dict], single_locus_cmp: list[dict]) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 6: DNA FM vs Protein LM vs Hybrid Fusion under Strict LOCO (n=553)
    best = {}
    for r in results:
        k = r["experiment"]
        if k not in best or r["auroc"] > best[k]["auroc"]:
            best[k] = r

    order = [
        ("prokbert_hopq_only", "ProkBERT-mini\n(Prok. DNA FM)\nHopQ+MutY"),
        ("ntv2_hopq_only", "NT-v2-50M\n(Multi-sp. DNA FM)\nHopQ+MutY"),
        ("esm2_hopq_only", "ESM-2-35M\n(Protein LM)\nHopQ+MutY"),
        ("hybrid_dna_prot_mutspec", "Hybrid DNA+Prot\n+ 8-oxoG MutSpec\n(Pure Bacterial)"),
        ("esm2_mutspec_demo", "ESM-2-35M\n+ MutSpec\n+ Age/Sex"),
        ("hybrid_dna_prot_mutspec_demo", "Hybrid DNA+Prot\n+ MutSpec\n+ Age/Sex"),
    ]
    labels, ov, mac, wst = [], [], [], []
    for k, lbl in order:
        if k in best:
            labels.append(lbl)
            ov.append(best[k]["auroc"])
            mac.append(best[k]["macro_domain_auroc"])
            wst.append(best[k]["worst_domain_auroc"])

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=300)
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, ov, w, label="Overall LOCO AUROC", color="#1d4ed8")
    ax.bar(x, mac, w, label="Macro Continent AUROC", color="#10b981")
    ax.bar(x + w, wst, w, label="Worst Continent AUROC", color="#f59e0b")
    ax.axhline(0.50, color="#6b7280", linestyle="--", linewidth=1.1)
    for i in range(len(labels)):
        ax.text(x[i] - w, ov[i] + 0.012, f"{ov[i]:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(x[i], mac[i] + 0.012, f"{mac[i]:.2f}", ha="center", fontsize=8.5)
        ax.text(x[i] + w, wst[i] + 0.012, f"{wst[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_ylim(0.30, 0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Strict Leave-One-Continent-Out (LOCO) AUROC")
    ax.set_title("M6: Prokaryotic DNA FM vs Multi-Species DNA FM vs Protein LM (ESM-2) on 553 Genomes", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_m6_dna_vs_protein_fm.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M6 DNA FM vs Protein LM (ESM-2) LOCO benchmark.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--m4b-npz", type=Path, required=True)
    parser.add_argument(
        "--vir-fasta",
        type=Path,
        default=REPO_ROOT / "data/raw/external/hpml/extracted/Venkatesh-99-HP_ML-ea739da/preprocessing/prepoc_data/vir_genes.fasta",
    )
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "data/raw/external/m6_ncbi_553")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m6_dna_vs_protein")
    parser.add_argument("--n-bootstrap", type=int, default=300)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Part A: Audit PRJNA1419121 (HpRS PNAS 2026) 180 BioSamples
    hprs_bs_audit = audit_prjna1419121_biosamples()
    (args.out_dir / "prjna1419121_biosamples_audit.json").write_text(
        json.dumps(hprs_bs_audit, indent=2), encoding="utf-8"
    )
    print(f"[HpRS PRJNA1419121] BioSamples={hprs_bs_audit.get('n_biosamples')}, host_disease={hprs_bs_audit.get('host_disease_counts')}")

    # Part B: Load M4b ProkBERT embeddings & exact 553 genome order
    raw_df = pd.read_csv(args.cohort, sep="\t")
    df_all, mutspec_cols = add_mutspec_features(raw_df)
    m4b = np.load(args.m4b_npz, allow_pickle=True)
    gids = [str(x) for x in m4b["genome_ids"].tolist()]
    df = df_all.set_index("Genome_ID").loc[gids].reset_index()
    prok_embs = {l: m4b[f"emb_{l}"].astype(np.float32) for l in KEY_LOCI if f"emb_{l}" in m4b}
    print(f"[OK] Aligned {len(df)} genomes from M4b ProkBERT artifact.")

    # Download same 553 NCBI assemblies & extract 6 key loci via blastn
    query_fasta = args.work_dir / "key_loci.fasta"
    all_names = build_query_locus_panel(args.vir_fasta, query_fasta)
    active_loci = [l for l in KEY_LOCI if l in all_names]
    fna_map = download_ncbi_assemblies(gids, args.work_dir)

    hits_list = []
    for gid in gids:
        if gid in fna_map:
            hits_list.append(extract_locus_sequences_blast(fna_map[gid], query_fasta, active_loci, max_bp=1024))
        else:
            hits_list.append({})

    # 1. Embed with Protein LM: ESM-2 35M (translated AA sequences)
    esm_id = "facebook/esm2_t12_35M_UR50D"
    esm_params, esm_tok, esm_mdl, device = load_hf_encoder(esm_id)
    esm_embs = build_locus_emb_dict(
        len(df), hits_list, active_loci, esm_tok, esm_mdl, device,
        translate_to_protein=True, batch_size=32, max_length=340,
    )
    del esm_mdl, esm_tok

    # 2. Embed with Multi-species DNA FM: Nucleotide Transformer v2 50M (with graceful fallback)
    nt_id = "InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"
    nt_embs = None
    nt_params = 0
    try:
        nt_params, nt_tok, nt_mdl, device = load_hf_encoder(nt_id)
        nt_embs = build_locus_emb_dict(
            len(df), hits_list, active_loci, nt_tok, nt_mdl, device,
            translate_to_protein=False, batch_size=16, max_length=256,
        )
        del nt_mdl, nt_tok
    except Exception as exc:
        print(f"[WARN] Could not run NT-v2-50M ({exc}); continuing with ProkBERT vs ESM-2.")

    # Save new ESM-2 (+ NT-v2) embeddings for reuse
    save_payload = {"genome_ids": np.array(gids, dtype=object), "loci": np.array(active_loci, dtype=object)}
    for l in active_loci:
        save_payload[f"esm2_{l}"] = esm_embs[l].astype(np.float16)
        if nt_embs is not None:
            save_payload[f"ntv2_{l}"] = nt_embs[l].astype(np.float16)
    np.savez_compressed(args.out_dir / "m6_esm2_ntv2_embeddings_553.npz", **save_payload)

    # Single-locus head-to-head: ProkBERT vs NT-v2 vs ESM-2 on the 6 key loci
    single_cmp = []
    for l in active_loci:
        for bname, edict in [("ProkBERT-mini", prok_embs), ("ESM-2-35M", esm_embs)] + (
            [("NT-v2-50M", nt_embs)] if nt_embs is not None else []
        ):
            if l not in edict:
                continue
            r, _ = eval_multi_backbone_loco(df, [edict[l]], [], model_name="logreg_l2", pca_per_block=8, n_bootstrap=200)
            single_cmp.append({"locus": l, "backbone": bname, **r})

    # Multi-backbone comparison on HopQ + MutY axis
    results = []
    detail_blocks = []
    exps = [
        ("prokbert_hopq_only", [prok_embs[l] for l in HOPQ_MUTY], []),
        ("esm2_hopq_only", [esm_embs[l] for l in HOPQ_MUTY], []),
        ("prokbert_mutspec_demo", [prok_embs[l] for l in HOPQ_MUTY], mutspec_cols + ["Age", "Sex"]),
        ("esm2_mutspec_demo", [esm_embs[l] for l in HOPQ_MUTY], mutspec_cols + ["Age", "Sex"]),
        ("hybrid_dna_prot_only", [prok_embs[l] for l in HOPQ_MUTY] + [esm_embs[l] for l in HOPQ_MUTY], []),
        ("hybrid_dna_prot_mutspec", [prok_embs[l] for l in HOPQ_MUTY] + [esm_embs[l] for l in HOPQ_MUTY], mutspec_cols),
        ("hybrid_dna_prot_mutspec_demo", [prok_embs[l] for l in HOPQ_MUTY] + [esm_embs[l] for l in HOPQ_MUTY], mutspec_cols + ["Age", "Sex"]),
    ]
    if nt_embs is not None:
        exps.insert(1, ("ntv2_hopq_only", [nt_embs[l] for l in HOPQ_MUTY], []))
        exps.insert(4, ("ntv2_mutspec_demo", [nt_embs[l] for l in HOPQ_MUTY], mutspec_cols + ["Age", "Sex"]))

    for exp_name, blocks, extra in exps:
        for m in ("logreg_l2", "rf", "hgb"):
            r, md = eval_multi_backbone_loco(df, blocks, extra, model_name=m, pca_per_block=6, n_bootstrap=args.n_bootstrap)
            r["experiment"] = exp_name
            r["model"] = m
            results.append(r)
            if m in ("logreg_l2", "hgb") and exp_name in ("esm2_hopq_only", "hybrid_dna_prot_mutspec", "hybrid_dna_prot_mutspec_demo"):
                detail_blocks.append(f"#### {exp_name} ({m})\n" + md)
            print(
                f"[M6 LOCO] {exp_name:30s} | {m:9s} | AUROC={r['auroc']:.3f} "
                f"[{r['auroc_ci_low']:.3f},{r['auroc_ci_high']:.3f}] | "
                f"macro={r['macro_domain_auroc']:.3f} | worst={r['worst_domain']} ({r['worst_domain_auroc']:.3f})"
            )

    make_m6_figure(args.out_dir / "figures", results, single_cmp)

    (args.out_dir / "summary.json").write_text(
        json.dumps(
            {
                "hprs_prjna1419121_audit": hprs_bs_audit,
                "esm2_params_m": round(esm_params / 1e6, 2),
                "ntv2_params_m": round(nt_params / 1e6, 2),
                "single_locus_comparison": single_cmp,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        f"# M6 Report: Prokaryotic DNA FM (`ProkBERT-mini`) vs Multi-Species DNA FM (`NT-v2-50M`) vs Protein LM (`ESM-2-35M`) on 553 Genomes",
        "",
        "## 1. `PRJNA1419121` (`HpRS` *PNAS* 2026) BioSample Clinical-Label Audit",
        f"- Linked BioSamples: **{hprs_bs_audit.get('n_biosamples', 0)}**",
        f"- `host_disease` non-missing breakdown: `{json.dumps(hprs_bs_audit.get('host_disease_counts', {}))}`",
        f"- `geo_loc_name` breakdown: `{json.dumps(hprs_bs_audit.get('geo_counts', {}))}`",
        "",
        "## 2. Head-to-Head Single-Locus LOCO AUROC: DNA FM vs Protein LM",
        "",
        "| Locus | Backbone | LOCO AUROC [95% CI] | AUPRC | Macro AUROC | Worst Domain |",
        "|---|---|---|---:|---:|---|",
    ]
    for r in single_cmp:
        lines.append(
            f"| `{r['locus']}` | `{r['backbone']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend([
        "",
        "## 3. HopQ + MutY Axis Multi-Backbone & Hybrid DNA+Protein LOCO Benchmark (n=553)",
        "",
        "| Experiment | Model | LOCO AUROC [95% CI] | AUPRC | ECE | Macro Domain AUROC | Worst Domain |",
        "|---|---|---|---:|---:|---:|---|",
    ])
    for r in results:
        lines.append(
            f"| `{r['experiment']}` | `{r['model']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend(["", "## 4. Per-Continent LOCO Breakdown (Key Hybrid & ESM-2 Models)", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path}")


if __name__ == "__main__":
    main()
