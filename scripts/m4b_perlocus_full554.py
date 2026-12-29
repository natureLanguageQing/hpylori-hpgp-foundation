#!/usr/bin/env python3
"""M4b: Full 554-genome NCBI cohort per-locus ProkBERT-mini attribution, LOCO fusion,
and publication-grade 300 DPI figures for teaching/video presentation.

Runs entirely on GitHub Actions (zero local compute).
Outputs under outputs/m4b_perlocus_554/:
  - REPORT.md
  - summary.json
  - perlocus_ranking.csv
  - perlocus_embeddings_554.npz
  - figures/fig1_ood_collapse.png
  - figures/fig2_perlocus_prokbert_ranking.png
  - figures/fig3_model_progression_loco.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hpgp.baselines.virulence_tabular import build_tabular_model, evaluate_tabular_baseline  # noqa: E402
from hpgp.eval.ood_eval import (  # noqa: E402
    compute_classification_metrics,
    evaluate_ood_predictions,
    format_ood_report,
    make_splits,
)
from hpgp.models.multimodal_fusion import MultimodalFusionNet, attribute_modalities  # noqa: E402
from m4a_locus_dna_fm import (  # noqa: E402
    HP26695_REPAIR_LOCI,
    add_mutspec_features,
    build_query_locus_panel,
    download_ncbi_assemblies,
    embed_sequences,
    extract_locus_sequences_blast,
    load_dna_fm,
)

REPAIR_NAMES = {name for name, _, _ in HP26695_REPAIR_LOCI}


def eval_single_locus_loco(
    df: pd.DataFrame,
    locus_emb: np.ndarray,
    present_mask: np.ndarray,
    *,
    n_pca: int = 8,
    seed: int = 42,
) -> dict[str, float]:
    """Evaluate a single locus's ProkBERT embeddings under strict LOCO."""
    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)
    oof = np.full((len(df), 2), np.nan, dtype=float)

    for _, tr, te in splits:
        # Combine locus presence flag + fold-PCA of locus embeddings
        sc = StandardScaler()
        x_tr = sc.fit_transform(locus_emb[tr])
        x_te = sc.transform(locus_emb[te])
        k = min(n_pca, x_tr.shape[0] - 1, x_tr.shape[1])
        pca = PCA(n_components=k, random_state=seed)
        z_tr = np.hstack([pca.fit_transform(x_tr), present_mask[tr, None]])
        z_te = np.hstack([pca.transform(x_te), present_mask[te, None]])

        clf = LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=seed)
        clf.fit(z_tr, y[tr])
        oof[te] = clf.predict_proba(z_te)

    rep = evaluate_ood_predictions(df, y, oof, domain_col="macro_region", strategy="loco", n_bootstrap=200)
    return {
        "auroc": round(rep.overall["auroc"], 4),
        "auroc_ci_low": round(rep.overall.get("auroc_ci_low", float("nan")), 4),
        "auroc_ci_high": round(rep.overall.get("auroc_ci_high", float("nan")), 4),
        "auprc": round(rep.overall["auprc"], 4),
        "macro_domain_auroc": round(rep.macro_auroc, 4),
        "worst_domain": rep.worst_domain,
        "worst_domain_auroc": round(rep.worst_domain_auroc, 4),
    }


def eval_perlocus_concat_loco(
    df: pd.DataFrame,
    per_locus_embs: dict[str, np.ndarray],
    locus_present: np.ndarray,
    extra_cols: list[str],
    *,
    model_name: str = "logreg",
    pca_per_locus: int = 4,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[dict, str]:
    """Concatenate fold-wise PCA per locus (+ presence + optional tabular) and run strict LOCO."""
    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)
    locus_names = list(per_locus_embs.keys())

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
        tr_blocks = [locus_present[tr]]
        te_blocks = [locus_present[te]]
        for lname in locus_names:
            mat = per_locus_embs[lname]
            sc = StandardScaler()
            m_tr = sc.fit_transform(mat[tr])
            m_te = sc.transform(mat[te])
            k = min(pca_per_locus, m_tr.shape[0] - 1, m_tr.shape[1])
            pca = PCA(n_components=k, random_state=seed)
            tr_blocks.append(pca.fit_transform(m_tr))
            te_blocks.append(pca.transform(m_te))

        if X_extra is not None:
            imp = SimpleImputer(strategy="median")
            sc_e = StandardScaler()
            tr_blocks.append(sc_e.fit_transform(imp.fit_transform(X_extra[tr])))
            te_blocks.append(sc_e.transform(imp.transform(X_extra[te])))

        X_tr = np.hstack(tr_blocks)
        X_te = np.hstack(te_blocks)
        clf = build_tabular_model(model_name, num_classes=2, seed=seed, use_class_weight=True)
        clf.fit(X_tr, y[tr])
        oof[te] = clf.predict_proba(X_te)

    rep = evaluate_ood_predictions(
        df, y, oof, domain_col="macro_region", strategy=f"loco | perlocus+{len(extra_cols)} | {model_name}", n_bootstrap=n_bootstrap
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


def eval_fusion_full554_loco(
    df: pd.DataFrame,
    pooled_fm: np.ndarray,
    vir_mat: np.ndarray,
    host_mat: np.ndarray,
    *,
    n_pca: int = 32,
    epochs: int = 45,
    seed: int = 42,
    n_bootstrap: int = 300,
) -> tuple[dict, dict, str]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)
    oof = np.full((len(df), 2), np.nan, dtype=float)
    attrs = []

    for _, tr, te in splits:
        sc_fm = StandardScaler()
        d_tr_s = sc_fm.fit_transform(pooled_fm[tr])
        d_te_s = sc_fm.transform(pooled_fm[te])
        pca = PCA(n_components=min(n_pca, d_tr_s.shape[0] - 1, d_tr_s.shape[1]), random_state=seed)
        d_tr, d_te = pca.fit_transform(d_tr_s), pca.transform(d_te_s)

        v_imp = SimpleImputer(strategy="median")
        v_sc = StandardScaler()
        v_tr = v_sc.fit_transform(v_imp.fit_transform(vir_mat[tr]))
        v_te = v_sc.transform(v_imp.transform(vir_mat[te]))

        h_imp = SimpleImputer(strategy="median")
        h_sc = StandardScaler()
        h_tr = h_sc.fit_transform(h_imp.fit_transform(host_mat[tr]))
        h_te = h_sc.transform(h_imp.transform(host_mat[te]))

        model = MultimodalFusionNet(
            dna_dim=d_tr.shape[1],
            virulence_dim=v_tr.shape[1],
            host_geo_dim=h_tr.shape[1],
            hidden_dim=64,
            num_classes=2,
            fusion_type="gated_film",
            dropout=0.3,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2)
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
        attrs.append(attribute_modalities(model, ed, ev, eh, target_class=1))

    rep = evaluate_ood_predictions(
        df, y, oof, domain_col="macro_region", strategy="loco | MultimodalFusionNet (n=554)", n_bootstrap=n_bootstrap
    )
    mean_attr = {k: round(float(np.mean([a[k] for a in attrs])), 4) for k in attrs[0]}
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
    return row, mean_attr, format_ood_report(rep)


def make_video_figures(
    fig_dir: Path,
    locus_df: pd.DataFrame,
    results: list[dict],
    n_genomes: int,
) -> None:
    """Generate clean, high-contrast 300 DPI figures suitable for slides & teaching videos."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: The "0.93 AUROC Illusion" (M1 verified numbers across split regimes on 1,362 genomes)
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
    regimes = ["Stratified 5-Fold\n(In-Domain Random)", "Leave-Source-Out\n(EnteroBase ↔ NCBI)", "Leave-One-Continent-Out\n(Cross-Continent OOD)"]
    genomic_scores = [0.925, 0.773, 0.548]
    combined_scores = [0.934, 0.785, 0.594]
    x = np.arange(len(regimes))
    w = 0.34
    b1 = ax.bar(x - w / 2, genomic_scores, w, label="Genomic Only (530 engineered features)", color="#3b82f6")
    b2 = ax.bar(x + w / 2, combined_scores, w, label="Combined (Genomic + Age/Sex)", color="#f97316")
    ax.axhline(0.50, color="#6b7280", linestyle="--", linewidth=1.2, label="Random Chance (0.50)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.set_ylim(0.35, 1.04)
    ax.set_ylabel("AUROC (Best GBDT)")
    ax.set_title("Why Random Split AUROC ~0.93 Fails Across Continents (HP_ML, n=1,362)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_ood_collapse.png", dpi=300)
    plt.close(fig)

    # Fig 2: Per-Locus ProkBERT-mini LOCO AUROC Ranking (Virulence vs DNA Repair)
    sdf = locus_df.sort_values("auroc", ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, 6.0), dpi=300)
    colors = ["#2563eb" if t == "DNA_Repair" else "#dc2626" for t in sdf["category"]]
    y_pos = np.arange(len(sdf))
    ax.barh(y_pos, sdf["auroc"], color=colors, alpha=0.88)
    ax.axvline(0.50, color="#6b7280", linestyle="--", linewidth=1.2)
    for i, (_, r) in enumerate(sdf.iterrows()):
        ax.text(r["auroc"] + 0.008, i, f"{r['auroc']:.3f} (n={int(r['n_hits'])})", va="center", fontsize=9.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sdf["locus"])
    ax.set_xlim(0.35, max(0.75, float(sdf["auroc"].max()) + 0.12))
    ax.set_xlabel("Leave-One-Continent-Out (LOCO) AUROC")
    ax.set_title(f"Per-Locus ProkBERT-mini (20.5M) Cross-Continent Signal (n={n_genomes} NCBI Genomes)", fontweight="bold")
    from matplotlib.patches import Patch
    ax.legend(
        handles=[Patch(color="#dc2626", label="Virulence Locus"), Patch(color="#2563eb", label="8-oxoG DNA Repair Locus")],
        frameon=False,
        loc="lower right",
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_perlocus_prokbert_ranking.png", dpi=300)
    plt.close(fig)

    # Fig 3: Model Progression on Same Full NCBI Cohort under Strict LOCO
    best_by_set: dict[str, dict] = {}
    for r in results:
        fs = r["feature_set"]
        if fs not in best_by_set or r["auroc"] > best_by_set[fs]["auroc"]:
            best_by_set[fs] = r
    order = [
        ("genomic_all_530", "530-dim\nEngineered"),
        ("mutspec_15", "15-dim 8-oxoG\nMutSpec"),
        ("perlocus_fm_only", "ProkBERT-mini\nPer-Locus Only"),
        ("perlocus_fm_plus_mutspec", "ProkBERT +\nMutSpec"),
        ("perlocus_fm_plus_mutspec_age_sex", "ProkBERT +\nMutSpec + Age/Sex"),
        ("multimodal_gated_film", "Gated-FiLM\nNeural Fusion"),
    ]
    labels, overall_v, macro_v, worst_v = [], [], [], []
    for key, lbl in order:
        if key in best_by_set:
            labels.append(lbl)
            overall_v.append(best_by_set[key]["auroc"])
            macro_v.append(best_by_set[key]["macro_domain_auroc"])
            worst_v.append(best_by_set[key]["worst_domain_auroc"])

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, overall_v, w, label="Overall LOCO AUROC", color="#1d4ed8")
    ax.bar(x, macro_v, w, label="Macro Continent AUROC", color="#10b981")
    ax.bar(x + w, worst_v, w, label="Worst Continent AUROC", color="#f59e0b")
    ax.axhline(0.50, color="#6b7280", linestyle="--", linewidth=1.1)
    for i in range(len(labels)):
        ax.text(x[i] - w, overall_v[i] + 0.012, f"{overall_v[i]:.2f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(x[i], macro_v[i] + 0.012, f"{macro_v[i]:.2f}", ha="center", fontsize=8.5)
        ax.text(x[i] + w, worst_v[i] + 0.012, f"{worst_v[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_ylim(0.25, 0.85)
    ax.set_ylabel("AUROC (Strict Leave-One-Continent-Out)")
    ax.set_title(f"Cross-Continent OOD Progression on Full NCBI Cohort (n={n_genomes})", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_model_progression_loco.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M4b full-554 per-locus ProkBERT attribution & figures.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--feature-groups", type=Path, default=REPO_ROOT / "data/interim/hpml_feature_groups.json")
    parser.add_argument(
        "--vir-fasta",
        type=Path,
        default=REPO_ROOT / "data/raw/external/hpml/extracted/Venkatesh-99-HP_ML-ea739da/preprocessing/prepoc_data/vir_genes.fasta",
    )
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "data/raw/external/m4b_ncbi_554")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m4b_perlocus_554")
    parser.add_argument("--model-id", type=str, default="neuralbioinfo/prokbert-mini")
    parser.add_argument("--n-bootstrap", type=int, default=300)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(args.cohort, sep="\t")
    fgs = json.loads(args.feature_groups.read_text(encoding="utf-8"))
    df_all, mutspec_cols = add_mutspec_features(raw_df)

    # Full NCBI Assembly cohort (554 genomes across all 4 continents)
    sub_df = df_all[df_all["source"] == "NCBI_Assembly"].copy().reset_index(drop=True)
    print(f"[COHORT] Full NCBI_Assembly subset: {len(sub_df)} genomes | regions={sub_df['macro_region'].value_counts().to_dict()}")

    query_fasta = args.work_dir / "targeted_loci.fasta"
    locus_names = build_query_locus_panel(args.vir_fasta, query_fasta)

    fna_map = download_ncbi_assemblies(sub_df["Genome_ID"].tolist(), args.work_dir)
    sub_df = sub_df[sub_df["Genome_ID"].isin(fna_map)].reset_index(drop=True)
    n_genomes = len(sub_df)
    print(f"[MATCHED] Proceeding with {n_genomes} downloaded NCBI assemblies.")

    # Extract per-locus sequences via blastn
    hits_list: list[dict[str, str]] = []
    hit_counts = {l: 0 for l in locus_names}
    for gid in sub_df["Genome_ID"]:
        hits = extract_locus_sequences_blast(fna_map[gid], query_fasta, locus_names, max_bp=1024)
        for l in hits:
            hit_counts[l] += 1
        hits_list.append(hits)
    print(f"[BLAST] Hit counts across {n_genomes} genomes: {hit_counts}")

    # Load ProkBERT-mini and embed all hits in one flat pass
    model_id, n_params, tok, mdl, device = load_dna_fm(args.model_id)
    flat_seqs: list[str] = []
    flat_index: list[tuple[int, str]] = []
    for gi, hits in enumerate(hits_list):
        for lname in locus_names:
            if lname in hits:
                flat_seqs.append(hits[lname])
                flat_index.append((gi, lname))

    print(f"[FM] Embedding {len(flat_seqs)} locus sequences with {model_id} ...")
    flat_embs = embed_sequences(flat_seqs, tok, mdl, device, batch_size=32, max_length=256)
    dim = flat_embs.shape[1]

    # Store per-locus embedding matrices (n_genomes, dim) + presence matrix
    per_locus_embs = {l: np.zeros((n_genomes, dim), dtype=np.float32) for l in locus_names}
    locus_present = np.zeros((n_genomes, len(locus_names)), dtype=np.float32)
    locus_to_idx = {l: i for i, l in enumerate(locus_names)}
    for emb, (gi, lname) in zip(flat_embs, flat_index):
        per_locus_embs[lname][gi] = emb
        locus_present[gi, locus_to_idx[lname]] = 1.0

    # Save compressed per-locus embeddings for downstream reuse
    save_dict = {
        "genome_ids": sub_df["Genome_ID"].to_numpy(dtype=object),
        "locus_names": np.array(locus_names, dtype=object),
        "locus_present": locus_present.astype(np.float16),
        "model_id": np.array(model_id),
    }
    for lname, mat in per_locus_embs.items():
        save_dict[f"emb_{lname}"] = mat.astype(np.float16)
    np.savez_compressed(args.out_dir / "perlocus_embeddings_554.npz", **save_dict)

    # 1. Per-Locus Standalone LOCO Attribution Ranking
    locus_rows = []
    for li, lname in enumerate(locus_names):
        if hit_counts[lname] < 20:
            continue
        m = eval_single_locus_loco(sub_df, per_locus_embs[lname], locus_present[:, li])
        locus_rows.append(
            {
                "locus": lname,
                "category": "DNA_Repair" if lname in REPAIR_NAMES else "Virulence",
                "n_hits": hit_counts[lname],
                "hit_rate": round(hit_counts[lname] / n_genomes, 3),
                **m,
            }
        )
    locus_df = pd.DataFrame(locus_rows).sort_values("auroc", ascending=False).reset_index(drop=True)
    locus_df.to_csv(args.out_dir / "perlocus_ranking.csv", index=False)

    # 2. Full Comparison on the EXACT same 554 NCBI genomes
    results = []
    detail_blocks = []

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

    active_loci = {l: per_locus_embs[l] for l in locus_names if hit_counts[l] >= 20}
    for fg_name, extra in [
        ("perlocus_fm_only", []),
        ("perlocus_fm_plus_mutspec", mutspec_cols),
        ("perlocus_fm_plus_mutspec_age_sex", mutspec_cols + ["Age", "Sex"]),
    ]:
        for m in ("logreg", "rf", "hgb"):
            row, md = eval_perlocus_concat_loco(
                sub_df, active_loci, locus_present, extra, model_name=m, pca_per_locus=4, n_bootstrap=args.n_bootstrap
            )
            row["feature_set"] = fg_name
            row["model"] = m
            results.append(row)
            if m == "logreg" and fg_name in ("perlocus_fm_only", "perlocus_fm_plus_mutspec_age_sex"):
                detail_blocks.append(md)

    # Pooled FM + MutSpec + Age/Sex in MultimodalFusionNet (gated_film) on full 554 cohort
    pooled_mean = np.mean(np.stack(list(active_loci.values()), axis=0), axis=0)
    pooled_max = np.max(np.stack(list(active_loci.values()), axis=0), axis=0)
    pooled_fm = np.hstack([pooled_mean, pooled_max, locus_present])
    vir_mat = np.hstack([sub_df[mutspec_cols].to_numpy(dtype=float), locus_present])
    sex_num = (sub_df["Sex"].astype(str).str.lower() == "male").astype(float).to_numpy()
    host_mat = np.column_stack([pd.to_numeric(sub_df["Age"], errors="coerce").to_numpy(dtype=float), sex_num])
    f_row, f_attr, f_md = eval_fusion_full554_loco(sub_df, pooled_fm, vir_mat, host_mat, n_bootstrap=args.n_bootstrap)
    f_row["feature_set"] = "multimodal_gated_film"
    f_row["model"] = "MultimodalFusionNet"
    results.append(f_row)
    detail_blocks.append(f_md)

    # 3. Generate 300 DPI video-ready figures
    make_video_figures(args.out_dir / "figures", locus_df, results, n_genomes)

    payload = {
        "model_id": model_id,
        "model_params_m": round(n_params / 1e6, 2),
        "n_genomes": n_genomes,
        "n_hits_embedded": len(flat_seqs),
        "region_counts": sub_df["macro_region"].value_counts().to_dict(),
        "perlocus_ranking": locus_rows,
        "fusion_modality_attribution": f_attr,
        "results": results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 4. Write Markdown Report
    lines = [
        f"# M4b Full NCBI Cohort (n={n_genomes}) Per-Locus `ProkBERT-mini` Attribution & LOCO Report",
        "",
        f"- **DNA FM Backbone**: `{model_id}` ({n_params / 1e6:.1f}M params, device=`{device}`)",
        f"- **Cohort**: {n_genomes} NCBI *H. pylori* genomes (`{sub_df['macro_region'].value_counts().to_dict()}`)",
        f"- **BLAST Extracted & Embedded Hits**: {len(flat_seqs)} locus sequences across {len(active_loci)} active loci",
        "",
        "## 1. Per-Locus Standalone `ProkBERT-mini` Cross-Continent LOCO Ranking",
        "",
        "| Rank | Locus | Category | Hits (Rate) | LOCO AUROC [95% CI] | AUPRC | Macro AUROC | Worst Domain |",
        "|---:|---|---|---:|---|---:|---:|---|",
    ]
    for idx, (_, r) in enumerate(locus_df.iterrows(), start=1):
        lines.append(
            f"| {idx} | `{r['locus']}` | `{r['category']}` | {int(r['n_hits'])} ({r['hit_rate']:.0%}) | "
            f"**{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend([
        "",
        "## 2. Full Cohort LOCO Benchmark Comparison (Same Genomes)",
        "",
        "| Feature Set | Model | LOCO AUROC [95% CI] | AUPRC | ECE | Macro Domain AUROC | Worst Domain AUROC |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for r in results:
        lines.append(
            f"| `{r['feature_set']}` | `{r['model']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['macro_domain_auroc']:.3f} | {r['worst_domain_auroc']:.3f} |"
        )

    lines.extend([
        "",
        "## 3. MultimodalFusionNet (`gated_film`) Modality Attribution (n=554)",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ])
    for k, v in f_attr.items():
        lines.append(f"| `{k}` | {v:.4f} |")

    lines.extend(["", "## 4. Per-Continent LOCO Breakdown", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path} and 3 figures in {args.out_dir / 'figures'}")


if __name__ == "__main__":
    main()
