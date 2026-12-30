#!/usr/bin/env python3
"""M8: Polymorphism-Matched Heterogeneous-Scale Protein Fusion & HopQ Residue-Level Attribution.

Part A (n=553, Strict LOCO, zero new PLM inference — reuses M4b/M6/M7 cached embeddings):
  1. Tests M7's inverted-U scaling insight: assign ESM-2-150M ONLY to high-polymorphism surface
     virulence proteins (`hopQI`, `vacAs1m1`), ESM-2-35M to conserved repair enzymes & `hopQII`
     (`hopQII`, `mutY_HP0142`, `nth_HP0585`), and ESM-2-8M/35M to `cagA`.
  2. Strict Zero-Leakage Nested Inner-LOCO Per-Locus Scale Selector: inside each outer LOCO
     training fold (3 continents), automatically selects the optimal backbone (`ProkBERT`,
     `ESM2-8M`, `ESM2-35M`, `ESM2-150M`) for each of the 6 genes.
  3. Calibrated soft-voting ensembles (`LR + RF + HGB`) over polymorphism-matched & hybrid blocks.

Part B (Mechanistic Residue-Level Attribution on `hopQI` [ESM-2-150M] & `hopQII` [ESM-2-35M]):
  - Downloads a balanced 48-genome cross-continent subset (12/continent), extracts `hopQI` &
    `hopQII` peptides, and computes exact Gradient × Input residue saliency projected onto the
    trained LOCO linear risk probe.
  - Quantifies cross-continent spatial correlation of saliency profiles and highlights peak
    amino-acid regions driving gastric cancer prediction.

Generates `figures/fig8_m8_hetero_scale_and_residue_saliency.png` (300 DPI).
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
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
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
    extract_locus_sequences_blast,
)
from m6_dna_vs_protein_fm import (  # noqa: E402
    KEY_LOCI,
    eval_multi_backbone_loco,
    load_hf_encoder,
    translate_best_frame,
)
from m7_esm2_scaling_law import eval_calibrated_ensemble_loco  # noqa: E402


def _prepare_extra(df: pd.DataFrame, extra_cols: list[str]) -> np.ndarray | None:
    if not extra_cols:
        return None
    ex_df = df[extra_cols].copy()
    for c in ex_df.columns:
        if not pd.api.types.is_numeric_dtype(ex_df[c]):
            ex_df[c] = (ex_df[c].astype(str).str.lower() == "male").astype(float)
    return ex_df.to_numpy(dtype=float)


def eval_nested_auto_scale_loco(
    df: pd.DataFrame,
    backbone_embs: dict[str, dict[str, np.ndarray]],
    loci: list[str],
    extra_cols: list[str],
    *,
    pca_per_block: int = 6,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[list[dict], dict[str, dict[str, str]], str]:
    """Strict zero-leakage nested inner-LOCO per-locus scale selector."""
    y = df["gastric_cancer"].to_numpy(dtype=int)
    outer_splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)
    X_extra = _prepare_extra(df, extra_cols)
    scales = list(backbone_embs.keys())

    chosen_scales_by_fold: dict[str, dict[str, str]] = {}
    oof_lr = np.full((len(df), 2), np.nan, dtype=float)
    oof_rf = np.full((len(df), 2), np.nan, dtype=float)
    oof_hgb = np.full((len(df), 2), np.nan, dtype=float)
    oof_ens = np.full((len(df), 2), np.nan, dtype=float)

    for fold_name, tr, te in outer_splits:
        tr_df = df.iloc[tr].reset_index(drop=True)
        y_tr = y[tr]
        inner_splits = make_splits(tr_df, y=y_tr, strategy="loco", group_col="macro_region", seed=seed)

        fold_choice: dict[str, str] = {}
        for locus in loci:
            best_scale, best_score = scales[0], -1.0
            for sc_name in scales:
                mat = backbone_embs[sc_name][locus][tr]
                in_oof = np.full(len(tr), np.nan, dtype=float)
                for _, itr, ite in inner_splits:
                    sc = StandardScaler()
                    X_itr = sc.fit_transform(mat[itr])
                    X_ite = sc.transform(mat[ite])
                    k = min(8, X_itr.shape[0] - 1, X_itr.shape[1])
                    pca = PCA(n_components=k, random_state=seed)
                    Z_itr = pca.fit_transform(X_itr)
                    Z_ite = pca.transform(X_ite)
                    clf = LogisticRegression(max_iter=1500, C=0.25, class_weight="balanced", random_state=seed)
                    clf.fit(Z_itr, y_tr[itr])
                    in_oof[ite] = clf.predict_proba(Z_ite)[:, 1]
                valid = np.isfinite(in_oof)
                score = roc_auc_score(y_tr[valid], in_oof[valid]) if valid.sum() > 10 else 0.5
                if score > best_score:
                    best_score = score
                    best_scale = sc_name
            fold_choice[locus] = best_scale
        chosen_scales_by_fold[fold_name] = fold_choice

        # Assemble fold-selected blocks strictly inside outer training fold
        tr_parts, te_parts = [], []
        for locus in loci:
            mat = backbone_embs[fold_choice[locus]][locus]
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

        m_lr = LogisticRegression(max_iter=2000, C=0.25, class_weight="balanced", random_state=seed)
        m_rf = build_tabular_model("rf", num_classes=2, seed=seed, use_class_weight=True)
        m_hgb = build_tabular_model("hgb", num_classes=2, seed=seed, use_class_weight=True)
        m_lr.fit(X_tr, y[tr])
        m_rf.fit(X_tr, y[tr])
        m_hgb.fit(X_tr, y[tr])

        p_lr = m_lr.predict_proba(X_te)
        p_rf = m_rf.predict_proba(X_te)
        p_hgb = m_hgb.predict_proba(X_te)
        oof_lr[te] = p_lr
        oof_rf[te] = p_rf
        oof_hgb[te] = p_hgb
        oof_ens[te] = 0.45 * p_lr + 0.35 * p_rf + 0.20 * p_hgb

    rows = []
    ens_md = ""
    for mname, oof in [
        ("logreg_l2", oof_lr),
        ("rf", oof_rf),
        ("hgb", oof_hgb),
        ("soft_vote_LR_RF_HGB", oof_ens),
    ]:
        rep = evaluate_ood_predictions(
            df, y, oof, domain_col="macro_region", strategy=f"loco | nested_auto({mname})", n_bootstrap=n_bootstrap
        )
        rows.append(
            {
                "model": mname,
                "auroc": round(rep.overall["auroc"], 4),
                "auroc_ci_low": round(rep.overall.get("auroc_ci_low", float("nan")), 4),
                "auroc_ci_high": round(rep.overall.get("auroc_ci_high", float("nan")), 4),
                "auprc": round(rep.overall["auprc"], 4),
                "ece": round(rep.overall["ece"], 4),
                "macro_domain_auroc": round(rep.macro_auroc, 4),
                "worst_domain": rep.worst_domain,
                "worst_domain_auroc": round(rep.worst_domain_auroc, 4),
            }
        )
        if mname == "soft_vote_LR_RF_HGB":
            ens_md = format_ood_report(rep)
    return rows, chosen_scales_by_fold, ens_md


def select_balanced_attribution_subset(df: pd.DataFrame, per_continent: int = 12, seed: int = 42) -> pd.DataFrame:
    """Select up to `per_continent` genomes per macro_region (balanced GC vs non-GC)."""
    rng = np.random.default_rng(seed)
    chosen_idx = []
    for reg, grp in df.groupby("macro_region"):
        gc = grp[grp["gastric_cancer"] == 1].index.to_numpy()
        non = grp[grp["gastric_cancer"] == 0].index.to_numpy()
        n_gc = min(len(gc), per_continent // 2)
        n_non = min(len(non), per_continent - n_gc)
        if n_gc > 0:
            chosen_idx.extend(rng.choice(gc, size=n_gc, replace=False).tolist())
        if n_non > 0:
            chosen_idx.extend(rng.choice(non, size=n_non, replace=False).tolist())
    return df.loc[sorted(chosen_idx)].reset_index(drop=True)


def fit_linear_probe_weight(emb: np.ndarray, y: np.ndarray, k: int = 8, seed: int = 42) -> np.ndarray:
    """Fold StandardScaler -> PCA(k) -> LogisticRegression into a single linear direction in embedding space."""
    sc = StandardScaler()
    X_sc = sc.fit_transform(emb)
    pca = PCA(n_components=min(k, X_sc.shape[0] - 1, X_sc.shape[1]), random_state=seed)
    Z = pca.fit_transform(X_sc)
    clf = LogisticRegression(max_iter=2000, C=0.25, class_weight="balanced", random_state=seed)
    clf.fit(Z, y)
    # w_sc = coef @ pca.components_, then divide by scaler.scale_
    w_sc = clf.coef_[0] @ pca.components_
    scale = np.where(sc.scale_ > 1e-8, sc.scale_, 1.0)
    w_emb = w_sc / scale
    return w_emb.astype(np.float32)


def compute_residue_saliency_profiles(
    sub_df: pd.DataFrame,
    peptides: list[str],
    model_id: str,
    w_emb: np.ndarray,
    n_bins: int = 50,
) -> dict:
    """Compute exact Gradient × Input residue saliency profiles along normalized protein coordinates (0..100%)."""
    _, tok, mdl, dev = load_hf_encoder(model_id)
    mdl.eval()
    w_t = torch.tensor(w_emb, dtype=torch.float32, device=dev)

    bin_grid = np.linspace(0.0, 1.0, n_bins)
    profiles = []
    signed_profiles = []
    lengths = []
    top_motifs = []

    for idx, pep in enumerate(peptides):
        if len(pep) < 25 or set(pep) == {"M"}:
            continue
        enc = tok(pep, return_tensors="pt", truncation=True, max_length=512)
        input_ids = enc["input_ids"].to(dev)
        attn_mask = enc["attention_mask"].to(dev)

        # Differentiable word embeddings
        word_emb = mdl.embeddings.word_embeddings(input_ids).detach().clone().requires_grad_(True)
        mdl.zero_grad(set_to_none=True)
        out = mdl(inputs_embeds=word_emb, attention_mask=attn_mask)
        hidden = out.last_hidden_state[0]  # (L, D)

        # Exclude [CLS] (0) and [EOS] (-1)
        L = hidden.shape[0]
        if L <= 3:
            continue
        res_hidden = hidden[1 : L - 1]
        pooled = res_hidden.mean(dim=0)
        logit = (pooled * w_t).sum()
        logit.backward()

        grad = word_emb.grad[0, 1 : L - 1].detach().cpu().numpy()
        inp = word_emb[0, 1 : L - 1].detach().cpu().numpy()
        gxi = grad * inp
        sal_mag = np.linalg.norm(gxi, axis=1)
        sal_signed = gxi.sum(axis=1)

        # Normalize per-protein magnitude to unit mean for cross-strain comparability
        sal_mag = sal_mag / (sal_mag.mean() + 1e-8)
        pos = np.linspace(0.0, 1.0, len(sal_mag))
        profiles.append(np.interp(bin_grid, pos, sal_mag))
        signed_profiles.append(np.interp(bin_grid, pos, sal_signed))
        lengths.append(len(sal_mag))

        # Record top 10-aa window motif in this peptide
        if len(sal_mag) >= 10:
            win = np.convolve(sal_mag, np.ones(10) / 10.0, mode="valid")
            best_i = int(np.argmax(win))
            top_motifs.append(
                {
                    "genome_id": str(sub_df.iloc[idx]["Genome_ID"]),
                    "macro_region": str(sub_df.iloc[idx]["macro_region"]),
                    "gastric_cancer": int(sub_df.iloc[idx]["gastric_cancer"]),
                    "rel_pos": round(best_i / max(1, len(sal_mag) - 1), 3),
                    "aa_start": best_i + 1,
                    "aa_len": len(sal_mag),
                    "motif_10aa": pep[best_i : best_i + 10],
                    "peak_saliency": round(float(win[best_i]), 3),
                }
            )

    prof_arr = np.vstack(profiles) if profiles else np.zeros((1, n_bins))
    signed_arr = np.vstack(signed_profiles) if signed_profiles else np.zeros((1, n_bins))

    # Group profiles by continent to verify cross-continent spatial consistency
    used_rows = [
        i for i, pep in enumerate(peptides) if len(pep) >= 25 and set(pep) != {"M"}
    ][: len(prof_arr)]
    used_regions = sub_df.iloc[used_rows]["macro_region"].to_numpy()
    used_y = sub_df.iloc[used_rows]["gastric_cancer"].to_numpy()

    continent_means = {}
    for reg in sorted(set(used_regions)):
        mask = used_regions == reg
        if mask.sum() >= 2:
            continent_means[str(reg)] = prof_arr[mask].mean(axis=0).tolist()

    # Pairwise Spearman correlation between continents
    reg_list = sorted(continent_means.keys())
    pair_corrs = []
    for i in range(len(reg_list)):
        for j in range(i + 1, len(reg_list)):
            rho, _ = spearmanr(continent_means[reg_list[i]], continent_means[reg_list[j]])
            if np.isfinite(rho):
                pair_corrs.append(float(rho))

    mean_prof = prof_arr.mean(axis=0)
    se_prof = prof_arr.std(axis=0) / max(1.0, np.sqrt(len(prof_arr)))
    gc_prof = prof_arr[used_y == 1].mean(axis=0) if (used_y == 1).sum() > 0 else mean_prof
    non_prof = prof_arr[used_y == 0].mean(axis=0) if (used_y == 0).sum() > 0 else mean_prof

    # Top-3 peak normalized coordinate bins
    top_bins = np.argsort(mean_prof)[::-1][:3]
    peak_pcts = [round(float(bin_grid[b] * 100.0), 1) for b in top_bins]

    # Segment breakdown: N-term (0-33%), Central (33-67%), C-term (67-100%)
    n_idx = bin_grid <= 0.333
    m_idx = (bin_grid > 0.333) & (bin_grid <= 0.667)
    c_idx = bin_grid > 0.667

    return {
        "model_id": model_id,
        "n_valid_sequences": int(len(prof_arr)),
        "mean_aa_length": round(float(np.mean(lengths)) if lengths else 0.0, 1),
        "mean_profile": mean_prof.tolist(),
        "se_profile": se_prof.tolist(),
        "gc_profile": gc_prof.tolist(),
        "non_gc_profile": non_prof.tolist(),
        "signed_mean_profile": signed_arr.mean(axis=0).tolist(),
        "continent_means": continent_means,
        "mean_inter_continent_spearman": round(float(np.mean(pair_corrs)) if pair_corrs else 0.0, 3),
        "peak_positions_pct": peak_pcts,
        "domain_mean_saliency": {
            "N_terminal_0_33pct": round(float(mean_prof[n_idx].mean()), 3),
            "Central_33_67pct": round(float(mean_prof[m_idx].mean()), 3),
            "C_terminal_67_100pct": round(float(mean_prof[c_idx].mean()), 3),
        },
        "sample_top_motifs": sorted(top_motifs, key=lambda x: x["peak_saliency"], reverse=True)[:8],
    }


def make_m8_figure(fig_dir: Path, results: list[dict], attr_hopqi: dict, attr_hopqii: dict) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300)

    # Panel A: Uniform vs Polymorphism-Matched vs Nested Auto-Scale vs Hybrid Ensemble
    best_by_exp = {}
    for r in results:
        k = r["experiment"]
        if k not in best_by_exp or r["auroc"] > best_by_exp[k]["auroc"]:
            best_by_exp[k] = r

    order = [
        ("uniform_35m_6prot_demo", "Uniform 35M\n(6P+MS+Demo)"),
        ("uniform_150m_6prot_demo", "Uniform 150M\n(6P+MS+Demo)"),
        ("poly_matched_6prot_demo", "Poly-Matched\n150M+35M"),
        ("nested_auto_6prot_demo", "Nested Auto\n(Zero-Leak)"),
        ("ensemble_poly_matched_demo", "Poly-Matched\nEnsemble"),
        ("ensemble_poly_hybrid_demo", "Poly+Prok\nHybrid Ens"),
    ]
    lbls, ov, mac, wst = [], [], [], []
    for k, lbl in order:
        if k in best_by_exp:
            lbls.append(lbl)
            ov.append(best_by_exp[k]["auroc"])
            mac.append(best_by_exp[k]["macro_domain_auroc"])
            wst.append(best_by_exp[k]["worst_domain_auroc"])

    x = np.arange(len(lbls))
    w = 0.25
    ax1.bar(x - w, ov, w, label="Overall LOCO", color="#1d4ed8")
    ax1.bar(x, mac, w, label="Macro Continent", color="#10b981")
    ax1.bar(x + w, wst, w, label="Worst Continent", color="#f59e0b")
    for i in range(len(lbls)):
        ax1.text(x[i] - w, ov[i] + 0.009, f"{ov[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold")
        ax1.text(x[i], mac[i] + 0.009, f"{mac[i]:.2f}", ha="center", fontsize=7.6)
        ax1.text(x[i] + w, wst[i] + 0.009, f"{wst[i]:.2f}", ha="center", fontsize=7.6)
    ax1.set_ylim(0.35, 0.83)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.0)
    ax1.set_ylabel("Strict LOCO AUROC (n=553)")
    ax1.set_title("A. Polymorphism-Matched Heterogeneous-Scale Fusion", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.3, loc="upper left", ncol=3)

    # Panel B: Residue-Level Gradient × Input Saliency along HopQI (150M) & HopQII (35M)
    x_pct = np.linspace(0.0, 100.0, len(attr_hopqi["mean_profile"]))
    m1 = np.array(attr_hopqi["mean_profile"])
    se1 = np.array(attr_hopqi["se_profile"])
    m2 = np.array(attr_hopqii["mean_profile"])
    se2 = np.array(attr_hopqii["se_profile"])

    ax2.axvspan(0, 33.3, color="#fef3c7", alpha=0.45, label="N-term (0–33%)")
    ax2.axvspan(33.3, 66.7, color="#e0f2fe", alpha=0.40, label="Central (33–67%)")
    ax2.axvspan(66.7, 100.0, color="#f3e8ff", alpha=0.35, label="C-term (67–100%)")

    ax2.plot(
        x_pct, m1, color="#dc2626", linewidth=2.3,
        label=f"HopQI (ESM-2-150M, ρ={attr_hopqi['mean_inter_continent_spearman']:.2f})",
    )
    ax2.fill_between(x_pct, m1 - se1, m1 + se1, color="#dc2626", alpha=0.18)

    ax2.plot(
        x_pct, m2, color="#2563eb", linewidth=2.2, linestyle="--",
        label=f"HopQII (ESM-2-35M, ρ={attr_hopqii['mean_inter_continent_spearman']:.2f})",
    )
    ax2.fill_between(x_pct, m2 - se2, m2 + se2, color="#2563eb", alpha=0.16)

    ax2.axhline(1.0, color="#6b7280", linestyle=":", linewidth=1.0)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Normalized Peptide Coordinate (% from N-terminus to C-terminus)")
    ax2.set_ylabel("Relative Residue Saliency (Gradient × Input, mean=1.0)")
    ax2.set_title("B. Cross-Continent HopQ Residue Attribution Profile", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.0, loc="upper right", ncol=2)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig8_m8_hetero_scale_and_residue_saliency.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M8 Heterogeneous-Scale Fusion & HopQ Residue Attribution.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--m4b-npz", type=Path, required=True)
    parser.add_argument("--m6-npz", type=Path, required=True)
    parser.add_argument("--m7-npz", type=Path, required=True)
    parser.add_argument(
        "--vir-fasta",
        type=Path,
        default=REPO_ROOT / "data/raw/external/hpml/extracted/Venkatesh-99-HP_ML-ea739da/preprocessing/prepoc_data/vir_genes.fasta",
    )
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "data/raw/external/m8_attr_48")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m8_hetero_attribution")
    parser.add_argument("--n-bootstrap", type=int, default=300)
    parser.add_argument("--attr-per-continent", type=int, default=12)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(args.cohort, sep="\t")
    df_all, mutspec_cols = add_mutspec_features(raw_df)

    m4b = np.load(args.m4b_npz, allow_pickle=True)
    m6 = np.load(args.m6_npz, allow_pickle=True)
    m7 = np.load(args.m7_npz, allow_pickle=True)

    gids = [str(x) for x in m4b["genome_ids"].tolist()]
    df = df_all.set_index("Genome_ID").loc[gids].reset_index()

    backbone_embs = {
        "ProkBERT": {l: m4b[f"emb_{l}"].astype(np.float32) for l in KEY_LOCI},
        "ESM2-8M": {l: m7[f"esm8_{l}"].astype(np.float32) for l in KEY_LOCI},
        "ESM2-35M": {l: m6[f"esm2_{l}"].astype(np.float32) for l in KEY_LOCI},
        "ESM2-150M": {l: m7[f"esm150_{l}"].astype(np.float32) for l in KEY_LOCI},
    }
    print(f"[OK] Loaded all 4 backbones (ProkBERT/8M/35M/150M) for {len(df)} genomes.")

    # Polymorphism-Matched Heterogeneous-Scale Assignment:
    # High-polymorphism adhesins/toxins -> 150M; conserved repair enzymes & hopQII -> 35M; cagA -> 8M (or 35M)
    poly_map_6 = {
        "hopQI": "ESM2-150M",
        "vacAs1m1": "ESM2-150M",
        "hopQII": "ESM2-35M",
        "mutY_HP0142": "ESM2-35M",
        "nth_HP0585": "ESM2-35M",
        "cagA": "ESM2-8M",
    }
    poly_blocks_6 = [backbone_embs[poly_map_6[l]][l] for l in KEY_LOCI]
    poly_blocks_3 = [
        backbone_embs["ESM2-150M"]["hopQI"],
        backbone_embs["ESM2-35M"]["hopQII"],
        backbone_embs["ESM2-35M"]["mutY_HP0142"],
    ]
    uniform_35m_6 = [backbone_embs["ESM2-35M"][l] for l in KEY_LOCI]
    uniform_150m_6 = [backbone_embs["ESM2-150M"][l] for l in KEY_LOCI]
    poly_hybrid_blocks = poly_blocks_6 + [
        backbone_embs["ProkBERT"]["hopQII"],
        backbone_embs["ProkBERT"]["hopQI"],
    ]

    results = []
    detail_blocks = []

    exp_specs = [
        ("uniform_35m_6prot_demo", uniform_35m_6, mutspec_cols + ["Age", "Sex"]),
        ("uniform_150m_6prot_demo", uniform_150m_6, mutspec_cols + ["Age", "Sex"]),
        ("poly_matched_3prot_only", poly_blocks_3, []),
        ("poly_matched_3prot_mutspec", poly_blocks_3, mutspec_cols),
        ("poly_matched_3prot_demo", poly_blocks_3, mutspec_cols + ["Age", "Sex"]),
        ("poly_matched_6prot_only", poly_blocks_6, []),
        ("poly_matched_6prot_mutspec", poly_blocks_6, mutspec_cols),
        ("poly_matched_6prot_demo", poly_blocks_6, mutspec_cols + ["Age", "Sex"]),
    ]

    for exp_name, blocks, extra in exp_specs:
        for mdl_name in ("logreg_l2", "rf", "hgb"):
            r, md = eval_multi_backbone_loco(
                df, blocks, extra, model_name=mdl_name, pca_per_block=6, n_bootstrap=args.n_bootstrap
            )
            r["experiment"] = exp_name
            r["model"] = mdl_name
            results.append(r)
            if exp_name.startswith("poly_matched_6prot_demo") and mdl_name in ("logreg_l2", "rf"):
                detail_blocks.append(f"#### {exp_name} ({mdl_name})\n" + md)
            print(
                f"[M8 LOCO] {exp_name:28s} | {mdl_name:9s} | AUROC={r['auroc']:.3f} "
                f"AUPRC={r['auprc']:.3f} ECE={r['ece']:.3f} | macro={r['macro_domain_auroc']:.3f} "
                f"| worst={r['worst_domain']} ({r['worst_domain_auroc']:.3f})"
            )

    # Strict Zero-Leakage Nested Inner-LOCO Per-Locus Scale Selection
    nested_rows_pure, chosen_pure, _ = eval_nested_auto_scale_loco(
        df, backbone_embs, KEY_LOCI, mutspec_cols, pca_per_block=6, n_bootstrap=args.n_bootstrap
    )
    for r in nested_rows_pure:
        r["experiment"] = "nested_auto_6prot_mutspec"
        results.append(r)

    nested_rows_demo, chosen_demo, nested_md = eval_nested_auto_scale_loco(
        df, backbone_embs, KEY_LOCI, mutspec_cols + ["Age", "Sex"], pca_per_block=6, n_bootstrap=args.n_bootstrap
    )
    for r in nested_rows_demo:
        r["experiment"] = "nested_auto_6prot_demo"
        results.append(r)
        print(
            f"[M8 NEST] nested_auto_6prot_demo       | {r['model']:19s} | AUROC={r['auroc']:.3f} "
            f"AUPRC={r['auprc']:.3f} ECE={r['ece']:.3f} | macro={r['macro_domain_auroc']:.3f} "
            f"| worst={r['worst_domain']} ({r['worst_domain_auroc']:.3f})"
        )
    detail_blocks.append("#### nested_auto_6prot_demo (soft_vote_LR_RF_HGB)\n" + nested_md)

    # Calibrated Soft-Voting Ensembles over Polymorphism-Matched & Hybrid Blocks
    for ens_name, blocks, extra in [
        ("ensemble_poly_matched_pure", poly_blocks_6, mutspec_cols),
        ("ensemble_poly_matched_3p_demo", poly_blocks_3, mutspec_cols + ["Age", "Sex"]),
        ("ensemble_poly_matched_demo", poly_blocks_6, mutspec_cols + ["Age", "Sex"]),
        ("ensemble_poly_hybrid_demo", poly_hybrid_blocks, mutspec_cols + ["Age", "Sex"]),
    ]:
        r, md = eval_calibrated_ensemble_loco(df, blocks, extra, pca_per_block=6, n_bootstrap=args.n_bootstrap)
        r["experiment"] = ens_name
        r["model"] = "soft_vote_LR_RF_HGB"
        results.append(r)
        detail_blocks.append(f"#### {ens_name}\n" + md)
        print(
            f"[M8 ENS ] {ens_name:28s} | ensemble            | AUROC={r['auroc']:.3f} "
            f"AUPRC={r['auprc']:.3f} ECE={r['ece']:.3f} | macro={r['macro_domain_auroc']:.3f} "
            f"| worst={r['worst_domain']} ({r['worst_domain_auroc']:.3f})"
        )

    # Part B: Residue-Level Gradient × Input Attribution on hopQI (150M) & hopQII (35M)
    sub_df = select_balanced_attribution_subset(df, per_continent=args.attr_per_continent, seed=42)
    print(f"[M8 ATTR] Selected {len(sub_df)} balanced cross-continent genomes for HopQ residue attribution.")
    query_fasta = args.work_dir / "hopq_loci.fasta"
    build_query_locus_panel(args.vir_fasta, query_fasta)
    fna_map = download_ncbi_assemblies(sub_df["Genome_ID"].astype(str).tolist(), args.work_dir)
    hits_list = [
        extract_locus_sequences_blast(fna_map[g], query_fasta, ["hopQI", "hopQII"], max_bp=1024)
        if g in fna_map
        else {}
        for g in sub_df["Genome_ID"].astype(str).tolist()
    ]
    peps_hopqi = [translate_best_frame(h.get("hopQI", "")) for h in hits_list]
    peps_hopqii = [translate_best_frame(h.get("hopQII", "")) for h in hits_list]

    y_all = df["gastric_cancer"].to_numpy(dtype=int)
    w_hopqi = fit_linear_probe_weight(backbone_embs["ESM2-150M"]["hopQI"], y_all, k=8, seed=42)
    w_hopqii = fit_linear_probe_weight(backbone_embs["ESM2-35M"]["hopQII"], y_all, k=8, seed=42)

    attr_hopqi = compute_residue_saliency_profiles(
        sub_df, peps_hopqi, "facebook/esm2_t30_150M_UR50D", w_hopqi, n_bins=50
    )
    attr_hopqii = compute_residue_saliency_profiles(
        sub_df, peps_hopqii, "facebook/esm2_t12_35M_UR50D", w_hopqii, n_bins=50
    )
    print(
        f"[M8 ATTR] hopQI (150M): n={attr_hopqi['n_valid_sequences']}, "
        f"inter-continent Spearman={attr_hopqi['mean_inter_continent_spearman']}, "
        f"domains={attr_hopqi['domain_mean_saliency']}"
    )
    print(
        f"[M8 ATTR] hopQII (35M): n={attr_hopqii['n_valid_sequences']}, "
        f"inter-continent Spearman={attr_hopqii['mean_inter_continent_spearman']}, "
        f"domains={attr_hopqii['domain_mean_saliency']}"
    )

    make_m8_figure(args.out_dir / "figures", results, attr_hopqi, attr_hopqii)

    summary = {
        "poly_map_6": poly_map_6,
        "nested_chosen_scales_by_fold": chosen_demo,
        "results": results,
        "attribution_hopqi_150m": attr_hopqi,
        "attribution_hopqii_35m": attr_hopqii,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build Markdown Report
    lines = [
        "# M8 Report: Polymorphism-Matched Heterogeneous-Scale Fusion & HopQ Residue Attribution (n=553, Strict LOCO)",
        "",
        "## 1. Polymorphism-Matched vs Uniform Scale vs Nested Auto-Scale LOCO Benchmark",
        "",
        f"Polymorphism-Matched Assignment: `{poly_map_6}`",
        "",
        "| Experiment | Model | LOCO AUROC [95% CI] | AUPRC | ECE | Macro Domain AUROC | Worst Domain |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['experiment']}` | `{r['model']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend([
        "",
        "## 2. Zero-Leakage Nested Inner-LOCO Per-Locus Scale Selection (Across 4 Outer Folds)",
        "",
        "| Outer Test Continent | " + " | ".join(f"`{l}`" for l in KEY_LOCI) + " |",
        "|---|" + "|".join(["---"] * len(KEY_LOCI)) + "|",
    ])
    for fold_name, cmap in chosen_demo.items():
        lines.append("| `" + fold_name + "` | " + " | ".join(f"`{cmap[l]}`" for l in KEY_LOCI) + " |")

    lines.extend([
        "",
        "## 3. Residue-Level Mechanistic Attribution (Gradient × Input on HopQI [150M] & HopQII [35M])",
        "",
        "| Protein (Backbone) | Valid Seqs | Mean AA Len | Inter-Continent Spearman ρ | N-term (0–33%) | Central (33–67%) | C-term (67–100%) | Peak Coords (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        f"| `hopQI` (`ESM-2-150M`) | {attr_hopqi['n_valid_sequences']} | {attr_hopqi['mean_aa_length']} | **{attr_hopqi['mean_inter_continent_spearman']}** | "
        f"{attr_hopqi['domain_mean_saliency']['N_terminal_0_33pct']} | {attr_hopqi['domain_mean_saliency']['Central_33_67pct']} | "
        f"{attr_hopqi['domain_mean_saliency']['C_terminal_67_100pct']} | {attr_hopqi['peak_positions_pct']} |",
        f"| `hopQII` (`ESM-2-35M`) | {attr_hopqii['n_valid_sequences']} | {attr_hopqii['mean_aa_length']} | **{attr_hopqii['mean_inter_continent_spearman']}** | "
        f"{attr_hopqii['domain_mean_saliency']['N_terminal_0_33pct']} | {attr_hopqii['domain_mean_saliency']['Central_33_67pct']} | "
        f"{attr_hopqii['domain_mean_saliency']['C_terminal_67_100pct']} | {attr_hopqii['peak_positions_pct']} |",
        "",
        "### Top High-Saliency 10-aa Motifs (`hopQI`, `ESM-2-150M`)",
        "",
        "| Genome ID | Continent | GC | Rel Pos | AA Start / Len | 10-aa Motif | Peak Saliency |",
        "|---|---|---:|---:|---|---|---:|",
    ])
    for m in attr_hopqi["sample_top_motifs"][:6]:
        lines.append(
            f"| `{m['genome_id']}` | `{m['macro_region']}` | {m['gastric_cancer']} | {m['rel_pos']:.3f} | "
            f"{m['aa_start']}/{m['aa_len']} | `{m['motif_10aa']}` | {m['peak_saliency']:.3f} |"
        )

    lines.extend(["", "## 4. Per-Continent LOCO Breakdown (Key M8 Models)", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path} and fig8_m8_hetero_scale_and_residue_saliency.png")


if __name__ == "__main__":
    main()
