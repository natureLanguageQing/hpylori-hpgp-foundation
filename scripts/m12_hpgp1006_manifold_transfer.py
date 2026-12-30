#!/usr/bin/env python3
"""M12: Unsupervised & Semi-Supervised Global Reference Manifold Transfer (HpGP-1006 -> Clinical LOCO).

Tests whether the 1,006 unlabeled, globally balanced HpGP Phase 1 complete genomes (17 fineSTRUCTURE
subpopulations, cached in M11 Run 52694942991) can actively improve strict Leave-One-Continent-Out
(LOCO) gastric cancer generalization on the 553 clinical NCBI genomes without any label leakage.

Five zero-leakage transfer regimes evaluated on identical 3-protein blocks (`hopQI` [ESM-2-150M],
`hopQII` [ESM-2-35M], `mutY_HP0142` [ESM-2-35M]):
  1. `clinical_pca_baseline`: StandardScaler + PCA fit only on clinical LOCO train fold (M8 baseline).
  2. `hpgp1006_global_pca`: Unsupervised StandardScaler + PCA fit purely on the 1,006 unlabeled HpGP
     genomes (globally balanced across 17 subpopulations; 0 clinical labels touched).
  3. `hpgp1006_global_whiten`: Unsupervised whitened PCA fit purely on HpGP-1006.
  4. `hpgp1006_subpop_residual`: Phylogeographic subpopulation-residualized embeddings — assigns each
     clinical genome to its nearest HpGP-1006 fineSTRUCTURE subpopulation centroid (unsupervised cosine)
     and subtracts alpha * mu_subpop (alpha=0.5, 1.0) to strip residual non-synonymous lineage drift.
  5. `hpgp1006_semisup_selftrain`: Strict fold-wise semi-supervised self-training — augments each outer
     LOCO training fold with high-confidence pseudo-labeled HpGP-1006 genomes (sample_weight=0.35).

Generates `outputs/m12_hpgp1006_transfer/REPORT.md`, `summary.json`, and
`figures/fig11_m12_hpgp1006_manifold_transfer.png` (300 DPI).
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
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hpgp.baselines.virulence_tabular import build_tabular_model  # noqa: E402
from hpgp.eval.ood_eval import evaluate_ood_predictions, format_ood_report, make_splits  # noqa: E402

SUB_COLS = ["A>C", "A>G", "A>T", "C>A", "C>G", "C>T", "G>A", "G>C", "G>T", "T>A", "T>C", "T>G"]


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


def _prepare_extra(df: pd.DataFrame, extra_cols: list[str]) -> np.ndarray | None:
    if not extra_cols:
        return None
    ex_df = df[extra_cols].copy()
    for c in ex_df.columns:
        if not pd.api.types.is_numeric_dtype(ex_df[c]):
            ex_df[c] = (ex_df[c].astype(str).str.lower() == "male").astype(float)
    return ex_df.to_numpy(dtype=float)


def compute_hpgp_subpop_residuals(
    clin_blocks: list[np.ndarray],
    hpgp_blocks: list[np.ndarray],
    hpgp_subpops: np.ndarray,
    *,
    alpha: float = 0.5,
    min_subpop_n: int = 8,
) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Unsupervised phylogeographic residualization using HpGP-1006 fineSTRUCTURE centroids.

    For each clinical genome, finds its nearest HpGP-1006 subpopulation centroid via cosine
    similarity on the concatenated L2-normalized 3-protein embeddings, then subtracts
    `alpha * (centroid - global_mean)` per block to strip residual non-synonymous lineage drift.
    """
    # Build joint normalized vectors for nearest-subpopulation assignment
    def _joint_norm(blocks: list[np.ndarray]) -> np.ndarray:
        parts = []
        for b in blocks:
            nrm = np.linalg.norm(b, axis=1, keepdims=True)
            parts.append(b / np.where(nrm > 1e-8, nrm, 1.0))
        J = np.hstack(parts)
        jn = np.linalg.norm(J, axis=1, keepdims=True)
        return J / np.where(jn > 1e-8, jn, 1.0)

    J_hpgp = _joint_norm(hpgp_blocks)
    J_clin = _joint_norm(clin_blocks)

    valid_sps = sorted([sp for sp in set(hpgp_subpops) if (hpgp_subpops == sp).sum() >= min_subpop_n])
    sp_centroids_joint = np.vstack([J_hpgp[hpgp_subpops == sp].mean(axis=0) for sp in valid_sps])
    sp_centroids_joint /= np.linalg.norm(sp_centroids_joint, axis=1, keepdims=True)

    # Cosine similarity assignment (completely unsupervised, uses zero clinical labels)
    sims_clin = J_clin @ sp_centroids_joint.T
    assign_clin = np.argmax(sims_clin, axis=1)
    sims_hpgp = J_hpgp @ sp_centroids_joint.T
    assign_hpgp = np.argmax(sims_hpgp, axis=1)

    clin_res_blocks, hpgp_res_blocks = [], []
    for c_b, h_b in zip(clin_blocks, hpgp_blocks):
        g_mean = h_b.mean(axis=0, keepdims=True)
        sp_means = np.vstack([h_b[hpgp_subpops == sp].mean(axis=0) for sp in valid_sps])
        c_shift = sp_means[assign_clin] - g_mean
        h_shift = sp_means[assign_hpgp] - g_mean
        clin_res_blocks.append((c_b - alpha * c_shift).astype(np.float32))
        hpgp_res_blocks.append((h_b - alpha * h_shift).astype(np.float32))

    # Distribution of assigned HpGP subpopulations among the 553 clinical genomes
    counts = pd.Series([valid_sps[i] for i in assign_clin]).value_counts().to_dict()
    diag = {
        "n_valid_subpops": len(valid_sps),
        "alpha": alpha,
        "mean_cosine_sim": round(float(sims_clin.max(axis=1).mean()), 4),
        "clinical_nearest_subpop_counts": {str(k): int(v) for k, v in counts.items()},
    }
    return clin_res_blocks, hpgp_res_blocks, diag


def eval_transfer_regime_loco(
    df: pd.DataFrame,
    clin_blocks: list[np.ndarray],
    hpgp_blocks: list[np.ndarray] | None,
    extra_cols: list[str],
    *,
    mode: str,
    pca_per_block: int = 6,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[list[dict], str]:
    """Evaluate a transfer regime under strict 4-continent LOCO (LogReg-L2, RF, HGB, Ensemble)."""
    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)
    X_extra = _prepare_extra(df, extra_cols)

    oof_lr = np.full((len(df), 2), np.nan, dtype=float)
    oof_rf = np.full((len(df), 2), np.nan, dtype=float)
    oof_hgb = np.full((len(df), 2), np.nan, dtype=float)
    oof_ens = np.full((len(df), 2), np.nan, dtype=float)

    # Pre-fit purely unsupervised HpGP-1006 global manifold if requested (0 clinical labels touched!)
    global_scalers, global_pcas, hpgp_proj_parts = [], [], []
    if mode in ("hpgp_global_pca", "hpgp_global_whiten", "hpgp_semisup"):
        assert hpgp_blocks is not None
        whiten = mode == "hpgp_global_whiten"
        for hb in hpgp_blocks:
            sc = StandardScaler().fit(hb)
            hb_sc = sc.transform(hb)
            k = min(pca_per_block, hb_sc.shape[0] - 1, hb_sc.shape[1])
            pca = PCA(n_components=k, whiten=whiten, random_state=seed).fit(hb_sc)
            global_scalers.append(sc)
            global_pcas.append(pca)
            hpgp_proj_parts.append(pca.transform(hb_sc))

    for _, tr, te in splits:
        tr_parts, te_parts = [], []
        if mode in ("hpgp_global_pca", "hpgp_global_whiten", "hpgp_semisup"):
            for cb, sc, pca in zip(clin_blocks, global_scalers, global_pcas):
                tr_parts.append(pca.transform(sc.transform(cb[tr])))
                te_parts.append(pca.transform(sc.transform(cb[te])))
        else:
            for cb in clin_blocks:
                sc = StandardScaler()
                m_tr = sc.fit_transform(cb[tr])
                m_te = sc.transform(cb[te])
                k = min(pca_per_block, m_tr.shape[0] - 1, m_tr.shape[1])
                pca = PCA(n_components=k, random_state=seed)
                tr_parts.append(pca.fit_transform(m_tr))
                te_parts.append(pca.transform(m_te))

        X_tr_prot = np.hstack(tr_parts)
        X_te_prot = np.hstack(te_parts)

        if X_extra is not None:
            imp = SimpleImputer(strategy="median")
            sc_e = StandardScaler()
            ex_tr = sc_e.fit_transform(imp.fit_transform(X_extra[tr]))
            ex_te = sc_e.transform(imp.transform(X_extra[te]))
            X_tr = np.hstack([X_tr_prot, ex_tr])
            X_te = np.hstack([X_te_prot, ex_te])
        else:
            X_tr, X_te = X_tr_prot, X_te_prot

        if mode == "hpgp_semisup":
            # Stage 1: fit teacher on clinical train fold (protein-only space for HpGP pseudo-labeling)
            X_hpgp_prot = np.hstack(hpgp_proj_parts)
            t_lr = LogisticRegression(max_iter=2000, C=0.25, class_weight="balanced", random_state=seed)
            t_rf = build_tabular_model("rf", num_classes=2, seed=seed, use_class_weight=True)
            t_lr.fit(X_tr_prot, y[tr])
            t_rf.fit(X_tr_prot, y[tr])
            p_hpgp = 0.55 * t_lr.predict_proba(X_hpgp_prot)[:, 1] + 0.45 * t_rf.predict_proba(X_hpgp_prot)[:, 1]

            # Select confident top 20% positive & bottom 25% negative HpGP genomes (balanced pseudo-labels)
            hi_thr = float(np.quantile(p_hpgp, 0.80))
            lo_thr = float(np.quantile(p_hpgp, 0.25))
            pos_idx = np.where(p_hpgp >= hi_thr)[0]
            neg_idx = np.where(p_hpgp <= lo_thr)[0]
            sel_idx = np.concatenate([pos_idx, neg_idx])
            y_pseudo = np.concatenate([np.ones(len(pos_idx), dtype=int), np.zeros(len(neg_idx), dtype=int)])

            if X_extra is not None:
                # Zero-impute standardized extra block for unlabeled HpGP genomes (mean=0 in scaled space)
                X_hpgp_sel = np.hstack([X_hpgp_prot[sel_idx], np.zeros((len(sel_idx), ex_tr.shape[1]), dtype=float)])
            else:
                X_hpgp_sel = X_hpgp_prot[sel_idx]

            X_aug = np.vstack([X_tr, X_hpgp_sel])
            y_aug = np.concatenate([y[tr], y_pseudo])
            sw = np.concatenate([np.ones(len(tr), dtype=float), np.full(len(sel_idx), 0.30, dtype=float)])

            m_lr = LogisticRegression(max_iter=2000, C=0.25, class_weight="balanced", random_state=seed)
            m_rf = build_tabular_model("rf", num_classes=2, seed=seed, use_class_weight=True)
            m_hgb = build_tabular_model("hgb", num_classes=2, seed=seed, use_class_weight=True)
            m_lr.fit(X_aug, y_aug, sample_weight=sw)
            m_rf.fit(X_aug, y_aug, sample_weight=sw)
            m_hgb.fit(X_aug, y_aug, sample_weight=sw)
        else:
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
            df, y, oof, domain_col="macro_region", strategy=f"loco | {mode}({mname})", n_bootstrap=n_bootstrap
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
    return rows, ens_md


def make_m12_figure(fig_path: Path, results: list[dict]) -> None:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), dpi=300)

    def _plot_panel(ax, suffix: str, title: str) -> None:
        order = [
            (f"clinical_pca_{suffix}", "Clinical PCA\n(Baseline)"),
            (f"hpgp_global_pca_{suffix}", "HpGP-1006\nGlobal PCA"),
            (f"hpgp_global_whiten_{suffix}", "HpGP-1006\nWhitened"),
            (f"hpgp_subpop_res05_{suffix}", "HpGP Subpop\nResidual (α=0.5)"),
            (f"hpgp_subpop_res10_{suffix}", "HpGP Subpop\nResidual (α=1.0)"),
            (f"hpgp_semisup_{suffix}", "HpGP-1006\nSelf-Train"),
        ]
        # Pick best ensemble (or best overall) per experiment
        by_exp = {}
        for r in results:
            if r["model"] == "soft_vote_LR_RF_HGB":
                by_exp[r["experiment"]] = r

        lbls, ov, mac, wst, eces = [], [], [], [], []
        for k, lbl in order:
            if k in by_exp:
                r = by_exp[k]
                lbls.append(lbl)
                ov.append(r["auroc"])
                mac.append(r["macro_domain_auroc"])
                wst.append(r["worst_domain_auroc"])
                eces.append(r["ece"])

        x = np.arange(len(lbls))
        w = 0.25
        ax.bar(x - w, ov, w, label="Overall LOCO", color="#1d4ed8")
        ax.bar(x, mac, w, label="Macro Continent", color="#10b981")
        ax.bar(x + w, wst, w, label="Worst Continent", color="#f59e0b")
        for i in range(len(lbls)):
            ax.text(x[i] - w, ov[i] + 0.009, f"{ov[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold")
            ax.text(x[i], mac[i] + 0.009, f"{mac[i]:.2f}", ha="center", fontsize=7.6)
            ax.text(x[i] + w, wst[i] + 0.009, f"{wst[i]:.2f}", ha="center", fontsize=7.6)
            ax.text(x[i], 0.425, f"ECE {eces[i]:.3f}", ha="center", fontsize=7.2, color="#374151",
                    bbox=dict(boxstyle="round,pad=0.18", fc="#f3f4f6", ec="#d1d5db", alpha=0.9))

        ax.set_ylim(0.40, 0.83)
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=8.0)
        ax.set_ylabel("Strict LOCO AUROC (n=553, Ensemble LR+RF+HGB)")
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False, fontsize=8.4, loc="upper left", ncol=3)

    _plot_panel(ax1, "pure", "A. Pure Bacterial Transfer (3 Proteins + 8-oxoG MutSpec, Zero Demo)")
    _plot_panel(ax2, "full", "B. Full Multimodal Transfer (3 Proteins + 8-oxoG + Age/Sex)")

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M12 HpGP-1006 Unsupervised/Semi-Supervised Manifold Transfer.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--hpgp-meta", type=Path, default=REPO_ROOT / "data/interim/hpgp_phase1_aligned.tsv")
    parser.add_argument("--m4b-npz", type=Path, required=True)
    parser.add_argument("--m6-npz", type=Path, required=True)
    parser.add_argument("--m7-npz", type=Path, required=True)
    parser.add_argument("--m11-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m12_hpgp1006_transfer")
    parser.add_argument("--n-bootstrap", type=int, default=300)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(args.cohort, sep="\t")
    df_all, mutspec_cols = add_mutspec_features(raw_df)
    hpgp_meta = pd.read_csv(args.hpgp_meta, sep="\t").set_index("hpgp_id")

    m4b = np.load(args.m4b_npz, allow_pickle=True)
    m6 = np.load(args.m6_npz, allow_pickle=True)
    m7 = np.load(args.m7_npz, allow_pickle=True)
    m11 = np.load(args.m11_npz, allow_pickle=True)

    gids = [str(x) for x in m4b["genome_ids"].tolist()]
    df = df_all.set_index("Genome_ID").loc[gids].reset_index()

    clin_blocks = [
        m7["esm150_hopQI"].astype(np.float32),
        m6["esm2_hopQII"].astype(np.float32),
        m6["esm2_mutY_HP0142"].astype(np.float32),
    ]
    hpgp_ids = [str(x) for x in m11["hpgp_ids"].tolist()]
    hpgp_subpops = hpgp_meta.loc[hpgp_ids, "fs_subpopulation"].astype(str).to_numpy()
    hpgp_blocks = [
        m11["esm150_hopQI"].astype(np.float32),
        m11["esm35_hopQII"].astype(np.float32),
        m11["esm35_mutY_HP0142"].astype(np.float32),
    ]
    print(f"[OK] Loaded clinical n={len(df)} & unlabeled HpGP-1006 n={len(hpgp_ids)} (3 core protein blocks).")

    # Precompute unsupervised HpGP-1006 subpopulation-residualized blocks (alpha=0.5 & 1.0)
    clin_res05, hpgp_res05, diag05 = compute_hpgp_subpop_residuals(clin_blocks, hpgp_blocks, hpgp_subpops, alpha=0.5)
    clin_res10, hpgp_res10, diag10 = compute_hpgp_subpop_residuals(clin_blocks, hpgp_blocks, hpgp_subpops, alpha=1.0)
    print(f"[OK] Unsupervised HpGP subpop assignment mean cosine sim = {diag05['mean_cosine_sim']}, top subpops = {list(diag05['clinical_nearest_subpop_counts'].items())[:5]}")

    results = []
    detail_blocks = []

    configs = [
        ("clinical_pca", clin_blocks, None, "clinical_pca"),
        ("hpgp_global_pca", clin_blocks, hpgp_blocks, "hpgp_global_pca"),
        ("hpgp_global_whiten", clin_blocks, hpgp_blocks, "hpgp_global_whiten"),
        ("hpgp_subpop_res05", clin_res05, hpgp_res05, "hpgp_global_pca"),
        ("hpgp_subpop_res10", clin_res10, hpgp_res10, "hpgp_global_pca"),
        ("hpgp_semisup", clin_blocks, hpgp_blocks, "hpgp_semisup"),
    ]

    for suffix, extra in [("pure", mutspec_cols), ("full", mutspec_cols + ["Age", "Sex"])]:
        for name, c_blk, h_blk, mode in configs:
            exp_name = f"{name}_{suffix}"
            rows, ens_md = eval_transfer_regime_loco(
                df, c_blk, h_blk, extra, mode=mode, pca_per_block=6, n_bootstrap=args.n_bootstrap
            )
            for r in rows:
                r["experiment"] = exp_name
                r["regime"] = name
                r["track"] = suffix
                results.append(r)
            ens_r = [r for r in rows if r["model"] == "soft_vote_LR_RF_HGB"][0]
            print(
                f"[M12 {suffix.upper()}] {exp_name:28s} | ENS AUROC={ens_r['auroc']:.3f} "
                f"[{ens_r['auroc_ci_low']:.3f},{ens_r['auroc_ci_high']:.3f}] | "
                f"AUPRC={ens_r['auprc']:.3f} ECE={ens_r['ece']:.3f} | "
                f"macro={ens_r['macro_domain_auroc']:.3f} | worst={ens_r['worst_domain']} ({ens_r['worst_domain_auroc']:.3f})"
            )
            if name in ("clinical_pca", "hpgp_global_pca", "hpgp_subpop_res05", "hpgp_semisup"):
                detail_blocks.append(f"#### {exp_name} (soft_vote_LR_RF_HGB)\n" + ens_md)

    fig_path = args.out_dir / "figures/fig11_m12_hpgp1006_manifold_transfer.png"
    make_m12_figure(fig_path, results)

    summary = {
        "n_clinical": int(len(df)),
        "n_hpgp_unlabeled": int(len(hpgp_ids)),
        "subpop_residual_diag": diag05,
        "results": results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# M12 Report: Unsupervised & Semi-Supervised Global Reference Manifold Transfer (HpGP-1006 → Clinical LOCO, n=553)",
        "",
        "## 1. Transfer Benchmark Summary (All Models, Strict 4-Continent LOCO)",
        "",
        f"- **Unlabeled Global Manifold**: `n=1,006` HpGP Phase 1 complete genomes (`17` subpopulations, `0` clinical labels touched).",
        f"- **Unsupervised Nearest-Subpopulation Cosine Match**: mean cosine similarity = **{diag05['mean_cosine_sim']}** across `{diag05['n_valid_subpops']}` global subpopulations.",
        "",
        "| Experiment | Model | LOCO AUROC [95% CI] | AUPRC | ECE | Macro Domain AUROC | Worst Domain |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['experiment']}` | `{r['model']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend(["", "## 2. Per-Continent Breakdown (Key Ensemble Regimes)", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path} and {fig_path}")


if __name__ == "__main__":
    main()
