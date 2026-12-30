#!/usr/bin/env python3
"""M13: Full 6-Protein HpGP-1006 Subpopulation-Residualized Manifold, Fold-Internal Platt Calibration
& Leave-One-Superpopulation-Out (LOSO) Evolutionary Clade OOD Stress Test.

Expands M11/M12's HpGP-1006 unsupervised reference manifold from 3 proteins -> ALL 6 core proteins
(reusing cached M11 `hopQI` [150M], `hopQII` [35M], `mutY_HP0142` [35M], and embedding the remaining
3 proteins on the same 1,006 HpGP Phase 1 complete genomes: `nth_HP0585` [35M], `vacAs1m1` [150M],
`cagA` [8M]).

Evaluates on n=553 clinical NCBI genomes:
  1. Strict 4-Continent LOCO: 3-protein vs 6-protein HpGP-1006 subpopulation residualization
     (alpha in {0.5, 0.75, 1.0}) + hybrid manifold calibrated stacking (LogReg-L2 on subpop-residual
     manifold + RF/HGB on HpGP whitened manifold + fold-internal Platt/sigmoid calibration).
  2. Strict Leave-One-Superpopulation-Out (LOSO): assigns every clinical genome to its nearest
     unsupervised HpGP-1006 evolutionary superpopulation and holds out ENTIRE bacterial clades.

Generates `outputs/m13_6prot_hpgp_loso/REPORT.md`, `summary.json`, `hpgp1006_6prot_esm2_embeddings.npz`,
and `figures/fig12_m13_6prot_hpgp_residual_and_loso.png` (300 DPI).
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
from sklearn.calibration import CalibratedClassifierCV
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
    embed_sequences,
    extract_locus_sequences_blast,
)
from m6_dna_vs_protein_fm import load_hf_encoder, translate_best_frame  # noqa: E402
from m11_hpgp1012_global_atlas import download_prjna529500_genomes  # noqa: E402
from m12_hpgp1006_manifold_transfer import compute_hpgp_subpop_residuals  # noqa: E402


def _prepare_extra(df: pd.DataFrame, extra_cols: list[str]) -> np.ndarray | None:
    if not extra_cols:
        return None
    ex_df = df[extra_cols].copy()
    for c in ex_df.columns:
        if not pd.api.types.is_numeric_dtype(ex_df[c]):
            ex_df[c] = (ex_df[c].astype(str).str.lower() == "male").astype(float)
    return ex_df.to_numpy(dtype=float)


def assign_unsupervised_superpopulation(
    clin_blocks: list[np.ndarray],
    hpgp_blocks: list[np.ndarray],
    hpgp_superpops: np.ndarray,
    *,
    min_n: int = 15,
) -> tuple[np.ndarray, dict]:
    """Assign each clinical genome to its nearest HpGP-1006 evolutionary superpopulation (unsupervised)."""
    def _joint_norm(blocks: list[np.ndarray]) -> np.ndarray:
        parts = []
        for b in blocks:
            nrm = np.linalg.norm(b, axis=1, keepdims=True)
            parts.append(b / np.where(nrm > 1e-8, nrm, 1.0))
        J = np.hstack(parts)
        return J / np.where(np.linalg.norm(J, axis=1, keepdims=True) > 1e-8, np.linalg.norm(J, axis=1, keepdims=True), 1.0)

    J_h = _joint_norm(hpgp_blocks)
    J_c = _joint_norm(clin_blocks)
    valid_sups = sorted([s for s in set(hpgp_superpops) if (hpgp_superpops == s).sum() >= min_n])
    cents = np.vstack([J_h[hpgp_superpops == s].mean(axis=0) for s in valid_sups])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    idx = np.argmax(J_c @ cents.T, axis=1)
    assigned = np.array([valid_sups[i] for i in idx], dtype=object)
    counts = pd.Series(assigned).value_counts().to_dict()
    return assigned, {str(k): int(v) for k, v in counts.items()}


def eval_manifold_and_calibrated_stack(
    df: pd.DataFrame,
    clin_res_blocks: list[np.ndarray],
    hpgp_res_blocks: list[np.ndarray],
    clin_raw_blocks: list[np.ndarray],
    hpgp_raw_blocks: list[np.ndarray],
    extra_cols: list[str],
    *,
    group_col: str = "macro_region",
    pca_per_block: int = 6,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[list[dict], str]:
    """Evaluate under strict group OOD (`loco` or `loso`):
      1. `logreg_l2_res`: L2 LogReg on HpGP-1006 subpop-residualized global PCA manifold
      2. `platt_logreg_res`: Fold-internal 3-fold Platt-calibrated L2 LogReg on subpop-residual manifold
      3. `dual_manifold_calibrated_stack`: Blended calibrated stack combining:
         - Platt-calibrated LogReg-L2 on HpGP-1006 subpop-residualized manifold (0.55)
         - RF on HpGP-1006 whitened global manifold (0.30)
         - HGB on HpGP-1006 whitened global manifold (0.15)
    """
    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy="loco", group_col=group_col, seed=seed)
    X_extra = _prepare_extra(df, extra_cols)

    # Purely unsupervised HpGP-1006 manifolds (0 clinical labels touched)
    res_proj_clin = []
    for cb, hb in zip(clin_res_blocks, hpgp_res_blocks):
        sc = StandardScaler().fit(hb)
        k = min(pca_per_block, hb.shape[0] - 1, hb.shape[1])
        pca = PCA(n_components=k, random_state=seed).fit(sc.transform(hb))
        res_proj_clin.append(pca.transform(sc.transform(cb)))
    X_res_all = np.hstack(res_proj_clin)

    wht_proj_clin = []
    for cb, hb in zip(clin_raw_blocks, hpgp_raw_blocks):
        sc = StandardScaler().fit(hb)
        k = min(pca_per_block, hb.shape[0] - 1, hb.shape[1])
        pca = PCA(n_components=k, whiten=True, random_state=seed).fit(sc.transform(hb))
        wht_proj_clin.append(pca.transform(sc.transform(cb)))
    X_wht_all = np.hstack(wht_proj_clin)

    oof_lr = np.full((len(df), 2), np.nan, dtype=float)
    oof_platt = np.full((len(df), 2), np.nan, dtype=float)
    oof_stack = np.full((len(df), 2), np.nan, dtype=float)

    for _, tr, te in splits:
        if X_extra is not None:
            imp = SimpleImputer(strategy="median")
            sc_e = StandardScaler()
            ex_tr = sc_e.fit_transform(imp.fit_transform(X_extra[tr]))
            ex_te = sc_e.transform(imp.transform(X_extra[te]))
            X_tr_res = np.hstack([X_res_all[tr], ex_tr])
            X_te_res = np.hstack([X_res_all[te], ex_te])
            X_tr_wht = np.hstack([X_wht_all[tr], ex_tr])
            X_te_wht = np.hstack([X_wht_all[te], ex_te])
        else:
            X_tr_res, X_te_res = X_res_all[tr], X_res_all[te]
            X_tr_wht, X_te_wht = X_wht_all[tr], X_wht_all[te]

        # 1. L2 LogReg on subpop-residual manifold
        m_lr = LogisticRegression(max_iter=2000, C=0.25, class_weight="balanced", random_state=seed)
        m_lr.fit(X_tr_res, y[tr])
        p_lr = m_lr.predict_proba(X_te_res)

        # 2. Fold-internal 3-fold Platt-calibrated L2 LogReg (fixes ECE without touching test fold!)
        m_platt = CalibratedClassifierCV(
            LogisticRegression(max_iter=2000, C=0.25, class_weight="balanced", random_state=seed),
            method="sigmoid",
            cv=3,
        )
        m_platt.fit(X_tr_res, y[tr])
        p_platt = m_platt.predict_proba(X_te_res)

        # 3. Tree models on HpGP-1006 whitened global manifold
        m_rf = build_tabular_model("rf", num_classes=2, seed=seed, use_class_weight=True)
        m_hgb = build_tabular_model("hgb", num_classes=2, seed=seed, use_class_weight=True)
        m_rf.fit(X_tr_wht, y[tr])
        m_hgb.fit(X_tr_wht, y[tr])
        p_rf = m_rf.predict_proba(X_te_wht)
        p_hgb = m_hgb.predict_proba(X_te_wht)

        oof_lr[te] = p_lr
        oof_platt[te] = p_platt
        oof_stack[te] = 0.55 * p_platt + 0.30 * p_rf + 0.15 * p_hgb

    rows = []
    stack_md = ""
    for mname, oof in [
        ("logreg_l2_res", oof_lr),
        ("platt_logreg_res", oof_platt),
        ("dual_manifold_calibrated_stack", oof_stack),
    ]:
        rep = evaluate_ood_predictions(
            df, y, oof, domain_col=group_col, strategy=f"{group_col} | {mname}", n_bootstrap=n_bootstrap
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
        if mname == "dual_manifold_calibrated_stack":
            stack_md = format_ood_report(rep)
    return rows, stack_md


def make_m13_figure(fig_path: Path, results: list[dict]) -> None:
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=300)

    # Panel A: LOCO Comparison — 3-Protein vs 6-Protein HpGP-1006 Residual & Calibrated Stack
    order_a = [
        ("loco_3p_res10_pure", "logreg_l2_res", "3P Res10\nPure (LR)"),
        ("loco_3p_res10_pure", "dual_manifold_calibrated_stack", "3P Dual\nPure Stack"),
        ("loco_6p_res10_pure", "dual_manifold_calibrated_stack", "6P Dual\nPure Stack"),
        ("loco_3p_res10_full", "platt_logreg_res", "3P Res10\nPlatt Full"),
        ("loco_3p_res10_full", "dual_manifold_calibrated_stack", "3P Dual\nFull Stack"),
        ("loco_6p_res10_full", "dual_manifold_calibrated_stack", "6P Dual\nFull Stack"),
    ]
    lookup = {(r["experiment"], r["model"]): r for r in results}
    lbls, ov, mac, wst, eces = [], [], [], [], []
    for ek, mk, lbl in order_a:
        if (ek, mk) in lookup:
            r = lookup[(ek, mk)]
            lbls.append(lbl)
            ov.append(r["auroc"])
            mac.append(r["macro_domain_auroc"])
            wst.append(r["worst_domain_auroc"])
            eces.append(r["ece"])

    x = np.arange(len(lbls))
    w = 0.25
    ax1.bar(x - w, ov, w, label="Overall LOCO", color="#1d4ed8")
    ax1.bar(x, mac, w, label="Macro Continent", color="#10b981")
    ax1.bar(x + w, wst, w, label="Worst Continent", color="#f59e0b")
    for i in range(len(lbls)):
        ax1.text(x[i] - w, ov[i] + 0.009, f"{ov[i]:.3f}", ha="center", fontsize=7.6, fontweight="bold")
        ax1.text(x[i], mac[i] + 0.009, f"{mac[i]:.2f}", ha="center", fontsize=7.6)
        ax1.text(x[i] + w, wst[i] + 0.009, f"{wst[i]:.2f}", ha="center", fontsize=7.6)
        ax1.text(x[i], 0.345, f"ECE {eces[i]:.3f}", ha="center", fontsize=7.1, color="#374151",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#f3f4f6", ec="#d1d5db", alpha=0.9))
    ax1.set_ylim(0.32, 0.84)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.0)
    ax1.set_ylabel("Strict LOCO AUROC (n=553)")
    ax1.set_title("A. 3P vs 6P HpGP-1006 Residual & Platt-Calibrated Stack", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.3, loc="upper left", ncol=3)

    # Panel B: Ultra-Strict Leave-One-Superpopulation-Out (LOSO) Clade OOD Stress Test
    order_b = [
        ("loso_3p_res10_pure", "dual_manifold_calibrated_stack", "3P Pure\n(LOSO)"),
        ("loso_6p_res10_pure", "dual_manifold_calibrated_stack", "6P Pure\n(LOSO)"),
        ("loso_3p_res10_full", "platt_logreg_res", "3P Platt\nFull (LOSO)"),
        ("loso_3p_res10_full", "dual_manifold_calibrated_stack", "3P Dual\nFull (LOSO)"),
        ("loso_6p_res10_full", "dual_manifold_calibrated_stack", "6P Dual\nFull (LOSO)"),
    ]
    lbls2, ov2, mac2, wst2, eces2 = [], [], [], [], []
    for ek, mk, lbl in order_b:
        if (ek, mk) in lookup:
            r = lookup[(ek, mk)]
            lbls2.append(lbl)
            ov2.append(r["auroc"])
            mac2.append(r["macro_domain_auroc"])
            wst2.append(r["worst_domain_auroc"])
            eces2.append(r["ece"])

    x2 = np.arange(len(lbls2))
    ax2.bar(x2 - w, ov2, w, label="Overall LOSO", color="#7c3aed")
    ax2.bar(x2, mac2, w, label="Macro Clade", color="#0d9488")
    ax2.bar(x2 + w, wst2, w, label="Worst Clade", color="#ea580c")
    for i in range(len(lbls2)):
        ax2.text(x2[i] - w, ov2[i] + 0.009, f"{ov2[i]:.3f}", ha="center", fontsize=7.8, fontweight="bold")
        ax2.text(x2[i], mac2[i] + 0.009, f"{mac2[i]:.2f}", ha="center", fontsize=7.8)
        ax2.text(x2[i] + w, wst2[i] + 0.009, f"{wst2[i]:.2f}", ha="center", fontsize=7.8)
        ax2.text(x2[i], 0.345, f"ECE {eces2[i]:.3f}", ha="center", fontsize=7.2, color="#374151",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#f3f4f6", ec="#d1d5db", alpha=0.9))
    ax2.set_ylim(0.32, 0.84)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls2, fontsize=8.3)
    ax2.set_ylabel("Strict Leave-One-Superpopulation-Out AUROC")
    ax2.set_title("B. Evolutionary Clade Stress Test (LOSO: Unseen Superpopulations)", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.3, loc="upper left", ncol=3)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M13 6-Protein HpGP-1006 Residual & LOSO Clade Stress Test.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--hpgp-meta", type=Path, default=REPO_ROOT / "data/interim/hpgp_phase1_aligned.tsv")
    parser.add_argument("--m4b-npz", type=Path, required=True)
    parser.add_argument("--m6-npz", type=Path, required=True)
    parser.add_argument("--m7-npz", type=Path, required=True)
    parser.add_argument("--m11-npz", type=Path, required=True)
    parser.add_argument(
        "--vir-fasta",
        type=Path,
        default=REPO_ROOT / "data/raw/external/hpml/extracted/Venkatesh-99-HP_ML-ea739da/preprocessing/prepoc_data/vir_genes.fasta",
    )
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "data/raw/external/m13_hpgp1006")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m13_6prot_hpgp_loso")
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

    hpgp_ids = [str(x) for x in m11["hpgp_ids"].tolist()]
    hpgp_subpops = hpgp_meta.loc[hpgp_ids, "fs_subpopulation"].astype(str).to_numpy()
    hpgp_superpops = hpgp_meta.loc[hpgp_ids, "superpopulation"].astype(str).to_numpy()

    # Download PRJNA529500 genomes to extract the 3 remaining proteins (`nth_HP0585`, `vacAs1m1`, `cagA`)
    bs_to_fna = download_prjna529500_genomes(args.work_dir)
    hpgp_bs = hpgp_meta.loc[hpgp_ids, "biosample_accession"].astype(str).tolist()
    query_fasta = args.work_dir / "extra3_loci.fasta"
    build_query_locus_panel(args.vir_fasta, query_fasta)
    new_loci = ["nth_HP0585", "vacAs1m1", "cagA"]
    hits_list = [
        extract_locus_sequences_blast(bs_to_fna[bs], query_fasta, new_loci, max_bp=1024) if bs in bs_to_fna else {}
        for bs in hpgp_bs
    ]
    peps = {loc: [translate_best_frame(h.get(loc, "")) for h in hits_list] for loc in new_loci}
    hit_rates = {loc: round(100.0 * sum(1 for h in hits_list if loc in h) / len(hpgp_ids), 1) for loc in new_loci}
    print(f"[OK] Extracted 3 additional loci on {len(hpgp_ids)} HpGP genomes: {hit_rates}")

    # Embed `cagA` (8M), `nth_HP0585` (35M), `vacAs1m1` (150M) matching M8 polymorphism-matched assignment
    _, tok8, mdl8, dev = load_hf_encoder("facebook/esm2_t6_8M_UR50D")
    hpgp_caga_8 = embed_sequences(peps["cagA"], tok8, mdl8, dev, batch_size=64, max_length=512).astype(np.float32)
    del mdl8

    _, tok35, mdl35, dev = load_hf_encoder("facebook/esm2_t12_35M_UR50D")
    hpgp_nth_35 = embed_sequences(peps["nth_HP0585"], tok35, mdl35, dev, batch_size=32, max_length=512).astype(np.float32)
    del mdl35

    _, tok150, mdl150, dev = load_hf_encoder("facebook/esm2_t30_150M_UR50D")
    hpgp_vaca_150 = embed_sequences(peps["vacAs1m1"], tok150, mdl150, dev, batch_size=16, max_length=512).astype(np.float32)
    del mdl150

    # Save full 6-protein HpGP-1006 embeddings for future reuse
    np.savez_compressed(
        args.out_dir / "hpgp1006_6prot_esm2_embeddings.npz",
        hpgp_ids=np.array(hpgp_ids, dtype=object),
        esm150_hopQI=m11["esm150_hopQI"].astype(np.float32),
        esm35_hopQII=m11["esm35_hopQII"].astype(np.float32),
        esm35_mutY_HP0142=m11["esm35_mutY_HP0142"].astype(np.float32),
        esm35_nth_HP0585=hpgp_nth_35,
        esm150_vacAs1m1=hpgp_vaca_150,
        esm8_cagA=hpgp_caga_8,
    )

    clin_3p = [
        m7["esm150_hopQI"].astype(np.float32),
        m6["esm2_hopQII"].astype(np.float32),
        m6["esm2_mutY_HP0142"].astype(np.float32),
    ]
    hpgp_3p = [
        m11["esm150_hopQI"].astype(np.float32),
        m11["esm35_hopQII"].astype(np.float32),
        m11["esm35_mutY_HP0142"].astype(np.float32),
    ]

    clin_6p = clin_3p + [
        m6["esm2_nth_HP0585"].astype(np.float32),
        m7["esm150_vacAs1m1"].astype(np.float32),
        m7["esm8_cagA"].astype(np.float32),
    ]
    hpgp_6p = hpgp_3p + [hpgp_nth_35, hpgp_vaca_150, hpgp_caga_8]

    # Assign unsupervised evolutionary superpopulation to all 553 clinical genomes for LOSO stress test
    sup_assigned, sup_counts = assign_unsupervised_superpopulation(clin_3p, hpgp_3p, hpgp_superpops, min_n=15)
    df["unsupervised_superpop"] = sup_assigned
    # Merge tiny superpopulations (<15 clinical samples) into "Other_Clades" so every LOSO fold has GC+nonGC
    vc = df["unsupervised_superpop"].value_counts()
    keep_sups = set(vc[vc >= 15].index)
    df["loso_clade"] = df["unsupervised_superpop"].map(lambda s: s if s in keep_sups else "Other_Clades")
    loso_counts = df.groupby("loso_clade")["gastric_cancer"].agg(["count", "sum"]).to_dict("index")
    print(f"[OK] Unsupervised LOSO clades (n=553): {loso_counts}")

    # Compute HpGP-1006 subpopulation-residualized embeddings (alpha=1.0 & alpha=0.75)
    c3_r10, h3_r10, _ = compute_hpgp_subpop_residuals(clin_3p, hpgp_3p, hpgp_subpops, alpha=1.0)
    c3_r75, h3_r75, _ = compute_hpgp_subpop_residuals(clin_3p, hpgp_3p, hpgp_subpops, alpha=0.75)
    c6_r10, h6_r10, _ = compute_hpgp_subpop_residuals(clin_6p, hpgp_6p, hpgp_subpops, alpha=1.0)
    c6_r75, h6_r75, _ = compute_hpgp_subpop_residuals(clin_6p, hpgp_6p, hpgp_subpops, alpha=0.75)

    results = []
    detail_blocks = []

    specs = [
        ("loco_3p_res10_pure", c3_r10, h3_r10, clin_3p, hpgp_3p, mutspec_cols, "macro_region"),
        ("loco_3p_res75_full", c3_r75, h3_r75, clin_3p, hpgp_3p, mutspec_cols + ["Age", "Sex"], "macro_region"),
        ("loco_3p_res10_full", c3_r10, h3_r10, clin_3p, hpgp_3p, mutspec_cols + ["Age", "Sex"], "macro_region"),
        ("loco_6p_res10_pure", c6_r10, h6_r10, clin_6p, hpgp_6p, mutspec_cols, "macro_region"),
        ("loco_6p_res75_full", c6_r75, h6_r75, clin_6p, hpgp_6p, mutspec_cols + ["Age", "Sex"], "macro_region"),
        ("loco_6p_res10_full", c6_r10, h6_r10, clin_6p, hpgp_6p, mutspec_cols + ["Age", "Sex"], "macro_region"),
        ("loso_3p_res10_pure", c3_r10, h3_r10, clin_3p, hpgp_3p, mutspec_cols, "loso_clade"),
        ("loso_6p_res10_pure", c6_r10, h6_r10, clin_6p, hpgp_6p, mutspec_cols, "loso_clade"),
        ("loso_3p_res10_full", c3_r10, h3_r10, clin_3p, hpgp_3p, mutspec_cols + ["Age", "Sex"], "loso_clade"),
        ("loso_6p_res10_full", c6_r10, h6_r10, clin_6p, hpgp_6p, mutspec_cols + ["Age", "Sex"], "loso_clade"),
    ]

    for exp_name, cr, hr, craw, hraw, extra, gcol in specs:
        rows, md = eval_manifold_and_calibrated_stack(
            df, cr, hr, craw, hraw, extra, group_col=gcol, pca_per_block=6, n_bootstrap=args.n_bootstrap
        )
        for r in rows:
            r["experiment"] = exp_name
            r["group_col"] = gcol
            results.append(r)
            print(
                f"[M13 {gcol[:4].upper()}] {exp_name:22s} | {r['model']:30s} | AUROC={r['auroc']:.3f} "
                f"[{r['auroc_ci_low']:.3f},{r['auroc_ci_high']:.3f}] | AUPRC={r['auprc']:.3f} "
                f"ECE={r['ece']:.3f} | macro={r['macro_domain_auroc']:.3f} | worst={r['worst_domain']} ({r['worst_domain_auroc']:.3f})"
            )
        if exp_name in ("loco_3p_res10_full", "loco_6p_res10_full", "loso_3p_res10_full", "loso_6p_res10_full"):
            detail_blocks.append(f"#### {exp_name} (dual_manifold_calibrated_stack)\n" + md)

    fig_path = args.out_dir / "figures/fig12_m13_6prot_hpgp_residual_and_loso.png"
    make_m13_figure(fig_path, results)

    summary = {
        "new_loci_hit_rates_pct": hit_rates,
        "unsupervised_superpop_counts": sup_counts,
        "loso_clades": loso_counts,
        "results": results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# M13 Report: 6-Protein HpGP-1006 Residual Manifold, Platt Calibration & Leave-One-Superpopulation-Out (LOSO) Stress Test",
        "",
        "## 1. Summary of Full 6-Protein HpGP-1006 Expansion & LOSO Clades",
        "",
        f"- **HpGP-1006 Additional 3-Locus Extraction Rates**: `nth_HP0585` {hit_rates['nth_HP0585']}%, `vacAs1m1` {hit_rates['vacAs1m1']}%, `cagA` {hit_rates['cagA']}%.",
        f"- **Unsupervised Evolutionary Clades (`loso_clade`, n=553)**: `{loso_counts}`.",
        "",
        "## 2. Strict LOCO & LOSO Benchmark Results (n=553)",
        "",
        "| Experiment | Split | Model | OOD AUROC [95% CI] | AUPRC | ECE | Macro AUROC | Worst Domain |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['experiment']}` | `{r['group_col']}` | `{r['model']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend(["", "## 3. Per-Domain Breakdown (Key Dual-Manifold Calibrated Stacks)", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path} and {fig_path}")


if __name__ == "__main__":
    main()
