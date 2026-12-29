#!/usr/bin/env python3
"""M7: Protein Language Model Scaling Law (ESM-2 8M vs 35M vs 150M) + 6-Protein Calibrated Ensemble.

Reuses:
  - M4b ProkBERT-mini embeddings (Run 52536939784)
  - M6 ESM-2-35M embeddings (Run 52549080760)
Computes fresh embeddings on the EXACT same 553 NCBI H. pylori genomes & 6 translated core proteins
(`hopQII`, `hopQI`, `mutY_HP0142`, `nth_HP0585`, `cagA`, `vacAs1m1`) for:
  - `facebook/esm2_t6_8M_UR50D` (8M)
  - `facebook/esm2_t30_150M_UR50D` (150M)

Evaluates strictly under Leave-One-Continent-Out (LOCO):
  1. Single-protein scaling law across all 6 loci (8M -> 35M -> 150M)
  2. 3-protein (HopQ+MutY) vs 6-protein (all 6) pure-bacterial & full-model scaling
  3. Leakage-free fold-wise soft-voting calibrated ensemble (LogReg-L2 + RF + HGB)
Generates `figures/fig7_m7_esm2_scaling_law.png` (300 DPI).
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
from m4a_locus_dna_fm import (  # noqa: E402
    add_mutspec_features,
    build_query_locus_panel,
    download_ncbi_assemblies,
    extract_locus_sequences_blast,
)
from m6_dna_vs_protein_fm import (  # noqa: E402
    HOPQ_MUTY,
    KEY_LOCI,
    build_locus_emb_dict,
    eval_multi_backbone_loco,
    load_hf_encoder,
)


def eval_calibrated_ensemble_loco(
    df: pd.DataFrame,
    emb_blocks: list[np.ndarray],
    extra_cols: list[str],
    *,
    pca_per_block: int = 6,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[dict, str]:
    """Soft-voting ensemble (LogReg-L2 + RF + HGB) with all preprocessing strictly inside each LOCO fold."""
    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)

    ex_df = df[extra_cols].copy()
    for c in ex_df.columns:
        if not pd.api.types.is_numeric_dtype(ex_df[c]):
            ex_df[c] = (ex_df[c].astype(str).str.lower() == "male").astype(float)
    X_extra = ex_df.to_numpy(dtype=float) if extra_cols else None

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

        m_lr = LogisticRegression(max_iter=2000, C=0.25, class_weight="balanced", random_state=seed)
        m_rf = build_tabular_model("rf", num_classes=2, seed=seed, use_class_weight=True)
        m_hgb = build_tabular_model("hgb", num_classes=2, seed=seed, use_class_weight=True)

        m_lr.fit(X_tr, y[tr])
        m_rf.fit(X_tr, y[tr])
        m_hgb.fit(X_tr, y[tr])

        # Weighted probability blend: 0.45 LogReg + 0.35 RF + 0.20 HGB
        p = (
            0.45 * m_lr.predict_proba(X_te)
            + 0.35 * m_rf.predict_proba(X_te)
            + 0.20 * m_hgb.predict_proba(X_te)
        )
        oof[te] = p

    rep = evaluate_ood_predictions(
        df, y, oof, domain_col="macro_region", strategy="loco | ensemble(LR+RF+HGB)", n_bootstrap=n_bootstrap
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


def make_m7_figure(fig_dir: Path, scaling_rows: list[dict], results: list[dict]) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Left panel: ESM-2 Scaling Law (8M -> 35M -> 150M) for pure-bacterial & full models
    scales = ["ESM2-8M", "ESM2-35M", "ESM2-150M"]
    x_s = np.arange(len(scales))

    def best_auroc(exp_prefix: str, metric: str = "auroc") -> list[float]:
        out = []
        for s in scales:
            key = f"{s.lower().replace('-', '')}_{exp_prefix}"
            matches = [r[metric] for r in results if r["experiment"] == key]
            out.append(max(matches) if matches else np.nan)
        return out

    ax1.plot(x_s, best_auroc("3prot_only"), marker="o", linewidth=2.2, color="#2563eb", label="3 Proteins Only (HopQ+MutY)")
    ax1.plot(x_s, best_auroc("6prot_only"), marker="s", linewidth=2.2, color="#7c3aed", label="6 Proteins Only (All 6)")
    ax1.plot(x_s, best_auroc("6prot_mutspec_demo"), marker="^", linewidth=2.4, color="#dc2626", label="6 Proteins + MutSpec + Age/Sex")
    ax1.plot(x_s, best_auroc("6prot_mutspec_demo", "macro_domain_auroc"), marker="D", linewidth=2.0, linestyle="--", color="#10b981", label="6P+MS+Demo (Macro Continent)")
    ax1.axhline(0.50, color="#9ca3af", linestyle=":", linewidth=1.1)
    for xi, v in zip(x_s, best_auroc("3prot_only")):
        if np.isfinite(v):
            ax1.text(xi, v - 0.028 if xi != 1 else v + 0.012, f"{v:.3f}", ha="center", fontsize=8.8, fontweight="bold", color="#1d4ed8")
    for xi, v in zip(x_s, best_auroc("6prot_mutspec_demo")):
        if np.isfinite(v):
            dy = -0.024 if xi == 1 else 0.014
            ax1.text(xi, v + dy, f"{v:.3f}", ha="center", fontsize=8.8, fontweight="bold", color="#b91c1c")
    for xi, v in zip(x_s, best_auroc("6prot_mutspec_demo", "macro_domain_auroc")):
        if np.isfinite(v) and xi == 1:
            ax1.text(xi, v + 0.014, f"{v:.3f}", ha="center", fontsize=8.8, fontweight="bold", color="#047857")
    ax1.set_xticks(x_s)
    ax1.set_xticklabels(["ESM-2 8M\n(6 layers)", "ESM-2 35M\n(12 layers)", "ESM-2 150M\n(30 layers)"])
    ax1.set_ylim(0.45, 0.80)
    ax1.set_ylabel("Strict LOCO AUROC (n=553)")
    ax1.set_title("A. ESM-2 Parameter Scaling Law (8M → 35M → 150M)", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Right panel: Best Full Models Comparison (Overall, Macro, Worst)
    best_by_exp = {}
    for r in results:
        k = r["experiment"]
        if k not in best_by_exp or r["auroc"] > best_by_exp[k]["auroc"]:
            best_by_exp[k] = r

    order = [
        ("esm28m_6prot_mutspec_demo", "ESM-2 8M\n6P+MS+Demo"),
        ("esm235m_6prot_mutspec_demo", "ESM-2 35M\n6P+MS+Demo"),
        ("esm2150m_6prot_mutspec_demo", "ESM-2 150M\n6P+MS+Demo"),
        ("ensemble_35m_6prot_demo", "Ensemble\n35M 6P"),
        ("ensemble_hybrid_35m_150m_prok", "Hybrid Ensemble\nProk+35M+150M"),
    ]
    lbls, ov, mac, wst = [], [], [], []
    for k, lbl in order:
        if k in best_by_exp:
            lbls.append(lbl)
            ov.append(best_by_exp[k]["auroc"])
            mac.append(best_by_exp[k]["macro_domain_auroc"])
            wst.append(best_by_exp[k]["worst_domain_auroc"])

    x2 = np.arange(len(lbls))
    w = 0.25
    ax2.bar(x2 - w, ov, w, label="Overall LOCO", color="#1d4ed8")
    ax2.bar(x2, mac, w, label="Macro Continent", color="#10b981")
    ax2.bar(x2 + w, wst, w, label="Worst Continent", color="#f59e0b")
    for i in range(len(lbls)):
        ax2.text(x2[i] - w, ov[i] + 0.01, f"{ov[i]:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax2.text(x2[i], mac[i] + 0.01, f"{mac[i]:.2f}", ha="center", fontsize=8)
        ax2.text(x2[i] + w, wst[i] + 0.01, f"{wst[i]:.2f}", ha="center", fontsize=8)
    ax2.set_ylim(0.35, 0.84)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(lbls, fontsize=8.5)
    ax2.set_ylabel("Strict LOCO AUROC")
    ax2.set_title("B. 6-Protein Scaling & Calibrated Hybrid Ensembles", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig7_m7_esm2_scaling_law.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M7 ESM-2 8M/35M/150M scaling law & 6-protein ensemble.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--m4b-npz", type=Path, required=True)
    parser.add_argument("--m6-npz", type=Path, required=True)
    parser.add_argument(
        "--vir-fasta",
        type=Path,
        default=REPO_ROOT / "data/raw/external/hpml/extracted/Venkatesh-99-HP_ML-ea739da/preprocessing/prepoc_data/vir_genes.fasta",
    )
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "data/raw/external/m7_ncbi_553")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m7_esm2_scaling")
    parser.add_argument("--n-bootstrap", type=int, default=300)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(args.cohort, sep="\t")
    df_all, mutspec_cols = add_mutspec_features(raw_df)

    # Load M4b ProkBERT & M6 ESM-2-35M embeddings (exact 553 genome order)
    m4b = np.load(args.m4b_npz, allow_pickle=True)
    m6 = np.load(args.m6_npz, allow_pickle=True)
    gids = [str(x) for x in m4b["genome_ids"].tolist()]
    df = df_all.set_index("Genome_ID").loc[gids].reset_index()

    prok_embs = {l: m4b[f"emb_{l}"].astype(np.float32) for l in KEY_LOCI if f"emb_{l}" in m4b}
    esm35_embs = {l: m6[f"esm2_{l}"].astype(np.float32) for l in KEY_LOCI if f"esm2_{l}" in m6}
    print(f"[OK] Loaded M4b ProkBERT & M6 ESM-2-35M for {len(df)} genomes.")

    # Download same 553 NCBI assemblies & extract 6 key loci
    query_fasta = args.work_dir / "key_loci.fasta"
    all_names = build_query_locus_panel(args.vir_fasta, query_fasta)
    active_loci = [l for l in KEY_LOCI if l in all_names]
    fna_map = download_ncbi_assemblies(gids, args.work_dir)
    hits_list = [
        extract_locus_sequences_blast(fna_map[g], query_fasta, active_loci, max_bp=1024) if g in fna_map else {}
        for g in gids
    ]

    # Embed with ESM-2 8M
    _, tok8, mdl8, dev = load_hf_encoder("facebook/esm2_t6_8M_UR50D")
    esm8_embs = build_locus_emb_dict(
        len(df), hits_list, active_loci, tok8, mdl8, dev,
        translate_to_protein=True, batch_size=32, max_length=340,
    )
    del mdl8, tok8

    # Embed with ESM-2 150M
    _, tok150, mdl150, dev = load_hf_encoder("facebook/esm2_t30_150M_UR50D")
    esm150_embs = build_locus_emb_dict(
        len(df), hits_list, active_loci, tok150, mdl150, dev,
        translate_to_protein=True, batch_size=32, max_length=340,
    )
    del mdl150, tok150

    # Save 8M & 150M embeddings compressed
    save_d = {"genome_ids": np.array(gids, dtype=object), "loci": np.array(active_loci, dtype=object)}
    for l in active_loci:
        save_d[f"esm8_{l}"] = esm8_embs[l].astype(np.float16)
        save_d[f"esm150_{l}"] = esm150_embs[l].astype(np.float16)
    np.savez_compressed(args.out_dir / "m7_esm8_esm150_embeddings_553.npz", **save_d)

    # 1. Single-locus Scaling Law table (8M -> 35M -> 150M)
    scaling_rows = []
    for l in active_loci:
        for sname, edict in [("ESM2-8M", esm8_embs), ("ESM2-35M", esm35_embs), ("ESM2-150M", esm150_embs)]:
            r, _ = eval_multi_backbone_loco(df, [edict[l]], [], model_name="logreg_l2", pca_per_block=8, n_bootstrap=200)
            scaling_rows.append({"locus": l, "scale": sname, **r})

    # 2. Multi-protein Scaling Law (3-prot vs 6-prot, pure bacterial vs +MutSpec+Demo)
    results = []
    detail_blocks = []
    for tag, edict in [("esm28m", esm8_embs), ("esm235m", esm35_embs), ("esm2150m", esm150_embs)]:
        for sub_name, loci_sub, extra in [
            ("3prot_only", HOPQ_MUTY, []),
            ("6prot_only", active_loci, []),
            ("6prot_mutspec", active_loci, mutspec_cols),
            ("6prot_mutspec_demo", active_loci, mutspec_cols + ["Age", "Sex"]),
        ]:
            exp_name = f"{tag}_{sub_name}"
            blocks = [edict[l] for l in loci_sub]
            for m in ("logreg_l2", "rf", "hgb"):
                r, md = eval_multi_backbone_loco(
                    df, blocks, extra, model_name=m, pca_per_block=6, n_bootstrap=args.n_bootstrap
                )
                r["experiment"] = exp_name
                r["model"] = m
                results.append(r)
                if tag == "esm2150m" and sub_name in ("6prot_only", "6prot_mutspec_demo") and m == "logreg_l2":
                    detail_blocks.append(f"#### {exp_name} ({m})\n" + md)
                print(
                    f"[M7 LOCO] {exp_name:30s} | {m:9s} | AUROC={r['auroc']:.3f} "
                    f"[{r['auroc_ci_low']:.3f},{r['auroc_ci_high']:.3f}] | "
                    f"macro={r['macro_domain_auroc']:.3f} | worst={r['worst_domain']} ({r['worst_domain_auroc']:.3f})"
                )

    # 3. Leakage-free Calibrated Soft-Voting Ensembles (LR + RF + HGB)
    for ens_name, blocks, extra in [
        ("ensemble_150m_6prot_pure", [esm150_embs[l] for l in active_loci], mutspec_cols),
        ("ensemble_150m_6prot_demo", [esm150_embs[l] for l in active_loci], mutspec_cols + ["Age", "Sex"]),
        ("ensemble_35m_6prot_demo", [esm35_embs[l] for l in active_loci], mutspec_cols + ["Age", "Sex"]),
        (
            "ensemble_hybrid_35m_150m_prok",
            [esm150_embs[l] for l in HOPQ_MUTY] + [esm35_embs[l] for l in HOPQ_MUTY] + [prok_embs[l] for l in HOPQ_MUTY],
            mutspec_cols + ["Age", "Sex"],
        ),
    ]:
        r, md = eval_calibrated_ensemble_loco(df, blocks, extra, pca_per_block=6, n_bootstrap=args.n_bootstrap)
        r["experiment"] = ens_name
        r["model"] = "soft_vote_LR_RF_HGB"
        results.append(r)
        detail_blocks.append(f"#### {ens_name}\n" + md)
        print(
            f"[M7 ENS ] {ens_name:30s} | {'ensemble':9s} | AUROC={r['auroc']:.3f} "
            f"[{r['auroc_ci_low']:.3f},{r['auroc_ci_high']:.3f}] | "
            f"ECE={r['ece']:.3f} | macro={r['macro_domain_auroc']:.3f} | worst={r['worst_domain']} ({r['worst_domain_auroc']:.3f})"
        )

    make_m7_figure(args.out_dir / "figures", scaling_rows, results)

    (args.out_dir / "summary.json").write_text(
        json.dumps({"scaling_single_locus": scaling_rows, "results": results}, indent=2), encoding="utf-8"
    )

    lines = [
        "# M7 Report: ESM-2 Scaling Law (8M → 35M → 150M) & 6-Protein Calibrated Ensemble (n=553, Strict LOCO)",
        "",
        "## 1. Single-Protein Scaling Law (8M → 35M → 150M)",
        "",
        "| Locus | Scale | LOCO AUROC [95% CI] | AUPRC | Macro AUROC | Worst Domain |",
        "|---|---|---|---:|---:|---|",
    ]
    for r in scaling_rows:
        lines.append(
            f"| `{r['locus']}` | `{r['scale']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend([
        "",
        "## 2. Multi-Protein Scaling & Calibrated Ensemble LOCO Benchmark (n=553)",
        "",
        "| Experiment | Model | LOCO AUROC [95% CI] | AUPRC | ECE | Macro Domain AUROC | Worst Domain |",
        "|---|---|---|---:|---:|---:|---|",
    ])
    for r in results:
        lines.append(
            f"| `{r['experiment']}` | `{r['model']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend(["", "## 3. Per-Continent LOCO Breakdown (Key 150M & Ensemble Models)", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path} and fig7_m7_esm2_scaling_law.png")


if __name__ == "__main__":
    main()
