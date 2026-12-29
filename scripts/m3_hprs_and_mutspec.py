#!/usr/bin/env python3
"""M3: Audit HpRS (PNAS 2026 Asian Correa-cascade cohort) & test phylogeny-invariant
mutational-spectrum features (8-oxoG G>T / C>A oxidative DNA damage) under strict LOCO.

Runs entirely on GitHub Actions (zero local compute).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hpgp.baselines.virulence_tabular import evaluate_tabular_baseline  # noqa: E402
from hpgp.eval.ood_eval import evaluate_ood_predictions, format_ood_report  # noqa: E402

SUB_COLS = [
    "A>C", "A>G", "A>T",
    "C>A", "C>G", "C>T",
    "G>A", "G>C", "G>T",
    "T>A", "T>C", "T>G",
]


def audit_hprs_repo(dest_dir: Path) -> dict:
    """Shallow-clone HpRS GitHub repo (Song et al. PNAS 2026) and inventory data/labels."""
    info: dict = {
        "repo_url": "https://github.com/ayasxla15-star/HpRS",
        "bioproject": "PRJNA1419121",
        "clone_ok": False,
        "files": [],
        "candidate_tables": [],
        "ncbi_prjna1419121_links": {},
    }
    if not dest_dir.exists():
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", info["repo_url"], str(dest_dir)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        info["clone_ok"] = proc.returncode == 0
        if proc.returncode != 0:
            info["clone_error"] = proc.stderr[:500]
    else:
        info["clone_ok"] = True

    if info["clone_ok"]:
        for p in sorted(dest_dir.rglob("*")):
            if p.is_file() and ".git" not in p.parts:
                rel = str(p.relative_to(dest_dir))
                sz = p.stat().st_size
                info["files"].append({"path": rel, "size_bytes": sz})
                if p.suffix.lower() in {".csv", ".tsv", ".txt", ".xlsx", ".json"} and sz < 25_000_000:
                    entry: dict = {"path": rel, "size_kb": round(sz / 1024, 1)}
                    try:
                        if p.suffix.lower() == ".csv":
                            tdf = pd.read_csv(p, nrows=5)
                            entry["cols"] = list(tdf.columns[:15])
                            entry["n_cols"] = int(tdf.shape[1])
                        elif p.suffix.lower() == ".tsv":
                            tdf = pd.read_csv(p, sep="\t", nrows=5)
                            entry["cols"] = list(tdf.columns[:15])
                            entry["n_cols"] = int(tdf.shape[1])
                        elif p.suffix.lower() == ".xlsx":
                            import openpyxl

                            wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
                            entry["sheets"] = wb.sheetnames
                            wb.close()
                    except Exception as exc:
                        entry["parse_note"] = str(exc)[:120]
                    info["candidate_tables"].append(entry)

    # Query NCBI elink for PRJNA1419121 (uid=1419121) across biosample/sra/assembly/nuccore
    for db in ("biosample", "sra", "assembly", "nuccore"):
        url = (
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
            f"?dbfrom=bioproject&db={db}&id=1419121&retmode=json"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "hpgp-m3/0.1"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                d = json.loads(resp.read())
            lsets = d.get("linksets", [{}])[0].get("linksetdbs", [])
            n = sum(len(ls.get("links", [])) for ls in lsets)
            info["ncbi_prjna1419121_links"][db] = int(n)
        except Exception as exc:
            info["ncbi_prjna1419121_links"][db] = f"error: {exc}"
    return info


def add_phylogeny_invariant_mutspec_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Construct normalized 12-class mutational spectrum + oxidative-damage / Ti-Tv ratios.

    Normalizing by total substitution count removes phylogenetic distance from the reference
    strain (a major geographic confounder in raw SNP counts), isolating relative mutational
    processes such as 8-oxoG oxidative DNA damage (G>T and C>A transversions).
    """
    out = df.copy()
    sub_mat = out[SUB_COLS].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    total_subs = sub_mat.sum(axis=1).replace(0.0, np.nan)

    new_cols: list[str] = []
    for c in SUB_COLS:
        cname = f"mutfrac_{c.replace('>', '_to_')}"
        out[cname] = (sub_mat[c] / total_subs).fillna(0.0)
        new_cols.append(cname)

    # Oxidative 8-oxoG transversion burden (G>T + C>A)
    out["oxog_transversion_frac"] = ((sub_mat["G>T"] + sub_mat["C>A"]) / total_subs).fillna(0.0)
    # Transition / Transversion ratio
    ti = sub_mat["A>G"] + sub_mat["G>A"] + sub_mat["C>T"] + sub_mat["T>C"]
    tv = total_subs - ti
    out["ti_tv_ratio"] = (ti / tv.replace(0.0, np.nan)).fillna(0.0)
    # Indel-to-SNP ratio (normalized structural/frameshift pressure)
    if "Indels" in out.columns and "SNPs" in out.columns:
        indels = pd.to_numeric(out["Indels"], errors="coerce").fillna(0.0)
        snps = pd.to_numeric(out["SNPs"], errors="coerce").replace(0.0, np.nan)
        out["indel_to_snp_ratio"] = (indels / snps).fillna(0.0)
        new_cols.append("indel_to_snp_ratio")

    new_cols.extend(["oxog_transversion_frac", "ti_tv_ratio"])
    return out, new_cols


def main() -> None:
    parser = argparse.ArgumentParser(description="M3 HpRS audit & mutational-spectrum LOCO test.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--feature-groups", type=Path, default=REPO_ROOT / "data/interim/hpml_feature_groups.json")
    parser.add_argument("--hprs-dir", type=Path, default=REPO_ROOT / "data/raw/external/hprs_repo")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m3_hprs_mutspec")
    parser.add_argument("--n-bootstrap", type=int, default=300)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Part A: HpRS repo & NCBI PRJNA1419121 audit
    hprs_audit = audit_hprs_repo(args.hprs_dir)
    (args.out_dir / "hprs_audit.json").write_text(json.dumps(hprs_audit, indent=2), encoding="utf-8")
    print(f"[HpRS] clone_ok={hprs_audit['clone_ok']}, files={len(hprs_audit['files'])}, ncbi_links={hprs_audit['ncbi_prjna1419121_links']}")

    # Part B: Phylogeny-invariant mutational spectrum LOCO benchmark on HP_ML
    raw_df = pd.read_csv(args.cohort, sep="\t")
    fgs = json.loads(args.feature_groups.read_text(encoding="utf-8"))
    df, mutspec_cols = add_phylogeny_invariant_mutspec_features(raw_df)

    # Check within-continent oxog_transversion_frac separation
    oxog_stats = (
        df.groupby(["macro_region", "gastric_cancer"])["oxog_transversion_frac"]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    oxog_stats.to_csv(args.out_dir / "oxog_by_continent.csv", index=False)

    models = ["logreg", "rf", "hgb"]
    for opt in ("xgboost", "lightgbm"):
        if importlib.util.find_spec(opt):
            models.append(opt)

    feature_sets = {
        "oxog_only_3": ["mutfrac_G_to_T", "mutfrac_C_to_A", "oxog_transversion_frac"],
        "mutspec_15": mutspec_cols,
        "mutspec_plus_vir11": mutspec_cols + fgs["virulence_11"],
        "mutspec_plus_age_sex": mutspec_cols + ["Age", "Sex"],
        "genomic_all_530": fgs["genomic_all"],
        "combined_no_geo_532": fgs["combined_no_geo"],
    }

    rows = []
    detail_blocks = []
    for split_label, group_col in [("loco", "macro_region"), ("leave_source_out", "source")]:
        eval_df = df.copy()
        strat = split_label
        if split_label == "leave_source_out":
            eval_df = eval_df[eval_df["source"].isin(["EnteroBase", "NCBI_Assembly"])].reset_index(drop=True)
            strat = "loco"

        for fg_name, cols in feature_sets.items():
            for m in models:
                res = evaluate_tabular_baseline(
                    eval_df,
                    target_col="gastric_cancer",
                    feature_cols=cols,
                    model_name=m,
                    feature_set_name=fg_name,
                    split_strategy=strat,
                    group_col=group_col,
                    n_bootstrap=args.n_bootstrap,
                )
                row = {
                    "split": split_label,
                    "feature_set": fg_name,
                    "model": m,
                    "n": res.n_samples,
                    "n_features": res.n_features,
                    "auroc": round(res.overall_metrics["auroc"], 4),
                    "auroc_ci_low": round(res.overall_metrics.get("auroc_ci_low", float("nan")), 4),
                    "auroc_ci_high": round(res.overall_metrics.get("auroc_ci_high", float("nan")), 4),
                    "auprc": round(res.overall_metrics["auprc"], 4),
                    "ece": round(res.overall_metrics["ece"], 4),
                    "fold_auroc_mean": round(res.overall_metrics.get("fold_auroc_mean", float("nan")), 4),
                    "fold_auroc_worst": round(res.overall_metrics.get("fold_auroc_worst", float("nan")), 4),
                }
                rows.append(row)
                print(
                    f"[{split_label:16s}] {fg_name:20s} | {m:8s} | AUROC={row['auroc']:.3f} "
                    f"[{row['auroc_ci_low']:.3f},{row['auroc_ci_high']:.3f}] | "
                    f"macro={row['fold_auroc_mean']:.3f} | worst={row['fold_auroc_worst']:.3f}"
                )
                if split_label == "loco" and fg_name in ("mutspec_15", "mutspec_plus_age_sex") and m in ("logreg", "hgb", "xgboost"):
                    rep = evaluate_ood_predictions(
                        eval_df, res.oof_targets, res.oof_probs, domain_col="macro_region", strategy=f"loco | {fg_name} | {m}", n_bootstrap=0
                    )
                    detail_blocks.append(format_ood_report(rep))

    (args.out_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Build Markdown report
    lines = [
        "# M3 Report: HpRS Asian Cohort Audit & Phylogeny-Invariant Mutational Spectrum LOCO Test",
        "",
        "## 1. HpRS (`PNAS` 2026, `PRJNA1419121`) Public Availability Audit",
        f"- GitHub clone (`{hprs_audit['repo_url']}`): **{'OK' if hprs_audit['clone_ok'] else 'FAILED'}** ({len(hprs_audit['files'])} files)",
        f"- NCBI `PRJNA1419121` linked records: `{json.dumps(hprs_audit['ncbi_prjna1419121_links'])}`",
        "",
    ]
    if hprs_audit["candidate_tables"]:
        lines.append("| File | Size (KB) | Columns / Sheets |")
        lines.append("|---|---:|---|")
        for t in hprs_audit["candidate_tables"][:20]:
            meta = t.get("cols") or t.get("sheets") or t.get("parse_note", "")
            lines.append(f"| `{t['path']}` | {t['size_kb']} | `{str(meta)[:120]}` |")
        lines.append("")

    lines.extend([
        "## 2. Normalized 8-oxoG Oxidative Damage Fraction (`(G>T + C>A) / total_subs`) by Continent",
        "",
        "| Macro Region | GC Label | n | Mean oxoG Frac | Std |",
        "|---|---:|---:|---:|---:|",
    ])
    for _, r in oxog_stats.iterrows():
        lines.append(
            f"| `{r['macro_region']}` | {int(r['gastric_cancer'])} | {int(r['count'])} | {r['mean']:.4f} | {r['std']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Phylogeny-Invariant Mutational Spectrum vs 530-Dim Global Genomic Features (OOD Benchmark)",
        "",
        "| Split | Feature Set | Model | #Feat | AUROC [95% CI] | AUPRC | ECE | Macro Fold AUROC | Worst Fold AUROC |",
        "|---|---|---|---:|---|---:|---:|---:|---:|",
    ])
    for r in rows:
        lines.append(
            f"| `{r['split']}` | `{r['feature_set']}` | `{r['model']}` | {r['n_features']} | "
            f"**{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['fold_auroc_mean']:.3f} | {r['fold_auroc_worst']:.3f} |"
        )

    lines.extend(["", "## 4. Per-Continent LOCO Breakdown (Selected Models)", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path}")


if __name__ == "__main__":
    main()
