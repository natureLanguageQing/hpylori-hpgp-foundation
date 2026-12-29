#!/usr/bin/env python3
"""Run M1 real Gastric Cancer vs Non-GC tabular baselines under strict OOD splits.

Evaluates leakage-free Pipelines (all imputation, scaling, and encoding inside each fold;
no global feature selection or oversampling leakage) across:
  - Splits: stratified (5-fold reference), loco (Leave-One-Continent-Out), leave_source_out (EnteroBase <-> NCBI)
  - Feature sets: virulence_11, demographics_no_geo, genomic_all, combined_no_geo
  - Models: logreg, rf, hgb (+ xgboost/lightgbm if installed via --include-optional)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hpgp.baselines.virulence_tabular import evaluate_tabular_baseline  # noqa: E402
from hpgp.eval.ood_eval import evaluate_ood_predictions, format_ood_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M1 GC vs Non-GC OOD benchmark.")
    parser.add_argument(
        "--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv"
    )
    parser.add_argument(
        "--feature-groups", type=Path, default=REPO_ROOT / "data/interim/hpml_feature_groups.json"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=REPO_ROOT / "outputs/m1_gc_baseline"
    )
    parser.add_argument("--n-bootstrap", type=int, default=300)
    parser.add_argument("--include-optional", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.cohort, sep="\t")
    fgs = json.loads(args.feature_groups.read_text(encoding="utf-8"))

    models = ["logreg", "rf", "hgb"]
    if args.include_optional:
        for opt in ("xgboost", "lightgbm"):
            if importlib.util.find_spec(opt):
                models.append(opt)

    feature_sets = [
        "virulence_11",
        "demographics_no_geo",
        "genomic_all",
        "combined_no_geo",
    ]
    split_specs = [
        ("stratified", None),
        ("loco", "macro_region"),
        ("leave_source_out", "source"),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []
    loco_detail_blocks: list[str] = []

    for split_label, group_col in split_specs:
        eval_df = df.copy()
        strategy = split_label
        if split_label == "leave_source_out":
            # Keep sources that have both classes (EnteroBase & NCBI_Assembly; SRA has 0 GC)
            eval_df = eval_df[eval_df["source"].isin(["EnteroBase", "NCBI_Assembly"])].reset_index(
                drop=True
            )
            strategy = "loco"  # Leave-one-group-out on `source`

        for fg_name in feature_sets:
            cols = fgs[fg_name]
            for m in models:
                res = evaluate_tabular_baseline(
                    eval_df,
                    target_col="gastric_cancer",
                    feature_cols=cols,
                    model_name=m,
                    feature_set_name=fg_name,
                    split_strategy=strategy,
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
                    "f1": round(res.overall_metrics["f1"], 4),
                    "brier": round(res.overall_metrics["brier"], 4),
                    "ece": round(res.overall_metrics["ece"], 4),
                    "fold_auroc_mean": round(res.overall_metrics.get("fold_auroc_mean", float("nan")), 4),
                    "fold_auroc_worst": round(res.overall_metrics.get("fold_auroc_worst", float("nan")), 4),
                    "top_features": res.top_features[:8],
                }
                summary_rows.append(row)
                print(
                    f"[{split_label:16s}] {fg_name:19s} | {m:6s} | n={row['n']:4d} | "
                    f"AUROC={row['auroc']:.3f} [{row['auroc_ci_low']:.3f},{row['auroc_ci_high']:.3f}] | "
                    f"AUPRC={row['auprc']:.3f} | ECE={row['ece']:.3f} | "
                    f"worst_fold={row['fold_auroc_worst']:.3f}"
                )

                if split_label == "loco" and m in ("rf", "hgb") and fg_name in ("genomic_all", "combined_no_geo"):
                    rep = evaluate_ood_predictions(
                        eval_df,
                        res.oof_targets,
                        res.oof_probs,
                        domain_col="macro_region",
                        strategy=f"loco | {fg_name} | {m}",
                        n_bootstrap=0,
                    )
                    loco_detail_blocks.append(format_ood_report(rep))

    summary_json = args.out_dir / "summary.json"
    summary_json.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")

    # Write clean Markdown report
    lines = [
        "# M1 Gastric Cancer vs Non-GC OOD Benchmark Report (`HP_ML`, n=1,362)",
        "",
        "| Split | Feature Set | Model | n | #Feat | AUROC [95% CI] | AUPRC | F1 | ECE | Worst Fold AUROC |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| `{r['split']}` | `{r['feature_set']}` | `{r['model']}` | {r['n']} | {r['n_features']} | "
            f"**{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['f1']:.3f} | {r['ece']:.3f} | {r['fold_auroc_worst']:.3f} |"
        )
    lines.extend(["", "## Per-Continent LOCO Breakdown", ""])
    lines.extend(loco_detail_blocks)

    report_md = args.out_dir / "REPORT.md"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[OK] Saved {summary_json} and {report_md}")


if __name__ == "__main__":
    main()
