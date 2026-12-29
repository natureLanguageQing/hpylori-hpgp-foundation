#!/usr/bin/env python3
"""M2: Diagnose cross-continent OOD collapse and benchmark deconfounding baselines.

Runs on GitHub Actions (no local compute needed). Strictly leakage-free: all feature
statistics, residualization, invariance filtering, and GRL neural models are fit ONLY
on the training continents inside each Leave-One-Continent-Out (LOCO) fold.

Strategies benchmarked on HP_ML (n=1,362, 530 genomic features):
  1. standard_gbdt      : Standard Pipeline (logreg / rf / hgb / xgboost / lightgbm)
  2. rank_gauss_norm    : Quantile/Rank normalization (removes scale/distribution shifts)
  3. invariance_pruned  : Prunes features with high between-continent variance (F-stat)
                          and retains features with consistent within-continent GC signal
  4. group_dro_weighted : Upweights minority-continent errors via continent-balanced sample weights
  5. domain_adv_mlp     : PyTorch MLP with Gradient Reversal Layer (GRL) to erase continent
                          information while predicting gastric cancer
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hpgp.baselines.virulence_tabular import build_tabular_model  # noqa: E402
from hpgp.eval.ood_eval import (  # noqa: E402
    compute_classification_metrics,
    evaluate_ood_predictions,
    format_ood_report,
    make_splits,
)


def diagnose_continent_shortcuts(df: pd.DataFrame, genomic_cols: list[str]) -> pd.DataFrame:
    """Quantify each genomic feature's continent-confounding F-stat vs within-continent GC signal."""
    rows = []
    regions = df["macro_region"].unique()
    y = df["gastric_cancer"].to_numpy()

    for col in genomic_cols:
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(x)
        if valid.sum() < 50 or np.nanstd(x[valid]) < 1e-12:
            continue
        # Between-continent ANOVA F-statistic (measures geographic/lineage shortcut strength)
        groups = [x[valid & (df["macro_region"].to_numpy() == r)] for r in regions]
        groups = [g for g in groups if len(g) >= 5]
        if len(groups) < 2:
            continue
        f_geo, p_geo = stats.f_oneway(*groups)

        # Overall GC t-stat vs mean within-continent GC effect (sign consistency)
        x_gc = x[valid & (y == 1)]
        x_ng = x[valid & (y == 0)]
        t_all, _ = stats.ttest_ind(x_gc, x_ng, equal_var=False)

        within_effects = []
        for r in regions:
            m = valid & (df["macro_region"].to_numpy() == r)
            g1 = x[m & (y == 1)]
            g0 = x[m & (y == 0)]
            if len(g1) >= 3 and len(g0) >= 3:
                sd = np.sqrt(0.5 * (np.var(g1) + np.var(g0))) + 1e-12
                within_effects.append(float((np.mean(g1) - np.mean(g0)) / sd))
        if not within_effects:
            continue
        mean_within_d = float(np.mean(within_effects))
        sign_agreement = float(abs(np.mean(np.sign(within_effects))))
        rows.append(
            {
                "feature": col,
                "geo_anova_f": float(f_geo) if np.isfinite(f_geo) else 0.0,
                "overall_gc_abs_t": float(abs(t_all)) if np.isfinite(t_all) else 0.0,
                "within_continent_mean_d": mean_within_d,
                "within_continent_abs_d": abs(mean_within_d),
                "continent_sign_agreement": sign_agreement,
                "shortcut_ratio": float((f_geo if np.isfinite(f_geo) else 0.0) / (abs(mean_within_d) + 0.05)),
            }
        )
    return pd.DataFrame(rows).sort_values("geo_anova_f", ascending=False).reset_index(drop=True)


def select_invariant_features_train_only(
    X_train: np.ndarray,
    y_train: np.ndarray,
    regions_train: np.ndarray,
    *,
    top_k: int = 80,
    max_geo_f_quantile: float = 0.5,
) -> np.ndarray:
    """Select features with low between-continent F-stat and high within-continent GC effect."""
    uniq_r = np.unique(regions_train)
    n_feat = X_train.shape[1]
    geo_f = np.full(n_feat, np.inf, dtype=float)
    gc_score = np.zeros(n_feat, dtype=float)

    for j in range(n_feat):
        col = X_train[:, j]
        if np.std(col) < 1e-12:
            continue
        groups = [col[regions_train == r] for r in uniq_r if (regions_train == r).sum() >= 5]
        if len(groups) >= 2:
            f_val, _ = stats.f_oneway(*groups)
            geo_f[j] = float(f_val) if np.isfinite(f_val) else np.inf
        ds = []
        for r in uniq_r:
            m = regions_train == r
            g1 = col[m & (y_train == 1)]
            g0 = col[m & (y_train == 0)]
            if len(g1) >= 3 and len(g0) >= 3:
                sd = np.sqrt(0.5 * (np.var(g1) + np.var(g0))) + 1e-12
                ds.append((np.mean(g1) - np.mean(g0)) / sd)
        if ds:
            # Reward consistent direction across training continents
            gc_score[j] = abs(float(np.mean(ds))) * float(abs(np.mean(np.sign(ds))))

    finite_f = geo_f[np.isfinite(geo_f)]
    if len(finite_f) == 0:
        return np.arange(min(top_k, n_feat))
    f_thresh = float(np.quantile(finite_f, max_geo_f_quantile))
    candidates = np.where(geo_f <= f_thresh)[0]
    if len(candidates) < 10:
        candidates = np.arange(n_feat)
    order = candidates[np.argsort(gc_score[candidates])[::-1]]
    return order[: min(top_k, len(order))]


def train_domain_adv_mlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    dom_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    seed: int = 42,
    epochs: int = 45,
    lambda_adv: float = 0.5,
) -> np.ndarray:
    """Compact PyTorch Domain-Adversarial Neural Network (DANN / GRL) for tabular genomic features."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    class _GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lambd):
            ctx.lambd = lambd
            return x.view_as(x)

        @staticmethod
        def backward(ctx, grad_output):
            return -ctx.lambd * grad_output, None

    uniq_d, dom_idx = np.unique(dom_tr, return_inverse=True)
    n_domains = len(uniq_d)

    class DANN(nn.Module):
        def __init__(self, in_dim: int, hidden: int = 96, n_dom: int = 3):
            super().__init__()
            self.enc = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(hidden, hidden // 2),
                nn.LayerNorm(hidden // 2),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            self.cls_head = nn.Linear(hidden // 2, 2)
            self.dom_head = nn.Sequential(
                nn.Linear(hidden // 2, hidden // 2),
                nn.ReLU(),
                nn.Linear(hidden // 2, n_dom),
            )

        def forward(self, x, lambd: float = 0.0):
            h = self.enc(x)
            y_logits = self.cls_head(h)
            d_logits = self.dom_head(_GradReverse.apply(h, lambd))
            return y_logits, d_logits

    model = DANN(X_tr.shape[1], hidden=96, n_dom=n_domains)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)

    pos_rate = float(np.mean(y_tr))
    cls_w = torch.tensor([1.0 / max(1.0 - pos_rate, 1e-3), 1.0 / max(pos_rate, 1e-3)], dtype=torch.float32)
    cls_w = cls_w / cls_w.mean()
    ce_cls = nn.CrossEntropyLoss(weight=cls_w)
    ce_dom = nn.CrossEntropyLoss()

    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    dt = torch.tensor(dom_idx, dtype=torch.long)
    Xtest = torch.tensor(X_te, dtype=torch.float32)

    bs = 64
    n = len(Xt)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        p = ep / max(epochs - 1, 1)
        lambd = lambda_adv * float(2.0 / (1.0 + np.exp(-5.0 * p)) - 1.0)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            y_log, d_log = model(Xt[idx], lambd=lambd)
            loss = ce_cls(y_log, yt[idx]) + ce_dom(d_log, dt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits, _ = model(Xtest, lambd=0.0)
        probs = torch.softmax(logits, dim=-1).numpy()
    return probs


def run_loco_strategy(
    df: pd.DataFrame,
    feature_cols: list[str],
    strategy_name: str,
    model_name: str,
    *,
    seed: int = 42,
    n_bootstrap: int = 300,
) -> tuple[dict, str]:
    y = df["gastric_cancer"].to_numpy(dtype=int)
    regions = df["macro_region"].astype(str).to_numpy()
    X_raw = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)

    oof = np.full((len(df), 2), np.nan, dtype=float)
    for _, tr, te in splits:
        imp = SimpleImputer(strategy="median")
        X_tr = imp.fit_transform(X_raw[tr])
        X_te = imp.transform(X_raw[te])

        if strategy_name == "rank_gauss_norm":
            qt = QuantileTransformer(
                n_quantiles=min(200, len(tr)), output_distribution="normal", random_state=seed
            )
            X_tr = qt.fit_transform(X_tr)
            X_te = qt.transform(X_te)
        else:
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_tr)
            X_te = sc.transform(X_te)

        if strategy_name == "invariance_pruned":
            keep = select_invariant_features_train_only(
                X_tr, y[tr], regions[tr], top_k=80, max_geo_f_quantile=0.5
            )
            X_tr = X_tr[:, keep]
            X_te = X_te[:, keep]

        if strategy_name == "domain_adv_mlp":
            oof[te] = train_domain_adv_mlp_fold(X_tr, y[tr], regions[tr], X_te, seed=seed)
        else:
            est = build_tabular_model(model_name, num_classes=2, seed=seed, use_class_weight=True)
            fit_kwargs = {}
            if strategy_name == "group_dro_weighted":
                # Inverse-frequency continent weighting so minority continents matter equally
                r_counts = pd.Series(regions[tr]).value_counts().to_dict()
                sw = np.array([1.0 / r_counts[r] for r in regions[tr]], dtype=float)
                sw = sw / sw.mean()
                fit_kwargs["sample_weight"] = sw
            est.fit(X_tr, y[tr], **fit_kwargs)
            oof[te] = est.predict_proba(X_te)

    rep = evaluate_ood_predictions(
        df, y, oof, domain_col="macro_region", strategy=f"{strategy_name} | {model_name}", n_bootstrap=n_bootstrap
    )
    row = {
        "strategy": strategy_name,
        "model": model_name,
        "n": int(rep.overall["n"]),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="M2 shortcut diagnosis & deconfounding LOCO benchmark.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--feature-groups", type=Path, default=REPO_ROOT / "data/interim/hpml_feature_groups.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m2_deconfound")
    parser.add_argument("--n-bootstrap", type=int, default=300)
    args = parser.parse_args()

    df = pd.read_csv(args.cohort, sep="\t")
    fgs = json.loads(args.feature_groups.read_text(encoding="utf-8"))
    genomic_cols = fgs["genomic_all"]

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Shortcut diagnosis
    diag = diagnose_continent_shortcuts(df, genomic_cols)
    diag.to_csv(args.out_dir / "continent_shortcut_diagnosis.csv", index=False)

    # 2. Deconfounding LOCO benchmark (genomic_all only — testing true bacterial signal)
    gbdt_models = ["logreg", "rf", "hgb"]
    for opt in ("xgboost", "lightgbm"):
        if importlib.util.find_spec(opt):
            gbdt_models.append(opt)

    experiments: list[tuple[str, str]] = []
    for m in gbdt_models:
        experiments.append(("standard", m))
    for strat in ("rank_gauss_norm", "invariance_pruned", "group_dro_weighted"):
        for m in ["logreg", "hgb"] + ([m for m in ("xgboost",) if m in gbdt_models]):
            experiments.append((strat, m))
    if importlib.util.find_spec("torch"):
        experiments.append(("domain_adv_mlp", "dann_grl"))

    results = []
    detail_blocks = []
    for strat, m in experiments:
        row, md = run_loco_strategy(
            df, genomic_cols, strat, m, n_bootstrap=args.n_bootstrap
        )
        results.append(row)
        if strat in ("invariance_pruned", "domain_adv_mlp") or (strat == "standard" and m == "hgb"):
            detail_blocks.append(md)
        print(
            f"[LOCO] {strat:18s} | {m:8s} | AUROC={row['auroc']:.3f} "
            f"[{row['auroc_ci_low']:.3f},{row['auroc_ci_high']:.3f}] | "
            f"macro={row['macro_domain_auroc']:.3f} | worst={row['worst_domain']} ({row['worst_domain_auroc']:.3f})"
        )

    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Build Markdown report
    top_shortcuts = diag.head(12)
    top_invariant = diag[diag["geo_anova_f"] <= diag["geo_anova_f"].median()].sort_values(
        "within_continent_abs_d", ascending=False
    ).head(10)

    lines = [
        "# M2 Shortcut Diagnosis & Deconfounding LOCO Benchmark (`HP_ML` Genomic-Only, n=1,362)",
        "",
        "## 1. Deconfounding & Domain-Generalization Strategies (Leave-One-Continent-Out)",
        "",
        "| Strategy | Model | AUROC [95% CI] | AUPRC | ECE | Macro Domain AUROC | Worst Domain |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['strategy']}` | `{r['model']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend(["", "## 2. Top 12 Geographic/Lineage Shortcut Features (Highest Between-Continent ANOVA F)", ""])
    lines.append("| Feature | Continent ANOVA F | Overall GC |t| | Within-Continent Mean d | Sign Agreement |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, r in top_shortcuts.iterrows():
        lines.append(
            f"| `{r['feature']}` | {r['geo_anova_f']:.1f} | {r['overall_gc_abs_t']:.2f} | "
            f"{r['within_continent_mean_d']:+.3f} | {r['continent_sign_agreement']:.2f} |"
        )

    lines.extend(["", "## 3. Top 10 Low-Confounding Features (Below-Median Continent F, Highest Within-Continent |d|)", ""])
    lines.append("| Feature | Continent ANOVA F | Within-Continent Mean d | Sign Agreement |")
    lines.append("|---|---:|---:|---:|")
    for _, r in top_invariant.iterrows():
        lines.append(
            f"| `{r['feature']}` | {r['geo_anova_f']:.1f} | "
            f"{r['within_continent_mean_d']:+.3f} | {r['continent_sign_agreement']:.2f} |"
        )

    lines.extend(["", "## 4. Per-Continent Breakdown (Selected Models)", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path}")


if __name__ == "__main__":
    main()
