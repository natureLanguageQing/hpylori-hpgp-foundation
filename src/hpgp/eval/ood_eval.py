"""Leakage-free splitting and cross-continent / cross-subpopulation OOD evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold


@dataclass
class OODReport:
    strategy: str
    overall: dict[str, float]
    per_domain: dict[str, dict[str, float]]
    macro_auroc: float
    worst_domain_auroc: float
    worst_domain: str


def make_splits(
    df: pd.DataFrame,
    y: np.ndarray,
    *,
    strategy: str = "loco",
    group_col: str | None = None,
    n_splits: int = 5,
    min_test_samples: int = 10,
    seed: int = 42,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Create leakage-free (fold_name, train_idx, test_idx) splits.

    Strategies:
      - 'stratified': standard StratifiedKFold (in-domain reference only; optimistic!)
      - 'loco': Leave-One-Continent/Macro-Region-Out using `macro_region` column
      - 'leave_subpop_out': Leave-One-Superpopulation-Out using `superpopulation` / `fs_subpopulation`
      - 'group_kfold': GroupKFold using `group_col` (e.g., phylogenetic cluster or study ID)
    """
    n = len(df)
    idx_all = np.arange(n)
    strat = strategy.lower()

    if strat == "stratified":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(f"fold_{i}", tr, te) for i, (tr, te) in enumerate(skf.split(idx_all, y))]

    if strat == "loco":
        col = group_col or "macro_region"
        if col not in df.columns:
            raise ValueError(f"LOCO split requires column {col!r} in dataframe.")
        groups = df[col].fillna("Unknown").astype(str).to_numpy()
        splits = []
        for g in sorted(np.unique(groups)):
            if g == "Unknown":
                continue
            te = idx_all[groups == g]
            tr = idx_all[groups != g]
            if len(te) < min_test_samples or len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            splits.append((f"leave_{g}", tr, te))
        if not splits:
            raise ValueError(f"No valid LOCO splits with >= {min_test_samples} samples and >=2 classes.")
        return splits

    if strat == "leave_subpop_out":
        col = group_col or ("superpopulation" if "superpopulation" in df.columns else "fs_subpopulation")
        if col not in df.columns:
            raise ValueError(f"leave_subpop_out requires column {col!r} in dataframe.")
        groups = df[col].fillna("Unknown").astype(str).to_numpy()
        splits = []
        for g in sorted(np.unique(groups)):
            if g == "Unknown":
                continue
            te = idx_all[groups == g]
            tr = idx_all[groups != g]
            if len(te) < min_test_samples or len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            splits.append((f"leave_{g}", tr, te))
        if not splits:
            raise ValueError(
                f"No valid leave_subpop_out splits on {col!r} with >= {min_test_samples} samples and >=2 classes."
            )
        return splits

    if strat == "group_kfold":
        col = group_col or "cluster_id"
        if col not in df.columns:
            raise ValueError(f"group_kfold requires column {col!r} in dataframe.")
        groups = df[col].fillna("Unknown").astype(str).to_numpy()
        n_groups = len(np.unique(groups))
        gkf = GroupKFold(n_splits=min(n_splits, n_groups))
        return [(f"group_fold_{i}", tr, te) for i, (tr, te) in enumerate(gkf.split(idx_all, y, groups))]

    raise ValueError(f"Unknown split strategy: {strategy!r}")


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute binary ECE (Expected Calibration Error)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if not np.any(mask):
            continue
        ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    n_bootstrap: int = 500,
    ece_bins: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, F1, Brier, ECE, and optional bootstrap 95% CIs."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    if y_proba.ndim == 1:
        y_proba = np.column_stack([1.0 - y_proba, y_proba])
    num_classes = y_proba.shape[1]
    y_pred = y_proba.argmax(axis=1)

    metrics: dict[str, float] = {"n": float(len(y_true))}
    if len(np.unique(y_true)) < 2:
        metrics["auroc"] = float("nan")
        metrics["auprc"] = float("nan")
        metrics["f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        return metrics

    if num_classes == 2:
        p1 = np.clip(y_proba[:, 1], 1e-7, 1.0 - 1e-7)
        metrics["auroc"] = float(roc_auc_score(y_true, p1))
        metrics["auprc"] = float(average_precision_score(y_true, p1))
        metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
        metrics["brier"] = float(brier_score_loss(y_true, p1))
        metrics["ece"] = expected_calibration_error(y_true, p1, n_bins=ece_bins)
        metrics["pos_rate"] = float(y_true.mean())

        if n_bootstrap > 0:
            rng = np.random.default_rng(seed)
            boot_auroc = []
            boot_auprc = []
            n = len(y_true)
            for _ in range(n_bootstrap):
                s = rng.integers(0, n, size=n)
                if len(np.unique(y_true[s])) < 2:
                    continue
                boot_auroc.append(roc_auc_score(y_true[s], p1[s]))
                boot_auprc.append(average_precision_score(y_true[s], p1[s]))
            if boot_auroc:
                metrics["auroc_ci_low"] = float(np.percentile(boot_auroc, 2.5))
                metrics["auroc_ci_high"] = float(np.percentile(boot_auroc, 97.5))
            if boot_auprc:
                metrics["auprc_ci_low"] = float(np.percentile(boot_auprc, 2.5))
                metrics["auprc_ci_high"] = float(np.percentile(boot_auprc, 97.5))
    else:
        present = np.unique(y_true)
        if len(present) == num_classes:
            metrics["auroc"] = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
            )
            metrics["auroc_weighted"] = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
            )
        else:
            metrics["auroc"] = float("nan")
        metrics["f1"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    return metrics


def evaluate_ood_predictions(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    domain_col: str = "macro_region",
    strategy: str = "loco",
    n_bootstrap: int = 300,
    ece_bins: int = 10,
) -> OODReport:
    """Summarize overall and per-domain OOD performance plus worst-domain AUROC."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=float)
    valid = ~np.isnan(y_proba).any(axis=-1) if y_proba.ndim == 2 else ~np.isnan(y_proba)
    overall = compute_classification_metrics(
        y_true[valid], y_proba[valid], n_bootstrap=n_bootstrap, ece_bins=ece_bins
    )

    domains = df[domain_col].fillna("Unknown").astype(str).to_numpy()
    per_domain: dict[str, dict[str, float]] = {}
    for d in sorted(np.unique(domains)):
        mask = valid & (domains == d)
        if mask.sum() < 5:
            continue
        per_domain[d] = compute_classification_metrics(
            y_true[mask], y_proba[mask], n_bootstrap=0, ece_bins=ece_bins
        )

    valid_aurocs = {d: m["auroc"] for d, m in per_domain.items() if not np.isnan(m.get("auroc", np.nan))}
    if valid_aurocs:
        worst_domain = min(valid_aurocs, key=valid_aurocs.get)  # type: ignore[arg-type]
        worst_auroc = float(valid_aurocs[worst_domain])
        macro_auroc = float(np.mean(list(valid_aurocs.values())))
    else:
        worst_domain = "N/A"
        worst_auroc = float("nan")
        macro_auroc = float("nan")

    return OODReport(
        strategy=strategy,
        overall=overall,
        per_domain=per_domain,
        macro_auroc=macro_auroc,
        worst_domain_auroc=worst_auroc,
        worst_domain=worst_domain,
    )


def format_ood_report(report: OODReport) -> str:
    """Render a compact Markdown summary table for OOD evaluation results."""
    lines = [
        f"### OOD Evaluation ({report.strategy})",
        f"- Overall n={int(report.overall.get('n', 0))}, "
        f"AUROC={report.overall.get('auroc', float('nan')):.3f}, "
        f"AUPRC={report.overall.get('auprc', float('nan')):.3f}, "
        f"ECE={report.overall.get('ece', float('nan')):.3f}",
        f"- Macro domain AUROC={report.macro_auroc:.3f} | "
        f"Worst domain: `{report.worst_domain}` ({report.worst_domain_auroc:.3f})",
        "",
        "| Domain | n | AUROC | AUPRC | F1 | ECE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for d, m in report.per_domain.items():
        lines.append(
            f"| {d} | {int(m.get('n', 0))} | "
            f"{m.get('auroc', float('nan')):.3f} | "
            f"{m.get('auprc', float('nan')):.3f} | "
            f"{m.get('f1', float('nan')):.3f} | "
            f"{m.get('ece', float('nan')):.3f} |"
        )
    return "\n".join(lines)
