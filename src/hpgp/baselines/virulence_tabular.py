"""Tabular baseline interface for H. pylori virulence typing & gastric cancer prediction.

Mirrors the published baseline paradigm (e.g., Narasimhan et al., BMC Gastroenterology 2026:
LR / Random Forest / XGBoost on virulence genes + sequence QC + host age/geography), while:
  1. Enforcing strict target-leakage column guards (e.g., auto-dropping cagA features when predicting cagA).
  2. Supporting built-in sklearn backends (logreg, rf, hgb) plus optional xgboost / lightgbm.
  3. Providing feature-group ablations (genomic_only vs host_geo_only vs combined) and
     leakage-free fold-wise imputation / scaling / encoding inside sklearn Pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hpgp.eval.ood_eval import compute_classification_metrics, make_splits

DEFAULT_VIRULENCE_FEATURES: tuple[str, ...] = (
    "cagA_status_num",
    "vacA_s1",
    "vacA_i1",
    "vacA_m1",
    "babA2",
    "sabA",
    "oipA_on",
    "dupA",
    "cagPAI_intact_frac",
    "epiya_d_count",
    "epiya_c_count",
)

DEFAULT_GENOME_QC_FEATURES: tuple[str, ...] = (
    "bases",
    "cds",
    "genes",
    "gc_content",
    "coverage",
    "busco_score",
)

DEFAULT_HOST_GEO_FEATURES: tuple[str, ...] = (
    "host_age",
    "host_sex",
    "macro_region",
)


@dataclass
class TabularBaselineResult:
    model_name: str
    feature_set: str
    split_strategy: str
    n_samples: int
    n_features: int
    overall_metrics: dict[str, float]
    per_fold_metrics: dict[str, dict[str, float]]
    oof_probs: np.ndarray
    oof_targets: np.ndarray
    top_features: list[tuple[str, float]]


def build_tabular_model(
    model_name: str,
    *,
    num_classes: int = 2,
    seed: int = 42,
    use_class_weight: bool = True,
):
    """Instantiate a tabular classifier backend; gracefully requires optional GBDT libs."""
    name = model_name.lower()
    cw = "balanced" if use_class_weight else None

    if name == "logreg":
        return LogisticRegression(max_iter=2000, class_weight=cw, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_leaf=2,
            class_weight=cw,
            n_jobs=-1,
            random_state=seed,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=300,
            max_depth=6,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=seed,
        )
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("xgboost is not installed. Install with `pip install '.[gbdt]'`.") from exc
        objective = "binary:logistic" if num_classes == 2 else "multi:softprob"
        return XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective=objective,
            eval_metric="logloss" if num_classes == 2 else "mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("lightgbm is not installed. Install with `pip install '.[gbdt]'`.") from exc
        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight=cw,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    raise ValueError(f"Unknown tabular model_name: {model_name!r}")


def prepare_feature_matrix(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    drop_cols: Iterable[str] = (),
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Select available non-empty feature columns and separate numeric vs categorical."""
    drop_set = set(drop_cols)
    usable = [c for c in feature_cols if c in df.columns and c not in drop_set and df[c].notna().any()]
    if not usable:
        raise ValueError(
            f"No usable non-null feature columns found from {list(feature_cols)} (dropped={sorted(drop_set)})."
        )
    X = df[usable].copy()
    num_cols = [c for c in usable if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in usable if c not in num_cols]
    return X, num_cols, cat_cols


def _build_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    estimator,
) -> Pipeline:
    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    pre = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("preprocess", pre), ("clf", estimator)])


def evaluate_tabular_baseline(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Sequence[str],
    *,
    model_name: str = "rf",
    feature_set_name: str = "custom",
    split_strategy: str = "loco",
    group_col: str | None = None,
    drop_cols: Iterable[str] = (),
    seed: int = 42,
    use_class_weight: bool = True,
    n_bootstrap: int = 300,
) -> TabularBaselineResult:
    """Train and evaluate a tabular baseline under leakage-free splits (supports OOD splits)."""
    valid_df = df[df[target_col].notna()].reset_index(drop=True)
    y_raw = valid_df[target_col]
    classes = np.sort(y_raw.unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y = y_raw.map(class_to_idx).to_numpy(dtype=int)
    num_classes = len(classes)

    # Guard against accidental target leakage
    auto_drop = set(drop_cols) | {target_col}
    if "caga" in target_col.lower():
        auto_drop.update({c for c in feature_cols if "caga" in c.lower()})

    X, num_cols, cat_cols = prepare_feature_matrix(valid_df, feature_cols, drop_cols=auto_drop)

    splits = make_splits(
        valid_df,
        y=y,
        strategy=split_strategy,
        group_col=group_col,
        seed=seed,
    )

    oof_probs = np.full((len(valid_df), num_classes), np.nan, dtype=float)
    per_fold: dict[str, dict[str, float]] = {}
    perm_importances: dict[str, list[float]] = {c: [] for c in X.columns}

    for fold_name, train_idx, test_idx in splits:
        if len(np.unique(y[train_idx])) < 2:
            continue
        est = build_tabular_model(
            model_name, num_classes=num_classes, seed=seed, use_class_weight=use_class_weight
        )
        pipe = _build_pipeline(num_cols, cat_cols, est)
        pipe.fit(X.iloc[train_idx], y[train_idx])

        raw_proba = pipe.predict_proba(X.iloc[test_idx])
        clf_classes = pipe.named_steps["clf"].classes_
        aligned_proba = np.zeros((len(test_idx), num_classes), dtype=float)
        for j, cls_idx in enumerate(clf_classes):
            aligned_proba[:, int(cls_idx)] = raw_proba[:, j]
        oof_probs[test_idx] = aligned_proba

        if len(np.unique(y[test_idx])) >= 2:
            per_fold[fold_name] = compute_classification_metrics(
                y[test_idx], aligned_proba, n_bootstrap=0
            )
            # Use permutation importance for compact panels; use fast native importances for wide panels (>50 features)
            if len(test_idx) >= 20 and X.shape[1] <= 50:
                pi = permutation_importance(
                    pipe,
                    X.iloc[test_idx],
                    y[test_idx],
                    scoring="roc_auc" if num_classes == 2 else "roc_auc_ovr_weighted",
                    n_repeats=3,
                    random_state=seed,
                )
                for col, val in zip(X.columns, pi.importances_mean):
                    perm_importances[col].append(float(val))
            else:
                clf = pipe.named_steps["clf"]
                feat_names = pipe.named_steps["preprocess"].get_feature_names_out()
                raw_imp = None
                if hasattr(clf, "feature_importances_"):
                    raw_imp = np.asarray(clf.feature_importances_, dtype=float)
                elif hasattr(clf, "coef_"):
                    raw_imp = np.mean(np.abs(np.asarray(clf.coef_, dtype=float)), axis=0)
                if raw_imp is not None and len(raw_imp) == len(feat_names):
                    for fn, val in zip(feat_names, raw_imp):
                        base = fn.split("__", 1)[-1]
                        perm_importances.setdefault(base, []).append(float(val))

    mask = ~np.isnan(oof_probs[:, 0])
    overall = compute_classification_metrics(y[mask], oof_probs[mask], n_bootstrap=n_bootstrap)
    if per_fold:
        aucs = [m["auroc"] for m in per_fold.values() if not np.isnan(m["auroc"])]
        if aucs:
            overall["fold_auroc_mean"] = float(np.mean(aucs))
            overall["fold_auroc_std"] = float(np.std(aucs))
            overall["fold_auroc_worst"] = float(np.min(aucs))

    top_features = sorted(
        ((c, float(np.mean(vals))) for c, vals in perm_importances.items() if vals),
        key=lambda kv: kv[1],
        reverse=True,
    )[:15]

    return TabularBaselineResult(
        model_name=model_name,
        feature_set=feature_set_name,
        split_strategy=split_strategy,
        n_samples=int(mask.sum()),
        n_features=X.shape[1],
        overall_metrics=overall,
        per_fold_metrics=per_fold,
        oof_probs=oof_probs,
        oof_targets=y,
        top_features=top_features,
    )


def run_feature_ablation(
    df: pd.DataFrame,
    target_col: str,
    *,
    model_name: str = "rf",
    split_strategy: str = "loco",
    virulence_cols: Sequence[str] = DEFAULT_VIRULENCE_FEATURES,
    qc_cols: Sequence[str] = DEFAULT_GENOME_QC_FEATURES,
    host_geo_cols: Sequence[str] = DEFAULT_HOST_GEO_FEATURES,
    seed: int = 42,
    n_bootstrap: int = 200,
) -> list[TabularBaselineResult]:
    """Compare genomic-only, host/geo-only, and combined tabular baselines."""
    feature_groups = {
        "genomic_only": list(virulence_cols) + list(qc_cols),
        "host_geo_only": list(host_geo_cols),
        "combined": list(virulence_cols) + list(qc_cols) + list(host_geo_cols),
    }
    results: list[TabularBaselineResult] = []
    for name, cols in feature_groups.items():
        # Skip feature groups with zero populated columns (e.g., missing host covariates)
        usable = [c for c in cols if c in df.columns and c != target_col and df[c].notna().any()]
        if "caga" in target_col.lower():
            usable = [c for c in usable if "caga" not in c.lower()]
        if not usable:
            continue
        results.append(
            evaluate_tabular_baseline(
                df,
                target_col=target_col,
                feature_cols=usable,
                model_name=model_name,
                feature_set_name=name,
                split_strategy=split_strategy,
                seed=seed,
                n_bootstrap=n_bootstrap,
            )
        )
    return results
