#!/usr/bin/env python3
"""M5: Leakage-free sparse-locus ProkBERT + 8-oxoG MutSpec + Age/Sex fusion & Attention-Gated Locus Net.

Reuses the M4b per-locus ProkBERT-mini embeddings (n=553 NCBI genomes, 16 loci) directly from
GitHub Actions artifacts so execution takes <2 minutes on ubuntu-latest CPU.

Evaluates strictly under Leave-One-Continent-Out (LOCO) with zero test-continent leakage:
  1. `nested_topk_fm_only`         : Inner-LOCO selection of top-K loci (K=2, 3) on train continents only
  2. `nested_topk_fm_mutspec`      : Inner-LOCO top-K loci + 15-dim 8-oxoG mutational spectrum (pure bacterial)
  3. `nested_topk_fm_mutspec_demo` : Inner-LOCO top-K loci + MutSpec + Age/Sex
  4. `hopq_axis_fm_mutspec`        : Mechanistic HopQ-CEACAM (`hopQII`+`hopQI`) + 8-oxoG MutSpec (pure bacterial)
  5. `hopq_axis_fm_mutspec_demo`   : Mechanistic HopQ-CEACAM + 8-oxoG MutSpec + Age/Sex
  6. `attention_locus_fusion`      : End-to-end PyTorch Attention-Pooled 16-Locus + MutSpec + Age/Sex net
                                     (learns interpretable per-locus attention weights without hard selection)
Generates two 300 DPI video finale figures under outputs/m5_sparse_fusion/figures/.
"""

from __future__ import annotations

import argparse
import importlib.util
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
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hpgp.baselines.virulence_tabular import build_tabular_model  # noqa: E402
from hpgp.eval.ood_eval import evaluate_ood_predictions, format_ood_report, make_splits  # noqa: E402
from m4a_locus_dna_fm import add_mutspec_features  # noqa: E402


def load_m4b_embeddings(npz_path: Path, cohort_df: pd.DataFrame):
    data = np.load(npz_path, allow_pickle=True)
    gids = [str(x) for x in data["genome_ids"].tolist()]
    locus_names = [str(x) for x in data["locus_names"].tolist()]
    locus_present = data["locus_present"].astype(np.float32)

    df_idx = cohort_df.set_index("Genome_ID")
    aligned_df = df_idx.loc[gids].reset_index()

    per_locus = {}
    for lname in locus_names:
        key = f"emb_{lname}"
        if key in data:
            per_locus[lname] = data[key].astype(np.float32)
    return aligned_df, locus_names, per_locus, locus_present


def inner_loco_rank_loci(
    per_locus: dict[str, np.ndarray],
    locus_names: list[str],
    locus_present: np.ndarray,
    tr_idx: np.ndarray,
    y: np.ndarray,
    regions: np.ndarray,
    *,
    n_pca: int = 6,
    seed: int = 42,
) -> list[tuple[str, float]]:
    """Rank loci strictly inside the training continents via inner Leave-One-Continent-Out."""
    tr_regions = regions[tr_idx]
    uniq_r = sorted(np.unique(tr_regions))
    scores = []

    for li, lname in enumerate(locus_names):
        if lname not in per_locus:
            continue
        mat = per_locus[lname]
        pres = locus_present[:, li]
        fold_aucs = []
        for val_r in uniq_r:
            in_tr = tr_idx[tr_regions != val_r]
            in_va = tr_idx[tr_regions == val_r]
            if len(np.unique(y[in_tr])) < 2 or len(np.unique(y[in_va])) < 2:
                continue
            sc = StandardScaler()
            x_tr = sc.fit_transform(mat[in_tr])
            x_va = sc.transform(mat[in_va])
            k = min(n_pca, x_tr.shape[0] - 1, x_tr.shape[1])
            pca = PCA(n_components=k, random_state=seed)
            z_tr = np.hstack([pca.fit_transform(x_tr), pres[in_tr, None]])
            z_va = np.hstack([pca.transform(x_va), pres[in_va, None]])
            clf = LogisticRegression(max_iter=800, C=0.5, class_weight="balanced", random_state=seed)
            clf.fit(z_tr, y[in_tr])
            p = clf.predict_proba(z_va)[:, 1]
            fold_aucs.append(float(roc_auc_score(y[in_va], p)))
        mean_auc = float(np.mean(fold_aucs)) if fold_aucs else 0.5
        scores.append((lname, mean_auc))

    scores.sort(key=lambda kv: kv[1], reverse=True)
    return scores


def eval_selected_loci_loco(
    df: pd.DataFrame,
    per_locus: dict[str, np.ndarray],
    locus_names: list[str],
    locus_present: np.ndarray,
    extra_cols: list[str],
    *,
    fixed_loci: list[str] | None = None,
    nested_top_k: int | None = None,
    model_name: str = "logreg",
    pca_per_locus: int = 6,
    n_bootstrap: int = 300,
    seed: int = 42,
) -> tuple[dict, list[list[str]], str]:
    y = df["gastric_cancer"].to_numpy(dtype=int)
    regions = df["macro_region"].astype(str).to_numpy()
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)
    locus_to_idx = {l: i for i, l in enumerate(locus_names)}

    if extra_cols:
        ex_df = df[extra_cols].copy()
        for c in ex_df.columns:
            if not pd.api.types.is_numeric_dtype(ex_df[c]):
                ex_df[c] = (ex_df[c].astype(str).str.lower() == "male").astype(float)
        X_extra = ex_df.to_numpy(dtype=float)
    else:
        X_extra = None

    oof = np.full((len(df), 2), np.nan, dtype=float)
    chosen_per_fold: list[list[str]] = []

    for _, tr, te in splits:
        if fixed_loci is not None:
            sel = [l for l in fixed_loci if l in per_locus]
        elif nested_top_k is not None:
            ranked = inner_loco_rank_loci(per_locus, locus_names, locus_present, tr, y, regions, seed=seed)
            sel = [l for l, _ in ranked[:nested_top_k]]
        else:
            sel = list(per_locus.keys())
        chosen_per_fold.append(sel)

        tr_blocks, te_blocks = [], []
        for lname in sel:
            mat = per_locus[lname]
            li = locus_to_idx[lname]
            sc = StandardScaler()
            m_tr = sc.fit_transform(mat[tr])
            m_te = sc.transform(mat[te])
            k = min(pca_per_locus, m_tr.shape[0] - 1, m_tr.shape[1])
            pca = PCA(n_components=k, random_state=seed)
            tr_blocks.append(pca.fit_transform(m_tr))
            te_blocks.append(pca.transform(m_te))
            tr_blocks.append(locus_present[tr, li : li + 1])
            te_blocks.append(locus_present[te, li : li + 1])

        if X_extra is not None:
            imp = SimpleImputer(strategy="median")
            sc_e = StandardScaler()
            tr_blocks.append(sc_e.fit_transform(imp.fit_transform(X_extra[tr])))
            te_blocks.append(sc_e.transform(imp.transform(X_extra[te])))

        X_tr = np.hstack(tr_blocks)
        X_te = np.hstack(te_blocks)
        if model_name == "logreg_l2":
            clf = LogisticRegression(max_iter=2000, C=0.25, class_weight="balanced", random_state=seed)
        else:
            clf = build_tabular_model(model_name, num_classes=2, seed=seed, use_class_weight=True)
        clf.fit(X_tr, y[tr])
        oof[te] = clf.predict_proba(X_te)

    rep = evaluate_ood_predictions(
        df, y, oof, domain_col="macro_region", strategy=f"loco | {model_name}", n_bootstrap=n_bootstrap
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
    return row, chosen_per_fold, format_ood_report(rep)


class AttentionLocusFusionNet(nn.Module):
    """Learns sparse attention weights over L loci + fuses with MutSpec and Host Age/Sex."""

    def __init__(self, n_loci: int, locus_dim: int, tab_dim: int, hidden: int = 32, dropout: float = 0.3):
        super().__init__()
        self.locus_proj = nn.Sequential(
            nn.LayerNorm(locus_dim),
            nn.Linear(locus_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Per-locus gated attention scorer (Ilse et al. MIL-attention style)
        self.attn_v = nn.Linear(hidden, hidden // 2)
        self.attn_u = nn.Linear(hidden, hidden // 2)
        self.attn_w = nn.Linear(hidden // 2, 1)
        self.locus_bias = nn.Parameter(torch.zeros(n_loci))

        self.tab_proj = nn.Sequential(
            nn.LayerNorm(tab_dim),
            nn.Linear(tab_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 2),
        )

    def forward(self, locus_x: torch.Tensor, locus_mask: torch.Tensor, tab_x: torch.Tensor):
        # locus_x: (B, L, D), locus_mask: (B, L)
        h = self.locus_proj(locus_x)  # (B, L, H)
        a_scores = self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))).squeeze(-1)
        a_scores = a_scores + self.locus_bias.unsqueeze(0)
        a_scores = a_scores.masked_fill(locus_mask <= 0.0, -1e4)
        attn = torch.softmax(a_scores, dim=-1)  # (B, L)
        pooled = torch.sum(h * attn.unsqueeze(-1), dim=1)  # (B, H)
        t_h = self.tab_proj(tab_x)
        logits = self.head(torch.cat([pooled, t_h], dim=-1))
        return logits, attn


def eval_attention_locus_fusion_loco(
    df: pd.DataFrame,
    per_locus: dict[str, np.ndarray],
    locus_names: list[str],
    locus_present: np.ndarray,
    tab_cols: list[str],
    *,
    pca_dim: int = 8,
    epochs: int = 55,
    seed: int = 42,
    n_bootstrap: int = 300,
) -> tuple[dict, dict[str, float], str]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    y = df["gastric_cancer"].to_numpy(dtype=int)
    splits = make_splits(df, y=y, strategy="loco", group_col="macro_region", seed=seed)

    tab_df = df[tab_cols].copy()
    for c in tab_df.columns:
        if not pd.api.types.is_numeric_dtype(tab_df[c]):
            tab_df[c] = (tab_df[c].astype(str).str.lower() == "male").astype(float)
    X_tab = tab_df.to_numpy(dtype=float)

    active = [l for l in locus_names if l in per_locus]
    l_idx = [locus_names.index(l) for l in active]
    oof = np.full((len(df), 2), np.nan, dtype=float)
    attn_folds = []

    for _, tr, te in splits:
        n_l = len(active)
        tr_tensor = np.zeros((len(tr), n_l, pca_dim), dtype=np.float32)
        te_tensor = np.zeros((len(te), n_l, pca_dim), dtype=np.float32)
        for j, lname in enumerate(active):
            mat = per_locus[lname]
            sc = StandardScaler()
            m_tr = sc.fit_transform(mat[tr])
            m_te = sc.transform(mat[te])
            pca = PCA(n_components=min(pca_dim, m_tr.shape[0] - 1, m_tr.shape[1]), random_state=seed)
            z_tr, z_te = pca.fit_transform(m_tr), pca.transform(m_te)
            tr_tensor[:, j, : z_tr.shape[1]] = z_tr
            te_tensor[:, j, : z_te.shape[1]] = z_te

        imp = SimpleImputer(strategy="median")
        sc_t = StandardScaler()
        t_tr = sc_t.fit_transform(imp.fit_transform(X_tab[tr])).astype(np.float32)
        t_te = sc_t.transform(imp.transform(X_tab[te])).astype(np.float32)

        m_tr_mask = locus_present[tr][:, l_idx]
        m_te_mask = locus_present[te][:, l_idx]

        model = AttentionLocusFusionNet(n_loci=n_l, locus_dim=pca_dim, tab_dim=t_tr.shape[1], hidden=32, dropout=0.35)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-2)
        pos_rate = float(np.mean(y[tr]))
        w = torch.tensor([1.0 / max(1.0 - pos_rate, 1e-3), 1.0 / max(pos_rate, 1e-3)], dtype=torch.float32)
        w = w / w.mean()
        loss_fn = nn.CrossEntropyLoss(weight=w)

        tlx = torch.tensor(tr_tensor)
        tlm = torch.tensor(m_tr_mask)
        ttx = torch.tensor(t_tr)
        ty = torch.tensor(y[tr], dtype=torch.long)

        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(ty))
            for i in range(0, len(ty), 32):
                idx = perm[i : i + 32]
                logits, attn = model(tlx[idx], tlm[idx], ttx[idx])
                # Mild entropy regularization encourages sparse focus on informative loci
                entropy = -(attn * torch.log(attn.clamp(min=1e-7))).sum(dim=-1).mean()
                loss = loss_fn(logits, ty[idx]) + 0.03 * entropy
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            logits, attn = model(torch.tensor(te_tensor), torch.tensor(m_te_mask), torch.tensor(t_te))
            oof[te] = torch.softmax(logits, dim=-1).numpy()
            attn_folds.append(attn.mean(dim=0).numpy())

    rep = evaluate_ood_predictions(
        df, y, oof, domain_col="macro_region", strategy="loco | AttentionLocusFusionNet (16 loci + MutSpec + Age/Sex)", n_bootstrap=n_bootstrap
    )
    mean_attn = np.mean(np.vstack(attn_folds), axis=0)
    attn_map = {lname: round(float(val), 4) for lname, val in zip(active, mean_attn)}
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
    return row, attn_map, format_ood_report(rep)


def make_m5_figures(fig_dir: Path, results: list[dict], attn_map: dict[str, float], ranking_csv: Path | None) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 4: Full 5-Stage Video Finale Progression (n=553 NCBI genomes, strict LOCO)
    best = {}
    for r in results:
        k = r["experiment"]
        if k not in best or r["auroc"] > best[k]["auroc"]:
            best[k] = r

    stages = [
        ("530-dim\nEngineered\n(M4b ref)", 0.468, 0.417, 0.520, 0.250, "#9ca3af"),
        ("16-Locus\nBlind Concat\n(M4b ref)", 0.512, 0.465, 0.554, 0.468, "#60a5fa"),
        ("8-oxoG\nMutSpec-15\n(Pure Bact.)", 0.569, 0.520, 0.619, 0.551, "#34d399"),
    ]
    for exp_key, lbl, color in [
        ("hopq_axis_fm_mutspec", "HopQ ProkBERT\n+ MutSpec\n(Pure Bact.)", "#2563eb"),
        ("nested_top2_fm_mutspec_demo", "Nested Top-2\nProkBERT + MutSpec\n+ Age/Sex", "#f59e0b"),
        ("hopq_axis_fm_mutspec_demo", "HopQ ProkBERT\n+ MutSpec\n+ Age/Sex", "#dc2626"),
        ("attention_locus_fusion", "Attention-16\nNeural Fusion\n+ Age/Sex", "#7c3aed"),
    ]:
        if exp_key in best:
            b = best[exp_key]
            stages.append((lbl, b["auroc"], b["auroc_ci_low"], b["auroc_ci_high"], b["worst_domain_auroc"], color))

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    x = np.arange(len(stages))
    vals = [s[1] for s in stages]
    yerr_lo = [max(0.0, s[1] - s[2]) for s in stages]
    yerr_hi = [max(0.0, s[3] - s[1]) for s in stages]
    worsts = [s[4] for s in stages]
    colors = [s[5] for s in stages]

    bars = ax.bar(x, vals, width=0.58, color=colors, alpha=0.9, yerr=[yerr_lo, yerr_hi], capsize=4, error_kw={"elinewidth": 1.3, "ecolor": "#1f2937"})
    ax.plot(x, worsts, color="#111827", marker="D", markersize=6.5, linewidth=1.6, linestyle="-.", label="Worst Continent AUROC")
    ax.axhline(0.50, color="#6b7280", linestyle="--", linewidth=1.1, label="Random Chance (0.50)")
    for i, (bar, v, wv) in enumerate(zip(bars, vals, worsts)):
        ax.text(bar.get_x() + bar.get_width() / 2, v + yerr_hi[i] + 0.015, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
        ax.text(i, wv - 0.032, f"{wv:.2f}", ha="center", va="top", fontsize=8.5, color="#111827")

    ax.set_ylim(0.20, 0.84)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in stages], fontsize=9)
    ax.set_ylabel("Strict Leave-One-Continent-Out (LOCO) AUROC")
    ax.set_title("From 0.468 OOD Collapse to Sparse Mechanistic DNA FM Fusion (n=553 NCBI Genomes)", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_m5_sparse_fusion_finale.png", dpi=300)
    plt.close(fig)

    # Fig 5: Learned Attention Weights vs Standalone Per-Locus LOCO AUROC
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    items = sorted(attn_map.items(), key=lambda kv: kv[1], reverse=True)
    loci = [k for k, _ in items]
    weights = [v for _, v in items]
    colors2 = ["#dc2626" if k in ("hopQII", "hopQI") else ("#2563eb" if "HP" in k else "#64748b") for k in loci]
    y_pos = np.arange(len(loci))
    ax.barh(y_pos, weights, color=colors2, alpha=0.88)
    ax.invert_yaxis()
    for i, wv in enumerate(weights):
        ax.text(wv + 0.002, i, f"{wv:.3f}", va="center", fontsize=9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(loci)
    ax.set_xlabel("Mean Learned Attention Weight (Across 4 LOCO Folds)")
    ax.set_title("AttentionLocusFusionNet Learned Locus Importance (n=553)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_attention_locus_weights.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="M5 sparse-locus & attention fusion LOCO benchmark.")
    parser.add_argument("--cohort", type=Path, default=REPO_ROOT / "data/interim/hpml_gc_cohort.tsv")
    parser.add_argument("--embeddings-npz", type=Path, required=True)
    parser.add_argument("--ranking-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/m5_sparse_fusion")
    parser.add_argument("--n-bootstrap", type=int, default=300)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(args.cohort, sep="\t")
    df_all, mutspec_cols = add_mutspec_features(raw_df)
    df, locus_names, per_locus, locus_present = load_m4b_embeddings(args.embeddings_npz, df_all)
    print(f"[OK] Loaded M4b embeddings for {len(df)} genomes x {len(per_locus)} loci.")

    models = ["logreg_l2", "rf", "hgb"]
    for opt in ("xgboost", "lightgbm"):
        if importlib.util.find_spec(opt):
            models.append(opt)

    specs = [
        ("nested_top2_fm_only", None, 2, []),
        ("nested_top3_fm_only", None, 3, []),
        ("nested_top2_fm_mutspec", None, 2, mutspec_cols),
        ("nested_top2_fm_mutspec_demo", None, 2, mutspec_cols + ["Age", "Sex"]),
        ("hopq_axis_fm_only", ["hopQII", "hopQI"], None, []),
        ("hopq_axis_fm_mutspec", ["hopQII", "hopQI"], None, mutspec_cols),
        ("hopq_axis_fm_mutspec_demo", ["hopQII", "hopQI"], None, mutspec_cols + ["Age", "Sex"]),
        ("hopq_muty_fm_mutspec_demo", ["hopQII", "hopQI", "mutY_HP0142"], None, mutspec_cols + ["Age", "Sex"]),
    ]

    results = []
    nested_audit = {}
    detail_blocks = []

    for exp_name, fixed, top_k, extra in specs:
        for m in models:
            row, chosen, md = eval_selected_loci_loco(
                df, per_locus, locus_names, locus_present, extra,
                fixed_loci=fixed, nested_top_k=top_k, model_name=m, n_bootstrap=args.n_bootstrap,
            )
            row["experiment"] = exp_name
            row["model"] = m
            results.append(row)
            if top_k is not None and m == "logreg_l2":
                nested_audit[exp_name] = chosen
            if m == "logreg_l2" and exp_name in ("hopq_axis_fm_mutspec", "hopq_axis_fm_mutspec_demo", "nested_top2_fm_mutspec_demo"):
                detail_blocks.append(f"#### {exp_name} ({m})\n" + md)
            print(
                f"[M5 LOCO] {exp_name:28s} | {m:9s} | AUROC={row['auroc']:.3f} "
                f"[{row['auroc_ci_low']:.3f},{row['auroc_ci_high']:.3f}] | "
                f"AUPRC={row['auprc']:.3f} | macro={row['macro_domain_auroc']:.3f} | worst={row['worst_domain']} ({row['worst_domain_auroc']:.3f})"
            )

    # Attention-Gated 16-Locus + MutSpec + Age/Sex Fusion Net
    attn_row, attn_map, attn_md = eval_attention_locus_fusion_loco(
        df, per_locus, locus_names, locus_present, mutspec_cols + ["Age", "Sex"], n_bootstrap=args.n_bootstrap
    )
    attn_row["experiment"] = "attention_locus_fusion"
    attn_row["model"] = "AttentionLocusFusionNet"
    results.append(attn_row)
    detail_blocks.append("#### attention_locus_fusion (AttentionLocusFusionNet)\n" + attn_md)
    print(
        f"[M5 LOCO] {'attention_locus_fusion':28s} | {'AttnNet':9s} | AUROC={attn_row['auroc']:.3f} "
        f"[{attn_row['auroc_ci_low']:.3f},{attn_row['auroc_ci_high']:.3f}] | "
        f"AUPRC={attn_row['auprc']:.3f} | macro={attn_row['macro_domain_auroc']:.3f} | worst={attn_row['worst_domain']} ({attn_row['worst_domain_auroc']:.3f})"
    )

    make_m5_figures(args.out_dir / "figures", results, attn_map, args.ranking_csv)

    payload = {
        "n_genomes": len(df),
        "nested_selected_loci_per_fold": nested_audit,
        "attention_locus_weights": attn_map,
        "results": results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# M5 Sparse-Locus `ProkBERT-mini` + 8-oxoG MutSpec + Attention Fusion LOCO Report (n={len(df)})",
        "",
        "## 1. Strict Leave-One-Continent-Out (LOCO) Results",
        "",
        "| Experiment | Model | LOCO AUROC [95% CI] | AUPRC | ECE | Macro Domain AUROC | Worst Domain |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['experiment']}` | `{r['model']}` | **{r['auroc']:.3f}** [{r['auroc_ci_low']:.3f}, {r['auroc_ci_high']:.3f}] | "
            f"{r['auprc']:.3f} | {r['ece']:.3f} | {r['macro_domain_auroc']:.3f} | `{r['worst_domain']}` ({r['worst_domain_auroc']:.3f}) |"
        )

    lines.extend(["", "## 2. Leakage-Free Inner-LOCO Selected Loci per Outer Fold", ""])
    for k, folds in nested_audit.items():
        lines.append(f"- `{k}`: `{folds}`")

    lines.extend(["", "## 3. AttentionLocusFusionNet Learned Locus Weights (Mean Across 4 LOCO Folds)", "", "| Locus | Mean Attention Weight |", "|---|---:|"])
    for lname, wv in sorted(attn_map.items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"| `{lname}` | {wv:.4f} |")

    lines.extend(["", "## 4. Per-Continent LOCO Breakdown (Key Models)", ""])
    lines.extend(detail_blocks)

    report_path = args.out_dir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved {report_path} and 2 finale figures in {args.out_dir / 'figures'}")


if __name__ == "__main__":
    main()
