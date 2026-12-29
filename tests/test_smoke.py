"""End-to-end smoke tests for HpGP metadata alignment, tabular baseline, DNA FM, fusion, and OOD eval."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from hpgp.baselines.virulence_tabular import evaluate_tabular_baseline, run_feature_ablation
from hpgp.data.schema import load_aligned_metadata
from hpgp.eval.ood_eval import evaluate_ood_predictions, format_ood_report
from hpgp.models.dna_fm_extractor import DNAFMConfig, DNAFMExtractor, slice_windows
from hpgp.models.multimodal_fusion import MultimodalFusionNet, attribute_modalities

REPO_ROOT = Path(__file__).resolve().parents[1]
ALIGNED_PATH = REPO_ROOT / "data/interim/hpgp_phase1_aligned.tsv"
HPML_PATH = REPO_ROOT / "data/interim/hpml_gc_cohort.tsv"
HPGP_BGC_PATH = REPO_ROOT / "data/interim/hpgp_phase1_with_bgc.tsv"


def test_aligned_metadata_integrity() -> None:
    df = load_aligned_metadata(ALIGNED_PATH)
    assert len(df) == 1012
    assert int(df["biosample_accession"].notna().sum()) == 1012
    assert (df["macro_region"] != "Unknown").all()
    assert int(df["caga_binary"].notna().sum()) == 1012
    # Verified audit: Phase 1 public metadata contains 0 host_disease labels
    assert int(df["host_disease"].notna().sum()) == 0


def test_external_cohorts_integrity() -> None:
    hpml = pd.read_csv(HPML_PATH, sep="\t")
    assert len(hpml) == 1362
    assert int(hpml["gastric_cancer"].sum()) == 415
    assert set(hpml["macro_region"].unique()) == {"Asia", "Europe", "Latin_America", "North_America"}
    bgc = pd.read_csv(HPGP_BGC_PATH, sep="\t")
    assert len(bgc) == 1012
    assert int((bgc["antismash_n_regions"] > 0).sum()) == 1011


def test_tabular_baseline_loco_and_leakage_guard() -> None:
    df = load_aligned_metadata(ALIGNED_PATH)
    res = evaluate_tabular_baseline(
        df,
        target_col="caga_binary",
        feature_cols=["bases", "cds", "genes", "coverage", "busco_score", "caga_status"],
        model_name="rf",
        feature_set_name="qc_only",
        split_strategy="loco",
        n_bootstrap=50,
    )
    assert res.n_samples > 900
    assert 0.5 <= res.overall_metrics["auroc"] <= 1.0
    assert len(res.per_fold_metrics) >= 4
    # Leakage guard must have dropped caga_status
    assert all("caga" not in name.lower() for name, _ in res.top_features)

    report = evaluate_ood_predictions(
        df, res.oof_targets, res.oof_probs, domain_col="macro_region", strategy="loco", n_bootstrap=0
    )
    md = format_ood_report(report)
    assert "Worst domain" in md


def test_tabular_ablation_synthetic_gc_cohort() -> None:
    rng = np.random.default_rng(7)
    n = 160
    regions = rng.choice(["Europe", "East_Asia", "Latin_America", "North_America"], size=n)
    caga = rng.integers(0, 2, size=n)
    vaca_s1 = rng.integers(0, 2, size=n)
    age = rng.normal(55, 12, size=n)
    logit = 1.2 * caga + 0.8 * vaca_s1 + 0.04 * (age - 55) - 0.8
    prob = 1.0 / (1.0 + np.exp(-logit))
    y_gc = rng.binomial(1, prob)
    df = pd.DataFrame(
        {
            "macro_region": regions,
            "cagA_status_num": caga,
            "vacA_s1": vaca_s1,
            "host_age": age,
            "bases": rng.normal(1.63e6, 3e4, size=n),
            "gastric_cancer": y_gc,
        }
    )
    results = run_feature_ablation(df, target_col="gastric_cancer", model_name="logreg", n_bootstrap=0)
    names = {r.feature_set for r in results}
    assert names == {"genomic_only", "host_geo_only", "combined"}


def test_dna_fm_mock_extractor_and_slicing() -> None:
    seq = "ACGTACGT" * 1200  # 9,600 bp
    wins = slice_windows(seq, window_size=2048, stride=1024, max_windows=6)
    assert len(wins) == 6
    cfg = DNAFMConfig(backend="mock", window_size=2048, stride=1024, max_windows_per_genome=6, pooling="mean_max", embedding_dim_mock=64)
    ext = DNAFMExtractor(cfg)
    vec, coords = ext.embed_sequence(seq)
    assert vec.shape == (128,)
    assert len(coords) == 6
    assert np.isfinite(vec).all()


def test_multimodal_fusion_and_missing_modality_attribution() -> None:
    torch.manual_seed(0)
    model = MultimodalFusionNet(dna_dim=128, virulence_dim=8, host_geo_dim=6, hidden_dim=32, num_classes=2, fusion_type="gated_film")
    dna = torch.randn(4, 128)
    vir = torch.randn(4, 8)
    host = torch.randn(4, 6)
    # Simulate HpGP Phase 1: DNA + virulence present, host/geo missing
    mask = torch.tensor([[1.0, 1.0, 0.0]] * 4)
    logits, aux = model(dna, vir, host, modality_mask=mask)
    assert logits.shape == (4, 2)
    assert torch.allclose(aux["modality_weights"][:, 2], torch.zeros(4), atol=1e-4)

    attr = attribute_modalities(model, dna, vir, host, target_class=1, modality_mask=mask)
    assert abs(attr["dna_share"] + attr["virulence_share"] + attr["host_geo_share"] - 1.0) < 1e-5
    assert attr["host_geo_grad_x_input"] == 0.0
