#!/usr/bin/env python3
"""Standardize external public cohorts (HP_ML 1,363 GC cohort + HpGP BGC tables).

Outputs under data/interim/:
  - hpml_gc_cohort.tsv            : Clean 1,362-genome GC vs non-GC feature table
  - hpml_feature_groups.json      : Categorized feature groups (demographics / virulence / variants / seq_desc)
  - hpgp_phase1_with_bgc.tsv      : HpGP Phase 1 (1,012) merged with antiSMASH & GECCO BGC features
  - external_cohort_audit.json    : Summary statistics, Continent x GC, Source x GC, and overlap audit
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
HPML_XLSX = (
    REPO_ROOT
    / "data/raw/external/hpml/extracted/Venkatesh-99-HP_ML-ea739da/data/final_dataset.xlsx"
)
BGC_DIR = (
    REPO_ROOT
    / "data/raw/external/hpgp_bgc/extracted/liu-yanyun-bgc-hpylori-analysis-db879ad/analysis"
)
HPGP_ALIGNED = REPO_ROOT / "data/interim/hpgp_phase1_aligned.tsv"
NCBI_BS = REPO_ROOT / "data/raw/metadata/ncbi_PRJNA529500_biosamples.tsv"
OUT_DIR = REPO_ROOT / "data/interim"

VIRULENCE_11 = [
    "cagA",
    "vacAs1m1",
    "babA2",
    "babB",
    "sabA",
    "oipA",
    "iceA1",
    "homB",
    "hopQI",
    "hopQII",
    "htrA",
]

CONTINENT_MAP = {
    "Europe": "Europe",
    "North America": "North_America",
    "South America": "Latin_America",
    "America": "Latin_America",
    "Asia": "Asia",
}


def infer_source(genome_id: str) -> str:
    gid = str(genome_id).strip()
    if gid.startswith("HEL_"):
        return "EnteroBase"
    if gid.startswith(("GCA_", "GCF_")):
        return "NCBI_Assembly"
    if gid.startswith(("SRR", "ERR", "DRR")):
        return "SRA"
    return "Other"


def prepare_hpml() -> tuple[pd.DataFrame, dict[str, list[str]], dict]:
    df = pd.read_excel(HPML_XLSX, sheet_name="Sheet1")
    n_raw = len(df)

    # Standardize metadata & target (matching HP_ML load_dataset.py cleaning)
    df["Genome_ID"] = df["Genome_ID"].astype(str).str.strip()
    df["macro_region"] = df["Continent"].astype(str).str.strip().map(CONTINENT_MAP).fillna("Unknown")
    df["Sex"] = df["Sex"].astype(str).str.strip().str.title()
    df = df[df["Sex"] != "Not Applicable"].copy()
    df["Phenotype"] = (
        df["Phenotype"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"gastric cancer": "Gastric cancer", "non-gastric cancer": "Non-gastric cancer"})
    )
    df = df[df["Phenotype"].notna()].reset_index(drop=True)
    df["gastric_cancer"] = (df["Phenotype"] == "Gastric cancer").astype(int)
    df["source"] = df["Genome_ID"].apply(infer_source)

    meta_cols = {"Genome_ID", "Age", "Sex", "Continent", "macro_region", "Phenotype", "gastric_cancer", "source"}
    vir_cols = [c for c in VIRULENCE_11 if c in df.columns]

    # Identify variant-annotation columns vs sequence-descriptor columns by column ordering/naming
    remaining = [c for c in df.columns if c not in meta_cols and c not in vir_cols]
    variant_keywords = (
        "variant",
        "deletion",
        "insertion",
        "fusion",
        "missense",
        "synonymous",
        "nonsense",
        "stop_",
        "start_",
        "splice",
        "frameshift",
        "inframe",
        "upstream",
        "downstream",
        "intergenic",
        "intron",
        "snp",
        "indel",
        "ts_tv",
        "substitution",
    )
    variant_cols = [c for c in remaining if any(k in c.lower() for k in variant_keywords)]
    seq_desc_cols = [c for c in remaining if c not in set(variant_cols)]

    feature_groups = {
        "demographics": ["Age", "Sex", "macro_region"],
        "demographics_no_geo": ["Age", "Sex"],
        "virulence_11": vir_cols,
        "variant_annots": variant_cols,
        "sequence_descriptors": seq_desc_cols,
        "genomic_all": vir_cols + variant_cols + seq_desc_cols,
        "combined_all": ["Age", "Sex", "macro_region"] + vir_cols + variant_cols + seq_desc_cols,
        "combined_no_geo": ["Age", "Sex"] + vir_cols + variant_cols + seq_desc_cols,
    }

    # Check direct ID overlap with HpGP Phase 1 & PRJNA529500
    p1 = pd.read_csv(HPGP_ALIGNED, sep="\t")
    bs = pd.read_csv(NCBI_BS, sep="\t", dtype=str)
    hpgp_tokens = (
        set(p1["hpgp_id"].dropna())
        | set(p1["genbank_accession"].dropna())
        | set(p1["biosample_accession"].dropna())
        | set(bs["biosample_accession"].dropna())
        | set(bs["strain"].dropna())
    )
    overlap_ids = sorted(set(df["Genome_ID"]) & hpgp_tokens)

    region_ct = pd.crosstab(df["macro_region"], df["gastric_cancer"]).to_dict(orient="index")
    source_ct = pd.crosstab(df["source"], df["gastric_cancer"]).to_dict(orient="index")

    audit = {
        "hpml_raw_rows": int(n_raw),
        "hpml_clean_rows": int(len(df)),
        "hpml_gc_positive": int(df["gastric_cancer"].sum()),
        "hpml_gc_negative": int((df["gastric_cancer"] == 0).sum()),
        "hpml_gc_prevalence": round(float(df["gastric_cancer"].mean()), 4),
        "hpml_age_mean_gc": round(float(df.loc[df["gastric_cancer"] == 1, "Age"].mean()), 2),
        "hpml_age_mean_nongc": round(float(df.loc[df["gastric_cancer"] == 0, "Age"].mean()), 2),
        "hpml_direct_id_overlap_with_hpgp": len(overlap_ids),
        "hpml_feature_group_counts": {k: len(v) for k, v in feature_groups.items()},
        "hpml_region_x_gc": {
            str(r): {"non_gc": int(v.get(0, 0)), "gc": int(v.get(1, 0))} for r, v in region_ct.items()
        },
        "hpml_source_x_gc": {
            str(s): {"non_gc": int(v.get(0, 0)), "gc": int(v.get(1, 0))} for s, v in source_ct.items()
        },
    }
    return df, feature_groups, audit


def prepare_hpgp_bgc() -> tuple[pd.DataFrame, dict]:
    p1 = pd.read_csv(HPGP_ALIGNED, sep="\t")
    anti = pd.read_csv(BGC_DIR / "antismash_relaxed_regions_summary.tsv", sep="\t")
    g03 = pd.read_csv(BGC_DIR / "gecco_0.3_regions_summary.tsv", sep="\t")
    g08 = pd.read_csv(BGC_DIR / "gecco_0.8_regions_summary.tsv", sep="\t")

    anti_agg = (
        anti.groupby("genome")
        .agg(
            antismash_n_regions=("region", "count"),
            antismash_total_bp=("region_length_bp", "sum"),
            antismash_has_terpene=("category", lambda s: int((s == "terpene").any())),
        )
        .reset_index()
        .rename(columns={"genome": "hpgp_id"})
    )
    g03_agg = (
        g03.groupby("genome")
        .agg(
            gecco03_n_regions=("region", "count"),
            gecco03_total_bp=("region_length_bp", "sum"),
            gecco03_max_p=("max_p", "max"),
        )
        .reset_index()
        .rename(columns={"genome": "hpgp_id"})
    )
    g08_agg = (
        g08.groupby("genome")
        .agg(
            gecco08_n_regions=("region", "count"),
            gecco08_max_p=("max_p", "max"),
        )
        .reset_index()
        .rename(columns={"genome": "hpgp_id"})
    )

    merged = (
        p1.merge(anti_agg, on="hpgp_id", how="left")
        .merge(g03_agg, on="hpgp_id", how="left")
        .merge(g08_agg, on="hpgp_id", how="left")
    )
    for col in [
        "antismash_n_regions",
        "antismash_total_bp",
        "antismash_has_terpene",
        "gecco03_n_regions",
        "gecco03_total_bp",
        "gecco08_n_regions",
    ]:
        merged[col] = merged[col].fillna(0).astype(int)
    for col in ["gecco03_max_p", "gecco08_max_p"]:
        merged[col] = merged[col].fillna(0.0).astype(float)

    audit = {
        "hpgp_phase1_rows": int(len(merged)),
        "antismash_matched_genomes": int((merged["antismash_n_regions"] > 0).sum()),
        "gecco03_matched_genomes": int((merged["gecco03_n_regions"] > 0).sum()),
        "gecco08_matched_genomes": int((merged["gecco08_n_regions"] > 0).sum()),
    }
    return merged, audit


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hpml_df, feature_groups, hpml_audit = prepare_hpml()
    hpgp_bgc_df, bgc_audit = prepare_hpgp_bgc()

    hpml_out = OUT_DIR / "hpml_gc_cohort.tsv"
    fg_out = OUT_DIR / "hpml_feature_groups.json"
    bgc_out = OUT_DIR / "hpgp_phase1_with_bgc.tsv"
    audit_out = OUT_DIR / "external_cohort_audit.json"

    hpml_df.to_csv(hpml_out, sep="\t", index=False)
    fg_out.write_text(json.dumps(feature_groups, indent=2), encoding="utf-8")
    hpgp_bgc_df.to_csv(bgc_out, sep="\t", index=False)
    audit = {"hpml": hpml_audit, "hpgp_bgc": bgc_audit}
    audit_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"[OK] Wrote {hpml_out} ({len(hpml_df)} rows x {hpml_df.shape[1]} cols)")
    print(f"[OK] Wrote {fg_out} ({hpml_audit['hpml_feature_group_counts']})")
    print(f"[OK] Wrote {bgc_out} (antiSMASH matched={bgc_audit['antismash_matched_genomes']}/1012, GECCO0.3={bgc_audit['gecco03_matched_genomes']}/1012)")
    print(f"[OK] Wrote {audit_out}")


if __name__ == "__main__":
    main()
