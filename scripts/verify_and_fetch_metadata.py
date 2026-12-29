#!/usr/bin/env python3
"""Verify Zenodo/NCBI metadata integrity and align HpGP Phase 1 with NCBI BioSamples.

By default, operates on the already-fetched lightweight metadata files under
data/raw/metadata/ (fast, offline-friendly). Pass --refresh to re-query Zenodo
API and NCBI E-utilities for the latest metadata tables (never downloads >2 GB
genome tarballs).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import openpyxl
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from hpgp.data.schema import (  # noqa: E402
    MISSING_TOKENS,
    SUBPOP_TO_SUPERPOP,
    map_caga_status,
    map_macro_region,
    normalize_country,
)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_url(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "hpgp-foundation/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def refresh_metadata(manifest: dict, raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fspec in manifest["zenodo_hpgp_phase1"]["files"]:
        if not fspec.get("downloaded_by_default", False):
            continue
        dest = raw_dir / fspec["local_name"]
        print(f"[FETCH] Zenodo {fspec['local_name']} ...")
        data = fetch_url(fspec["url"])
        dest.write_bytes(data)
        digest = md5_file(dest)
        if digest != fspec["md5"]:
            raise RuntimeError(f"MD5 mismatch for {dest}: expected={fspec['md5']} actual={digest}")
        print(f"[OK] {dest.name} md5={digest} ({len(data)} bytes)")

    bp_uid = manifest["ncbi_bioproject"]["uid"]
    print(f"[FETCH] NCBI BioSamples linked to PRJNA529500 (uid={bp_uid}) ...")
    import xml.etree.ElementTree as ET

    elink = json.loads(
        fetch_url(
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
            f"?dbfrom=bioproject&db=biosample&id={bp_uid}&retmode=json"
        )
    )
    bs_ids = elink["linksets"][0]["linksetdbs"][0]["links"]
    rows: list[dict[str, str]] = []
    attr_keys: set[str] = set()
    for i in range(0, len(bs_ids), 200):
        chunk = ",".join(map(str, bs_ids[i : i + 200]))
        xml_bytes = fetch_url(
            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            f"?db=biosample&id={chunk}&retmode=xml"
        )
        root = ET.fromstring(xml_bytes)
        for bs in root.findall(".//BioSample"):
            rec = {
                "biosample_id": bs.attrib.get("id", ""),
                "biosample_accession": bs.attrib.get("accession", ""),
                "publication_date": bs.attrib.get("publication_date", ""),
                "submission_date": bs.attrib.get("submission_date", ""),
                "last_update": bs.attrib.get("last_update", ""),
            }
            title_el = bs.find(".//Description/Title")
            rec["title"] = title_el.text.strip() if (title_el is not None and title_el.text) else ""
            for a in bs.findall(".//Attribute"):
                k = a.attrib.get("harmonized_name") or a.attrib.get("attribute_name") or "unknown"
                rec[k] = (a.text or "").strip()
                attr_keys.add(k)
            rows.append(rec)
        time.sleep(0.35)

    base_cols = [
        "biosample_accession",
        "biosample_id",
        "title",
        "strain",
        "geo_loc_name",
        "collection_date",
        "collected_by",
        "host",
        "host_disease",
        "host_age",
        "host_sex",
        "host_tissue_sampled",
        "isolation_source",
        "publication_date",
        "submission_date",
        "last_update",
    ]
    cols = base_cols + sorted(k for k in attr_keys if k not in base_cols)
    out_tsv = raw_dir / "ncbi_PRJNA529500_biosamples.tsv"
    with out_tsv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] Saved {len(rows)} BioSamples -> {out_tsv}")


def parse_hpgp_excel(path: Path) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["HpGP genomes"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    records = []
    for r in rows[2:]:
        if r[0] is None or not str(r[0]).strip().startswith("HpGP-"):
            continue
        country_raw = str(r[1]).strip() if r[1] is not None else ""
        country = normalize_country(country_raw)
        subpop = str(r[5]).strip() if r[5] is not None else ""
        caga_raw = str(r[6]).strip() if r[6] is not None else ""
        records.append(
            {
                "hpgp_id": str(r[0]).strip(),
                "country_raw": country_raw,
                "country": country,
                "macro_region": map_macro_region(country),
                "bases": int(r[2]) if r[2] is not None else None,
                "cds": int(r[3]) if r[3] is not None else None,
                "genes": int(r[4]) if r[4] is not None else None,
                "fs_subpopulation": subpop,
                "superpopulation": SUBPOP_TO_SUPERPOP.get(subpop, "Unknown"),
                "caga_status": caga_raw,
                "caga_binary": map_caga_status(caga_raw, binary=True),
                "caga_3class": map_caga_status(caga_raw, binary=False),
                "coverage": float(r[7]) if r[7] is not None else None,
                "busco_score": float(r[8]) if r[8] is not None else None,
                "circularized": str(r[9]).strip() if r[9] is not None else "",
                "genbank_accession": str(r[10]).strip() if r[10] is not None else "",
                "previous_study_id": str(r[11]).strip() if r[11] is not None else "",
                "alt_platform_accession": str(r[12]).strip() if r[12] is not None else "",
                "is_reference_26695": str(r[0]).strip() == "HpGP-26695-ATCC",
            }
        )
    return pd.DataFrame(records)


def parse_refs_excel(path: Path) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb["Supp Data 2"]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    records = []
    for r in rows[2:]:
        if r[0] is None or str(r[0]).strip() == "":
            continue
        country_raw = str(r[1]).strip() if r[1] is not None else ""
        country = normalize_country(country_raw)
        pop = str(r[2]).strip() if r[2] is not None else ""
        acc_field = str(r[4]).strip() if r[4] is not None else ""
        accession = acc_field.split()[0] if acc_field else ""
        records.append(
            {
                "strain_name": str(r[0]).strip(),
                "country_raw": country_raw,
                "country": country,
                "macro_region": map_macro_region(country),
                "population": pop,
                "superpopulation": SUBPOP_TO_SUPERPOP.get(pop, "Unknown"),
                "database": str(r[3]).strip() if r[3] is not None else "",
                "accession": accession,
                "bases": int(r[5]) if r[5] is not None else None,
                "contigs": int(r[6]) if r[6] is not None else None,
            }
        )
    return pd.DataFrame(records)


def clean_optional(val: object) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    if s.lower() in MISSING_TOKENS:
        return None
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & align HpGP Phase 1 metadata.")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "configs/dataset_manifest.yaml")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data/raw/metadata")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data/interim")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch lightweight metadata from Zenodo/NCBI.")
    args = parser.parse_args()

    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    if args.refresh:
        refresh_metadata(manifest, args.raw_dir)

    # Verify MD5 of lightweight Zenodo metadata tables
    md5_checks = {}
    for fspec in manifest["zenodo_hpgp_phase1"]["files"]:
        if not fspec.get("downloaded_by_default", False):
            continue
        fp = args.raw_dir / fspec["local_name"]
        if not fp.exists():
            raise FileNotFoundError(f"Missing metadata file: {fp}. Run with --refresh.")
        actual = md5_file(fp)
        ok = actual == fspec["md5"]
        md5_checks[fspec["local_name"]] = {"expected": fspec["md5"], "actual": actual, "ok": ok}
        if not ok:
            raise RuntimeError(f"MD5 check failed for {fp}: expected={fspec['md5']} actual={actual}")

    p1_df = parse_hpgp_excel(args.raw_dir / "Thorell_and_Munoz-Ramirez_et_al_HpGP_Genomes.xlsx")
    refs_df = parse_refs_excel(args.raw_dir / "Supplementary_Data_2_255_refs.xlsx")

    bs_path = args.raw_dir / "ncbi_PRJNA529500_biosamples.tsv"
    bs_df = pd.read_csv(bs_path, sep="\t", dtype=str)
    bs_df["strain_clean"] = bs_df["strain"].fillna("").str.strip()
    bs_df["host_disease_clean"] = bs_df["host_disease"].apply(clean_optional)
    bs_df["host_age_clean"] = bs_df.get("host_age", pd.Series(dtype=str)).apply(clean_optional)
    bs_df["host_sex_clean"] = bs_df.get("host_sex", pd.Series(dtype=str)).apply(clean_optional)
    bs_df["collection_date_clean"] = bs_df["collection_date"].apply(clean_optional)
    bs_df["ncbi_country"] = bs_df["geo_loc_name"].apply(normalize_country)
    bs_df["macro_region_ncbi"] = bs_df["ncbi_country"].apply(map_macro_region)

    # Check duplicate strain IDs before merge
    dup_bs = bs_df[bs_df["strain_clean"].duplicated(keep=False)]["strain_clean"].tolist()
    bs_for_merge = bs_df.drop_duplicates(subset=["strain_clean"], keep="first")[
        [
            "strain_clean",
            "biosample_accession",
            "collection_date_clean",
            "collected_by",
            "host_disease_clean",
            "host_age_clean",
            "host_sex_clean",
            "host_description" if "host_description" in bs_df.columns else "isolation_source",
            "isolation_source",
            "lat_lon",
            "publication_date",
        ]
    ].rename(
        columns={
            "strain_clean": "hpgp_id",
            "collection_date_clean": "collection_date",
            "host_disease_clean": "host_disease",
            "host_age_clean": "host_age",
            "host_sex_clean": "host_sex",
            "publication_date": "biosample_pub_date",
        }
    )

    aligned = p1_df.merge(bs_for_merge, on="hpgp_id", how="left")
    non_p1 = bs_df[~bs_df["strain_clean"].isin(set(p1_df["hpgp_id"]))].copy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    aligned_path = args.out_dir / "hpgp_phase1_aligned.tsv"
    refs_path = args.out_dir / "hpgp_255_refs.tsv"
    non_p1_path = args.out_dir / "hpgp_prjna529500_non_phase1.tsv"
    aligned.to_csv(aligned_path, sep="\t", index=False)
    refs_df.to_csv(refs_path, sep="\t", index=False)
    non_p1.to_csv(non_p1_path, sep="\t", index=False)

    unmapped_p1_regions = sorted(aligned.loc[aligned["macro_region"] == "Unknown", "country"].unique().tolist())
    unmapped_ref_regions = sorted(refs_df.loc[refs_df["macro_region"] == "Unknown", "country"].unique().tolist())

    summary = {
        "md5_checks": md5_checks,
        "phase1_total_rows": int(len(aligned)),
        "phase1_study_strains": int((~aligned["is_reference_26695"]).sum()),
        "phase1_reference_26695": int(aligned["is_reference_26695"].sum()),
        "phase1_biosample_matched": int(aligned["biosample_accession"].notna().sum()),
        "phase1_duplicate_biosample_ids": dup_bs,
        "phase1_total_bases": int(aligned["bases"].sum()),
        "phase1_unique_countries": int(aligned["country"].nunique()),
        "phase1_unmapped_macro_regions": unmapped_p1_regions,
        "phase1_macro_region_counts": dict(Counter(aligned["macro_region"]).most_common()),
        "phase1_subpop_counts": dict(Counter(aligned["fs_subpopulation"]).most_common()),
        "phase1_caga_counts": dict(Counter(aligned["caga_status"]).most_common()),
        "phase1_host_disease_non_missing": int(aligned["host_disease"].notna().sum()),
        "phase1_host_age_non_missing": int(aligned["host_age"].notna().sum()),
        "phase1_host_sex_non_missing": int(aligned["host_sex"].notna().sum()),
        "refs_total_rows": int(len(refs_df)),
        "refs_total_bases": int(refs_df["bases"].sum()),
        "refs_unmapped_macro_regions": unmapped_ref_regions,
        "refs_macro_region_counts": dict(Counter(refs_df["macro_region"]).most_common()),
        "prjna529500_total_biosamples": int(len(bs_df)),
        "prjna529500_non_phase1_biosamples": int(len(non_p1)),
        "prjna529500_all_host_disease_non_missing": int(bs_df["host_disease_clean"].notna().sum()),
        "prjna529500_all_host_disease_counts": dict(
            Counter(bs_df["host_disease_clean"].dropna()).most_common()
        ),
        "prjna529500_all_host_age_non_missing": int(bs_df["host_age_clean"].notna().sum()),
        "prjna529500_all_host_sex_non_missing": int(bs_df["host_sex_clean"].notna().sum()),
    }
    summary_path = args.out_dir / "metadata_audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Aligned Phase 1: {len(aligned)} rows ({summary['phase1_biosample_matched']} matched NCBI BioSamples)")
    print(f"[OK] Unmapped macro-regions: Phase1={unmapped_p1_regions}, Refs={unmapped_ref_regions}")
    print(
        f"[AUDIT] Clinical labels: Phase1 host_disease={summary['phase1_host_disease_non_missing']}/{len(aligned)}, "
        f"All PRJNA529500 host_disease={summary['prjna529500_all_host_disease_non_missing']}/{len(bs_df)}"
    )
    print(f"[OK] Wrote {summary_path}")


if __name__ == "__main__":
    main()
