"""Canonical schema and geography/population harmonization for HpGP Phase 1."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

MISSING_TOKENS = frozenset({
    "",
    "missing",
    "not collected",
    "not applicable",
    "na",
    "n/a",
    "none",
    "unknown",
    "not provided",
    "restricted access",
})

# Harmonizes minor spelling variants between Zenodo Excel and NCBI BioSample geo_loc_name.
COUNTRY_ALIASES: dict[str, str] = {
    "turkey": "Türkiye",
    "türkiye": "Türkiye",
    "russia": "Russian Federation",
    "russian federation": "Russian Federation",
    "united states": "USA",
    "usa": "USA",
    "united kingdom": "UK",
    "uk": "UK",
    "england": "UK",
    "gambia": "The Gambia",
    "the gambia": "The Gambia",
    "democratic republic of the congo": "DR Congo",
    "dr congo": "DR Congo",
    "korea": "South Korea",
    "south korea": "South Korea",
}

# Macro-regions designed for Leave-One-Continent/Region-Out (LOCO) OOD splits.
COUNTRY_TO_MACRO_REGION: dict[str, str] = {
    # Europe
    "Bulgaria": "Europe",
    "France": "Europe",
    "Germany": "Europe",
    "Greece": "Europe",
    "Iceland": "Europe",
    "Italy": "Europe",
    "Latvia": "Europe",
    "Lithuania": "Europe",
    "Poland": "Europe",
    "Portugal": "Europe",
    "Russian Federation": "Europe",
    "Spain": "Europe",
    "Sweden": "Europe",
    "Switzerland": "Europe",
    "UK": "Europe",
    "Belgium": "Europe",
    "Slovenia": "Europe",
    "Netherlands": "Europe",
    "Finland": "Europe",
    "Ireland": "Europe",
    "Estonia": "Europe",
    # Central / West Asia (Middle East)
    "Iran": "West_Central_Asia",
    "Israel": "West_Central_Asia",
    "Jordan": "West_Central_Asia",
    "Kazakhstan": "West_Central_Asia",
    "Kyrgyzstan": "West_Central_Asia",
    "Türkiye": "West_Central_Asia",
    # East Asia
    "China": "East_Asia",
    "Japan": "East_Asia",
    "South Korea": "East_Asia",
    "Taiwan": "East_Asia",
    "Mongolia": "East_Asia",
    # South / Southeast Asia
    "Bangladesh": "South_SE_Asia",
    "India": "South_SE_Asia",
    "Indonesia": "South_SE_Asia",
    "Malaysia": "South_SE_Asia",
    "Myanmar": "South_SE_Asia",
    "Nepal": "South_SE_Asia",
    "Singapore": "South_SE_Asia",
    "Thailand": "South_SE_Asia",
    "Vietnam": "South_SE_Asia",
    # North America
    "Canada": "North_America",
    "USA": "North_America",
    # Latin America & Caribbean
    "Argentina": "Latin_America",
    "Brazil": "Latin_America",
    "Chile": "Latin_America",
    "Colombia": "Latin_America",
    "Costa Rica": "Latin_America",
    "Dominican Republic": "Latin_America",
    "Guatemala": "Latin_America",
    "Honduras": "Latin_America",
    "Mexico": "Latin_America",
    "Peru": "Latin_America",
    "Puerto Rico": "Latin_America",
    "Nicaragua": "Latin_America",
    "Venezuela": "Latin_America",
    # Africa
    "Algeria": "Africa",
    "Angola": "Africa",
    "DR Congo": "Africa",
    "Ghana": "Africa",
    "Nigeria": "Africa",
    "South Africa": "Africa",
    "The Gambia": "Africa",
    "Sudan": "Africa",
    "Ethiopia": "Africa",
    "Senegal": "Africa",
    "Eritrea": "Africa",
    "Somalia": "Africa",
    "North Africa": "Africa",
    # Oceania
    "Australia": "Oceania",
    "Papua New Guinea": "Oceania",
    "New Zealand": "Oceania",
}

# Coarser ancestry grouping for Leave-One-Population-Out evaluations.
SUBPOP_TO_SUPERPOP: dict[str, str] = {
    "hspEurasia": "hpEurope_Eurasia",
    "hspSWEurope": "hpEurope_Eurasia",
    "hspNEurope": "hpEurope_Eurasia",
    "hspSEurope": "hpEurope_Eurasia",
    "hspSWEuropeLatinAmerica": "hpEurope_LatinAmerica",
    "hspSWEuropeChile": "hpEurope_LatinAmerica",
    "hspUral": "hpAsia2_Ural",
    "HpAsia2": "hpAsia2_Ural",
    "hpAsia2": "hpAsia2_Ural",
    "hspEAsia": "hpEastAsia",
    "hpNorthAsia": "hpEastAsia_North",
    "hspIndigenousAmerica": "hspIndigenous",
    "hspIndigenousNAmerica": "hspIndigenous",
    "hspIndigenousSAmerica": "hspIndigenous",
    "hspSiberia": "hpEastAsia_North",
    "hspAfrica1NAmerica": "hpAfrica1",
    "hspAfrica1SAfrica": "hpAfrica1",
    "hspAfrica1WAfrica": "hpAfrica1",
    "hspAfrica1MiscAmerica": "hpAfrica1",
    "hspAfrica1LatinAmerica": "hpAfrica1",
    "hpNEAfrica": "hpNEAfrica",
    "HpAfrica2": "hpAfrica2",
    "hpAfrica2": "hpAfrica2",
    "hpSahul": "hpSahul",
}

CAGA_TO_INT_3CLASS: dict[str, int] = {
    "-": 0,
    "(+)": 1,  # pseudogene annotated by NCBI PGAP
    "+": 2,
}


def normalize_country(raw: str | None) -> str:
    """Normalize country name extracted from Zenodo Excel or NCBI geo_loc_name."""
    if raw is None:
        return "Unknown"
    text = str(raw).split(":", 1)[0].strip()
    if text.lower() in MISSING_TOKENS:
        return "Unknown"
    return COUNTRY_ALIASES.get(text.lower(), text)


def map_macro_region(country: str | None) -> str:
    """Map country string to a standardized macro-region for OOD splitting."""
    norm = normalize_country(country)
    return COUNTRY_TO_MACRO_REGION.get(norm, "Unknown")


def map_caga_status(status: str | None, binary: bool = True) -> int | None:
    """Convert NCBI PGAP cagA status ('+', '(+)', '-') to numeric target.

    When binary=True, intact full-length cagA ('+') -> 1; absent ('-') or pseudogene ('(+)') -> 0.
    """
    if status is None:
        return None
    s = str(status).strip()
    if s not in CAGA_TO_INT_3CLASS:
        return None
    if binary:
        return 1 if s == "+" else 0
    return CAGA_TO_INT_3CLASS[s]


def load_aligned_metadata(path: str | Path) -> pd.DataFrame:
    """Load the aligned HpGP Phase 1 metadata TSV produced by verify_and_fetch_metadata.py."""
    df = pd.read_csv(path, sep="\t")
    required = {"hpgp_id", "country", "macro_region", "fs_subpopulation", "caga_status"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Aligned metadata missing required columns: {sorted(missing)}")
    return df
