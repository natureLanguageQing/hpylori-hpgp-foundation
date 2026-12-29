"""Metadata schema, macro-region mapping, and validation utilities."""

from .schema import (
    COUNTRY_TO_MACRO_REGION,
    MISSING_TOKENS,
    SUBPOP_TO_SUPERPOP,
    normalize_country,
    map_macro_region,
    map_caga_status,
    load_aligned_metadata,
)

__all__ = [
    "COUNTRY_TO_MACRO_REGION",
    "MISSING_TOKENS",
    "SUBPOP_TO_SUPERPOP",
    "normalize_country",
    "map_macro_region",
    "map_caga_status",
    "load_aligned_metadata",
]
