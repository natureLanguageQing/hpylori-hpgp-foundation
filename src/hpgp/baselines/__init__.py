"""Virulence-gene & host/geo tabular baseline models."""

from .virulence_tabular import (
    DEFAULT_GENOME_QC_FEATURES,
    DEFAULT_HOST_GEO_FEATURES,
    DEFAULT_VIRULENCE_FEATURES,
    TabularBaselineResult,
    build_tabular_model,
    prepare_feature_matrix,
    run_feature_ablation,
)

__all__ = [
    "DEFAULT_VIRULENCE_FEATURES",
    "DEFAULT_GENOME_QC_FEATURES",
    "DEFAULT_HOST_GEO_FEATURES",
    "TabularBaselineResult",
    "build_tabular_model",
    "prepare_feature_matrix",
    "run_feature_ablation",
]
