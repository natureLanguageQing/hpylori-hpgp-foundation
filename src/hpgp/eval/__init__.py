"""Cross-continent and cross-subpopulation OOD evaluation utilities."""

from .ood_eval import (
    OODReport,
    compute_classification_metrics,
    evaluate_ood_predictions,
    expected_calibration_error,
    format_ood_report,
    make_splits,
)

__all__ = [
    "OODReport",
    "make_splits",
    "expected_calibration_error",
    "compute_classification_metrics",
    "evaluate_ood_predictions",
    "format_ood_report",
]
