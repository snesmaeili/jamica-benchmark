"""Retained Stage I held-out LPD contract for the post-B7 multi-model redesign.

Only ``heldout.py`` and its direct dependencies (``folds.py``, ``provenance.py``)
are retained on ``main``; unused synthetic/manifest Stage I modules were removed
in PR D (R5-20).
"""

from .folds import BlockedFold, SampleSpan, make_guarded_blocked_folds
from .heldout import (
    DEFAULT_MODEL_ORDERS,
    HELDOUT_RESULT_SCHEMA_VERSION,
    HeldoutCandidateSelectionRule,
    PredictiveDensityScore,
    PreparedHeldoutFold,
    SubjectHeldoutSummary,
    TrainingOnlyPCATransform,
    aggregate_subject_lpd,
    make_heldout_fit_candidate,
    make_heldout_fold_result,
    prepare_heldout_fold,
    score_log_joint,
    select_heldout_fit_candidate,
    validate_common_evaluation_samples,
    validate_heldout_candidate_selection_audit,
    validate_heldout_fit_candidate,
    validate_heldout_fold_result,
)
from .provenance import (
    PROVENANCE_SCHEMA_VERSION,
    ProvenanceValidationError,
    validate_provenance,
)

__all__ = [
    "BlockedFold",
    "DEFAULT_MODEL_ORDERS",
    "HELDOUT_RESULT_SCHEMA_VERSION",
    "HeldoutCandidateSelectionRule",
    "PROVENANCE_SCHEMA_VERSION",
    "PredictiveDensityScore",
    "PreparedHeldoutFold",
    "ProvenanceValidationError",
    "SampleSpan",
    "SubjectHeldoutSummary",
    "TrainingOnlyPCATransform",
    "aggregate_subject_lpd",
    "make_guarded_blocked_folds",
    "make_heldout_fit_candidate",
    "make_heldout_fold_result",
    "prepare_heldout_fold",
    "score_log_joint",
    "select_heldout_fit_candidate",
    "validate_common_evaluation_samples",
    "validate_heldout_candidate_selection_audit",
    "validate_heldout_fit_candidate",
    "validate_heldout_fold_result",
    "validate_provenance",
]
