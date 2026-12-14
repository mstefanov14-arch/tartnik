"""ajslice.optimize — v1.0 shape optimizer: make an unprintable design printable by REDESIGNING it (never deleting
elements), scored on volume / silhouette fidelity. Contract: `contracts.py`; plan: design specification."""
from .contracts import (DEFAULT_MAX_WIDTH_MM, DEFAULT_PRESET, DEFAULT_TARGET_HEIGHT_MM, INTENT_LABELS, INTENTS,
                        OPERATOR_NAMES, Candidate, Diagnosis, Metrics, OpReport, PillarSpec, Reason, SectionStack)

__all__ = ["DEFAULT_MAX_WIDTH_MM", "DEFAULT_PRESET", "DEFAULT_TARGET_HEIGHT_MM", "INTENT_LABELS", "INTENTS",
           "OPERATOR_NAMES", "Candidate", "Diagnosis", "Metrics", "OpReport", "PillarSpec", "Reason", "SectionStack"]
