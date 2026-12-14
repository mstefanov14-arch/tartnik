"""ajslice.services — shared front-end-independent services (helpers, background slice jobs, plain-language tables).

Promoted from ``ajslice.ui`` in 1.7.2 when the legacy Streamlit app was retired; ``ajslice.ui`` remains as thin
backward-compatible re-export shims.
"""
from . import helpers, jobs, plain

__all__ = ["helpers", "jobs", "plain"]
