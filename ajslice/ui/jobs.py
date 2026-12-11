"""Backward-compatibility shim — moved to ``ajslice.services.jobs`` in 1.7.2."""
import sys as _sys
from ..services import jobs as _impl

_sys.modules[__name__] = _impl
