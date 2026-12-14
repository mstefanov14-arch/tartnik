"""Backward-compatibility shim — moved to ``ajslice.services.helpers`` in 1.7.2."""
import sys as _sys
from ..services import helpers as _impl

_sys.modules[__name__] = _impl
