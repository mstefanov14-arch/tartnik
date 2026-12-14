"""python -m ajslice.gui — start the native desktop application.

v1.1 Phase 3 (G3): the optimizer runs in a spawned worker process (`ajslice.optimize.worker`); the spawn child imports
this module as `__mp_main__`, so everything stays under the `__main__` guard; `freeze_support()` is harmless here and
lets a frozen build start its workers too."""
import sys

from . import main

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main(sys.argv[1:]))
