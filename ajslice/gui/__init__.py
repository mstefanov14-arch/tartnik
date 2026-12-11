"""
ajslice.gui — the native desktop application (v0.8, process rule).

maintainer: "This should be a stand alone executable, not opening a streamhost for the UI, so merge our current
functionality and ideation, and combine it with the ideas from this prompt [docs/GUI_BRIEF_2026-10-30.md], to create a
cohesive UI INSIDE of the software package as an executable."

A Qt (PySide6) window — no local web server, no browser.  The computation is the same package the CLI uses
(`ajslice.pipeline`, `ajslice.services.helpers`, `ajslice.services.jobs`, `ajslice.generators`,
`ajslice.calibration`, `ajslice.library`); this package is presentation only.

Start:  python -m ajslice.gui        (the Windows package's Tartnik.exe runs exactly this, with pythonw — no console)

Layout of the package (one owner per file; see desktop GUI design notes):
  tokens.py      design tokens — colours (dark / light), type scale, spacing, radii, elevation       (frozen contract)
  icons.py       the icon set (Lucide, ISC licence, icons/LICENSE_lucide.txt) as tinted QIcons      (frozen contract)
  fonts/         Open Sans + Source Code Pro TTFs (SIL OFL 1.1, fonts/OFL_*.txt)                      (frozen contract)
  contracts.py   the Workspace API the application shell drives                                     (frozen contract)
  app.py …       the application shell, settings, inspector, dialogs, controller                    (module)
  workspace.py … the central workspace: 3D model / 3D build-up / 2D layer views, toolbar, strip    (module)
"""
from __future__ import annotations

__all__ = ["main"]


def main(argv=None) -> int:
    """Start the desktop application (imports Qt only when called)."""
    from .app import main as _main
    return _main(argv)
