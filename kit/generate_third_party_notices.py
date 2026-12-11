#!/usr/bin/env python3
# Copyright 2026 Michael Stefanov
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Generate ``THIRD_PARTY_NOTICES.md`` from installed Python distributions and bundled components.

Usage:
    python kit/generate_third_party_notices.py
    python kit/generate_third_party_notices.py --out THIRD_PARTY_NOTICES.md
"""
from __future__ import annotations

import argparse
import re
import sys
from importlib import metadata
from pathlib import Path
from typing import Iterable, Optional

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ajslice import __version__ as AJSLICE_VERSION  # noqa: E402
from ajslice import appinfo as AI  # noqa: E402


_CURATED_CORE_FALLBACK: tuple[tuple[str, str, str], ...] = (
    ("casadi", "—", "GNU Lesser General Public License v3 or later (LGPL-3.0-or-later)"),
    ("ezdxf", "—", "MIT"),
    ("fast_simplification", "—", "MIT"),
    ("fonttools", "—", "MIT"),
    ("imageio-ffmpeg", "—", "BSD-2-Clause"),
    ("manifold3d", "—", "Apache-2.0"),
    ("matplotlib", "—", "Python Software Foundation License"),
    ("networkx", "—", "BSD-3-Clause"),
    ("numpy", "—", "BSD-3-Clause"),
    ("openpyxl", "—", "MIT"),
    ("pillow", "—", "MIT-CMU"),
    ("plotly", "—", "MIT"),
    ("pybamm", "—", "BSD-3-Clause"),
    ("PyOpenGL", "—", "BSD-3-Clause"),
    ("pyqtgraph", "—", "MIT"),
    ("PySide6_Essentials", "—", "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only"),
    ("rtree", "—", "MIT"),
    ("scikit-image", "—", "BSD-3-Clause"),
    ("scipy", "—", "BSD-3-Clause"),
    ("shapely", "—", "BSD-3-Clause"),
    ("shiboken6", "—", "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only"),
    ("trimesh", "—", "MIT"),
)


def _license_from_dist_files(dist: metadata.Distribution) -> Optional[str]:
    """Infer a concise license label from ``.dist-info/licenses/`` or ``LICENSE*`` when metadata omits it."""
    files = list(dist.files or ())
    candidates = []
    for f in files:
        s = str(f).replace("\\", "/")
        if (".dist-info/" in s or ".egg-info/" in s) and re.search(r"(LICEN[CS]E|COPYING)", Path(s).name, re.I):
            candidates.append((s, f))
    for rel, f in sorted(candidates):
        try:
            text = Path(dist.locate_file(f)).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        first_lines = " ".join(ln.strip() for ln in text.splitlines()[:8] if ln.strip())
        short_rel = rel.split("/", 1)[1] if "/" in rel else rel
        if re.search(r"BSD\s*3-Clause", first_lines, re.I):
            return f"BSD-3-Clause (from {short_rel})"
        if re.search(r"BSD\s*2-Clause", first_lines, re.I):
            return f"BSD-2-Clause (from {short_rel})"
        if re.search(r"Apache License.*2\.0", first_lines, re.I):
            return f"Apache-2.0 (from {short_rel})"
        if re.search(r"MIT License", first_lines, re.I):
            return f"MIT (from {short_rel})"
        if first_lines:
            return f"see {short_rel}"
    return None


def _declared_license(dist: metadata.Distribution) -> str:
    """Resolve SPDX / declared license from PEP 639 ``License-Expression``, ``License``, classifiers, or license files."""
    md = dist.metadata
    expr = (md.get("License-Expression") or "").strip()
    if expr:
        return expr

    lic = (md.get("License") or "").strip()
    classifiers = [
        c.split("::")[-1].strip()
        for c in (md.get_all("Classifier") or ())
        if c.startswith("License ::")
    ]
    if lic and lic.upper() != "UNKNOWN" and len(lic) <= 80 and "\n" not in lic:
        return lic

    specific_cls = [c for c in classifiers if c.lower() != "osi approved"]
    if specific_cls:
        suffix = " (full text in the metadata)" if (lic and lic.upper() != "UNKNOWN") else ""
        return "; ".join(specific_cls) + suffix

    file_lic = _license_from_dist_files(dist)
    if file_lic:
        return file_lic

    if classifiers:
        return "; ".join(classifiers)
    if lic and lic.upper() != "UNKNOWN":
        return "see the licence text"
    return "not stated in the package metadata [VERIFY]"


def collect_distributions(site_path: Optional[Path] = None) -> list[tuple[str, str, str]]:
    """Return sorted ``(package, version, license)`` rows for all installed third-party distributions."""
    dists = (
        metadata.distributions(path=[str(site_path)])
        if site_path is not None
        else metadata.distributions()
    )
    rows: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for d in dists:
        try:
            name = (d.metadata["Name"] or "").strip()
        except Exception:
            continue
        if not name:
            continue
        key = name.lower().replace("_", "-")
        if key in seen or key in ("ajslice", "tartnik"):
            continue
        seen.add(key)
        rows.append((name, d.version, _declared_license(d)))
    rows.sort(key=lambda r: r[0].lower())
    return rows


def _ffmpeg_notice_details() -> tuple[str, str, str]:
    """Return ``(exe_name, build_tag, flags)`` from the local ``imageio-ffmpeg`` binary if available."""
    exes = AI.ffmpeg_executables()
    if exes:
        info = AI.ffmpeg_info(exes[0])
        exe_name = info.get("file") or "ffmpeg-win-x86_64-v7.1.exe"
        build_tag = info.get("build") or "7.1-essentials_build-www.gyan.dev"
        flags = " ".join(
            f for f in ("--enable-gpl", "--enable-version3", "--enable-nonfree")
            if f in (info.get("configuration") or "")
        ) or "--enable-gpl --enable-version3"
        return exe_name, build_tag, flags
    return "ffmpeg-win-x86_64-v7.1.exe", "7.1-essentials_build-www.gyan.dev", "--enable-gpl --enable-version3"


def _md_cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", r"\|")


def render_notices_md(site_path: Optional[Path] = None) -> str:
    """Render ``THIRD_PARTY_NOTICES.md``."""
    rows = collect_distributions(site_path=site_path)
    used_fallback = False
    if not rows:
        rows = list(_CURATED_CORE_FALLBACK)
        used_fallback = True

    ff_file, ff_build, ff_flags = _ffmpeg_notice_details()

    if used_fallback:
        intro = (
            "This file records the third-party software components, fonts, icons, and runtime binaries used by "
            "**Tartnik** (`ajslice`). No third-party distributions were discovered in the active Python environment, "
            "so Section 1 lists the curated core and optional dependency groups."
        )
    else:
        intro = (
            "This file records the third-party software components, fonts, icons, and runtime binaries used by "
            f"**Tartnik** (`ajslice`). All Python distribution versions and licenses below were extracted "
            f"programmatically from installed `.dist-info/METADATA` and license files in the {AJSLICE_VERSION} "
            f"runtime environment ({len(rows)} distributions)."
        )

    lines: list[str] = [
        "# Third-Party Notices",
        "",
        "<!-- Generated by kit/generate_third_party_notices.py. -->",
        "",
        intro,
        "",
        "---",
        "",
        "## 1. Python Dependencies (Windows Bundle & Optional Extras)",
        "",
        "| Package | Version | License (from package metadata / license file) |",
        "|---|---|---|",
    ]
    for pkg, ver, lic in rows:
        lines.append(f"| {_md_cell(pkg)} | {_md_cell(ver)} | {_md_cell(lic)} |")

    lines += [
        "",
        "## 2. Bundled Fonts, Icons, and Runtime Components",
        "",
        "| Component | Location / Scope | License |",
        "|---|---|---|",
        "| Open Sans | `ajslice/gui/fonts/OFL_OpenSans.txt` | SIL Open Font License 1.1 (OFL-1.1) |",
        "| Source Code Pro | `ajslice/gui/fonts/OFL_SourceCodePro.txt` | SIL Open Font License 1.1 (OFL-1.1) |",
        "| Lucide Icons | `ajslice/gui/icons/LICENSE_lucide.txt` | ISC License (ISC) |",
        "| CPython Runtime | Windows portable bundle (`python/LICENSE.txt`) | Python Software Foundation License v2 (PSF-2.0) and bundled library notices |",
        "| Microsoft Visual C++ Runtime | Windows binary dependencies (`msvcp140*.dll`, `vcruntime140*.dll`, `concrt140.dll`) | Microsoft Visual C++ Redistributable license terms |",
        "| NSIS Installer Stub | `packaging/windows/installer.nsi` | zlib/libpng License |",
        "",
        "## 3. Copyleft & Binary Redistribution Notices (Windows Installer)",
        "",
        "### Qt / PySide6 (`PySide6-Essentials`, `shiboken6`)",
        "Qt and Qt for Python (`PySide6-Essentials`, `shiboken6`) are used under the **GNU Lesser General Public License v3** "
        "(`LGPL-3.0-only`). In the Windows portable package and installer, they are distributed unmodified as separate dynamic "
        "libraries (`python\\Lib\\site-packages\\PySide6\\*.dll`, `*.pyd`, and `shiboken6\\`) loaded at runtime; nothing is "
        "statically linked. Users may replace these libraries with their own compatible build of the same Qt/PySide6 version. "
        "Upstream source code is published by The Qt Company at <https://download.qt.io/official_releases/QtForPython/> and "
        "<https://code.qt.io>.",
        "",
        "### CasADi (`casadi`, `battery` extra)",
        "When the optional `battery` extra (`pybamm`) or the Windows bundle is used, `casadi` is included under the "
        "**GNU Lesser General Public License v3 or later** (`LGPL-3.0-or-later`) as separate dynamic libraries. "
        "Upstream source code is published at <https://github.com/casadi/casadi>.",
        "",
        "### FFmpeg (bundled inside `imageio-ffmpeg`)",
        f"`imageio-ffmpeg` (`BSD-2-Clause` Python wrapper) bundles a standalone executable (`{ff_file}`, build `{ff_build}`) "
        "invoked as an external subprocess only during video export (*Save as video*). That executable is free software licensed "
        f"under the **GNU General Public License v3 or later** (`GPL-3.0-or-later`, configured with `{ff_flags}`). "
        "Upstream source code is available via <https://ffmpeg.org/download.html> and the gyan.dev FFmpeg build archives.",
        "",
        "### Full License Texts in Binary Releases",
        "Every Windows portable archive and installer includes `LICENSE`, `THIRD_PARTY_NOTICES.md`, and `THIRD_PARTY_NOTICES.txt` "
        "containing the full verbatim license texts for all bundled packages, the SIL OFL 1.1 font texts, ISC icon notice, "
        "LGPL-3.0, and GPL-3.0.",
    ]
    return "\n".join(lines).rstrip() + "\n"


def _resolve_out(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO / p)


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="THIRD_PARTY_NOTICES.md",
                    help="output Markdown path (default: THIRD_PARTY_NOTICES.md)")
    ap.add_argument("--site-packages", default=None,
                    help="optional site-packages directory to inspect instead of the active Python environment")
    args = ap.parse_args(list(argv) if argv is not None else None)

    out_path = _resolve_out(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    site_path = Path(args.site_packages) if args.site_packages else None
    text = render_notices_md(site_path=site_path)
    out_path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out_path} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
