"""
ajslice.gui.diagnostics — Help › Save diagnostics… (v1.1 Phase 3; docs/PLAN_v1.1.md D7).

A zip for a bug report, written to a folder the user picks, after the sheet has shown every file and its size:

    README.txt                what is inside and what is not
    log/ajslice_gui.log       the app log (and its rotated copies)
    versions.json             ajslice, Python, Qt / PySide6, numpy, scipy, shapely, trimesh, … and the preset table
    opengl.json               the OpenGL check (`view3d.gl_status`): version, renderer or why there is none
    settings.json             every setting and the active profile (its values and their provenance)
    last_plan_summary.json    the plan on screen: its summary (counts, times, flags) — no geometry
    last_optimizer_run.json   the last optimizer run: status, exit code, timings, its notes / reasons, the candidates'
                              names and scores, the worker's last log lines — no geometry

Model geometry — the STL and the plan's coordinates (`model/…`, `plan.json`) — only when "Include the model" is
ticked (off by default).  Paths inside the user's home folder are written as `~`.  Nothing is sent anywhere.
"""
from __future__ import annotations

import io
import json
import logging
import platform
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("ajslice.gui")

#: keys whose values are coordinates (dropped from the summaries unless the model is included)
GEOM_KEYS = {"xy", "base_xy", "centers", "center", "vertices", "bulges", "polygons", "polygon", "coords", "coordinates",
             "points", "geometry", "wkt", "wkb", "path_xy", "loc_mm", "where_xy", "outline", "sections", "faces"}
LIBS = ("numpy", "scipy", "shapely", "trimesh", "networkx", "skimage", "fast_simplification", "manifold3d",
        "pyqtgraph", "OpenGL", "imageio", "imageio_ffmpeg", "PIL")


# --------------------------------------------------------------------------- #
# redaction
# --------------------------------------------------------------------------- #
def _home_variants() -> list[str]:
    h = str(Path.home())
    out = {h, h.replace("\\", "/"), h.replace("/", "\\")}
    try:
        out.add(str(Path.home().resolve()))
    except Exception:
        pass
    return sorted((x for x in out if x and len(x) > 1), key=len, reverse=True)


def redact(text: str) -> str:
    """Every path inside the user's home folder → ~ (the user name never leaves the machine with the zip)."""
    s = str(text)
    for h in _home_variants():
        s = s.replace(h, "~")
    return s


def redact_obj(o: Any) -> Any:
    if isinstance(o, str):
        return redact(o)
    if isinstance(o, dict):
        return {redact(str(k)): redact_obj(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [redact_obj(v) for v in o]
    return o


def _coord_list(v: Any) -> bool:
    if not isinstance(v, (list, tuple)) or not v:
        return False
    first = v[0]
    return isinstance(first, (list, tuple)) and 2 <= len(first) <= 3 and all(isinstance(x, (int, float))
                                                                              for x in first)


def strip_geometry(o: Any) -> Any:
    """A summary without coordinates: GEOM_KEYS go, and so does any list of (x, y[, z]) pairs."""
    if isinstance(o, dict):
        return {k: strip_geometry(v) for k, v in o.items()
                if str(k).lower() not in GEOM_KEYS and not _coord_list(v)}
    if isinstance(o, (list, tuple)):
        return [strip_geometry(v) for v in o if not _coord_list(v)]
    return o


def _jsonable(o: Any) -> Any:
    from .project import to_jsonable
    return to_jsonable(o)


def _dump(o: Any) -> bytes:
    return json.dumps(redact_obj(_jsonable(o)), indent=1, ensure_ascii=False, default=str).encode("utf-8")


# --------------------------------------------------------------------------- #
# the parts
# --------------------------------------------------------------------------- #
def versions() -> dict:
    import ajslice
    d = {"ajslice": getattr(ajslice, "__version__", ""), "python": sys.version.split()[0],
         "python_build": platform.python_implementation() + " " + " ".join(platform.python_build()),
         "executable": sys.executable, "platform": platform.platform(), "machine": platform.machine(),
         "frozen": bool(getattr(sys, "frozen", False))}
    try:
        from PySide6 import __version__ as ps
        from PySide6.QtCore import qVersion
        d["Qt"], d["PySide6"] = qVersion(), ps
    except Exception:
        pass
    for m in LIBS:
        try:
            mod = __import__(m)
            d[m] = str(getattr(mod, "__version__", "") or "")
        except Exception:
            d[m] = None
    try:                                              # The appinfo when in this build (About uses it too)
        from .. import appinfo as AI
        d["build"] = AI.build_info()
        d["preset_table"] = AI.preset_table_info()
    except Exception:
        try:
            from .project import _preset_table_info
            d["preset_table"] = _preset_table_info()
        except Exception:
            pass
    return d


def opengl() -> dict:
    try:
        from . import view3d as V3
        st = V3.gl_status()
        from PySide6.QtGui import QGuiApplication
        return {"ok": bool(st.ok), "reason": st.reason, "version": st.version, "renderer": st.renderer,
                "qt_platform": QGuiApplication.platformName()}
    except Exception as exc:
        return {"ok": False, "reason": f"the check failed ({exc.__class__.__name__}: {exc})"}


def log_files() -> list[Path]:
    try:
        from . import app as A
        p = A.LOG_PATH or A.log_path()
    except Exception:
        return []
    p = Path(p)
    return [q for q in (p, p.with_name(p.name + ".1"), p.with_name(p.name + ".2")) if q.is_file()]


def settings_doc(win: Any) -> dict:
    from ..services import helpers as H
    from .undo import card_state, settings_state, size_state
    st = win.settings.state()
    prof = st.prof
    doc = {"settings": settings_state(win.settings), "size": size_state(win.model_card) if win.model is not None
           else None, "card": card_state(win.struct_card), "source": getattr(win, "_view", None)}
    if prof is not None:
        import dataclasses
        from ..model import profile_asdict
        p = profile_asdict(prof)
        p["user_supplied"] = list(p.get("user_supplied") or ())
        doc["active_profile"] = p
        from .settings import NUM
        prov = {}
        for f in NUM:
            try:
                prov[f] = list(H.field_provenance(prof, f))
            except Exception:
                pass
        doc["provenance"] = prov
    m = getattr(win, "model", None)
    if m is not None:
        o = m.origin if getattr(m, "unsaved", False) and m.origin is not None else m
        doc["model"] = {"name": getattr(o, "disp", ""), "path": str(getattr(o, "path", "")), "sha256": getattr(o, "sha", ""),
                        "optimized_design_in_memory": bool(getattr(m, "unsaved", False))}
    doc["project"] = {"path": str(win.project_path) if getattr(win, "project_path", None) else None,
                      "dirty": bool(win.g3_dirty()) if hasattr(win, "g3_dirty") else None}
    return doc


def plan_summary_doc(win: Any) -> Optional[dict]:
    ps = getattr(win, "ps", None)
    if ps is None:
        return None
    from ..services import helpers as H
    d = {"kind": ps.kind, "plan": ps.plan.name, "layers": int(ps.plan.n_layers),
         "features": int(ps.plan.predicted_features()),
         "layer_status": H.status_counts(ps.statuses) if ps.statuses else None,
         "errors": list(ps.errors or []), "optimized": None,
         "summary": strip_geometry(_jsonable(ps.summary or {}))}
    if ps.optimized:
        o = ps.optimized
        d["optimized"] = {"name": o.get("name"), "label": o.get("label"), "ops": o.get("ops"),
                          "unsaved": o.get("unsaved"), "dirty": o.get("dirty")}
    return d


def optimizer_doc(win: Any) -> Optional[dict]:
    sh = getattr(win, "_opt_sheet", None)
    if sh is None:
        return None
    job = sh.job if sh.job is not None else getattr(sh, "last_job", None)
    d: dict = {"params": getattr(sh, "_run_prm", None)}
    if job is not None:
        d.update(status=getattr(job, "status", None), in_process=bool(getattr(job, "in_process", False)),
                 note=getattr(job, "note", ""), exit_code=getattr(job, "exitcode", None),
                 error=getattr(job, "error", None), worker_error=getattr(job, "worker_error", None),
                 elapsed_s=job.elapsed_s() if hasattr(job, "elapsed_s") else None,
                 worker_started_s=getattr(job, "started_s", None), cancel_s=getattr(job, "cancel_s", None),
                 result_bytes=getattr(job, "result_bytes", None),
                 log_tail=job.log_tail(40) if hasattr(job, "log_tail") else [])
        res = job.result if getattr(job, "status", "") == "done" else None
        if isinstance(res, dict):
            raw = res.get("raw") if res.get("raw") is not None else []
            d["peak_rss_mb"] = res.get("peak_rss_mb")
            d["notes"] = [str(n) for n in (getattr(raw, "notes", None) or [])]
            from .optimizer import plain_reason
            d["reasons"] = [plain_reason(r) for r in (getattr(raw, "reasons", None) or [])]
            d["why"] = str(getattr(raw, "why", "") or "")
            d["suggestions"] = [str(x) for x in (getattr(raw, "suggestions", None) or [])]
            orig = getattr(raw, "original", None)
            if isinstance(orig, dict):
                d["original"] = strip_geometry(_jsonable(orig))
            cands = []
            for c, n in zip(list(raw), res.get("fail_layers") or []):
                m = getattr(c, "metrics", None)
                cands.append({"name": getattr(c, "name", ""), "intent": getattr(c, "intent", ""),
                              "fail_layers": None if n is None else int(n),   # 1.9: None = not counted
                              "ops": [getattr(r, "op", "") for r in (c.ops or [])],
                              "summaries": [getattr(r, "summary", "") for r in (c.ops or [])],
                              "warnings": [w for r in (c.ops or []) for w in (getattr(r, "warnings", None) or [])],
                              "metrics": strip_geometry(_jsonable(m)) if m is not None else None})
            d["candidates"] = cands
            d["env_reasons"] = [plain_reason(r) or getattr(r, "code", "") for r in (res.get("env_reasons") or [])]
    return d


def model_parts(win: Any) -> list[tuple[str, bytes]]:
    """The model geometry (only with "Include the model"): the model file (or the design's STL, in memory) and the
    plan with its coordinates."""
    out: list[tuple[str, bytes]] = []
    m = getattr(win, "model", None)
    if m is not None:
        p = Path(str(m.path))
        if not getattr(m, "unsaved", False) and p.is_file():
            out.append((f"model/{p.name}", p.read_bytes()))
        else:
            try:
                buf = io.BytesIO()
                m.mesh.export(buf, file_type="stl")
                out.append((f"model/{Path(str(m.disp)).stem}.stl", buf.getvalue()))
            except Exception:
                log.exception("diagnostics: the design mesh")
    ps = getattr(win, "ps", None)
    if ps is not None:
        from ..services import helpers as H
        out.append(("plan.json", redact(H.plan_to_json(ps.plan)).encode("utf-8")))
    return out


README = """ajslice diagnostics ({when})

For a bug report: the app's log, the versions, OpenGL, the settings and the active profile, the last plan's summary
and the last optimizer run's notes / reasons.  Paths inside your home folder are written as ~.
{model}
Nothing in this zip was sent anywhere; ajslice wrote it where you chose.
"""


def collect(win: Any, *, include_model: bool = False) -> list[tuple[str, bytes]]:
    """[(name in the zip, bytes)] — what Save diagnostics… writes (the sheet lists it with the sizes first)."""
    parts: list[tuple[str, bytes]] = []
    when = time.strftime("%Y-%m-%d %H:%M:%S")
    mtxt = ("The model IS included (you ticked it): model/… is the mesh, plan.json the plan with its coordinates."
            if include_model else "No model geometry: the STL and the plan's coordinates are left out (\"Include the "
                                  "model\" was off); the summaries below carry counts and times only.")
    parts.append(("README.txt", README.format(when=when, model=mtxt).encode("utf-8")))
    for f in log_files():
        try:
            parts.append((f"log/{f.name}", redact(f.read_text(encoding="utf-8", errors="replace")).encode("utf-8")))
        except OSError:
            pass
    parts.append(("versions.json", _dump(versions())))
    parts.append(("opengl.json", _dump(opengl())))
    try:
        parts.append(("settings.json", _dump(settings_doc(win))))
    except Exception as exc:
        log.exception("diagnostics: settings")
        parts.append(("settings.json", _dump({"error": f"{exc.__class__.__name__}: {exc}"})))
    for name, fn in (("last_plan_summary.json", plan_summary_doc), ("last_optimizer_run.json", optimizer_doc)):
        try:
            d = fn(win)
        except Exception as exc:
            log.exception("diagnostics: %s", name)
            d = {"error": f"{exc.__class__.__name__}: {exc}"}
        if d is not None:
            parts.append((name, _dump(d)))
    if include_model:
        parts += model_parts(win)
    return parts


def write_zip(folder: Path, parts: list[tuple[str, bytes]], stem: Optional[str] = None) -> Path:
    """`ajslice_diagnostics_<time>.zip` in `folder` — never over an existing file (a -2, -3 … suffix)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = stem or f"ajslice_diagnostics_{time.strftime('%Y%m%d-%H%M%S')}"
    p = folder / f"{stem}.zip"
    i = 2
    while p.exists():
        p = folder / f"{stem}-{i}.zip"
        i += 1
    with zipfile.ZipFile(p, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, blob in parts:
            z.writestr(name, blob)
    return p


def fmt_size(n: int) -> str:
    if n < 1024:
        return f"{n:,} B"
    if n < 1024 ** 2:
        return f"{n / 1024:,.1f} KB"
    return f"{n / 1024 ** 2:,.1f} MB"


# --------------------------------------------------------------------------- #
# the sheet
# --------------------------------------------------------------------------- #
def _sheet_class():
    from PySide6.QtWidgets import QCheckBox, QGridLayout, QVBoxLayout, QWidget
    from .sheets import Sheet
    from .widgets import Button, clear_layout, label, overline

    class DiagnosticsSheet(Sheet):
        """The files and their sizes first; "Include the model" (off); Save diagnostics… asks for a folder."""

        def __init__(self, host, *, win: Any) -> None:
            super().__init__(host, "Save diagnostics", width=700,
                             subtitle="A zip for a bug report — you see every file before it is written; nothing is "
                                      "sent anywhere.")
            self.win = win
            self.parts: list = []
            self.include = QCheckBox("Include the model")          # v1.3: ≤ 6 words; the rest: tooltip
            self.include.setChecked(False)
            self.include.setToolTip("The STL and the plan's coordinates. Off by default: the zip then holds no "
                                    "geometry — counts, times and settings only.")
            self.include.toggled.connect(lambda _on: self.refresh())
            self.body.addWidget(self.include)
            # v1.3 fix round (2026-11-07): the note is the file list's heading's tooltip (no line of its own)
            files_head = overline("Files in the zip")
            files_head.setToolTip("Paths inside your home folder are written as ~.")
            self.body.addWidget(files_head)
            box = QWidget()
            self.grid = QGridLayout(box)
            self.grid.setContentsMargins(0, 0, 0, 0)
            self.grid.setHorizontalSpacing(16)
            self.grid.setVerticalSpacing(3)
            self.body.addWidget(box)
            self.total = label("", "muted")
            self.body.addWidget(self.total)
            self.result = label("", "caption", wrap=True)
            self.result.hide()
            self.body.addWidget(self.result)
            foot = self.use_footer()
            foot.addStretch(1)
            cancel = Button("Cancel", "secondary")
            cancel.clicked.connect(self.close_sheet)
            foot.addWidget(cancel)
            self.save = Button("Save diagnostics…", "primary", icon_name="download",
                               tooltip="Pick a folder — ajslice_diagnostics_<time>.zip is written there.")
            self.save.clicked.connect(self.save_zip)
            foot.addWidget(self.save)

        def refresh(self) -> None:
            self.parts = collect(self.win, include_model=self.include.isChecked())
            clear_layout(self.grid)
            for i, (name, blob) in enumerate(self.parts):
                nm, sz = label(name, "code"), label(fmt_size(len(blob)), "muted")
                for w in (nm, sz):                     # v1.3 fix round (2026-11-07): the zip's file list is data
                    w.setProperty("uiText", "data")
                self.grid.addWidget(nm, i, 0)
                self.grid.addWidget(sz, i, 1)
            self.grid.setColumnStretch(0, 1)
            n = sum(len(b) for _, b in self.parts)
            self.total.setText(f"{len(self.parts)} files · {fmt_size(n)} before compression")
            self.result.hide()

        def save_zip(self) -> Optional[Path]:
            w = self.win
            d = w.dialogs.folder("Folder for the diagnostics zip", w._start_dir("diagnostics"))
            if not d:
                return None
            try:
                p = write_zip(Path(d), self.parts)
            except Exception as exc:
                w.toast("fail", f"Could not write the diagnostics: {exc}")
                return None
            w.prefs.set_last_dir("diagnostics", p.parent)
            self.result.setText(f"Wrote {p.name} ({fmt_size(p.stat().st_size)}).")
            self.result.show()
            w.toast("ok", f"Saved {p.name}", folder=p)
            self.close_sheet()
            return p

    return DiagnosticsSheet


_SHEET = None


def DiagnosticsSheet(host, *, win: Any):                 # noqa: N802 — a class factory (Qt imported lazily)
    global _SHEET
    if _SHEET is None:
        _SHEET = _sheet_class()
    return _SHEET(host, win=win)


__all__ = ["collect", "write_zip", "redact", "strip_geometry", "versions", "opengl", "DiagnosticsSheet", "GEOM_KEYS"]
