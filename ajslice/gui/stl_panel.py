"""
ajslice.gui.stl_panel — the *Model & size* card of the STL workflow (v0.8, module).

Upload → suggestion → estimate → confirm → progress → result, as the Streamlit `mode_stl` did it: the model facts
(`H.mesh_preview_info`, `H.overhang_preview`), the size from a target height (µm) / a scale (×) / a box (µm, + scale
height separately) with the suggestion pre-filled (`H.suggest_for`, `H.fit_for`), *Use the suggestion*, the
below-minimum-size line (`H.below_min_size`), the why-this-size notes, the survive fraction and the command name
(`H.safe_name`, `validate_name`).

The size rules are the Streamlit ones, line for line (`_prefill_size`, `_apply_suggestion`, `_size_typed`, the
from-the-suggestion exact scale, the order in which mode / suggestion / height / scale decide the size): the same
inputs make the same request — and `request_key()` the same cache key (+ v0.8's `edge`).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from ..progress import LAYER_CONFIRM, SECONDS_CONFIRM
from ..rules.constraints import validate_name
from ..services import helpers as H
from ..services import jobs as J
from . import adapters as A
from . import tokens as T
from .widgets import (Button, Card, CollapsibleSection, CurrentStack, IconButton, InfoButton, KeyValueList, NumberField,
                      ParamRow, SegmentedControl, StatusLine, label, must_read, overline, set_prop)

SP = T.SPACE

FIT_HELP = ("Size-to-fit: the largest scale at which the model is no wider (X), deeper (Y) or taller (Z) than "
            "the limits you give — any one or more; blank = no limit. One uniform factor unless 'Scale height "
            "separately' is ticked. CLI: --max-width / --max-depth / --max-height.")
SEP_HELP = ("Flat parts (e.g. the coasters, 182 : 1 wide to tall): X and Y fit the width / depth limits with ONE factor "
            "(the pattern is never stretched in-plane); Z gets its own — exactly the height limit. "
            "Slopes change with it, and every angle check runs on the part as it will print. CLI: --separate-height.")
SIZE_ITEMS = [("height", "Height", None, "Target height (µm): uniform scale of the file as loaded"),
              ("scale", "Scale ×", None, "Scale factor (×) of the file as loaded"),
              ("fit", "Fit in a box", None, FIT_HELP)]


@dataclass
class ModelState:
    """The mesh AS LOADED (shared, never modified: every pipeline function works on a copy)."""
    path: Path
    disp: str
    sha: str
    mesh: Any
    info: Any                       # H.MeshPreview
    ov: Optional[dict] = None       # H.overhang_preview for ov_crit
    ov_crit: Optional[float] = None
    # v1.1 A1: an optimized design held in memory (Use this design) — nothing on disk until Export
    unsaved: bool = False
    origin: Any = None              # the ModelState the optimizer redesigned (re-run uses it)
    candidate: Any = None           # the contracts.Candidate it came from
    saved_to: Optional[str] = None  # v1.1 (G2): where Export wrote the design's STL (None: no file exists yet)
    design: Optional[dict] = None   # v1.1 fix round (F2): an STL ajslice exported — its header {"version", "name", "text"}
    # v1.6 work-package (D8): a model turned with *Turn it* — held in memory, the file never changes. `pose` is the turn from the
    # file as loaded (`orient.Pose`), `source_path` the file, `file_model` the ModelState as loaded (Undo returns to it)
    pose: Any = None
    source_path: Optional[Path] = None
    file_model: Any = None


UNSAVED_TEXT = "Optimized design — not saved"


def layer_built(model: Any) -> bool:
    """v1.5 (B2): the model is an optimized design built from its layers — held in memory (`candidate`) or the STL
    Tartnik exported for one (`design`, its header): every step down of its mesh is a flat ledge, so the share of
    faces below the critical angle is not shown for it."""
    return getattr(model, "candidate", None) is not None or bool(getattr(model, "design", None))


def unsaved_name(disp: str) -> str:
    """The name of a design that has no file yet: without an extension (v1.1 G2 — "<name>.stl" read as if a file
    existed)."""
    return Path(str(disp)).stem if Path(str(disp)).suffix.lower() in (".stl", ".3mf", ".obj", ".ply", ".off") \
        else str(disp)


def model_file_line(model: Any) -> tuple[str, str]:
    """(text, tooltip) of the model card's file line: the file and its hash; an unsaved design: its name without an
    extension + "not saved"; once Export wrote its STL: "<name>.stl · saved"."""
    if getattr(model, "unsaved", False):
        name = unsaved_name(model.disp)
        if getattr(model, "saved_to", None):
            return (f"{name}.stl  ·  saved",
                    f"Export wrote the design's STL: {model.saved_to}. The original file is unchanged.")
        return (f"{name}  ·  {UNSAVED_TEXT}",
                "The optimizer's design, held in memory — no file exists yet. Export (Ctrl+E) writes its .lsp, bands, "
                "summary, plan.json and STL. The original file is unchanged.")
    pose = getattr(model, "pose", None)
    if pose is not None:                                # v1.6 work-package: a turned model says so on its file line
        return (f"{model.disp}  ·  turned {turn_words(pose)}",
                f"{getattr(model, 'source_path', None) or model.path}\n{TURNED_TIP}")
    # v1.4 (R16): the file's name only; its path and hash are the tooltip (and in the summary file)
    return f"{model.disp}", f"{model.path}\nsha256 {model.sha}"


def um3(ex_mm) -> str:
    """v1.4 (R15): three lengths given in mm, said in µm ("812.8 × 60 × 400 µm", "20,000 × 20,000 × 1,000 µm")."""
    def one(v: float) -> str:
        u = float(v) * 1000.0
        return f"{u:,.0f}" if abs(u) >= 1000.0 else f"{u:.4g}"
    return " × ".join(one(v) for v in ex_mm) + " µm"


def memory_model(mesh: Any, disp: str, *, origin: Any = None, candidate: Any = None) -> ModelState:
    """A ModelState for a mesh that lives only in memory (v1.1 A1): its hash from the vertices and faces, its path a
    name only (never read or written); the name carries no file extension (v1.1 G2)."""
    disp = unsaved_name(disp)
    import numpy as np
    v = np.ascontiguousarray(np.asarray(mesh.vertices, dtype=np.float64))
    f = np.ascontiguousarray(np.asarray(mesh.faces, dtype=np.int64))
    sha = H.sha256_bytes(v.tobytes() + f.tobytes())
    return ModelState(path=Path(disp), disp=disp, sha=sha, mesh=mesh, info=H.mesh_preview_info(mesh, disp),
                      unsaved=True, origin=origin, candidate=candidate)


@dataclass
class SizeChoice:
    height_mm: Optional[float]
    scale: Optional[float]
    z_scale: Optional[float]
    from_sugg: bool
    fit: Any = None
    fit_err: Optional[str] = None


def load_model(path: str) -> ModelState:
    """Read a mesh file (background): bytes → sha256, `io.stl.load_mesh`, `H.mesh_preview_info`."""
    from ..io.stl import load_mesh
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"not a file: {p}")
    data = p.read_bytes()
    sha = H.sha256_bytes(data)
    mesh = load_mesh(p)
    return ModelState(path=p, disp=p.name, sha=sha, mesh=mesh, info=H.mesh_preview_info(mesh, p.name),
                      design=design_of(data))


def pct_text(fraction: float) -> str:
    """v1.6 work-package (G8): a share as lab-mates read it — "15 %", "0.4 %" under 1 %, "none" at 0."""
    f = float(fraction or 0.0) * 100.0
    if f <= 0.0:
        return "none"
    return f"{f:.1f} %" if f < 1.0 else f"{f:.0f} %"


def flat_share_text(fraction: float, crit: float) -> str:
    """v1.6 work-package (G8): "15 % of the surface is too flat to print (below 40°)"."""
    if float(fraction or 0.0) <= 0.0:
        return f"no part of the surface is too flat to print (below {crit:g}°)"
    return f"{pct_text(fraction)} of the surface is too flat to print (below {crit:g}°)"


def design_of(data: bytes) -> Optional[dict]:
    """The header of an STL ajslice exported ("ajslice <version> optimized design <name>"), else None (v1.1 fix round,
    F2: a reopened export is an optimized design — the app does not offer to optimize it again)."""
    try:
        from ..optimize.stack import read_design_header
    except ImportError:                                  # pragma: no cover
        return None
    return read_design_header(bytes(data[:80])) if data and len(data) >= 84 else None


# --------------------------------------------------------------------------- #
# v1.6 work-package (D8): another way up — one line and *Turn it* in the Size step (`ajslice.orient`); never applied by itself
# --------------------------------------------------------------------------- #
TURNED_TIP = ("Turned in Tartnik only — the file is unchanged, and Export writes the turned print. Undo (Ctrl+Z) turns "
              "it back.")
NO_BETTER_TEXT = "No better way up found."


def turn_words(pose: Any) -> str:
    """The turn in a few plain words: "90° about X (+Y side down)", "upside down", "35° onto another face"."""
    if pose is None or pose.is_as_loaded():
        return "as loaded"
    if pose.angle_deg > 180.0 - 1e-6:
        return "upside down"
    short = pose.short()
    if short.endswith((" about X", " about Y")):
        t = pose.text()
        return t[len("turned "):] if t.startswith("turned ") else short
    return f"{short.split(' about ')[0]} onto another face"


def compose_pose(model: Any, pose: Any) -> Any:
    """The turn from the FILE as loaded that `pose` (found on `model`, maybe already turned) amounts to: the file
    direction that ends up down."""
    from ..orient import Pose
    first = getattr(model, "pose", None)
    if first is None:
        return pose
    import numpy as np
    r = np.asarray(first.matrix(), dtype=float)[:3, :3]
    return Pose(tuple(float(v) for v in r.T @ pose.d), pose.source)


def turned_model(model: Any, pose: Any) -> Any:
    """`model` turned by `pose` (a turn of the model on screen): a ModelState held in memory, turned from its file as
    loaded — nothing is written. Its hash is the file's and the turn's (the caches tell the two apart); its path is no
    file, so nothing can slice the file unturned under its name; `source_path` is the file. Turning back to the file's
    own way up gives the as-loaded ModelState itself."""
    base = getattr(model, "file_model", None) or model
    total = compose_pose(model, pose)
    if total.is_as_loaded():
        return base
    mesh = total.apply(base.mesh)
    d = ",".join(f"{v:.9f}" for v in total.d)
    sha = H.sha256_bytes(f"{base.sha}|turned|{d}".encode("utf-8"))
    src = Path(base.path)
    return ModelState(path=src.with_name(f"{src.name} (turned)"), disp=base.disp, sha=sha, mesh=mesh,
                      info=H.mesh_preview_info(mesh, base.disp), pose=total, source_path=src, file_model=base)


def orient_check(mesh: Any, prof: Any, scale: float, confirm: bool = True, cancel_token: Any = None) -> Any:
    """Background: `orient.suggest` at the size on screen (one uniform scale), the confirming slices serial and below
    the slice confirmation limit (above it the answer is the mesh score only). `cancel_token` (the background job's
    own token) is checked between the ways up, so a stopped or superseded check slices no further one."""
    from .. import orient as O
    return O.suggest(mesh, prof, scale=float(scale), confirm=confirm, layer_limit=LAYER_CONFIRM,
                     not_confirmed_reason="too big to slice without asking", cancel=cancel_token)


def orient_line(sug: Any) -> tuple[str, str]:
    """(kind, text) of the Size step's line — one line, ≤ 100 characters, "(est.)" on our numbers."""
    if sug is None or sug.pose is None:
        return "info", NO_BETTER_TEXT
    w = turn_words(sug.pose)
    b, a = sug.best, sug.as_loaded
    if b is None or a is None:
        return "info", f"Turned {w} may print better: less surface too flat (est., not sliced)"
    if b.fail < a.fail:
        text = f"Turned {w}: {b.fail:,} of {b.n_layers:,} layers fail (now {a.fail:,})"
    else:
        text = f"Turned {w}: {b.warn:,} of {b.n_layers:,} layers warn (now {a.warn:,})"
    # v1.6.0 (UI review UI-17): the scale stays, so the height changes with the turn — say the new height
    h = _height_um(sug)
    if h > 0 and len(text) + len(f", {h:,.0f} µm tall (est.)") <= 100:
        return "ok", text + f", {h:,.0f} µm tall (est.)"
    return "ok", text + " (est.)"


def orient_tip(sug: Any, scale: float) -> str:
    """The line's tooltip: what was compared, how, and what Turn it does (plain words; "(est.)" for our numbers)."""
    if sug is None:
        return ""
    lines = []
    if sug.pose is not None:
        lines.append(f"{sug.pose.text()[0].upper()}{sug.pose.text()[1:]}.")
        if sug.best is not None and sug.as_loaded is not None:
            b, a = sug.best, sug.as_loaded
            lines.append(f"Checked by slicing both ways up at the same size (×{scale:.4g}) with the default settings: "
                         f"{b.fail:,} of {b.n_layers:,} layers fail and {b.warn:,} warn this way, {a.fail:,} of "
                         f"{a.n_layers:,} fail and {a.warn:,} warn as it is now (est.).")
        else:
            lines.append(f"Less of its surface is too flat to print this way up (est.); {A.ui_marks(sug.reason)}.")
        lines.append(f"Turn it turns the model in Tartnik — the scale stays the same, so the part is "
                     f"{_height_um(sug):,.1f} µm tall this way up. The file is unchanged; Undo (Ctrl+Z) turns it back.")
    else:
        lines.append(A.ui_marks(sug.reason[:1].upper() + sug.reason[1:]) + "." if sug.reason else NO_BETTER_TEXT)
    lines += [A.ui_marks(n) for n in sug.notes]
    return "\n".join(lines)


def _height_um(sug: Any) -> float:
    """The part's height the suggested way up (µm, from the scores)."""
    for s in sug.scores:
        if s.pose == sug.pose:
            return float(s.height_um)
    return 0.0


def request_key(model: ModelState, st, prof_key: str, size: SizeChoice, name: str) -> tuple:
    """The Streamlit slice key (key[1] = the file hash) + v0.8's fill edge appended last."""
    return ("stl", model.sha, prof_key, size.height_mm, size.scale, int(st.passes), st.cal, name,
            bool(st.square_fillets), bool(st.outline_only), size.z_scale, str(st.thin), str(st.order), str(st.growth),
            str(st.edge))


class ModelSizeCard(Card):
    """Model facts + size + name; the window feeds it the suggestion and the estimate."""

    changed = Signal()                 # any size / name / survive edit
    surviveChanged = Signal()          # the suggestion must be recomputed

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("Model & size", parent=parent)
        self.collapse_btn = IconButton("chevron-up", "Fold the card", size=14)
        self.collapse_btn.clicked.connect(lambda: self.set_collapsed(not self._collapsed))
        self.add_head_widget(self.collapse_btn)
        self.file_line = label("", "code", wrap=True)
        self.body.addWidget(self.file_line)
        self.folded = label("", "caption", wrap=True)
        self.folded.hide()
        self.body.addWidget(self.folded)
        self.content = QWidget()
        cl = QVBoxLayout(self.content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(SP["sm"])
        self.body.addWidget(self.content)
        self.loading = StatusLine("info", "")
        self.loading.hide()
        cl.addWidget(self.loading)
        self.facts = KeyValueList(label_w=104)
        cl.addWidget(self.facts)
        cl.addSpacing(4)
        cl.addWidget(overline("Size"))
        self.mode = SegmentedControl(SIZE_ITEMS, current="height", stretch=True, shrink=True)
        self.mode.changed.connect(self._mode_picked)
        cl.addWidget(self.mode)
        self.stack = CurrentStack()
        # height
        hw = QWidget()
        hl = QVBoxLayout(hw)
        hl.setContentsMargins(0, 0, 0, 0)
        self.height = NumberField(minimum=0.1, maximum=1.0e6, step=10.0, decimals=2, optional=True,
                                  placeholder="as-is", unit="µm")
        self.height.valueEdited.connect(lambda _v: self._typed("height"))
        hl.addWidget(ParamRow("height_um", "Target height", self.height, field_w=132,
                              help_text="Uniform scale of the file as loaded; blank = the file size as-is."))
        self.stack.addWidget(hw)
        # scale
        sw = QWidget()
        sl = QVBoxLayout(sw)
        sl.setContentsMargins(0, 0, 0, 0)
        self.scale = NumberField(minimum=1e-6, maximum=1.0e6, step=0.001, decimals=6, optional=True,
                                 placeholder="1 (as-is)", unit="×")
        self.scale.valueEdited.connect(lambda _v: self._typed("scale"))
        sl.addWidget(ParamRow("scale_x", "Scale factor", self.scale, field_w=132,
                              help_text="× the file as loaded; blank = 1, as-is."))
        self.stack.addWidget(sw)
        # fit in a box
        fw = QWidget()
        fl = QVBoxLayout(fw)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(4)
        self.fit_w = NumberField(minimum=0.1, maximum=1.0e7, step=100.0, decimals=2, optional=True, placeholder="—",
                                 unit="µm")
        self.fit_d = NumberField(minimum=0.1, maximum=1.0e7, step=100.0, decimals=2, optional=True, placeholder="—",
                                 unit="µm")
        self.fit_h = NumberField(minimum=0.1, maximum=1.0e7, step=10.0, decimals=2, optional=True, placeholder="—",
                                 unit="µm")
        for key, text, f in (("fit_w", "Max width X", self.fit_w), ("fit_d", "Max depth Y", self.fit_d),
                             ("fit_h", "Max height Z", self.fit_h)):
            f.valueEdited.connect(lambda _v: self._typed("fit"))
            fl.addWidget(ParamRow(key, text, f, field_w=132, help_text=FIT_HELP))
        self.fit_sep = QCheckBox("Scale height separately (flat parts)")
        self.fit_sep.setToolTip(SEP_HELP)
        self.fit_sep.toggled.connect(lambda _on: self._typed("fit"))
        sep_w = QWidget()
        swl = QHBoxLayout(sep_w)
        swl.setContentsMargins(12, 0, 0, 0)
        swl.addWidget(self.fit_sep)
        fl.addWidget(sep_w)
        self.fit_line = StatusLine("info", "", small=True)
        fl.addWidget(self.fit_line)
        self.stack.addWidget(fw)
        cl.addWidget(self.stack)
        # v1.1 fix round 2 (F4, QA2 defect 1): a reopened ajslice design opens at its own size — said in one line
        self.design_line = StatusLine("info", "")
        self.design_line.hide()
        self._design_h_um: Optional[float] = None
        cl.addWidget(self.design_line)
        # suggestion
        self.sugg = StatusLine("info", "")
        # QA v1.0 p7: the suggestion's values stay on the card, its method / in use / why / print time sit behind ⓘ
        self.sugg_info = InfoButton("How the size is suggested")
        srow = QWidget()
        srl = QHBoxLayout(srow)
        srl.setContentsMargins(0, 0, 0, 0)
        srl.setSpacing(2)
        srl.addWidget(self.sugg, 1)
        srl.addWidget(self.sugg_info, 0, Qt.AlignmentFlag.AlignTop)
        self.sugg_row = srow
        cl.addWidget(srow)
        self.use_sugg = Button("Use the suggestion", "secondary", icon_name="ruler")
        self.use_sugg.clicked.connect(self._use_suggestion)
        cl.addWidget(self.use_sugg, 0, Qt.AlignmentFlag.AlignLeft)
        self.in_use = must_read(label("", "caption", wrap=True))       # v1.6 work-package (G12)
        cl.addWidget(self.in_use)
        self.low = StatusLine("warn", "")
        cl.addWidget(self.low)
        self.why = label("", "caption", wrap=True, rich=True)
        cl.addWidget(self.why)
        # v1.6 work-package (D8): another way up — one line and *Turn it*; nothing changes until it is clicked
        self.orient_row = QWidget()
        orl = QVBoxLayout(self.orient_row)
        orl.setContentsMargins(0, 0, 0, 0)
        orl.setSpacing(4)
        self.orient_line = StatusLine("info", "", small=True)
        orl.addWidget(self.orient_line)
        self.turn_btn = Button("Turn it", "secondary", icon_name="rotate-3d")
        self.turn_btn.clicked.connect(self._turn_clicked)
        orl.addWidget(self.turn_btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.orient_row.hide()
        cl.addWidget(self.orient_row)
        from .tasks import Background
        self._orient_bg = Background(self, max_workers=1)
        self._orient_key: Optional[tuple] = None
        self._orient: Any = None
        self._orient_scale: Optional[float] = None
        # options
        self.opts = CollapsibleSection("Details", expanded=False, key="size_opts")
        self.name = QLineEdit()
        self.name.setToolTip("The AutoCAD command and the file names: no spaces, no leading digit.")
        self.name.textEdited.connect(self._name_edited)
        nr = ParamRow("name", "Command / file name", self.name, field_w=0,
                      help_text="The AutoCAD command and the file names: no spaces, no leading digit.")
        self.name_row = nr
        self.opts.body.addWidget(nr)
        self.name_msg = must_read(label("", "caption", wrap=True))     # v1.6 work-package (G12)
        self.name_msg.setProperty("status", "fail")
        self.name_msg.hide()
        self.opts.body.addWidget(self.name_msg)
        self.survive = NumberField(minimum=0.5, maximum=1.0, step=0.01, decimals=2, value=0.95)
        self.survive.valueEdited.connect(lambda _v: self.surviveChanged.emit())
        self.opts.body.addWidget(ParamRow("survive", "Surviving area fraction", self.survive, field_w=104,
                                          help_text="The suggestion is the smallest uniform scale at which at least "
                                                    "this fraction of the slice-contour area survives the minimum-trace "
                                                    "filter (default 95 %)."))
        self.notes = QVBoxLayout()
        self.notes.setSpacing(2)
        self.opts.body.addLayout(self.notes)
        cl.addWidget(self.opts)
        for f in (self.height, self.scale, self.fit_w, self.fit_d, self.fit_h, self.survive):
            f.validityChanged.connect(lambda _ok, _m: self.changed.emit())     # the gate re-reads the size (QA #5)
        # state (the Streamlit session keys)
        self.size_src = "suggestion"
        self._prefill_key = None
        self._prefill_sha = None
        self._prefill_s: Optional[float] = None
        self._sug: dict = {}
        self._est: dict = {}
        self._name_sha: Optional[str] = None
        self._collapsed = False
        self.model: Optional[ModelState] = None

    # ------------------------------------------------------------------ model
    def set_loading(self, text: str) -> None:
        self.loading.set("info", A.esc(text))
        self.loading.setVisible(bool(text))

    def set_model(self, model: ModelState) -> None:
        self.model = model
        self._orient_clear()                            # v1.6 work-package: the way-up line is per model and size
        self.set_title("Model & size")
        self.design_line.hide()                         # v1.1 fix round 2 (F4): `open_design` shows it for a design
        self._design_h_um = None
        text, tip = model_file_line(model)              # v1.1 A1 / G2: an unsaved design has no file name yet
        self.file_line.setText(text)
        self.file_line.setToolTip(tip)
        if self._name_sha != model.sha:                    # Streamlit: a name widget per file hash
            self._name_sha = model.sha
            self.name.setText(H.safe_name(Path(model.disp).stem))
            self._check_name()
        self.set_collapsed(False)

    def mark_saved(self, path: Optional[str]) -> None:
        """v1.1 (G2): Export wrote the design's STL — the file line names it now."""
        m = self.model
        if m is None or not getattr(m, "unsaved", False):
            return
        m.saved_to = str(path) if path else None
        text, tip = model_file_line(m)
        self.file_line.setText(text)
        self.file_line.setToolTip(tip)

    def set_facts(self, model: ModelState, crit: float, scale_eff: Optional[float]) -> None:
        info, ov = model.info, model.ov or {}
        ex = info.extents_mm
        self.facts.clear()
        # v1.4 (R15): µm, as every length the app shows (the file's numbers are read as mm — the tooltip)
        self.facts.add("Extents as loaded", um3(ex),
                       tooltip=f"The file's own numbers, read as mm: {ex[0]:.4g} × {ex[1]:.4g} × {ex[2]:.4g}")
        if scale_eff:
            um = [v * scale_eff * 1000.0 for v in ex]
            self.facts.add("After the size", f"{um[0]:,.1f} × {um[1]:,.1f} × {um[2]:,.1f} µm",
                           tooltip=f"×{scale_eff:.4g} of the file as loaded")
        self.facts.add("Faces", f"{info.n_faces:,} · vertices {info.n_vertices:,}",       # v1.4 (R16): in words
                       tooltip="The mesh's triangles (faces) and their corners (vertices) — the file's level of "
                               "detail.")
        comp = f", {info.n_components} component(s)" if info.n_components is not None else ""
        self.facts.add("Watertight", ("yes" if info.watertight else "no") + comp
                       + ("" if info.watertight else " — the slicer repairs what it can"), mono=False,
                       tooltip="A closed surface with no holes, so every layer has a clean outline. Components: the "
                               "separate bodies in the file.")
        if ov and layer_built(model):
            # v1.5 (B2): a design built from layers has a flat ledge under every step — a share of its faces "below the
            # critical angle" says nothing; its own slice judges every layer
            self.facts.add(f"Below {crit:g}°", "not measured — built from layers", mono=False,
                           tooltip="This design is built from its layers, so every step down reads as a flat face. "
                                   "Its own slice checks each layer against the critical angle instead.")
        elif ov:
            sev = "fail" if ov["fraction"] > ov.get("fail_fraction", 0.01) else ("warn" if ov["fraction"] > 0 else "ok")
            self.facts.add("Too flat to print", f"{pct_text(ov['fraction'])} of the surface (below {crit:g}°), "
                           f"{ov['n_below']:,} faces",                    # v1.6 work-package (G8): with its noun
                           tooltip=f"Faces below the critical angle (red in the model view): limit "
                                   f"{ov.get('fail_fraction', 0.01):.0%} (est.). Source: {ov.get('source')}",
                           sev=sev)
            if not str(ov.get("source", "")).startswith("slicer.overhang.mesh_overhang"):
                self.facts.add("Source", str(ov["source"]), mono=False)
        self.folded.setText(self.folded_line(crit, scale_eff))
        self.folded.setToolTip(self.facts_line(crit, scale_eff))

    def folded_line(self, crit: float, scale_eff: Optional[float]) -> str:
        """v1.0 (critical information only): the folded card's line — the size and the share below the critical
        angle; the whole facts line is its tooltip."""
        m = self.model
        if m is None:
            return ""
        info, ov = m.info, m.ov or {}
        ex = info.extents_mm
        size = (" × ".join(f"{v * scale_eff * 1000.0:,.1f}" for v in ex) + " µm") if scale_eff else um3(ex)
        # v1.6 work-package (G8): the share with its noun, short enough for one line of the folded card ("15 % of the surface
        # below 40°"); the facts row and this line's tooltip say "too flat to print"
        frac = f" · {pct_text(ov['fraction'])} of the surface below {crit:g}°" if ov and not layer_built(m) else ""
        return size + frac

    def facts_line(self, crit: float, scale_eff: Optional[float]) -> str:
        """The facts in one line, once the result of these inputs is on screen (Streamlit `_facts_line`)."""
        m = self.model
        if m is None:
            return ""
        info, ov = m.info, m.ov or {}
        ex = info.extents_mm
        um = (" → " + " × ".join(f"{v * scale_eff * 1000.0:,.1f}" for v in ex) + " µm") if scale_eff else ""
        frac = f" · {flat_share_text(ov['fraction'], crit)} (est.)" if ov and not layer_built(m) else ""
        return (f"{um3(ex)}{um} · {info.n_faces:,} faces · "
                f"{'watertight' if info.watertight else 'not watertight'}{frac}")

    def set_collapsed(self, on: bool) -> None:
        self._collapsed = bool(on)
        self.content.setVisible(not on)
        self.folded.setVisible(on)
        self.file_line.setVisible(not on)
        m = self.model
        title = m.disp if (on and m is not None) else "Model & size"
        fm = self.title.fontMetrics()
        self.set_title(fm.elidedText(title, Qt.TextElideMode.ElideMiddle, max(120, self.width() - 80)))
        self.title.setToolTip(str(m.path) if (on and m is not None) else "")
        self.collapse_btn.set_icon("chevron-down" if on else "chevron-up")
        self.collapse_btn.setToolTip("Show the model facts and the size" if on else "Fold the card")

    def collapsed(self) -> bool:
        return self._collapsed

    # ------------------------------------------------------------------ the suggestion (Streamlit _prefill_size)
    def prefill(self, sha: str, sug: dict, prof) -> None:
        self._sug = dict(sug or {})
        if sug.get("scale") and sug.get("height_mm"):
            pk = (sha, prof.droplet_um, prof.min_trace_um, prof.layer_height_um, sug.get("survive_fraction"))
            if self._prefill_key != pk:
                new_file = self._prefill_sha != sha
                h_um = round(float(sug["height_mm"]) * 1000.0, 2)
                s = float(f"{float(sug['scale']):.6f}")
                if new_file or self.size_src == "suggestion":        # never over a size the user typed
                    self.height.setValue(h_um)
                    self.scale.setValue(s)
                    self.size_src = "suggestion"
                if new_file:
                    self.mode.set_current("height")
                    self.stack.setCurrentIndex(0)
                self._prefill_key, self._prefill_sha, self._prefill_s = pk, sha, s
        self._show_suggestion(prof)

    def _show_suggestion(self, prof) -> None:
        sug = self._sug
        from_sugg = self.from_suggestion()
        if sug.get("scale") and sug.get("height_mm"):
            s_h = sug["height_mm"] * 1000.0
            n_l = sug.get("n_layers") or 0
            info = []
            if float(sug["scale"]) == 1.0:
                note = next((str(n_) for n_ in sug.get("notes", []) if not str(n_).startswith("mesh repair")), "")
                self.sugg.set("info", f"<b>Suggested:</b> ×1 → {s_h:,.1f} µm tall, {n_l:,} layers (est.)")
                info.append(f"Keeps the file size (min-printable-scale check: {note or sug.get('method', '')}) (est.).")
            else:
                floor = "; raised to one layer" if "at least one layer" in str(sug.get("method", "")) else ""
                self.sugg.set("info", f"<b>Suggested:</b> ×{sug['scale']:.4g} → {s_h:,.1f} µm tall, {n_l:,} layers "
                                      "(est.)")
                info.append(f"The smallest size the walls survive at: min-printable-scale{floor} (est.).")
            # v1.4 (R28): when the size already is the suggestion, one short line and no dead button
            if from_sugg:
                self.sugg.set("ok", f"<b>Suggested size in use</b> · {n_l:,} layers (est.)")
                self.sugg.setToolTip(f"×{float(sug['scale']):.4g} → {s_h:,.1f} µm tall, {n_l:,} layers (est.). "
                                     "Type a height or a scale to change it.")
            else:
                self.sugg.setToolTip("")
            self.use_sugg.setVisible(not from_sugg)
            self.use_sugg.setEnabled(not from_sugg)
            self.use_sugg.setToolTip(f"Puts ×{float(sug['scale']):.4g} → {s_h:,.1f} µm in the size box; the slice then "
                                     "takes the suggestion's exact scale factor." if not from_sugg else
                                     "The size already is the suggestion.")
            self.in_use.setText(f"In use: the suggestion's exact scale factor ×{sug['scale']:.10g} (the boxes show it "
                                "rounded). Typing a height or a scale replaces it." if from_sugg else "")
            self.in_use.hide()
            rules = H.suggestion_rule_notes(sug)
            tn = H.suggestion_time_note(sug)
            bits = []
            if rules:
                bits.append("<b>Why this size:</b> " + " ".join(A.esc(r if r.endswith(".") else r + ".") for r in rules))
            if tn:
                bits.append(A.esc(tn))
            self.why.setText("<br>".join(bits))
            self.why.hide()
            if from_sugg:
                info.append(self.in_use.text())
            if rules:
                info.append("Why this size: " + " ".join(r if r.endswith(".") else r + "." for r in rules))
            if tn:
                info.append(tn[0].upper() + tn[1:] if tn else tn)
            self.sugg_info.set_content("How the size is suggested", info)
            self.sugg_info.show()
            self.sugg._icon.hide()              # one ⓘ on the line: the button (the status icon is for a warning)
        else:
            self.sugg.set("warn", A.esc("No size suggestion: " + "; ".join(
                [sug.get("error") or "no scale reaches the surviving fraction", *sug.get("notes", [])])))
            self.use_sugg.hide()
            self.in_use.hide()
            self.why.hide()
            self.sugg_info.hide()
            self.sugg._icon.show()
        self.sugg_row.setVisible(bool(sug))
        self._fill_notes(prof)

    def _fill_notes(self, prof) -> None:
        from .widgets import clear_layout
        clear_layout(self.notes)
        sug, est = self._sug, self._est
        lines = []
        if sug.get("scale") and float(sug["scale"]) != 1.0:
            surv = float(sug.get("survive_fraction") or self.survive.value() or 0.95)
            lines.append(f"Suggested size = the smallest size at which ≥ {surv:.0%} of the wall area is at least the "
                         f"{prof.min_trace_um:g} µm min trace thick (min-printable-scale, est.).")
        if sug.get("method"):
            lines.append("method: " + str(sug["method"]))
        if sug.get("min_scale"):
            lines.append(f"minimum printable scale ×{float(sug['min_scale']):.6g}"
                         + (f" → {float(sug['min_height_mm']) * 1000:,.1f} µm" if sug.get("min_height_mm") else "")
                         + " (est.)")
        if sug:
            lines.append(f"source: {sug.get('source')}")
        lines += [str(n_) for n_ in sug.get("notes", [])]
        if est and est.get("est_seconds") is not None:
            lines.append(f"Estimate: timed on {est.get('sample_layers', 0)} sampled layers, {est.get('workers', 1)} "
                         f"worker process(es) — {est.get('source')}.")
        lines += [str(n_) for n_ in (est.get("notes") or [])] if est else []
        for ln in lines:
            self.notes.addWidget(label(ln, "caption", wrap=True, selectable=True))

    def suggestion(self) -> dict:
        return dict(self._sug)

    # ------------------------------------------------------------------ edits (Streamlit _size_typed, _apply_suggestion)
    def _typed(self, which: str) -> None:
        self.size_src = which
        if self._design_h_um is not None:               # v1.1 fix round 2 (F4): the line stays true after an edit
            self._design_text(opened=False)
        if which == "fit" and self.mode.current() != "fit":
            self.mode.set_current("fit")
            self.stack.setCurrentIndex(2)
        self.changed.emit()

    def _mode_picked(self, key: str) -> None:
        self.stack.setCurrentIndex({"height": 0, "scale": 1, "fit": 2}[key])
        self.changed.emit()

    def apply_suggestion(self, height_um: float) -> None:
        """The size becomes THE suggestion (slices at its exact scale factor; the boxes show it rounded)."""
        self.mode.set_current("height")
        self.stack.setCurrentIndex(0)
        self.height.setValue(float(height_um))
        if self._prefill_s is not None:
            self.scale.setValue(self._prefill_s)
        self.size_src = "suggestion"
        if self._design_h_um is not None:               # v1.1 fix round 2 (F4)
            self._design_text(opened=False)
        self.changed.emit()

    def _use_suggestion(self) -> None:
        sug = self._sug
        if sug.get("height_mm"):
            self.apply_suggestion(round(float(sug["height_mm"]) * 1000.0, 2))

    def set_design_size(self, sha: str, height_um: float) -> None:
        """v1.1 A1: an optimized design is shown at its OWN size (×1, its height) — not the suggestion — without an
        edit (no `changed`): the suggestion that arrives later never replaces it."""
        self.mode.set_current("height")
        self.stack.setCurrentIndex(0)
        for f, v in ((self.height, round(float(height_um), 2)), (self.scale, 1.0)):
            f.blockSignals(True)
            f.setValue(v)
            f.blockSignals(False)
        self.size_src = "height"
        self._prefill_sha = sha

    def open_design(self, model: ModelState) -> bool:
        """v1.1 fix round 2 (F4, QA2 defect 1): an STL whose header says ajslice exported it (`ModelState.design`,
        `optimize.stack.read_design_header`) opens at its OWN size — ×1, its own height — with a plain line: it was
        made, checked and exported at that size, and the size suggestion (shown below, with *Use the suggestion*) is
        never applied by itself.  A plain STL keeps the suggestion as before.  True when it is a design."""
        if not getattr(model, "design", None):
            return False
        try:
            h_um = float(model.info.extents_mm[2]) * 1000.0
        except Exception:
            return False
        if not h_um > 0:
            return False
        self.set_design_size(model.sha, h_um)
        self._design_h_um = h_um
        self._design_text(opened=True)
        return True

    def _design_text(self, *, opened: bool) -> None:
        h = self._design_h_um
        if h is None:
            self.design_line.hide()
            return
        d = getattr(self.model, "design", None) or {}
        what = f"A Tartnik design{(' (' + str(d.get('name')) + ')') if d.get('name') else ''}"
        self.design_line.set("info", A.esc(f"{what} — opened at its own size, {h:,.0f} µm (×1)." if opened else
                                           f"{what}, made at {h:,.0f} µm (×1, its own size)."))
        self.design_line.setToolTip("The optimizer made, checked and exported it at this size; its gaps and lines are "
                                    "that size. The size suggestion below is shown for reference and is never applied "
                                    "by itself — Use the suggestion or a typed size changes it.")
        self.design_line.show()

    def use_height(self, height_um: float) -> None:
        """U1: the minimum printable size into the height box (size_src 'height')."""
        self.mode.set_current("height")
        self.stack.setCurrentIndex(0)
        self.height.setValue(float(height_um))
        self.size_src = "height"
        self.changed.emit()

    def _name_edited(self, _t: str) -> None:
        self._check_name()
        self.changed.emit()

    def _check_name(self) -> None:
        probs = validate_name(self.name.text())
        set_prop(self.name, "invalid", "true" if probs else "false")
        self.name_msg.setText("; ".join(probs))
        self.name_msg.setVisible(bool(probs))
        if probs:
            self.opts.set_expanded(True, emit=False)

    def name_problems(self) -> list[str]:
        return validate_name(self.name.text())

    def invalid_reason(self) -> Optional[str]:
        """Why the size on screen cannot be sliced: a field of the current size mode (or the survive fraction) holds
        an invalid value — the slice never falls back to the last valid one (QA #5)."""
        fields = {"height": [("Target height", self.height)], "scale": [("Scale factor", self.scale)],
                  "fit": [("Max width X", self.fit_w), ("Max depth Y", self.fit_d), ("Max height Z", self.fit_h)]}
        for name, f in fields.get(self.mode.current(), []) + [("Surviving area fraction", self.survive)]:
            if not f.isValid():
                return f"{name}: {f.message().rstrip('.')} — fix the size outlined in red."
        return None

    def survive_fraction(self) -> float:
        return float(self.survive.value() or 0.95)

    # ------------------------------------------------------------------ the size (Streamlit mode_stl, in its order)
    def from_suggestion(self) -> bool:
        return self.size_src == "suggestion" and bool(self._sug.get("scale"))

    def size_choice(self, prof) -> SizeChoice:
        sug = self._sug
        from_sugg = self.from_suggestion()
        mode = self.mode.current()
        if mode == "fit":
            fit, err = H.fit_for(self.model.info.extents_mm, self.fit_w.value(), self.fit_d.value(),
                                 self.fit_h.value(), self.fit_sep.isChecked(), prof.layer_height_um)
            if fit is None:
                return SizeChoice(None, None, None, False, None, err or "Give at least one limit (max width, depth or "
                                                                        "height).")
            return SizeChoice(None, fit.scale, fit.z_scale, False, fit, None)
        if from_sugg:
            return SizeChoice(None, float(sug["scale"]), None, True)
        if mode == "height":
            h = self.height.value()
            return SizeChoice(None if h is None else float(h) / 1000.0, None, None, False)
        s = self.scale.value()
        return SizeChoice(None, None if s is None else float(s), None, False)

    def size_request(self) -> Optional[dict]:
        """v1.3 (item 6, process rule: "If i set a box bound for the coasters (lets say 4mm x 4mm x 150
        micron) when i optimize for AJ these settings should carry over"): the size on this card as *Optimize for AJ*
        takes it — {"mode": "height" | "scale" | "box", "sha" (the model it is for), "height_um", "width_um" (the
        part's widest side at that size), "scale", "box_um": [x, y, z] µm (None = no limit), "separate"}.  The
        suggestion in use is its height.  None without a model."""
        m = self.model
        if m is None:
            return None
        try:
            ex = [float(v) for v in m.info.extents_mm]
        except Exception:
            return None
        mode = self.mode.current()
        if mode == "fit":
            return {"mode": "box", "sha": m.sha, "box_um": [self.fit_w.value(), self.fit_d.value(), self.fit_h.value()],
                    "separate": bool(self.fit_sep.isChecked())}
        if self.from_suggestion():
            s = float(self._sug["scale"])
        elif mode == "height":
            h = self.height.value()
            s = (float(h) / 1000.0 / ex[2]) if (h is not None and ex[2] > 0) else 1.0
        else:
            s = float(self.scale.value() or 1.0)
        out = {"mode": "scale" if (mode == "scale" and not self.from_suggestion()) else "height", "sha": m.sha,
               "height_um": ex[2] * s * 1000.0, "width_um": max(ex[0], ex[1]) * s * 1000.0}
        if out["mode"] == "scale":
            out["scale"] = s
        return out

    def show_fit(self, size: SizeChoice) -> None:
        if self.mode.current() != "fit":
            self.fit_line.hide()
            return
        self.fit_line.show()
        if size.fit is None:
            self.fit_line.set("warn", A.esc(size.fit_err or ""))
            self.fit_line.setToolTip("")
        else:                                   # v1.3 (item 3): one line; the fit's sentence and notes in the tooltip
            self.fit_line.set("info", A.esc(fit_caption(size.fit)))
            self.fit_line.setToolTip(fit_tip(size.fit))

    def set_estimate(self, est: dict, low: Optional[dict], prof) -> None:
        self._est = dict(est or {})
        self.low.setVisible(bool(low))
        if low:
            self.low.set("warn", A.esc(low["text"]) + (" <b>Use the suggestion</b> sets a printable size."
                                                       if self._sug.get("scale") else ""))
        self._show_suggestion(prof)
        self.check_orientation(prof)

    # ------------------------------------------------------------------ v1.6 work-package (D8): another way up
    def _orient_clear(self) -> None:
        self._orient_key, self._orient, self._orient_scale = None, None, None
        self._orient_bg.cancel("orient")
        self.orient_row.hide()

    def check_orientation(self, prof) -> None:
        """Score the other ways up of the model on screen at the size of the estimate on screen (in the background),
        then show one line — and *Turn it* when another way up prints better. Nothing changes until it is clicked.
        Not for an optimized design (built for its own way up) or a height scaled separately."""
        m, est = self.model, self._est
        s = float(est.get("scale") or 0.0) if est and not est.get("error") else 0.0
        sep = self.mode.current() == "fit" and self.fit_sep.isChecked()
        if m is None or prof is None or s <= 0.0 or sep or layer_built(m) or getattr(m, "unsaved", False):
            self._orient_clear()
            return
        key = (m.sha, H.profile_key(prof), round(s, 12))
        if key == self._orient_key:
            return
        self._orient_key, self._orient, self._orient_scale = key, None, s
        self.orient_row.hide()
        # its own copy: the window's jobs read the same mesh (and fill its caches) at the same time
        self._orient_bg.submit_job("orient", orient_check, m.mesh.copy(), prof, s,
                                   not bool(est.get("needs_confirmation")),
                                   on_done=lambda sug, k=key: self._orient_done(k, sug),
                                   on_error=lambda exc, k=key: self._orient_done(k, None, exc))

    def _orient_done(self, key: tuple, sug: Any, exc: Optional[BaseException] = None) -> None:
        if key != self._orient_key:
            return                                      # another model or size since
        if exc is not None:
            from .tasks import JobCancelled
            if not isinstance(exc, JobCancelled):
                self.orient_line.set("info", A.esc(f"Way up not checked: {exc.__class__.__name__}"))
                self.orient_line.setToolTip(str(exc))
                self.turn_btn.hide()
                self.orient_row.show()
            return
        self._orient = sug
        kind, text = orient_line(sug)
        self.orient_line.set(kind, A.esc(text))
        self.orient_line.setToolTip(orient_tip(sug, self._orient_scale or 1.0))
        self.turn_btn.setVisible(sug.pose is not None)
        h = _height_um(sug) if sug.pose is not None else 0.0          # v1.6.0 (UI review UI-17)
        self.turn_btn.setToolTip((f"Turn the model {turn_words(sug.pose)} — the scale stays the same, so the part is "
                                  + (f"{h:,.1f} µm tall this way up" if h > 0 else "as tall as its new height")
                                  + "; Undo (Ctrl+Z) turns it back.") if sug.pose is not None else "")
        self.orient_row.show()

    def orientation(self) -> Any:
        """The last way-up check of the model on screen (`orient.OrientSuggestion`), or None while it runs."""
        return self._orient

    def wait_orientation(self, timeout_s: float = 120.0) -> bool:
        """Tests / screenshots: wait for the way-up check to arrive."""
        return self._orient_bg.wait_idle(timeout_s)

    def turned_state(self) -> Optional[dict]:
        """The design state *Turn it* installs (`ProjectMixin.g3_apply_design`): the turned model, no plan, the same
        size (the scale factor kept: the height box holds the part's height this way up)."""
        sug, m, s = self._orient, self.model, self._orient_scale
        if sug is None or sug.pose is None or m is None or not s:
            return None
        t = turned_model(m, sug.pose)
        size = {"sha": t.sha, "mode": "height", "size_src": "height", "fit_sep": False, "name": self.name.text(),
                "height": round(float(t.info.extents_mm[2]) * s * 1000.0, 2), "scale": round(s, 6),
                "fit_w": self.fit_w.value(), "fit_d": self.fit_d.value(), "fit_h": self.fit_h.value(),
                "survive": self.survive.value()}
        return {"model": t, "ps": None, "size": size, "collapsed": False}

    def _turn_clicked(self) -> None:
        """*Turn it*: one undoable step through the window's design undo (the model, its plan, the size)."""
        st = self.turned_state()
        if st is None:
            return
        win = self.window()
        step, apply = getattr(win, "g3_design_step", None), getattr(win, "g3_apply_design", None)
        if not (callable(step) and callable(apply)):
            return                                      # no window to turn it in (the card alone, in a test)
        step(f"Turn {turn_words(self._orient.pose).split(' (')[0]}", lambda: apply(st))


def fit_caption(fit: Any) -> str:
    """v1.3 (item 3): the Size step's fit in one line — "3,907 × 4,000 × 150 µm · 75 layers" (the sizes as fitted;
    "thinner than one layer" / "raised to one layer" only when it matters — no 50-layer minimum since maintainer
    2026-11-07).  The full sentence is `fit_tip`."""
    from ..sizing import MIN_LAYERS, min_layers_words
    x, y, z = (float(v) for v in fit.size_um)
    zt = f"{z:,.1f}".removesuffix(".0")
    n = int(fit.n_layers)
    bits = [f"{x:,.0f} × {y:,.0f} × {zt} µm", "1 layer" if n == 1 else f"{n:,} layers"]
    notes = " ".join(str(n_) for n_ in (fit.notes or []))
    if n < MIN_LAYERS:
        bits.append(f"thinner than {min_layers_words(MIN_LAYERS)}")
    elif "height raised to" in notes:
        bits.append(f"raised to {min_layers_words(MIN_LAYERS)}")
    return " · ".join(bits)


def fit_tip(fit: Any) -> str:
    """The fit's whole sentence and its notes (the Size step's tooltip)."""
    line = A.ui_marks(fit.line())
    lines = [line[:1].upper() + line[1:]] + [f"• {A.ui_marks(n)}" for n in (fit.notes or [])]
    return "\n".join(lines)


def estimate_html(est: dict, z_scale: Optional[float]) -> str:
    """The action bar's estimate line, one line at the bar's width (v1.3 fix round, 2026-11-07): "Estimate: N layers ·
    ~t to slice" (+ "· ×s" when the size is scaled) — the height is the Size step's line; the whole is
    `estimate_tip`."""
    secs = est.get("est_seconds")
    t = f"~{J.fmt_duration(secs)} to slice" if secs is not None else "time not estimated"
    sc = float(est.get("scale") or 1.0)
    scaled = f" · ×{sc:.4g}" if (abs(sc - 1.0) > 1e-9 or z_scale is not None) else ""
    return f"<b>Estimate</b>: {int(est['n_layers']):,} layers{scaled} · {t}"


def estimate_tip(est: dict, z_scale: Optional[float]) -> str:
    """The estimate line's tooltip: every number ("N layers · H µm tall · ×s in X / Y, ×z in Z · ~t to slice")."""
    secs = est.get("est_seconds")
    t = f"~{J.fmt_duration(secs)} to slice" if secs is not None else "slicing time not estimated"
    zs = f" in X / Y, ×{z_scale:.4g} in Z" if z_scale is not None else ""
    return (f"Estimate: {int(est['n_layers']):,} layers · {est['height_mm'] * 1000:,.1f} µm tall · "
            f"×{est['scale']:.4g}{zs} · {t}")


def needs_note() -> str:
    return (f"More than {LAYER_CONFIRM:,} layers or an estimated {SECONDS_CONFIRM / 60:g} min: Slice asks before it "
            "starts.")
