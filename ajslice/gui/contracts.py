"""
ajslice.gui.contracts — the interface between the application shell and the central workspace.
FROZEN CONTRACT (v0.8): change both sides together, or neither.

The shell owns the window, the settings, the inspector, the dialogs and every workflow; it hands the workspace
what to SHOW.  The workspace owns the viewports (3D model, 3D build-up, 2D layer, split), their contextual toolbar,
the layer navigator (slider, exact layer, previous / next failure, play, the status strip) and the empty state.
Neither computes slicer results — both call the existing package (`ajslice.services.helpers` as `H`, `ajslice.preview`,
`ajslice.lisp.order`, …).

Data the shell passes (all existing types; nothing new):
  mesh       trimesh.Trimesh — the model AS LOADED (file units = mm) for show_model; the SCALED mesh the slicer cut
             (`SliceResult.mesh`) for show_plan's ghost.
  face_mask  numpy bool array, one per face: below the critical angle (`H.overhang_preview(...)` → its mask).
  plan       model.BuildPlan — columns (Arc per drop: `Column.drops_at(k)`), paths (LWPOLYLINE), layers (slice
             polygons, shapely, `plan.layers[k].polygons`; empty for parametric plans), flags, order, growth.
  statuses   list[progress.LayerStatus], one per layer k = 0 … n−1 (`H.layer_status_for(result)["statuses"]` for a
             slice, `H.plan_status_for(plan)["statuses"]` for a parametric plan).
  ranges     list[progress.FailureRange] (`H.ranges_from_statuses(statuses)`) — previous / next failure.
  explain    callable k → dict | None: `H.explain_for(result, plan, k, statuses[k])` = {ex: explain.LayerExplain
             (section, below, spots with x/y/reach µm, allowed_step_um, text, other), source, note, agrees}; the 2D
             view draws its overlays (layer k − 1 grey, the reach limit, numbered spots); the shell's inspector shows
             the text.  The workspace calls it lazily (only for the layer on screen) and may cache by k.
Units: plans and meshes are in mm; everything SHOWN to the user is in µm (labels, rulers, coordinates, read-outs).
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

#: the view modes (the workspace's segmented control shows them in this order)
MODES = ("model", "build", "layer", "split")
MODE_LABELS = {"model": "Model", "build": "Build-up 3D", "layer": "Layer 2D", "split": "Split 2D | 3D",
               "echem": "Echem"}
#: v1.3: modes a workspace MAY offer after MODES, each only while it is switched on — "echem", the Echem tab
#: (Settings › Ink (electrode metrics) › Show Echem tab).  The frozen four are unchanged; a workspace without these
#: still meets the contract.
OPTIONAL_MODES = ("echem",)
#: camera presets of the 3D views
CAMERAS = ("iso", "top", "front", "right")

ExplainFn = Callable[[int], Optional[dict]]


class WorkspaceAPI:
    """What `ajslice.gui.workspace.Workspace(QWidget)` provides.  Methods, signals and their meaning.

    Signals (PySide6 `Signal`s on the widget):
      layerChanged(int)        the layer on screen changed (slider, keys, strip click, prev / next, play)
      modeChanged(str)         one of MODES
      openRequested()          the empty state's "Open model…" button / a double-click on the empty viewport
      fileDropped(str)         a mesh file (stl / 3mf / obj / ply / off) dropped on the workspace — the shell loads it
      parametricRequested()    the empty state's "Generate a structure…" link
      viewSaved(str)           (v0.8 fix round) a file the workspace itself wrote — "Save view as PNG…" — so the shell
                               confirms it like every other save (toast + Show in folder); the path as written

    Methods:
      show_empty(kind="stl")                        the empty state: "stl" (no model) = a drop target + Open model… +
                                                    Generate a structure…; "param" (Parametric, nothing generated yet)
                                                    = Generate as the main action (emits parametricRequested) and
                                                    "or open a model…" (openRequested) — no drop target text that
                                                    cannot apply (round 2)
      show_model(mesh, *, face_mask=None, scale=1.0, name="")
                                                    the model as loaded on the build plate, overhang faces in the fail
                                                    colour, extents labelled in µm × scale; switches to mode "model"
      show_plan(plan, statuses, *, ranges=(), mesh=None, explain=None, keep_layer=False)
                                                    a sliced / generated plan: enables build / layer / split, the
                                                    navigator and the strip; layer 0 unless keep_layer (same plan
                                                    re-shown); switches to "split" the first time a plan is shown.
                                                    A plan with NO layers (a zero-height mesh: `statuses` empty) is
                                                    legal: every view shows an empty state ("nothing to print"),
                                                    the navigator is disabled, nothing raises (fix round)
      clear_plan()                                  back to the model (or empty) view; the navigator hides
      set_layer(k: int) / layer() -> int            the current layer (clamped to 0 … n−1)
      set_mode(mode: str) / mode() -> str
      set_busy(text: Optional[str])                 a slim busy overlay on the viewport while a slice runs
                                                    (None = off); the shell's status bar carries the detail
      set_theme(theme: str)                         'dark' | 'light' — re-tints every view from tokens
      grab_png(mode: Optional[str] = None, size=(w, h)=None) -> bytes
                                                    a PNG of a view (contact sheets, tests, screenshots)
      attribute `nav`                               the layer navigator widget (fix round: the shell stacks its
                                                    toasts above it; keep the name)
      keyboard (when the workspace has focus): ← / → previous / next layer, PgUp / PgDn ± 10, Home / End,
                                               F / Shift+F next / previous failure, Space play / pause,
                                               1–4 the modes, Ctrl+0 fit view
    """
    signals = ("layerChanged", "modeChanged", "openRequested", "fileDropped", "parametricRequested", "viewSaved")
    methods = ("show_empty", "show_model", "show_plan", "clear_plan", "set_layer", "layer", "set_mode", "mode",
               "set_busy", "set_theme", "grab_png")
    #: v1.0 additions (docs/PLAN_v1.0.md §3 A / B) — the shell calls them only when present, so a workspace
    #: without them (the v0.8 placeholder) still meets the contract:
    #:   set_detail(on)               Engineering detail: every view caption shows all its lines (off: the first line,
    #:                                the rest behind "+N")
    #:   set_print_mode(on) / print_mode()
    #:                                Print: layer k's `preview.coverage.deposition_sequence(plan, k)` plays in Layer 2D
    #:                                (and the build-up) — the nozzle at ONE constant on-screen speed × a multiplier
    #:                                (a uniform speed: it is not a physics simulation), beads at their width, drops
    #:                                as discs, travel dashed; the coverage
    #:                                overlay of `layer_coverage(plan, k)` (gaps red, spill amber, printed twice tinted)
    #:                                and its chip; "coverage not available in this build" while the model raises
    #:                                NotImplementedError (the .lsp order then plays, at approximate widths)
    #:   print_play(on=None) · print_step() · print_seek(fraction) · set_print_speed(mult) · set_print_below(on) ·
    #:   set_print_coverage(on) · print_state() -> dict (k, s_um, total_um, features_done, n_features, marker, speed,
    #:                                source, coverage, order)
    #: v1.1 Phase 1 additions (docs/GUI_VIEWPORTS.md "Watch it print (v1.1)"; added to the contract
    #: as OPTIONAL members — the shell calls each only when present, so older workspaces and test fakes
    #: without them still meet the contract):
    #:   watch(on=True) · toggle_watch() · stop_watch()
    #:                                ▶ Watch it print: the print mode on and playing from the layer on screen up the
    #:                                stack; off / Esc / Stop watching ends it (the layer stays on screen)
    #:   set_watch_end(k) / watch_end() -> int
    #:                                play up to layer k (the layer on screen … k)
    #:   set_skip_repeats(on)         skip runs of identical layers (jump to the first layer that differs)
    #:   print_step_layer()           the rest of this layer printed, the next one at its start, paused
    #:   save_video_dialog()          Save as video… (MP4 / GIF of the same views and clock; announced via viewSaved)
    #:   set_escape_enabled(on)       the shell turns the workspace's Esc off while its own Esc (Cancel) is live
    #:   show_model(…, face_rgba=None, legend=None)
    #:                                optional KEYWORDS of the frozen show_model: per-face RGBA (one colour per body of
    #:                                an optimized design, A7) and its legend entries — see `optional_keywords`
    #: v1.3 (OPTIONAL like the rest):
    #:   set_echem_enabled(on) / echem_enabled() -> bool
    #:                                the Echem mode button (and key 5) shown / hidden; off by default; switching it
    #:                                off while on Echem goes back to the plan's views
    #:   echem_page()                 the `gui.echem_page.EchemPage` (made on first use); it follows show_plan /
    #:                                clear_plan by itself — the shell hands it a battery design from the lattice card
    #:                                (`set_battery_design`) and sets the mode "echem" to open it
    #: 1.9 (rows C2 / C3, OPTIONAL like the rest):
    #:   show_plan_data(pd, keep_layer=False)
    #:                                `show_plan` of a `viewdata.PlanData` made beforehand — the inks of a
    #:                                multi-material plan (`inkplan.InkPlanData`, built off the GUI thread)
    #:   set_split_enabled(on, tip="") the layer slider's Split here button; its menu is asked for with the signal
    #:                                `splitMenuRequested(k, QMenu)` (optional too)
    #:   set_inks(ink)                the plan on screen coloured by inks (`inkplan.InkPlan`: a Z split's bands);
    #:                                None = as before
    optional_methods = ("set_detail", "set_print_mode", "print_mode", "print_play", "print_step", "print_seek",
                        "set_print_speed", "set_print_below", "set_print_coverage", "print_state",
                        "watch", "toggle_watch", "stop_watch", "set_watch_end", "watch_end", "set_skip_repeats",
                        "print_step_layer", "save_video_dialog", "set_escape_enabled",
                        "set_echem_enabled", "echem_enabled", "echem_page", "show_plan_data", "set_split_enabled",
                        "set_inks")
    #: optional keywords of frozen methods (v1.1): the shell passes them only when the method's signature takes them.
    #: 1.9: show_plan(…, part_mesh=None) — the design's own mesh for the Echem tab's 3-D inset when the ghost (`mesh`)
    #: is another one (an optimizer design shows the original's skin as its ghost)
    optional_keywords = {"show_model": ("face_rgba", "legend"), "show_plan": ("part_mesh",)}


def check_workspace(obj: Any) -> list[str]:
    """Names from WorkspaceAPI that `obj` lacks (an empty list = the contract is met).  Used by the tests."""
    missing = [m for m in WorkspaceAPI.methods if not callable(getattr(obj, m, None))]
    missing += [s for s in WorkspaceAPI.signals if getattr(obj, s, None) is None]
    return missing


def optional_members(obj: Any) -> dict[str, bool]:
    """{optional method: present?} of `obj` (v1.1) — what the shell may call; a missing one is never an error."""
    return {m: callable(getattr(obj, m, None)) for m in WorkspaceAPI.optional_methods}


def takes_keywords(obj: Any, method: str, keywords: Sequence[str] = ()) -> bool:
    """Whether `obj.method` accepts every keyword in `keywords` (default: its `optional_keywords`), so the shell can
    pass e.g. `show_model(face_rgba=…, legend=…)` only to a workspace that takes them (or a **kwargs method)."""
    import inspect
    fn = getattr(obj, method, None)
    if not callable(fn):
        return False
    kws = tuple(keywords or WorkspaceAPI.optional_keywords.get(method, ()))
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return all(k in params for k in kws)
