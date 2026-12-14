"""
ajslice.gui.ink_controller — the main window's inks (Tartnik 1.9, rows C2 and C3): `InkViewMixin` of `MainWindow`.

* **C2 — the inks' tool paths in the main views.**  When the multi-material tool finishes a slice (its
  `sliceFinished`), the window builds the views' data of every ink run in print order (`inkplan.build_view`, in the
  background with a cancel token, joined at close like every job) and shows it in Layer 2D, the build-up and playback:
  each run in its ink's colour, one ink finished before the next, a legend of the inks and the order in words in the
  banner above the views ("Ink A (300-LFP) prints first, 120 layers; then ink B (300), 80 layers.").  *Show the
  single-ink plan* goes back to the window's own plan; *Show the inks* returns; *Regenerate* slices again (the
  tool's slice, off the GUI thread).  A change of the assignment in the tool marks the shown result as older.
* **C3 — Z split.**  *Split here* on the layer slider (its button, or a right-click on the slider) gives the layers
  from the one on screen up, or below it, to an ink: Z bands on the single-ink plan, coloured in the views with the
  legend at once, written into the tool's typed segments (the same bands), and regenerated per ink in the background.
* **The build-up solid (1.9)** takes the inks' colours too (`_ink_feed_solid`: its colour hook from the ink plan on
  screen; none for a plan without inks).
* **One store (1.9).**  The Z bands are the material map's (`material_map.MaterialMap.z_bands`, heights above the
  plate): *Split here* writes them there (the split's layer × the plan's layer height), the slider, the views and the
  Materials panel read them from there (on the plan's layer grid as the command line rounds them,
  `inkplan.bands_from_map`), in the map's colours.  A band edit is one step of the map's undo kind; the project keeps
  the bands once, in the map (a project saved with the older split bands is read into the map when it opens).

Nothing here changes a single-ink plan's display: with no split and no result shown the views draw as before.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu

from . import adapters as A
from . import inkplan as IP
from .widgets import Banner, Button

log = logging.getLogger(__name__)


class InkBanner(Banner):
    """The inks' banner above the views; its swatches follow the theme."""

    def __init__(self, owner: Any) -> None:
        super().__init__("info", "")
        self.setObjectName("inkBanner")
        self._owner = owner

    def retheme(self, theme: str) -> None:
        super().retheme(theme)
        for name in ("_ink_update_banner", "_ink_feed_solid"):    # the solid's theme colours follow too
            fn = getattr(self._owner, name, None)
            if callable(fn):
                fn()


class InkViewMixin:
    """Rows C2 / C3 of the main window (see the module docstring).  State:

    * `_ink_pd` — the views' data of the last multi-material result (`inkplan.InkPlanData`), or None;
    * `_ink_want` — what the Slice STL view shows of it: "inks" or "plan";
    * the Z bands are the material map's (`self.material_map.z_bands`); `bands()` gives them on the plan's grid."""

    # ------------------------------------------------------------------ set-up
    def _ink_init(self) -> None:
        self._ink_pd = None
        self._ink_outcome = None
        self._ink_want = "plan"
        self._ink_shown = False
        self._ink_stale = False
        self._ink_state = ""                 # "" | "running" | "building" | "failed"
        self._ink_why = ""
        self._ink_last_ps = None
        self._ink_guard = False
        self._ink_quiet = False              # the window writes the tool's segments: not the user's change
        self._ink_bands_key: tuple = ()      # the map's Z bands the window last followed
        self._ink_solid_key: Any = None      # what the build-up solid's colour hook was last made for
        self.ink_banner = InkBanner(self)
        self.ink_banner.setVisible(False)
        host = self.ws.parentWidget()
        lay = host.layout() if host is not None else None
        if lay is not None:
            lay.insertWidget(0, self.ink_banner)
        sig = getattr(self.ws, "splitMenuRequested", None)
        if sig is not None:
            sig.connect(self._ink_fill_split_menu)
        self._ink_update_split_button()

    # ------------------------------------------------------------------ the tool
    def multi_sheet(self):
        """The multi-material tool (made on first use, not opened); the window follows its results."""
        from .multimat_sheet import MultiMaterialSheet
        if self._multi_sheet is None:
            self._multi_sheet = MultiMaterialSheet(self.centralWidget(), app=self,
                                                   open_guide=lambda: self.open_help("multi"))
            self._ink_watch_sheet(self._multi_sheet)
        return self._multi_sheet

    def _ink_watch_sheet(self, sheet: Any) -> None:
        sheet.sliceFinished.connect(self._ink_got_outcome)
        sheet.sliceFailed.connect(self._ink_run_failed)
        sheet.assignmentChanged.connect(self._ink_assignment_changed)
        # (the tool reads the material map when it opens: a split made before shows in its typed segments)

    def _ink_write_segments(self, sheet: Any = None) -> None:
        """The tool shows the material map (its method, its Z bands as typed segments, its body inks) — not while the
        tool itself writes the map."""
        sheet = sheet if sheet is not None else self._multi_sheet
        if sheet is None or getattr(sheet, "writing_back", lambda: False)():
            return
        self._ink_quiet = True
        try:
            sheet.apply_material_map()
        finally:
            self._ink_quiet = False

    def _ink_assignment_changed(self) -> None:
        if self._ink_quiet:
            return
        if self._ink_pd is not None and not self._ink_stale:
            self._ink_stale = True
            self._ink_update_banner()

    # ------------------------------------------------------------------ C2: a result → the views
    def _ink_got_outcome(self, outcome: Any) -> None:
        self._ink_outcome = outcome
        self._ink_state = "building"
        self._ink_stale = False
        self._ink_update_banner()
        self.bg.submit_job("inkview", IP.build_view, outcome, on_done=self._ink_view_ready,
                           on_error=self._ink_view_failed)

    def _ink_map_colours(self, ink: Any) -> Optional[dict]:
        """{ink: colour} from the material map when it names every ink of `ink` (an `inkplan.InkPlan`), else None (the
        theme's colours)."""
        mm = self.material_map
        named = set(mm.inks())
        inks = [i for _slot, i in ink.inks()]
        if not inks or any(i not in named for i in inks):
            return None
        return {i: mm.colour_of_ink(i) for i in inks}

    def _ink_view_ready(self, pd: Any) -> None:
        pd.ink.set_colours(self._ink_map_colours(pd.ink))
        self._ink_pd = pd
        self._ink_state = ""
        self._ink_want = "inks"
        if self._view != "stl":
            self.toast("ok", "The inks' tool paths are ready — Slice STL (Ctrl+1) shows them.")
        self._ink_refresh()

    def _ink_view_failed(self, exc: BaseException) -> None:
        from .tasks import JobCancelled
        if isinstance(exc, JobCancelled):
            self._ink_state = ""
        else:
            log.warning("ink views failed: %s", exc, exc_info=exc)
            self._ink_state, self._ink_why = "failed", f"{exc.__class__.__name__}: {exc}"
        self._ink_update_banner()

    def _ink_run_failed(self, why: str) -> None:
        if self._ink_state != "running":
            return                               # the tool's own Slice: the tool says why
        self._ink_state, self._ink_why = "failed", str(why or "")
        self._ink_update_banner()

    def show_inks(self) -> None:
        """Show the inks' tool paths (the last result) in the views."""
        if self._ink_pd is None:
            return
        self._ink_want = "inks"
        self._ink_refresh()

    def show_single_plan(self) -> None:
        """Back to the window's own single-ink plan (a split stays coloured on it)."""
        self._ink_want = "plan"
        self._ink_refresh()

    def regenerate_inks(self) -> None:
        """Slice the inks again (the tool's slice, in the background with a cancel token): the bands of a split, else
        the tool's own assignment."""
        sheet = self.multi_sheet()
        if sheet.running():
            return
        mm = self.material_map
        text = mm.segments_text() if mm.z_bands and mm.method != "body" else None
        self._ink_quiet = True
        try:
            why = sheet.request_run(text)
        finally:
            self._ink_quiet = False
        if why:
            self._ink_state, self._ink_why = "failed", why
        else:
            self._ink_state, self._ink_why = "running", ""
        self._ink_update_banner()

    def cancel_inks(self) -> None:
        sheet = self._multi_sheet
        if sheet is not None and sheet.running():
            sheet.cancel_slice()
        self.bg.cancel("inkview")
        self._ink_state = ""
        self._ink_update_banner()

    def open_inks_tool(self) -> None:
        """The multi-material tool, showing the split's bands in its typed segments."""
        self._ink_write_segments(self.multi_sheet())
        self.open_multi()

    # ------------------------------------------------------------------ what the Slice STL view shows
    def _ink_on_stl(self) -> bool:
        return getattr(self, "_view", "stl") == "stl"

    def _ink_refresh(self) -> None:
        """Put the inks (or the single-ink plan with its bands) on screen, as `_ink_want` says."""
        if self._ink_guard:
            return
        self._ink_guard = True
        try:
            ws_pd = getattr(self.ws, "pd", None)
            if not self._ink_on_stl():
                self._ink_shown = False
            elif self._ink_want == "inks" and self._ink_pd is not None:
                recoloured = self._ink_pd.ink.set_colours(self._ink_map_colours(self._ink_pd.ink))
                if ws_pd is not self._ink_pd and C_takes(self.ws, "show_plan_data"):
                    ok = self._ws("show_plan_data", self._ink_pd)
                    self._ws_has_plan = self._ws_has_plan or ok
                    self._ink_shown = ok
                else:
                    self._ink_shown = ws_pd is self._ink_pd
                    if recoloured and self._ink_shown:           # the map's colours changed: the views repaint
                        self._ws("set_inks", self._ink_pd.ink)
                self._show_layer()
            else:
                self._ink_shown = False
                if self._ink_pd is not None and ws_pd is self._ink_pd:     # the inks on screen: the plan returns
                    ps = self._plans.get("stl")
                    if ps is not None:
                        self._display(ps)
                    elif self.model is not None:
                        self._ws("clear_plan")
                        self._ws_has_plan = False
                        self._ws_show_model(self.model)
                self._ink_paint_bands()
        finally:
            self._ink_guard = False
        self._ink_update_banner()
        self._ink_update_split_button()
        panel = getattr(self, "material_panel", None)
        if panel is not None and callable(getattr(panel, "refresh_bands", None)):
            panel.refresh_bands()                # the panel names the bands' layers on the plan now on screen
        self._ink_feed_solid()

    def _ink_feed_solid(self) -> None:
        """The build-up solid in the inks' colours (`BuildupView.set_ink_colors`): fed from the ink plan on screen —
        a result per ink, or a Z split coloured on the single-ink plan — and cleared when the plan on screen has no
        inks.  A new hook rebuilds the solid in the background, so it is set only when the plan or its colours
        changed."""
        bv = getattr(self.ws, "build_view", None)
        setter = getattr(bv, "set_ink_colors", None)
        if not callable(setter):
            return
        pd = getattr(self.ws, "pd", None)
        ink = getattr(pd, "ink", None) if pd is not None else None
        if ink is None:
            key, fn = None, None
        else:
            from . import viewdata as VD
            fn = IP.solid_colour(ink, VD.view_colors(self.theme))
            key = (id(pd.plan), ink.mode, ink.n, tuple(ink.bands), tuple((r.k0, r.n, r.slot) for r in ink.runs),
                   fn.palette)
        if key == self._ink_solid_key:
            return
        self._ink_solid_key = key
        try:
            setter(fn)
        except Exception:
            log.debug("build-up solid colours", exc_info=True)

    def _ink_split_ink(self, plan: Any = None) -> Any:
        """The split preview of the map's bands on `plan` (else on the split grid's layers alone), in the map's
        colours; None without a split."""
        bands = self.bands()
        if not bands or not IP.is_split(bands, self._ink_main()):
            return None
        n, _h = self._ink_grid()
        sp = IP.split_preview(plan, bands, n)
        sp.set_colours(self._ink_map_colours(sp))
        return sp

    def _ink_paint_bands(self) -> None:
        """The single-ink plan on screen coloured by its Z bands (or plain without a split)."""
        if not callable(getattr(self.ws, "set_inks", None)):
            return
        ps = self.ps if getattr(self.ps, "kind", None) == "stl" else None
        pd = getattr(self.ws, "pd", None)
        if ps is None or pd is None or pd.plan is not ps.plan:
            return
        have = getattr(pd, "ink", None)
        want = self._ink_split_ink(ps.plan) if self._ink_grid_is_plan() else None
        if want is not None:
            if have is None or tuple(getattr(have, "bands", ())) != tuple(want.bands) or \
                    getattr(have, "fixed", None) != want.fixed:
                self._ws("set_inks", want)
        elif have is not None:
            self._ws("set_inks", None)

    # hooks on the window's own display (ParamControllerMixin / ProjectMixin)
    def _display(self, ps: Any, keep_layer: bool = False) -> None:
        stl = getattr(ps, "kind", None) == "stl"
        new = stl and ps is not self._ink_last_ps
        self._ink_shown = False                  # the window's plan goes on screen first
        super()._display(ps, keep_layer)
        if not stl:
            self._ink_update_banner()
            self._ink_update_split_button()
            self._ink_feed_solid()               # another kind of plan: the solid in its own colours
            return
        self._ink_last_ps = ps
        if new:
            if self._ink_want == "inks" and not keep_layer and not self._ink_guard:
                self._ink_want = "plan"          # a new single-ink slice is shown; the inks stay one click away
        if not self._ink_guard:
            self._ink_refresh()

    def _present(self, kind: str) -> None:
        super()._present(kind)
        if kind == "stl" and self._ink_want == "inks" and self._ink_pd is not None:
            self._ink_refresh()
        else:
            self._ink_update_banner()
            self._ink_update_split_button()
            self._ink_feed_solid()

    def _clear_display(self) -> None:
        super()._clear_display()
        self._ink_shown = False
        self._ink_feed_solid()
        if not self._ink_guard:
            self._ink_update_banner()
            self._ink_update_split_button()

    def _clear_plan(self, kind: str = "stl") -> None:
        if kind == "stl":                        # a new model, New / Reset, a project: the inks go (the bands are
            self.bg.cancel("inkview")            # the material map's: it follows the model and the project)
            sheet = getattr(self, "_multi_sheet", None)
            if sheet is not None and self._ink_state == "running" and sheet.running():
                sheet.cancel_slice()
            self._ink_pd = self._ink_outcome = None
            self._ink_want, self._ink_state, self._ink_stale = "plan", "", False
            self._ink_last_ps = None
        super()._clear_plan(kind)
        if kind == "stl":
            self._ink_update_banner()
            self._ink_update_split_button()

    def _ink_show_layer(self) -> bool:
        """The inspector's layer panel while the inks are on screen: the layer of its run's own file."""
        if not self._ink_shown or self._ink_pd is None:
            return False
        try:
            pd = self._ink_pd
            k = pd.clamp(int(self.ws.layer()))
            r = pd.ink.run_at(k)
            if r is None:
                self.inspector.layer.show_none()
                return True
            lv = A.layer_view(pd.plan, k, (), None, has_mesh=False)      # the shown order, each layer's true height
            where = f"ink {r.letter}, run {r.index} layer {k - r.k0:,}"
            lv.z_text = f"{lv.z_text} · {where}" if lv.z_text else where
            lv.header = f"{lv.header} · {pd.ink.run_line(k)}"
            self.inspector.layer.show_layer(lv)
        except Exception:
            log.debug("ink layer panel", exc_info=True)
            self.inspector.layer.show_none()
        return True

    # ------------------------------------------------------------------ C3: Z split
    def _ink_main(self) -> str:
        """The ink (preset) the window's own plan prints with."""
        from ..services import multimat as MM_SVC
        nz = None
        fn = getattr(self.settings, "nozzle", None)
        if callable(fn):
            try:
                nz = fn()
            except Exception:
                nz = None
        try:
            return MM_SVC.default_preset_ref(None if nz is None else str(nz))
        except Exception:
            return str(nz or "")

    def _ink_grid(self) -> tuple[int, float]:
        """(layers, layer height µm) of the grid a split is placed on: the single-ink plan's, else (only a result by
        height) the result's; (0, 0.0) without either."""
        ps = self._plans.get("stl") if isinstance(getattr(self, "_plans", None), dict) else None
        if ps is not None:
            return int(ps.plan.n_layers), float(ps.plan.profile.layer_height_um)
        pd = getattr(self, "_ink_pd", None)
        if pd is not None and pd.ink.mode == "height" and pd.ink.runs:
            return int(pd.ink.n), float(pd.ink.runs[0].dz_um)
        return 0, 0.0

    def _ink_grid_is_plan(self) -> bool:
        return isinstance(getattr(self, "_plans", None), dict) and self._plans.get("stl") is not None

    def _ink_split_n(self) -> int:
        """The layers a split numbers (`_ink_grid`)."""
        return self._ink_grid()[0]

    def _ink_split_layer(self, k: int) -> Optional[int]:
        """Layer k on screen as a layer of the single-ink plan's grid (None where a split cannot be placed)."""
        if self._ink_shown and self._ink_pd is not None:
            ink = self._ink_pd.ink
            if ink.mode != "height":
                return None
            ps = self._plans.get("stl")
            dz = float(ps.plan.profile.layer_height_um) if ps is not None else float(ink.runs[0].dz_um)
            return int(round(self._ink_pd.z_bottom(k) / dz)) if dz > 0 else None
        return int(k)

    def split_offer(self) -> tuple[bool, str]:
        """(Split here on, why not) — on the Slice STL view with a plan; not on a result by body."""
        if not self._ink_on_stl() or not getattr(self, "_ws_has_plan", False):
            return False, ""
        if self._ink_shown and self._ink_pd is not None and self._ink_pd.ink.mode == "body":
            return False, ("Split here works on the single-ink plan's layers: here every body has its own ink. "
                           "Show the single-ink plan to split it by height.")
        return self._ink_split_n() > 0, ""

    def _ink_update_split_button(self) -> None:
        fn = getattr(self.ws, "set_split_enabled", None)
        if not callable(fn):
            return
        on, tip = self.split_offer()
        try:
            fn(on, tip)
        except Exception:
            log.debug("split button", exc_info=True)

    def _ink_presets(self) -> list[dict]:
        from ..services import multimat as MM_SVC
        try:
            return MM_SVC.available_presets()
        except Exception:
            return []

    def _ink_fill_split_menu(self, k: int, menu: QMenu) -> None:
        """The layer slider's Split here menu for layer k."""
        menu.clear()
        on, tip = self.split_offer()
        kk = self._ink_split_layer(k) if on else None
        n = self._ink_split_n()
        if not on or kk is None or n <= 0:
            a = menu.addAction(tip or "Split here needs a sliced plan on the Slice STL view")
            a.setEnabled(False)
            return
        kk = max(0, min(int(kk), n - 1))
        have = self.bands()
        bands = have or [(0, self._ink_main())]
        cur = next(ink for b0, ink in reversed(bands) if b0 <= kk)
        head = menu.addAction(f"Split at layer {kk:,} (of 0–{n - 1:,})")
        head.setEnabled(False)
        presets = self._ink_presets()
        for side, title in (("above", f"Layers {kk:,}–{n - 1:,} print with"),
                            ("below", f"Layers 0–{kk - 1:,} print with" if kk > 0 else "Layers below print with")):
            sub = menu.addMenu(title)
            sub.setToolTipsVisible(True)
            if side == "below" and kk == 0:
                sub.setEnabled(False)
                continue
            if side == "below":
                cur_side = next(ink for b0, ink in reversed(bands) if b0 <= kk - 1)
            else:
                cur_side = cur
            for p in presets:
                a = sub.addAction(f"ink {p['id']}")
                a.setCheckable(True)
                a.setChecked(p["id"] == cur_side)
                a.setToolTip(str(p.get("label") or p["id"]))
                a.triggered.connect(lambda _=False, ink=p["id"], s=side, at=kk: self.split_here(at, ink, s))
        bounds = [b0 for b0, _ink in bands if b0 > 0]
        if bounds or (have and IP.is_split(have, self._ink_main())):
            menu.addSeparator()
            for b0 in bounds[:12]:
                a = menu.addAction(f"Remove the split at layer {b0:,}")
                a.triggered.connect(lambda _=False, b=b0: self.remove_split(b))
            a = menu.addAction("Remove every split")
            a.triggered.connect(lambda _=False: self.clear_splits())
        menu.addSeparator()
        a = menu.addAction("Open in the multi-material tool…")
        a.setToolTip("The typed segments there show the same bands")
        a.triggered.connect(lambda _=False: self.open_inks_tool())

    def split_here(self, k: int, ink: str, side: str = "above") -> None:
        """Layers k … the band's top (side "above") or the band's bottom … k − 1 ("below") print with `ink`."""
        n = self._ink_split_n()
        if n <= 0:
            return
        before = self.bands() or [(0, self._ink_main())]
        after = IP.split(before, n, int(k), str(ink), side)
        where = f"layers {int(k):,}–{n - 1:,}" if side != "below" else f"layers below {int(k):,}"
        self._ink_set_bands(after, f"Z split: {where} in ink {ink}")

    def remove_split(self, k: int) -> None:
        n = self._ink_split_n()
        have = self.bands()
        if n <= 0 or not have:
            return
        self._ink_set_bands(IP.unsplit(have, n, int(k)), f"Z split at layer {int(k):,} removed")

    def clear_splits(self) -> None:
        self._ink_set_bands([], "Z split removed")

    def bands(self) -> list:
        """The material map's Z bands [(first layer, ink)] on the split grid (`_ink_grid`: the single-ink plan's
        layers), as the command line rounds them ([] = no split, or no grid to put them on)."""
        n, h = self._ink_grid()
        return IP.bands_from_map(self.material_map.z_bands, n, h)

    def material_band_layers(self) -> Optional[list]:
        """1.9: for the Materials panel — the layers (first, last) of each of the map's Z bands on the split grid, in
        the map's order (None for a band that takes no layer); None without a grid."""
        n, h = self._ink_grid()
        mm = self.material_map
        if n <= 0 or not mm.z_bands:
            return None
        out, k, lo = [], 0, 0.0
        for b in mm.z_bands:
            k1 = n if b.top_um is None else min(n, k + int(math.floor((float(b.top_um) - lo) / h + 0.5)))
            out.append((k, k1 - 1) if k1 > k and k < n else None)
            if b.top_um is None:
                break
            k, lo = k1, float(b.top_um)
        return out

    def _ink_set_bands(self, bands: list, text: str) -> None:
        """A split edited on the slider: the bands (on the split grid) become the material map's Z bands — one step of
        the map's undo — and are regenerated per ink in the background."""
        n, h = self._ink_grid()
        if n <= 0:
            return
        bands = IP.normalize(bands, n) if bands else []
        if bands and not IP.is_split(bands, self._ink_main()):
            bands = []
        mm = self.material_map
        colour = {b.ink: b.colour for b in mm.z_bands}
        tops = [(ink, top, colour.get(ink, "")) for ink, top in IP.map_bands(bands, n, h)] if bands else []

        def fn(m: Any) -> None:
            m.set_z_bands(tops)
            if tops:
                m.set_method("height")
            elif m.method == "height":
                m.set_method(None)
        if self.material_edit(text, fn) and tops:
            self.regenerate_inks()

    def _ink_key(self) -> tuple:
        return tuple((b.ink, b.top_um) for b in self.material_map.z_bands)

    def _ink_map_changed(self) -> None:
        """The material map changed (an edit, its undo / redo, the sheet writing back): the slider's bands, the views'
        colours and the tool's typed segments follow it.  Undo / redo of a band edit regenerates the inks, as a split
        made on the slider does."""
        key = self._ink_key()
        changed = key != self._ink_bands_key
        self._ink_bands_key = key
        if changed:
            self._ink_write_segments()
            if self._ink_pd is not None and self._ink_pd.ink.mode == "height":
                self._ink_stale = True           # the shown result was sliced with the old bands:
                self._ink_want = "plan"          # the single-ink plan with the new bands until it is regenerated
            if not key and self._ink_state == "running":
                self.cancel_inks()
        self._ink_refresh()
        undo = getattr(self, "undo", None)
        if changed and key and getattr(undo, "_suspend", 0) and self.bands() and \
                IP.is_split(self.bands(), self._ink_main()):
            self.regenerate_inks()

    # hooks on the material map (MaterialMixin)
    def _c4_changed(self) -> None:
        super()._c4_changed()
        self._ink_map_changed()

    def material_model_changed(self, new_document: bool) -> None:
        super().material_model_changed(new_document)
        self._ink_bands_key = self._ink_key()

    def material_restore(self, d: Optional[dict]) -> None:
        super().material_restore(d)
        self._ink_bands_key = self._ink_key()

    # ------------------------------------------------------------------ project
    def _g3_open_finish(self, *args, **kw):
        """A project saved with the older split bands (layers of the single-ink plan, its own "inks" entry) opens with
        them in the material map: each band's start × the project's layer height (not an edit: the project's own)."""
        proj = getattr(self, "_g3_proj", None)
        super()._g3_open_finish(*args, **kw)
        inks = (getattr(proj, "data", None) or {}).get("inks") if proj is not None else None
        if not inks or self.material_map.z_bands:
            return
        try:
            bands = [(int(k), str(ink)) for k, ink in inks.get("bands") or []]
            n = int(inks.get("layers") or 0)
            prof = self.settings.state().prof
            h = float(prof.layer_height_um) if prof is not None else 0.0
        except Exception:
            log.warning("the project's Z split could not be read", exc_info=True)
            return
        if not (bands and n > 0 and h > 0):
            if bands:
                self.toast("warn", "The project's Z split was not read: its layer height is not known.")
            return
        try:
            self.material_map.set_z_bands(IP.map_bands(bands, n, h))
            self.material_map.set_method("height")
        except Exception as exc:
            self.toast("warn", f"The project's Z split was not read: {exc}")
            return
        self._c4_changed()

    # ------------------------------------------------------------------ the banner
    def _ink_swatches(self, ink: Any, limit: int = 3) -> str:
        """The inks' swatches for the banner's one line (the app's caption rule: one line, at most 100 characters):
        the first `limit` inks, then "+ n more" (all of them are in the line's tooltip)."""
        from . import viewdata as VD
        colors = VD.view_colors(self.theme)
        pal = ink.palette(colors)
        inks = list(ink.inks())
        parts = [f"<span style='color:{pal[s]}'>■</span>&nbsp;ink {IP.INK_LETTERS[s]} ({A.esc(i)})"
                 for s, i in inks[:limit]]
        if len(inks) > limit:
            parts.append(f"+ {len(inks) - limit} more")
        return " &nbsp; ".join(parts)

    def _ink_tip(self, b: Any, text: str) -> None:
        """The full sentence behind the banner's one line (its tooltip)."""
        lab = getattr(b, "_text", None)
        if lab is not None:
            lab.setToolTip(text)

    def _ink_update_banner(self) -> None:
        b = getattr(self, "ink_banner", None)
        if b is None:
            return
        b.clear_actions()
        if not self._ink_on_stl():
            b.setVisible(False)
            return

        def btn(text: str, role: str, slot, tip: str = "", icon: Optional[str] = None) -> None:
            w = Button(text, role, icon_name=icon, tooltip=tip)
            w.clicked.connect(lambda _=False: slot())
            b.add_action(w)

        ps = self.ps if getattr(self.ps, "kind", None) == "stl" else None
        split_ink = self._ink_split_ink(ps.plan if ps is not None and self._ink_grid_is_plan() else None)
        st = self._ink_state
        if st == "running":
            mm = self.material_map
            segs = mm.segments_text() if mm.z_bands and mm.method != "body" else ""
            b.set("info", "<b>Regenerating the tool paths per ink</b> in the background, as the multi-material tool "
                          "slices them" + (f" — segments {A.esc(segs)}" if segs else "") + "…")
            btn("Cancel", "secondary", self.cancel_inks, "Stop the slice of the inks")
        elif st == "building":
            b.set("info", "<b>Preparing the inks' views…</b>")
            btn("Cancel", "secondary", self.cancel_inks)
        elif st == "failed":
            why = str(self._ink_why or "")
            short = why if len(why) <= 60 else why[:57].rstrip() + "…"
            b.set("warn", f"<b>Per-ink slice failed</b>: {A.esc(short)}")      # one line; the reason in full in its tooltip
            self._ink_tip(b, f"The tool paths per ink could not be made: {why}")
            btn("Open the multi-material tool…", "secondary", self.open_inks_tool)
            btn("Regenerate", "ghost", self.regenerate_inks, icon="refresh-cw")
        elif self._ink_shown and self._ink_pd is not None:
            ink = self._ink_pd.ink
            # one line (the caption rule); the order in words and the source in the line's tooltip
            b.set("warn" if self._ink_stale else "ok",
                  f"<b>Tool paths per ink</b>, in print order: {self._ink_swatches(ink)}"
                  + (" <i>(changed: Regenerate)</i>" if self._ink_stale else ""))
            self._ink_tip(b, f"Tool paths per ink{(' of ' + ink.source) if ink.source else ''}, in print order: "
                             f"{ink.order_line()}" + (" The assignment changed since: Regenerate to see it."
                                                      if self._ink_stale else ""))
            btn("Single-ink plan", "secondary", self.show_single_plan,
                "The window's own plan (one ink); a Z split stays coloured on it")
            btn("Regenerate", "primary" if self._ink_stale else "ghost", self.regenerate_inks,
                "Slice the inks again (in the background)", icon="refresh-cw")
            btn("Multi-material…", "ghost", self.open_inks_tool)
        elif split_ink is not None:
            ready = self._ink_pd is not None and not self._ink_stale
            b.set("info", f"<b>Z split</b>: {self._ink_swatches(split_ink)}" + ("" if ready else " · Regenerate to slice"))
            self._ink_tip(b, f"Z split: {split_ink.order_line()}"
                             + ("" if ready else " The tool paths per ink are made when it is regenerated."))
            if ready:
                btn("Show the inks", "primary", self.show_inks, "The tool paths per ink, in print order")
            else:
                btn("Regenerate", "primary", self.regenerate_inks, "Slice per ink (in the background)",
                    icon="refresh-cw")
            btn("Remove the split", "secondary", self.clear_splits)
            btn("Multi-material…", "ghost", self.open_inks_tool)
        elif self._ink_pd is not None:
            ink = self._ink_pd.ink
            b.set("info", f"<b>Tool paths per ink ready</b>: {self._ink_swatches(ink)}"
                          + (" <i>(changed since)</i>" if self._ink_stale else ""))
            self._ink_tip(b, f"The tool paths per ink are ready: {ink.order_line()}"
                             + (" The assignment changed since." if self._ink_stale else ""))
            btn("Show the inks", "primary", self.show_inks, "The tool paths per ink, in print order")
            btn("Multi-material…", "ghost", self.open_inks_tool)
        else:
            b.setVisible(False)
            return
        b.finish_actions()
        b.setVisible(True)


def C_takes(ws: Any, method: str) -> bool:
    return callable(getattr(ws, method, None))


__all__ = ["InkViewMixin", "InkBanner"]
