"""
ajslice.gui.param_controller — Active profile, parametric structures, plan install/clear, calibration images,
electrode card, optimizer, and unsaved design workflows for MainWindow.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QTimer

from ..services import helpers as H
from ..services import jobs as J
from . import adapters as A
from .inspector import sev_colours
from .param_panel import COUPON_EXPECTED, JOINT_EXPECTED, generate
from .slice_controller import PlanState, plain
from .stl_panel import UNSAVED_TEXT
from .widgets import Banner, Button

log = logging.getLogger("ajslice.gui")


#: 1.9 (B7): the parametric action bar's words
EXPORT_FRESH_TIP = ("Generated from the inputs on the page — the result is on screen. Export writes its .lsp, bands and "
                    "summary (Ctrl+E). Change an input to generate again.")
REGENERATE_TIP = "Builds the structure again from the inputs on the page and runs every check."
INPUTS_CHANGED = "Inputs changed since this result — Regenerate updates it; Export waits."
STALE_EXPORT_TOAST = "Inputs changed since this result — Regenerate first; Export writes only a fresh result."


class ParamControllerMixin:
    """Active profile, parametric structures, plan install/clear, calibration, electrode card, and optimizer."""

    # ------------------------------------------------------------------ ONE active profile
    def active_profile(self) -> tuple:
        """(nozzle, ProcessProfile) of the header — what the verdict, the diagnosis, the optimizer, the joint coupon and
        the export use."""
        st = self.settings.state()
        return st.nozzle, st.prof

    def apply_profile(self, nozzle, values: dict) -> None:
        """A change made in the optimizer sheet or on the joint-coupon page goes to the header (so the two can never
        differ)."""
        self.settings.set_values(dict(values or {}), nozzle=nozzle)

    # ------------------------------------------------------------------ 1.9 (B7): a result and its inputs
    def param_inputs(self) -> Optional[tuple]:
        """What a parametric Generate is made from, as one comparable value: the page's kind and every parameter
        Generate gets (the name included), the active profile, the calibration square and — for the shapes that take
        it — the reference set. None while no profile can be built or a field holds no value."""
        st = self.settings.state()
        if st.prof is None:
            return None
        from .param_panel import REFSET_KINDS
        kind = self.struct_card.current_kind()
        try:
            prm = json.dumps(self.struct_card.params(), sort_keys=True, default=str)
        except (TypeError, ValueError, KeyError):
            return None
        ref = bool(getattr(st, "reference_set", False)) and kind in REFSET_KINDS
        return (kind, prm, H.profile_key(st.prof), st.cal, ref)

    def param_result(self) -> Optional[PlanState]:
        """The parametric source's result (its generated plan), or None."""
        return (getattr(self, "_plans", None) or {}).get("param")

    def param_fresh(self) -> bool:
        """True when the parametric result was made from exactly the inputs on the page now (Export may write it)."""
        ps = self.param_result()
        inputs = getattr(ps, "inputs", None) if ps is not None else None
        return inputs is not None and inputs == self.param_inputs()

    def param_stale(self) -> bool:
        """True when there is a parametric result but an input changed since it was made."""
        return self.param_result() is not None and not self.param_fresh()

    def param_primary(self) -> None:
        """The action bar's button (Ctrl+Enter) on the parametric source: Export… for a fresh result, else
        Generate (or Regenerate after a change)."""
        if self.param_fresh() and not self.bg.busy("generate"):
            self.open_export()
        else:
            self.generate()

    def regenerate(self) -> None:
        """Regenerate (beside Export…, or the button itself after a change): Generate again with the page's inputs."""
        if self.source == "param":
            self.generate()

    def _drop_stale_export(self) -> None:
        """An input changed: the parametric export sheet (holding the older result) closes — Export waits for
        Regenerate."""
        sh = (getattr(self, "_export_sheets", None) or {}).get("param")
        if sh is not None and self.param_stale():
            try:
                if sh.isVisible():
                    sh.close_sheet()
            except RuntimeError:                       # a sheet already deleted with its window
                pass

    def _update_param_action(self, bar) -> None:
        """The action bar on the parametric source (1.9, B7): Generate before a result; Export… with Regenerate
        beside it while the result matches the inputs; Regenerate and an "inputs changed" line after a change (Export
        then waits: it never writes a result made from other inputs)."""
        from .slice_controller import plain as _plain
        st = self.settings.state()
        why = self.struct_card.invalid_reason()
        gen_busy = self.bg.busy("generate")
        gate = None
        if st.prof is None:
            gate = ("fail", A.esc(st.error or "the profile cannot be built"))
        elif not st.valid:
            gate = ("fail", "A setting holds an invalid value — fix the field outlined in red.")
        elif why:
            gate = ("fail", A.esc(why))
        elif gen_busy:
            job = self.bg.job("generate")
            gate = ("info", "Generating and checking the structure…" if job is None else
                    f"Generating and checking the lattice… {J.fmt_duration(job.elapsed_s())}")
            if job is not None:
                bar.set_idle("Generate", enabled=False, gate=gate, icon_name="play",
                             tooltip="Generating — Cancel (Esc) stops it; nothing is made.",
                             cancel="Cancel generating")
                return
        self._drop_stale_export()
        has = self.param_result() is not None
        fresh = has and not gen_busy and self.param_fresh()
        if fresh:
            bar.set_idle("Export…", enabled=True, icon_name="download", second="Regenerate",
                         second_tip=REGENERATE_TIP, tooltip=EXPORT_FRESH_TIP)
            return
        est = ("", "")
        if gate is None and self.struct_card.current_kind() == "lattice":
            est = getattr(self.struct_card.lattice, "action_estimate", lambda: ("", ""))()
        text = "Regenerate" if has else "Generate"
        note = INPUTS_CHANGED if has and gate is None else None
        bar.set_idle(text, enabled=gate is None, gate=gate, icon_name="refresh-cw" if has else "play",
                     estimate=est[0], estimate_tip=est[1], note=note,
                     tooltip=(REGENERATE_TIP if has else "Builds the structure and runs every check (Ctrl+Enter).")
                     if gate is None else _plain(gate[1]))

    # ------------------------------------------------------------------ parametric
    def generate(self) -> None:
        st = self.settings.state()
        if st.prof is None or not st.valid or self.struct_card.invalid_reason() or self.bg.busy("generate"):
            return
        kind = self.struct_card.current_kind()
        params = self.struct_card.params()
        inputs = self.param_inputs()                  # 1.9 (B7): what this result is made from
        self.struct_card.show_error(None)
        from .param_panel import REFSET_KINDS         # passed only when on (the pad, wavy wall and grid take it)
        ref = bool(getattr(st, "reference_set", False)) and kind in REFSET_KINDS and kind != "lattice"
        # 1.9: what Generate is called with, kept with its result — a project saves it and gives the result back
        args = dict(kind=kind, params=params, passes=int(st.passes), cal=st.cal, reference_set=ref)
        self._start_generate(args, st.prof, inputs)

    def _start_generate(self, args: dict, prof: Any, inputs: Optional[tuple]) -> None:
        """Generate in the background with `args` (`generate`'s arguments) and `prof`; its result carries `inputs`
        and `args` (`_generated`)."""
        from . import window as _W
        gen_fn = getattr(_W, "generate", generate)
        kind, params = args["kind"], args["params"]
        done = (lambda g, inputs=inputs, args=args: self._generated(g, inputs, args))
        if kind == "lattice":
            self.bg.submit_job("generate", gen_fn, kind, params, prof, int(args["passes"]), args["cal"],
                               on_done=done, on_error=self._generate_failed)
            self._gen_label = params.get("name") or self.struct_card.lattice.name.text() or "the lattice"
            self._ws("set_busy", f"Generating {self._gen_label}…")
            self._set_cancel(True)
            self._gen_timer.start()
        else:
            ref = {"reference_set": True} if args.get("reference_set") else {}
            self.bg.submit("generate", gen_fn, kind, params, prof, int(args["passes"]), args["cal"],
                           on_done=done, on_error=self._generate_failed, **ref)
        self._update_action()

    def param_result_state(self) -> Optional[dict]:
        """1.9: the parametric result as a project keeps it — what Generate was called with and the inputs it was made
        from (the profile among them, exactly) — or None without a result.  Generate is deterministic, so the
        project's result is made again from this when it opens (`restore_param_result`)."""
        ps = self.param_result()
        args = getattr(ps, "gen_args", None) if ps is not None else None
        inputs = getattr(ps, "inputs", None) if ps is not None else None
        if not args or not inputs:
            return None
        return {"args": dict(args), "inputs": list(inputs)}

    def restore_param_result(self, d: Optional[dict]) -> bool:
        """Make a project's parametric result again (`param_result_state`), in the background, with the profile it
        was made with: fresh when the page holds the same inputs, else shown as made from other inputs (Regenerate,
        Export waits) — as it was when the project was saved.  True when started."""
        if not d or self.bg.busy("generate"):
            return False
        try:
            args = dict(d["args"])
            inputs = tuple(d["inputs"])
            prof = H.profile_from_key(inputs[2])
            args["params"] = dict(args["params"])
        except (KeyError, TypeError, ValueError, IndexError):
            log.warning("the project's parametric result could not be read", exc_info=True)
            return False
        self._start_generate(args, prof, inputs)
        return True

    def cancel_generate(self) -> bool:
        """Stop a running lattice Generate — nothing is made; the previous result stays."""
        if not self.bg.cancel("generate"):
            return False
        self._generate_ended()
        self.toast("warn", "Generating the lattice was cancelled — nothing was made.")
        self._update_action()
        return True

    def _generate_ended(self, ok: bool = False) -> None:
        if getattr(self, "_echem_waits", False) and not ok:
            self._echem_waits = False
            self.ws.echem_page().set_pending(None)
        if getattr(self, "_gen_timer", None) is not None:
            self._gen_timer.stop()
        if self.job is None or not self.job.running:
            self._ws("set_busy", None)
            self._set_cancel(False)

    def _generate_failed(self, exc: BaseException) -> None:
        self._generate_ended()
        from .tasks import JobCancelled
        if isinstance(exc, JobCancelled):
            return
        if self.struct_card.current_kind() == "lattice":
            from ..services.plain import lattice_limit_text
            lt = lattice_limit_text(str(exc))            # the generator's refusal in plain words + the nearest value
            self.struct_card.show_error(lt.line())
            self.struct_card.error.setToolTip(lt.raw)
        else:
            self.struct_card.show_error(str(exc))
        self._update_action()

    def _generated(self, g: dict, inputs: Optional[tuple] = None, args: Optional[dict] = None) -> None:
        self._generate_ended(ok=True)
        plan = g["plan"]
        status = g["status"]
        if g["kind"] == "lattice":
            self.struct_card.lattice.set_generated(g)     # the generator's name and the plan's own height / time
        ps = PlanState(kind="param", plan=plan, summary=g["summary"], lean=list(g["lean"] or []), notes=[],
                       statuses=list(status.get("statuses") or []), ranges=list(status.get("ranges") or []),
                       source=status.get("source") or "", status_note=status.get("note"), key=g["key"],
                       coupon=g.get("coupon"), struct_kind=g["kind"])
        ps.inputs = inputs                                # 1.9 (B7): the inputs it was made from (None: never fresh)
        ps.gen_args = args                                # 1.9: what Generate was called with (projects keep it)
        if g["kind"] in ("coupon", "joint"):
            self.struct_card.set_coupon(g.get("coupon"))
        if g["kind"] == "pad":
            self.struct_card.set_coverage(g.get("coverage"))
        self._install(ps)
        if getattr(self, "_echem_waits", False):
            self._echem_waits = False
            if self.ws.echem_page().pending():
                self.ws.echem_page().set_pending(None)
        self._update_action()

    # ------------------------------------------------------------------ install / clear
    def explain_fn(self, ps: PlanState) -> Callable[[int], Optional[dict]]:
        def fn(k: int) -> Optional[dict]:
            k = int(k)
            if not A.needs_explain(ps.statuses, k):
                return None
            if k not in ps.explain_cache:
                ps.explain_cache[k] = H.explain_for(ps.result, ps.plan, k, A.status_at(ps.statuses, k))
            return ps.explain_cache[k]
        return fn

    def _install(self, ps: PlanState) -> None:
        """A new plan for ITS source: shown when that source is in view, kept for it otherwise."""
        old = self._plans.get(ps.kind)
        self._plans[ps.kind] = ps
        if old is not None and old.key != ps.key:
            self._drop_export(ps.kind)
        if ps.kind != self._view:
            self._refresh_all()
            where = "Slice STL (Ctrl+1)" if ps.kind == "stl" else "Parametric (Ctrl+2)"
            self.toast("ok", f"{ps.plan.name} is ready — {where} shows it.")
            return
        self._display(ps)

    def _present(self, kind: str) -> None:
        """Show `kind`'s own state: its plan, else (STL) its model as loaded, else the empty state."""
        if self.ps is not None:
            try:
                self.ps.layer_k = int(self.ws.layer()) if self._ws_has_plan else 0
                self.ps.ws_mode = str(self.ws.mode()) if self._ws_has_plan else None
            except Exception:
                self.ps.layer_k, self.ps.ws_mode = 0, None
        for sh in self._export_sheets.values():  # the other source's export sheet never stays over this one
            if sh.isVisible():
                sh.close_sheet()
        self._view = kind
        if kind != "stl" and self.job is not None and self.job.running:
            self._ws("set_busy", None)          # the STL slice's overlay stays with the STL source
        ps = self._plans.get(kind)
        m = self.model
        if kind == "stl" and m is not None:     # the STL source's model first, then its plan: the Model view stays
            mask = m.ov.get("mask") if m.ov is not None else None
            if ps is not None:
                self._ws_has_plan = False
            self._ws_show_model(m, mask, self._scale_eff() or 1.0)
        if ps is not None:
            self._display(ps, keep_layer=True)
            return
        self._clear_display()
        if not (kind == "stl" and m is not None):
            self._show_empty(kind)
        self._refresh_all()

    def _display(self, ps: PlanState, keep_layer: bool = False) -> None:
        """Inspector, status bar and header first; the workspace last, guarded (atomic, never half-shown)."""
        self.ps = ps
        self._ws_errors = set()
        self._explain = self.explain_fn(ps)
        ins = self.inspector
        ins.set_has_plan(True)
        self._show_errors(ps.errors)
        self._show_verdict()
        ins.flags.set_flags(ps.plan.flags)
        ins.set_flag_count(len(A.group_flag_rows(H.flags_table(ps.plan.flags, {"fail", "warn"}))))
        basis = (ps.summary.get("lean") or {}).get("basis") or (
            f"per-layer lean from the user's layer-height estimate {ps.plan.profile.layer_height_um:g} µm [ASSUMED]")
        from ..services.plain import growth_assumed
        ins.lean.set_lean(H.lean_table(ps.lean, ps.plan.profile.critical_angle_deg), basis,
                          growth_assumed(ps.plan.profile))
        note = H.compact_note(ps.summary, ps.plan.profile)
        ins.notes.set_notes(A.notes_lines(ps.summary, ps.notes, note),
                            ps.summary.get("provenance") or ps.plan.profile.provenance_lines(), ps.source,
                            ps.status_note, ps.mesh_notes, H.extra_summary(ps.summary),
                            profile=ps.plan.profile)
        ins.notes.set_log(self.last_job if ps.kind == "stl" else None)
        ins.layer.show_ranges(ps.ranges, bool(ps.statuses))
        self.library.save_form.set_plan(ps.plan, self.library.root_path())
        self._refresh_all()
        from .viewdata import model_skin
        skin = model_skin(ps)
        kw = {}
        own = getattr(ps, "mesh", None)
        if own is not None and skin is not own:         # 1.9: an optimizer design — its own mesh for the Echem inset
            from . import contracts as C
            if C.takes_keywords(self.ws, "show_plan", ("part_mesh",)):
                kw["part_mesh"] = own
        ok = self._ws("show_plan", ps.plan, ps.statuses, ranges=ps.ranges, mesh=skin, explain=self._explain, **kw)
        if not ok:
            try:
                self.ws.clear_plan()
            except Exception:
                log.exception("workspace.clear_plan after a failed show_plan")
        self._ws_has_plan = ok
        if ok and keep_layer and ps.layer_k and ps.plan.n_layers:
            self._ws("set_layer", min(int(ps.layer_k), ps.plan.n_layers - 1))
        if ok and keep_layer and ps.ws_mode:
            self._ws("set_mode", ps.ws_mode)    # the view the user left this source in
        self._show_layer()
        ins.summary_scroll.verticalScrollBar().setValue(0)
        ins.fit_split()
        self._show_electrode(ps)
        self._diagnose(ps)
        if ps.kind == "stl":                    # 1.9 (D2): "What Tartnik found" reads the slice's lines from it
            self.model_card.found_slice(ps.result, ps.reasons)

    def _clear_plan(self, kind: str = "stl") -> None:
        """Forget `kind`'s plan (a new model, New / Reset); the display clears when that source is in view."""
        self._plans[kind] = None
        self._drop_export(kind)
        if self._view == kind:
            self._clear_display()

    def _drop_export(self, kind: str) -> None:
        sh = self._export_sheets.pop(kind, None)
        if sh is not None:
            if self._export_sheet is sh:
                self._export_sheet = None
            sh.dispose()

    def _clear_display(self) -> None:
        self.ps = None
        self._export_sheet = None
        if self._ws_has_plan:
            self._ws("clear_plan")
        self._ws_has_plan = False
        self.inspector.set_has_plan(False)
        self.inspector.errors.hide()
        self.inspector.stale.hide()
        self.inspector.set_flag_count(0)
        self.library.save_form.set_plan(None, None)

    # ------------------------------------------------------------------ calibrate from images
    def open_calib_images(self, design: Optional[str] = None) -> Any:
        """Calibrate from images…: the sheet over the window; `design` "auto" | "joint" (the coupon page it was opened
        from)."""
        from .calib_page import IMAGE_FILTER, CalibImagesSheet
        sh = getattr(self, "_calib_sheet", None)
        if sh is None:
            def pick_images():
                fn = getattr(self.dialogs, "open_paths", None)
                if callable(fn):
                    return fn("Images of the printed coupon", "", IMAGE_FILTER)
                p = self.dialogs.open_path("An image of the printed coupon", "", IMAGE_FILTER)
                return [p] if p else []
            sh = CalibImagesSheet(self.centralWidget(), bg=self.bg, toast=self.toast, pick_images=pick_images,
                                  pick_folder=lambda: self.dialogs.folder("Folder for the sheet, overlays and "
                                                                          "provenance (never the image folder)", ""),
                                  pick_file=lambda: self.dialogs.open_path("The printed coupon", "",
                                                                           "Coupon (*.lsp *.json)"),
                                  ask=getattr(self.dialogs, "ask", None),
                                  profile=lambda: self.settings.state().prof, theme=self.theme)
            sh.fitRequested.connect(self._fit_from_images)
            self._calib_sheet = sh
            if design in ("auto", "joint"):
                sh.set_design(design)
        elif design in ("auto", "joint") and sh.design.currentData() != design and not sh.entries:
            sh.set_design(design)
        sh.open_sheet()
        return sh

    def _fit_from_images(self, csv_path: str, kind: str) -> None:
        """The sheet Calibrate from images wrote → Parametric › Coupon (or Joint) › Fit a measured preset, fitted."""
        sh = getattr(self, "_calib_sheet", None)
        if sh is not None:
            sh.close_sheet()
        self.set_source("param")
        self.struct_card.kind.set_current("joint" if kind == "joint" else "coupon", emit=True)
        self.struct_card.load_sheet_path(csv_path, fit=True)

    # ------------------------------------------------------------------ the electrode card
    def _show_electrode(self, ps: Optional[PlanState] = None) -> None:
        """`electrode.electrode_metrics` of the plan on screen (worker thread, cached per ink) → the inspector card."""
        ps = ps if ps is not None else self.ps
        card = self.inspector.electrode
        if ps is None or ps.plan is None:
            card.hide()
            return
        from .electrode_card import compute, ink_key
        ink = self.settings.ink()
        key = ink_key(ink)
        card.show()
        if key in ps.electrode:
            card.set_metrics(ps.electrode[key])
            return
        card.set_pending()
        obj = ps.plan
        prof = ps.plan.profile

        def done(m, ps=ps, key=key) -> None:
            ps.electrode[key] = m
            if self.ps is ps and ink_key(self.settings.ink()) == key:
                card.set_metrics(m)
                self.inspector.fit_split()
        self.bg.submit("electrode", compute, obj, prof, ink, on_done=done,
                       on_error=lambda e: card.set_metrics({"error": str(e)}))

    def _ink_changed(self) -> None:
        self._show_electrode()
        sh = getattr(self, "_opt_sheet", None)
        if sh is not None and hasattr(sh, "refresh_electrode"):
            sh.refresh_electrode()

    def focus_ink(self) -> None:
        """The electrode card's "Add the ink…": Settings › Ink, opened and focused."""
        self.set_panel("left", True)
        self.settings.focus_ink()

    def _diagnose(self, ps: PlanState) -> None:
        """`candidates.diagnose(result)` in the background: its DETAIL reasons — an edge detail finer than one printed
        line — become a warning sentence in the verdict and offer Optimize.  STL slices only; once."""
        if ps.kind != "stl" or ps.result is None or ps.reasons is not None or ps.optimized:
            return
        from .window import optimizer_available
        if not optimizer_available()[0]:
            return
        import importlib

        def work(res):
            return list(importlib.import_module("ajslice.optimize.candidates").diagnose(res).reasons)

        def done(reasons, ps=ps) -> None:
            ps.reasons = list(reasons or [])
            if self.ps is ps and any(getattr(r, "code", "") == "DETAIL" for r in ps.reasons):
                self._show_verdict()
                self.inspector.fit_split()
        self.bg.submit("diagnose", work, ps.result, on_done=done,
                       on_error=lambda e, ps=ps: (log.info("diagnose failed: %s", e), setattr(ps, "reasons", [])))

    def _show_verdict(self) -> None:
        ps = self.ps
        if ps is None:
            return
        from .window import optimizer_available
        zero = ps.kind == "stl" and not ps.plan.n_layers and (
            any("zero-height" in str(n) for n in ps.notes) or
            (ps.mesh is not None and float(ps.mesh.extents[2]) <= 1e-12))
        v = A.verdict_for(ps.plan, ps.summary, ps.statuses, ps.ranges, ps.lean, stl_mode=ps.kind == "stl",
                          outline_only=ps.outline_only, result_sug=ps.sug, colours=sev_colours(), zero_height=zero,
                          reasons=ps.reasons or (), optimized=self.f2_is_design(ps))
        coupon = ps.kind == "param" and ps.struct_kind in ("coupon", "joint")
        from ..services import plain as P
        info = P.coupon_sentence() if coupon else None
        detail = (COUPON_EXPECTED if ps.struct_kind == "coupon" else JOINT_EXPECTED) if coupon else None
        self.inspector.verdict.show_verdict(v, info=info, info_detail=detail, prompt_hidden=ps.prompt_hidden)
        ok, why = optimizer_available()
        self.inspector.verdict.set_optimizer_available(ok, why)

    def f2_is_design(self, ps: Optional[PlanState] = None) -> bool:
        """The STL source's plan is an optimized design: one the optimizer made in this session (Use this design), or
        a reopened STL that ajslice exported (its 80-byte header) — never offered "Optimize for AJ…" again."""
        ps = ps if ps is not None else self.ps
        if ps is None or ps.kind != "stl":
            return False
        if ps.optimized:
            return True
        return bool(getattr(self.model, "design", None))

    # ------------------------------------------------------------------ optimizer
    def slice_as_is(self) -> None:
        """The prompt's *Slice as is*: keep this slice; the prompt folds away (Optimize stays in the ⋯ menu)."""
        if self.ps is None:
            return
        self.ps.prompt_hidden = True
        self.inspector.verdict.set_prompt_hidden(True)
        self.inspector.stepper.set_states(self._stepper_states(export=False))
        self.toast("info", "Kept as sliced — Export (Ctrl+E) saves it. Optimize for AJ… stays in the ⋯ menu.")
        self.inspector.fit_split()

    def _optimize_gate(self) -> tuple[bool, str]:
        from .window import optimizer_available
        ok, why = optimizer_available()
        if not ok:
            return False, why
        if self.ps is None or self.ps.kind != "stl":
            return False, "Slice an STL first — the optimizer redesigns a sliced model (Slice STL, Ctrl+1)."
        if self.job is not None and self.job.running:
            return False, "A slice is running."
        return True, "Redesign the shape so it prints — 2–3 candidates side by side (Ctrl+Shift+O)."

    def open_optimizer(self) -> None:
        ok, why = self._optimize_gate()
        if not ok:
            self.toast("info", why)
            return
        ps = self.ps
        self._ensure_opt_sheet()
        v = A.verdict_for(ps.plan, ps.summary, ps.statuses, ps.ranges, ps.lean, stl_mode=True,
                          reasons=ps.reasons or ())
        first = next((ln.sentence for ln in v.lines if ln.severity == "fail"), None) or \
            next((ln.sentence for ln in v.lines), "")
        model = self.model
        if model is not None and getattr(model, "unsaved", False) and model.origin is not None:
            model = model.origin
        self._opt_sheet.set_source(ps, model=model, nozzle=self.settings.nozzle(), reason=first,
                                   reasons=ps.reasons or (), size=self.model_card.size_request())
        self.inspector.verdict.b_opt.set_role("secondary")
        self._opt_sheet.open_sheet()

    def _ensure_opt_sheet(self) -> None:
        """The optimizer sheet, made once (its signals connected; 1.9: the window's kept *Same designs on any computer*
        put in, and its clicks recorded for undo)."""
        from .optimizer import OptimizerSheet
        if getattr(self, "_opt_sheet", None) is None:
            from .undo import apply_optimizer_state, optimizer_state
            kept = optimizer_state(self, full=True)          # 1.9: the choices kept for it (a project's, undo's)
            self._opt_sheet = OptimizerSheet(self.centralWidget(), bg=self.bg, toast=self.toast,
                                             pick_folder=self._pick_folder, theme=self.theme,
                                             active_profile=self.active_profile,
                                             apply_profile=self.apply_profile, ink=self.settings.ink,
                                             ask=lambda *a: self._g3_ask(*a, "keep"),
                                             slice_options=lambda: {k: getattr(self.settings.state(), k, None)
                                                                    for k in ("edge", "order", "thin", "growth")})
            self._opt_sheet.useRequested.connect(self.use_candidate)
            self._opt_sheet.closed.connect(lambda: self.inspector.verdict.b_opt.set_role("primary"))
            self._opt_sheet.runChanged.connect(self._g3_opt_run_changed)
            self._opt_sheet.runFinished.connect(self._g3_opt_finished)
            # 1.9: *Same designs on any computer*, the intent and the two removal choices are kept in projects and
            # undo — the values the window kept for them (a project's, an undo step's) go into the new sheet, and a
            # click on one is an undo step
            apply_optimizer_state(self, kept)
            if getattr(self, "undo", None) is not None:
                sh = self._opt_sheet
                for sig in (sh.work_budget.toggled, sh.allow.toggled, sh.lose.toggled, sh.intent.changed):
                    sig.connect(self.undo._touched)

    def use_candidate(self, cand) -> None:
        """*Use this design* makes the candidate the current, UNSAVED design — entirely in memory: its `result` is the
        result, its `mesh` the model in the 3D views, its stack and plan are kept for Export."""
        if getattr(cand, "result", None) is None:
            self.toast("fail", "This candidate has no slice result to open.")
            return
        origin = self.model
        if origin is not None and getattr(origin, "unsaved", False):
            origin = origin.origin or origin
        sheet = getattr(self, "_opt_sheet", None)
        if sheet is not None:
            if getattr(sheet, "model", None) is not None:
                origin = sheet.model
            sheet.close_sheet()
        from . import design as _D
        label_ = _D.design_label(cand) or getattr(cand, "name", "the design")
        self.g3_design_step(f"Use this design ({label_})", lambda: self.install_candidate(cand, origin=origin))

    def install_candidate(self, cand, files: Optional[dict] = None, folder: Optional[Path] = None, *,
                          origin: Any = None) -> None:
        """Open an optimizer design as the current STL result, in memory: its mesh as the model (`stl_panel.memory_model`),
        `Candidate.result` as the result, marked "Optimized design — not saved"."""
        from . import design as D
        from .stl_panel import memory_model
        res = cand.result
        if res is None:
            self.toast("fail", "This candidate has no slice result to open.")
            return
        if origin is None and self.model is not None:
            origin = self.model.origin if getattr(self.model, "unsaved", False) else self.model
        mesh = getattr(cand, "mesh", None)
        if mesh is None:
            try:
                mesh, _how = D.design_mesh(cand)
            except Exception:
                log.exception("the design's mesh")
        name = res.plan.name
        if mesh is not None:
            try:
                m = memory_model(mesh, name, origin=origin, candidate=cand)
                self.model = m
                self.model_card.set_model(m)
                h = D.design_height_mm(cand)
                if h:
                    self.model_card.set_design_size(m.sha, h * 1000.0)
                st = self.settings.state()
                self.model_card.set_facts(m, float(st.prof.critical_angle_deg) if st.prof else 40.0, None)
                self.est, self.est_key, self._ov_key = None, None, None
            except Exception as exc:
                log.exception("the design as the model")
                self.toast("warn", f"The design's mesh could not be shown as the model: {exc}")
        out = D.appslice_from_result(res, mesh=mesh)
        ops = [getattr(r, "op", "") for r in (getattr(cand, "ops", None) or [])]
        ps = PlanState(kind="stl", plan=out.plan, summary=out.summary, lean=list(out.lean_report or []),
                       notes=list(out.notes or []), statuses=list(out.layer_status or []),
                       ranges=list(out.failure_ranges or []), source=out.status_source, status_note=out.status_note,
                       key=("optimized", getattr(cand, "name", ""), id(cand)), result=res, mesh=mesh,
                       mesh_notes=list(out.mesh.notes) if out.mesh is not None else [],
                       errors=[str(e) for e in (out.errors or [])],
                       optimized=dict(name=getattr(cand, "name", ""), label=D.design_label(cand) or "", ops=ops,
                                      folder=str(folder or ""), files={k: str(v) for k, v in (files or {}).items()},
                                      unsaved=not bool(files), candidate=cand, origin=origin))
        self.set_source("stl")
        if self.model is not None and self.model.candidate is cand:
            self._ws_has_plan = False
            self._ws_show_model(self.model)
        self._install(ps)
        self._ws("set_mode", "split")
        self.model_card.set_collapsed(True)
        self.toast("ok", f"{D.design_label(cand) or getattr(cand, 'name', 'The design')} is the current design.")
        if self.model is not None:
            self._inputs_changed()

        def arm(ps=ps) -> None:                 # edits from here on are the user's (loading the design emitted some)
            if ps.optimized is not None:
                ps.optimized["armed"] = True
        QTimer.singleShot(0, arm)
        self._update_action()

    # ------------------------------------------------------------------ unsaved design, its re-runs
    def unsaved_design(self) -> Optional[PlanState]:
        """The STL source's plan when it is an optimized design not exported yet."""
        ps = self._plans.get("stl")
        return ps if ps is not None and (ps.optimized or {}).get("unsaved") else None

    def confirm_unsaved(self, doing: str) -> bool:
        """Closing, opening another model or New with an unsaved optimized design asks Export / Discard / Cancel.
        True = go on (discarded or nothing unsaved); Export opens the export sheet and stops the action."""
        ps = self.unsaved_design()
        if ps is None:
            return True
        name = ps.plan.name
        ask = getattr(self.dialogs, "ask", None)
        if not callable(ask):
            ans = "discard"
        else:
            ans = ask("Optimized design not saved",
                      f"“{name}” is an optimized design that is not saved. {doing} discards it.",
                      [("export", "Export…"), ("discard", "Discard"), ("cancel", "Cancel")])
        if ans == "discard":
            ps.optimized["unsaved"] = False
            ps.optimized["discarded"] = True
            return True
        if ans == "export":
            if self._view != "stl":
                self.set_source("stl")
            self.open_export()
        return False

    def design_saved(self, path) -> None:
        """The export sheet wrote the design's STL (alone or with every file): it is saved now."""
        ps = self._plans.get("stl")
        if ps is not None and ps.optimized is not None:
            ps.optimized["unsaved"] = False
            ps.optimized["saved_to"] = str(path)
            if self.model is not None and getattr(self.model, "candidate", None) is ps.optimized.get("candidate"):
                self.model_card.mark_saved(str(path))
        self._update_status()
        self._update_stale()

    def rerun_optimizer(self) -> None:
        """"Re-run the optimizer with the new settings": the ORIGINAL model, the header's profile, the size card's
        height as the envelope — the sheet opens and runs."""
        ps = self.ps
        if ps is None or not ps.optimized:
            return
        self.open_optimizer()
        sh = getattr(self, "_opt_sheet", None)
        if sh is None or not sh.isVisible():
            return
        st = self.settings.state()
        size = self.model_card.size_choice(st.prof) if (self.model is not None and st.prof is not None) else None
        h = None
        if size is not None and not size.fit_err:
            if size.height_mm:
                h = float(size.height_mm)
            elif size.scale:
                from . import design as D
                h0 = D.design_height_mm(ps.optimized.get("candidate"))
                h = h0 * float(size.scale) if h0 else None
        if h:
            sh.height.setValue(round(h * 1000.0, 1))
        sh.start()

    def slice_optimized_as_is(self) -> None:
        """"Slice the optimized shape as is": the design re-checked with the current settings, in memory
        (`design.slice_design`: its own sections, or its mesh re-cut at another size) — never the staircase STL."""
        from . import design as D
        ps = self.ps
        cand = (ps.optimized or {}).get("candidate") if ps is not None else None
        st = self.settings.state()
        if cand is None or st.prof is None or (self.job is not None and self.job.running):
            return
        g = self.slice_gate()
        if ps.optimized.get("dirty") and (not g["enabled"] or g.get("action") != "opt_slice"):
            if g.get("review"):
                self.review_values()
            elif g.get("gate"):
                self.toast(g["gate"][0], plain(g["gate"][1]))
            return
        size = self.model_card.size_choice(st.prof) if self.model is not None else None
        tgt = None
        if size is not None and not size.fit_err:
            h0 = D.design_height_mm(cand)
            tgt = float(size.height_mm) if size.height_mm else ((h0 or 0) * float(size.scale or 1.0) or None)
        prof = st.prof
        name = ps.plan.name
        how = D.slice_plan(cand, prof, tgt)
        key = ("optimized-as-is", id(cand), H.profile_key(prof), round(float(how.get("height_mm") or 0), 6))

        def work(progress, cancel):
            return D.slice_design(cand, prof, target_height_mm=tgt, name=name, progress=progress, cancel=cancel)
        self._as_is = dict(candidate=cand, origin=(ps.optimized or {}).get("origin"), ps=ps, how=how)
        self.job = J.start_slice_job(work, key, f"{name} (the optimized shape, as is)",
                                     n_layers=int(ps.plan.n_layers or 0), est_seconds=None, supports_progress=True,
                                     meta=dict(path="", bounds=None, sug=None, outline_only=False, est=None,
                                               as_is=True))
        self._job_msg = None
        self._thumb_seq, self._thumb_png = None, None
        self._set_cancel(True)
        self.inspector.action.show_progress()
        self._job_timer.start()
        self._poll_job()

    def _install_as_is(self, key, out) -> None:
        """The as-is slice of the design: it stays the same (unsaved) design, now with this slice."""
        ctx = getattr(self, "_as_is", None) or {}
        old = ctx.get("ps")
        self._show_errors(out.errors)
        if out.plan is None:
            self._job_msg = ("fail", "; ".join(out.errors) or "the design could not be sliced")
            self.toast("fail", self._job_msg[1])
            self._update_action()
            return
        opt = dict((old.optimized if old is not None else None) or {})
        opt.update(dirty=False, armed=False, sliced_as_is=ctx.get("how", {}).get("why", ""))
        ps = PlanState(kind="stl", plan=out.plan, summary=out.summary, lean=list(out.lean_report or []),
                       notes=list(out.notes or []), statuses=list(out.layer_status or []),
                       ranges=list(out.failure_ranges or []), source=out.status_source, status_note=out.status_note,
                       key=key, result=out.result, mesh=old.mesh if old is not None else None,
                       mesh_notes=list(out.mesh.notes) if out.mesh is not None else [],
                       errors=[str(e) for e in (out.errors or [])], optimized=opt)
        self._install(ps)

        def arm(ps=ps) -> None:
            if ps.optimized is not None:
                ps.optimized["armed"] = True
        QTimer.singleShot(0, arm)

    # ------------------------------------------------------------------ optimized design banner
    def _build_opt_banner(self) -> None:
        """The optimized design's banner in the inspector — not saved / saved, the two choices after an edit
        (Re-run the optimizer · Slice the optimized shape as is), Export, and Show a joint (a jointed design)."""
        self.opt_banner = Banner("info", "", title="")
        self.b_opt_rerun = Button("Re-run the optimizer", "primary", icon_name="refresh-cw",
                                  tooltip="Redesign the ORIGINAL model with the new settings and size (the header's "
                                          "profile; the size card's height as the envelope).")
        self.b_opt_rerun.clicked.connect(self.rerun_optimizer)
        self.b_opt_asis = Button("Slice as is", "secondary", icon_name="play",
                                 tooltip="Re-check the optimizer's own layers with the new settings, in memory — it may "
                                         "show FAIL layers (the redesign was made for the old ones).")
        self.b_opt_asis.clicked.connect(self.slice_optimized_as_is)
        self.b_opt_export = Button("Export…", "secondary", icon_name="download",
                                   tooltip="Write the .lsp, bands, summary, plan.json and the design's STL (Ctrl+E).")
        self.b_opt_export.clicked.connect(self.open_export)
        self.b_opt_joint = Button("Show a joint", "secondary", icon_name="layers-2",
                                  tooltip="Layer 2D at a layer where two bodies come closest — the joint's open gap.")
        self.b_opt_joint.clicked.connect(self.show_joint)
        for b in (self.b_opt_rerun, self.b_opt_asis, self.b_opt_export, self.b_opt_joint):
            self.opt_banner.add_action(b)
        self.opt_banner.finish_actions()
        self.opt_banner.hide()
        top = self.inspector.top
        top.insertWidget(top.indexOf(self.inspector.stale) + 1, self.opt_banner)

    def _update_opt_banner(self, ps: PlanState) -> None:
        from . import design as D
        o = ps.optimized or {}
        name = A.esc(o.get("label") or o.get("name", ""))
        cand = o.get("candidate")
        dirty, unsaved = bool(o.get("dirty")), bool(o.get("unsaved"))
        if dirty:
            self.opt_banner.set("warn", f"“{name}” — the size or a setting changed since the optimizer made it.",
                                title="Optimized design — settings changed")
            self.opt_banner.setToolTip("Re-run the optimizer with the new settings, or slice the optimized shape as "
                                       "is.")
        elif unsaved:
            how = A.esc(o.get("sliced_as_is") or "")
            self.opt_banner.set("info", f"“{name}” is held in memory — <b>Export</b> writes it.",
                                title=UNSAVED_TEXT)
            self.opt_banner.setToolTip(f"“{o.get('label') or o.get('name', '')}” is held in memory, already sliced"
                                       + (f" ({o.get('sliced_as_is')})" if how else " by the optimizer")
                                       + ". Export writes its .lsp, bands, summary, plan.json and STL.")
        else:
            where = o.get("saved_to") or o.get("folder") or ""
            self.opt_banner.set("ok" if where else "info",
                                f"“{name}” — saved{(' to ' + A.esc(Path(where).name)) if where else ''}.",
                                title="Optimized design")
            self.opt_banner.setToolTip(str(where or ""))
        self.b_opt_rerun.setVisible(dirty)
        self.b_opt_asis.setVisible(dirty)
        self.b_opt_export.setVisible(not dirty)
        ks = D.joint_layers(cand) if cand is not None and D.is_jointed(cand) else []
        o["joint_layers"] = ks
        self.b_opt_joint.setVisible(bool(ks))
        if ks:
            k, gap = ks[0]
            self.b_opt_joint.setToolTip(f"Layer 2D at layer {k:,}" + (f" — the bodies {gap:,.0f} µm apart"
                                                                      if gap == gap else "")
                                        + ": the joint's open gap (each body its own colour in Model).")
        self.opt_banner.show()

    def show_joint(self) -> None:
        """Layer 2D at the first joint layer (the gap between two bodies)."""
        ps = self.ps
        ks = (ps.optimized or {}).get("joint_layers") if ps is not None else None
        if not ks:
            return
        self._ws("set_mode", "layer")
        self.go_layer(int(ks[0][0]))
