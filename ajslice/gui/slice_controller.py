"""
ajslice.gui.slice_controller — STL inputs, suggestion, estimate, slice request, and slice job lifecycle mixin.
"""
from __future__ import annotations

import html as _html
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..progress import LAYER_CONFIRM, SECONDS_CONFIRM
from ..services import helpers as H
from ..services import jobs as J
from . import adapters as A
from . import style as S
from .stl_panel import estimate_html, estimate_tip, needs_note, request_key
from .widgets import ProgressFeed

log = logging.getLogger("ajslice.gui")


def plain(html_text: str) -> str:
    """Rich text → one plain line (tooltips)."""
    t = re.sub(r"<br\s*/?>", " ", str(html_text or ""))
    return " ".join(_html.unescape(re.sub(r"<[^>]+>", "", t)).split())


def slice_source(req: dict) -> tuple[Path, Optional[Path]]:
    """(the file Slice reads, the temporary folder written for it or None) — 1.9.  The model's own file as before;
    but a project's embedded copy whose file is gone, or changed on disk since, has no file that holds it: its bytes
    are written verbatim, under the model's name, into a new temporary folder (`model_source.model_file`, as the
    multi-material tool reads it), which the caller removes once sliced.  So is a model made in the window and never
    saved (its path is only its name): its mesh is written there as a binary STL.  Background work."""
    p = Path(req["path"])
    src = req.get("src_model")
    if src is None:
        return p, None
    from .model_source import model_file, model_kind
    # a model read from a file: that file, as before; an embedded copy, or a model made in the window and never saved
    # (no file holds it — its path is only its name): written for the slice
    if getattr(src, "pose", None) is not None or (getattr(src, "_g3_bytes", None) is None
                                                  and model_kind(src) == "file"):
        return p, None                                 # (a turned model's own turn is applied by the slice)
    try:
        mf = model_file(src)
    except Exception:
        log.warning("the embedded model could not be written for the slice", exc_info=True)
        return p, None
    return mf.path, (mf.path.parent if mf.written else None)


@dataclass
class PlanState:
    kind: str                                   # "stl" | "param"
    plan: Any
    summary: dict
    lean: list
    notes: list
    statuses: list
    ranges: list
    source: str
    status_note: Optional[str]
    key: Any
    result: Any = None                          # SliceResult (STL) or None
    estimate: Optional[dict] = None             # the pre-slice estimate + the actual time (STL; summary.json)
    layer_k: int = 0                            # the layer on screen when the user switched to the other source
    ws_mode: Optional[str] = None               # …and the view mode (model / build / layer / split)
    errors: list = field(default_factory=list)  # the slice's errors (the inspector's red banner)
    mesh: Any = None                            # the SCALED mesh the slicer cut (STL)
    mesh_notes: list = field(default_factory=list)
    sug: dict = field(default_factory=dict)
    outline_only: bool = False
    coupon: Optional[dict] = None
    struct_kind: Optional[str] = None
    explain_cache: dict = field(default_factory=dict)
    optimized: Optional[dict] = None             # a design made by the optimizer ({name, ops, folder, files})
    reasons: Optional[list] = None               # candidates.diagnose(result).reasons (DETAIL → the verdict)
    prompt_hidden: bool = False                  # "Slice as is" folded the optimize prompt away
    electrode: dict = field(default_factory=dict)  # {ink key: electrode.electrode_metrics(plan, …)}
    inputs: Any = None                             # 1.9 (B7): the parametric inputs this result was made from
    gen_args: Optional[dict] = None                # 1.9: what Generate was called with (a project makes it again)


class SliceControllerMixin:
    """STL inputs → suggestion → estimate, slice request/gate, and background slice job execution."""

    # ------------------------------------------------------------------ inputs → suggestion → estimate
    def _opt_edited(self) -> None:
        """A size / setting edit after *Use this design*: Slice (of the saved STL) becomes the next step again."""
        ps = self.ps
        if ps is not None and ps.optimized and ps.optimized.get("armed") and not ps.optimized.get("dirty"):
            ps.optimized["dirty"] = True

    def _settings_changed(self) -> None:
        self._opt_edited()
        self._fill_presets()
        self._update_header()
        sh = getattr(self, "_opt_sheet", None)
        if sh is not None:
            sh.refresh_profile()
        if self.source == "param" or True:
            st = self.settings.state()
            self.struct_card.set_context(st.prof, st.passes, st.nozzle)
        self._update_action()
        self._settings_timer.start()

    def _size_changed(self) -> None:
        self._opt_edited()
        self._update_action()
        self._est_timer.start()

    def _inputs_changed(self) -> None:
        st = self.settings.state()
        m = self.model
        self._update_stale()
        if m is None or st.prof is None:
            self._update_action()
            self._update_status()               # a model that loads shows in the status bar and title
            return
        prof = st.prof
        crit = float(prof.critical_angle_deg)
        okey = (m.sha, crit, float(prof.surface_fail_fraction))
        if self._ov_key != okey:
            self._ov_key = okey
            self.bg.submit("overhang", H.overhang_preview, m.mesh, crit, prof,
                           on_done=lambda ov, k=okey, m=m: self._got_overhang(m, k, ov))
        survive = self.model_card.survive_fraction()
        skey = (m.sha, float(prof.arc_diameter_um), float(prof.min_trace_um), float(prof.layer_height_um), survive)
        if skey in self._sug_cache:
            self.model_card.prefill(m.sha, self._sug_cache[skey], prof)
            self._estimate()
        else:
            # 1.9 (B2): the program's height estimate (the minimum printable size), shown read only — never the size
            self.model_card.set_loading("Finding Tartnik's height estimate (minimum printable size)…")
            self._update_action(busy="Finding Tartnik's height estimate…")
            self.bg.submit("suggest", H.suggest_for, m.mesh, prof, survive,
                           on_done=lambda sug, k=skey: self._got_suggestion(k, sug),
                           on_error=lambda e: self._got_suggestion(skey, dict(error=f"{e.__class__.__name__}: {e}",
                                                                              notes=[]), cache=False))

    def _got_overhang(self, m: Any, okey, ov: dict) -> None:
        if m is not self.model or okey != self._ov_key:
            return
        m.ov, m.ov_crit = ov, okey[1]
        self.model_card.set_facts(m, okey[1], self._scale_eff())
        if self._shows_model():
            self._ws_show_model(m, ov.get("mask"), self._scale_eff() or 1.0)

    def _got_suggestion(self, skey, sug: dict, cache: bool = True) -> None:
        if cache:
            self._sug_cache[skey] = sug
        m, st = self.model, self.settings.state()
        if m is None or st.prof is None or skey[0] != m.sha:
            return
        self.model_card.set_loading("")
        self.model_card.prefill(m.sha, sug, st.prof)
        self._estimate()

    def _shows_model(self) -> bool:
        """The workspace shows the STL model (no plan on screen, the STL source's state in view)."""
        return self._view == "stl" and not self._ws_has_plan

    def _scale_eff(self) -> Optional[float]:
        e = self.est
        if not e or e.get("error"):
            return None
        return float(e.get("scale") or 0) or None

    def _current_size(self):
        st = self.settings.state()
        if self.model is None or st.prof is None:
            return None
        return self.model_card.size_choice(st.prof)

    def _estimate_key(self, size) -> Optional[tuple]:
        st = self.settings.state()
        if self.model is None or st.prof is None or size is None or size.fit_err:
            return None
        return (self.model.sha, H.profile_key(st.prof), size.height_mm, size.scale, st.workers, size.z_scale,
                str(st.thin))

    def _estimate(self) -> None:
        st = self.settings.state()
        m = self.model
        if m is None or st.prof is None:
            return
        size = self.model_card.size_choice(st.prof)
        self.model_card.show_fit(size)
        ekey = self._estimate_key(size)
        if ekey is None:
            self.est, self.est_key = None, None
            self._update_action()
            return
        if ekey in self._est_cache:
            self._got_estimate(ekey, self._est_cache[ekey])
            return
        self.est_key = ekey
        self.est = None
        self._update_action(busy="Estimating the slice…")
        prof = st.prof
        feed = ProgressFeed()
        self.inspector.action.est_bar.follow(feed, "Estimating the slice")
        self.bg.submit("estimate", H.estimate_for, m.mesh, prof, target_height_mm=size.height_mm, scale=size.scale,
                       workers=st.workers, z_scale=size.z_scale, thin=str(st.thin), progress=feed,
                       on_done=lambda est, k=ekey: self._got_estimate(k, est),
                       on_error=lambda e, k=ekey: self._got_estimate(k, dict(n_layers=0, height_mm=0.0, scale=0.0,
                                                                            est_seconds=None, notes=[],
                                                                            error=f"{e.__class__.__name__}: {e}")))

    def _got_estimate(self, ekey, est: dict) -> None:
        self._est_cache[ekey] = est
        size = self._current_size()
        if size is None or self._estimate_key(size) != ekey:
            if not self.bg.busy("estimate"):
                self.inspector.action.est_bar.finish()
            return
        self.inspector.action.est_bar.finish()
        self.est, self.est_key = est, ekey
        st = self.settings.state()
        m = self.model
        scale_eff = self._scale_eff()
        low = None if (est.get("error") or size.from_sugg) else H.below_min_size(self.model_card.suggestion(), scale_eff)
        self.model_card.set_estimate(est, low, st.prof)
        self.model_card.set_facts(m, float(st.prof.critical_angle_deg), scale_eff)
        if self._shows_model() and m.ov is not None:
            self._ws_show_model(m, m.ov.get("mask"), scale_eff or 1.0)
        self._update_action()
        self._update_status()
        if self._auto_slice:
            self._auto_slice = False
            self.begin_slice()

    # ------------------------------------------------------------------ the slice request
    def current_request(self) -> Optional[dict]:
        st = self.settings.state()
        m = self.model
        if m is None or st.prof is None or self.est is None:
            return None
        size = self.model_card.size_choice(st.prof)
        if size.fit_err or self._estimate_key(size) != self.est_key:
            return None
        est = self.est
        prof_key = H.profile_key(st.prof)
        name = self.model_card.name.text()
        key = request_key(m, st, prof_key, size, name)
        scale_eff = self._scale_eff()
        ex = m.info.extents_mm
        half = max(ex[0], ex[1]) * (scale_eff or 1.0) / 2.0 * 1.06
        sug = self.model_card.suggestion()
        # 1.9: the model whose file `path` names (a turned model's file as loaded): an embedded copy whose file is gone
        # (or changed on disk) is sliced from its own bytes (`slice_source`)
        src = (getattr(m, "file_model", None) or m) if getattr(m, "pose", None) is not None else m
        return dict(key=key, path=str(getattr(m, "source_path", None) or m.path), pose=getattr(m, "pose", None),
                    src_model=src,
                    disp=m.disp, name=name, prof_key=prof_key, height_mm=size.height_mm,
                    scale=size.scale, passes=int(st.passes), cal=st.cal, workers=st.workers,
                    n_layers=int(est.get("n_layers") or 0), est_seconds=est.get("est_seconds"),
                    est_scale=float(est.get("scale") or 1.0), est_height_mm=float(est.get("height_mm") or 0.0),
                    needs=H.needs_confirmation(est), bounds=(-half, half, -half, half) if half > 0 else None,
                    est=dict(est),
                    square_fillets=bool(st.square_fillets), outline_only=bool(st.outline_only), z_scale=size.z_scale,
                    thin=str(st.thin), order=str(st.order), growth=str(st.growth), edge=str(st.edge),
                    alternate_starts=bool(getattr(st, "alternate_starts", False)),
                    lead_in=bool(getattr(st, "lead_in", False)),
                    reference_set=bool(getattr(st, "reference_set", False)),
                    sug={k: sug.get(k) for k in ("scale", "height_mm", "n_layers", "method", "survive_fraction",
                                                 "min_scale", "min_threshold", "min_height_mm", "curve_min_trace_um")})

    def slice_gate(self) -> dict:
        """Whether Slice can start, and why not (the action bar shows it; a disabled Slice has the reason as its
        tooltip)."""
        self._sync_job()
        g = self._slice_gate()
        if not g["enabled"] and not g["tip"] and g["gate"]:
            g["tip"] = plain(g["gate"][1])
        return g

    def _slice_gate(self) -> dict:
        st = self.settings.state()
        g = dict(enabled=False, text="Slice", gate=None, review=False, note=None, estimate="", tip="", estimate_tip="")
        if self.job is not None and self.job.running:
            g["gate"] = ("info", "A slice is running.")
            return g
        if st.error or st.prof is None:
            g["gate"] = ("fail", A.esc(st.error or A.preset_error_line() or "the profile cannot be built"))
            return g
        if self.model is None:
            g["gate"] = None
            g["tip"] = "Open a model first (Ctrl+O), or drop one on the workspace."
            return g
        ps = self.ps
        if ps is not None and ps.kind == "stl" and ps.optimized and not ps.optimized.get("dirty"):
            g.update(enabled=True, text="Export…", icon="download", action="export",
                     note="Already sliced by the optimizer.",
                     tip="The optimizer's own slice of this design is the result on screen — Export writes its .lsp, "
                         "bands, summary, plan.json and STL (Ctrl+E). Change the size or a setting to re-run the "
                         "optimizer or slice the optimized shape as is.")
            return g
        if not st.valid:
            g["gate"] = ("fail", "A setting holds an invalid value — fix the field outlined in red.")
            return g
        probs = self.model_card.name_problems()
        if probs:
            g["gate"] = ("fail", A.esc("; ".join(probs)))
            return g
        bad = self.model_card.invalid_reason()
        if bad:
            g["gate"] = ("fail", A.esc(bad))
            return g
        size = self.model_card.size_choice(st.prof)
        if size.fit_err:
            g["gate"] = ("warn", A.esc(size.fit_err))
            return g
        if self.est is None or self.est_key != self._estimate_key(size):
            g["gate"] = ("info", "Estimating the slice…")
            return g
        est = self.est
        if est.get("error"):
            g["gate"] = ("fail", A.esc(f"cannot slice with this size: {est['error']}"))
            return g
        g["estimate"] = estimate_html(est, size.z_scale)
        g["estimate_tip"] = estimate_tip(est, size.z_scale)
        unconf = H.unconfirmed_critical(st.prof)
        if unconf:
            g["gate"] = ("warn", "<b>Confirm your values first</b>")
            g["review"] = True
            g["confirm_values"] = A.confirm_values_line(st.prof, short=True)
            g["tip"] = ("Still from the preset: " + "; ".join(unconf) + ". Change them or tick These are my values "
                        "(Settings › Process). A slice waits until arc diameter, layer height and critical angle are "
                        "yours "
                        "(never assumed).")
            return g
        if ps is not None and ps.kind == "stl" and ps.optimized and ps.optimized.get("dirty"):
            g.update(enabled=True, text="Slice as is", icon="play", action="opt_slice",
                     estimate="", note="Or re-run the optimizer with the new settings (the banner above).",
                     tip="Re-checks the optimizer's own layers with the new settings, in memory (at another size its "
                         "shape is cut again) — the redesign was made for the old settings, so it may show FAIL "
                         "layers. Re-run the optimizer to redesign it for the new ones.")
            return g
        req = self.current_request()
        if req is not None and self.ps is not None and self.ps.key == req["key"]:
            g["estimate"] = ""                          # the result's exact numbers are above
            g.update(enabled=True, text="Export…", icon="download", action="export",
                     role="secondary" if H.status_counts(ps.statuses or []).get("fail") else "primary",
                     tip="Sliced with these inputs — the result is on screen. Export writes the .lsp, bands and "
                         "summary (Ctrl+E). Change an input to slice again.")
            return g
        g["enabled"] = True
        g["tip"] = (f"Slices every layer in the background with live progress; asks first above {LAYER_CONFIRM:,} "
                    f"layers or {SECONDS_CONFIRM / 60:g} min (Ctrl+Enter).")
        if req is not None and req["needs"]:
            g["note"] = needs_note()
        if self._job_msg:
            g["gate"] = (self._job_msg[0], A.esc(self._job_msg[1]))
        return g

    def _update_action(self, busy: Optional[str] = None) -> None:
        bar = self.inspector.action
        if self.source != "param" and self.job is not None and self.job.running:
            bar.show_progress()
            return
        if self.source != "param" and bar.page() == "confirm" and self._pending_req is not None:
            return
        if self.source == "param":
            self._update_param_action(bar)               # 1.9 (B7): Generate / Export… + Regenerate (param_controller)
            return
        g = self.slice_gate()
        if busy and g["gate"] and g["gate"][1].startswith("Estimating") is False and self.model is not None \
                and not g["enabled"] and g["gate"][0] == "info":
            g["gate"] = ("info", busy)
        elif busy and self.model is not None and not g["enabled"] and (g["gate"] is None or g["gate"][0] == "info"):
            g["gate"] = ("info", busy)
        tip = g["tip"] if g["enabled"] or not g["gate"] or g.get("icon") else plain(g["gate"][1])
        bar.set_idle(g["text"], enabled=g["enabled"], estimate=g["estimate"], gate=g["gate"], review_link=g["review"],
                     note=g["note"], icon_name=g.get("icon", "play"), tooltip=tip,
                     estimate_tip=g.get("estimate_tip", ""), confirm_values=g.get("confirm_values", ""),
                     role=g.get("role", "primary"))
        self._update_stale()

    # ------------------------------------------------------------------ slicing
    def primary(self) -> None:
        if self.source == "param":
            self.param_primary()                         # 1.9 (B7): Export… when the result is fresh, else Generate
        elif self.source == "stl":
            if self.inspector.action.page() == "confirm":
                self._confirm_continue()
            elif self.slice_gate().get("action") == "export":
                self.open_export()
            elif self.slice_gate().get("action") == "opt_slice":
                self.slice_optimized_as_is()
            else:
                self.begin_slice()

    def begin_slice(self) -> None:
        g = self.slice_gate()
        if not g["enabled"]:
            if g.get("review"):
                self.review_values()
            return
        if g.get("action") == "opt_slice":
            self.slice_optimized_as_is()
            return
        if g.get("action") == "export":
            self.open_export()
            return
        req = self.current_request()
        if req is None:
            return
        self._job_msg = None
        if req["needs"] and req["key"] not in self._confirmed_keys:
            self._ask_big(req)
        else:
            self.start_job(req)

    def _ask_big(self, req: dict) -> None:
        """The large-slice confirm (above LAYER_CONFIRM layers or SECONDS_CONFIRM): the layers and the time at the size
        on the card — Continue or Cancel.  1.9 (B2): it no longer offers another height (the second offer went: the
        size is the user's, and Optimize for AJ… is the place that changes it)."""
        self._pending_req = req
        n, secs = int(req.get("n_layers") or 0), req.get("est_seconds")
        t = f"~{J.fmt_duration(secs)}" if secs is not None else "time not estimated"
        lines = [f"This will slice <b>{n:,} layers</b> ({t}) — {req.get('est_height_mm', 0) * 1000:,.1f} µm tall at "
                 f"×{req.get('est_scale', 1.0):.4g} of the file as loaded."]
        self._big_lines = lines
        caption = (f"<span style='color:{S.pal()['text_muted']}'>Asked above {LAYER_CONFIRM:,} layers or ~"
                   f"{SECONDS_CONFIRM / 60:g} min · counts and times are estimates · Enter = Continue, "
                   "Esc = Cancel</span>")
        self._big_caption = caption
        card = self.inspector.action.confirm
        card.set_body("<br>".join(lines + [caption]), False)
        self.inspector.action.show_confirm()
        card.b_go.setFocus()

    def _confirm_continue(self) -> None:
        req = self._pending_req
        self._pending_req = None
        if req:
            self._confirmed_keys.add(req["key"])
            self.start_job(req)

    def _confirm_suggested(self) -> None:
        """The confirm's *Suggested size* (before 1.9): no control asks for it since B2 (the confirm offers no other
        height); kept for the signal the window connects."""
        req = self._pending_req
        self._pending_req = None
        sug = (req or {}).get("sug") or {}
        if sug.get("height_mm"):
            self._auto_slice = True              # the next estimate confirms the suggested size (asks again if big)
            self.model_card.apply_suggestion(round(float(sug["height_mm"]) * 1000.0, 2))
            self._estimate()
        self._update_action()

    def _confirm_cancel(self) -> None:
        self._pending_req = None
        self.inspector.action.stack.setCurrentIndex(0)
        self._update_action()

    def _slice_at_min(self, height_um: float) -> None:
        """The minimum printable size into the height box, then slice (asks first above the limits)."""
        if self.model is None or not height_um:
            return
        self.set_source("stl")
        self._auto_slice = True
        self.model_card.use_height(round(float(height_um), 2))
        self._estimate()

    def start_job(self, req: dict) -> None:
        cached = J.RESULTS.get(req["key"])
        if cached is not None:
            self.install_result(req["key"], cached, req)
            self.toast("info", "Same inputs as a slice already made in this session — shown from the cache.",
                       timeout_ms=10000)
            return
        prof = H.profile_from_key(req["prof_key"])
        # the reference set is attached after the checks, as the command line's export does (passed only when on)
        ref = {"reference_set": True} if req.get("reference_set") else {}

        def work(progress, cancel):
            path, written = slice_source(req)
            try:
                return _run(path, progress, cancel)
            finally:
                if written is not None:
                    import shutil
                    shutil.rmtree(written, ignore_errors=True)

        def _run(path, progress, cancel):
            return H.run_pipeline(path, prof, target_height_mm=req["height_mm"], scale=req["scale"],
                                  passes=req["passes"], cal_box_mm=req["cal"], name=req["name"],
                                  source_name=req["disp"], progress=progress, cancel=cancel, workers=req["workers"],
                                  square_fillets=req.get("square_fillets"),
                                  fill=("none" if req.get("outline_only") else None),
                                  z_scale=req.get("z_scale"), thin=req.get("thin"),
                                  order=req.get("order"), growth=req.get("growth"), edge=req.get("edge"),
                                  pose=req.get("pose"), **ref,
                                  # the print order's start switches: passed only when on (off = as before)
                                  **{k: True for k in ("alternate_starts", "lead_in") if req.get(k)})

        self.job = J.start_slice_job(work, req["key"], f"{req['disp']} → {req['name']}", n_layers=req["n_layers"],
                                     est_seconds=req["est_seconds"], supports_progress=H.supports_progress(),
                                     meta=dict(path=req["path"], bounds=req.get("bounds"), sug=req.get("sug"),
                                               outline_only=req.get("outline_only"), est=req.get("est")))
        self._job_msg = None
        self._thumb_seq, self._thumb_png = None, None
        self._set_cancel(True)
        self.inspector.action.show_progress()
        self._job_timer.start()
        self._poll_job()

    def _sync_job(self) -> None:
        """A job that finished since the last poll is finalized now (its result installed before anything new)."""
        if self.job is not None and not self.job.running:
            self._poll_job()

    def cancel_slice(self) -> None:
        if self.job is not None and self.job.running:
            self.job.cancel()
            self._poll_job()

    def cancel_or_close(self) -> None:
        for sh in (self._export_sheet, self._save_sheet, self._shortcuts_sheet, self._about_sheet,
                   self._palette_sheet, self._multi_sheet):
            if sh is not None and sh.isVisible():
                sh.close_sheet()
                return
        if self.bg.job("generate") is not None:
            self.cancel_generate()
            return
        self.cancel_slice()

    def _poll_job(self) -> None:
        job = self.job
        if job is None:
            self._job_timer.stop()
            return
        snap = job.snapshot()
        seq = snap.get("preview_seq", 0)
        if seq and seq != self._thumb_seq:
            self._thumb_seq = seq
            from ..preview.frames import polygons_png
            k = snap.get("preview_k")
            self.bg.submit("thumb", polygons_png, snap.get("preview") or [], size_px=144,
                           bounds=job.meta.get("bounds"), title=f"k={k}" if k is not None else "",
                           on_done=lambda png: setattr(self, "_thumb_png", png))
        self.inspector.action.progress.update_snapshot(snap, self._thumb_png)
        line = J.progress_line(snap)
        frac = snap.get("fraction")
        sb = self.statusbar_w
        sb.bar.show()
        sb.bar.setRange(0, 1000 if frac is not None else 0)
        if frac is not None:
            sb.bar.setValue(int(1000 * min(1.0, max(0.0, float(frac)))))
        sb.job.setText("slicing — " + line)
        pct = f" {float(frac):.0%}" if frac is not None else ""
        self.header.set_chip(self.header.job_chip, "info", ("Cancelling…" if snap.get("cancelling") else
                                                            f"Slicing{pct}"), "activity", line)
        if self._view == "stl":                 # the STL source's overlay — never over a parametric plan
            name = str(snap.get("label") or "").split(" → ")[-1]
            self._ws("set_busy", f"Slicing {name} · {line}")
        self.inspector.stepper.set_states({"Model": "done", "Size": "done", "Slice": "cur"})
        if not job.running:
            self._finish_job()

    def _finish_job(self) -> None:
        """The job, the status bar and the header chip finish FIRST; then the result is installed."""
        job = self.job
        self.job = None
        self._job_timer.stop()
        self._set_cancel(False)
        self.statusbar_w.bar.hide()
        self.last_job = dict(label=job.label, status=job.status, elapsed=job.elapsed_s(), log=job.all_log_lines())
        self.inspector.action.stack.setCurrentIndex(0)
        self._update_header()
        self._update_status()
        self._ws("set_busy", None)
        if job.status == "done":
            self._job_msg = None
            try:
                if job.meta.get("as_is"):
                    self._install_as_is(job.key, job.result)
                else:
                    self.install_result(job.key, job.result, job.meta, elapsed=job.elapsed_s())
            except Exception as exc:            # never a stuck "Slicing": say it once, keep the shell usable
                log.exception("installing the slice result failed")
                self._job_msg = ("fail", f"The slice finished but its result could not be shown "
                                         f"({exc.__class__.__name__}: {exc}) — details in the log file.")
                self.toast("fail", self._job_msg[1])
        elif job.status == "cancelled":
            self._job_msg = ("warn", f"Slicing {job.label} was cancelled after {J.fmt_duration(job.elapsed_s())} "
                                     f"(stage: {job.stage or '—'}). Nothing was written; the result on screen, if any, "
                                     "is unchanged.")
            self.toast("warn", "Slice cancelled — nothing written.")
        else:
            self._job_msg = ("fail", f"Slicing {job.label} failed after {J.fmt_duration(job.elapsed_s())}: "
                                     f"{str(job.error).rstrip('. ')}. The result on screen, if any, is unchanged.")
            self.toast("fail", self._job_msg[1])
            if job.result is not None and getattr(job.result, "errors", None):
                self._show_errors(job.result.errors)
        self.inspector.notes.set_log(self.last_job)
        self._refresh_all()

    def _show_errors(self, errors) -> None:
        errs = [str(e) for e in errors or []]
        self.inspector.errors.set("fail", "<br>".join(A.esc(e) for e in errs))
        self.inspector.errors.setVisible(bool(errs))

    def install_result(self, key, out, meta: dict, elapsed: Optional[float] = None) -> None:
        """A finished slice replaces the model (no frames exist in memory to lose — docs/GUI_PARITY.md)."""
        self._show_errors(out.errors)
        if out.plan is None:
            self._job_msg = ("fail", "; ".join(out.errors) or "the slice produced no plan")
            self.toast("fail", self._job_msg[1])
            self._update_action()
            return
        J.RESULTS.put(key, out)
        ps = PlanState(kind="stl", plan=out.plan, summary=out.summary, lean=list(out.lean_report or []),
                       notes=list(out.notes or []), statuses=list(out.layer_status or []),
                       ranges=list(out.failure_ranges or []), source=out.status_source, status_note=out.status_note,
                       key=key, result=getattr(out, "result", None), mesh=getattr(getattr(out, "result", None), "mesh",
                                                                                 None),
                       mesh_notes=list(out.mesh.notes) if out.mesh is not None else [], sug=dict(meta.get("sug") or {}),
                       outline_only=bool(meta.get("outline_only")),
                       estimate=self._estimate_for_summary(meta.get("est"), out, elapsed),
                       errors=[str(e) for e in (out.errors or [])])
        self._install(ps)
        self.model_card.set_collapsed(True)

    @staticmethod
    def _estimate_for_summary(est: Optional[dict], out, elapsed: Optional[float]) -> Optional[dict]:
        """summary.json's "estimate": the CLI's (the SliceEstimate fields + the actual time and the ratio)."""
        if not est or est.get("error"):
            return None
        from dataclasses import fields as dc_fields
        from ..progress import SliceEstimate
        d = {f.name: est.get(f.name) for f in dc_fields(SliceEstimate) if f.name in est}
        res = getattr(out, "result", None)
        actual = (getattr(res, "timings", None) or {}).get("total") if res is not None else None
        if actual is None:
            actual = elapsed
        d["actual_seconds"] = None if actual is None else round(float(actual), 3)
        d["ratio_estimate_to_actual"] = (None if not actual or d.get("est_seconds") is None
                                         else round(float(d["est_seconds"]) / float(actual), 3))
        return d

    # ------------------------------------------------------------------ stale / stepper state
    def _stepper_states(self, export: bool = False) -> dict:
        running = self.job is not None and self.job.running
        fresh = self.ps is not None and self.ps.kind == "stl" and self._fresh()
        if self.model is None:
            return {"Model": "cur"}
        if running:
            return {"Model": "done", "Size": "done", "Slice": "cur"}
        if fresh:
            return {"Model": "done", "Size": "done", "Slice": "done", "Review": "done" if export else "cur",
                    "Export": "cur" if export else "ready"}
        return {"Model": "done", "Size": "cur"}

    def _fresh(self) -> bool:
        ps = self.ps
        if ps is not None and ps.kind == "stl" and ps.optimized and not ps.optimized.get("dirty"):
            return True
        req = self.current_request()
        return req is not None and ps is not None and ps.key == req["key"]

    def _update_stale(self) -> None:
        ps = self.ps
        stale = self.inspector.stale
        if ps is None or ps.kind != "stl" or self.model is None or (self.job is not None and self.job.running):
            stale.hide()
            if hasattr(self, "opt_banner"):
                self.opt_banner.hide()
            return
        if ps.optimized:
            self._update_opt_banner(ps)
            stale.hide()
            return
        self.opt_banner.hide()
        req = self.current_request()
        if req is not None and req["key"] != ps.key:
            stale.set("info", "Inputs changed since this slice — press <b>Slice</b> to update. Showing the previous "
                              "result.")
            stale.show()
        elif req is not None:
            stale.hide()
