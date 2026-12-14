"""
ajslice.gui.view_demo — open the workspace alone on a known plan (v0.8, module's harness).

For module and the parent: look at the viewports without the application shell, or capture screenshots.

    python -m ajslice.gui.view_demo                         # the calibration coupon, split view, dark
    python -m ajslice.gui.view_demo --plan synth --mode layer --theme light
    python -m ajslice.gui.view_demo --plan eiffel --layer 120 --shot out/gui_shots/x.png --size 1920x1080
    python -m ajslice.gui.view_demo --plan model             # the model view only (no plan)
    python -m ajslice.gui.view_demo --plan empty             # the empty state

Plans (the committed fixtures and generators only): `pillars` (generators.pillar_grid, an ANGLE FAIL column), `pad`
(generators.pad_2d), `coupon` (calibration.coupon, 300-LFP preset), `synth` (pipeline.slice_stl of
fixtures/synthetic/SYNTH_cyl_tilt30_d60_h400.stl: a FAIL range), `eiffel` (fixtures/optimizer/synthetic/SYNTH_truss_tower.stl at 750 µm,
profile 300 / droplet 30 / layer 2 / crit 40 — sliced once and cached as out/eiffel_750_result.pkl), `model`, `empty`.
Generated plans get `rules.constraints.run_all_checks` as the app does; statuses and explanations come from
`H.plan_status_for` / `H.layer_status_for` / `H.explain_for` — the same calls the shell makes.
"""
from __future__ import annotations

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]
SYNTH = REPO / "fixtures" / "synthetic" / "SYNTH_cyl_tilt30_d60_h400.stl"
EIFFEL = REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_truss_tower.stl"
EIFFEL_CACHE = REPO / "out" / "eiffel_750_result.pkl"
PLANS = ("coupon", "pillars", "pad", "synth", "eiffel", "model", "empty")

log = logging.getLogger(__name__)


def profile_300():
    from ..model import ProcessProfile
    return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)


def _param(plan) -> dict:
    from ..rules.constraints import run_all_checks
    from ..services import helpers as H
    run_all_checks(plan)
    st = H.plan_status_for(plan)
    statuses = st["statuses"]
    by_k = {s.k: s for s in statuses}
    return dict(plan=plan, statuses=statuses, ranges=st["ranges"], mesh=None,
                explain=lambda k: H.explain_for(None, plan, k, by_k.get(k)), model=None)


def _sliced(res, model_path: Optional[Path] = None) -> dict:
    from ..services import helpers as H
    st = H.layer_status_for(res)
    statuses = st["statuses"]
    by_k = {s.k: s for s in statuses}
    out = dict(plan=res.plan, statuses=statuses, ranges=st["ranges"], mesh=res.mesh,
               explain=lambda k: H.explain_for(res, res.plan, k, by_k.get(k)), model=None, result=res)
    if model_path is not None:
        out["model"] = model_for(model_path, res.plan.profile.critical_angle_deg, res)
    return out


def model_for(path: Path, critical_deg: float, res: Any = None) -> dict:
    """The mesh AS LOADED + its overhang mask (H.overhang_preview) + the scale the slice applied."""
    from ..io.stl import load_mesh
    from ..services import helpers as H
    mesh = load_mesh(Path(path))
    oh = H.overhang_preview(mesh, float(critical_deg))
    scale = 1.0
    if res is not None and getattr(res, "mesh", None) is not None:
        try:
            scale = float(res.mesh.extents[2]) / float(mesh.extents[2])
        except Exception:
            scale = 1.0
    return dict(mesh=mesh, face_mask=oh["mask"], scale=scale, name=Path(path).name)


def build(name: str) -> dict:
    """{plan, statuses, ranges, mesh, explain, model} for one of PLANS (None plan for model / empty)."""
    from .. import calibration, generators
    from ..model import ProcessProfile
    if name == "pillars":
        p = profile_300()
        plan = generators.pillar_grid(p, 60, 0.12, 3, col_angles_deg=[90.0, 70.0, 55.0, 35.0], name="PILLAR_DEMO")
        return _param(plan)
    if name == "pad":
        return _param(generators.pad_2d(1.0, 2, profile_300()))
    if name == "coupon":
        plan, _feats = calibration.coupon(ProcessProfile.from_nozzle("300-LFP"))
        return _param(plan)
    if name == "synth":
        from ..pipeline import slice_stl
        res = slice_stl(SYNTH, profile_300(), workers=1)
        return _sliced(res, SYNTH)
    if name == "eiffel":
        res = None
        if EIFFEL_CACHE.exists():
            try:
                with open(EIFFEL_CACHE, "rb") as fh:
                    res = pickle.load(fh)
            except Exception:
                res = None
        if res is None:
            from ..pipeline import slice_stl
            res = slice_stl(EIFFEL, profile_300(), target_height_mm=0.75, workers=1)
            EIFFEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
            with open(EIFFEL_CACHE, "wb") as fh:
                pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
        return _sliced(res, EIFFEL)
    if name == "model":
        return dict(plan=None, model=model_for(EIFFEL, 40.0))
    if name == "empty":
        return dict(plan=None, model=None)
    raise SystemExit(f"--plan must be one of {', '.join(PLANS)}")


def load_into(ws, d: dict) -> None:
    """Hand a build() dict to a Workspace the way the shell does (show_model, then show_plan)."""
    m = d.get("model")
    if m:
        ws.show_model(m["mesh"], face_mask=m["face_mask"], scale=m["scale"], name=m["name"])
    if d.get("plan") is not None:
        ws.show_plan(d["plan"], d["statuses"], ranges=d["ranges"], mesh=d.get("mesh"), explain=d.get("explain"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ajslice.gui.view_demo", description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", default="coupon", choices=PLANS)
    ap.add_argument("--mode", default=None, choices=("model", "build", "layer", "split"))
    ap.add_argument("--theme", default="dark", choices=("dark", "light"))
    ap.add_argument("--layer", type=int, default=None, help="layer k to show (default: the first FAIL layer)")
    ap.add_argument("--size", default="1600x1000", help="window size WxH")
    ap.add_argument("--opts", default="", help="2D options to switch on, e.g. order,bead (below, removed, bead, "
                                               "order, ruler, cursor)")
    ap.add_argument("--off", default="", help="2D options to switch off")
    ap.add_argument("--camera", default=None, choices=("iso", "top", "front", "right"))
    ap.add_argument("--zscale", type=int, default=None)
    ap.add_argument("--busy", default=None, help="show the busy overlay with this text")
    ap.add_argument("--shot", default=None, help="save a PNG of the window there and exit")
    ap.add_argument("--no-gl", action="store_true", help="simulate a machine without OpenGL")
    ap.add_argument("--shots", default=None, metavar="DIR",
                    help="write the screenshot set (every mode, both themes, 1920×1080 and 1280×800, the empty state, "
                         "the busy overlay, the no-OpenGL fallback) as DIR/q2_*.png and exit")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from PySide6 import QtCore, QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    from . import style
    from .workspace import Workspace
    style.apply(app, a.theme)
    if a.shots:
        return shots(app, Path(a.shots), a.plan if a.plan != "coupon" else "eiffel")
    t0 = time.perf_counter()
    d = build(a.plan)
    t_build = time.perf_counter() - t0
    ws = Workspace(gl=False if a.no_gl else None, persist=False, theme=a.theme)
    w, h = (int(v) for v in a.size.lower().split("x"))
    ws.resize(w, h)
    ws.setWindowTitle(f"ajslice workspace — {a.plan}")
    ws.show()
    app.processEvents()
    load_into(ws, d)
    if a.mode:
        ws.set_mode(a.mode)
    for o in filter(None, a.opts.split(",")):
        ws.set_option(o.strip(), True)
    for o in filter(None, a.off.split(",")):
        ws.set_option(o.strip(), False)
    if a.zscale:
        ws.set_zscale(a.zscale)
    if a.camera:
        ws.set_camera(a.camera)
    if d.get("plan") is not None:
        k = a.layer
        if k is None:
            k = next((s.k for s in d["statuses"] if str(getattr(s.severity, "value", s.severity)) == "fail"), 0)
        ws.set_layer(int(k))
        ws._explain_now = True
        ws._refresh_visible()
    if a.busy:
        ws.set_busy(a.busy)
    log.info("plan %s built in %.2f s; workspace perf %s", a.plan, t_build, ws.perf)
    if a.shot:
        for _ in range(6):
            app.processEvents()
            time.sleep(0.03)
        if ws._explain_timer.isActive():
            ws._explain_timer.stop()
            ws._fetch_explain()
        for _ in range(4):
            app.processEvents()
        out = Path(a.shot)
        out.parent.mkdir(parents=True, exist_ok=True)
        ws.grab().save(str(out))
        log.info("saved %s", out)
        return 0
    return app.exec()


def _settle(app, ws, n: int = 6) -> None:
    for _ in range(n):
        app.processEvents()
        time.sleep(0.02)
    if ws._explain_timer.isActive():
        ws._explain_timer.stop()
        ws._fetch_explain()
    for _ in range(3):
        app.processEvents()


def shots(app, out: Path, plan: str = "eiffel") -> int:
    """The screenshot set of the workspace (see --shots)."""
    from . import style
    from .workspace import Workspace
    out.mkdir(parents=True, exist_ok=True)
    d = build(plan)
    second = build("coupon")
    k = next((s.k for s in d["statuses"] if str(getattr(s.severity, "value", s.severity)) == "fail"), 0)
    written = []

    def snap(ws, name):
        _settle(app, ws)
        path = out / f"q2_{name}.png"
        ws.grab().save(str(path))
        written.append(path)

    for theme in ("dark", "light"):
        style.apply(app, theme)
        for (w, h) in ((1920, 1080), (1280, 800)):
            ws = Workspace(persist=False, theme=theme)
            ws.resize(w, h)
            ws.show()
            app.processEvents()
            if (w, theme) == (1920, "dark"):
                snap(ws, f"empty_{theme}_{w}")
            load_into(ws, d)
            ws.set_layer(k)
            for mode in ("model", "build", "layer", "split"):
                ws.set_mode(mode)
                snap(ws, f"{plan}_{mode}_{theme}_{w}")
            ws.set_option("order", True)
            ws.set_option("bead", True)
            ws.set_mode("layer")
            snap(ws, f"{plan}_layer_order_bead_{theme}_{w}")
            ws.set_option("order", False)
            ws.set_option("bead", False)
            load_into(ws, second)
            ws.set_mode("split")
            k2 = next((s.k for s in second["statuses"] if str(getattr(s.severity, "value", s.severity)) == "fail"), 0)
            ws.set_layer(k2)
            snap(ws, f"coupon_split_{theme}_{w}")
            if w == 1920:
                ws.set_busy("Slicing SYNTH_truss_tower.stl — layer 120 of 375")
                snap(ws, f"busy_{theme}_{w}")
                ws.set_busy(None)
            ws.close()
            ws.deleteLater()
    style.apply(app, "dark")
    ws = Workspace(gl=False, persist=False, theme="dark")
    ws.resize(1280, 800)
    ws.show()
    load_into(ws, d)
    ws.set_layer(k)
    snap(ws, "nogl_split_dark_1280")
    ws.close()
    log.info("wrote %d screenshots to %s", len(written), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
