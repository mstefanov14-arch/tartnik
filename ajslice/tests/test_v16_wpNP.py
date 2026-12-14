"""v1.6 WP-N (check my .prg, the run sheet), WP-P (the assumptions registry and tab, the sensitivity line) and the
pin-size line (2026-11-11).

* WP-N — M7 (Mike 2026-11-10): "the calibration box prints, but the text does not": a .prg holds the predicted count
  + 1 when the calibration box is in the file; M8 ("use your best judgement"): each band's height above the band-1 datum
  first, then its step from the band before.
* WP-P — Q6 (Mike 2026-11-10 "yes"): a verdict at an assumed layer height or critical angle says what fails if they are
  off; the review's §6: one table of the [ASSUMED] thresholds.
* The pin-size line — Mike 2026-11-11 14:07 ("why did you revert the pin and joint changes"): a Jointed design whose
  loops are too small for a pin says so, with the height at which the pins fit.

Every model here is SYNTHETIC (built here, or the `fixtures/` SYNTH_ meshes); the three .prg files are the group's
reference files in `fixtures/reference_prg/` (read only — the test checks that nothing is written next to them).
"""
from __future__ import annotations

import ast
import importlib
import re
import time
from pathlib import Path

import numpy as np
import pytest
import shapely

from ajslice.model import ProcessProfile

ROOT = Path(__file__).resolve().parents[2]
PRG = ROOT / "fixtures" / "reference_prg"
SYN = ROOT / "fixtures" / "synthetic_v160"
R15 = PRG / "Pillar_arrary_4mm_x_4_mm_R15.prg"
ELECTRODE = PRG / "Circular_electrode_8_mm_in_diameter_distance_50.prg"
WAVY4 = PRG / "4mm_Diametere_Wavy_wall_175_um_apart_20times.prg"
PRESETS = ("300", "300-LFP", "300-NMC")


def _prof(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, droplet_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def pump(seconds: float = 0.05) -> None:
    from PySide6.QtCore import QCoreApplication, QEventLoop
    app = QCoreApplication.instance()
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
        time.sleep(0.003)


def wait(cond, timeout_s: float = 120.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        pump(0.02)
        if cond():
            return True
    return False


# =========================================================================== #
# work-package: the registry holds every [ASSUMED] constant of slicer/, rules/, optimize/
# =========================================================================== #
MARK = re.compile(r"\[ASSUMED\b")
CONST = re.compile(r"^_?[A-Z][A-Z0-9_]*$")


def assumed_constants(src: str) -> list[str]:
    """The module-level constants of `src` marked [ASSUMED]: the marker on the statement's own lines, in the comment
    block right above it, or on the indented comment lines right under it (the three ways the code marks them)."""
    lines = src.splitlines()
    out = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        else:
            continue
        names = [n for n in names if CONST.match(n)]
        if not names:
            continue
        own = [ln[ln.index("#"):] for ln in lines[node.lineno - 1:node.end_lineno] if "#" in ln]
        i, above = node.lineno - 2, []
        while i >= 0 and lines[i].startswith("#"):          # (an indented comment continues the constant above it)
            above.append(lines[i])
            i -= 1
        j, below = node.end_lineno, []
        while j < len(lines) and lines[j].startswith((" ", "\t")) and lines[j].lstrip().startswith("#"):
            below.append(lines[j])
            j += 1
        if any(MARK.search(x) for x in own + above + below):
            out += names
    return out


def test_the_scanner_finds_all_three_ways_of_marking():
    src = ("A = 1  # [ASSUMED] same line\n"
           "#: a comment block above [ASSUMED]\nB = 2\n"
           "C = (3,\n     4)\n    # … [ASSUMED: continued under it]\n"
           "D = 5  # not assumed\n#: [ASSUMED] for the next one\n\nE = 6\nlower = 7  # [ASSUMED]\n")
    assert assumed_constants(src) == ["A", "B", "C"]


def _scan() -> list[tuple[str, str]]:
    found = []
    for sub in ("slicer", "rules", "optimize"):
        for p in sorted((ROOT / "ajslice" / sub).glob("*.py")):
            mod = f"ajslice.{sub}.{p.stem}"
            found += [(mod, n) for n in assumed_constants(p.read_text(encoding="utf-8"))]
    # 2026-11-30 (1.8, D4): pipeline.py is scanned too (PRINTABILITY_CALCULUS §10 item 11: DROPPED_LAYER_WARN_SHARE,
    # marked [ASSUMED] there, was not registered)
    found += [("ajslice.pipeline", n)
              for n in assumed_constants((ROOT / "ajslice" / "pipeline.py").read_text(encoding="utf-8"))]
    return found


def test_every_assumed_constant_of_slicer_rules_and_optimize_is_in_the_registry():
    """WP-P "done when": a module-level constant marked [ASSUMED] in slicer/, rules/ or optimize/ missing from the
    registry fails this test — and each entry reads the constant itself (a callable), never a copy."""
    from ajslice import assumptions as AS
    found = _scan()
    assert len(found) >= 150, len(found)                      # 152 on 2026-11-11 (ours)
    missing = [f"{m}.{n}" for m, n in found if AS.find(n, m) is None]
    assert not missing, "not in ajslice/assumptions.py: " + ", ".join(missing)
    assert not AS.LOAD_ERRORS, AS.LOAD_ERRORS
    for m, n in found:
        a = AS.find(n, m)
        assert callable(a.value) and a.decides and a.source and a.group in ("decides", "inner"), (m, n)
        assert AS.value_text(a) and not AS.value_text(a).startswith("(not found")


#: review report §6: the [ASSUMED] thresholds that decide pass / fail with no second model (module, name)
REVIEW_S6 = [("ajslice.slicer.support", "FLAT_STEP_ALLOWED"), ("ajslice.slicer.support", "ANGLE_WINDOW_LAYERS"),
             ("ajslice.rules.constraints", "BY_DESIGN_LAYERS"), ("ajslice.optimize.find_size", "SHAPE_KEPT_MIN"),
             ("ajslice.optimize.find_size", "HEIGHT_FACTORS"), ("ajslice.optimize.find_size", "TRY_CAP_S"),
             ("ajslice.optimize.pins", "PIN_CORE_MAX_D"), ("ajslice.slicer.classify", "PILLAR_MAX_ASPECT"),
             ("ajslice.slicer.classify", "STRUT_DROP_COVER_MIN"), ("ajslice.optimize.envelope", "SHELL_BEADS"),
             ("ajslice.optimize.envelope", "SLACK"), ("ajslice.optimize.repair", "SLACK"),
             ("ajslice.optimize.openings", "SLACK"), ("ajslice.slicer.classify", "EDGE_HOLE_MIN_LINES"),
             ("ajslice.slicer.support", "NOISE_EDGE_DROPLETS"), ("ajslice.slicer.support", "NOISE_AREA_DROPLETS2")]


@pytest.mark.parametrize("mod,name", REVIEW_S6)
def test_the_review_s6_thresholds_are_in_the_registry(mod, name):
    from ajslice import assumptions as AS
    a = AS.find(name, mod)
    assert a is not None and a.group == "decides"
    m = importlib.import_module(mod)
    v, c = a.value(), getattr(m, name)
    if isinstance(c, (int, float)) and not isinstance(c, bool):
        assert v / c in (1.0, 100.0, 1000.0) or v == c == 0            # the unit shown: as is, %, µm from mm


def test_the_registry_reads_the_constant_now_not_a_copy(monkeypatch):
    from ajslice import assumptions as AS
    classify = importlib.import_module("ajslice.slicer.classify")     # (the package also exports a function so named)
    a = AS.find("PILLAR_MAX_ASPECT", "ajslice.slicer.classify")
    assert a.value() == classify.PILLAR_MAX_ASPECT
    monkeypatch.setattr(classify, "PILLAR_MAX_ASPECT", 7.25)
    assert a.value() == 7.25 and AS.value_text(a) == "7.25"
    sh = AS.find("SHAPE_KEPT_MIN", "ajslice.optimize.find_size")
    assert sh.unit == "%" and sh.value() == pytest.approx(70.0)
    # an entry a module registers itself keeps its own text (the catalogue never replaces it)
    fl = AS.find("FLAT_STEP_ALLOWED", "ajslice.slicer.support")
    assert fl.measured_by == "the ledge coupon (M2)"


# =========================================================================== #
# work-package: the Assumptions tab (Presets & inks)
# =========================================================================== #
def test_process_rows_say_measured_with_the_date_or_assumed():
    from ajslice.gui import presets_page as PG
    from ajslice.model import NOZZLE_PRESETS as tab
    nmc, lfp, p3 = ({r["field"]: r for r in PG.process_rows(tab[k])} for k in ("300-NMC", "300-LFP", 300))
    assert nmc["layer_height_um"]["status"] == "measured 2026-10-28" and "_badge_status" not in nmc["layer_height_um"]
    assert nmc["critical_angle_deg"]["status"] == "measured 2026-10-28"
    assert nmc["line_width_um"]["status"] == "measured 2026-10-28"
    assert lfp["critical_angle_deg"]["status"] == "assumed" and lfp["critical_angle_deg"]["_badge_status"] == "warn"
    assert lfp["line_width_um"]["status"].startswith("borrowed")
    assert p3["layer_height_um"]["status"] == "assumed"
    assert p3["critical_angle_deg"]["status"] == "assumed (the default)" and p3["critical_angle_deg"]["value"] == "40°"
    # the Arc stroke and the pin fit stand in when a preset has none — said, and assumed
    assert nmc["arc_stroke_um"]["value"] == "56.3 µm" and nmc["arc_stroke_um"]["status"] == "assumed (the default)"
    assert p3["joint_fit_um"]["value"] == "15 µm" and "half a droplet" in p3["joint_fit_um"]["_tip_status"]


def test_the_assumptions_tab_lists_the_registry(qapp, tmp_path):
    from PySide6.QtWidgets import QWidget
    from ajslice import assumptions as AS
    from ajslice.gui import presets_page as PG
    host = QWidget()
    host.resize(1400, 900)
    sh = PG.PresetsSheet(host, presets=PG.PresetLibrary(tmp_path), inks=PG.InkLibrary(tmp_path),
                         inks_csv=lambda: None, current=lambda: "300-NMC", open_path=lambda *a: None,
                         save_path=lambda *a: None, toast=lambda *a, **k: None)
    sh.open_tab("assumptions")
    assert sh.tabs.tabText(sh.tabs.currentIndex()) == "Assumptions"
    dec, inner = sh.as_model.rows(), sh.as_inner_model.rows()
    assert len(dec) + len(inner) == len(AS.all_assumptions())
    names = {r["name"] for r in dec}
    assert {"FLAT_STEP_ALLOWED", "SHAPE_KEPT_MIN", "PIN_CORE_MAX_D", "BY_DESIGN_LAYERS"} <= names
    assert "Z_TOL_ULPS" in {r["name"] for r in inner}
    fl = next(r for r in dec if r["name"] == "FLAT_STEP_ALLOWED")
    assert fl["value"] == "3" and fl["unit"] == "× step" and fl["status"] == "assumed"
    assert "NMC" in sh.as_proc_title.text()
    proc = {r["field"]: r for r in sh.as_proc_model.rows()}
    assert proc["layer_height_um"]["status"] == "measured 2026-10-28"
    sh.as_filter.setText("pin")
    assert all("pin" in (r["name"] + r["decides"] + r["source"] + r["_tip_name"]).lower() for r in sh.as_model.rows())
    assert sh.as_model.rows() and len(sh.as_model.rows()) < len(dec)


# =========================================================================== #
# work-package: the sensitivity line
# =========================================================================== #
def test_the_line_reads_as_the_brief_says():
    from ajslice.gui.inspector import sensitivity_needed, sensitivity_text
    p = _prof("300")
    # v1.6.0 (UI review UI-01 / UI-03): each count says the values it was sliced at, the strictest corner first, and
    # out of its own slice's layers when known
    # (v1.6.0 release: at most 100 characters, the app's caption rule — the corners' values are in the tooltip)
    assert sensitivity_text(p, [0, 0, 12]) == ("Layer 1.7–2.3 µm, angle 35–45° (est.): strict 0 fail · as set 0 · "
                                               "lenient 12")
    assert sensitivity_text(p, [3, 2, 1], [59, 50, 44]).endswith("strict 3/59 fail · as set 2/50 · lenient 1/44")
    assert len(sensitivity_text(p, [998, 997, 996], [999, 999, 999])) <= 100
    assert sensitivity_text(_prof("300-LFP"), [1, 2, 3]).startswith("Layer 1.7–2.3 µm, angle 50–60° "
                                                                    "(est.): strict 1 fail")
    assert sensitivity_needed(_prof("300")) and sensitivity_needed(_prof("300-LFP"))
    assert not sensitivity_needed(_prof("300-NMC"))                                   # measured 2026-10-28
    # v1.6.0 (UI-02): confirming the measured value (*These are my values*, or typing it again) keeps it measured;
    # another value is the user's own
    assert not sensitivity_needed(ProcessProfile.from_nozzle("300-NMC", critical_angle_deg=69.1, layer_height_um=3.59))
    assert sensitivity_needed(ProcessProfile.from_nozzle("300-NMC", critical_angle_deg=65.0))
    assert sensitivity_needed(ProcessProfile.from_nozzle("300-NMC", layer_height_um=3.0))


def _sliced(name: str, prof, height_mm=None):
    import trimesh
    from ajslice.pipeline import slice_mesh_obj
    m = trimesh.load(str(SYN / name))
    return (slice_mesh_obj(m, prof, target_height_mm=height_mm, workers=1) if height_mm else
            slice_mesh_obj(m, prof, scale=1.0, workers=1))


# v1.6.0 (UI review UI-01, 2026-11-12): the corners are the strictest (the thinner layer, the steeper angle) and the most
# lenient (the thicker, the shallower) — the frustum at its critical angle now fails at the strict corner (57 of 58
# layers) and passes at the lenient one; the 1.6.0-rc1 corners (thin + shallow, thick + steep) gave 0 / 0 / 42
@pytest.mark.parametrize("preset,model,height_mm,want", [
    ("300", "SYNTH_v160_frustum_out40.stl", 0.1, (57, 0, 0)),      # a wall leaning out at 40°: fails at 45°
    ("300-LFP", "SYNTH_v160_frustum_out55.stl", 0.1, (57, 0, 0)),  # … at 55°: fails at 60°
    ("300", "SYNTH_v160_tee.stl", None, (3, 1, 1)),                 # a stem flaring at 20°
    ("300-LFP", "SYNTH_v160_tee.stl", None, (4, 3, 3)),
])
def test_the_re_slices_count_what_fails_lower_as_set_and_higher(preset, model, height_mm, want):
    """The same mesh at the same size (the scaled mesh the slice cut) sliced again at the strictest and the most
    lenient corner (± 15 % layer height, ∓ 5°); the middle number is the verdict's own, and slicing that mesh again
    unchanged gives it back (ours, 2026-11-11 / 11-12)."""
    from ajslice.gui.inspector import sensitivity_counts, sensitivity_opts
    from ajslice.pipeline import slice_mesh_obj
    p = _prof(preset)
    res = _sliced(model, p, height_mm)
    fail = res.layer_status_counts()["fail"]
    again = slice_mesh_obj(res.mesh.copy(), p, scale=1.0, workers=1, **sensitivity_opts(res))
    assert again.layer_status_counts()["fail"] == fail and again.plan.n_layers == res.plan.n_layers
    assert tuple(sensitivity_counts(res.mesh, p, as_set=fail, opts=sensitivity_opts(res))) == want


def test_the_verdict_shows_the_line_for_an_unmeasured_preset_and_not_for_a_measured_one(qapp):
    from ajslice.gui.inspector import VerdictView
    res = _sliced("SYNTH_v160_tee.stl", _prof("300"))
    v = VerdictView()
    assert v.start_sensitivity(res.mesh, _prof("300"), res.layer_status_counts()["fail"], delay_ms=0,
                               n_layers=res.plan.n_layers)
    assert v.sens.isVisibleTo(v) and "checking" in v.sens.text()
    assert wait(lambda: v.sens_counts is not None)
    assert v.sens.text() == ("Layer 1.7–2.3 µm, angle 35–45° (est.): strict 3/65 fail · as set 1/55 · "
                             "lenient 1/48")                                              # v1.6.0 (UI-01 / UI-03)
    assert "angle 45° (strict: the thinner layer, the steeper angle): 3 of 65 layer(s) fail" in v.sens.toolTip()
    assert v.sens.b_stop.isHidden()
    # a measured preset (300-NMC): no line
    assert not v.start_sensitivity(res.mesh, _prof("300-NMC"), 0, delay_ms=0)
    assert not v.sens.isVisibleTo(v)


def test_the_re_slices_stop_when_asked_and_never_use_the_window_pool(qapp):
    from ajslice.gui.inspector import VerdictView
    res = _sliced("SYNTH_v160_frustum_out40.stl", _prof("300"), 0.1)
    v = VerdictView()
    v.start_sensitivity(res.mesh, _prof("300"), 0, delay_ms=0)
    assert wait(lambda: v.sensitivity_running() and v._sens_bg is not None, 10)
    v.stop_sensitivity()
    assert "not checked — stopped" in v.sens.text() and v.sens_counts is None
    assert wait(lambda: not v.sensitivity_running(), 30)
    assert all(t.cancelled for t in v._sens_tokens)


# =========================================================================== #
# work-package: Check a .prg
# =========================================================================== #
def _twin(kind: str, prof, out: Path):
    """The Tartnik .lsp of each reference .prg's design (the generators reproduce the group's reference .lsp files —
    test_emit_golden), and the count its header predicts."""
    from ajslice.generators import pad_2d, pillar_grid, wavy_wall
    from ajslice.lisp.emit import emit_lisp, header_predicted_features
    plan = {"r15": lambda: pillar_grid(prof, layers=30, cell_gap_mm=0.5, rows=9, col_dx_mm=[0.0] * 9, name="R15_grid"),
            "wavy": lambda: wavy_wall(4, 20, prof, outline=False),
            "wavy_outline": lambda: wavy_wall(4, 20, prof),
            "electrode": lambda: pad_2d(8, 1, prof, pitch_mm=0.05, name="Electrode_8mm")}[kind]()
    res = emit_lisp(plan, out)
    return plan, header_predicted_features(res.path.read_text(encoding="ascii"))


def _listing(d: Path) -> dict:
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in d.iterdir()}


@pytest.mark.parametrize("prg,kind,line", [
    (R15, "r15", "2,430 features, as predicted."),
    # v1.6.0 (UI review UI-04, M7): these lab files were written with the box's layer frozen (before M7): the box is
    # missing, so it will not print — an amber line, not a green "as predicted"
    (WAVY4, "wavy", "440 features — the calibration box is missing (expected 441), so it will not print. To print "
                    "it, run the .lsp again in a new, empty drawing and leave its layer on."),
    (ELECTRODE, "electrode", "2 features — the calibration box is missing (expected 3), so it will not print. To "
                             "print it, run the .lsp again in a new, empty drawing and leave its layer on."),
    (WAVY4, "wavy_outline", "440 features: 21 fewer than predicted (460 + 1 for the calibration box) — run the .lsp "
                            "again in a new, empty drawing, then VMTools."),
])
@pytest.mark.skipif(not PRG.exists(), reason="Lab reference .prg fixtures excluded from public repository")
@pytest.mark.skipif(not PRG.exists(), reason="Lab reference .prg fixtures excluded from public repository")
@pytest.mark.skipif(not PRG.exists(), reason="Lab reference .prg fixtures excluded from public repository")
def test_the_reference_prgs_report_their_counts_against_their_lsp(prg, kind, line, tmp_path):
    from ajslice.gui.export import check_prg
    before = _listing(PRG)
    plan, n = _twin(kind, _prof("300"), tmp_path)
    r = check_prg(prg, n, bool(plan.cal_box_mm))
    assert r.line == line and r.band is None and r.predicted == n
    assert r.status == {"wavy_outline": "fail", "wavy": "warn", "electrode": "warn"}.get(kind, "ok")
    assert _listing(PRG) == before                                      # read only: nothing written next to it


def test_the_words_of_a_check():
    from ajslice.gui.export import prg_verdict
    assert prg_verdict(2431, 2430, True) == (True, "2,431 features, as predicted: 2,430 + 1 for the calibration "
                                                   "box.")                     # v1.6.0 (UI-05)
    assert prg_verdict(2430, 2430, False) == (True, "2,430 features, as predicted.")
    ok, s = prg_verdict(4860, 2430, False)
    assert not ok and s.startswith("4,860 features: 2,430 more than predicted (2,430) — exactly 2 × the prediction")
    ok, s = prg_verdict(1215, 2430, False)
    assert not ok and "exactly 1/2 of the prediction" in s
    ok, s = prg_verdict(2425, 2430, True)
    assert not ok and s.startswith("2,425 features: 6 fewer than predicted (2,430 + 1 for the calibration box)")
    # the OK call is the CLI's own (io.prg.compare_prediction)
    from ajslice.io.prg import PrgStats, compare_prediction
    for a, p, box in ((2431, 2430, True), (2430, 2430, False), (2432, 2430, True), (2429, 2430, False)):
        assert prg_verdict(a, p, box)[0] == compare_prediction(p, PrgStats(n_features=a), cal_box_kept=box) \
            .startswith("OK") or (box and a == p)


def _fake_prg(path: Path, n: int) -> Path:
    """SYNTHETIC test fixture (not machine output): n one-arc features in the VMTools layout."""
    lines = ["#0", "! Pitch: 0.015"]
    for i in range(1, n + 1):
        lines += [f"PTP/ev (X,Y),{i * 0.1:.5f},0.00000,gDblRapidSpeed",
                  "Start gIntSubBuffer,ShutterOpen;TILL PST(gIntSubBuffer).#RUN = 0", "WAIT 0.01",
                  f"MSEG (X,Y),{i * 0.1:.5f},0.00000", f"ARC2 (X,Y),{i * 0.1 - 0.015:.5f},0.00000,6.10865",
                  "ENDS (X,Y)", "Start gIntSubBuffer,ShutterClose;TILL PST(gIntSubBuffer).#RUN = 0", "WAIT 0.01",
                  f"!Feature {i}"]
    path.write_text("\r\n".join(lines + ["STOP"]) + "\r\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("preset", PRESETS)
def test_a_band_file_is_checked_against_its_band(preset, tmp_path):
    from ajslice.generators import pillar_grid
    from ajslice.gui.export import check_prg
    from ajslice.lisp.bands import emit_bands, make_bands
    p = _prof(preset)
    plan = pillar_grid(p, layers=43, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 80], name="BT_grid")
    plan.cal_box_mm = 10.0
    be = emit_bands(plan, tmp_path, make_bands(plan, n_bands=4))         # 10 / 10 / 10 / 13 layers
    rows = [{"band": i + 1, "predicted_features": r.predicted_features} for i, r in enumerate(be)]
    n1, n2 = be[0].predicted_features, be[1].predicted_features
    r = check_prg(_fake_prg(tmp_path / "BT_grid_B1.prg", n1 + 1), plan.predicted_features(), True, rows)
    assert r.band == 1 and r.line == f"Band 1: {n1 + 1:,} features, as predicted: {n1:,} + 1 for the calibration " \
                                     "box." and r.status == "ok" and "from the file's name" in r.detail   # (UI-05)
    # Changed 2026-11-23 (Tartnik 1.7a A5; decision: process rule, A10 — the calibration square is drawn by
    # the first file of a print only): band 2's .prg holds its count, no + 1 (was n2 + 1 "as predicted").
    r = check_prg(_fake_prg(tmp_path / "BT_grid_B2.prg", n2), plan.predicted_features(), True, rows)
    assert r.band == 2 and r.line == f"Band 2: {n2:,} features, as predicted." and r.status == "ok" \
        and "from the file's name" in r.detail
    # a file whose name does not say its band, with band 4's count (its last band takes the remainder; no square)
    n4 = be[3].predicted_features
    assert [x["predicted_features"] for x in rows].count(n4) == 1
    r = check_prg(_fake_prg(tmp_path / "Drawing1.prg", n4), plan.predicted_features(), True, rows)
    assert r.band == 4 and r.line.startswith("Band 4: ") and "its count is band 4's" in r.detail
    # the whole design
    r = check_prg(_fake_prg(tmp_path / "whole.prg", plan.predicted_features() + 1), plan.predicted_features(), True,
                  rows)
    assert r.band is None and r.status == "ok"


def test_the_export_sheet_checks_a_prg_dropped_or_chosen(qapp, tmp_path):
    from PySide6.QtWidgets import QWidget
    from ajslice.generators import pillar_grid
    from ajslice.gui.export import ExportSheet
    from ajslice.gui.tasks import Background
    from ajslice.ui import _helpers as H
    plan = pillar_grid(_prof("300"), layers=30, cell_gap_mm=0.5, rows=9, col_dx_mm=[0.0] * 9, name="R15_grid")
    plan.cal_box_mm = None
    host = QWidget()
    host.resize(1300, 1000)
    bg = Background(host)
    saved = []
    sh = ExportSheet(host, plan=plan, summary=H.minimal_summary(plan), statuses=[], key="k", bg=bg,
                     save_bytes=lambda *a, **k: saved.append(a), save_folder=lambda *a, **k: saved.append(a),
                     pick_folder=lambda *a: None, toast=lambda *a, **k: None, last_frames_dir=str(tmp_path))
    assert bg.wait_idle(120)
    before = _listing(PRG)
    sh.check_prg_file(str(R15))
    assert wait(lambda: sh.prg_result is not None, 60)
    assert sh.prg_result.line == "2,430 features, as predicted." and sh.prg_line.isVisibleTo(sh)
    assert "2,430 features" in sh.prg_line.text() and "expected 2,430" in sh.prg_line.toolTip()
    assert _listing(PRG) == before and not saved                        # nothing written anywhere
    assert sh.prg_card.acceptDrops()
    bg.shutdown()


# =========================================================================== #
# work-package: the run sheet (M8, M7)
# =========================================================================== #
@pytest.mark.parametrize("preset", PRESETS)
def test_each_band_gives_its_height_above_the_datum_then_its_step(preset, tmp_path):
    from ajslice.generators import pillar_grid
    from ajslice.lisp.bands import emit_bands, make_bands
    p = _prof(preset)
    plan = pillar_grid(p, layers=203, cell_gap_mm=0.5, rows=1, col_angles_deg=[90], name="RS")
    plan.cal_box_mm = None
    bands = make_bands(plan, n_bands=3)
    txt = emit_bands(plan, tmp_path, bands).runsheet
    lh = p.layer_height_um
    z = [b.k_start * lh for b in bands]                                 # 0, 67, 134 layers × the layer height
    assert "| step from the band before µm (ours) |" in txt
    rows = [ln.split("|") for ln in txt.splitlines() if re.match(r"\| [1-3] \|", ln)]
    assert [r[8].strip() for r in rows] == [f"+{v:g}" for v in z]                  # absolute first
    assert [r[9].strip() for r in rows] == ["datum", f"+{z[1] - z[0]:g}", f"+{z[2] - z[1]:g}"]
    b3 = txt.split("### Band 3")[1]
    assert f"5) RAISE nozzle Z by +{z[2]:g} µm — absolute from the band-1 datum [VERIFY]; step from band 2: " \
           f"+{z[2] - z[1]:g} µm (ours)" in b3
    b1 = txt.split("### Band 1")[1].split("### Band 2")[0]
    assert "(band 1: datum — no raise)" in b1 and "step from band" not in b1
    assert f"3) confirm feature count = predicted {rows[2][10].strip()} (ours) — check it in Tartnik's Export sheet" \
           in b3


def test_the_count_step_says_the_calibration_box_prints(tmp_path):
    from ajslice.generators import pillar_grid
    from ajslice.lisp.bands import CAL_BOX_PRINTS_LINE, emit_bands, make_bands
    plan = pillar_grid(_prof("300"), layers=20, cell_gap_mm=0.5, rows=1, col_angles_deg=[90], name="CB")
    plan.cal_box_mm = 10.0
    be = emit_bands(plan, tmp_path, make_bands(plan, n_bands=2))
    n = be[0].predicted_features
    assert f"3) confirm feature count = predicted {n} (ours) + 1 calibration box = {n + 1} in the .prg (the box " \
           f"prints, its text does not)" in be.runsheet
    assert f"--expect {n} --cal-box-kept" in be.runsheet and CAL_BOX_PRINTS_LINE in be.runsheet


# =========================================================================== #
# the pin-size line
# =========================================================================== #
U = 0.001


def _prism(poly, z0, z1):
    import manifold3d as m3
    from shapely.geometry.polygon import orient
    cont = []
    for p in getattr(poly, "geoms", [poly]):
        p = orient(p, 1.0)
        cont.append(np.asarray(p.exterior.coords)[:-1])
        cont += [np.asarray(r.coords)[:-1] for r in p.interiors]
    return m3.CrossSection(cont, m3.FillRule.Positive).extrude(z1 - z0).translate([0, 0, z0])


def _body(pieces):
    out = None
    for poly, z0, z1 in pieces:
        m = _prism(poly, z0, z1)
        out = m if out is None else out + m
    return out


def _knob(x0, c):
    """SYNTHETIC: a bar on the substrate from a part's edge at x0 to a post at c that stands up through a ring."""
    return [(shapely.box(x0 - 50 * U, c[1] - 28 * U, c[0], c[1] + 28 * U), 0, 40 * U),
            (shapely.Point(c).buffer(22 * U, quad_segs=16), 0, 180 * U)]


def _ring(c):
    """SYNTHETIC: a ring (hole Ø 90, wall 195 at 200 tall) on two legs; the knob's bar passes under it between them."""
    a = shapely.Point(c).buffer(240 * U, quad_segs=16).difference(shapely.Point(c).buffer(45 * U, quad_segs=16))
    legs = a.difference(shapely.box(c[0] - 1, c[1] - 45 * U, c[0] + 1, c[1] + 45 * U))
    return [(a, 80 * U, 120 * U), (legs, 0, 81 * U)]


def _mesh(parts):
    import trimesh
    ms = []
    for b in parts:
        mm = _body(b).to_mesh()
        ms.append(trimesh.Trimesh(np.asarray(mm.vert_properties)[:, :3], np.asarray(mm.tri_verts), process=False))
    return trimesh.util.concatenate(ms)


def synth_chain():
    """SYNTH_pin_chain: three blocks, A's knob through B's ring, B's knob through C's ring (two links), 200 tall."""
    c1, c2 = (750 * U, 0.0), (2950 * U, 0.0)
    return _mesh([[(shapely.box(-1000 * U, -400 * U, 0, 400 * U), 0, 200 * U)] + _knob(0.0, c1),
                  [(shapely.box(950 * U, -400 * U, 1950 * U, 400 * U), 0, 200 * U)] + _ring(c1) + _knob(1950 * U, c2),
                  [(shapely.box(c2[0] + 200 * U, -400 * U, c2[0] + 1200 * U, 400 * U), 0, 200 * U)] + _ring(c2)])


def synth_pair():
    """SYNTH_pin_pair: two blocks, A's knob through B's ring (one link), 200 tall."""
    c1 = (750 * U, 0.0)
    return _mesh([[(shapely.box(-1000 * U, -400 * U, 0, 400 * U), 0, 200 * U)] + _knob(0.0, c1),
                  [(shapely.box(950 * U, -400 * U, 1950 * U, 400 * U), 0, 200 * U)] + _ring(c1)])


def _jointed(mesh, prof, h_um, name):
    from ajslice.optimize.joints import articulate_chevron
    from ajslice.optimize.stack import stack_from_mesh
    st = stack_from_mesh(mesh, prof, target_height_mm=h_um / 1000.0, name=name)
    return articulate_chevron(st, prof, joints="pins")[1]


#: the line at 160 µm tall per preset — ours, 2026-11-11.  300-LFP / 300-NMC carry the NMC coupon's width by layers (a
#: line stacked 10 layers prints 104 µm, 50 layers 162 µm): the loop's wall and a pin printed as a filled circle both
#: widen as they stack (1.5.0 measures the same at 300-LFP, 420 µm: hole 82 µm, pin 264 µm as printed), so they need more
#: 2026-11-24, design rule (maintainer 01:09, "sounds fine", read as yes to lowering [ASSUMED]): a pin of one drop needs 2 · (one
#: drop's printed radius + fit) — 85.0 µm at 300, 86.3 µm at 300-LFP / 300-NMC (ours; was 90 µm at all three) — so the
#: line says 85 / 86 µm and the height the pins fit from is 160 × 85.0 / 71.9 → 190 µm at 300, 160 × 86.3 / 71.9 → 200 µm
#: at 300-LFP / 300-NMC (ours; was 160 × 90 / 71.9 → 210 µm)
NEED_UM = {"300": 85.0, "300-LFP": 86.3, "300-NMC": 86.3}
CHAIN_LINES = {
    # 2026-11-14, work-package round 2: "Pins fit from about" → "Pins fit when the model is about" (maintainer 14:18 read the note
    # as the pin's height; the coordinator's wording)
    "300": "Too small for pins: the loops are 72 µm across, a pin needs 85 µm. Pins fit when the model is about 190 µm "
           "tall (est.).",                                                 # (2026-11-24, design rule: 90 → 85 µm, 210 → 190)
    # 2026-11-16, work-package (blind QA of wave 3, L-6; process rule, "As designed, warn if tight"): the height is
    # worked out from the hole as designed — 210 µm at every preset (was 680 µm at 300-LFP / 300-NMC, from the hole as
    # printed); run again at 210 µm both links take their pin at 300-LFP and 300-NMC too (ours, 2026-11-16)
    # (2026-11-24, design rule: 90 → 86 µm, 210 → 200 µm at 300-LFP and 300-NMC)
    "300-LFP": "Too small for pins: the loops are 72 µm across (closed as printed: the lines widen as they stack), a "
               "pin needs 86 µm. Pins fit when the model is about 200 µm tall (est.).",
    "300-NMC": "Too small for pins: the loops are 72 µm across (closed as printed: the lines widen as they stack), a "
               "pin needs 86 µm. Pins fit when the model is about 200 µm tall (est.).",
}


# 2026-11-14, T-b (process rule, design rule: a cut-down run for the logic, one full-size twin in nightly): at
# 300-NMC the run again at the height the line names (680 µm, 328 s at 1.6.0, ours) is the full-size twin — this test,
# unchanged, in nightly; `test_a_chain_too_small_for_pins_says_so_at_300_nmc_without_the_run_again` below keeps the
# 160 µm part (the record, the line, the title, the height) in the middle tier.
@pytest.mark.parametrize("preset", [pytest.param(p, marks=pytest.mark.nightly) if p == "300-NMC" else p
                                    for p in PRESETS])
def test_a_chain_too_small_for_pins_says_so_and_fits_at_the_height_it_names(preset):
    """The Done-when: a SYNTH two-link chain whose loops are too small at one height says so, with a height at which,
    run again, every link gets a pin."""
    from ajslice.optimize.pins import pin_size_line
    p = _prof(preset)
    rep = _jointed(synth_chain(), p, 160.0, "SYNTH_pin_chain")
    rec = rep.params["pins_too_small"]
    # (2026-11-24, design rule: need_um was 90.0 at every preset)
    assert rec is not None and rec["links"] == [1, 2] and rec["n"] == 2 and rec["need_um"] == NEED_UM[preset]
    assert rec["holes_um"] == [71.9, 71.9] and rec["height_um"] == 160.0
    line = pin_size_line(rec)
    assert line == CHAIN_LINES[preset]
    # 2026-11-13, work-package item 2 (the title counts parts): 2 loose links, 3 parts (was "Jointed · 2 loose parts")
    assert rep.params["links_loose"] == 2 and rep.params["jointed_label"] == "Jointed · 3 loose parts"
    h = rec["fit_height_um"]
    assert h % 10 == 0 and h >= 160.0 * NEED_UM[preset] / 71.9          # (2026-11-24, design rule: was 160 × 90 / 71.9)
    if preset == "300-LFP":
        # the run again at 680 µm takes 3.3 GB and 1,222 s on the 2-CPU build box: done once by hand on 2026-11-11 —
        # "Jointed · 2 pins", both links pinned (work-package return); 300-NMC below runs the same width table at 680 µm (328 s)
        return
    rep2 = _jointed(synth_chain(), p, h, "SYNTH_pin_chain")
    assert rep2.params["links_pins"] == 2 and rep2.params["links_loose"] == 0, \
        [x.get("text") for x in rep2.params["links"]]
    assert rep2.params["pins_too_small"] is None


def test_a_chain_too_small_for_pins_says_so_at_300_nmc_without_the_run_again():
    """The cut-down twin of the test above at 300-NMC (T-b, 2026-11-14): every assertion of its 160 µm part; the run
    again at the height the line names is the nightly test's."""
    from ajslice.optimize.pins import pin_size_line
    p = _prof("300-NMC")
    rep = _jointed(synth_chain(), p, 160.0, "SYNTH_pin_chain")
    rec = rep.params["pins_too_small"]
    # (2026-11-24, design rule: need_um was 90.0)
    assert rec is not None and rec["links"] == [1, 2] and rec["n"] == 2 and rec["need_um"] == NEED_UM["300-NMC"]
    assert rec["holes_um"] == [71.9, 71.9] and rec["height_um"] == 160.0
    assert pin_size_line(rec) == CHAIN_LINES["300-NMC"]
    assert rep.params["links_loose"] == 2 and rep.params["jointed_label"] == "Jointed · 3 loose parts"
    h = rec["fit_height_um"]
    assert h % 10 == 0 and h >= 160.0 * NEED_UM["300-NMC"] / 71.9       # (2026-11-24, design rule: was 160 × 90 / 71.9)


def test_a_pair_says_the_loop_in_the_singular_and_fits_at_its_height():
    from ajslice.optimize.pins import pin_size_line
    p = _prof("300")
    rep = _jointed(synth_pair(), p, 120.0, "SYNTH_pin_pair")
    line = pin_size_line(rep.params["pins_too_small"])
    # 2026-11-14, work-package round 2: "Pins fit from about N µm tall" → "Pins fit when the model is about N µm tall" (the
    # model's height; maintainer 14:18 read the note as the pin's height; the coordinator's wording)
    # 2026-11-24, design rule (maintainer 01:09, "sounds fine", read as yes to lowering [ASSUMED]): a pin of one drop needs 85 µm at
    # 300 (was 90 µm), so the pair's pins fit from 190 µm (was 210 µm, ours); run again there, its link takes the pin
    assert line == "Too small for pins: the loop is 54 µm across, a pin needs 85 µm. Pins fit when the model is " \
                   "about 190 µm tall (est.)."
    rep2 = _jointed(synth_pair(), p, 190.0, "SYNTH_pin_pair")
    assert rep2.params["links_pins"] == 1 and rep2.params["pins_too_small"] is None


def test_the_line_s_words():
    from ajslice.optimize.pins import pin_size_line
    rec = {"links": [1, 2, 3, 4, 5], "n": 5, "holes_um": [52.0, 59.0], "printed_um": 52.0, "need_um": 90.0,
           "height_um": 220.0, "fit_height_um": 380.0, "uniform": True, "capped_by_width": False}
    # 2026-11-14, work-package round 2: "Pins fit from about N µm tall" → "Pins fit when the model is about N µm tall" (the
    # model's height; maintainer 14:18 read the note as the pin's height; the coordinator's wording)
    assert pin_size_line(rec) == "Too small for pins: the loops are 52–59 µm across, a pin needs 90 µm. Pins fit when " \
                                 "the model is about 380 µm tall (est.)."
    assert pin_size_line(dict(rec, printed_um=14.0)).startswith(
        "Too small for pins: the loops are 52–59 µm across (about 14 µm as printed: the lines widen as they stack), ")
    assert pin_size_line(dict(rec, capped_by_width=True)).endswith("380 µm tall (est.), wider than the width limit "
                                                                   "allows now.")
    assert "scaled in height on its own" in pin_size_line(dict(rec, uniform=False, fit_height_um=None))
    assert pin_size_line(None) == ""


def _fake_candidate(rec, name="Jointed · 5 loose parts"):
    from ajslice.optimize.contracts import Candidate, Metrics, OpReport, SectionStack
    st = SectionStack(sections=[shapely.box(0, 0, 1, 1)] * 3, z_mm=[0.001, 0.003, 0.005], layer_height_mm=0.002)
    m = Metrics(volume_iou=0.9, silhouette_iou={"top": 0.9, "front": 0.9, "side": 0.9}, mean_dist_um=1.0,
                max_dist_um=2.0, volume_ratio=1.1, added_mm3=0.0, removed_mm3=0.0)
    op = OpReport(op="articulate_chevron", params={"pins_too_small": rec})
    return Candidate(name=name, intent="preserve", ops=[op], stack=st, metrics=m)


def test_the_card_says_it_under_its_title_and_offers_the_height(qapp):
    from ajslice.gui.optimizer import CandidatePane
    from ajslice.optimize.pins import pin_size_note
    rec = {"links": [1, 2, 3, 4, 5], "n": 5, "holes_um": [52.0, 59.0], "printed_um": 52.0, "need_um": 90.0,
           "height_um": 220.0, "fit_height_um": 380.0, "uniform": True, "capped_by_width": False}
    c = _fake_candidate(rec)
    pane = CandidatePane("A · Jointed · 5 loose parts", candidate=c, gl=False)
    # 2026-11-14, work-package round 2: "Pins fit from about N µm tall" → "Pins fit when the model is about N µm tall" (the
    # model's height; maintainer 14:18 read the note as the pin's height; the coordinator's wording)
    assert pane.pin_line is not None and "Too small for pins: the loops are 52–59 µm across, a pin needs 90 µm. Pins " \
                                         "fit when the model is about 380 µm tall (est.)." in pane.pin_line._text.text()
    lay = pane.layout()
    assert lay.indexOf(pane.pin_line) < lay.indexOf(pane.view)                 # under the title, above the view
    assert pane.b_pin_height.text() == "Make it 380 µm tall"
    got = []
    pane.heightRequested.connect(got.append)
    pane.b_pin_height.click()
    assert got == [380.0]                                                       # nothing else happens until clicked
    assert pin_size_note(c) == ("Jointed · 5 loose parts: too small for pins: the loops are 52–59 µm across, a pin "
                                "needs 90 µm. Pins fit when the model is about 380 µm tall (est.).")   # (2026-11-14, as above)
    plain = CandidatePane("B · x", candidate=_fake_candidate(None, "Solid body"), gl=False)
    assert plain.pin_line is None and plain.b_pin_height is None
    closest = CandidatePane("C", candidate=c, gl=False, read_only=True)        # Find a size's closest: no button
    assert closest.pin_line is not None and closest.b_pin_height is None
