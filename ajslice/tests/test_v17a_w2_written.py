"""Tartnik 1.7a A5: what the optimizer writes and says, and its repair.

* The calibration square is drawn by the first file of a print only (A10: the calibration square
  is fine as one layer pass): a band-2 .prg holds its band's count, no +1 (`gui/export.check_prg`,
  `ui/_helpers.build_bands`), and the DXF band export draws the square in band 1's file only (`lisp/dxf.emit_dxf`).
* The 1.7a findings on written files (tests added below as each one is done).

Every model here is SYNTHETIC (built here, or the `fixtures/` SYNTH_ meshes).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

from pathlib import Path

import pytest

from ajslice.model import ProcessProfile

ROOT = Path(__file__).resolve().parents[2]
PRESETS = ("300", "300-LFP", "300-NMC")


def _prof(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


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


def _grid(preset: str, cal: bool = True):
    from ajslice.generators import pillar_grid
    plan = pillar_grid(_prof(preset), layers=43, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 80], name="A5_grid")
    plan.cal_box_mm = 10.0 if cal else None
    return plan


# --------------------------------------------------------------------------- #
# the calibration square: file 1 only (A10) — the .prg check and the DXF band export
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("preset", PRESETS)
def test_a_later_band_prg_holds_its_count_without_the_square(preset, tmp_path):
    from ajslice.gui.export import check_prg
    from ajslice.lisp.bands import emit_bands, make_bands
    plan = _grid(preset)
    be = emit_bands(plan, tmp_path, make_bands(plan, n_bands=4))
    rows = [{"band": i + 1, "predicted_features": r.predicted_features} for i, r in enumerate(be)]
    n1, n2 = be[0].predicted_features, be[1].predicted_features
    # band 1 draws the square: its count + 1
    r = check_prg(_fake_prg(tmp_path / "A5_grid_B1.prg", n1 + 1), plan.predicted_features(), True, rows)
    assert r.band == 1 and r.status == "ok" and r.expected == n1 + 1
    # band 2 does not: its count, as predicted, and no "box missing"
    r = check_prg(_fake_prg(tmp_path / "A5_grid_B2.prg", n2), plan.predicted_features(), True, rows)
    assert r.band == 2 and r.status == "ok" and r.expected == n2, (r.line, r.status)
    assert r.line == f"Band 2: {n2:,} features, as predicted." and "missing" not in r.line
    # band 2 with one more feature is not as predicted
    r2= check_prg(_fake_prg(tmp_path / "A5_grid_B2.prg", n2 + 1), plan.predicted_features(), True, rows)
    assert r2.band == 2 and r2.status == "fail"
    # a file whose name does not say its band, with band 4's count (no square): band 4 is named
    n4 = be[3].predicted_features
    if [x["predicted_features"] for x in rows].count(n4) == 1 and n4 not in (n1 + 1, plan.predicted_features()):
        r = check_prg(_fake_prg(tmp_path / "Drawing1.prg", n4), plan.predicted_features(), True, rows)
        assert r.band == 4 and r.status == "ok" and "its count is band 4's" in r.detail


@pytest.mark.parametrize("preset", PRESETS)
def test_the_app_band_rows_check_a_later_band_without_the_square(preset, tmp_path):
    """The app's band table rows (`ui._helpers.build_bands`), as the Export sheet hands them to `check_prg`."""
    from ajslice.gui.export import check_prg
    from ajslice.ui import _helpers as H
    plan = _grid(preset)
    b = H.build_bands(plan, H.minimal_summary(plan), 3)
    assert not b.errors, b.errors
    rows = [dict(r) for r in b.rows]
    n1, n3 = rows[0]["predicted_features"], rows[2]["predicted_features"]
    assert check_prg(_fake_prg(tmp_path / "A5_grid_B1.prg", n1 + 1), plan.predicted_features(), True, rows).status \
        == "ok"
    r = check_prg(_fake_prg(tmp_path / "A5_grid_B3.prg", n3), plan.predicted_features(), True, rows)
    assert r.band == 3 and r.status == "ok" and r.expected == n3, r.line
    # the run sheet in the same zip says the same: + 1 in file 1's step 3 only
    assert b.runsheet.count("+ 1 calibration box") == 1


@pytest.mark.parametrize("preset", PRESETS)
def test_the_dxf_band_export_draws_the_square_in_band_1_only(preset, tmp_path):
    import ezdxf
    from ajslice.lisp.bands import make_bands
    from ajslice.lisp.dxf import emit_dxf
    plan = _grid(preset)
    bands = make_bands(plan, n_bands=3)
    boxes = []
    for b in bands:
        doc = ezdxf.readfile(emit_dxf(plan, tmp_path, name=f"A5_grid_{b.label}", band=b))
        boxes.append(sum(1 for e in doc.modelspace() if e.dxf.layer == "CALIB_BOX"))
    assert boxes == [1, 0, 0]
    whole = ezdxf.readfile(emit_dxf(plan, tmp_path, name="A5_grid"))
    assert sum(1 for e in whole.modelspace() if e.dxf.layer == "CALIB_BOX") == 1


# --------------------------------------------------------------------------- #
# row G: the console's link lines hold the record's words in full
# --------------------------------------------------------------------------- #
def test_the_console_link_lines_hold_the_record_in_full():
    """Point 7 (eye_tight S1 native): the console said "part 1 and part 2 print turned — loose,
    printed apart" and the pin's reason; the record also says where part 1 prints, both turn axes and why no slotted
    form.  SYNTHETIC record (its words are the QA run's, its numbers made up here)."""
    from ajslice.cli import _design_link_lines
    text = ("link 1: loose — the loop's hole is 86 µm across at its narrowest; a pin of one drop needs 90 µm; part 1 "
            "prints 0.3 mm toward +x of its place, ≥ 88 µm from every other part; a slotted loop is not made: part 2's "
            "loop would hang 52 µm above the plate; part 1 prints turned 90° about the axis (−0.98, 0.20, 0.00), lying "
            "flat, 140 µm tall; part 2 prints turned 90° about the axis (0.98, 0.18, 0.00), lying flat, 206 µm tall")
    rec = {"link": 1, "state": "loose", "apart": True, "pins": True, "moved_part": "1", "offset_mm": [0.3, 0.0],
           "pin_why": "the loop's hole is 86 µm across at its narrowest; a pin of one drop needs 90 µm",
           "turned": [{"part": 1, "pose": "turned 90° about the axis (−0.98, 0.20, 0.00)", "height_um": 140.0},
                      {"part": 2, "pose": "turned 90° about the axis (0.98, 0.18, 0.00)", "height_um": 206.0}],
           "text": text}
    lines = _design_link_lines([rec])
    assert lines[0].startswith("Link 1: part 1 and part 2 print turned")
    assert sum(text in ln for ln in lines) == 1, lines
    for words in ("0.3 mm toward +x", "(−0.98, 0.20, 0.00)", "(0.98, 0.18, 0.00)", "a slotted loop is not made"):
        assert any(words in ln for ln in lines)
    # a link whose record says no more than its line gets no second copy
    short = {"link": 2, "state": "pinned"}
    short["text"] = "Link 2: pin hinge — turns, lifts off upward"
    assert _design_link_lines([short]) == ["Link 2: pin hinge — turns, lifts off upward"]


# --------------------------------------------------------------------------- #
# row F: support under a part laid apart is named, with its volume
# --------------------------------------------------------------------------- #
def _two_bodies(n: int = 10, h: float = 0.002, floating_from: int = 6, dx: float = 0.0, support: bool = False):
    """SYNTHETIC stack: a 100 µm square post on every layer at x = 0, and a 60 µm square cup at x = 0.3 mm (+ dx) on
    layers `floating_from`..n−1 — on the layers under it too when `support`."""
    import shapely
    from ajslice.optimize.contracts import SectionStack
    secs = []
    for k in range(n):
        g = [shapely.box(-0.05, -0.05, 0.05, 0.05)]
        if k >= floating_from or support:
            g.append(shapely.box(0.27 + dx, -0.03, 0.33 + dx, 0.03))
        secs.append(shapely.union_all(g))
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * h for k in range(n)], layer_height_mm=h, name="A5_two")


def test_a_part_laid_apart_names_the_support_under_it():
    from ajslice.optimize.candidates import apart_support
    from ajslice.optimize.contracts import OpReport
    orig = _two_bodies()
    design = _two_bodies(dx=0.2, support=True)
    text = "link 1: separate parts, as in the original; part 2 prints 0.2 mm toward +x of its place"
    rep = OpReport(op="articulate_chevron", params={
        "links": [{"link": 1, "state": "separate", "apart": True, "moved_part": "2", "text": text}],
        "assembly": {"bodies": [{"ids": [0], "point": [0.0, 0.0, 3], "offset_mm": [0.0, 0.0]},
                                {"ids": [1], "point": [0.3, 0.0, 8], "offset_mm": [0.2, 0.0]}]}})
    apart_support([rep], orig, design)
    e = rep.params["links"][0]
    # 6 layers × 60 × 60 µm × 2 µm = 43,200 µm³ under it (ours, by construction)
    assert e["apart_support_um3"] == 43200 and e["apart_support_part"] == "2" and e["apart_support_from_layer"] == 0
    assert e["text"].startswith(text)
    assert e["text"].endswith("; part 2 stands on 43,200 µm³ of added support, from the plate up to its base (12 µm up "
                              "as modelled)")
    apart_support([rep], orig, design)                  # once only
    assert e["text"].count("added support") == 1
    # the console's lines carry it (row G: the record in full; the parts line names the volume)
    from ajslice.cli import _design_link_lines
    assert any("43,200 µm³ of added support" in ln for ln in _design_link_lines([e]))
    # laid apart with nothing under it: nothing said
    rep2 = OpReport(op="articulate_chevron", params={
        "links": [{"link": 1, "state": "separate", "apart": True, "moved_part": "2", "text": text}],
        "assembly": rep.params["assembly"]})
    apart_support([rep2], orig, _two_bodies(dx=0.2))
    assert "apart_support_um3" not in rep2.params["links"][0] and rep2.params["links"][0]["text"] == text


# --------------------------------------------------------------------------- #
# row E: a sealed cavity the slicer prints over is filled in the design STL; a wider one stays
# --------------------------------------------------------------------------- #
def _block_with_cavity(hole_um: float, n: int = 40, h: float = 0.002):
    """SYNTHETIC stack: a 200 µm square block, a square hole `hole_um` wide on layers 10–19 (sealed above and below)."""
    import shapely
    from ajslice.optimize.contracts import SectionStack
    outer = shapely.box(-0.1, -0.1, 0.1, 0.1)
    a = hole_um / 2000.0
    secs = [outer.difference(shapely.box(-a, -a, a, a)) if 10 <= k < 20 else outer for k in range(n)]
    return SectionStack(sections=secs, z_mm=[(k + 0.5) * h for k in range(n)], layer_height_mm=h, name="A5_cav")


@pytest.mark.parametrize("preset", PRESETS)
def test_a_cavity_the_slicer_prints_over_is_filled_in_the_stl(preset):
    from ajslice.optimize.stack import mesh_shells, stack_to_mesh, volume_mm3
    p = _prof(preset)
    mt = float(p.min_trace_um)
    h = float(p.layer_height_mm)
    st = _block_with_cavity(0.6 * mt, h=h)              # narrower than the min trace: printed over
    m = stack_to_mesh(st, profile=p)
    sh = mesh_shells(m)
    assert len(sh["shells"]) == 1 and len(sh["bodies"]) == 1, [x["volume"] for x in sh["shells"]]
    rep = m.metadata["mesh_report"]
    assert rep["subtrace_voids_filled"] == 1 and "the slicer prints over filled" in rep["basis"]
    full = 0.2 * 0.2 * st.n_layers * st.layer_height_mm
    hole = (0.6 * mt / 1000.0) ** 2 * 10 * st.layer_height_mm
    assert float(m.volume) == pytest.approx(full, rel=1e-6)                       # as the print: solid
    assert float(m.volume) - volume_mm3(st) == pytest.approx(hole, rel=1e-3)      # the change: the cavity, no more
    assert rep["subtrace_voids_mm3"] == pytest.approx(hole, rel=1e-3)
    # wider than the min trace: it prints hollow, and the STL keeps it
    st2 = _block_with_cavity(2.0 * mt, h=h)
    m2 = stack_to_mesh(st2, profile=p)
    sh2 = mesh_shells(m2)
    assert len(sh2["shells"]) == 2 and sh2["bodies"][0]["voids"] == 1
    assert float(m2.volume) == pytest.approx(volume_mm3(st2), rel=1e-6)
    assert "subtrace_voids_filled" not in m2.metadata["mesh_report"]
    # without a profile (the slice's own mesh): as before, the cavity kept
    assert len(mesh_shells(stack_to_mesh(st))["shells"]) == 2
    # Export's own check: the filled cavity reopens as the slicer prints the design (written), and only it is excused
    from ajslice.optimize import stack as S
    v = S.verified_mesh(st, p)
    assert v.metadata["mesh_report"]["verified"].startswith("reopened") and len(mesh_shells(v)["shells"]) == 1
    assert v.metadata["mesh_report"]["filled_voids"][0][:2] == [10, 19]
    recut = S.reopen_stack(v, p)
    assert S.recut_off_layers(st, recut, p) == list(range(10, 20))                 # not excused without the record
    assert S.recut_off_layers(st, recut, p, filled=v.metadata["mesh_report"]["filled_voids"]) == []


# --------------------------------------------------------------------------- #
# row R: the repair adds nothing wider than the part it holds
# --------------------------------------------------------------------------- #
def test_the_repair_on_the_original_tee_stays_inside_its_head():
    """1.7a (the manual's Fig. II-4): `repair_until_printable` on the original tee (SYNTH_v160_tee, ×1,
    preset 300) added material out to 54 µm at layer 33 under a 45 µm head — a 3.6 µm ring the cone left beside the
    stem, drawn one trace wide on its own outline.  Now: on every layer, nothing farther from the axis than the design
    reaches on that layer or any layer above it; and the FAIL layer is still held."""
    import math
    import shapely
    import trimesh
    from ajslice.optimize.repair import repair_until_printable
    from ajslice.optimize.stack import stack_from_mesh
    from ajslice.pipeline import slice_sections
    p = _prof("300")
    m = trimesh.load(ROOT / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl", force="mesh")
    st = stack_from_mesh(m, p, target_height_mm=float(m.extents[2]), max_width_mm=None, name="tee")

    def rmax(g):
        if g is None or g.is_empty:
            return 0.0
        return max(math.hypot(x, y) for x, y in shapely.get_coordinates(g))
    r0 = [rmax(s) for s in st.sections]
    res = slice_sections(st, p, name="tee")
    new, reps, res2 = repair_until_printable(st, p, res, intent="preserve")
    assert reps, "the tee needs its repair"
    pa = reps[0].params
    assert pa["fail_layers_before"] >= 1 and pa["fail_layers_after"] == 0, pa
    over = [(k, round(rmax(new.sections[k]) * 1000, 1)) for k in range(new.n_layers)
            if rmax(new.sections[k]) > max(r0[k:]) + 1e-4]
    assert not over, over                               # (1.7.0: layers 30–33, out to 54.3 µm)


# --------------------------------------------------------------------------- #
# row I: a Jointed design whose links held until its repair says so
# --------------------------------------------------------------------------- #
def test_the_hold_note_says_when_the_repair_broke_the_hold(monkeypatch):
    """Scorecard `tilt45` × 1.5 at preset 300 (A4's trace): the pin design out of its operator passes the hold gate
    (15 µm apart); the repair's support stands where part 1 goes once assembled (0 µm apart).  The note now says the
    repair did it, with the volume.  (The gate itself is stubbed here: the words, and when they are added.)"""
    from ajslice.optimize import hold
    from ajslice.optimize.candidates import repair_broke_hold
    from ajslice.optimize.contracts import OpReport
    art = OpReport(op="articulate_chevron", params={"links": [{"link": 1}]})
    rep = OpReport(op="repair", params={"fail_layers_before": 3}, added_mm3=2.5e-5)
    calls = []
    monkeypatch.setattr(hold, "hold_gate", lambda st, reps, prof, cancel=None: (calls.append(st), (None, {}))[1])
    txt = repair_broke_hold("pre", [art], [art, rep], None)
    assert calls == ["pre"]
    assert txt == (" — before its repair the links held as it says; the repair holds its 3 failing layers with 25,000 "
                   "µm³ of support that stands where the other part goes once assembled, and a repair never makes room "
                   "for it")
    # the links did not hold before the repair either: nothing added
    monkeypatch.setattr(hold, "hold_gate", lambda st, reps, prof, cancel=None: ("link 1: …", {}))
    assert repair_broke_hold("pre", [art], [art, rep], None) == ""
    # no repair ran: nothing added, the gate is not asked
    calls.clear()
    assert repair_broke_hold("pre", [art], [art], None) == "" and not calls
