"""Tartnik 1.7a A10 — multi-material after Mike's answers of 2026-11-23 01:26.

Mike 2026-11-23 01:26: inks "will be stacked on top layer by layer, or in seperate bodies side by side. There is no
method of doing simultaneous or alternating depositions"; the calibration mark "should only be printed once on the
first layer of the entire print body".  So: (1) by body, every ink prints in exactly one run; inks that pass through
each other are refused with the pair named; (2) by-body run files number their layers on the ink's grid from the plate
and the total counts each run file's own findings (FOLLOWUPS row X); (3) the calibration mark (Tartnik's 10 mm square,
`plan.cal_box_mm`; shape and place kept — Mike 2026-11-23 02:16: "calibration square is fine as well, so long as its one layer pass") is drawn by file 1 only, one entity never copied by the copy passes — bands, by layer range, by body — and later
files say XY is found on it.

Every shape is SYNTHETIC (fixtures/synthetic_mm/, or made here with a SYNTH_ name); the presets are the existing table
rows, used to check arithmetic, not as a printable set of inks.  Numbers are ours."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
import trimesh

from ajslice import multimat_bodies as MB
from ajslice.cli import main
from ajslice.lisp.bands import (CAL_BOX_PRINTS_LINE, MARK_FIND_XY, ONE_BAND_CAL_BOX_TAIL, emit_bands, make_bands)
from ajslice.lisp.emit import CAL_BOX_LINE, NO_CAL_BOX_LINE, count_entities, header_predicted_features, to_ascii
from ajslice.model import NOZZLE_PRESETS, Flag, Severity
if "300-NMC" not in NOZZLE_PRESETS:
    pytest.skip("300-NMC preset excluded from public starter presets", allow_module_level=True)

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_mm"
H_NMC = NOZZLE_PRESETS["300-NMC"]["layer_height_um"]


def _stl(key):
    return FIX / f"SYNTH_mm_{key}.stl"


def _drawn(text: str) -> int:
    """Entities read back from a .lsp that become PRG features (Arcs and polylines; one pass)."""
    c = count_entities(text)
    assert c["copies"] == 0
    return c["Arc"] + c["LWPOLYLINE"]


def _has_mark(text: str) -> bool:
    return "; calibration square" in text and '(command "._-layer" "_s" "CALIB_BOX" "")' in text


def _check_files_mark_once(paths, sheet: str):
    """File 1 draws the mark (+1 entity); every later file has none, says so in its header, and its predicted count
    is exactly the entities read back; the run sheet has the find-XY step before each later file."""
    first = Path(paths[0]).name
    for i, p in enumerate(paths):
        t = Path(p).read_text(encoding="ascii")
        n = header_predicted_features(t)
        if i == 0:
            assert _has_mark(t) and to_ascii(CAL_BOX_LINE) in t and _drawn(t) == n + 1
        else:
            assert not _has_mark(t) and to_ascii(NO_CAL_BOX_LINE) in t and _drawn(t) == n
            assert f"CALIBRATION MARK: not drawn in this file - it was printed once, by file 1 ({first})" in t
    steps = [ln for ln in sheet.splitlines() if MARK_FIND_XY in ln and ln[:1].isdigit()]
    assert len(steps) == len(paths) - 1 and all(f"(`{first}`)" in ln for ln in steps)


# --------------------------------------------------------------------------- (1) one run per ink, refusals
def test_hooks_through_each_other_are_refused_with_the_pair_named(tmp_path, monkeypatch, capsys):
    with pytest.raises(MB.BodyError) as e:
        MB.plan_by_body(_stl("hooks"), "1:300-LFP,2:300-NMC", name="T", workers=1, write_runs=False)
    assert "bodies 1 (300-LFP) and 2 (300-NMC) pass through each other" in str(e.value)
    monkeypatch.chdir(tmp_path)
    rc = main(["multi", str(_stl("hooks")), "--bodies", "1:300-LFP,2:300-NMC", "--out", "o", "--name", "Hk",
               "--workers", "1"])
    err = capsys.readouterr().err
    assert rc == 2 and not (tmp_path / "o").exists()
    assert "bodies 1 (300-LFP) and 2 (300-NMC) pass through each other" in err and "Refused" in err


def test_overlapping_bodies_of_two_inks_are_refused_with_the_pair_named():
    with pytest.raises(MB.BodyError, match=r"bodies 1 \(300-LFP\) and 2 \(300-NMC\) pass through each other: "
                                           r"they claim the same space"):
        MB.plan_by_body(_stl("gap"), "1:300-LFP,2:300-NMC", None, ["2:-250,0"], name="T", workers=1,
                        write_runs=False)


@pytest.mark.parametrize("key,bodies,inks", [("gap", "1:300-LFP,2:300-NMC", ["300-LFP", "300-NMC"]),
                                             ("gap", "1:300-NMC,2:300-LFP", ["300-NMC", "300-LFP"]),
                                             ("bar_posts", "1:300-LFP,2:300-NMC,3:300-LFP", ["300-NMC", "300-LFP"]),
                                             ("bar_posts", "1:300-LFP,2:300-LFP,3:300-NMC", ["300-LFP", "300-NMC"])])
def test_every_ink_prints_in_exactly_one_run(key, bodies, inks):
    o = MB.plan_by_body(_stl(key), bodies, name="T", workers=1, write_runs=False)
    assert [r.ink for r in o.runs] == inks                     # one run per ink, no ink twice
    for r in o.runs:                                           # every body of the ink, whole
        assert sorted(b for b, *_ in r.blocks) == [p.n for p in o.placed if p.profile_ref == r.ink]
        assert all(k0 == 0 and k1 == o.placed[b - 1].n_layers for b, k0, k1 in r.blocks)
    assert o.sched["runs"] == len(inks) and o.sched["ink_changes"] == len(inks) - 1


def test_side_by_side_bodies_write_one_file_per_ink(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc = main(["multi", str(_stl("gap")), "--bodies", "1:300-LFP,2:300-NMC", "--out", "o", "--name", "Gp",
               "--workers", "1"])
    assert rc == 0
    d = json.loads((tmp_path / "o" / "multimat_summary.json").read_text(encoding="utf-8"))
    assert [p for p in d["files"] if p.endswith(".lsp")] == ["Gp_R1.lsp", "Gp_R2.lsp"]
    assert [(r["ink"], [b["body"] for b in r["blocks"]]) for r in d["runs"]] == [("300-LFP", [1]), ("300-NMC", [2])]
    assert [r["first_layer_number"] for r in d["runs"]] == [0, 0]          # both on the plate


def _synth_three_stack(tmp_path) -> Path:
    # SYNTH (made here): three blocks stacked, 40 µm each, 160 / 120 / 80 µm wide (no shared vertex between them)
    parts = []
    for i in range(3):
        w = 0.16 - 0.04 * i
        b = trimesh.creation.box([w, w, 0.04])
        b.apply_translation([0, 0, 0.02 + 0.04 * i])
        parts.append(b)
    p = tmp_path / "SYNTH_mm_three.stl"
    trimesh.util.concatenate(parts).export(p)
    return p


def test_a_b_a_by_body_is_refused_but_by_layer_range_is_three_files(tmp_path, monkeypatch):
    p = _synth_three_stack(tmp_path)
    with pytest.raises(MB.BodyError) as e:
        MB.plan_by_body(p, "1:300-LFP,2:300-NMC,3:300-LFP", name="T", workers=1, write_runs=False)
    msg = str(e.value)
    assert "the inks 300-LFP, 300-NMC hold each other from below and above (bodies 1, 2, 3)" in msg
    assert "would have to print in two runs" in msg and "--segments" in msg
    # by layer range the same ink may come back: that is stacking, three files in order [ASSUMED: user/process "stacked on
    # top layer by layer"]
    monkeypatch.chdir(tmp_path)
    rc = main(["multi", str(p), "--segments", "300-LFP:20,300-NMC:12,300-LFP:top", "--out", "o", "--name", "Ab",
               "--workers", "1", "--cal-box"])
    assert rc in (0, 1)
    d = json.loads((tmp_path / "o" / "multimat_summary.json").read_text(encoding="utf-8"))
    assert [s["profile"] for s in d["segments"]] == ["300-LFP", "300-NMC", "300-LFP"]
    assert [s["calibration_mark"] for s in d["segments"]] == [True, False, False]


# --------------------------------------------------------------------------- (2) row X
def test_by_body_run_files_number_layers_on_the_ink_grid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["multi", str(_stl("stack")), "--bodies", "1:300-LFP,2:300-NMC", "--out", "o", "--name", "St",
                 "--workers", "1"]) == 0
    t1 = (tmp_path / "o" / "St_R1.lsp").read_text(encoding="ascii")
    t2 = (tmp_path / "o" / "St_R2.lsp").read_text(encoding="ascii")
    k1 = [int(k) for k in re.findall(r"^  ; k=(\d+)$", t1, re.M)]
    k2 = [int(k) for k in re.findall(r"^  ; k=(\d+)$", t2, re.M)]
    # run 2 starts at 39.49 µm = 11 layers of 3.59 µm (hand): layers 11–21; run 1 is 0–19
    assert k1 == list(range(20)) and k2 == list(range(11, 22))
    assert round(39.49 / H_NMC) == 11
    from ajslice.model import ProcessProfile
    rot = ProcessProfile.from_nozzle("300-NMC").arc_rotation_deg
    a50 = float(re.search(r'\(cons 0 "Arc"\).*?\(cons 50 ([-\d.]+)\)', t2).group(1))
    # the start angle of k = 11, as one plan from the plate would draw it (not k = 0's)
    assert math.isclose(math.cos(a50), math.cos(math.radians(11 * rot)), abs_tol=1e-4)
    assert math.isclose(math.sin(a50), math.sin(math.radians(11 * rot)), abs_tol=1e-4)
    assert (11 * rot) % 360 != 0
    d = json.loads((tmp_path / "o" / "multimat_summary.json").read_text(encoding="utf-8"))
    assert [r["first_layer_number"] for r in d["runs"]] == [0, 11]


def test_the_total_counts_each_run_files_own_findings():
    o = MB.plan_by_body(_stl("stack"), "1:300-LFP,2:300-NMC", name="T", workers=1)
    assert o.fails == 0
    rr = o.runs_res[1]
    # a finding of the run file alone (not a body's, not replaced by a joint check) now counts in the total
    f = Flag(Severity.FAIL, "CLEARANCE", "SYNTHETIC finding of the run file (test)", k=5, xy_mm=(0.0, 0.0))
    rr.plan.flags.append(f)
    try:
        assert o.fails == 1
        judged = MB.judged_findings(o.placed, o.joints, o.pairs, o.runs_res)
        assert judged["runs"][2] == [f]
        # the same finding as a body's own (same severity, code, height and place) is counted once
        B = o.placed[1]
        g = Flag(Severity.FAIL, "CLEARANCE", "SYNTHETIC body finding (test)", k=5 + (rr.k_first - B.k0),
                 xy_mm=(0.0, 0.0))
        B.result.plan.flags.append(g)
        try:
            assert o.fails == 1
        finally:
            B.result.plan.flags.remove(g)
        # a finding the joint check replaces (SUPPORT on the resting layer, inside the resting body) does not count
        rr.plan.flags.remove(f)
        s = Flag(Severity.FAIL, "SUPPORT", "SYNTHETIC unsupported (test)", k=0, xy_mm=(0.0, 0.0))
        rr.plan.flags.append(s)
        MB.replace_run_findings(o.runs_res, o.placed, o.joints)
        assert rr.replaced == [s] and o.fails == 0
        rr.plan.flags.remove(s)
    finally:
        if f in rr.plan.flags:
            rr.plan.flags.remove(f)


def test_one_ink_stack_run_findings_are_judged_by_the_joint(tmp_path, monkeypatch):
    # the whole model as one run: the mesh OVERHANG under the upper block is the run file's own finding (as `slice`
    # writes it, byte for byte); the joint check replaces it, so the total stays 0 (ours)
    o = MB.plan_by_body(_stl("stack"), None, "300-LFP", name="T", workers=1)
    (rr,) = o.runs_res
    assert any(f.severity == Severity.FAIL for f in rr.plan.flags)
    assert rr.replaced and all(f.code in MB.SUPERSEDED_CODES for f in rr.replaced) and o.fails == 0


# --------------------------------------------------------------------------- (3) the calibration mark once
def test_banded_build_holds_the_mark_in_file_1_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["slice", str(_stl("stack")), "--nozzle", "300-LFP", "--cal-box", "--bands", "3", "--name", "Bd",
          "--out", "o", "--workers", "1"])
    sheet = (tmp_path / "o" / "Bd_runsheet.md").read_text(encoding="utf-8")
    _check_files_mark_once([tmp_path / "o" / f"Bd_B{i}.lsp" for i in (1, 2, 3)], sheet)
    assert "--cal-box-kept" in sheet.split("### Band 2")[0] and "--cal-box-kept" not in sheet.split("### Band 2")[1]
    assert "drawn only in file 1 (process rule" in sheet


def test_bands_api_mark_once_and_one_band_keeps_the_16_sentence(tmp_path):
    from ajslice.generators import pillar_grid
    from ajslice.model import ProcessProfile
    plan = pillar_grid(ProcessProfile.from_nozzle(300), layers=20, cell_gap_mm=0.5, rows=1, col_angles_deg=[90],
                       name="CB")
    plan.cal_box_mm = 10.0
    be = emit_bands(plan, tmp_path / "b2", make_bands(plan, n_bands=2))
    _check_files_mark_once(be.paths, be.runsheet)
    assert plan.cal_box_mm == 10.0                              # the caller's plan is not changed
    one = emit_bands(plan, tmp_path / "b1", make_bands(plan, n_bands=1))
    assert (CAL_BOX_PRINTS_LINE + ONE_BAND_CAL_BOX_TAIL ==
            "the calibration box prints as one more feature and its text does not, so each band's .prg holds the "
            "predicted count + 1 (process rule).")
    assert CAL_BOX_PRINTS_LINE + ONE_BAND_CAL_BOX_TAIL in one.runsheet and MARK_FIND_XY not in one.runsheet
    # no mark at all: nothing to find XY on, nothing said
    plan.cal_box_mm = None
    none = emit_bands(plan, tmp_path / "b0", make_bands(plan, n_bands=2))
    assert MARK_FIND_XY not in none.runsheet and all("CALIBRATION MARK" not in r.text for r in none)


def test_two_ink_stack_by_layer_range_holds_the_mark_in_file_1_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["multi", str(_stl("stack")), "--segments", "300-LFP:20,300-NMC:top", "--cal-box", "--name", "Sg",
          "--out", "o", "--workers", "1"])
    sheet = (tmp_path / "o" / "Sg_multimat_runsheet.md").read_text(encoding="utf-8")
    _check_files_mark_once([tmp_path / "o" / "Sg_S1.lsp", tmp_path / "o" / "Sg_S2.lsp"], sheet)
    assert "2) confirm feature count = predicted 11 (ours)\n" in sheet       # file 2: no "+ 1 calibration box"


def test_two_ink_stack_by_body_holds_the_mark_in_file_1_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["multi", str(_stl("stack")), "--bodies", "1:300-LFP,2:300-NMC", "--cal-box", "--name", "Bo",
                 "--out", "o", "--workers", "1"]) == 0
    sheet = (tmp_path / "o" / "Bo_multimat_runsheet.md").read_text(encoding="utf-8")
    _check_files_mark_once([tmp_path / "o" / "Bo_R1.lsp", tmp_path / "o" / "Bo_R2.lsp"], sheet)
    d = json.loads((tmp_path / "o" / "multimat_summary.json").read_text(encoding="utf-8"))
    assert [r["calibration_mark"] for r in d["runs"]] == [True, False]


def test_one_segment_keeps_the_mark_and_the_slice_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["slice", str(_stl("stack")), "--nozzle", "300-LFP", "--cal-box", "--name", "X_S1", "--out", "s",
          "--workers", "1"])
    main(["multi", str(_stl("stack")), "--segments", "300-LFP:top", "--cal-box", "--name", "X", "--out", "m",
          "--workers", "1"])
    a = (tmp_path / "s" / "X_S1.lsp").read_bytes()
    assert a == (tmp_path / "m" / "X_S1.lsp").read_bytes() and _has_mark(a.decode("ascii"))
    sheet = (tmp_path / "m" / "X_multimat_runsheet.md").read_text(encoding="utf-8")
    assert MARK_FIND_XY not in sheet and "+ 1 calibration box" in sheet
    d = json.loads((tmp_path / "m" / "multimat_summary.json").read_text(encoding="utf-8"))
    assert "calibration_mark" not in d["segments"][0]


# --------------------------------------------------------------------------- one calibration square, one pass
# process rule: "calibration square is fine as well, so long as its one layer pass" — the mark stays the 10 mm
# square about the origin, drawn by the first file of a print only, and is ONE entity printed once: the writer's copy
# passes (`(repeat …) ._copy` of an ssget by the geometry layers) never select the CALIB_BOX layer.
_SET = re.compile(r'\(command "\._-layer" "_s" "([^"]+)" ""\)')


def _squares(text: str) -> int:
    """Calibration-square entities in a written .lsp: polylines made while CALIB_BOX is the current layer, and copies
    of that layer (none allowed)."""
    n, cur = 0, None
    for ln in text.splitlines():
        m = _SET.search(ln)
        if m:
            cur = m.group(1)
        elif cur == "CALIB_BOX" and '(cons 0 "LWPOLYLINE")' in ln:
            n += 1
    assert '(cons 8 "CALIB_BOX")' not in text            # the copy passes never select the square
    return n


def _print_squares(paths) -> int:
    return sum(_squares(Path(p).read_text(encoding="ascii")) for p in paths)


@pytest.mark.parametrize("passes", [1, 3])
def test_one_calibration_square_per_print_bands_and_plain(passes, tmp_path):
    from ajslice.generators import pillar_grid
    from ajslice.lisp.emit import emit_lisp
    from ajslice.model import ProcessProfile
    plan = pillar_grid(ProcessProfile.from_nozzle(300), layers=20, cell_gap_mm=0.5, rows=2, col_angles_deg=[90, 80],
                       name="SQ")
    plan.cal_box_mm = 10.0
    plan.passes = passes
    one = emit_lisp(plan, tmp_path / "plain")
    assert _print_squares([one.path]) == 1
    assert ("(repeat " in one.text) == (passes > 1)
    for n in (1, 3):
        be = emit_bands(plan, tmp_path / f"b{n}", make_bands(plan, n_bands=n))
        assert _print_squares(be.paths) == 1 and _squares(be[0].text) == 1


@pytest.mark.parametrize("passes", [1, 2])
def test_one_calibration_square_per_print_multi_material(passes, tmp_path):
    from ajslice import multimat as MM
    st = dict(passes=passes, cal_box_mm=10.0)
    # by layer range
    segs, notes = MM.plan_segments(MM.parse_segments("300-LFP:20,300-NMC:top"), 80.0)
    res = MM.slice_segments(_stl("stack"), segs, name="Sq", settings=st, workers=1)
    files = MM.write_outputs(tmp_path / "s", "Sq", "SYNTH_mm_stack.stl", res, MM.check_interfaces(res), notes, 80.0)
    lsp = [p for p in files if p.suffix == ".lsp"]
    assert len(lsp) == 2 and _print_squares(lsp) == 1 and _squares(lsp[0].read_text(encoding="ascii")) == 1
    assert all(r.plan.passes == passes for r in res)
    # by body
    o = MB.plan_by_body(_stl("stack"), "1:300-LFP,2:300-NMC", name="Sq", settings=st, workers=1)
    lsp = [p for p in o.write(tmp_path / "b") if p.suffix == ".lsp"]
    assert len(lsp) == 2 and _print_squares(lsp) == 1 and _squares(lsp[0].read_text(encoding="ascii")) == 1
