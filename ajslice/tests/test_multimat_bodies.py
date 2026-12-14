"""AJ-MM2 (method 1): the distinct bodies of one STL, each with its own ink and place, and the order of
the ink runs.

Every shape is SYNTHETIC (fixtures/synthetic_mm/, made by its generator); the presets are the existing table rows,
used to check the arithmetic, not as a printable set of inks.  Numbers are ours (hand-computed below)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from ajslice import multimat_bodies as MB
from ajslice.cli import main
from ajslice.model import NOZZLE_PRESETS, Severity
if "300-NMC" not in NOZZLE_PRESETS:
    pytest.skip("300-NMC preset excluded from public starter presets", allow_module_level=True)

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic_mm"
H_LFP, H_NMC = NOZZLE_PRESETS["300-LFP"]["layer_height_um"], NOZZLE_PRESETS["300-NMC"]["layer_height_um"]


def _stl(key):
    return FIX / f"SYNTH_mm_{key}.stl"


def _plan(key, bodies=None, default=None, moves=(), write_runs=True):
    return MB.plan_by_body(_stl(key), bodies, default, moves, name="T", workers=1, write_runs=write_runs)


def _checked(key, bodies, moves=()):
    """The steps of `plan_by_body` up to the joints and pairs, without the schedule (2026-11-23: a layout that is
    refused is still judged, so its findings can be asserted)."""
    prepared, bodies_ = MB.load_bodies(_stl(key))
    placed, _notes = MB.place(bodies_, MB.assign_profiles(bodies_, MB.parse_body_map(bodies), None),
                              MB.parse_moves(moves))
    MB.slice_bodies(placed, name="T", source=_stl(key).name, workers=1)
    rests = MB.find_rests(placed)
    return placed, rests, MB.check_joints(placed, rests), MB.check_pairs(placed)


# --------------------------------------------------------------------------- bodies
def test_fixtures_are_synthetic():
    man = json.loads((FIX / "MANIFEST.json").read_text(encoding="utf-8"))
    assert man["is_synthetic"] is True
    for name in man["files"]:
        assert name.startswith("SYNTH_mm_")
        if name.endswith(".stl"):
            assert (FIX / name).read_bytes()[:21] == b"SYNTHETIC TEST FIXTUR"


@pytest.mark.parametrize("key,n", [("gap", 2), ("stack", 2), ("bar_posts", 3), ("hooks", 2)])
def test_numbering_is_stable_under_a_shuffle_of_the_triangles(key, n, tmp_path):
    m = trimesh.load(_stl(key))
    ref = [b.as_dict() for b in MB.split_bodies(MB.MM.prepared_model(m)[0])]
    assert len(ref) == n
    rng = np.random.default_rng(7)
    for i in range(3):
        f = m.faces[rng.permutation(len(m.faces))]
        f = np.where(rng.random(len(f))[:, None] < 0.5, f, np.roll(f, 1, axis=1))     # rotate some triangles too
        p = tmp_path / f"shuf{i}.stl"
        trimesh.Trimesh(m.vertices, f, process=False).export(p)
        got = [b.as_dict() for b in MB.split_bodies(MB.MM.prepared_model(trimesh.load(p))[0])]
        keys = ("number", "size_um", "z_um", "x_um", "y_um", "centre_um", "closed")
        assert [{k: d[k] for k in keys} for d in got] == [{k: d[k] for k in keys} for d in ref]
    # the order is z, then y, then x of the centre: in the stack the lower (wider) block is body 1
    if key == "stack":
        assert ref[0]["size_um"][0] == pytest.approx(200.0) and ref[1]["z_um"][0] == pytest.approx(40.0)


def test_a_cavity_stays_with_its_body():
    outer = trimesh.creation.box([0.2, 0.2, 0.1])
    inner = trimesh.creation.box([0.1, 0.1, 0.05])
    inner.invert()
    m = trimesh.util.concatenate([outer, inner])
    m.apply_translation([0, 0, 0.05])
    bodies = MB.split_bodies(m)
    assert len(bodies) == 1 and bodies[0].shells == 2
    assert bodies[0].volume_um3 == pytest.approx(200 * 200 * 100 - 100 * 100 * 50, rel=1e-6)


def test_list_bodies_writes_table_and_picture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["multi", str(_stl("bar_posts")), "--list-bodies", "--out", "L", "--name", "BP"]) == 0
    md = (tmp_path / "L" / "BP_bodies.md").read_text(encoding="utf-8")
    rows = [ln for ln in md.splitlines() if ln.startswith("| ") and ln[2].isdigit()]
    assert [r.split("|")[1].strip() for r in rows] == ["1", "2", "3"]
    assert "0–60" in rows[0] and "60–80" in rows[2] and "100 × 60 × 60" in rows[0]
    assert (tmp_path / "L" / "BP_bodies.png").stat().st_size > 1000
    js = json.loads((tmp_path / "L" / "BP_bodies.json").read_text(encoding="utf-8"))
    assert js["bodies"][2]["volume_um3"] == pytest.approx(200 * 40 * 20, rel=1e-6)


# --------------------------------------------------------------------------- inks and moves
def test_parse_and_refusals():
    assert MB.parse_body_map("1:300-LFP, 2:C:\\inks\\fit.json#A") == {1: "300-LFP", 2: "C:\\inks\\fit.json#A"}
    assert MB.parse_moves(["2:150,0", "1:-5.5,2,0;3:0,0,-40"]) == {2: (150.0, 0.0, 0.0), 1: (-5.5, 2.0, 0.0),
                                                                   3: (0.0, 0.0, -40.0)}
    for bad in ("1", "x:300", "0:300", "1:300,1:300-LFP"):
        with pytest.raises(MB.BodyError):
            MB.parse_body_map(bad)
    for bad in (["2:1"], ["2:a,b"], ["2:1,1", "2:3,3"]):
        with pytest.raises(MB.BodyError):
            MB.parse_moves(bad)
    with pytest.raises(MB.BodyError, match="no ink for body 3"):
        _plan("bar_posts", "1:300-LFP,2:300-LFP", write_runs=False)
    with pytest.raises(MB.BodyError, match="names body 4"):
        _plan("bar_posts", "4:300-LFP", "300-LFP", write_runs=False)
    with pytest.raises(MB.BodyError, match="does not exist"):
        _plan("gap", None, "300-LFP", ["3:10,0"], write_runs=False)
    # dz only to set a body down on the plate: the stack's upper block (bottom 40 µm) down by 20 is refused
    with pytest.raises(MB.BodyError, match="dz is only for setting a body down"):
        _plan("stack", None, "300-LFP", ["2:300,0,-20"], write_runs=False)
    # moved off its support and left in the air: refused (nothing under its first layer)
    with pytest.raises(MB.BodyError, match="hang in the air"):
        _plan("stack", None, "300-LFP", ["2:300,0"], write_runs=False)
    # moved off and set down on the plate: fine; it now starts at layer 0
    o = _plan("stack", None, "300-LFP", ["2:300,0,-40"], write_runs=False)
    assert o.placed[1].k0 == 0 and o.rests == []


def test_cli_refuses_unnamed_bodies_and_mixed_methods(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["multi", str(_stl("gap")), "--bodies", "1:300-LFP", "--out", "r"]) == 2
    assert main(["multi", str(_stl("gap")), "--bodies", "1:300-LFP", "--segments", "300-LFP:top", "--out", "r"]) == 2
    assert not (tmp_path / "r").exists()


def test_clearance_between_inks():
    # 200 µm apart: farther than the larger clearance (300-LFP / 300-NMC at the bodies' own layer counts, ~97 µm):
    # the pair is not even compared; no finding
    o = _plan("gap", "1:300-LFP,2:300-NMC")
    assert o.pairs == [] and o.fails == 0
    # body 2 moved 180 µm closer: 20 µm apart, not touching = FAIL
    o = _plan("gap", "1:300-LFP,2:300-NMC", moves=["2:-180,0"], write_runs=False)
    pr = o.pairs[0]
    cl = max(MB.MM.resolve_profile("300-LFP")[0].clearance_at_um(20), MB.MM.resolve_profile("300-NMC")[0]
             .clearance_at_um(11))
    assert pr.clearance_um == pytest.approx(cl)
    assert pr.min_gap_um == pytest.approx(20.0, abs=1e-3)
    assert [f.code for f in pr.findings] == ["BODY_GAP"] and pr.findings[0].severity == Severity.FAIL
    # moved 200 µm: they touch — a bonded side contact, no FAIL; 250 µm: they overlap — FAIL
    o = _plan("gap", "1:300-LFP,2:300-NMC", moves=["2:-200,0"], write_runs=False)
    pr = o.pairs[0]
    assert pr.findings == [] and pr.contact_z_um is not None
    # contact area on body 1's layers: 100 µm of outline × 20 layers × 2 µm = 4000 µm² (hand)
    assert pr.contact_area_um2 == pytest.approx(100 * 20 * H_LFP, rel=1e-3)
    # 2026-11-23 (inks do not pass through each other; A10): the overlap is still found
    # (BODY_OVERLAP) and the layout is now REFUSED with the pair named, where it used to be written with a FAIL
    _pl, _r, _j, pairs = _checked("gap", "1:300-LFP,2:300-NMC", moves=["2:-250,0"])
    assert [f.code for f in pairs[0].findings] == ["BODY_OVERLAP"]
    with pytest.raises(MB.BodyError, match=r"bodies 1 \(300-LFP\) and 2 \(300-NMC\) pass through each other"):
        _plan("gap", "1:300-LFP,2:300-NMC", moves=["2:-250,0"], write_runs=False)


# --------------------------------------------------------------------------- resting, interface, schedule
def test_stack_resting_dependency_and_interface():
    o = _plan("stack", "1:300-LFP,2:300-NMC")
    lo, up = o.placed
    # the upper block's bottom 40 µm = 11.14 NMC layers → layer 11 = 39.49 µm (−0.51 µm, reported)
    assert up.k0 == 11 and up.rounding_um == pytest.approx(11 * H_NMC - 40.0, abs=1e-5)   # float32 mesh
    assert any("starts at layer 11" in n for n in o.notes)
    assert lo.n_layers == 20 and up.n_layers == 11
    (r,) = o.rests
    # layer 0 of body 2 rests on body 1's layer 19 (38–40 µm), which reaches 0.51 µm above its bottom
    assert (r.upper, r.k, r.lower, r.j) == (2, 0, 1, 19) and r.z_gap_um == pytest.approx(-0.51, abs=1e-6)
    (j,) = o.joints
    assert j.worst == "ok" and j.unsupported_area_um2 <= 1.0 and not j.same_ink
    assert j.allowed_step_um == pytest.approx(H_NMC / math.tan(math.radians(69.1)), rel=1e-3)
    assert o.sched["dependencies"] == [{"body": 2, "k": 0, "after": [{"body": 1, "j": 19}]}]
    assert [(r.ink, r.blocks) for r in o.runs] == [("300-LFP", [(1, 0, 20)]), ("300-NMC", [(2, 0, 11)])]
    assert o.runs[1].z_lo_um == pytest.approx(39.49) and o.runs[1].printed_before_um == pytest.approx(40.0)
    assert o.fails == 0


def test_stack_upper_wider_fails_at_the_interface(tmp_path):
    # SYNTH (made here): a 200 µm block on a 100 µm block — the upper ink's first layer juts 50 µm: FAIL
    a = trimesh.creation.box([0.1, 0.1, 0.04]); a.apply_translation([0, 0, 0.02])
    b = trimesh.creation.box([0.2, 0.2, 0.04]); b.apply_translation([0, 0, 0.06])
    p = tmp_path / "SYNTH_mm_tee.stl"
    trimesh.util.concatenate([a, b]).export(p)
    o = MB.plan_by_body(p, "1:300-LFP,2:300-NMC", name="T", workers=1, write_runs=False)
    (j,) = o.joints
    assert j.worst == "fail" and all(f.code == "INTERFACE" for f in j.findings)
    # nothing under: the upper layer (200 × 200) less the lower block's printed footprint (its outline plus the
    # printed width of its edge beads — wider than the 100 × 100 outline), hand route from the footprint
    under = o.placed[0].footprint(o.placed[0].n_layers - 1).area * 1e6
    assert 100 * 100 <= under < 120 * 120
    assert j.unsupported_area_um2 == pytest.approx(200 * 200 - under, rel=0.01)
    assert o.fails >= 1


def test_bar_on_two_posts_schedule():
    o = _plan("bar_posts", "1:300-LFP,2:300-LFP,3:300-NMC")
    bar = o.placed[2]
    # 60 µm = 16.71 NMC layers → layer 17 = 61.03 µm (+1.03 µm)
    assert bar.k0 == 17 and bar.rounding_um == pytest.approx(17 * H_NMC - 60.0, abs=1e-5)   # float32 mesh
    assert sorted((r.lower, r.j) for r in o.rests if r.upper == 3) == [(1, 29), (2, 29)]
    assert [(r.ink, r.blocks) for r in o.runs] == [("300-LFP", [(1, 0, 30), (2, 0, 30)]), ("300-NMC", [(3, 0, 5)])]
    assert o.sched["runs"] == o.sched["lower_bound_runs"] == 2 and not o.sched["above_lower_bound"]
    assert o.joints[0].worst == "ok" and o.fails == 0 and all(not rr.lost for rr in o.runs_res)
    # one ink for every body: one run
    o = _plan("bar_posts", None, "300-LFP", write_runs=False)
    assert len(o.runs) == 1 and o.runs[0].blocks == [(1, 0, 30), (2, 0, 30), (3, 0, 10)]


def test_interlocking_hooks_are_refused_with_the_pair_named():
    # 2026-11-23 — was test_interlocking_hooks_force_the_inks_to_alternate (three runs NMC, LFP, NMC). Changed on
    # the inks are never deposited at once or alternately — every ink prints
    # in one run, so the hooks (each body holds the other from below and above) are REFUSED, the pair and the two
    # resting layers named, nothing written. The rests, the joint checks and the side contact are still found.
    placed, rests, joints, pairs = _checked("hooks", "1:300-LFP,2:300-NMC")
    # body 1 (the L) layer 40 (80 µm) rests on body 2's foot (layer 21, top 78.98 µm); body 2's top arm (layer 33,
    # 118.47 µm) rests on body 1's arm (layer 59, 118–120 µm)
    assert sorted((r.upper, r.k, r.lower, r.j) for r in rests) == [(1, 40, 2, 21), (2, 33, 1, 59)]
    # the bodies' own SUPPORT findings on the resting layers are replaced by the joint checks, which pass
    assert all(j.worst == "ok" and j.superseded for j in joints)
    pr = pairs[0]
    assert pr.contact_z_um is not None and pr.findings == []
    with pytest.raises(MB.BodyError) as e:
        _plan("hooks", "1:300-LFP,2:300-NMC", write_runs=False)
    msg = str(e.value)
    assert "bodies 1 (300-LFP) and 2 (300-NMC) pass through each other" in msg
    assert "body 2 (300-NMC) layer 33" in msg and "rests on body 1 (300-LFP) layer 59" in msg
    assert "body 1 (300-LFP) layer 40" in msg and "rests on body 2 (300-NMC) layer 21" in msg
    # 2026-12-13 (1.9): the refusal names no person and no date (the attribution after "never alternating" is gone)
    assert "two runs" in msg and "never alternating. Refused" in msg
    # one ink for both: one run, nothing refused
    o = _plan("hooks", None, "300-LFP", write_runs=False)
    assert [(r.ink, r.blocks) for r in o.runs] == [("300-LFP", [(1, 0, 60), (2, 0, o.placed[1].n_layers)])]


# --------------------------------------------------------------------------- files
@pytest.mark.parametrize("key", ["gap", "stack"])
def test_one_ink_no_move_equals_slice_byte_for_byte(key, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stl = str(_stl(key))
    rs = main(["slice", stl, "--nozzle", "300-LFP", "--out", "s", "--name", "X_R1", "--workers", "1"])
    rm = main(["multi", stl, "--default", "300-LFP", "--out", "m", "--name", "X", "--workers", "1"])
    # exit codes: `slice` FAILs the stack (the mesh OVERHANG rule sees the upper block's underside, not the block under
    # it); by body that finding is replaced by the joint check, which passes — the files are the same
    assert (rs, rm) == ((0, 0) if key == "gap" else (1, 0))
    assert (tmp_path / "s" / "X_R1.lsp").read_bytes() == (tmp_path / "m" / "X_R1.lsp").read_bytes()


def test_run_sheet_and_summary(tmp_path, monkeypatch):
    # 2026-11-23 (no alternating depositions; A10): the hooks are refused now (exit 2, nothing
    # written), so the run sheet and summary are checked on the two-ink stack (raise, tallest printed before) and the
    # side contact's note on the touching pair (gap, body 2 moved 200 µm); every assertion kept where it still applies
    monkeypatch.chdir(tmp_path)
    rc = main(["multi", str(_stl("hooks")), "--bodies", "1:300-LFP,2:300-NMC", "--out", "h", "--name", "Hk",
               "--workers", "1"])
    assert rc == 2 and not (tmp_path / "h").exists()
    rc = main(["multi", str(_stl("gap")), "--bodies", "1:300-LFP,2:300-NMC", "--move", "2:-200,0", "--out", "g",
               "--name", "Gp", "--workers", "1"])
    assert rc == 0
    d = json.loads((tmp_path / "g" / "multimat_summary.json").read_text(encoding="utf-8"))
    assert d["pairs"][0]["side_contact"]["note"].startswith("whether the two inks bond")
    assert [r["ink"] for r in d["runs"]] == ["300-LFP", "300-NMC"]           # side by side: one file per ink
    rc = main(["multi", str(_stl("stack")), "--bodies", "1:300-LFP,2:300-NMC", "--out", "o", "--name", "Hk",
               "--workers", "1", "--demo-note", "SYNTHETIC shapes; demonstration presets"])
    assert rc == 0
    o = tmp_path / "o"
    d = json.loads((o / "multimat_summary.json").read_text(encoding="utf-8"))
    assert d["files"] == ["Hk_R1.lsp", "Hk_R2.lsp", "Hk_multimat_runsheet.md", "multimat_summary.json"]
    assert [r["ink"] for r in d["runs"]] == ["300-LFP", "300-NMC"]
    assert d["runs"][1]["blocks"] == [{"body": 2, "layers": [0, 11], "n_layers": 11}]
    assert d["runs"][1]["z_raise_um"] == pytest.approx(39.49) and d["schedule"]["ink_changes"] == 1
    sheet = (o / "Hk_multimat_runsheet.md").read_text(encoding="utf-8")
    rows = [ln for ln in sheet.splitlines() if ln[:4] in ("| 1 ", "| 2 ", "| 3 ") and ".lsp" in ln]
    assert [r.split("|")[2].strip() for r in rows] == ["Hk_R1.lsp", "Hk_R2.lsp"]
    assert "body 2: 1–11" in rows[1] and "+39.49" in rows[1]
    # AJ-F1 2026-11-21 (the answers of 2026-11-21 14:34): no standoff [MISSING], the tallest printed before kept as
    # information, the ink change a plain caution, the Z raise absolute
    assert "[MISSING: Mike" not in sheet and "(the plate) [VERIFY]" not in sheet and "standoff" not in sheet
    assert "standoff" not in json.dumps(d)
    assert "it is information only" in sheet and "tallest_printed_before_um" in d["runs"][1]
    assert d["runs"][1]["tallest_printed_before_um"] == pytest.approx(40.0)
    assert "find the origin again; the software does not check registration between files" in sheet
    assert "RAISE Z is absolute from the plate" in sheet
    assert "SYNTHETIC shapes; demonstration presets" in sheet
    assert "run 2 of 2" in (o / "Hk_R2.lsp").read_text(encoding="ascii")
    assert "timings" not in json.dumps(d)


def test_thresholds_registered():
    from ajslice import assumptions as A
    for nm in ("CONTACT_TOL_UM", "ORDER_ROUND_UM"):
        a = A.find(nm, "ajslice.multimat_bodies")
        assert a is not None and a.value() == getattr(MB, nm)
    assert "ajslice.multimat_bodies" in A._SELF_REGISTERING
