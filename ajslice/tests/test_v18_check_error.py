"""v1.8 (E5, 2026-12-02): a check that raises never lets a model pass silently.

Found by E4: a SUPPORT check that raised was reduced to a note, the layers kept no SUPPORT verdict, and the v1.6 mug at
400 µm, preset 300-LFP, went from 49 FAIL layers to 20 with no error shown.  Now every check stage that can lose a
verdict leaves a FAIL flag of code CHECK_ERROR when it raises: on the model (every layer of the status FAILs: none was
checked) and, for the support check, on the layer it raised on; the slice still returns its plan, the command line's
verdict and exit code are those of a FAIL, and the optimizer never offers such a design as printable (it is skipped as
a defect, listed like a failed route).  The user's stop is never turned into that flag.

Each place is made to raise here with a monkeypatched function (RuntimeError), at preset 300 and 300-LFP, on the
synthetic tee (SYNTH_v160_tee, 110 µm).  Geometry: fixtures only (SYNTHETIC)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from ajslice import pipeline as PL
from ajslice.baseline import _profile
from ajslice.model import Severity
from ajslice.progress import CancelToken, Cancelled, StopNow

REPO = Path(__file__).resolve().parents[2]
TEE = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl"
MUG = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_mug.stl"
H_MM = 0.11
PRESETS = ("300", "300-LFP")
WORDS = ("could not be completed", "a defect of the program, not a finding about the model",
         "must not be treated as printable")


def _boom(*a, **k):
    raise RuntimeError("a test error")


def _slice(preset, path=TEE, h=H_MM, **kw):
    return PL.slice_stl(str(path), _profile(preset), workers=1, target_height_mm=h, **kw)


def _assert_check_error(res, check: str, said: str = "RuntimeError: a test error"):
    errs = PL.check_errors(res)
    assert errs, "no CHECK_ERROR flag"
    model = [f for f in errs if f.k is None]
    assert len(model) == 1 and model[0].severity == Severity.FAIL
    msg = model[0].message
    assert msg.startswith(f"the {check} could not be completed") and said in msg, msg
    for w in WORDS:
        assert w in msg, (w, msg)
    counts = res.layer_status_counts()                 # no layer was checked: every layer FAILs
    assert counts["fail"] == len(res.plan.layers) > 0 and counts["ok"] == counts["warn"] == 0, counts
    assert all("CHECK_ERROR" in s.codes for s in res.layer_status())
    assert res.plan.layers                              # the plan is still returned: nothing hidden
    return errs


@pytest.mark.parametrize("preset", PRESETS)
def test_support_check_that_raises_is_a_fail(preset, monkeypatch):
    import ajslice.slicer.support as SUP
    monkeypatch.setattr(SUP, "check_support", _boom)
    res = _slice(preset)
    _assert_check_error(res, "support check")
    assert any("SUPPORT check failed" in n for n in res.notes)    # the note stays as before


@pytest.mark.parametrize("preset", PRESETS)
def test_support_layer_that_raises_names_its_layer(preset, monkeypatch):
    import ajslice.slicer.support as SUP
    real = SUP._support_layer
    seen = []

    def one(k, *a, **kw):
        seen.append(k)
        if len(seen) == 3:
            raise RuntimeError("a test error")
        return real(k, *a, **kw)
    monkeypatch.setattr(SUP, "_support_layer", one)
    res = _slice(preset)
    errs = _assert_check_error(res, "support check")
    on_layer = [f for f in errs if f.k is not None]
    assert [f.k for f in on_layer] == [seen[2]]
    assert f"on layer {seen[2]}" in on_layer[0].message


@pytest.mark.parametrize("preset", PRESETS)
def test_the_original_case_a_distance_without_nearest(preset, monkeypatch):
    """E4's reproduction: `_dist_to` wrapped so a point inside the base measures 0, without `.nearest` — at 300-LFP the
    mug's support check raised AttributeError and 29 layers lost their SUPPORT FAIL silently."""
    import shapely
    import ajslice.slicer.support as SUP
    orig = SUP._dist_to

    def patched(B, *a, **kw):
        d = orig(B, *a, **kw)

        def dist(xy, index=None):
            xy = np.asarray(xy, dtype=float).reshape(-1, 2)
            out = np.array(d(xy, index) if index is not None else d(xy), dtype=float)
            out[shapely.contains_xy(B, xy[:, 0], xy[:, 1])] = 0.0
            return out
        dist.segments = d.segments                     # (no `.nearest`: the defect)
        return dist
    monkeypatch.setattr(SUP, "_dist_to", patched)
    res = _slice(preset, MUG, 0.4)
    if preset == "300-LFP":                            # where the base lost 29 layers' SUPPORT flags
        errs = _assert_check_error(res, "support check", "AttributeError")
        assert "nearest" in errs[0].message
        assert [f.k for f in errs if f.k is not None]      # and the layer it raised on
    else:                                              # at 300 the attribute is never asked for: the check runs
        assert not PL.check_errors(res)


@pytest.mark.parametrize("preset", PRESETS)
def test_gap_and_thin_wall_clearance_checks_that_raise(preset, monkeypatch):
    import ajslice.slicer.widen as WD
    monkeypatch.setattr(WD, "check_gaps", _boom)
    _assert_check_error(_slice(preset), "gap check of the widened features")
    monkeypatch.undo()
    monkeypatch.setattr(WD, "thin_wall_clearance_flags", _boom)
    _assert_check_error(_slice(preset), "clearance check of the thin-wall traces")


@pytest.mark.parametrize("preset", PRESETS)
def test_deposit_check_that_raises(preset, monkeypatch):
    import ajslice.slicer.deposit_support as DS
    monkeypatch.setattr(DS, "check_deposit_support", _boom)
    _assert_check_error(_slice(preset, deposit_support=True), "deposit check")


@pytest.mark.parametrize("preset", PRESETS)
def test_mesh_overhang_check_that_raises(preset, monkeypatch):
    import ajslice.slicer.overhang as OH
    monkeypatch.setattr(OH, "mesh_overhang", _boom)
    _assert_check_error(_slice(preset), "mesh overhang check")


@pytest.mark.parametrize("preset", PRESETS)
def test_zero_height_mesh_overhang_check_that_raises(preset, monkeypatch):
    import ajslice.slicer.overhang as OH
    monkeypatch.setattr(OH, "mesh_overhang", _boom)
    sheet = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], faces=[[0, 1, 2], [0, 2, 3]])
    res = PL.slice_mesh_obj(sheet, _profile(preset), name="SYNTH_sheet")
    errs = PL.check_errors(res)
    assert len(errs) == 1 and errs[0].severity == Severity.FAIL and errs[0].message.startswith(
        "the mesh overhang check could not be completed")
    assert any(f.severity == Severity.FAIL for f in res.plan.flags)


@pytest.mark.parametrize("preset", PRESETS)
def test_multimaterial_piece_overhang_that_raises(preset, monkeypatch):
    import ajslice.slicer.overhang as OH
    from ajslice.io.stl import load_mesh
    from ajslice.multimat import _piece_overhang
    res = _slice(preset)
    assert not PL.check_errors(res)
    monkeypatch.setattr(OH, "mesh_overhang", _boom)
    _piece_overhang(res, load_mesh(TEE), 0.0)
    _assert_check_error(res, "mesh overhang check")


@pytest.mark.parametrize("preset", PRESETS)
def test_command_line_verdict_and_exit_code(preset, monkeypatch, tmp_path, capsys):
    import ajslice.slicer.support as SUP
    from ajslice.cli import main
    argv = ["slice", str(TEE), "--height", "110"] + (["--nozzle", "300", "--crit", "40", "--layer", "2", "--droplet",
                                                     "30"] if preset == "300" else ["--nozzle", preset])
    rc0 = main(argv + ["--out", str(tmp_path / "a")])
    line0 = capsys.readouterr().out.strip().splitlines()[-1]
    monkeypatch.setattr(SUP, "check_support", _boom)
    rc = main(argv + ["--out", str(tmp_path / "b")])
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert rc == 1, (rc0, rc)                          # a FAIL's exit code, whatever the model did before
    assert int(line.split("| FAIL ")[1].split()[0]) >= 1, line
    assert "| FAIL " in line0


@pytest.mark.parametrize("preset", PRESETS)
def test_the_users_stop_inside_the_check_is_still_a_stop(preset, monkeypatch):
    import ajslice.slicer.support as SUP
    tok = CancelToken()

    def stop(plan, **kw):
        tok.cancel()
        raise Cancelled("slicing cancelled by the user")
    monkeypatch.setattr(SUP, "check_support", stop)
    with pytest.raises(Cancelled):
        _slice(preset, cancel=tok)

    def stop_now(plan, **kw):
        raise StopNow()
    monkeypatch.setattr(SUP, "check_support", stop_now)
    with pytest.raises((StopNow, Cancelled)):
        _slice(preset)


def test_a_status_that_cannot_be_read_is_not_printable():
    from types import SimpleNamespace
    from ajslice.optimize.candidates import _prints

    class Bad:
        def layer_status_counts(self):
            raise RuntimeError("a test error")
    c = SimpleNamespace(name="SYNTH_x", metrics=SimpleNamespace(fail_layers=0), result=Bad())
    assert _prints(c) is False


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_optimizer_never_offers_a_design_whose_check_raised(preset, monkeypatch):
    """The original is checked normally; every design's own slice has a support check that raises: no design is
    offered, each is listed as a defect in plain words."""
    import ajslice.slicer.support as SUP
    from ajslice.io.stl import load_mesh
    from ajslice.optimize import candidates as C
    real = SUP.check_support
    calls = [0]

    def later(plan, **kw):
        calls[0] += 1
        if calls[0] > 1:
            raise RuntimeError("a test error")
        return real(plan, **kw)
    monkeypatch.setattr(SUP, "check_support", later)
    res = C.optimize(load_mesh(TEE), _profile(preset), intent="preserve", target_height_mm=H_MM, max_width_mm=8.0)
    assert all(not PL.check_errors(c.result) for c in res)
    assert len(res) == 0, [c.name for c in res]
    defects = [s for s in res.skipped if s.get("reason") == "defect"]
    assert defects, res.skipped
    assert any("support check could not be completed" in n and "a defect of the program" in n for n in res.notes), \
        res.notes


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_optimizer_never_offers_a_design_whose_element_check_raised(preset, monkeypatch):
    """A block with a hole (SYNTH_block_hole): the element gate that cannot judge a design never lets it through —
    before, the error was logged and the design offered unjudged."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize import candidates as C
    from ajslice.optimize import elements as EL
    monkeypatch.setattr(EL, "judge", _boom)
    mesh = load_mesh(REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_block_hole.stl")
    res = C.optimize(mesh, _profile(preset), intent="preserve", target_height_mm=float(mesh.extents[2]),
                     max_width_mm=8.0)
    assert all("elements_judged" in (c.stack.meta or {}) for c in res), [c.name for c in res]
    assert any("element check (holes, bores, rooms kept) could not be completed" in n for n in res.notes), res.notes


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_no_design_is_offered_when_the_elements_could_not_be_found(preset, monkeypatch):
    """Finding the original's design elements raised: no design can be judged for them, so none is offered as keeping
    them (before: the run went on with no element gate at all, said only as a failed route)."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize import candidates as C
    from ajslice.optimize import elements as EL
    C._DIAG_CACHE.clear()
    monkeypatch.setattr(EL, "find_elements", _boom)
    mesh = load_mesh(REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_block_hole.stl")
    res = C.optimize(mesh, _profile(preset), intent="preserve", target_height_mm=float(mesh.extents[2]),
                     max_width_mm=8.0)
    C._DIAG_CACHE.clear()
    assert len(res) == 0, [c.name for c in res]
    assert any("element check (holes, bores, rooms kept) could not be completed" in n for n in res.notes), res.notes
