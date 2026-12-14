"""The process-wide memo of the overhang preview and the size suggestion, and the worker pool's shutdown after a cancel
or an error.

* `H.overhang_preview` and `H.suggest_for` remember up to `H.PREVIEW_MEMO_MAX` results each in the process: a second
  identical request does no work (counted on the functions that do the work, never in seconds) and gives the same
  contents as a fresh computation; a different angle, profile, survive fraction or mesh computes; a mesh edited in
  place is not served the old result; a failed computation stores nothing; the bound holds.
* After a cancelled (or failed) slice with two workers, no worker process of that slice is alive when `slice_stl`
  raises (`parallel.CLOSE_WAIT_S` is the stated bound inside the pool's close).

Models are SYNTHETIC (`fixtures/synthetic/`, ours). Profile: preset 300."""
from __future__ import annotations

import copy
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pytest
import trimesh

from ajslice import pipeline
from ajslice.model import ProcessProfile
from ajslice.progress import CancelToken, Cancelled
from ajslice.slicer import overhang as OV
from ajslice.slicer import parallel
from ajslice.slicer import scale as SC
from ajslice.ui import _helpers as H

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic"
VERTICAL = FIX / "SYNTH_cyl_vertical_d60_h400.stl"
TILT30 = FIX / "SYNTH_cyl_tilt30_d60_h400.stl"


def _mesh(path=TILT30):
    return trimesh.load(str(path), force="mesh")


def _prof(**kw):
    return ProcessProfile.from_nozzle(300, **kw)


@pytest.fixture(autouse=True)
def _fresh_memo():
    clear = getattr(H, "clear_preview_memo", lambda: None)     # (absent before the memo: the tests then fail on counts)
    clear()
    yield
    clear()


@pytest.fixture
def ov_work(monkeypatch):
    """Counts the overhang preview's real work: `mesh_overhang`'s first step (`face_inclination_deg`)."""
    n = {"calls": 0, "fail": 0}
    real = OV.face_inclination_deg

    def counted(mesh):
        n["calls"] += 1
        if n["fail"]:
            n["fail"] -= 1
            raise RuntimeError("SYNTHETIC failure (test)")
        return real(mesh)
    monkeypatch.setattr(OV, "face_inclination_deg", counted)
    return n


@pytest.fixture
def sug_work(monkeypatch):
    """Counts the size suggestion's real work: `slicer.scale.min_printable_scale` (what `suggest_scale` calls)."""
    n = {"calls": 0, "fail": 0}
    real = SC.min_printable_scale

    def counted(*a, **k):
        n["calls"] += 1
        if n["fail"]:
            n["fail"] -= 1
            raise RuntimeError("SYNTHETIC failure (test)")
        return real(*a, **k)
    monkeypatch.setattr(SC, "min_printable_scale", counted)
    return n


def _same_ov(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) if k == "mask" else a[k] == b[k] for k in a)


def _fresh_ov(mesh, crit, prof):
    H.clear_preview_memo()
    return H.overhang_preview(mesh, crit, prof)


# --------------------------------------------------------------------------- #
# overhang preview
# --------------------------------------------------------------------------- #
def test_second_identical_overhang_preview_computes_nothing_and_equals_a_fresh_one(ov_work):
    m, p = _mesh(), _prof()
    a = H.overhang_preview(m, 40.0, p)
    assert ov_work["calls"] == 1 and a["n_below"] > 0          # the tilted cylinder has faces below 40°
    b = H.overhang_preview(_mesh(), 40.0, p)                    # the same model loaded again (another object)
    assert ov_work["calls"] == 1, "the second identical request computed again"
    assert _same_ov(a, b) and b["mask"] is not a["mask"]
    b["mask"][:] = False                                        # a caller's edit does not reach the memo
    c = H.overhang_preview(m, 40.0, p)
    assert ov_work["calls"] == 1 and _same_ov(a, c)
    assert _same_ov(a, _fresh_ov(m, 40.0, p)) and ov_work["calls"] == 2


def test_another_angle_profile_or_mesh_computes(ov_work):
    m, p = _mesh(), _prof()
    H.overhang_preview(m, 40.0, p)
    r50 = H.overhang_preview(m, 50.0, p)
    assert ov_work["calls"] == 2
    p2 = _prof(surface_fail_fraction=float(p.surface_fail_fraction) * 2 + 0.01)
    r_p2 = H.overhang_preview(m, 40.0, p2)
    assert ov_work["calls"] == 3 and r_p2["fail_fraction"] == pytest.approx(float(p2.surface_fail_fraction))
    H.overhang_preview(m, 40.0, None)
    assert ov_work["calls"] == 4
    rv = H.overhang_preview(_mesh(VERTICAL), 40.0, p)
    assert ov_work["calls"] == 5
    assert _same_ov(r50, _fresh_ov(m, 50.0, p)) and _same_ov(rv, _fresh_ov(_mesh(VERTICAL), 40.0, p))


def test_a_mesh_edited_in_place_is_not_served_the_old_preview(ov_work):
    m, p = _mesh(VERTICAL), _prof()
    before = H.overhang_preview(m, 40.0, p)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))   # in place: lying down
    after = H.overhang_preview(m, 40.0, p)
    assert ov_work["calls"] == 2
    ref = _mesh(VERTICAL)
    ref.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    assert _same_ov(after, _fresh_ov(ref, 40.0, p)) and not _same_ov(after, before)
    m.vertices[:, 0] *= 2.0                                    # in place through the array itself
    wide = H.overhang_preview(m, 40.0, p)
    assert ov_work["calls"] == 4                               # (the fresh reference above was the 3rd)
    ref.vertices[:, 0] *= 2.0
    assert _same_ov(wide, _fresh_ov(ref, 40.0, p))


def test_a_failed_overhang_preview_stores_nothing(ov_work):
    m, p = _mesh(), _prof()
    ov_work["fail"] = 1
    fb = H.overhang_preview(m, 40.0, p)
    assert fb["source"].startswith("face normals")             # the fallback, not remembered
    ok = H.overhang_preview(m, 40.0, p)
    assert ov_work["calls"] == 2 and ok["source"].startswith("slicer.overhang.mesh_overhang")
    H.overhang_preview(m, 40.0, p)
    assert ov_work["calls"] == 2


def test_the_memo_bound_holds(ov_work):
    m, p = _mesh(), _prof()
    n = H.PREVIEW_MEMO_MAX
    assert H.PREVIEW_MEMO_MAX >= 2
    angles = [30.0 + i for i in range(n + 3)]
    for a in angles:
        H.overhang_preview(m, a, p)
    assert ov_work["calls"] == n + 3 and H.preview_memo_sizes()["overhang"] == n
    H.overhang_preview(m, angles[-1], p)                       # the newest is remembered
    assert ov_work["calls"] == n + 3
    H.overhang_preview(m, angles[0], p)                        # the oldest was dropped
    assert ov_work["calls"] == n + 4 and H.preview_memo_sizes()["overhang"] == n
    from ajslice import assumptions as AS
    a = AS.find("PREVIEW_MEMO_MAX", "ajslice.services.helpers")
    assert a is not None and a.value() == n and "maintainer, 2026-11-16" in a.source   # 2026-12-13 (1.9): confirmed by the maintainer; was [ASSUMED]


# --------------------------------------------------------------------------- #
# size suggestion
# --------------------------------------------------------------------------- #
def test_second_identical_suggestion_computes_nothing_and_equals_a_fresh_one(sug_work):
    m, p = _mesh(), _prof()
    a = H.suggest_for(m, p, 0.95)
    assert sug_work["calls"] == 1 and a["error"] is None and a["source"] == "ajslice.pipeline.suggest_scale"
    keep = copy.deepcopy(a)
    b = H.suggest_for(_mesh(), _prof(), 0.95)
    assert sug_work["calls"] == 1, "the second identical request computed again"
    assert b == a and b is not a
    b["notes"].append("edited by a caller")
    assert H.suggest_for(m, p, 0.95) == keep and sug_work["calls"] == 1
    H.clear_preview_memo()
    assert H.suggest_for(m, p, 0.95) == keep and sug_work["calls"] == 2


def test_another_profile_survive_fraction_or_mesh_suggests_again(sug_work):
    m, p = _mesh(), _prof()
    H.suggest_for(m, p, 0.95)
    H.suggest_for(m, p, 0.9)
    assert sug_work["calls"] == 2
    H.suggest_for(m, _prof(layer_height_um=float(p.layer_height_um) * 2), 0.95)
    assert sug_work["calls"] == 3
    H.suggest_for(_mesh(VERTICAL), p, 0.95)
    assert sug_work["calls"] == 4
    m.vertices[:, 2] *= 3.0                                    # edited in place: taller
    tall = H.suggest_for(m, p, 0.95)
    assert sug_work["calls"] == 5
    ref = _mesh()
    ref.vertices[:, 2] *= 3.0
    H.clear_preview_memo()
    assert H.suggest_for(ref, p, 0.95) == tall


def test_a_failed_suggestion_stores_nothing(sug_work):
    m, p = _mesh(), _prof()
    sug_work["fail"] = 1                                       # suggest_scale fails; the fallback answers
    fb = H.suggest_for(m, p, 0.95)
    assert fb["source"].startswith("fallback") and sug_work["calls"] == 2
    ok = H.suggest_for(m, p, 0.95)
    assert ok["source"] == "ajslice.pipeline.suggest_scale" and sug_work["calls"] == 3
    H.suggest_for(m, p, 0.95)
    assert sug_work["calls"] == 3


def test_a_replaced_suggest_scale_is_called_every_time(monkeypatch):
    calls = []
    real = pipeline.suggest_scale

    def stub(mesh, profile, *, survive_fraction=0.95):
        calls.append(1)
        return real(mesh, profile, survive_fraction=survive_fraction)
    monkeypatch.setattr(pipeline, "suggest_scale", stub)
    m, p = _mesh(), _prof()
    H.suggest_for(m, p, 0.95)
    H.suggest_for(m, p, 0.95)
    assert len(calls) == 2


# --------------------------------------------------------------------------- #
# worker pool: nothing left running after a cancel or an error
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("how", ["cancel", "error"])
def test_no_worker_outlives_a_stopped_two_worker_slice(monkeypatch, tmp_path, how):
    monkeypatch.setattr(parallel, "PROBE_S", 0.0)              # every stage goes to the pool after its first layer
    monkeypatch.setattr(parallel, "PARALLEL_MIN_SECONDS", 0.0)
    monkeypatch.chdir(tmp_path)
    old = {p.pid for p in mp.active_children()}
    tok, seen = CancelToken(), set()

    def progress(e):
        mine = {p.pid for p in mp.active_children()} - old
        if mine:
            seen.update(mine)
            if how == "cancel":
                tok.cancel()
            else:
                raise RuntimeError("SYNTHETIC failure while the workers run (test)")
    exc = Cancelled if how == "cancel" else RuntimeError
    with pytest.raises(exc):
        pipeline.slice_stl(VERTICAL, _prof(), progress=progress, cancel=tok, workers=2)
    alive = [p.pid for p in mp.active_children() if p.pid in seen and p.is_alive()]
    assert seen, "the pool never started — this case does not test a stopped parallel slice"
    assert not alive, f"{len(alive)} worker process(es) of the slice still alive when slice_stl raised"
    a = __import__("ajslice.assumptions", fromlist=["find"]).find("CLOSE_WAIT_S", "ajslice.slicer.parallel")
    assert a is not None and a.value() == parallel.CLOSE_WAIT_S and "maintainer, 2026-11-16" in a.source   # 2026-12-13 (1.9): confirmed by; was [ASSUMED]
