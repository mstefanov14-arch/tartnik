"""The final save does not check the same mesh twice (1.8 E7; `docs/v1.8/SAVE_CHECK.md`).

With --write-as-scored the copy written as a design is scored keeps its STL check's verdict with a content key
(`candidates.stl_check_key`: the STL body bytes, the mesh's arrays and metadata, the design and its profile, the FAIL
layers it is allowed, the check's options, every assumption's value); the run's own design reuses it at the final save
(or a stopped run's save) only when its own key is equal — anything that differs is checked again, and the verdict is
then the new check's (rule B-12: no design is called written without a check of the very bytes written).  A run
without the switch never computes a key.  Synthetic model only (`SYNTH_v160_tee` at 110 µm), presets 300 (the
values typed) and 300-LFP."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
import os
import signal
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
TEE = REPO / "fixtures" / "synthetic_v160" / "SYNTH_v160_tee.stl"
PRESETS = ["300", "300-LFP"]
CLOCK_KEYS = {"timing_s", "timings", "seconds", "timings_s", "chain_seconds"}


def _flags(preset: str) -> list:
    return ["--preset", "300", "--crit", "40", "--layer", "2", "--droplet", "30"] if preset == "300" else \
        ["--preset", preset]


def _profile(preset: str):
    from ajslice.model import ProcessProfile
    if preset == "300":
        return ProcessProfile.from_nozzle(300, critical_angle_deg=40, layer_height_um=2, arc_diameter_um=30)
    return ProcessProfile.from_nozzle(preset)


def _count_checks(monkeypatch) -> list:
    """Every run of the STL check (`stack.verified_mesh`) is appended here: "as_scored" (inside the as-scored
    writer's save, `scored_so_far/`), "final" (the ranked folders' save) or "other"."""
    from ajslice.optimize import candidates as C
    from ajslice.optimize import stack as S
    calls = []
    phase = ["other"]
    real = S.verified_mesh
    real_save = C.save_candidate

    def spy(*a, **k):
        calls.append(phase[0])
        return real(*a, **k)

    def save(candidate, folder, **k):
        old = phase[0]
        phase[0] = "as_scored" if "scored_so_far" in str(folder) else "final"
        try:
            return real_save(candidate, folder, **k)
        finally:
            phase[0] = old
    monkeypatch.setattr(S, "verified_mesh", spy)
    monkeypatch.setattr(C, "save_candidate", save)
    return calls


def _run(out: Path, preset: str, *extra) -> int:
    from ajslice import cli
    return cli.main(["optimize", str(TEE), "--intent", "preserve", "--height", "110", *_flags(preset), *extra,
                     "--out", str(out)])


def _unclock(x):
    if isinstance(x, dict):
        return {k: _unclock(v) for k, v in x.items() if k not in CLOCK_KEYS}
    if isinstance(x, list):
        return [_unclock(v) for v in x]
    return x


def _files(out: Path) -> dict:
    """Every file under `out`: the .lsp and the .stl byte for byte, a JSON file without its clock keys."""
    got = {}
    for p in sorted(out.rglob("*")):
        if p.is_file():
            b = p.read_bytes()
            got[str(p.relative_to(out))] = _unclock(json.loads(b)) if p.suffix == ".json" else b
    return got


@pytest.fixture(scope="module", params=PRESETS)
def design(request):
    """(preset, the first offered design of the tee) — a design with a result, a profile and its mesh."""
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.candidates import optimize
    cands = optimize(load_mesh(TEE), _profile(request.param), intent="preserve", target_height_mm=0.110,
                     name="SYNTH_v160_tee")
    assert len(cands), "the tee offers no design"
    return request.param, cands[0]


def _fresh(c, plan_name: str = "SYNTH_e7_copy"):
    """A copy of a design as the command line's as-scored writer makes it (its own mesh built anew)."""
    from ajslice.cli import _handover_copy
    return _handover_copy(c, plan_name)


def _mesh(c):
    from ajslice.optimize import stack as S
    return S.stack_to_mesh(c.stack, per_body=True, profile=c.result.plan.profile)


@pytest.mark.parametrize("preset", PRESETS)
def test_write_as_scored_checks_each_design_once_and_writes_the_same_files(preset, tmp_path, monkeypatch):
    """--write-as-scored: one STL check per design written (the as-scored copy's; the final save reuses it), and the
    ranked folders are byte-identical (clock fields aside) to the same run with every reuse refused."""
    from ajslice.optimize import candidates as C
    calls = _count_checks(monkeypatch)
    assert _run(tmp_path / "reuse", preset, "--write-as-scored") == 0
    summ = json.loads((tmp_path / "reuse" / "optimize_summary.json").read_text(encoding="utf-8"))
    n = len(summ["candidates"])
    assert n >= 1 and all("stl" in r["files"] for r in summ["candidates"])
    assert calls.count("final") == 0, "the final save checked a design the as-scored copy had checked"
    assert calls.count("as_scored") >= n and calls.count("other") == 0
    reuse = _files(tmp_path / "reuse")
    n_scored = calls.count("as_scored")
    calls.clear()
    real = C.stl_check_key
    tick = iter(range(10 ** 6))
    monkeypatch.setattr(C, "stl_check_key", lambda *a, **k: real(*a, **k) + f"-{next(tick)}")   # never equal
    assert _run(tmp_path / "again", preset, "--write-as-scored") == 0
    assert calls.count("final") == n and calls.count("as_scored") == n_scored   # (the base's count)
    again = _files(tmp_path / "again")
    assert sorted(reuse) == sorted(again)
    for k in reuse:
        assert reuse[k] == again[k], k


@pytest.mark.parametrize("preset", PRESETS)
def test_a_run_without_the_switch_never_takes_a_key(preset, tmp_path, monkeypatch):
    """The default run is the base's path: no content key, one check per design at the save."""
    from ajslice.optimize import candidates as C
    calls = _count_checks(monkeypatch)
    keys = []
    real = C.stl_check_key
    monkeypatch.setattr(C, "stl_check_key", lambda *a, **k: keys.append(1) or real(*a, **k))
    assert _run(tmp_path / "o", preset) == 0
    summ = json.loads((tmp_path / "o" / "optimize_summary.json").read_text(encoding="utf-8"))
    assert keys == [] and len(calls) == len(summ["candidates"])


@pytest.mark.parametrize("preset", PRESETS)
def test_a_stopped_run_with_the_switch_checks_its_design_once(preset, tmp_path, monkeypatch):
    """Stopped right after the first design is scored (as `test_v18_stopped_writing`): the stopped run's writing
    reuses the as-scored check — one check in all — and the design is written with its STL."""
    from ajslice.optimize import candidates as C
    real = C._Handover.scored

    def scored(self, cand, out):
        real(self, cand, out)
        if self.n_scored == 1:
            os.kill(os.getpid(), signal.SIGTERM)
    monkeypatch.setattr(C._Handover, "scored", scored)
    calls = _count_checks(monkeypatch)
    assert _run(tmp_path / "o", preset, "--write-as-scored") == 0
    summ = json.loads((tmp_path / "o" / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ.get("stopped_early") is True and len(summ["candidates"]) == 1
    assert "stl" in summ["candidates"][0]["files"]
    assert len(calls) == 1


def test_a_tampered_mesh_is_checked_again_and_its_verdict_is_the_recheck(design, monkeypatch):
    """One vertex moved after the first check: the key differs, the check runs again, and what the save gets is the
    re-check's verdict — never the stored one."""
    from ajslice.optimize import candidates as C
    from ajslice.optimize import stack as S
    _preset, c = design
    first = _fresh(c, "SYNTH_e7_first")
    C.keep_stl_verdict(first)
    calls = _count_checks(monkeypatch)
    m1 = C.verified_candidate_mesh(first, _mesh(first))
    assert len(calls) == 1 and first._stl_verdict[1] is m1
    # the same content: reused, no second check
    same = _fresh(c, "SYNTH_e7_same")
    assert C.pass_stl_verdict(first, same)
    assert C.verified_candidate_mesh(same, _mesh(same)) is m1 and len(calls) == 1
    assert same.stack.meta["stl_check"] == first.stack.meta["stl_check"]
    # one vertex moved (after the first check): checked again
    bad = _fresh(c, "SYNTH_e7_bad")
    assert C.pass_stl_verdict(first, bad)
    mt = _mesh(bad)
    v = np.array(mt.vertices)
    v[0, 2] += 1e-3
    mt.vertices = v
    held = bad._stl_verdict
    try:
        out = C.verified_candidate_mesh(bad, mt)
    except S.ExportRefused as exc:                     # (a refusal is a verdict too)
        out = exc
    assert len(calls) == 2, "a tampered mesh was not checked again"
    assert out is not m1 and bad._stl_verdict[0] != held[0] and bad._stl_verdict[1] is out
    # the verdict is the re-check's: a re-check that refuses is a refusal, whatever the stored verdict said
    worse = _fresh(c, "SYNTH_e7_worse")
    assert C.pass_stl_verdict(first, worse)
    mt2 = _mesh(worse)
    v2 = np.array(mt2.vertices)
    v2[0, 2] += 1e-3
    mt2.vertices = v2

    def refuse(*a, **k):
        calls.append(1)
        raise S.ExportRefused("the design STL is not written: the re-check refused it (test)")
    monkeypatch.setattr(S, "verified_mesh", refuse)
    with pytest.raises(S.ExportRefused, match="the re-check refused it"):
        C.verified_candidate_mesh(worse, mt2)
    assert len(calls) == 3
    assert worse.stack.meta["stl_check"]["ok"] is False and "re-check refused" in worse.stack.meta["stl_refused"]


def test_the_key_covers_what_the_check_reads(design, monkeypatch):
    """Equal for the same content (a mesh built again, another plan name in the header); different when a vertex, a
    face, the mesh metadata, the allowed FAIL layers, the design, the profile or an assumption differs."""
    from ajslice.optimize import candidates as C
    from ajslice.optimize import stack as S
    _preset, c = design
    st, prof = c.stack, c.result.plan.profile
    m = _mesh(c)
    k0 = C.stl_check_key(st, prof, m, set())
    assert C.stl_check_key(st, prof, _mesh(c), set()) == k0       # the same build: the same key
    m2 = _mesh(c)
    v = np.array(m2.vertices)
    v[-1, 0] += 1e-6
    m2.vertices = v
    assert C.stl_check_key(st, prof, m2, set()) != k0
    m3 = _mesh(c)
    f = np.array(m3.faces)
    f[0] = f[0][[0, 2, 1]]
    m3.faces = f
    assert C.stl_check_key(st, prof, m3, set()) != k0
    m4 = _mesh(c)
    m4.metadata.setdefault("mesh_report", {})["filled_voids"] = [[0, 0, 0.0, 0.0, 1e-3, 1e-3]]
    assert C.stl_check_key(st, prof, m4, set()) != k0
    assert C.stl_check_key(st, prof, m, {0}) != k0
    st2 = S.derive(st, sections=list(st.sections[:-1]) + [S.EMPTY])
    assert C.stl_check_key(st2, prof, m, set()) != k0
    import dataclasses
    prof2 = dataclasses.replace(prof, critical_angle_deg=float(prof.critical_angle_deg) + 1.0)
    assert C.stl_check_key(st, prof2, m, set()) != k0
    monkeypatch.setattr(S, "NOISE_HOLE_BAND_MM", S.NOISE_HOLE_BAND_MM * 2.0)   # a registered assumption
    assert C.stl_check_key(st, prof, m, set()) != k0
