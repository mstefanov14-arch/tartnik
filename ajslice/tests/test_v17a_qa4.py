"""1.7a A6: 14 linked models as fixtures (`fixtures/synthetic_qa4/`, built by
`fixtures/make_qa4_v17a.py`, byte-for-byte QA's), with what the decisions predict for each of QA's runs (86: 84
settings and two repeats); the 35 runs that missed in a blind test are tests here (34: one was a repeat).

The fixtures' own checks run in the middle tier; the rebuild (about 40 s of manifold work, ours) is nightly; each
missed run is one full command-line optimizer run (QA: 38 – 1,200 s each, 15,700 s for the 35, ours) and carries the
`release` marker (run by `kit/suite.sh release`).  SYNTHETIC models only.  No assertion on seconds."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "fixtures" / "synthetic_qa4"
MAN = json.loads((FIX / "MANIFEST.json").read_text(encoding="utf-8"))
#: the scorecard's per-run limit (kit/joint_scorecard.py RUN_TIMEOUT_S, [ASSUMED] there); QA's own was the same
RUN_TIMEOUT_S = 1200
#: µm of tolerance on a gap compared with a wire (the records round to 0.1 µm)
GAP_TOL_UM = 1.0


def _gen():
    spec = importlib.util.spec_from_file_location("make_qa4_v17a", REPO / "fixtures" / "make_qa4_v17a.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ the fixtures
def test_the_fixtures_are_the_manifests_and_synthetic():
    import trimesh
    assert MAN["is_synthetic"] is True and "SYNTHETIC" in MAN["note"] and len(MAN["files"]) == 14
    for fn, info in MAN["files"].items():
        name = fn[:-4]
        p = FIX / fn
        data = p.read_bytes()
        assert data[:9] == b"SYNTHETIC" and hashlib.sha256(data).hexdigest() == info["sha256"], name
        m = trimesh.load(p, force="mesh")
        assert len(m.split(only_watertight=False)) == info["shells"], name
        assert abs((m.bounds[1][2] - m.bounds[0][2]) * 1000.0 - info["height_um"]) < 0.1, name


@pytest.mark.nightly
def test_the_script_rebuilds_every_fixture_byte_for_byte(tmp_path):
    r = subprocess.run([sys.executable, str(REPO / "fixtures" / "make_qa4_v17a.py"), str(tmp_path)],
                       capture_output=True, text=True, timeout=900, env=dict(os.environ, PYTHONPATH=str(REPO)))
    assert r.returncode == 0, r.stderr[-2000:]
    for fn in MAN["files"]:
        assert (tmp_path / fn).read_bytes() == (FIX / fn).read_bytes(), fn
    assert json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8")) == MAN


@pytest.mark.tier0
def test_the_manifest_holds_qas_runs_and_the_35_that_missed():
    """QA's 86 runs are 84 settings (14 models × S1 / S2 / S3 × native / size 2) and two repeats."""
    runs = MAN["runs"]
    assert len(runs) == 84 and len({r["id"] for r in runs}) == 84        # 14 models × 3 settings × 2 sizes
    missed = [r for r in runs if r["wave4"]["missed"]]
    assert len(missed) == 34 and MAN["missed_runs"] == 35               # + the repeat of rings_round S1 native
    assert any("repeat" in r["wave4"]["seen"] for r in missed)
    by = {r["id"]: r["predicted"] for r in runs}
    # spot checks against QA's predictions.md (written before any run)
    assert by["eye_pin__S1__n"]["pin"] and not by["eye_pin__S1__s2"]["pin"]           # 180 / 81 µm
    assert not by["eye_tight__S1__n"]["pin"] and by["eye_tight__S2__s2"]["pin"]       # 86 / 99 µm
    assert not by["trapped__S1__n"]["pin"]                                           # a horizontal bore
    assert by["rings_round__S2__s2"]["pin"] and by["chain4__S3__s2"]["pin"]          # 99 / 94.5 µm
    assert by["chain4__S1__n"]["jointed_bodies"] == 4 and by["held_hooked__S1__n"]["jointed_bodies"] == 3
    assert by["dovetail__S3__s2"]["designs_named"] == ["Separate parts"]
    assert by["pattern__S1__n"]["designs_named"] == [] and by["slot_body__S2__s2"]["designs_named"] == []
    g = _gen()
    for r in runs:
        assert r["predicted"] == g.predicted(r["model"][len("SYNTH_qa4_"):], r["size"])
        assert r["flags"] == g.SETTINGS[r["setting"]]


# ------------------------------------------------------------------ the 35 missed runs
def _shells(p: Path) -> int:
    import trimesh
    return len(trimesh.load(p, force="mesh").split(only_watertight=False))


def _links(c: dict) -> tuple:
    """(the op params that carry the links, their link records) of one design."""
    for o in c.get("ops", []):
        p = o.get("params") or {}
        if "links" in p:
            return p, [e for e in p["links"] if isinstance(e, dict)]
    return {}, []


def problems(run: dict, out: Path) -> list:
    """What in one optimizer run (`out` = its --out folder) differs from the run's prediction; [] = it holds."""
    p = run["predicted"]
    sj = out / "optimize_summary.json"
    if not sj.is_file():
        return ["no optimize_summary.json"]
    s = json.loads(sj.read_text(encoding="utf-8"))
    cands = s.get("candidates") or []
    names = [c["name"] for c in cands]
    bad = []
    for c in cands:
        m = c.get("metrics") or {}
        if m.get("fail_layers"):
            bad.append(f"{c['name']}: {m['fail_layers']} FAIL layers")
        bodies = ((m.get("elements") or {}).get("bodies") or [None, None])[1]
        stl = (c.get("files") or {}).get("stl")
        if stl and (out / stl).is_file() and bodies is not None and _shells(out / stl) != bodies:
            bad.append(f"{c['name']}: {_shells(out / stl)} STL shells for {bodies} bodies")
    kind = p["kind"]
    if kind == "articulated":
        art = ("Jointed", p["all_loose_named"])                  # row P: the all-loose Jointed is "Loose parts …"
        if not any(n.startswith(art) for n in names):
            bad.append(f"no Jointed design: {names}")
        if not any(n.startswith("Solid body") for n in names):
            bad.append(f"no Solid body design: {names}")
        other = [n for n in names if not n.startswith((*art, "Solid body"))]
        if other:
            bad.append(f"designs other than Jointed / Solid body: {other}")
        jointed = [c for c in cands if c["name"].startswith(art)]
        for c in jointed:
            b = (((c.get("metrics") or {}).get("elements") or {}).get("bodies") or [None, None])[1]
            if b != p["jointed_bodies"]:
                bad.append(f"{c['name']}: {b} bodies, {p['jointed_bodies']} parts")
        pinned = any(int(_links(c)[0].get("links_pins") or 0) >= 1 for c in jointed)
        for c in jointed:
            for e in _links(c)[1]:
                ch, wire, fit = e.get("channel_um"), e.get("contour_um"), e.get("fit_um")
                if str(e.get("style") or "").startswith("flat slotted") and None not in (ch, wire, fit) \
                        and float(ch) < float(wire) + 2.0 * float(fit) - GAP_TOL_UM:
                    bad.append(f"{c['name']} link {e.get('link')}: a {ch} µm gap for a {wire} µm wire "
                               f"(+ {fit} µm fit each side)")
                if p["pin"] and not pinned and e.get("state") == "loose" and e.get("pin_takes"):
                    d = e.get("pin_design") or {}
                    if not d:
                        bad.append(f"{c['name']} link {e.get('link')}: takes a pin, says nothing of the pin design")
                    elif d.get("offered") and d.get("name") not in names:
                        bad.append(f"{c['name']} link {e.get('link')}: points to {d.get('name')!r}, not offered")
                    elif not d.get("offered") and not (d.get("why_not") or "not made" in str(e.get("pin_why"))):
                        bad.append(f"{c['name']} link {e.get('link')}: the pin design not offered, no reason")
        if p["pin"] and not pinned and not jointed:
            bad.append("a pin fits as designed and no Jointed design is offered")
    elif kind == "separate":
        if names != p["designs_named"]:
            bad.append(f"designs {names}, predicted {p['designs_named']}")
        for c in cands:
            b = (((c.get("metrics") or {}).get("elements") or {}).get("bodies") or [None, None])[1]
            if b != p["design_bodies"]:
                bad.append(f"{c['name']}: {b} bodies, {p['design_bodies']} parts")
    else:
        hit = [n for n in names if n.startswith(("Jointed", "Solid body", "Separate parts"))]
        if hit:
            bad.append(f"{kind}: designs {hit}")
    return bad


#: runs of the 35 that still miss at the 1.7.1 release (the release's run of all 34, 2026-11-24: 29 hold), each with what
#: was measured on its design that day (ours).  Strict: the mark comes off when the run holds.
_HOLLOW = ("the design keeps a closed cavity wider than the min trace, which prints hollow (its roof closes in at most "
           "2.32 µm a layer where 2.38 µm is allowed at 40°, no failing layer), so its STL has one shell more than "
           "bodies; the manifest's rule (shells = bodies) does not allow for it — open: fill "
           "closed cavities, or count them")
STILL_MISSED = {
    "held_hooked__S1__n": _HOLLOW, "held_hooked__S2__n": _HOLLOW, "held_hooked__S3__n": _HOLLOW,
    "held_hooked__S3__s2": _HOLLOW,
    # 2026-12-14 (1.9.0): "dovetail__S3__s2" left this list — on the release code its run holds the prediction
    # (the two notches sealed only by the mesh's hairline closing are no longer written as cavities; the strict
    # expected failure passed on two release-suite runs).
}


def _missed() -> list:
    out = []
    for r in MAN["runs"]:
        if r["wave4"]["missed"]:
            marks = [pytest.mark.release]
            if r["id"] in STILL_MISSED:
                marks.append(pytest.mark.xfail(strict=True, reason=STILL_MISSED[r["id"]]))
            out.append(pytest.param(r, id=r["id"], marks=marks))
    return out


@pytest.mark.tier0
def test_the_checker_sees_each_kind_of_miss(tmp_path):
    """The negative control of `problems`: QA's misses, written as summaries, are each seen."""
    by = {r["id"]: r for r in MAN["runs"]}
    stl = tmp_path / "d.stl"
    stl.write_bytes((FIX / "SYNTH_qa4_fused_pair.stl").read_bytes())          # 2 shells

    def summ(*cands):
        (tmp_path / "optimize_summary.json").write_text(json.dumps({"candidates": list(cands)}))

    def cand(name, bodies, links=None, pins=0, fail=0):
        ops = [{"op": "articulate", "params": {"links": links or [], "links_pins": pins}}] if links is not None else []
        return {"name": name, "metrics": {"fail_layers": fail, "elements": {"bodies": [bodies, bodies]}},
                "files": {"stl": "d.stl"}, "ops": ops}
    summ()
    assert any("no Jointed" in b for b in problems(by["trapped__S1__n"], tmp_path))        # no design at all
    summ(cand("Jointed · 1 pin", 2, [], pins=1), cand("Solid body (1 link bridged)", 1))
    assert problems(by["eye_pin__S1__n"], tmp_path) == ["Solid body (1 link bridged): 2 STL shells for 1 bodies"]
    loose = {"link": 1, "state": "loose", "pin_takes": True, "pin_why": "takes a pin: see the design with pins"}
    summ(cand("Jointed · 2 loose parts", 2, [loose]), cand("Solid body", 2))
    assert any("says nothing of the pin design" in b for b in problems(by["rings_round__S1__s2"], tmp_path))
    slot = {"link": 1, "style": "flat slotted ring", "channel_um": 27.0, "contour_um": 52.0, "fit_um": 15.0}
    summ(cand("Jointed · 1 slotted ring", 2, [slot]), cand("Solid body", 2))
    assert any("a 27.0 µm gap for a 52.0 µm wire" in b for b in problems(by["rings_round__S2__s2"], tmp_path))
    summ(cand("Separate parts", 2, fail=1))
    assert problems(by["dovetail__S3__s2"], tmp_path) == ["Separate parts: 1 FAIL layers"]
    summ(cand("Loose parts · 2, no joint", 2, []), cand("Solid body", 2))
    assert problems(by["trapped__S1__n"], tmp_path) == []                         # row P's name for all-loose
    summ(cand("Hollow support", 2))
    assert problems(by["slot_body__S1__n"], tmp_path) == []                       # one body: any 1.6 design is fine
    assert any("no Jointed" in b for b in problems(by["trapped__S1__s2"], tmp_path))   # held, given support designs


@pytest.mark.nightly
@pytest.mark.parametrize("run", _missed())
def test_a_run_wave4_missed_now_holds_the_prediction(run, tmp_path):
    """One of the 35 (QA_v1.7_wave4.md §2): the command QA ran (`optimize --intent preserve <setting> --height h`),
    once, with the scorecard's time limit; its designs against `predicted` (the manifest)."""
    out = tmp_path / "out"
    cmd = ["timeout", str(RUN_TIMEOUT_S), sys.executable, "-m", "ajslice.cli", "optimize",
           str(FIX / f"{run['model']}.stl"), "--intent", "preserve", *run["flags"],
           "--height", f"{run['predicted']['height_um']:g}", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO),
                       env=dict(os.environ, PYTHONPATH=str(REPO)))
    assert r.returncode != 124, f"timed out after {RUN_TIMEOUT_S} s (wave 4: {run['wave4']['seen']})"
    bad = problems(run, out)
    assert not bad, (run["id"], "wave 4: " + run["wave4"]["seen"], bad, r.stdout[-1500:])
