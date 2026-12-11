"""WP-J0 (1.7): the procedural link family (fixtures/synthetic_v170/) and the joint scorecard (kit/joint_scorecard.py).

The generator is deterministic; the manifest matches the meshes (watertight, the stated number of bodies, the stated
hole and wire sizes measured back from the mesh); the expected outcomes are formulas over the profile; the scorecard
reads the code's link lines, claims each run once, and writes its table from whatever runs exist. No optimizer run.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FIX = REPO / "fixtures" / "synthetic_v170"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def gen():
    return _load("make_links_v170", REPO / "fixtures" / "make_links_v170.py")


@pytest.fixture(scope="module")
def sc():
    return _load("joint_scorecard", REPO / "kit" / "joint_scorecard.py")


@pytest.fixture(scope="module")
def man():
    return json.loads((FIX / "MANIFEST.json").read_text(encoding="utf-8"))


def test_family_size_and_labels(man, gen):
    files = sorted(p.name for p in FIX.iterdir() if p.is_file() and p.name != "MANIFEST.json")
    assert sorted(man["files"]) == files and all(n.startswith("SYNTH_v170_") for n in files)
    assert man["is_synthetic"] is True and "SYNTHETIC" in man["note"]
    assert len(files) == len(gen.FAMILY) == 24          # 23 + SYNTH_v170_tilted_bore (v1.7 work-package, 2026-11-16)
    for n in files:
        assert (FIX / n).read_bytes()[:80].startswith(b"SYNTHETIC TEST FIXTURE")
        assert man["files"][n]["is_synthetic"] is True


def test_generator_is_deterministic(tmp_path, man, gen):
    """Built again into an empty folder, every file has the bytes the manifest records, and so has the copy in the
    repository."""
    sys_argv = sys.argv
    try:
        sys.argv = ["make_links_v170.py", "--out", str(tmp_path)]
        assert gen.main() == 0
    finally:
        sys.argv = sys_argv
    again = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    assert again == man
    for n, e in man["files"].items():
        assert hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() == e["sha256"], n
        assert hashlib.sha256((FIX / n).read_bytes()).hexdigest() == e["sha256"], n


def test_manifest_matches_meshes(man):
    import trimesh
    for n, e in man["files"].items():
        m = trimesh.load(FIX / n, force="mesh")
        assert bool(m.is_watertight) and e["watertight"], n
        bodies = m.split(only_watertight=False)
        assert len(bodies) == e["bodies"] == e["parts"], n
        assert e["parts_overlap_um3"] == 0.0, n
        assert all(g["closest_um"] > 0 for g in e["measured_ours"]["closest"]), n
        assert [round(float(v), 4) for v in m.extents] == e["extents_mm"], n
        assert abs(float(m.extents[2]) * 1000 - e["native_height_um"]) < 0.01, n
        assert sorted(round(float(b.volume) * 1e9) for b in bodies) == \
            pytest.approx(sorted(e["part_volumes_um3"]), rel=1e-6), n


def test_stated_sizes_measured_back(man):
    """Every size the construction states is the size measured back from the mesh, within 0.5 µm (ours)."""
    checked = 0
    for n, e in man["files"].items():
        for k, v in e["stated"].items():
            got = e["measured_ours"].get(k)
            assert got is not None, (n, k)
            if isinstance(v, list):
                assert len(got) == len(v) and all(abs(a - b) <= 0.5 for a, b in zip(got, v)), (n, k, got, v)
            else:
                assert abs(got - v) <= 0.5, (n, k, got, v)
            checked += 1
    assert checked >= 14 * 6


def test_stated_sizes_on_fresh_meshes(gen, man):
    """The measure-back is re-run on the meshes built now (not only read from the manifest)."""
    for name in ("SYNTH_v170_kr_base", "SYNTH_v170_kr_hole60", "SYNTH_v170_kr_vwidth160", "SYNTH_v170_kr_wire80"):
        mesh, parts, parts_m, geo = gen.build(name)
        meas = gen.measure(name, parts, parts_m, geo)
        for k, v in gen.stated(name).items():
            got = meas[k]
            if isinstance(v, list):
                assert all(abs(a - b) <= 0.5 for a, b in zip(got, v)), (name, k)
            else:
                assert abs(got - v) <= 0.5, (name, k)
        assert meas["closest"][0]["closest_um"] == pytest.approx(gen.FAMILY[name]["params"]["c"], abs=0.5)


def test_family_covers_the_brief(man):
    steps = {e["steps"] for e in man["files"].values()}
    for s in ("H's hole across", "H's wire width", "V's width where it is cut", "crossing angle",
              "how the original holds", "held by nothing", "the hole's axis (both sideways)",
              "two wires in one loop", "a vertical loop holding two", "a chain of three", "a ball in a socket"):
        assert s in steps, s
    holds = {e["hold"] for e in man["files"].values()}
    assert holds == {"locked", "hooked", "none"}
    tilts = sorted({e["params"].get("tilt", 0.0) for e in man["files"].values()})
    assert tilts == [0.0, 20.0, 45.0, 90.0]
    holes = sorted(e["params"]["hh"] for n, e in man["files"].items() if e["steps"] in ("base", "H's hole across"))
    assert holes[0] < 85 < 90 < holes[-1]          # from under the slotted loop's and the pin's need to over both


# ----------------------------------------------------------------------------------------------- expected outcomes
def test_expected_is_a_formula_over_the_profile(sc, man):
    """The pin threshold follows the profile: 2 · (one drop's printed radius + fit) — D-160 (Mike 2026-11-24), was
    2 · (droplet + fit); the fit is the preset's joint_fit_um when set, else half a droplet. Moving the fit moves the
    outcome — no number copied from a run."""
    # changed 2026-11-24 (design rule; Tartnik 1.7a wave 3): one drop prints 27.5 µm in radius at preset 300 (the 1.6 drop
    # model), so the need is 2 · (27.5 + 15) = 85 µm (was 90).  The same five statements, at the new threshold: the
    # tight fit is 22.5 µm (need 100; was 20), the size under the need is 0.89 (84.55 µm; was 0.9 against 90), and the
    # pin fits from 0.90 × native (85.5 µm; was 0.95).
    from dataclasses import replace
    e = man["files"]["SYNTH_v170_kr_hole95.stl"]
    p300 = sc.profile("300")
    share = lambda *a, **k: 0.1
    assert sc.expected_model(e, p300, 1.0, share_fn=share)[0]["kind"] == "pin"          # 95 ≥ 2·(27.5 + 15)
    tight = replace(p300, joint_fit_um=22.5)                                             # need 2·(27.5 + 22.5) = 100
    x = sc.expected_model(e, tight, 1.0, share_fn=share)[0]
    assert x["kind"] != "pin" and "100.0 µm" in x["why"]
    assert sc.expected_model(e, p300, 0.9, share_fn=share)[0]["kind"] == "pin"           # 85.5 ≥ 85
    assert sc.expected_model(e, p300, 0.89, share_fn=share)[0]["kind"] != "pin"          # 84.55 < 85
    big = sc.expected_model(e, p300, 0.89, share_fn=share)[0]
    assert big["pin_from_um"] == round(0.90 * e["native_height_um"])                      # 95 · 0.90 ≥ 85


def test_expected_slotted_loop_sizes(sc, man):
    """§2.3 at preset 300: channel max(wire, L) + 2 f; vertical loop k + 2 L where cut (else it grows); the
    horizontal loop's hole max(arm, L) + 2 f."""
    p = sc.profile("300")
    # changed 2026-11-24 (design rule): the keyring pairs' 88 µm hole now takes a pin (need 85 µm, was 90), so with a small
    # knob the expected kind is "pin" and the slotted loop is not judged.  The slotted sizes below are the formula's
    # where no pin is taken: the knob's share is set over the cap (0.63, as for the loops-only pair), every asserted
    # size unchanged; the pin itself is asserted in the line added at the end.
    share = lambda *a, **k: 0.63
    f = man["files"]
    assert sc.expected_model(f["SYNTH_v170_kr_base.stl"], p, 1.0, share_fn=lambda *a, **k: 0.1)[0]["kind"] == "pin"
    base = sc.expected_model(f["SYNTH_v170_kr_base.stl"], p, 1.0, share_fn=share)[0]
    # changed 2026-11-15 (work-package, reading 4 of §2.3 — TARTNIK_v1.7_INSTRUCTIONS.md §2.3 and the work-package brief: "a contour
    # that does not reach the plate after its part is set down in its own pose … keeps its pin or stays loose until
    # [maintainer] has seen the picture"): the keyring pairs' horizontal loop hangs on its block, so the expected kind is
    # loose (was "slotted loop"); the sizes are still the formula's
    # changed 2026-11-16 (work-package; process rule, answer 4, "loose parts"): the why says it in plain words (was
    # "reading 4: with maintainer")
    assert base["kind"] == "loose" and "nothing to rest on in the channel" in base["why"]
    assert base["channel_um"] == 90.0 and base["grow_um"] == 0.0
    w40 = sc.expected_model(f["SYNTH_v170_kr_wire40.stl"], p, 1.0, share_fn=share)[0]
    assert w40["channel_um"] == 85.0                                   # the wire prints one line: 55 + 2 · 15
    narrow = sc.expected_model(f["SYNTH_v170_kr_vwidth160.stl"], p, 1.0, share_fn=share)[0]
    # changed 2026-11-15 (work-package, reading 4, as above): loose (was "slotted loop" with "[VERIFY: reading 3]" in its
    # why); the growth the formula asks for is still asserted
    assert narrow["kind"] == "loose" and narrow["grow_um"] == pytest.approx(90 + 110 - 160)
    assert "nothing to rest on in the channel" in narrow["why"]          # (changed 2026-11-16, work-package, as above)
    # (added 2026-11-15, work-package) a loop that lies on the plate by itself — the loops-only pair, whose knob is over the
    # cap — is still expected to get its slotted loop
    lone = sc.expected_model(f["SYNTH_v170_no_bodies.stl"], p, 1.0, share_fn=lambda *a, **k: 0.63)[0]
    assert lone["kind"] == "slotted loop" and lone["channel_um"] == 90.0
    for n in ("SYNTH_v170_kr_hole60.stl", "SYNTH_v170_kr_hole80.stl"):
        x = sc.expected_model(f[n], p, 1.0, share_fn=share)[0]
        assert x["kind"] == "loose" and x["slot_from_um"] and x["pin_from_um"]
    # smaller: the 88 µm hole at 0.75 × no longer passes an arm (66 < 85)
    assert sc.expected_model(f["SYNTH_v170_kr_base.stl"], p, 0.75, share_fn=share)[0]["kind"] == "loose"


def test_expected_other_shapes(sc, man):
    p = sc.profile("300")
    share = lambda *a, **k: 0.1
    f = man["files"]
    assert [x["kind"] for x in sc.expected_model(f["SYNTH_v170_neighbours40.stl"], p, 1.0, share_fn=share)] == \
        ["separate"]
    two = sc.expected_model(f["SYNTH_v170_two_wires_one_loop.stl"], p, 1.0, share_fn=share)
    # changed 2026-11-15 (work-package: no slotted loop is made beside a pin — the horizontal loop's part holds link 1's pin;
    # and reading 4): the second link is expected loose (was "slotted loop")
    assert [x["kind"] for x in two] == ["pin", "loose"] and "already holds a pin" in two[1]["why"]
    ring = sc.expected_model(f["SYNTH_v170_keyring_two_rings.stl"], p, 1.0, share_fn=share)
    assert sorted(x["kind"] for x in ring) == ["pin", "pin", "separate"]          # the two H's are only neighbours
    assert sc.expected_model(f["SYNTH_v170_ball_socket.stl"], p, 1.0, share_fn=share)[0]["kind"] == "loose"
    # changed 2026-11-15 (work-package, reading 4: the second loop hangs on its block): loose (was "slotted loop")
    corner = sc.expected_model(f["SYNTH_v170_corner.stl"], p, 1.0, share_fn=share)[0]
    # (changed 2026-11-16, work-package; process rule, answer 4, "loose parts": plain words, was "reading 4")
    assert corner["kind"] == "loose" and "nothing to rest on in the channel" in corner["why"]


def test_knob_share_on_the_mesh(sc, man):
    """The knob is cut on the mesh as the pin code cuts it: with no bodies the loop part loses over the cap; with
    its body it does not."""
    f = man["files"]
    lone = sc.knob_share(FIX / "SYNTH_v170_no_bodies.stl", f["SYNTH_v170_no_bodies.stl"], 2, 1, 1.0, 15.0)
    held = sc.knob_share(FIX / "SYNTH_v170_kr_hole140.stl", f["SYNTH_v170_kr_hole140.stl"], 2, 1, 1.0, 15.0)
    assert lone > 0.4 > held > 0.0


# ----------------------------------------------------------------------------------------------- the code's lines
def test_got_links_reads_the_code_lines(sc):
    """The 1.6.0 baseline's own link lines (docs/qa/baselines/1.6.0/synthetic.json) classify as pin / loose /
    separate / fused."""
    base = json.loads((REPO / "docs" / "qa" / "baselines" / "1.6.0" / "synthetic.json").read_text(encoding="utf-8"))
    def summ(key):
        o = base["models"][key]["optimize"]
        return {"notes": o["notes"], "candidates": [
            {"name": c["name"], "metrics": {"fail_layers": c["fail"], "warn_layers": c["warn"]}, "ops": c["ops"]}
            for c in o["candidates"]]}
    pin = sc.got_links(summ("opt/SYNTH_pin_hinge_native"))
    assert [x["kind"] for x in pin["links"]] == ["pin"] and pin["source"].startswith("Jointed")
    ch = sc.got_links(summ("v160/SYNTH_v160_chain3_300"))
    assert sorted(x["kind"] for x in ch["links"]) == ["loose", "loose", "separate"]
    solid_only = summ("v160/SYNTH_v160_chain3_300")
    solid_only["candidates"] = [c for c in solid_only["candidates"] if c["name"].startswith("Solid body")]
    assert [x["kind"] for x in sc.got_links(solid_only)["links"]] == ["fused"] * 3


def test_claims_are_exclusive_and_stale_ones_are_taken(sc, tmp_path):
    rd = tmp_path / "runs" / "x"
    assert sc.claim(rd) is True
    assert sc.claim(rd) is False                       # this process holds it: a second worker is refused
    (rd / "claim").write_text(json.dumps({"pid": 2 ** 22 + 12345, "host": __import__("socket").gethostname()}))
    assert sc.claim(rd) is True                        # its process is gone: taken over


def test_table_from_whatever_runs_exist(sc, tmp_path, man):
    """Two runs on disk (one with a summary, one timed out) give a table of two rows; nothing is run."""
    out = tmp_path / "sc"
    rd = out / "runs" / sc.tag("SYNTH_v170_kr_hole60", 1.0, "300")
    (rd / "out").mkdir(parents=True)
    summary = {"notes": [], "candidates": [{"name": "Jointed · 1 loose part", "metrics": {}, "ops": [
        {"op": "articulate_chevron", "details": ["link 1: loose — the loop's hole is 60 µm across"]}]}]}
    (rd / "out" / "optimize_summary.json").write_text(json.dumps(summary))
    (rd / "done.json").write_text(json.dumps(dict(model="SYNTH_v170_kr_hole60", size=1.0, preset="300",
                                                  height_um=300.0, rc=0, seconds=1.0, timeout=False)))
    rd2 = out / "runs" / sc.tag("SYNTH_v170_neighbours40", 1.0, "300-NMC")
    rd2.mkdir(parents=True)
    (rd2 / "done.json").write_text(json.dumps(dict(model="SYNTH_v170_neighbours40", size=1.0, preset="300-NMC",
                                                   height_um=300.0, rc=124, seconds=1.0, timeout=True)))
    p = sc.write_table(out, man)
    rows = json.loads((out / "scorecard.json").read_text(encoding="utf-8"))
    assert len(rows) == 2
    r = next(r for r in rows if r["model"] == "SYNTH_v170_kr_hole60")
    assert r["match"] is True and r["got_kinds"] == ["loose"]
    t = p.read_text(encoding="utf-8")
    assert "kr_hole60" in t and "timed out" in t and "(ours)" in t


def test_jobs_first_slice_and_all(sc, man):
    first = sc.jobs(man, "first")
    kr = [n for n in man["files"] if n.startswith("SYNTH_v170_kr_")]
    assert len(first) == len(man["files"]) + 2 * len(kr)
    assert {p for _, _, p in first} == set(sc.PRESETS) and {s for _, s, _ in first} == {1.0}
    assert len(sc.jobs(man, "all")) == len(man["files"]) * 9
