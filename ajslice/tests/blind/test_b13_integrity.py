"""
Check 13 — integrity (CLAUDE.md §4 / §6, launch-prompt Rules): numbers in outputs carry a source or a
marker; our calculations are labelled "(ours)" (README: "Our own calculations are labelled '(ours)'");
synthetic fixtures are unmistakably labelled.
"""
from __future__ import annotations

import json
import re

import pytest

from . import _bt


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    d = tmp_path_factory.mktemp("b13")
    stl = _bt.write_mesh(_bt.tilted_cylinder(30, h_um=40), d / "BT_SYNTH_int.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--bands", 2, "--summary-json",
                "--out", d / "o")
    assert r.rc == 1, r.both
    return d / "o"


def test_synthetic_fixtures_labelled():
    syn = _bt.REPO / "fixtures" / "synthetic"
    man = json.loads((syn / "MANIFEST.json").read_text(encoding="utf-8"))
    assert man["is_synthetic"] is True and "SYNTHETIC" in man["note"]
    meshes = sorted(p.name for p in syn.iterdir() if p.is_file() and p.name != "MANIFEST.json")
    assert meshes and all(n.startswith("SYNTH_") for n in meshes)
    assert sorted(man["files"]) == meshes, "every synthetic file must be in the manifest"
    # v1.1 V: subfolders (images/) carry their own SYNTHETIC manifest and SYNTH_ names
    subs = [p for p in syn.iterdir() if p.is_dir()]
    for d in subs:
        sm = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
        assert sm["is_synthetic"] is True and "SYNTHETIC" in sm["note"], d.name
        files = sorted(p.name for p in d.iterdir() if p.name != "MANIFEST.json")
        assert files and all(n.startswith("SYNTH_") for n in files), d.name
        assert sorted(sm["files"]) == files, f"{d.name}: every file must be in its manifest"
    # v1.6 work-package (2026-11-10): fixtures/synthetic_v160 is a second synthetic set beside synthetic/; every such set is
    # labelled the same way (2026-11-11, the v1.6 suite)
    fx = _bt.REPO / "fixtures"
    for d in sorted(p for p in fx.iterdir() if p.is_dir() and p.name.startswith("synthetic") and p != syn):
        sm = json.loads((d / "MANIFEST.json").read_text(encoding="utf-8"))
        assert sm["is_synthetic"] is True and "SYNTHETIC" in sm["note"], d.name
        files = sorted(p.name for p in d.iterdir() if p.is_file() and p.name != "MANIFEST.json")
        assert files and all(n.startswith("SYNTH_") for n in files), d.name
        assert sorted(sm["files"]) == files, f"{d.name}: every file must be in its manifest"
    # no SYNTH_ file elsewhere in fixtures/ pretending to be a reference
    others = [p for p in fx.rglob("*") if p.is_file() and not any(q.startswith("synthetic")
                                                                   for q in p.relative_to(fx).parts[:-1])]
    assert not [p for p in others if p.name.startswith("SYNTH_")]


def test_every_preset_or_default_value_in_the_header_is_marked(out):
    """With only droplet / layer / critical angle typed, every other process value printed in the header's
    PROCESS block came from the preset table or a default and must appear in PROVENANCE with a marker or
    source (SPEC v0.2: 'Values taken from the preset table or a default are printed with their marker')."""
    hdr = (out / "BT_SYNTH_int.lsp").read_text()
    prov = hdr.split("; PROVENANCE")[1].split("; ARCHITECTURE")[0]
    missing = []
    # parent edit 2026-10-24: default clearance is 60 µm (maintainer), was 150 µm
    for field, shown in [("clearance_um", "clearance 60 um"), ("leaning_clearance_um", "leaning clearance 300 um"),
                         ("scan_speed_mm_s", "SCAN SPEED: 0.25"), ("focus_ratio", "focus ratio 2.5"),
                         ("min_trace_um", "min trace 30 um"), ("pillar_max_diam_um", "pillar max diam 120 um")]:
        assert shown in hdr, shown
        line = next((ln for ln in prov.splitlines() if field in ln), "")
        if not (re.search(r"\[(ASSUMED|VERIFY|MISSING)", line) or "src:" in line or "fact" in line):
            missing.append(field)
    assert not missing, f"printed in the header without a marker / source: {missing}"


def test_calculations_labelled_ours(out):
    """Launch-prompt Rules: 'label our calculations "(ours)"' in every header and run sheet; README:
    'Our own calculations are labelled "(ours)"'.  The predicted count, the overhang fraction, the lean /
    SUPPORT numbers and the Z-raise schedule are our calculations."""
    files = {"lsp": out / "BT_SYNTH_int.lsp", "runsheet": out / "BT_SYNTH_int_runsheet.md",
             "summary": out / "BT_SYNTH_int_summary.json"}
    unlabeled = [k for k, f in files.items() if "(ours)" not in f.read_text(encoding="utf-8")]
    assert not unlabeled, f"no '(ours)' label anywhere in: {unlabeled}"


def test_header_markers_present(out):
    for f in sorted(out.glob("*.lsp")):
        t = f.read_text()
        assert "[ASSUMED]" in t and "[VERIFY" in t, f.name
        assert "(Rule R-01)" in t, "the 1 % surface rule must cite Rule R-01"
    s = _bt.summary(out, "BT_SYNTH_int")
    assert any("[ASSUMED]" in ln for ln in s["provenance"])
    assert "[ASSUMED]" in s["lean"]["basis"] and "[ASSUMED]" in s["support"]["basis"]


def test_no_lab_data_in_repo():
    """README: 'No lab data is in this repository: fixtures/ holds reference .lsp / .prg format files and a
    test STL.'  Nothing under data/ or registry/ is tracked."""
    import subprocess
    files = subprocess.run(["git", "ls-files"], cwd=_bt.REPO, capture_output=True, text=True).stdout.split()
    assert not [f for f in files if f.startswith(("data/", "registry/", "inbox/"))]
    # v1.6.0 (2026-11-12): a SYNTH_ coupon sheet in a fixtures/synthetic* set, listed in its SYNTHETIC manifest
    # (test_synthetic_fixtures_labelled), is a made-up fixture, not lab data (work-package's calibrate-fit round trips)
    def labelled_synthetic(f: str) -> bool:
        parts = f.split("/")
        if len(parts) != 3 or parts[0] != "fixtures" or not parts[1].startswith("synthetic") \
                or not parts[2].startswith("SYNTH_"):
            return False
        man = json.loads((_bt.REPO / parts[0] / parts[1] / "MANIFEST.json").read_text(encoding="utf-8"))
        return man.get("is_synthetic") is True and parts[2] in man.get("files", {})
    # 2026-12-02 (1.8 line, after the full run of 1.8.2 failed here): the program's OWN timing rows under docs/ (the
    # ruler's rows of wave 1, the work budget's calibration steps of wave 2) are records of the software, not lab
    # data.  One is allowed only when a MANIFEST.json beside it says so (`"is_lab_data": false`, a kind that starts
    # "software timing record") and lists the file with its sha256, so a file swapped in later is caught.
    def software_record(f: str) -> bool:
        import hashlib
        path = _bt.REPO / f
        if not f.startswith("docs/") or not (path.parent / "MANIFEST.json").exists():
            return False
        man = json.loads((path.parent / "MANIFEST.json").read_text(encoding="utf-8"))
        return (man.get("is_lab_data") is False and str(man.get("kind", "")).startswith("software timing record")
                and man.get("files", {}).get(path.name) == hashlib.sha256(path.read_bytes()).hexdigest())
    assert not [f for f in files if f.lower().endswith((".csv", ".xlsx", ".tif", ".tiff", ".h5"))
                and not (f.lower().endswith(".csv") and (labelled_synthetic(f) or software_record(f)))]
