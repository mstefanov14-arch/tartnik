"""Tests for ajslice.library — versions are append-only and hash-verified."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ajslice.generators import pillar_grid, wavy_wall
from ajslice.library import DEFAULT_CATEGORIES, LibraryError, StructureLibrary, plan_summary
from ajslice.lisp.emit import emit_lisp
from ajslice.model import ProcessProfile
from ajslice.rules.constraints import run_all_checks


def _tree_hashes(folder: Path) -> dict[str, str]:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


@pytest.fixture
def profile():
    return ProcessProfile.from_nozzle(300)


@pytest.fixture
def plan(profile):
    p = pillar_grid(profile, layers=20, cell_gap_mm=0.15, rows=2, col_angles_deg=[90.0, 60.0], name="TiltPair")
    run_all_checks(p)
    return p


@pytest.fixture
def emitted(plan, tmp_path):
    out = tmp_path / "emit"
    res = emit_lisp(plan, out)
    (out / "plan.json").write_text(json.dumps(plan_summary(plan)), encoding="utf-8")
    return [res.path, out / "plan.json"]


def test_add_creates_v01_with_all_furniture(plan, emitted, tmp_path):
    lib = StructureLibrary(tmp_path / "lib")
    for c in DEFAULT_CATEGORIES:
        assert (tmp_path / "lib" / c).is_dir()
    vdir = lib.add(plan, emitted, category="pillars", name="tilt_pair", notes="first", preview_png=b"\x89PNG fake")
    assert vdir == tmp_path / "lib" / "pillars" / "tilt_pair" / "v01"
    names = {p.name for p in vdir.iterdir()}
    assert names == {"design.json", "TiltPair.lsp", "plan.json", "preview.png", "SHA256SUMS.txt"}
    d = json.loads((vdir / "design.json").read_text())
    assert d["version"] == 1 and d["notes"] == "first" and d["category"] == "pillars"
    assert d["plan"]["n_layers"] == 20 and d["plan"]["n_columns"] == 4 and d["plan"]["n_paths"] == 0
    assert d["plan"]["predicted_features"] == 80 and d["plan"]["worst_flag"] in ("info", "warn", "fail")
    assert d["profile"]["nozzle_um"] == 300 and d["created_at"].endswith("+00:00")
    sums = dict(line.split()[::-1] for line in (vdir / "SHA256SUMS.txt").read_text().splitlines())
    assert set(sums) == names - {"SHA256SUMS.txt"}
    assert sums["TiltPair.lsp"] == hashlib.sha256((vdir / "TiltPair.lsp").read_bytes()).hexdigest()
    assert lib.verify("pillars", "tilt_pair") == []


def test_second_version_freezes_first(plan, emitted, tmp_path):
    lib = StructureLibrary(tmp_path / "lib")
    v1 = lib.add(plan, emitted, "pillars", "tilt_pair", notes="first")
    before = _tree_hashes(v1)
    manifest_before = (tmp_path / "lib" / "manifest.json").read_bytes()
    # change the plan and add again → v02, v01 byte-identical
    plan.passes = 2
    plan.flags = []
    v2 = lib.add(plan, emitted, "pillars", "tilt_pair", notes="second, 2 passes")
    assert v2.name == "v02" and v1.name == "v01"
    assert _tree_hashes(v1) == before
    assert lib.versions("pillars", "tilt_pair") == [1, 2]
    assert (tmp_path / "lib" / "manifest.json").read_bytes() != manifest_before
    assert lib.verify("pillars", "tilt_pair", 1) == [] and lib.verify("pillars", "tilt_pair", 2) == []
    assert json.loads((v2 / "design.json").read_text())["plan"]["passes"] == 2
    assert json.loads((v1 / "design.json").read_text())["plan"]["passes"] == 1


def test_list_get_search_manifest(plan, emitted, tmp_path, profile):
    lib = StructureLibrary(tmp_path / "lib")
    lib.add(plan, emitted, "pillars", "tilt_pair", notes="angle sweep 90/60")
    lib.add(plan, emitted, "pillars", "tilt_pair", notes="repeat")
    wall = wavy_wall(4.0, 20, profile)
    res = emit_lisp(wall, tmp_path / "emit2")
    lib.add(wall, [res.path], "walls", "wavy_4mm", notes="standard 20 pass wall")

    allv = lib.list()
    assert [(e["category"], e["name"], e["version"]) for e in allv] == [
        ("pillars", "tilt_pair", 1), ("pillars", "tilt_pair", 2), ("walls", "wavy_4mm", 1)]
    assert [e["version"] for e in lib.list("pillars")] == [1, 2]
    latest = lib.list(latest_only=True)
    assert [(e["name"], e["version"]) for e in latest] == [("tilt_pair", 2), ("wavy_4mm", 1)]
    assert latest[1]["predicted_features"] == wall.predicted_features() == 460

    g = lib.get("pillars", "tilt_pair")                 # latest
    assert g["version"] == 2 and g["versions"] == [1, 2]
    assert all(Path(p).is_file() for p in g["file_paths"]) and len(g["file_paths"]) == 2
    assert g["preview_path"] is None and Path(g["sums_path"]).is_file()
    assert lib.get("pillars", "tilt_pair", 1)["notes"] == "angle sweep 90/60"
    with pytest.raises(LibraryError):
        lib.get("pillars", "tilt_pair", 3)
    with pytest.raises(LibraryError):
        lib.get("pads", "nothing")

    assert [e["version"] for e in lib.search("angle sweep")] == [1]
    assert {e["name"] for e in lib.search("wavy")} == {"wavy_4mm"}
    assert {e["name"] for e in lib.search("tiltpair.lsp")} == {"tilt_pair"}     # file names searchable
    assert lib.search("zzz-no-match") == []
    assert len(lib.search("", category="walls")) == 1

    mpath = lib.manifest()
    doc = json.loads(mpath.read_text(encoding="utf-8"))
    assert doc["n_designs"] == 2 and doc["n_versions"] == 3
    assert {e["name"] for e in doc["entries"]} == {"tilt_pair", "wavy_4mm"}
    assert set(DEFAULT_CATEGORIES) <= set(doc["categories"])


def test_name_validation_and_missing_files(plan, emitted, tmp_path):
    lib = StructureLibrary(tmp_path / "lib")
    with pytest.raises(LibraryError):
        lib.add(plan, emitted, "pillars", "2bad name")
    with pytest.raises(LibraryError):
        lib.add(plan, emitted, "my cat", "ok_name")
    with pytest.raises(LibraryError):
        lib.add(plan, [tmp_path / "nope.lsp"], "pillars", "ok_name")
    assert lib.list() == []                             # failed adds leave nothing behind in the listing


def test_reopen_existing_library(plan, emitted, tmp_path):
    root = tmp_path / "lib"
    StructureLibrary(root).add(plan, emitted, "demos", "reopen_me")
    lib2 = StructureLibrary(root, create=False)
    assert lib2.next_version("demos", "reopen_me") == 2
    assert lib2.list(latest_only=True)[0]["path"].endswith("v01")


def test_v02_design_json_carries_summary_provenance_and_pair_ids(plan, emitted, tmp_path):
    """v0.2: design.json stores SliceResult.summary() and the profile provenance lines; pairwise
    flag ids survive; an edit made outside the library is detected by verify()."""
    from ajslice.model import Flag, Severity
    plan.flags.append(Flag(Severity.WARN, "CONVERGE", "collision course", k=5, xy_mm=(0.1, 0.0),
                           feature_ids=("C1R1", "C2R1")))
    summary = {"name": plan.name, "predicted_features": plan.predicted_features(),
               "overhang": {"fraction_below": 0.0123, "fail_fraction": 0.01}}
    lib = StructureLibrary(tmp_path / "lib")
    vdir = lib.add(plan, emitted, "pillars", "with_summary", summary=summary)
    d = json.loads((vdir / "design.json").read_text(encoding="utf-8"))
    assert d["summary"] == summary
    assert d["provenance"] == plan.profile.provenance_lines() and any("[ASSUMED]" in s for s in d["provenance"])
    conv = [f for f in d["plan"]["flags"] if f["code"] == "CONVERGE"]
    assert conv and conv[0]["feature_ids"] == ["C1R1", "C2R1"]
    assert lib.list()[0]["overhang_fraction"] == 0.0123
    (vdir / "TiltPair.lsp").write_text("edited outside the library", encoding="utf-8")
    assert lib.verify("pillars", "with_summary") == ["hash mismatch TiltPair.lsp"]
