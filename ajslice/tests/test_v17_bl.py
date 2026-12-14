"""The baseline tool (`ajslice/baseline.py`): `record` reproduces the committed 1.6.0 baseline's records, `diff` of a
record against itself is empty, and a hand-made change of one design's name, one FAIL count and one area by 1 % is
each reported (TESTING_v1.7.md §6).  Tiny synthetic fixtures only; every number is the program's own (ours)."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ajslice import baseline as bl

ROOT = Path(__file__).resolve().parents[2]
B160 = ROOT / "docs" / "qa" / "baselines" / "1.6.0"


@pytest.fixture(scope="module")
def committed():
    return bl.load_record(str(B160))


def _write(dirpath: Path, rec: dict) -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    for s, (d, lay) in rec.items():
        (dirpath / f"{s}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        if lay is not None:
            (dirpath / f"{s}_layers.json").write_text(json.dumps({"layers": lay}), encoding="utf-8")


def _diff(old, new, common=False):
    lines, n, n_cmp = bl.diff_records(old, new, common=common)
    return lines, n, n_cmp


def test_committed_baseline_against_itself_is_empty(committed, tmp_path):
    lines, n, n_cmp = _diff(committed, committed)
    assert (lines, n, n_cmp) == ([], 0, 62)
    # the same through main(), from the committed layout on disk; exit 0 = nothing changed
    assert bl.main(["diff", str(B160), str(B160)]) == 0


def test_hand_made_changes_are_each_reported(committed):
    key = "opt/SYNTH_pin_hinge_native"
    # one design's name
    new = copy.deepcopy(committed)
    new["synthetic"][0]["models"][key]["optimize"]["candidates"][0]["name"] = "Jointed · 2 pins"
    lines, n, _ = _diff(committed, new)
    assert n == 1 and lines[0] == f"{key}:" and any(ln.strip().startswith("designs:") and "2 pins" in ln
                                                    for ln in lines), lines
    # one FAIL count: a design's FAIL layers, and (separately) a slice's FAIL layers
    new = copy.deepcopy(committed)
    new["synthetic"][0]["models"][key]["optimize"]["candidates"][1]["fail"] = 1
    lines, n, _ = _diff(committed, new)
    assert n == 1 and any("design 'Solid body (1 link bridged)' fail: 0 → 1" in ln for ln in lines), lines
    new = copy.deepcopy(committed)
    new["synthetic"][0]["models"][key]["slice"]["300"]["status_counts"]["fail"] += 1
    lines, n, _ = _diff(committed, new)
    assert n == 1 and any("slice 300 status_counts" in ln for ln in lines), lines
    # one area by 1 %: the slice's summed area, and (separately) one layer's design area in the per-layer rows
    new = copy.deepcopy(committed)
    new["synthetic"][0]["models"][key]["slice"]["300"]["area_sum_um2"] *= 1.01
    lines, n, _ = _diff(committed, new)
    assert n == 1 and any("slice 300 area_sum_um2" in ln for ln in lines), lines
    new = copy.deepcopy(committed)
    row = new["synthetic"][1][key]["300-LFP"][100]
    row[1] = round(row[1] * 1.01, 1)
    new["synthetic"][0]["models"][key]["slice"]["300-LFP"]["fingerprint"] = "changed"
    lines, n, _ = _diff(committed, new)
    assert n == 1 and any("per-layer design area differs on 1 layer(s), first k=100" in ln for ln in lines), lines
    # a design's material ratio by 1 %
    new = copy.deepcopy(committed)
    new["synthetic"][0]["models"][key]["optimize"]["candidates"][0]["material_ratio"] *= 1.01
    lines, n, _ = _diff(committed, new)
    assert n == 1 and any("material_ratio" in ln for ln in lines), lines


def test_within_tolerance_and_seconds_are_not_differences(committed):
    key = "v160/SYNTH_v160_table_300"
    new = copy.deepcopy(committed)
    m = new["synthetic"][0]["models"][key]
    m["slice"]["300"]["area_sum_um2"] *= 1.004                       # area + 0.4 %: inside ± 0.5 %
    m["slice"]["300"]["seconds"] += 100.0                            # seconds are reported only
    m["slice"]["300"]["timings_s"] = {"total": 1.0}
    m["optimize"]["seconds"] += 1000
    c = m["optimize"]["candidates"][0]
    assert c["deviation"]["largest_jut_um"] is not None
    c["deviation"]["largest_jut_um"] += 0.9                          # deviation + 0.9 µm: inside ± 1 µm
    c["volume_iou"] += 0.004                                          # ratio + 0.004: inside ± 0.005
    lines, n, _ = _diff(committed, new)
    assert (lines, n) == ([], 0)
    c["deviation"]["largest_jut_um"] += 1.0                          # now + 1.9 µm
    m["slice"]["300"]["area_sum_um2"] *= 1.002                       # now + 0.6 %
    lines, n, _ = _diff(committed, new)
    assert n == 1 and any("deviation largest_jut_um" in ln for ln in lines) and \
        any("area_sum_um2" in ln for ln in lines), lines


def test_numbers_in_sentences_and_paths():
    assert bl._text_same("230 µm pins, 15 µm clear", "231 µm pins, 15 µm clear")
    assert not bl._text_same("230 µm pins, 15 µm clear", "233 µm pins, 15 µm clear")
    assert not bl._text_same("Jointed · 1 pin", "Jointed · 1 loop")
    assert bl._text_same("error: /home/a/b/x.stl: bad", "error: C:\\Users\\m\\x.stl: bad")


def test_missing_models_and_common(committed):
    new = copy.deepcopy(committed)
    del new["synthetic"][0]["models"]["v160/SYNTH_v160_gear_200"]
    lines, n, _ = _diff(committed, new)
    assert n == 1 and lines == ["v160/SYNTH_v160_gear_200: only in old"]
    lines, n, n_cmp = _diff(committed, new, common=True)
    assert (lines, n, n_cmp) == ([], 0, 61)


def test_claims_are_shared_and_stale_claims_taken_over(tmp_path):
    c = str(tmp_path / "job.claim")
    assert bl._claim(c)
    assert not bl._claim(c)                                         # held by a live worker (this process)
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    import socket
    Path(c, "owner").write_text(f"{socket.gethostname()} {p.pid}")   # its worker is gone
    assert bl._claim(c)
    bl._release(c)
    assert not os.path.exists(c)


def test_record_reproduces_the_committed_baseline(tmp_path, capsys, committed):
    """One small synthetic fixture recorded with this tree (3 slices + 1 optimizer run): the diff against the
    committed 1.6.0 record of it is empty; recording again runs no job (resumable)."""
    out = tmp_path / "rec"
    assert bl.main(["record", "synthetic", "--out", str(out), "--only", "SYNTH_tiny_cyl_d6_h40"]) == 0
    err = capsys.readouterr().err
    assert "ran 4, done before 0" in err, err
    new = bl.load_record(str(out))
    assert list(new["synthetic"][0]["models"]) == ["prim/SYNTH_tiny_cyl_d6_h40_native"]
    assert set(new["synthetic"][1]["prim/SYNTH_tiny_cyl_d6_h40_native"]) == {"300", "300-LFP", "300-NMC"}
    lines, n, n_cmp = _diff(committed, new, common=True)
    assert (lines, n, n_cmp) == ([], 0, 1)
    assert bl.main(["record", "synthetic", "--out", str(out), "--only", "SYNTH_tiny_cyl_d6_h40"]) == 0
    assert "ran 0, done before 4" in capsys.readouterr().err
    # a changed result in the new record is reported against the committed one
    d = json.loads((out / "synthetic.json").read_text(encoding="utf-8"))
    d["models"]["prim/SYNTH_tiny_cyl_d6_h40_native"]["slice"]["300"]["layers"] += 1
    (out / "synthetic.json").write_text(json.dumps(d), encoding="utf-8")
    assert bl.main(["diff", str(B160), str(out), "--common"]) == 1
    assert "slice 300 layers: 20 → 21" in capsys.readouterr().out


def test_record_a_folder(tmp_path, capsys):
    """A folder set (as Mike's models are given, here two synthetic boxes): its own <name>.json + <name>_layers.json,
    keys <name>/<model>_<height>; a model taller than 1 mm with no height given is skipped, not given one."""
    import trimesh
    folder = tmp_path / "models"
    folder.mkdir()
    trimesh.creation.box(extents=(0.2, 0.2, 0.04)).apply_translation((0, 0, 0.02)).export(folder / "SYNTH_box.stl")
    trimesh.creation.box(extents=(2.0, 2.0, 2.0)).apply_translation((0, 0, 1.0)).export(folder / "SYNTH_cube.stl")
    out = tmp_path / "rec"
    assert bl.main(["record", str(folder), "--name", "t", "--out", str(out), "--slices-only"]) == 0
    err = capsys.readouterr().err
    assert "skipped SYNTH_cube.stl: no height given" in err and "ran 1," in err, err
    rec = bl.load_record(str(out))
    assert set(rec) == {"t"} and list(rec["t"][0]["models"]) == ["t/SYNTH_box_native"]
    s = rec["t"][0]["models"]["t/SYNTH_box_native"]["slice"]["300"]
    assert s["outcome"] == "sliced" and s["layers"] == 20 and s["status_counts"]["fail"] == 0
    assert rec["t"][0]["models"]["t/SYNTH_box_native"]["optimize"] == {"outcome": "not run"}
    assert len(rec["t"][1]["t/SYNTH_box_native"]["300"]) == 20
    assert bl.main(["diff", str(out), str(out)]) == 0
    # heights given on the command line: the cube at two heights
    assert bl.main(["record", str(folder), "--name", "t", "--out", str(out), "--slices-only",
                    "--heights", "SYNTH_cube=100,60", "--only", "SYNTH_cube"]) == 0
    rec = bl.load_record(str(out))
    assert sorted(rec["t"][0]["models"]) == ["t/SYNTH_box_native", "t/SYNTH_cube_100", "t/SYNTH_cube_60"]
    assert [rec["t"][0]["models"][k]["slice"]["300"]["layers"] for k in ("t/SYNTH_cube_100", "t/SYNTH_cube_60")] \
        == [50, 30]


def test_parse_heights_and_selection():
    assert bl.parse_heights("a=470; b=220,400") == {"a": [470.0], "b": [220.0, 400.0]}
    with pytest.raises(ValueError):
        bl.parse_heights("a")
    assert bl.selected("v160/SYNTH_v160_table_300", ["SYNTH_v160_table"])
    assert bl.selected("v160/SYNTH_v160_table_300", ["*_table_*"])
    assert not bl.selected("opt/SYNTH_mushroom_500", ["SYNTH_v160_mushroom"])
