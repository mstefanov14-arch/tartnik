"""Tartnik 1.9: the droplet value is met as two named values — the arc diameter (the circle the toolpath
draws, the preset key `arc_diameter_um`) and the bead width (what one trace prints, `line_width_um` and the table by layer
count `line_width_by_layers`).

Asserted here, at preset 300-LFP and at preset 300:
* the deposit-size uses read one function (`model.deposit_um`), which by default is the arc diameter (every slice as
  before) and with `deposit_from_bead_width` the bead width at the layer count;
* the old preset keys and the new names load to identical profiles; both names with different values are refused;
* the old command line (`--droplet`, `--droplets`) and the new one (`--arc-diameter`, `--arc-diameters`) give
  byte-identical files;
* the `.lsp` header and the CLI help use the two names.
Every mesh here is SYNTHETIC (the committed fixtures, or built in the test).
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from ajslice import model as M
from ajslice.cli import build_parser, main
from ajslice.model import NOZZLE_PRESETS, PresetTableError, ProcessProfile

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
WALL_100 = FIXTURES / "synthetic" / "SYNTH_wall_w100_l1000_h100.stl"      # a 100 µm wide wall, 100 µm tall
PILLAR = FIXTURES / "synthetic" / "SYNTH_cyl_vertical_d60_h400.stl"

PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]


def _prof(preset: str, **kw) -> ProcessProfile:
    """Preset 300 with the values the user types (30 µm, 2 µm, 40°); 300-LFP as the table holds it."""
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0,
                                          **kw)
    return ProcessProfile.from_nozzle(preset, **kw)


def _typed(preset: str, flag: str = "--arc-diameter") -> list:
    return ["--nozzle", preset] + ([flag, "30", "--layer", "2", "--crit", "40"] if preset == "300" else [])


# --------------------------------------------------------------------------- #
# the one deposit function
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_deposit_size_is_the_arc_diameter_by_default(preset):
    p = _prof(preset)
    assert p.deposit_from_bead_width is False
    assert M.deposit_um(p) == p.arc_diameter_um and M.deposit_um(p, 50) == p.arc_diameter_um
    assert M.deposit_mm(p) == p.droplet_mm
    assert p.pillar_max_diam_mm == M.mm(4.0 * p.arc_diameter_um)                 # the default cutoff, as before
    q = dataclasses.replace(p, line_width_um=None)
    assert q.line_width_mm == M.mm(q.arc_diameter_um * 55.0 / 30.0)               # the fallback bead width, as before


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_switch_reads_the_bead_width_at_the_layer_count(preset):
    p = _prof(preset, deposit_from_bead_width=True)
    assert "deposit_from_bead_width" in p.user_supplied
    assert M.deposit_um(p) == pytest.approx(p.line_width_at_um(1))
    assert M.deposit_um(p, 50) == pytest.approx(p.line_width_at_um(50))
    assert M.deposit_mm(p, 10) == pytest.approx(p.line_width_at_um(10) / 1000.0)
    assert p.pillar_max_diam_mm == pytest.approx(4.0 * p.line_width_at_um(1) / 1000.0)
    if preset == "300-LFP":                                  # the table by layer count is read
        assert M.deposit_um(p, 50) == pytest.approx(float(NOZZLE_PRESETS["300-LFP"]["line_width_by_layers"]["50"]))
        assert M.deposit_um(p, 50) > M.deposit_um(p, 1)
    else:                                                    # no table: one bead width at every height
        assert M.deposit_um(p, 50) == M.deposit_um(p, 1) == pytest.approx(55.0)
    assert any("4 x bead width" in ln for ln in p.provenance_lines())


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_switch_without_a_bead_width_keeps_the_arc_diameter(preset):
    p = dataclasses.replace(_prof(preset), line_width_um=None, deposit_from_bead_width=True)
    assert M.deposit_um(p) == p.arc_diameter_um                   # no bead width to read
    assert p.line_width_mm == M.mm(p.arc_diameter_um * 55.0 / 30.0)


@pytest.mark.parametrize("preset", PRESETS)
def test_switch_moves_a_wall_between_two_and_four_arc_diameters(preset):
    """A 100 µm wall is wider than 2 arc diameters (60 µm) and narrower than 2 bead widths (110 / 112.6 µm): by default
    a thick wall (rings), with the switch one centreline wall.  The switch changes the result only when it is on."""
    import warnings

    from ajslice.pipeline import slice_stl
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        off = slice_stl(str(WALL_100), _prof(preset), workers=1)
        on = slice_stl(str(WALL_100), _prof(preset, deposit_from_bead_width=True), workers=1)
    n = off.plan.n_layers
    assert off.classify_counts["thick_wall"] == n and off.classify_counts["wall"] == 0
    assert on.classify_counts["wall"] == n and on.classify_counts["thick_wall"] == 0


# --------------------------------------------------------------------------- #
# presets: the old keys and the new names
# --------------------------------------------------------------------------- #
def _entry_profile(entry: dict) -> ProcessProfile:
    return ProcessProfile(nozzle_um=0, **{k: entry[k] for k in M._PRESET_FIELDS if k in entry})


@pytest.mark.tier0
def test_every_built_in_preset_loads_as_before():
    raw = json.loads(Path(M._DEFAULT_PRESET_FILE).read_text(encoding="utf-8"))["presets"]
    table = M.load_presets()
    assert set(map(str, table)) == set(raw)
    for k, entry in raw.items():
        assert M.resolve_preset_aliases(entry) is entry                  # no alias key: the entry as it is
        key = int(k) if k.isdigit() else k
        assert table[key] == entry
        assert ProcessProfile.from_nozzle(key) == dataclasses.replace(
            _entry_profile(entry), nozzle_um=key, preset_notes=dict(entry.get("notes", {})),
            preset_label=entry.get("label", str(key)))


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_new_names_load_to_the_same_profile(preset, tmp_path):
    # 2026-12-13 (1.9): the table's own key for the arc diameter is now arc_diameter_um; the earlier key is the alias
    # ("old" below), the bead width's names as before ("new")
    raw = json.loads(Path(M._DEFAULT_PRESET_FILE).read_text(encoding="utf-8"))["presets"][preset]
    old = {("droplet_um" if k == "arc_diameter_um" else k): v for k, v in raw.items()}
    old["notes"] = {("droplet_um" if k == "arc_diameter_um" else k): v for k, v in raw["notes"].items()}
    new = dict(raw)
    new["bead_width_um"] = new.pop("line_width_um")
    if "line_width_by_layers" in new:
        new["bead_width_by_layers"] = new.pop("line_width_by_layers")
    both = dict(raw, droplet_um=raw["arc_diameter_um"])                  # both names, the same value: accepted
    path = tmp_path / "SYNTH_table.json"
    path.write_text(json.dumps({"presets": {"old": old, "new": new, "both": both}}), encoding="utf-8")
    t = M.load_presets(str(path))
    assert t["new"] == t["old"] == t["both"] == raw
    from ajslice.multimat import resolve_profile
    a, _ = resolve_profile(f"{path}#old")
    b, _ = resolve_profile(f"{path}#new")
    assert dataclasses.replace(a, nozzle_um=0) == dataclasses.replace(b, nozzle_um=0)


@pytest.mark.tier0
def test_both_names_with_different_values_are_refused_naming_both():
    # 2026-12-13 (1.9): the arc diameter's earlier key and its new one, different, are no longer refused: the earlier
    # key's value is read (the alias layer's read rule: an earlier version changed it last) and noted once, naming both
    got = M.resolve_preset_aliases({"droplet_um": 30.0, "arc_diameter_um": 25.0}, "preset X")
    assert got == {"arc_diameter_um": 30.0}
    (note,) = [n for n in M.NAME_NOTES if n.startswith("preset X gives two values")]           # said once
    assert "25 µm as arc_diameter_um" in note and "30 µm as droplet_um" in note and "30 µm is used" in note
    with pytest.raises(PresetTableError) as e:
        M.resolve_preset_aliases({"line_width_by_layers": {"1": 56.3}, "bead_width_by_layers": {"1": 50.0}})
    assert "56.3" in str(e.value) and "50.0" in str(e.value)
    same = M.resolve_preset_aliases({"line_width_by_layers": {"1": 56.3}, "bead_width_by_layers": {1: 56.3}})
    assert same == {"line_width_by_layers": {"1": 56.3}}


@pytest.mark.tier0
def test_app_library_reads_every_name_and_writes_keys_1_8_3_reads(tmp_path):
    # 2026-12-13 (1.9): the table's own key for the arc diameter is arc_diameter_um; the earlier key is read as it
    # (a file of an earlier version).  While `WRITE_EARLIER_KEY` holds, a saved entry carries the earlier key alone:
    # 1.8.3's preset check refuses any key it does not know (the keys below are 1.8.3's)
    from ajslice.gui.presets_page import PresetLibrary, validate_entry
    raw = json.loads(Path(M._DEFAULT_PRESET_FILE).read_text(encoding="utf-8"))["presets"]["300-LFP"]
    new = {("bead_width_um" if k == "line_width_um" else k): v for k, v in raw.items()}
    old = {("droplet_um" if k == "arc_diameter_um" else k): v for k, v in raw.items()}
    validate_entry(new, "SYNTH")                                         # the new names are preset fields
    validate_entry(old, "SYNTH")                                         # the earlier key is read as its field
    validate_entry(dict(raw, droplet_um=20.0), "SYNTH")                  # two values: the earlier key's is read
    v183 = {M.record_key(f) for f in M._PRESET_FIELDS} | {"label", "notes", "calibration"}
    for name, entry in (("new", new), ("old", old)):
        src = tmp_path / f"SYNTH_{name}_names.json"
        src.write_text(json.dumps({"presets": {f"SYNTH-{name}": entry}}), encoding="utf-8")
        lib = PresetLibrary(tmp_path / f"lib_{name}", register=False)
        (info,) = lib.import_file(src)
        saved = json.loads(Path(info.path).read_text(encoding="utf-8"))["entry"]
        assert saved["droplet_um"] == raw["arc_diameter_um"] and saved["line_width_um"] == raw["line_width_um"]
        assert set(saved) <= v183 and set(saved["notes"]) <= v183 and "arc_diameter_um" not in saved
        assert info.entry == lib.user_presets()[0].entry == M.resolve_preset_aliases(saved)   # read back: the same


# --------------------------------------------------------------------------- #
# the command line: old and new flags, the help, the header
# --------------------------------------------------------------------------- #
def _lsp_files(d: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted(d.glob("*.lsp"))}


@pytest.mark.parametrize("preset", PRESETS)
def test_old_and_new_flags_write_identical_files(preset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runs = {}
    for style, flag, flags in (("old", "--droplet", "--droplets"), ("new", "--arc-diameter", "--arc-diameters")):
        out = tmp_path / style
        assert main(["slice", str(PILLAR)] + _typed(preset, flag) + ["--bands", "2", flags, "30,27",
                                                                     "--summary-json", "--out", str(out)]) == 0
        runs[style] = out
    a, b = _lsp_files(runs["old"]), _lsp_files(runs["new"])
    assert sum(n.endswith(("_B1.lsp", "_B2.lsp")) for n in a) == 2 and a == b
    sa, sb = (json.loads(next(runs[s].glob("*_summary.json")).read_text(encoding="utf-8")) for s in ("old", "new"))
    clocks = ("timings_s", "estimate")                       # seconds measured on this machine, never compared
    assert {k: v for k, v in sa.items() if k not in clocks} == {k: v for k, v in sb.items() if k not in clocks}


@pytest.mark.parametrize("preset", PRESETS)
def test_lsp_header_names_the_arc_diameter_and_the_bead_width(preset, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["slice", str(PILLAR)] + _typed(preset) + ["--bands", "2", "--arc-diameters", "30,27",
                                                         "--out", str(tmp_path / "o")]) == 0
    files = sorted((tmp_path / "o").glob("*_B?.lsp"))
    assert [f.name[-7:] for f in files] == ["_B1.lsp", "_B2.lsp"]
    for f, arc in zip(files, ("30.0", "27.0")):
        text = f.read_text(encoding="ascii")
        head = [ln for ln in text.splitlines() if ln.startswith(";")]
        h = "\n".join(head)
        assert f"| arc diameter {arc} um (the circle the toolpath draws) |" in h
        if preset == "300-LFP":
            assert ";   bead width 56.3 um; by layers 1: 56.3, 10: 104, 25: 133, 50: 162 um" in h
        else:
            assert ";   bead width 55 um (one trace as printed" in h
        assert "D/2 clamped to [arc diameter / 2, 3 x arc diameter / 2]" in h
        assert "arc diameter this band" in h and "| droplet" not in h
    assert "x band arc diameter 27/30 = 0.900" in files[1].read_text(encoding="ascii")


@pytest.mark.tier0
def test_cli_help_names_the_toolpath_circle_and_keeps_the_old_flags():
    sub = build_parser()._subparsers._group_actions[0].choices
    import re
    for cmd in ("slice", "optimize", "explain", "estimate"):
        h = " ".join(sub[cmd].format_help().split())
        assert re.search(r"--arc-diameter(?:\s+\S+)?,\s+--droplet\b", h) and "the circle the toolpath draws" in h, cmd
        assert "--droplet is its old name" in h and "--deposit-from-bead-width" in h, cmd
    h = " ".join(sub["slice"].format_help().split())
    assert re.search(r"--arc-diameters(?:\s+\S+)?,\s+--droplets\b", h) and "--droplets is its old name" in h
    ns = build_parser().parse_args(["params", "--droplet", "28"])
    assert ns.droplet == 28.0 and ns.deposit_from_bead_width is False
    ns = build_parser().parse_args(["params", "--arc-diameter", "28", "--deposit-from-bead-width"])
    assert ns.droplet == 28.0 and ns.deposit_from_bead_width is True


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_params_reports_the_switch_only_when_given(preset, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["params"] + _typed(preset)) == 0
    out = capsys.readouterr()
    d = json.loads(out.out[: out.out.rindex("}") + 1])
    assert d["deposit_from_bead_width"] is False and d["pillar_max_diam_mm"] == pytest.approx(0.12)
    bead = ("bead width 56.3 µm (by layers 1: 56.3, 10: 104" if preset == "300-LFP" else "bead width 55 µm, layer")
    assert "arc diameter 30 µm" in out.out and bead in out.out
    assert main(["params"] + _typed(preset) + ["--deposit-from-bead-width"]) == 0
    d = json.loads((o := capsys.readouterr().out)[: o.rindex("}") + 1])
    w = 0.0563 if preset == "300-LFP" else 0.055
    assert d["deposit_from_bead_width"] is True and d["pillar_max_diam_mm"] == pytest.approx(4 * w)


@pytest.mark.tier0
def test_batch_refuses_the_switch_it_cannot_pass_on(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["batch", str(PILLAR), "--mode", "slice", "--deposit-from-bead-width", "--out", str(tmp_path / "b")]) == 2
    assert "--deposit-from-bead-width" in capsys.readouterr().err
