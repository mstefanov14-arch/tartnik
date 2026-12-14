"""Tartnik 1.9: the arc diameter's field is `arc_diameter_um` inside the program and in the preset table; its earlier
name is read wherever values come in, and the files a run writes keep the earlier key (the alias layer,
`ajslice.model`: `OLD_ARC_KEY`, `read_old_names`, `record_dict`).

Asserted here, at preset 300-LFP and at preset 300:
* the profile takes the earlier name (keyword argument, `user_supplied`, `preset_notes`) and holds the new one;
* an old preset table, an old saved preset and an old project's profile load to the same profile and the same file;
* the written records (the profile block, the `.lsp` header's names, a design plan) carry the earlier key, and a
  reader takes a record of either version;
* while `WRITE_EARLIER_KEY` holds (1.9), what 1.9 saves for 1.8.3 to read back carries the earlier key too (a
  project: both keys; a preset entry: the earlier key alone, the only one 1.8.3's preset check takes) and reads back
  the same; two different values read as the earlier key's, noted once.
Every mesh and table here is SYNTHETIC (built in the test from the shipped table).
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest

from ajslice import model as M
from ajslice.model import OLD_ARC_KEY, ProcessProfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PRESETS = [pytest.param("300-LFP", id="p300LFP"), pytest.param("300", id="p300")]
#: the three values typed at preset 300 (test inputs, as the other 1.9 tests type them)
TYPED_300 = {"layer_height_um": 2.0, "critical_angle_deg": 40.0}


def _typed(preset: str) -> dict:
    return dict(TYPED_300) if preset == "300" else {}


def _key(preset: str):
    return int(preset) if preset.isdigit() else preset


def _old_entry(entry: dict) -> dict:
    """A preset entry as an earlier version wrote it: the arc diameter under its earlier key, its note too."""
    out = {(OLD_ARC_KEY if k == "arc_diameter_um" else k): v for k, v in entry.items()}
    if isinstance(out.get("notes"), dict):
        out["notes"] = {(OLD_ARC_KEY if k == "arc_diameter_um" else k): v for k, v in out["notes"].items()}
    return out


def _shipped() -> dict:
    return json.loads(Path(M._DEFAULT_PRESET_FILE).read_text(encoding="utf-8"))["presets"]


# --------------------------------------------------------------------------- #
# the profile
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_the_profile_takes_the_earlier_name_and_holds_the_new_one(preset, monkeypatch):
    # 2026-12-13 (1.9): the notes are counted in a list of this test's own. `NAME_NOTES` is one list for the whole
    # process, and test_v19_arc_bead (run earlier in the same process by the fast tier and the quick selection) leaves
    # a note with the same two values ("preset X gives two values …"), which this count found too (2, not 1). The
    # check is the same: one note, for the profile below.
    monkeypatch.setattr(M, "NAME_NOTES", [])
    monkeypatch.setattr(M, "_NAME_NOTES_TAKEN", [0])
    key = _key(preset)
    new = ProcessProfile.from_nozzle(key, arc_diameter_um=28.0, **_typed(preset))
    old = ProcessProfile.from_nozzle(key, **{OLD_ARC_KEY: 28.0}, **_typed(preset))
    assert old == new and old.arc_diameter_um == 28.0 and "arc_diameter_um" in old.user_supplied
    assert OLD_ARC_KEY not in old.user_supplied and OLD_ARC_KEY not in dataclasses.asdict(old)
    assert ProcessProfile.from_nozzle(key, user_supplied=(OLD_ARC_KEY,)).user_supplied == ("arc_diameter_um",)
    p = ProcessProfile(nozzle_um=key, user_supplied=(OLD_ARC_KEY,), preset_notes={OLD_ARC_KEY: "SYNTH note"},
                       **{OLD_ARC_KEY: 12.0})
    assert p.arc_diameter_um == 12.0 and p.user_supplied == ("arc_diameter_um",)
    assert p.preset_notes == {"arc_diameter_um": "SYNTH note"}
    assert getattr(p, OLD_ARC_KEY) == 12.0                          # read under the earlier name (not a field)
    assert dataclasses.replace(p, arc_diameter_um=20.0).arc_diameter_um == 20.0
    # 2026-12-13 (1.9): two different values are no longer refused: the earlier key's is read and noted once
    assert ProcessProfile(arc_diameter_um=25.0, **{OLD_ARC_KEY: 30.0}).arc_diameter_um == 30.0
    assert sum("25 µm as arc_diameter_um and 30 µm as droplet_um" in n for n in M.NAME_NOTES) == 1   # said once
    assert ProcessProfile(arc_diameter_um=30.0, **{OLD_ARC_KEY: 30.0}).arc_diameter_um == 30.0   # the same value


# --------------------------------------------------------------------------- #
# old presets, saved presets and projects
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_an_old_preset_table_loads_and_draws_the_same_file(preset, tmp_path):
    from ajslice.generators import pillar_grid
    from ajslice.lisp.emit import emit_lisp
    from ajslice.multimat import resolve_profile
    raw = _shipped()
    old_path, new_path = tmp_path / "SYNTH_old_table.json", tmp_path / "SYNTH_new_table.json"
    old_path.write_text(json.dumps({"presets": {k: _old_entry(v) for k, v in raw.items()}}), encoding="utf-8")
    new_path.write_text(json.dumps({"presets": raw}), encoding="utf-8")
    assert M.load_presets(str(old_path)) == M.load_presets(str(new_path)) == M.load_presets()
    assert list(M.load_presets(str(old_path))[_key(preset)]) == list(raw[preset])     # each key in its place
    a, _ = resolve_profile(f"{old_path}#{preset}", _typed(preset) or None)
    b, _ = resolve_profile(f"{new_path}#{preset}", _typed(preset) or None)
    assert a == b
    files = []
    for prof, d in ((a, "old"), (b, "new")):
        plan = pillar_grid(prof, 6, 0.3, 1, col_angles_deg=[90.0, 70.0])
        files.append(Path(emit_lisp(plan, tmp_path / d, name="SYNTH_GRID").path).read_bytes())
    assert files[0] == files[1] and b"arc diameter (droplet_um) =" in files[0]


@pytest.mark.tier0
def test_an_old_saved_preset_reads_its_fields(tmp_path):
    from ajslice.gui import presets_page as PG
    entry = dict(_shipped()["300-LFP"], label="SYNTH preset of an earlier version")
    lib_dir = tmp_path / "lib"
    lib = PG.PresetLibrary(lib_dir, register=False)
    lib.dir.mkdir(parents=True, exist_ok=True)
    doc = {"schema": PG.PRESET_SCHEMA, "id": "SYNTH-old_v01", "entry": _old_entry(entry),
           "user_fields": [OLD_ARC_KEY], "source": {}, "based_on": None}
    (lib.dir / "SYNTH-old_v01.json").write_text(json.dumps(doc), encoding="utf-8")
    (info,) = [i for i in lib.user_presets() if i.id == "SYNTH-old_v01"]
    assert info.entry["arc_diameter_um"] == entry["arc_diameter_um"] and OLD_ARC_KEY not in info.entry
    assert info.user_fields == ["arc_diameter_um"]
    assert PG.provenance(info.entry, "arc_diameter_um", info.user_fields)[0] == "yours"
    assert PG.entry_hash(doc["entry"]) == PG.entry_hash(entry)          # the same values, whatever the key's name


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_an_old_project_profile_reads_as_the_same_profile(preset):
    from ajslice.gui.project import profile_from_dict, profile_to_dict
    p = ProcessProfile.from_nozzle(_key(preset), arc_diameter_um=26.0, **_typed(preset))
    saved = profile_to_dict(p)
    # 2026-12-13 (1.9): a project writes both names with one value (`saved_profile`), the names it lists the earlier
    assert saved["arc_diameter_um"] == saved[OLD_ARC_KEY] == 26.0 and "arc_diameter_um" not in saved["user_supplied"]
    old = M.record_dict(M.profile_asdict(p))                                    # as an earlier version saved it
    assert OLD_ARC_KEY in old and OLD_ARC_KEY in old["user_supplied"] and "arc_diameter_um" not in old
    assert profile_from_dict(old) == profile_from_dict(saved) == p
    from ajslice.multimat import user_values
    assert user_values({OLD_ARC_KEY: 26.0}) == user_values({"arc_diameter_um": 26.0}) == {"arc_diameter_um": 26.0}


# --------------------------------------------------------------------------- #
# what a run writes keeps the earlier key
# --------------------------------------------------------------------------- #
@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_written_records_keep_the_earlier_key_and_readers_take_both(preset):
    p = ProcessProfile.from_nozzle(_key(preset), arc_diameter_um=30.0, **_typed(preset))
    d = M.profile_asdict(p)
    rec = M.record_dict(d)
    assert list(rec) == [OLD_ARC_KEY if k == "arc_diameter_um" else k for k in d]          # in its place
    assert OLD_ARC_KEY in rec["user_supplied"] and "arc_diameter_um" not in rec["user_supplied"]
    assert OLD_ARC_KEY in rec["preset_notes"] and "arc_diameter_um" not in rec["preset_notes"]
    assert M.read_record_value(rec, "arc_diameter_um") == M.read_record_value(d, "arc_diameter_um") == 30.0
    named = p.provenance_lines(named=True) + p.provenance_lines()
    assert not any("arc_diameter_um" in ln for ln in named)
    from ajslice.records import profile_note
    assert profile_note(rec) == profile_note(p) and "droplet 30 um (yours)" in profile_note(rec)
    from ajslice.optimize.candidates import _profile_from_doc, _profile_record
    doc = json.loads(json.dumps(_profile_record(p)))
    assert OLD_ARC_KEY in doc and "arc_diameter_um" not in doc and "arc_diameter_um" not in json.dumps(doc)
    assert _profile_from_doc(doc) == p


# --------------------------------------------------------------------------- #
# the app's Settings and an old project's settings
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_settings_take_an_old_projects_values(app):
    from ajslice.gui import settings as S
    from ajslice.gui.undo import apply_settings_state, settings_state
    s = S.SettingsPanel(nozzle=300)
    s.set_values({OLD_ARC_KEY: 27.0, "layer_height_um": 2.0, "critical_angle_deg": 40.0})
    assert s.state().prof.arc_diameter_um == 27.0
    st = settings_state(s)
    assert st["values"]["arc_diameter_um"] == 27.0 and OLD_ARC_KEY not in st["values"]   # held: the new name
    from ajslice.gui.project import saved_settings                         # a project saves it under both names
    assert saved_settings(st)["values"]["arc_diameter_um"] == saved_settings(st)["values"][OLD_ARC_KEY] == 27.0
    old = dict(st, values={(OLD_ARC_KEY if k == "arc_diameter_um" else k): (24.0 if k == "arc_diameter_um" else v)
                           for k, v in st["values"].items()})
    q = S.SettingsPanel(nozzle=300)
    apply_settings_state(q, old)
    assert q.state().prof.arc_diameter_um == 24.0


# --------------------------------------------------------------------------- #
# 1.9 writes the earlier key too, for 1.8.3 (`WRITE_EARLIER_KEY`); the read rule when the two differ
# --------------------------------------------------------------------------- #
#: what 1.8.3's preset check takes in an entry: its loader's fields (the arc diameter under its earlier key) + these
V183_PRESET_KEYS = {M.record_key(f) for f in M._PRESET_FIELDS} | {"label", "notes", "calibration"}


@pytest.mark.tier0
def test_1_9_still_writes_the_earlier_key():
    """The reminder: 1.9 writes the arc diameter's earlier key as well, so that 1.8.3 and earlier read back what 1.9
    saves.  The release after 1.9 writes arc_diameter_um alone: it removes `model.WRITE_EARLIER_KEY` and the branches
    that read it, and this test fails until it is updated with them."""
    assert M.WRITE_EARLIER_KEY is True, "the release after 1.9 writes arc_diameter_um only: update this test"
    assert M.saved_profile({"arc_diameter_um": 30.0, "user_supplied": ["arc_diameter_um"]}) == \
        {"arc_diameter_um": 30.0, OLD_ARC_KEY: 30.0, "user_supplied": [OLD_ARC_KEY]}
    assert M.saved_preset_entry({"label": "SYNTH", "arc_diameter_um": 30.0, "notes": {"arc_diameter_um": "SYNTH"}}) \
        == {"label": "SYNTH", OLD_ARC_KEY: 30.0, "notes": {OLD_ARC_KEY: "SYNTH"}}
    assert M.saved_field_names(["arc_diameter_um", "critical_angle_deg"]) == \
        ["arc_diameter_um", OLD_ARC_KEY, "critical_angle_deg"]


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_a_saved_preset_and_table_round_trip_and_keep_to_1_8_3s_keys(preset, tmp_path):
    from ajslice.gui import presets_page as PG
    lib = PG.PresetLibrary(tmp_path / "lib", register=False)
    info = lib.duplicate(_key(preset), {"arc_diameter_um": 28.0}, family="SYNTH-arc")
    doc = json.loads(Path(info.path).read_text(encoding="utf-8"))
    assert doc["entry"][OLD_ARC_KEY] == 28.0 and set(doc["entry"]) <= V183_PRESET_KEYS
    assert set(doc["entry"]["notes"]) <= V183_PRESET_KEYS and set(doc["user_fields"]) == {"arc_diameter_um", OLD_ARC_KEY}
    (back,) = lib.user_presets()
    assert back.entry == info.entry and back.entry["arc_diameter_um"] == 28.0 and back.user_fields == ["arc_diameter_um"]
    table = lib.export_table([info.id], tmp_path / "SYNTH_table.json")
    raw = json.loads(table.read_text(encoding="utf-8"))["presets"]
    assert all(set(e) <= V183_PRESET_KEYS for e in raw.values())                  # every row, the built-ins too
    assert M.load_presets(str(table))[info.id] == info.entry
    assert {k: v for k, v in M.load_presets(str(table)).items() if k != info.id} == M.load_presets()


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_a_project_profile_round_trips_and_reads_in_1_8_3s_way(preset):
    from ajslice.gui.project import profile_from_dict, profile_to_dict
    p = ProcessProfile.from_nozzle(_key(preset), arc_diameter_um=26.0, **_typed(preset))
    saved = json.loads(json.dumps(profile_to_dict(p)))
    assert profile_from_dict(saved) == p                                          # 1.9 reads back the same
    v183 = {M.record_key(f.name) for f in dataclasses.fields(ProcessProfile)}      # 1.8.3 keeps its own fields only
    kept = {k: v for k, v in saved.items() if k in v183}
    assert kept[OLD_ARC_KEY] == 26.0 and kept == M.record_dict(json.loads(json.dumps(M.profile_asdict(p))))


@pytest.mark.tier0
def test_two_different_values_read_as_the_earlier_keys_noted_once():
    from ajslice.gui.project import profile_from_dict, profile_to_dict
    p = ProcessProfile.from_nozzle(300, arc_diameter_um=27.0, **TYPED_300)
    stale = dict(profile_to_dict(p), **{OLD_ARC_KEY: 23.0})       # changed by something that knows the earlier key
    M.take_name_notes()
    assert profile_from_dict(stale).arc_diameter_um == profile_from_dict(stale).arc_diameter_um == 23.0
    (note,) = M.take_name_notes()                                                 # read twice: said once
    assert note == ("The project's profile gives two values for the arc diameter: 27 µm as arc_diameter_um and 23 µm "
                    "as droplet_um, the name 1.8.3 and earlier write — 23 µm is used, since only something made for an "
                    "earlier version changes one without the other")
    assert M.take_name_notes() == []
