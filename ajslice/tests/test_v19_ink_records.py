"""
1.9 (ledger row A4): ink records by class — the library and the command line (Qt-free).

An ink record = id, name, class (polymer / metal / ceramic / composite), the id of its process preset and its material
values.  Accept when: an ink added survives a restart (a new library object over the same folder); a record missing a
needed field is refused with the field named; built-in rows are read only; older ink tables still load; the command
line lists and shows records and writes nothing; the electrode metrics read the same values as before; nothing in the
slicer reads an ink record.  Every case runs at preset 300-LFP and at preset 300.

SYNTHETIC inputs only: ink ids start SYNTH, every material value is made up here and named so.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

import pytest

from ajslice import inks as I
from ajslice.model import _PRESET_FIELDS, NOZZLE_PRESETS

PKG = Path(__file__).resolve().parents[1]
PRESETS = [pytest.param("300-LFP", id="p300-LFP"), pytest.param("300", id="p300")]
#: made-up material values (not an ink's): the same numbers typed by hand and stored in a record
SYNTH_VALUES = {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "active_fraction": None}


def _entry(pid: str) -> dict:
    return dict(NOZZLE_PRESETS[int(pid) if pid.isdigit() else pid])


def _rec(pid: str, **kw) -> dict:
    r = {"ink_id": "SYNTH-AG-1", "name": "SYNTH silver (made-up)", "class": "metal", "preset": pid,
         "values": dict(SYNTH_VALUES), "notes": "SYNTHETIC test record"}
    r.update(kw)
    return r


def _snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------- the field groups
@pytest.mark.tier0
def test_the_three_groups_hold_every_preset_value_once_and_the_material_values():
    keys = [k for _g, _t, fs in I.FIELD_GROUPS[:2] for k, *_ in fs]
    assert sorted(keys) == sorted(_PRESET_FIELDS) and len(keys) == len(set(keys))
    # needed to slice = what the preset loader refuses a preset without (its label aside)
    assert [k for k, *_ in I.NEEDED_TO_SLICE] == ["arc_diameter_um", "layer_height_um", "min_trace_um", "clearance_um"]
    from ajslice.electrode import INK_KEYS
    assert [k for k, *_ in I.MODELS_ONLY] == [*INK_KEYS, "active_fraction"] == list(I.MATERIAL_KEYS)
    # the names the user meets (A1): the arc diameter and the bead width
    assert I.NAMES["arc_diameter_um"] == "Arc diameter" and I.NAMES["line_width_um"] == "Bead width"
    assert I.NAMES["line_width_by_layers"] == "Bead width by layers"
    assert [t for _g, t, _f in I.FIELD_GROUPS] == ["Needed to slice", "Has a default — changes the output",
                                                    "Used by the models only"]


@pytest.mark.tier0
def test_nothing_that_slices_reads_an_ink_record_or_a_material_value():
    """The material values are the models' only, and no slicing module imports the ink records."""
    slicing = [PKG / "pipeline.py", PKG / "model.py", *(PKG / "slicer").rglob("*.py"), *(PKG / "lisp").rglob("*.py"),
               *(PKG / "rules").rglob("*.py"), *(PKG / "optimize").rglob("*.py")]
    pat = re.compile(r"dried_density|solids_fraction|active_fraction|ajslice\.inks|from \.+inks import|ink_records")
    # 1.9 (2026-12-13): the joint designs' words may name the ink the preset's label names (`inks.shipped_material`,
    # a text parse of the label: no record, no material value) — that one import, in that one module, is allowed
    words_only = re.compile(r"from \.\.inks import shipped_material$")
    hits = [f"{p.relative_to(PKG)}:{i}" for p in slicing for i, line in enumerate(p.read_text(encoding="utf-8")
                                                                                  .splitlines(), 1)
            if pat.search(line) and not (p.name == "joints.py" and words_only.search(line.strip()))]
    assert not hits, hits


# --------------------------------------------------------------------------- built-in records
@pytest.mark.tier0
def test_one_built_in_record_per_packaged_preset_with_no_material_value():
    table = json.loads((PKG / "config" / "nozzles.json").read_text(encoding="utf-8"))["presets"]
    recs = I.builtin_records()
    assert [r.ink_id for r in recs] == list(table) and [r.preset for r in recs] == list(table)
    for r in recs:
        assert r.builtin and r.values == {k: None for k in I.MATERIAL_KEYS}        # never a typical value
    by = {r.ink_id: r for r in recs}
    # the class only where the shipped preset names the material ([ASSUMED]); otherwise empty, the record incomplete
    assert by["300-LFP"].cls == by["300-NMC"].cls == "composite"
    assert "[ASSUMED]" in by["300-LFP"].class_note and "LFP" in by["300-LFP"].class_note
    assert by["300"].cls == by["150"].cls == "" and "[MISSING]" in by["300"].class_note


@pytest.mark.tier0
@pytest.mark.parametrize("pid", PRESETS)
def test_a_built_in_record_is_complete_only_with_a_class(tmp_path, pid):
    lib = I.InkLibrary(tmp_path)
    r = lib.record(pid)
    assert r is not None and r.builtin
    assert lib.incomplete(r) == ([] if pid == "300-LFP" else ["class"])
    assert not list(tmp_path.iterdir())                                       # reading writes nothing


# --------------------------------------------------------------------------- acceptance 1: survives a restart
@pytest.mark.tier0
@pytest.mark.parametrize("pid", PRESETS)
def test_an_ink_added_survives_a_restart(tmp_path, pid):
    lib = I.InkLibrary(tmp_path)
    lib.add_record(_rec(pid), _entry(pid))
    again = I.InkLibrary(tmp_path)                                            # a new library over the same folder
    r = again.record("SYNTH-AG-1")
    assert r is not None and not r.builtin
    assert (r.name, r.cls, r.preset, r.notes) == ("SYNTH silver (made-up)", "metal", pid, "SYNTHETIC test record")
    assert r.values == SYNTH_VALUES and again.incomplete(r) == []
    doc = json.loads((tmp_path / I.RECORDS_FILE).read_text(encoding="utf-8"))
    assert doc["schema"] == I.RECORDS_SCHEMA and [d["ink_id"] for d in doc["inks"]] == ["SYNTH-AG-1"]
    assert doc["inks"][0]["values"]["active_fraction"] is None                 # empty stays empty (null)
    assert sorted(p.name for p in tmp_path.iterdir()) == [I.RECORDS_FILE]      # written atomically: no temp left
    # the built-in records are listed first and never stored
    assert [x.ink_id for x in again.records()][-1] == "SYNTH-AG-1" and "300" not in [d["ink_id"] for d in doc["inks"]]


# --------------------------------------------------------------------------- acceptance 2: a needed field missing
NEEDED = [pytest.param(k, n.lower(), id=k) for k, n, _u, _w in I.NEEDED_TO_SLICE]


@pytest.mark.tier0
@pytest.mark.parametrize("pid", PRESETS)
@pytest.mark.parametrize("key,name", NEEDED)
def test_a_record_missing_a_value_needed_to_slice_is_refused_naming_it(tmp_path, pid, key, name):
    lib = I.InkLibrary(tmp_path)
    entry = _entry(pid)
    entry.pop(key)
    with pytest.raises(I.PresetError, match=rf"ink SYNTH-AG-1 › {name}: missing — needed to slice"):
        lib.add_record(_rec(pid), entry)
    assert not list(tmp_path.iterdir()) and lib.ink_ids() == []                # nothing written
    entry[key] = None
    with pytest.raises(I.PresetError, match=rf"› {name}: missing"):
        I.validate_record(_rec(pid), entry)


@pytest.mark.tier0
@pytest.mark.parametrize("pid", PRESETS)
@pytest.mark.parametrize("field,value,words", [
    pytest.param("class", "", "class: missing", id="class"),
    pytest.param("class", "metallic", "class: one of polymer, metal, ceramic, composite", id="class-unknown"),
    pytest.param("preset", "", "process preset: missing", id="preset"),
    pytest.param("name", " ", "name: missing", id="name"),
    pytest.param("ink_id", "", "ink ID: missing", id="id"),
    pytest.param("ink_id", "SYNTH AG", "ink ID: letters, digits", id="id-space"),
    pytest.param("ink_id", "300-LFP", "ink ID: a built-in ink has this ID", id="id-builtin"),
])
def test_a_record_missing_its_class_preset_name_or_id_is_refused_naming_it(tmp_path, pid, field, value, words):
    lib = I.InkLibrary(tmp_path)
    with pytest.raises(I.PresetError, match=re.escape(words)):
        lib.add_record(_rec(pid, **{field: value}), _entry(pid))
    assert not list(tmp_path.iterdir())


@pytest.mark.tier0
@pytest.mark.parametrize("pid", PRESETS)
def test_a_preset_that_is_not_found_or_a_bad_material_value_is_refused(tmp_path, pid):
    lib = I.InkLibrary(tmp_path)
    with pytest.raises(I.PresetError, match=r"process preset SYNTH-NONE: not found"):
        lib.add_record(_rec("SYNTH-NONE"), None)
    with pytest.raises(I.PresetError, match=r"solids fraction: between 0.001 and 1"):
        lib.add_record(_rec(pid, values={"solids_fraction": 1.5}), _entry(pid))
    lib.add_record(_rec(pid), _entry(pid))
    with pytest.raises(I.PresetError, match=r"already one of your inks"):
        lib.add_record(_rec(pid), _entry(pid))
    assert lib.ink_ids() == ["SYNTH-AG-1"]


@pytest.mark.tier0
def test_the_preset_check_names_a_missing_needed_value_in_the_users_words():
    pytest.importorskip("PySide6")
    from ajslice.gui import presets_page as PG
    assert sorted(k for k in PG.REQUIRED if k != "label") == sorted(k for k, *_ in I.NEEDED_TO_SLICE)
    assert I.INK_ID_RE.pattern == PG.ID_RE.pattern and I.PRESET_FILE_SCHEMA == PG.PRESET_SCHEMA
    assert PG.PresetError is I.PresetError and PG.InkLibrary is I.InkLibrary
    for pid in ("300-LFP", "300"):
        e = {k: v for k, v in _entry(pid).items() if k != "arc_diameter_um"}
        with pytest.raises(PG.PresetError, match=r"arc_diameter_um: missing — the arc diameter is needed to slice"):
            PG.validate_entry(e, f"SYNTH-{pid}")


# --------------------------------------------------------------------------- acceptance 3: built-in rows read only
@pytest.mark.tier0
@pytest.mark.parametrize("pid", PRESETS)
def test_built_in_records_are_read_only(tmp_path, pid):
    root = tmp_path / "data"
    lib = I.InkLibrary(root)
    lib.add_record(_rec(pid), _entry(pid))
    before = _snapshot(root)
    with pytest.raises(I.PresetError, match=r"a built-in ink is read only — Copy to edit"):
        lib.update_record(pid, _rec(pid, ink_id=pid), _entry(pid))
    with pytest.raises(I.PresetError, match=r"a built-in ink is read only"):
        lib.set_values(pid, {"dried_density_g_cm3": 2.0})
    with pytest.raises(I.PresetError, match=r"is a built-in ink"):
        lib.add_row(pid)
    bad = tmp_path / "in.csv"
    bad.write_text(f"ink_id,solids_fraction\n{pid},0.5\n", encoding="utf-8")
    with pytest.raises(I.PresetError, match=r"line 2: ink_id .* is a built-in ink"):
        lib.import_csv(bad)
    assert _snapshot(root) == before and lib.values(pid) == {k: None for k in I.MATERIAL_KEYS}
    # a record of yours is saved again (its id stays)
    lib.update_record("SYNTH-AG-1", _rec(pid, **{"class": "ceramic"}), _entry(pid))
    assert I.InkLibrary(root).record("SYNTH-AG-1").cls == "ceramic"


# --------------------------------------------------------------------------- older inks still load
INK_TABLE_183 = ("ink_id,name,dried_density_g_cm3,solids_fraction,active_fraction,notes\r\n"
                 "SYNTH-OLD-1,SYNTH old ink (made-up),2,0.5,,SYNTHETIC\r\n"
                 "SYNTH-OLD-2,,,,0.9,\r\n")


@pytest.mark.tier0
def test_an_ink_table_of_an_earlier_version_is_read_once_and_left_as_it_was(tmp_path):
    (tmp_path / I.INK_TABLE_FILE).write_text(INK_TABLE_183, encoding="utf-8", newline="")
    raw = (tmp_path / I.INK_TABLE_FILE).read_bytes()
    lib = I.InkLibrary(tmp_path)
    assert lib.ink_ids() == ["SYNTH-OLD-1", "SYNTH-OLD-2"]
    assert lib.migrated == "2 inks of the earlier ink table are now ink records — set their class and process preset."
    assert lib.values("SYNTH-OLD-1") == {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "active_fraction": None}
    assert lib.values("SYNTH-OLD-2")["active_fraction"] == 0.9
    r = lib.record("SYNTH-OLD-1")
    assert (r.cls, r.preset, lib.incomplete(r)) == ("", "", ["class", "process preset"])     # incomplete, not lost
    assert (tmp_path / I.INK_TABLE_FILE).read_bytes() == raw and (tmp_path / I.RECORDS_FILE).is_file()
    again = I.InkLibrary(tmp_path)                                            # once: the records file is read now
    assert again.migrated is None and again.rows() == lib.rows()
    again.delete_row(1)
    assert I.InkLibrary(tmp_path).ink_ids() == ["SYNTH-OLD-1"]                # never read from the old table again
    # the same CSV imports as it is (class and preset empty); a CSV with the new columns too
    other = I.InkLibrary(tmp_path / "other")
    assert other.import_csv(tmp_path / I.INK_TABLE_FILE) == (2, 0) and other.rows() == lib.rows()
    out = tmp_path / "out.csv"
    other.set_cell(0, "class", "Composite")
    other.export_csv(out)
    assert out.read_text(encoding="utf-8").splitlines()[0] == ",".join(I.INK_TABLE_COLUMNS)
    third = I.InkLibrary(tmp_path / "third")
    assert third.import_csv(out) == (2, 0) and third.record("SYNTH-OLD-1").cls == "composite"


@pytest.mark.tier0
@pytest.mark.parametrize("text", [pytest.param("{not json", id="broken"),
                                  pytest.param(json.dumps({"schema": "ajslice.ink_records/2", "inks": []}),
                                               id="newer")])
def test_a_records_file_that_cannot_be_read_is_never_written_over(tmp_path, text):
    p = tmp_path / I.RECORDS_FILE
    p.write_text(text, encoding="utf-8")
    lib = I.InkLibrary(tmp_path)
    assert lib.rows() == [] and lib.load_problems and "nothing is written over it" in lib.load_problems[0]
    with pytest.raises(I.PresetError, match=r"Not saved: ink_records.json"):
        lib.add_record(_rec("300-LFP"), _entry("300-LFP"))
    with pytest.raises(I.PresetError, match=r"Not saved"):
        lib.add_row("SYNTH-X")
    assert p.read_text(encoding="utf-8") == text


# --------------------------------------------------------------------------- the electrode metrics
@pytest.mark.tier0
@pytest.mark.parametrize("pid", PRESETS)
def test_the_electrode_metrics_read_the_same_values_from_a_record(tmp_path, pid):
    pytest.importorskip("shapely")
    from shapely.geometry import box
    from ajslice.electrode import electrode_metrics
    from ajslice.model import ProcessProfile
    from ajslice.optimize.contracts import SectionStack
    prof = ProcessProfile.from_nozzle(int(pid) if pid.isdigit() else pid)
    dz = prof.layer_height_mm
    stack = SectionStack(sections=[box(0, 0, 0.2, 0.2)] * 20, z_mm=[(k + 0.5) * dz for k in range(20)],
                         layer_height_mm=dz)
    lib = I.InkLibrary(tmp_path)
    lib.add_record(_rec(pid), _entry(pid))
    typed = {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "name": "SYNTH-AG-1"}
    a = electrode_metrics(stack, prof, ink=lib.ink_dict("SYNTH-AG-1"))
    b = electrode_metrics(stack, prof, ink=typed)
    assert a["areal_loading_mg_cm2"] is not None and a["areal_loading_mg_cm2"] == b["areal_loading_mg_cm2"]
    assert a["lines"] == b["lines"]
    # a built-in record has no material value: the loading stays [MISSING], never a typical value
    c = electrode_metrics(stack, prof, ink=lib.ink_dict(pid))
    assert c["areal_loading_mg_cm2"] is None and c["loading_status"].startswith("[MISSING]")


# --------------------------------------------------------------------------- the command line (read only)
def _cli(*args: str) -> tuple[int, str, str]:
    from ajslice.cli import main
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = main(list(args))
    return rc, out.getvalue(), err.getvalue()


@pytest.mark.tier0
@pytest.mark.parametrize("pid", PRESETS)
def test_the_command_line_lists_and_shows_ink_records_and_writes_nothing(tmp_path, pid):
    lib = I.InkLibrary(tmp_path)
    lib.add_record(_rec(pid), _entry(pid))
    (tmp_path / I.INK_TABLE_FILE).write_text(INK_TABLE_183, encoding="utf-8")   # an old table beside: not read again
    before = _snapshot(tmp_path)
    rc, out, _ = _cli("inks", "list", "--data", str(tmp_path))
    assert rc == 0 and "SYNTH-AG-1" in out and "300-LFP" in out and "composite [ASSUMED]" in out
    from ajslice.model import load_presets
    n_bi = len(load_presets())
    assert f"{n_bi + 1} ink record(s): {n_bi} built-in, 1 yours" in out and "SYNTH-OLD-1" not in out
    rc, out, _ = _cli("inks", "show", pid, "--data", str(tmp_path))
    assert rc == 0 and f"ink {pid} — built-in (read only)" in out and "needed to slice:" in out
    assert "arc diameter: 30 µm" in out and "used by the models only:" in out and "dried density: —" in out
    rc, out, _ = _cli("inks", "show", "SYNTH-AG-1", "--json", "--data", str(tmp_path))
    d = json.loads(out)
    assert rc == 0 and d["class"] == "metal" and d["preset"] == pid and d["incomplete"] == []
    assert d["preset_values"]["needed"]["droplet_um"] == _entry(pid)["arc_diameter_um"]   # printed: the earlier key
    assert d["preset_values"]["models"]["dried_density_g_cm3"] == 2.0
    rc, _out, err = _cli("inks", "show", "SYNTH-NONE", "--data", str(tmp_path))
    assert rc == 2 and "no ink 'SYNTH-NONE'" in err
    assert _snapshot(tmp_path) == before


@pytest.mark.tier0
def test_the_command_line_never_moves_an_older_table(tmp_path):
    (tmp_path / I.INK_TABLE_FILE).write_text(INK_TABLE_183, encoding="utf-8")
    before = _snapshot(tmp_path)
    rc, out, _ = _cli("inks", "list", "--json", "--data", str(tmp_path))
    d = json.loads(out)
    assert rc == 0 and [x["ink_id"] for x in d["inks"] if x["kind"] == "user"] == ["SYNTH-OLD-1", "SYNTH-OLD-2"]
    assert _snapshot(tmp_path) == before                                      # no records file made by a read
    ro = I.InkLibrary(tmp_path, write=False)
    with pytest.raises(I.PresetError, match="read only"):
        ro.add_row("SYNTH-X")
