"""
1.9 (ledger row A4): ink records by class in the app — Presets & inks › Inks.

The built-in ink records (one per packaged preset, read only) stand above the user's; *Add an ink…*, *Edit…* /
*View…* and *Copy to edit* open the record form, whose fields are grouped as *needed to slice* / *has a default —
changes the output* / *used by the models only*.  Accept when: an ink added in the app survives a restart (a new
library over the same folder); a record missing a needed field is refused with the field named (nothing written);
built-in rows are read only and the form offers Copy to edit; Settings › Ink reads the selected record and stays
editable for the session; the electrode metrics read the same values as when the numbers are typed; the form follows
the app's text rules.  Every case runs at preset 300-LFP and at preset 300.

SYNTHETIC inputs only: ink ids start SYNTH; every material value is made up here.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("shapely")

from ajslice import inks as I  # noqa: E402
from ajslice.gui import presets_page as PG  # noqa: E402
from ajslice.model import NOZZLE_PRESETS  # noqa: E402

from .test_gui_app import pump, qapp, settle, wait, win  # noqa: E402,F401
from .test_v11_g4 import _generate_pad  # noqa: E402

PRESETS = [pytest.param("300-LFP", id="p300-LFP"), pytest.param("300", id="p300")]


def _entry(pid: str) -> dict:
    return dict(NOZZLE_PRESETS[int(pid) if pid.isdigit() else pid])


def _snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(Path(root).rglob("*")) if p.is_file()}


def _sheet(win):
    sh = win.open_presets("inks")
    pump(0.05)
    return sh


def _type(field, text: str) -> None:
    """Type into a NumberField of Settings › Ink as the user does."""
    field.setText(text)
    field.textEdited.emit(text)
    field.editingFinished.emit()
    pump(0.05)


# --------------------------------------------------------------------------- acceptance 1
@pytest.mark.parametrize("pid", PRESETS)
def test_an_ink_added_in_the_app_survives_a_restart(win, pid):
    sh = _sheet(win)
    assert sh.builtin_model.rowCount() == len(I.builtin_records()) and sh.ink_table.rowCount() == 0
    sh.b_ink_add.click()                                          # Add an ink…: the form, on the header's preset
    assert not sh.ink_form_scroll.isHidden() and sh.ink_browse.isHidden()
    assert [t.text() for t in sh.if_group_titles.values()] == ["NEEDED TO SLICE", "HAS A DEFAULT — CHANGES THE OUTPUT",
                                                               "USED BY THE MODELS ONLY"]
    sh.cancel_ink_form()
    sh.new_ink_record(pid)
    assert sh.ink_form_values()["preset"] == pid
    assert sh.if_fields["arc_diameter_um"].value() == _entry(pid)["arc_diameter_um"]          # the preset's values fill it
    sh.set_ink_form(ink_id="SYNTH-AG-1", name="SYNTH silver (made-up)", dried_density_g_cm3=2.0, solids_fraction=0.5,
                    notes="SYNTHETIC", **{"class": "metal"})
    rec = sh.save_ink_form()
    assert rec is not None and (rec.cls, rec.preset) == ("metal", pid)                # no process value changed
    assert sh.ink_form_scroll.isHidden() and sh.ink_table.rowCount() == 1
    again = PG.InkLibrary(win.inks.root)                                              # the restart: a new library
    r = again.record("SYNTH-AG-1")
    assert (r.name, r.cls, r.preset, r.notes) == ("SYNTH silver (made-up)", "metal", pid, "SYNTHETIC")
    assert r.values == {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "active_fraction": None}
    assert again.incomplete(r, lambda p: _entry(p) if p == pid else None) == []
    # the header and Settings › Ink offer it, then the built-in inks
    win._g4_fill_ink_menu()
    texts = [a.text() for a in win.ink_menu.actions()]
    assert "SYNTH-AG-1" in texts and f"{pid}   · built-in" in texts
    assert win.ink_combo.findData("SYNTH-AG-1") > 0 and win.ink_combo.findData(pid) > 0
    # a process value changed in the form: the next version of a preset named after the ink; the base stays as it is
    base_lh = _entry(pid)["layer_height_um"]
    assert sh.open_ink_form("SYNTH-AG-1") and sh.if_id.isReadOnly()
    sh.set_ink_form(layer_height_um=3.0)
    rec = sh.save_ink_form()
    assert rec is not None and rec.preset == "SYNTH-AG-1_v01"
    made = win.presets.get("SYNTH-AG-1_v01")
    assert made is not None and made.kind == "user" and made.entry["layer_height_um"] == 3.0
    assert made.entry["arc_diameter_um"] == _entry(pid)["arc_diameter_um"] and _entry(pid)["layer_height_um"] == base_lh
    assert win.settings.preset_combo.findData("SYNTH-AG-1_v01") >= 0                 # the header's list has it
    assert PG.InkLibrary(win.inks.root).record("SYNTH-AG-1").preset == "SYNTH-AG-1_v01"


# --------------------------------------------------------------------------- acceptance 2
@pytest.mark.parametrize("pid", PRESETS)
def test_the_form_refuses_a_record_missing_a_needed_field_naming_it(win, pid):
    sh = _sheet(win)
    root = win.inks.root
    before = _snapshot(root)
    for key, name, _u, _w in I.NEEDED_TO_SLICE:
        sh.new_ink_record(pid)
        sh.set_ink_form(ink_id="SYNTH-CER-1", name="SYNTH ceramic (made-up)", **{"class": "ceramic", key: None})
        assert sh.save_ink_form() is None
        assert f"Not saved: ink SYNTH-CER-1 › {name.lower()}: missing — needed to slice" == sh.if_msg.text()
        assert not sh.ink_form_scroll.isHidden()                                     # the form stays open
        sh.cancel_ink_form()
    for kw, words in (({"class": ""}, "class: missing"), ({"ink_id": ""}, "ink ID: missing"),
                      ({"name": ""}, "name: missing"), ({"ink_id": "300-LFP"}, "a built-in ink has this ID")):
        sh.new_ink_record(pid)
        sh.set_ink_form(**{"ink_id": "SYNTH-CER-1", "name": "SYNTH ceramic", "class": "ceramic", **kw})
        assert sh.save_ink_form() is None and words in sh.if_msg.text()
        sh.cancel_ink_form()
    assert _snapshot(root) == before and win.inks.ink_ids() == []                   # nothing written, no preset


# --------------------------------------------------------------------------- acceptance 3
@pytest.mark.parametrize("pid", PRESETS)
def test_built_in_rows_are_read_only_and_the_form_offers_copy_to_edit(win, pid):
    from PySide6.QtWidgets import QAbstractItemView
    sh = _sheet(win)
    root = win.inks.root
    assert sh.builtin_table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    assert sh.select_builtin(pid)
    assert not sh.b_ink_del.isEnabled() and sh.b_ink_open.text() == "View…" and sh.b_ink_copy.isEnabled()
    assert sh.delete_ink(pid) is None and win.inks.is_builtin(pid)
    sh.b_ink_open.click()                                                             # View…: the form, read only
    assert sh.b_if_save.isHidden() and not sh.b_if_copy.isHidden() and sh.b_if_cancel.text() == "Close"
    assert not sh.if_fields["arc_diameter_um"].isEnabled() and not sh.if_class.isEnabled() and sh.if_name.isReadOnly()
    assert sh.if_fields["arc_diameter_um"].value() == _entry(pid)["arc_diameter_um"]
    assert sh.if_class.currentData() == ("composite" if pid == "300-LFP" else "")
    assert sh.if_class_tag.text() == ("ASSUMED" if pid == "300-LFP" else "MISSING")
    before = _snapshot(root)
    assert sh.save_ink_form() is None and _snapshot(root) == before                   # nothing to save, nothing written
    sh.b_if_copy.click()                                                              # Copy to edit
    v = sh.ink_form_values()
    assert sh.if_id.text() == f"{pid}-copy" and not sh.if_id.isReadOnly() and sh.b_if_copy.isHidden()
    assert (v["preset"], v["class"]) == (pid, "composite" if pid == "300-LFP" else "")
    sh.set_ink_form(ink_id="SYNTH-COPY-1", **{"class": "polymer"})
    rec = sh.save_ink_form()
    assert rec is not None and (rec.preset, rec.cls) == (pid, "polymer")
    b = win.inks.record(pid)
    assert b.builtin and b.cls == ("composite" if pid == "300-LFP" else "")         # the built-in is as it was
    doc = json.loads(win.inks.path.read_text(encoding="utf-8"))
    assert [d["ink_id"] for d in doc["inks"]] == ["SYNTH-COPY-1"]                     # built-ins are never stored


# --------------------------------------------------------------------------- Settings › Ink and the electrode card
@pytest.mark.parametrize("pid", PRESETS)
def test_settings_ink_reads_the_selected_record_and_the_metrics_read_the_same_values(win, pid):
    from ajslice.electrode import electrode_metrics
    win.inks.add_record({"ink_id": "SYNTH-AG-1", "name": "SYNTH silver (made-up)", "class": "metal", "preset": pid,
                         "values": {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5}}, _entry(pid))
    sh = _sheet(win)
    sh.refresh_inks()
    sh.use_ink("SYNTH-AG-1")
    sh.close_sheet()
    st = win.settings
    assert win.current_ink_id() == "SYNTH-AG-1"
    assert st.ink() == {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "name": "SYNTH-AG-1"}
    _generate_pad(win)
    card = win.inspector.electrode
    typed = {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5, "name": "SYNTH-AG-1"}
    ref = electrode_metrics(win.ps.plan, win.ps.plan.profile, ink=typed)               # the same numbers, typed
    assert wait(lambda: card.metrics is not None and card.metrics.get("areal_loading_mg_cm2") is not None, 60)
    assert card.metrics["areal_loading_mg_cm2"] == pytest.approx(ref["areal_loading_mg_cm2"], rel=0, abs=0)
    # a value typed in Settings › Ink goes to the record of yours, as before
    _type(st._ink_fields["solids_fraction"], "0.25")
    assert PG.InkLibrary(win.inks.root).values("SYNTH-AG-1")["solids_fraction"] == 0.25
    # a built-in ink: its (empty) values fill Settings › Ink; typed values are for this session only
    before = _snapshot(win.inks.root)
    win.pick_ink(pid)
    assert win.current_ink_id() == pid and st.ink() == {"name": pid}
    _type(st._ink_fields["dried_density_g_cm3"], "2.5")
    assert st.ink()["dried_density_g_cm3"] == 2.5
    assert win.inks.values(pid) == {"dried_density_g_cm3": None, "solids_fraction": None, "active_fraction": None}
    assert "session only" in win._ink_note.text()
    after = _snapshot(win.inks.root)
    assert {k: v for k, v in after.items() if k != I.INK_STATE_FILE} == \
        {k: v for k, v in before.items() if k != I.INK_STATE_FILE}                   # only the header's choice moved


# --------------------------------------------------------------------------- an older ink table in the app's data
def test_an_older_ink_table_loads_in_the_app_and_its_rows_say_they_are_incomplete(tmp_path, qapp):
    from PySide6.QtWidgets import QWidget
    root = tmp_path / "data"
    root.mkdir()
    (root / I.INK_TABLE_FILE).write_text("ink_id,name,dried_density_g_cm3,solids_fraction,active_fraction,notes\r\n"
                                         "SYNTH-OLD-1,SYNTH old (made-up),2,0.5,,SYNTHETIC\r\n", encoding="utf-8")
    host = QWidget()
    host.resize(1600, 1000)
    sh = PG.PresetsSheet(host, presets=PG.PresetLibrary(root), inks=PG.InkLibrary(root), inks_csv=lambda: None,
                         current=lambda: "300-LFP", open_path=lambda *a: None, save_path=lambda *a: None,
                         toast=lambda *a, **k: None)
    sh.refresh()
    sh.open_tab("inks")
    assert sh.ink_table.rowCount() == 1 and "1 ink of the earlier ink table is now an ink record" in sh.ink_banner._text.text()
    assert sh.ink_msg.text() == "SYNTH-OLD-1: incomplete — class, process preset not set; Edit… sets them."
    assert sh.inks.values("SYNTH-OLD-1") == {"dried_density_g_cm3": 2.0, "solids_fraction": 0.5,
                                             "active_fraction": None}
    sh.open_ink_form("SYNTH-OLD-1")                                    # Edit… sets the class and the preset
    assert sh.ink_form_values()["preset"] == "300-LFP"                 # it starts on the header's preset
    sh.set_ink_form(preset="300", **{"class": "composite"})
    rec = sh.save_ink_form()
    assert rec is not None and (rec.cls, rec.preset) == ("composite", "300") and rec.values["solids_fraction"] == 0.5
    host.deleteLater()


# --------------------------------------------------------------------------- the text rules
def test_the_ink_form_follows_the_text_rules(win, tmp_path):
    from ajslice.gui import demo as _demo  # noqa: F401  (demo_g4 is read through the demo module)
    from ajslice.gui.demo_g4 import synthetic_registry
    from .test_v13_ui_text import check, top_levels, user_names
    synthetic_registry(win)                     # the registry folder set, as in the app's own Inks demo state
    sh = _sheet(win)
    names = None
    for step in ("browse", "view", "copy", "new"):
        if step == "browse":
            sh.select_builtin("300-LFP")
        elif step == "view":
            sh.open_ink_form("300")
        elif step == "copy":
            sh.copy_ink_record("300-LFP")
        else:
            sh.cancel_ink_form()
            sh.new_ink_record("300")
        pump(0.1)
        names = user_names(tmp_path, win)
        bad = check(top_levels(win), f"ink_form_{step}", "dark", names)
        assert not bad, "\n".join(bad)
