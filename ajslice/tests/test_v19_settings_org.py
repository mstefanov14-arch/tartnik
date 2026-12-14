"""
1.9 (2026-12-13): the desktop app's settings organisation is "Tartnik" (`ajslice.gui.settings_org`), and the settings
kept under the earlier organisation name are carried over once.

Every store here is an ini file in pytest's tmp_path (`_open` is replaced): no test reads or writes a real user's
settings.  What is checked: the earlier settings are copied once and a second start copies nothing; settings saved
under the new name win; the earlier settings are never deleted or written; the app's settings (Prefs) and the
workspace's options both open the new store.
"""
from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QByteArray, QSettings  # noqa: E402

from ajslice.gui import settings_org as SO  # noqa: E402

INI = QSettings.Format.IniFormat


def _store(path) -> QSettings:
    return QSettings(str(path), INI)


def _write(path, values: dict) -> None:
    s = _store(path)
    for k, v in values.items():
        s.setValue(k, v)
    s.sync()


def _all(path) -> dict:
    s = _store(path)
    return {k: s.value(k) for k in s.allKeys()}


OLD_VALUES = {"ui/theme": "dark", "files/recent": '["a.stl"]', "workspace/zscale": 20,
              "window/geometry": QByteArray(b"\x01\x02\xff\x00")}


@pytest.fixture
def stores(tmp_path, monkeypatch):
    """`_open(org)` → an ini file per organisation in tmp_path; the once-per-process flag reset (a fresh start)."""
    paths = {SO.ORG: tmp_path / "new.ini", SO.OLD_ORG: tmp_path / "old.ini"}
    monkeypatch.setattr(SO, "_open", lambda org: _store(paths[org]))
    monkeypatch.setattr(SO, "_checked", False)
    return paths


def _start(monkeypatch) -> QSettings:
    """One start of the app: the flag as a new process has it, then the store the app opens."""
    monkeypatch.setattr(SO, "_checked", False)
    return SO.user_settings()


def test_the_names():
    assert (SO.ORG, SO.APP) == ("Tartnik", "ajslice")
    from ajslice.gui import window as W
    from ajslice.gui import workspace as WS
    assert (W.ORG, W.APP) == (SO.ORG, SO.APP) and (WS.SETTINGS_ORG, WS.SETTINGS_APP) == (SO.ORG, SO.APP)


def test_earlier_settings_are_copied_once_and_a_second_start_copies_nothing(stores, monkeypatch):
    _write(stores[SO.OLD_ORG], OLD_VALUES)
    old = _all(stores[SO.OLD_ORG])
    s = _start(monkeypatch)
    got = {k: s.value(k) for k in old}
    assert got == old                                            # every key, its value as stored (bytes too)
    assert _store(stores[SO.ORG]).value(SO.CARRIED_KEY) is not None
    # the earlier store changes, and the user clears a value in the new one; a second start copies nothing again
    _write(stores[SO.OLD_ORG], {"ui/theme": "light", "dirs/any": "/x"})
    n = _store(stores[SO.ORG])
    n.remove("files/recent")
    n.sync()
    s2 = _start(monkeypatch)
    assert s2.value("ui/theme") == "dark" and s2.value("dirs/any") is None and s2.value("files/recent") is None
    # carry_over itself says how many keys it copied: 0 once done
    assert SO.carry_over(_store(stores[SO.ORG]), _store(stores[SO.OLD_ORG])) == 0


def test_the_count_is_every_key_and_nothing_is_copied_when_there_is_nothing(tmp_path):
    _write(tmp_path / "old.ini", OLD_VALUES)
    assert SO.carry_over(_store(tmp_path / "new.ini"), _store(tmp_path / "old.ini")) == len(OLD_VALUES)
    # no earlier settings: nothing copied and nothing marked (an empty new store stays empty)
    assert SO.carry_over(_store(tmp_path / "new2.ini"), _store(tmp_path / "none.ini")) == 0
    assert _all(tmp_path / "new2.ini") == {}


def test_settings_saved_under_the_new_name_win_over_the_earlier_ones(stores, monkeypatch):
    _write(stores[SO.OLD_ORG], OLD_VALUES)
    _write(stores[SO.ORG], {"ui/theme": "light"})
    s = _start(monkeypatch)
    assert s.value("ui/theme") == "light"                        # not overwritten by the earlier "dark"
    assert s.value("files/recent") is None and s.value("workspace/zscale") is None   # no copy into a used store
    assert s.value(SO.CARRIED_KEY) is not None                   # and it is never looked at again
    _store(stores[SO.ORG]).clear()                               # (the user resets the settings later)
    n = _store(stores[SO.ORG])
    n.setValue(SO.CARRIED_KEY, True)
    n.sync()
    assert _start(monkeypatch).value("ui/theme") is None         # still no copy of the earlier settings


def test_nothing_is_deleted_or_written_in_the_earlier_settings(stores, monkeypatch):
    _write(stores[SO.OLD_ORG], OLD_VALUES)
    before_bytes = stores[SO.OLD_ORG].read_bytes()
    before = _all(stores[SO.OLD_ORG])
    _start(monkeypatch)
    _start(monkeypatch)
    assert stores[SO.OLD_ORG].exists() and stores[SO.OLD_ORG].read_bytes() == before_bytes
    assert _all(stores[SO.OLD_ORG]) == before
    assert SO.CARRIED_KEY not in _all(stores[SO.OLD_ORG])


def test_the_app_settings_and_the_workspace_options_open_the_new_store(stores, monkeypatch):
    from ajslice.gui import workspace as WS
    from ajslice.gui.window import Prefs
    _write(stores[SO.OLD_ORG], OLD_VALUES)
    p = Prefs()                                                  # no QSettings given: the user's store
    assert not p.temporary and p.s.fileName() == str(stores[SO.ORG])
    assert p.get("ui/theme") == "dark"                           # carried over on this first start
    p.set("ui/theme", "light")
    p.s.sync()
    w = WS._settings()
    assert w.fileName() == str(stores[SO.ORG]) and w.value("workspace/zscale") == _all(stores[SO.OLD_ORG])["workspace/zscale"]
    assert _all(stores[SO.OLD_ORG])["ui/theme"] == "dark"        # the earlier store is untouched


def test_a_failed_carry_over_is_logged_and_the_app_goes_on(tmp_path, monkeypatch, caplog):
    new = tmp_path / "new.ini"

    def opener(org):
        if org == SO.OLD_ORG:
            raise OSError("unreadable")
        return _store(new)
    monkeypatch.setattr(SO, "_open", opener)
    monkeypatch.setattr(SO, "_checked", False)
    with caplog.at_level("WARNING", logger=SO.__name__):
        s = SO.user_settings()
    assert s.fileName() == str(new) and "carry-over" in caplog.text
