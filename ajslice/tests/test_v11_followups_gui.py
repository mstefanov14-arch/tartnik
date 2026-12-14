"""v1.1 follow-ups after the Phase 3-4 merges (parent), in the window: a project naming a preset this computer does
not have says so.  SYNTHETIC fixtures only; xvfb."""
from __future__ import annotations

import json
import zipfile

import pytest

pytest.importorskip("PySide6")

from ajslice.gui import project as PRJ  # noqa: E402
from ajslice.gui import undo as U  # noqa: E402
from ajslice.ui import jobs as J  # noqa: E402

from .test_gui_app import qapp, settle, wait  # noqa: E402,F401
from .test_v11_g3 import BOWL, close_win, load, make_win  # noqa: E402

ELSEWHERE = "300-TEST_elsewhere_v01"


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("AJSLICE_LIBRARY", str(tmp_path / "lib"))
    J.RESULTS.clear()
    w = make_win(tmp_path, monkeypatch)
    yield w
    close_win(w)


def _rewrite_preset(p, pid: str) -> None:
    """The project as another computer saved it: its settings name a user preset this one does not have."""
    zin = zipfile.ZipFile(p)
    items = {n: zin.read(n) for n in zin.namelist()}
    zin.close()
    data = json.loads(items["project.json"])
    data["settings"]["nozzle"] = pid
    items["project.json"] = json.dumps(data).encode("utf-8")
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in items.items():
            z.writestr(n, b)


def test_a_project_naming_a_missing_preset_says_so(win, tmp_path, monkeypatch):
    load(win, BOWL)
    p = tmp_path / "elsewhere.ajslice"
    win.dialogs.save_to = [str(p)]
    assert win.save_project_as()
    ref = U.settings_state(win.settings)
    _rewrite_preset(p, ELSEWHERE)
    w2 = make_win(tmp_path, monkeypatch, "w2")
    seen = []
    orig = w2.toast
    monkeypatch.setattr(w2, "toast", lambda sev, text, *a, **k: (seen.append((sev, text)), orig(sev, text, *a, **k))[1])
    try:
        w2.open_project(p)
        assert wait(lambda: w2.project_path == p and any(s == "warn" for s, _ in seen), 60), seen
        settle(w2)
        warn = [t for s, t in seen if s == "warn"]
        assert warn == [PRJ.missing_preset_text(ELSEWHERE, w2.settings.nozzle())]
        assert ELSEWHERE in warn[0] and "Presets & inks" in warn[0]
        got = U.settings_state(w2.settings)
        assert str(got["nozzle"]) == str(ref["nozzle"])                 # the current preset is kept …
        assert got["values"] == ref["values"]                            # … with the project's values on it
    finally:
        close_win(w2)


def test_apply_settings_state_returns_the_missing_preset(win):
    d = U.settings_state(win.settings)
    assert U.apply_settings_state(win.settings, d) is None              # a preset this computer has
    d2 = dict(d, nozzle=ELSEWHERE)
    assert U.apply_settings_state(win.settings, d2) == ELSEWHERE
