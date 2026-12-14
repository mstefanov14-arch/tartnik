"""
ajslice.gui.settings_org — where the desktop app keeps its per-user settings (QSettings), and the one-time carry-over
from the organisation name those settings had before 1.9.

1.9 (2026-12-13): the settings organisation is "Tartnik"; the application name stays "ajslice".  On Windows the
store is HKCU\\Software\\Tartnik\\ajslice, on Linux ~/.config/Tartnik/ajslice.conf, on macOS the matching plist.

Carry-over, once: the first time a process opens the store (`user_settings`), if nothing is stored under the new
organisation yet but settings exist under the earlier one (OLD_ORG), every key is copied across and the copy is marked
done (CARRIED_KEY), so a later start never copies again — not even after the user clears the new store.  Settings
saved under the new name always win: the copy is made only into an empty store.  The earlier settings are left as they
are: this module never writes, removes or clears them.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import QSettings

ORG = "Tartnik"
APP = "ajslice"
#: the organisation name the settings had before 1.9: read once by the carry-over; this module does not write it or
#: delete it
OLD_ORG = "PanatLab"
#: set in the new store once the carry-over has run (copied, or nothing to copy because the new store had settings)
CARRIED_KEY = "carry_over/done"

log = logging.getLogger(__name__)
_checked = False                 # the carry-over is looked at once per process


def _open(org: str) -> QSettings:
    """The user's settings store of `org` / APP (the tests replace this with an ini file in a temporary folder)."""
    return QSettings(org, APP)


def _own_keys(s: QSettings) -> list[str]:
    s.setFallbacksEnabled(False)  # only the keys stored for this user and this application, not system-wide ones
    return [k for k in s.allKeys() if k != CARRIED_KEY]


def carry_over(new: QSettings, old: QSettings) -> int:
    """Copy every key of `old` into `new` once.  Returns how many keys were copied (0: already done, the new store
    already holds settings, or there is nothing to copy).  `old` is only read."""
    if new.value(CARRIED_KEY) is not None:
        return 0
    if _own_keys(new):           # settings saved under the new name win: no copy over them
        new.setValue(CARRIED_KEY, True)
        new.sync()
        return 0
    keys = _own_keys(old)
    if not keys:
        return 0
    for k in keys:
        new.setValue(k, old.value(k))
    new.setValue(CARRIED_KEY, True)
    new.sync()
    return len(keys)


def user_settings() -> QSettings:
    """The user's settings store (ORG / APP).  The first call in a process runs the carry-over (it copies at most once
    ever); a failure there is logged and the app goes on with the new store as it is."""
    global _checked
    if not _checked:
        _checked = True
        try:
            n = carry_over(_open(ORG), _open(OLD_ORG))
            if n:
                log.info("settings: %d key(s) copied from the earlier settings organisation (left in place)", n)
        except Exception:
            log.warning("settings: the carry-over from the earlier settings organisation failed", exc_info=True)
    return _open(ORG)
