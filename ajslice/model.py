"""
ajslice.model — shared data model for the AJ slicer.

UNITS: all geometry is stored in **millimetres** (the AutoCAD / VMTools unit).
Process parameters that users think of in micrometres are stored in µm and
converted with the helpers below.  Never mix the two inside a function.

Build axis is +Z. Layer index k is GLOBAL (0 = first layer on the substrate)
and stays global across band files — see ajslice.lisp.bands.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional

UM_PER_MM = 1000.0


def um(mm: float) -> float:
    return mm * UM_PER_MM


def mm(um_: float) -> float:
    return um_ / UM_PER_MM


def printed_arc_radius_mm(arc_r_mm: float, droplet_mm: float, stroke_mm: Optional[float] = None) -> float:
    """THE printed radius of an Arc (a pillar / strut drop) of radius `arc_r_mm` — the one source for the as-printed
    preview (`preview.coverage`) and the checks (`slicer.widen`'s footprint, `slicer.support`'s drop discs, the
    STRUT_DROP cover, `electrode`, the pins).

    v1.6: an Arc's stroke is one line width — the line thickness is the best estimate for now; the Arc can change from
    ink to ink, which is why the calibration file matches inks to builds.  An R15 pillar prints 55 µm wide (one line at
    preset 300). So the printed width of a column = stroke + 2 · (ArcR −
    droplet / 2): the parametric files' column (ArcR = droplet / 2) prints one line wide, and the radius here is
    stroke / 2 + ArcR − droplet / 2.  `stroke_mm` = the profile's `arc_stroke_mm` (its `arc_stroke_um`, else its line
    width); None = the default line width for this droplet (55 µm at 30 µm).  [ASSUMED] until the coupon's arc row
    is measured (ours).  (v1.5 E2 modelled ArcR + droplet / 2, i.e. a stroke of two droplets.)"""
    d = float(droplet_mm)
    stroke = float(stroke_mm) if stroke_mm else d * 55.0 / 30.0
    return stroke / 2.0 + float(arc_r_mm) - d / 2.0


def printed_arc_radius_for(profile: "ProcessProfile", arc_r_mm: float) -> float:
    """`printed_arc_radius_mm` with the profile's droplet and Arc stroke."""
    return printed_arc_radius_mm(arc_r_mm, profile.droplet_mm, profile.arc_stroke_mm)


def arc_radius_for_printed(profile: "ProcessProfile", r_print_mm: float) -> float:
    """The inverse: the Arc radius whose drop prints a disc of radius `r_print_mm` (v1.6 drop model)."""
    return float(r_print_mm) - profile.arc_stroke_mm / 2.0 + profile.droplet_mm / 2.0


# --------------------------------------------------------------------------- #
# The two sizes of one deposit: the arc diameter (the circle the toolpath draws, `arc_diameter_um`) and the bead width (what
# prints, measured: `line_width_um`, by layer count `line_width_by_layers`).  Every use that asks how wide the ink
# prints, not where the toolpath runs, reads `deposit_um`.
# --------------------------------------------------------------------------- #
def deposit_reads_bead_width(profile) -> bool:
    """True when the deposit-size uses read the bead width: `deposit_from_bead_width` on and a bead width given."""
    return bool(getattr(profile, "deposit_from_bead_width", False) and getattr(profile, "line_width_um", None))


def deposit_um(profile, n_layers: int = 1) -> float:
    """THE deposit size, µm, for every use that asks how wide the ink prints: a section thin enough to print as one
    trace (2 ×, `slicer.classify`'s wall rule and `slicer.widen`'s thin strokes; 4 × for a thick wall), the widest
    compact section printed as one drop column (`pillar_max_diam_mm`: 4 ×), an Echem pillar's thickness (2 ×) and the
    fallback bead width (`default_bead_width_um`).

    Off (`deposit_from_bead_width` False, the default): the arc diameter `arc_diameter_um` — every result as before.
    On: the bead width of a stack `n_layers` tall (`line_width_at_um`) when the profile gives a bead width
    (`line_width_um`); without one there is no bead width to read and it stays the arc diameter."""
    if deposit_reads_bead_width(profile):
        return float(profile.line_width_at_um(max(1, int(n_layers))))
    return profile.arc_diameter_um


def deposit_mm(profile, n_layers: int = 1) -> float:
    """`deposit_um` in mm.  Off: exactly `profile.droplet_mm`."""
    if deposit_reads_bead_width(profile):
        return mm(deposit_um(profile, n_layers))
    return profile.droplet_mm


def bead_width_at_mm(profile, n_layers: int = 1) -> float:
    """The bead width of a stack `n_layers` tall, mm (`ProcessProfile.line_width_at_um`) — what a drawing or a
    measurement of one bead uses.  Without a width table it is exactly `line_width_mm` at every height (one value)."""
    if not profile.width_table():
        return profile.line_width_mm
    return float(profile.line_width_at_um(max(1, int(n_layers)))) / 1000.0


def checks_by_layers(profile) -> bool:
    """True when the checks read the clearance's width growth layer by layer: `width_by_layers_in_checks` on and a
    growth to read (a width table and the layer count the clearance was measured at, `clearance_layers`) — else
    `clearance_at_um` is one value at every height and the switch changes nothing."""
    return bool(getattr(profile, "width_by_layers_in_checks", False) and profile.width_table()
                and getattr(profile, "clearance_layers", None))


def check_layer_count(profile, n_plan: int, k: Optional[int] = None) -> int:
    """The layer count at which a check reads the bead width's growth (`ProcessProfile.clearance_at_um`) on layer `k`
    of a plan `n_plan` layers tall.  Off (`width_by_layers_in_checks` False, the default) or no layer given: the
    plan's height, as before.  On: the stack height under layer k's beads, k + 1 (at most the plan's height) — the
    count the drawings and the measurements read the bead width at (`bead_layers`).  The edge gap itself keeps the
    one-layer bead: the clearance already carries the width growth, so widening the bead too would count it twice."""
    n = max(1, int(n_plan))
    if k is None or not getattr(profile, "width_by_layers_in_checks", False):
        return n
    return max(1, min(n, int(k) + 1))


def default_bead_width_um(profile) -> float:
    """The bead width when none is given: 55 / 30 × the deposit size (1.83 ×, the rule since v0.1) — which is the arc
    diameter here, since a profile without a bead width has none to read (55 µm at a 30 µm arc diameter)."""
    return deposit_um(profile) * 55.0 / 30.0


# --------------------------------------------------------------------------- #
# Process profile — everything the user supplies about the printer + ink
# --------------------------------------------------------------------------- #
import json as _json
import os as _os
from pathlib import Path as _Path

_DEFAULT_PRESET_FILE = _Path(__file__).with_name("config") / "nozzles.json"
_PRESET_FIELDS = ("arc_diameter_um", "min_trace_um", "layer_height_um", "clearance_um",
                  "leaning_clearance_um", "scan_speed_mm_s", "focus_ratio", "line_width_um",
                  # v0.7 (measured presets, the NMC coupon 2026-10-28): optional — absent = the v0.6 behaviour
                  "critical_angle_deg", "pillar_drop_um", "path_layer_um", "fill_layer_um", "line_width_by_layers",
                  "clearance_layers", "max_lean_step_um", "rapid_speed_mm_s", "shutter_cycle_s",
                  # v1.0 (frozen 2026-10-31): measured by coupon v1.0 (pad pitch row) / the joint coupon
                  "pad_pitch_um", "joint_min_gap_um", "joint_max_span_um",
                  # v1.0 (coordinator 2026-10-31): the dense pad pitch per layer count it was measured at
                  "pad_pitch_by_layers",
                  # v1.3 (H2): the joint coupon's pin-hinge row — the smallest gap that turns freely
                  "joint_fit_um",
                  # v1.6 (M1): the printed stroke of one Arc; None = the line width (set by the coupon's arc row)
                  "arc_stroke_um",
                  # v1.6 (M2): the largest one-layer ledge that stood on the coupon's ledge rows; None = the
                  # D5 band (1–3 allowed steps WARN) — read by the support check only when present
                  "flat_ledge_um")
#: the preset keys the user meets by another name (the header, the run sheet, the app): key → name
NAMED_FIELDS = {"arc_diameter_um": "arc diameter", "line_width_um": "bead width",
                "line_width_by_layers": "bead width by layers"}
#: v0.7 fields a preset may carry that the v0.6 header PROCESS block does not print (they get their own lines)
GROWTH_FIELDS = ("pillar_drop_um", "path_layer_um", "fill_layer_um")
#: the AJ300 rapid (travel) speed — 12 mm/s (gDblRapidSpeed)
RAPID_SPEED_MM_S = 12.0


# --------------------------------------------------------------------------- #
# Earlier names (the alias layer).  The arc diameter was `droplet_um` before 1.9; this block is the one place the
# package spells that name (the Blender script, which runs without the package, reads a scene file's key as written).
# It is read wherever values come in (the profile's keyword arguments, preset tables and saved presets, projects),
# and 1.9 writes it too wherever 1.8.3 and earlier read back what 1.9 saves (`WRITE_EARLIER_KEY`).  The files a run
# writes (the `.lsp` header, the provenance, the print record, the summary, plan and scene files, the library, batch
# and baseline records) keep the earlier key, so they stay byte for byte as they were and a reader of an earlier one
# finds the key it knows (`record_dict`, `record_key`).
# The read rule: a file that gives both keys with different values is read at the earlier key's value.  1.9 writes
# the two with one value, and 1.8.3 re-saving a project or a preset writes the earlier key alone (it rebuilds them
# from its own fields), so the two differ only when something that knows the earlier key alone changed it last (an
# earlier version, or a tool or an edit made for one): that value is the newer one.  The disagreement is reported
# once, in plain words (`NAME_NOTES`, `take_name_notes`).
# --------------------------------------------------------------------------- #
#: the arc diameter's key before 1.9 (`ProcessProfile.arc_diameter_um`)
OLD_ARC_KEY = "droplet_um"
#: an earlier name → the profile field it names now
OLD_FIELD_NAMES = {OLD_ARC_KEY: "arc_diameter_um"}
#: a profile field → the key the written records carry for it
RECORD_KEYS = {new: old for old, new in OLD_FIELD_NAMES.items()}
#: 1.9 writes the arc diameter under its earlier key as well, so that 1.8.3 and earlier open what 1.9 saves.  A
#: project's profile blocks, Settings values and provenance map carry both keys with one value (`saved_profile`;
#: 1.8.3 reads the earlier key and passes over the other; the names a profile lists stay under the earlier one).  A
#: preset entry (a saved preset, a row of a preset table) carries the earlier key alone (`saved_preset_entry`): 1.8.3's
#: preset check refuses a key it does not know, in an entry and in its notes.  A saved preset's `user_fields` lists
#: both names (`saved_field_names`).  The release after 1.9 writes `arc_diameter_um` alone: remove this switch with
#: the branches that read it, and update the test that holds it until then
#: (`test_v19_arc_rename.py::test_1_9_still_writes_the_earlier_key`).
WRITE_EARLIER_KEY = True
#: plain sentences, each once, about files that gave both keys with different values (the read rule above); the
#: command line prints them with the preset notices, the app when it opens a project or reads the preset library
NAME_NOTES: list = []
_NAME_NOTES_TAKEN = [0]

#: preset keys read as another key: the names the user meets → the table's own key.  The arc diameter is the circle
#: the toolpath draws (`arc_diameter_um`); the bead width is the measured width of the deposit (`line_width_um`, and
#: the table by layer count `line_width_by_layers`).  A table is written with its own keys only.
PRESET_ALIASES = {OLD_ARC_KEY: "arc_diameter_um", "bead_width_um": "line_width_um",
                  "bead_width_by_layers": "line_width_by_layers"}


def field_name(key: str) -> str:
    """The profile field `key` names: an earlier name of `OLD_FIELD_NAMES` read as its field, any other key as it is."""
    return OLD_FIELD_NAMES.get(key, key)


def record_key(name: str) -> str:
    """The key the written records give profile field `name` (`RECORD_KEYS`): the arc diameter's earlier key, every
    other field its own name."""
    return RECORD_KEYS.get(name, name)


def _renamed(d: dict, old: str, new: str) -> dict:
    """`d` with key `old` read as `new`, in its place (a copy; `new` given too: `old` is dropped)."""
    if new in d:
        return {k: v for k, v in d.items() if k != old}
    return {(new if k == old else k): v for k, v in d.items()}


def _earlier_wins(d: dict, old: str, new: str) -> dict:
    """`d` with key `old` read as `new`: in `new`'s place when both are given (the earlier key's value, the read rule
    of this block), else in its own place (a copy)."""
    if new in d:
        return {k: (d[old] if k == new else v) for k, v in d.items() if k != old}
    return _renamed(d, old, new)


def _note_disagreement(where: str, new: str, new_v, old: str, old_v) -> None:
    """One plain sentence in `NAME_NOTES` (once) for a file that gives `new` and `old` with different values."""
    def um(v):
        try:
            return f"{float(v):g} µm"
        except (TypeError, ValueError):
            return repr(v)
    text = (f"{where} gives two values for the {NAMED_FIELDS.get(new, new)}: {um(new_v)} as {new} and {um(old_v)} as "
            f"{old}, the name 1.8.3 and earlier write — {um(old_v)} is used, since only something made for an "
            f"earlier version changes one without the other")
    if text not in NAME_NOTES:
        NAME_NOTES.append(text)


def take_name_notes() -> list:
    """The sentences of `NAME_NOTES` not taken yet (each is shown once)."""
    n = _NAME_NOTES_TAKEN[0]
    _NAME_NOTES_TAKEN[0] = len(NAME_NOTES)
    return list(NAME_NOTES[n:])


def read_old_names(values, where: str = "profile") -> dict:
    """`values` (profile fields by name: keyword arguments, a saved profile, a project's values) with every earlier name
    of `OLD_FIELD_NAMES` read as its field, in its place; the names in `user_supplied` and the keys of `preset_notes`
    too.  An earlier name and its field both given with different values: the earlier key's value is read, and the
    disagreement noted once (the read rule of this block).  A copy; without an earlier name the same keys and
    values."""
    out = dict(values or {})
    for old, new in OLD_FIELD_NAMES.items():
        if old in out:
            if new in out and not _same_preset_value(out[new], out[old]):
                _note_disagreement(where, new, out[new], old, out[old])
            out = _earlier_wins(out, old, new)
    sup = out.get("user_supplied")
    if isinstance(sup, (list, tuple)) and any(s in OLD_FIELD_NAMES for s in sup):
        out["user_supplied"] = type(sup)(dict.fromkeys(field_name(s) for s in sup))
    notes = out.get("preset_notes")
    if isinstance(notes, dict) and any(k in OLD_FIELD_NAMES for k in notes):
        for old, new in OLD_FIELD_NAMES.items():
            if old in notes:
                notes = _earlier_wins(notes, old, new)
        out["preset_notes"] = notes
    return out


def has_old_names(values) -> bool:
    """True when `values` (profile fields by name) holds an earlier name of `OLD_FIELD_NAMES` — as a key, in
    `user_supplied` or as a key of `preset_notes` — that `read_old_names` would read."""
    if not values:
        return False
    sup = values.get("user_supplied") or ()
    notes = values.get("preset_notes")
    return any(old in values or (isinstance(sup, (list, tuple)) and old in sup)
               or (isinstance(notes, dict) and old in notes) for old in OLD_FIELD_NAMES)


def record_dict(d: dict) -> dict:
    """`d` (`profile_asdict`, a band, profile values by name) as the written records carry it: every field of
    `RECORD_KEYS` under its record key, in its place; the names in `user_supplied` and the keys of `preset_notes` too.
    Every other key and value as it is (a copy)."""
    out = {record_key(k): v for k, v in d.items()}
    sup = out.get("user_supplied")
    if isinstance(sup, (list, tuple)):
        out["user_supplied"] = type(sup)(record_key(s) for s in sup)
    notes = out.get("preset_notes")
    if isinstance(notes, dict):
        out["preset_notes"] = {record_key(k): v for k, v in notes.items()}
    return out


def record_names(names) -> list:
    """Field names (`user_supplied`) as the written records list them (`record_key`)."""
    return [record_key(n) for n in names]


def read_record_value(d, name: str, default=None):
    """Profile field `name` from a written record or a saved mapping `d`: under its own name, else under its record
    key (`record_key`) — a record of this version or an earlier one."""
    if not hasattr(d, "get"):
        return default
    if name in d:
        return d[name]
    return d.get(record_key(name), default)


def _with_earlier_keys(d: dict) -> dict:
    """`d` with every field of `RECORD_KEYS` also under its earlier key, right after it, with the same value."""
    out = {}
    for k, v in d.items():
        out[k] = v
        if k in RECORD_KEYS:
            out[RECORD_KEYS[k]] = v
    return out


def saved_profile(d: dict) -> dict:
    """`d` (profile fields by name: a project's profile block, its Settings values, its provenance map) as 1.9 saves
    it.  With `WRITE_EARLIER_KEY`: every field of `RECORD_KEYS` also under its earlier key, right after it, with the
    same value; the names in `user_supplied` and the keys of `preset_notes` under their earlier names alone (1.8.3
    keeps them as it reads them: the `.lsp` header lists the names, the profile carries the notes), so 1.8.3 reads
    the profile 1.9 saved.  Without it: a copy of `d`."""
    if not WRITE_EARLIER_KEY:
        return dict(d)
    out = _with_earlier_keys(d)
    sup = out.get("user_supplied")
    if isinstance(sup, (list, tuple)):
        out["user_supplied"] = type(sup)(record_key(s) for s in sup)
    if isinstance(out.get("preset_notes"), dict):
        out["preset_notes"] = {record_key(k): v for k, v in out["preset_notes"].items()}
    return out


def saved_preset_entry(entry: dict) -> dict:
    """`entry` (a preset entry: a saved preset, a row of a preset table) as 1.9 saves it.  With `WRITE_EARLIER_KEY`:
    every field of `RECORD_KEYS` under its earlier key alone, in its place, its note too — 1.8.3's preset check
    refuses a key it does not know, so the entry cannot carry both.  Without it: a copy of `entry`."""
    if not WRITE_EARLIER_KEY:
        return dict(entry)
    out = {record_key(k): v for k, v in entry.items()}
    if isinstance(out.get("notes"), dict):
        out["notes"] = {record_key(k): v for k, v in out["notes"].items()}
    return out


def saved_preset_table(table: dict) -> dict:
    """A preset table (`{"presets": {id: entry}}`, the shape of config/nozzles.json) as 1.9 saves it: every entry as
    `saved_preset_entry` writes it, every other key as it is (a copy)."""
    out = dict(table)
    if isinstance(out.get("presets"), dict):
        out["presets"] = {k: saved_preset_entry(e) if isinstance(e, dict) else e for k, e in out["presets"].items()}
    return out


def saved_field_names(names) -> list:
    """Field names (a saved preset's `user_fields`) as 1.9 saves them.  With `WRITE_EARLIER_KEY`: each field of
    `RECORD_KEYS` followed by its earlier name (the one 1.8.3 looks up).  Without it: the names as given."""
    out = []
    for n in names:
        out.append(n)
        if WRITE_EARLIER_KEY and n in RECORD_KEYS:
            out.append(RECORD_KEYS[n])
    return out


def _same_preset_value(a, b) -> bool:
    """Two preset values are the same value: equal numbers, or tables with the same layer counts and widths."""
    if isinstance(a, dict) and isinstance(b, dict):
        try:
            return ({str(int(k)): float(v) for k, v in a.items()} == {str(int(k)): float(v) for k, v in b.items()})
        except (TypeError, ValueError):
            return a == b
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


def resolve_preset_aliases(entry, where: str = "preset"):
    """`entry` (one preset of a table) with every alias key of `PRESET_ALIASES` read as the table's own key, its note
    too.  An entry with no alias key is returned as it is.  An alias and its own key both given with different values
    is refused (`PresetTableError`, naming both values): which one is meant cannot be told — except the arc diameter's
    earlier key, which follows the alias layer's read rule (its value is read, the disagreement noted once)."""
    if not isinstance(entry, dict):
        return entry
    notes = entry.get("notes")
    has_note = isinstance(notes, dict) and any(a in notes for a in PRESET_ALIASES)
    if not has_note and not any(a in entry for a in PRESET_ALIASES):
        return entry
    out = dict(entry)
    for alias, own in PRESET_ALIASES.items():
        if alias not in out:
            continue
        v = out[alias]
        if alias in OLD_FIELD_NAMES:                    # an earlier key: the read rule of the alias layer
            if own in out and not _same_preset_value(out[own], v):
                _note_disagreement(where, own, out[own], alias, v)
            out = _earlier_wins(out, alias, own)
            continue
        if own in out and not _same_preset_value(out[own], v):
            raise PresetTableError(f"{where}: {alias} = {v!r} and {own} = {out[own]!r} differ — they name the same "
                                   f"value; give one of them")
        out = _renamed(out, alias, own)                 # in its place: the entry's order is kept
    if has_note:
        n = dict(notes)
        for alias, own in PRESET_ALIASES.items():
            if alias in n:
                n = _earlier_wins(n, alias, own) if alias in OLD_FIELD_NAMES else _renamed(n, alias, own)
        out["notes"] = n
    return out


def load_presets(path: Optional[str] = None) -> dict[int, dict]:
    """Nozzle/system preset table (config/nozzles.json, or $AJSLICE_NOZZLES, or `path`).

    Returns {nozzle_id: {field: value, ..., "label": str, "notes": {field: marker}}}.
    Keys that are integers in the JSON ("300") become int; other ids stay str.
    A new system (rebuilt AJ300, NanoJet-class head, …) is a new JSON entry — no code change.
    The names the user meets are read too (`PRESET_ALIASES`: the arc diameter's earlier key, `bead_width_um`,
    `bead_width_by_layers`); an entry that gives a value under both names, different, is refused.
    """
    p = _Path(path or _os.environ.get("AJSLICE_NOZZLES") or _DEFAULT_PRESET_FILE)
    raw = _json.loads(p.read_text(encoding="utf-8"))["presets"]
    out: dict = {}
    for key, entry in raw.items():
        k = int(key) if str(key).isdigit() else key
        out[k] = dict(resolve_preset_aliases(entry, f"preset {key}"))
    return out


class PresetTableError(ValueError):
    """The preset table (config/nozzles.json or $AJSLICE_NOZZLES) could not be read."""


# Loaded once at import. Starting points only; the user-supplied arc_diameter_um and
# layer_height_um ALWAYS win.  Kept under the v0.1 name for compatibility.
# A broken table never raises at import: NOZZLE_PRESETS is empty, PRESET_ERROR says why, and
# from_nozzle() / the CLI / the app report it as one clean line.
PRESET_ERROR: Optional[str] = None
try:
    NOZZLE_PRESETS: dict = load_presets()
except Exception as _exc:                       # bad path, bad JSON, missing "presets"
    NOZZLE_PRESETS = {}
    PRESET_ERROR = (f"nozzle preset table could not be read "
                    f"({_os.environ.get('AJSLICE_NOZZLES') or _DEFAULT_PRESET_FILE}): "
                    f"{_exc.__class__.__name__}: {_exc}")

# Angles equal to the critical angle (within float noise) PASS. Every angle comparison uses this.
ANGLE_EPS_DEG = 1e-3   # [ASSUMED] (ours): sliced centroids carry ~2e-4 deg float noise at 2 um layers (fix round, Fixer B)

#: the feature types a fitted preset keeps a growth range for (`calibration.GROWTH_FIELDS`)
GROWTH_RANGE_KINDS = ("pillar", "wall", "pad")
#: the growth margin when none is given (`--growth-margin`): none — the leans are judged and designed at the low end of
#: the measured growth range when the preset has one, else at the layer spacing [ASSUMED]
GROWTH_MARGIN_DEFAULT = 0.0
#: a type's growth equals its range's typical value within this share (both are written to 3 decimals) (ours)
GROWTH_MATCH_TOL = 1e-6
#: profile fields added after the written formats were fixed: a profile holding the default writes without them, so
#: a profile without a growth range writes exactly as before (`profile_asdict`)
QUIET_DEFAULTS = {"growth_low_um": None, "growth_margin": 0.0, "short_stroke_bead_widths": None}


def growth_low_from_entry(entry) -> Optional[dict]:
    """{type: {"low": µm, "typical": µm}} from a preset entry's calibration record (`calibration.growth_range_um`,
    written by `calibrate-fit`), or None when it has none (every shipped preset)."""
    cal = entry.get("calibration") if isinstance(entry, dict) else None
    rng = cal.get("growth_range_um") if isinstance(cal, dict) else None
    if not isinstance(rng, dict):
        return None
    out = {}
    for k in GROWTH_RANGE_KINDS:
        r = rng.get(k)
        if not isinstance(r, dict):
            continue
        try:
            low, typ = float(r["low"]), float(r["typical"])
        except (KeyError, TypeError, ValueError):
            continue
        if low > 0 and typ > 0:
            out[k] = {"low": low, "typical": typ}
    return out or None


def short_stroke_from_entry(entry) -> Optional[float]:
    """The preset's fitted short-stroke threshold in bead widths (`calibration.short_stroke.bead_widths`, written by
    `calibrate-fit` from coupon revision 2's short-stroke ladder), or None when it has none (every shipped preset)."""
    cal = entry.get("calibration") if isinstance(entry, dict) else None
    ss = cal.get("short_stroke") if isinstance(cal, dict) else None
    if not isinstance(ss, dict):
        return None
    try:
        v = float(ss.get("bead_widths"))
    except (TypeError, ValueError):
        return None
    import math as _m
    return v if _m.isfinite(v) and v > 0 else None


def profile_asdict(p) -> dict:
    """`dataclasses.asdict` of a profile for anything written or compared (provenance, plan, records, projects, cache
    keys): the fields of `QUIET_DEFAULTS` are left out while they hold their default.  Every key is the field's own
    name; a written record carries `record_dict` of it."""
    from dataclasses import asdict
    d = asdict(p)
    for k, v0 in QUIET_DEFAULTS.items():
        if k in d and d[k] == v0:
            del d[k]
    return d


def _reads_old_names(cls):
    """`cls(...)` takes the earlier names of `OLD_FIELD_NAMES` too (`read_old_names`: a keyword argument, a name in
    `user_supplied`, a key of `preset_notes`); the instance holds the fields' own names only.  An earlier name also
    reads its field (a read-only attribute, for a script written against an earlier version); it is not a field, so
    `dataclasses.asdict`, `replace` and equality see the field alone."""
    import functools
    init = cls.__init__

    @functools.wraps(init)
    def __init__(self, *args, **kw):
        if has_old_names(kw):
            kw = read_old_names(kw, cls.__name__)
        init(self, *args, **kw)

    cls.__init__ = __init__
    for old, new in OLD_FIELD_NAMES.items():
        setattr(cls, old, property(lambda self, _f=new: getattr(self, _f), doc=f"`{new}` under its earlier name"))
    return cls


@_reads_old_names
@dataclass
class ProcessProfile:
    """Printer + ink + rule set. Every field is user-editable in the UI."""
    nozzle_um: int = 300
    arc_diameter_um: float = 30.0     # deposited dot/line diameter, supplied by the user (measured if possible)
    layer_height_um: float = 2.0      # build height per layer — a USER ESTIMATE; label [ASSUMED] in outputs
    min_trace_um: float = 30.0        # narrowest continuous line the nozzle makes
    critical_angle_deg: float = 40.0  # from the SUBSTRATE; 90 = vertical
    clearance_um: float = 60.0        # min edge-to-edge gap between separate features (~60 µm)
    leaning_clearance_um: float = 300.0   # min centre gap for LEANING columns (angled sweeps 300-500 µm) [ASSUMED]
    line_width_um: Optional[float] = None   # printed width of ONE continuous trace (50-60 µm);
                                          # None = 55 µm-equivalent from the preset, or 1.83 x droplet if no preset
    pillar_max_diam_um: Optional[float] = None   # classifier: compact contour ≤ this → pillar Arc; None = 4 × droplet [ASSUMED]
    # v1.6 (M1 — the line thickness is the best estimate for now; the Arc can change from ink to
    # ink): the printed stroke of one Arc, µm; None = the line width.  Printed column width = stroke + 2·(ArcR − d/2).
    arc_stroke_um: Optional[float] = None
    # v1.6 (M2 — the ledge coupon): the largest jut in one layer (µm) that stood
    # on the coupon's ledge rows.  None = not measured: the support check keeps D5's band (past one allowed step a
    # WARN, from FLAT_STEP_ALLOWED steps a FAIL); set: a jut past one step and up to this is a WARN, past it a FAIL.
    flat_ledge_um: Optional[float] = None
    arc_sweep_deg: float = 350.0      # 10° gap = intentional shutter open/close
    arc_rotation_deg: float = 90.0    # arc start rotates this much per layer
    scan_speed_mm_s: float = 0.25
    focus_ratio: float = 2.5          # sheath / (pneumatic - exhaust)
    surface_fail_fraction: float = 0.01  # ≤1 % of surface below critical angle still "printable"
    # ---- v0.7 (the NMC calibration coupon, 2026-10-28): measured growth, width and lean limits ----------------
    # Build height per pass of each feature type.  None = the layer height (one pass per layer, the v0.6 behaviour).
    # NMC at 0.25 mm/s: pillars 3.6 µm per drop, single-trace walls 2.7, spiral fills 1.35 µm per layer (ours).
    pillar_drop_um: Optional[float] = None
    path_layer_um: Optional[float] = None
    fill_layer_um: Optional[float] = None
    # printed (optical) width of a stack of N layers of one trace, {N: µm}; None = line_width_um at every height
    line_width_by_layers: Optional[dict] = None
    # the layer count the clearance was measured at (the gap comb's lines); with the width table the clearance
    # grows with the plan's height by the width growth (clearance_at_um)
    clearance_layers: Optional[int] = None
    # largest lateral step per drop that still stood (the angle sweep: 1.16 stood, 1.68 split); None = angle only
    max_lean_step_um: Optional[float] = None
    rapid_speed_mm_s: float = RAPID_SPEED_MM_S   # travel between features (gDblRapidSpeed)
    shutter_cycle_s: Optional[float] = None      # time per feature (shutter open + close); None = unknown, not counted
    # v1.0: spiral-pad pitch that prints a DENSE pad (coupon v1.0 pitch row; None = from the bead width, [ASSUMED]);
    # joint coupon: the smallest gap that stays open between two bodies, the longest chevron arch that stands
    pad_pitch_um: Optional[float] = None
    # the pitch row's answer per layer count, {N: µm} (a 4-pass pad is not held to the 1-layer pitch); None =
    # pad_pitch_um at every pass count
    pad_pitch_by_layers: Optional[dict] = None
    joint_min_gap_um: Optional[float] = None
    joint_max_span_um: Optional[float] = None
    # v1.3 (H2): the joint coupon's pin-hinge row — the smallest gap at which a printed pin hinge turns freely (µm);
    # None = not measured (the pin hinge then keeps the joint gap; a part printed apart fits with one line width)
    joint_fit_um: Optional[float] = None
    # Provenance for headers / run sheets: which fields the user typed (CLI flag / app widget) and the
    # preset-table marker for every field that came from the table instead.
    user_supplied: tuple[str, ...] = ()
    preset_notes: dict = field(default_factory=dict)
    preset_label: str = ""
    # Off (the default): every deposit-size use (`deposit_um`: thin wall, pillar cutoff, line-width fallback, Echem
    # pillar thickness) reads the arc diameter `arc_diameter_um`, as before.  On (`--deposit-from-bead-width`): they read
    # the bead width at the relevant layer count (`line_width_at_um`).  The toolpath (Arc radius, its clamp, the band
    # rescale) and the tolerances read the arc diameter either way.
    deposit_from_bead_width: bool = False
    # Off (the default): every check that compares a gap with the clearance grown by the bead width (`clearance_at_um`:
    # CLEARANCE, CONVERGE, the gap check) reads it at the plan's full height on every layer, as before.  On
    # (`--width-by-layers-in-checks`): on layer k it reads it at the stack height under that layer (k + 1), the bead
    # width the drawings and the measurements use (`check_layer_count`).
    width_by_layers_in_checks: bool = False
    # The low end of each feature type's measured growth per layer, from a fitted preset's calibration record
    # (`calibration.growth_range_um`): {"pillar" | "wall" | "pad": {"low": µm, "typical": µm}}.  None (every shipped
    # preset, a profile typed by hand): the leans are judged and designed at the layer spacing, as before.  With it, a
    # type whose growth is the preset's measured value (the range's typical) has its leans judged and designed at the
    # low end (`lean_growth_factor`).
    growth_low_um: Optional[dict] = None
    # A fraction that lowers the growth the leans are judged and designed at further (`--growth-margin`): 0 (the
    # default, GROWTH_MARGIN_DEFAULT) = none.
    growth_margin: float = 0.0
    # On (the default): a one-trace stroke shorter than a few bead widths, printed on many layers in a row, gets one
    # SHORT warning per run of layers — it builds up as a cone, not a wall (`slicer.short_stroke`).  Off
    # (`--no-short-stroke-check`): no such warning; nothing else changes.
    short_stroke_check: bool = True
    # The preset's fitted short-stroke threshold in bead widths (`calibration.short_stroke.bead_widths`, coupon revision
    # 2's short-stroke ladder).  None (every shipped preset, a profile typed by hand): the SHORT check reads the
    # registered `slicer.short_stroke.SHORT_STROKE_BEAD_WIDTHS`, as before.
    short_stroke_bead_widths: Optional[float] = None

    @classmethod
    def from_nozzle(cls, nozzle_um, *, user_supplied: tuple[str, ...] = (), **overrides) -> "ProcessProfile":
        """Preset values from the table, then `overrides` (user values) on top.

        Every key in `overrides` is recorded in `user_supplied` unless the caller passes
        `user_supplied` explicitly.  An entry whose calibration record holds a growth range gives the profile its
        low end per type (`growth_low_from_entry`).
        """
        if PRESET_ERROR:
            raise PresetTableError(PRESET_ERROR)
        if has_old_names(overrides):                     # an earlier name: read as its field, before the preset's
            overrides = read_old_names(overrides, "The values given")
        if nozzle_um not in NOZZLE_PRESETS:
            raise KeyError(f"nozzle {nozzle_um!r} not in the preset table "
                           f"({sorted(map(str, NOZZLE_PRESETS))}); add it to config/nozzles.json")
        entry = NOZZLE_PRESETS[nozzle_um]
        base = {k: entry[k] for k in _PRESET_FIELDS if k in entry}
        low = growth_low_from_entry(entry)
        if low is not None:
            base["growth_low_um"] = low
        ss = short_stroke_from_entry(entry)
        if ss is not None:
            base["short_stroke_bead_widths"] = ss
        base.update(overrides)
        supplied = tuple(user_supplied) if user_supplied else tuple(overrides)
        return cls(nozzle_um=nozzle_um, user_supplied=supplied,
                   preset_notes=dict(entry.get("notes", {})),
                   preset_label=entry.get("label", str(nozzle_um)), **base)

    # ---- the growth the leans are judged and designed at (the low end of a fitted preset's range) ----------------
    def growth_low_end(self, kind: str = "pillar") -> Optional[tuple[float, float]]:
        """(low, typical) µm of type `kind`'s growth range when the profile carries one for that type and the type's
        growth (`growth_um`) is the range's typical value — the preset's measured value the range was read around.  A
        growth typed by hand (another value) replaces the measured one and its range with it: None.  None too without a
        range.  `kind`: "pillar", "wall" or "pad" ("fill" reads "pad")."""
        rng = self.growth_low_um
        key = "pad" if kind == "fill" else kind
        if not rng or key not in GROWTH_RANGE_KINDS:
            return None
        r = rng.get(key)
        if not isinstance(r, dict):
            return None
        try:
            low, typ = float(r["low"]), float(r["typical"])
        except (KeyError, TypeError, ValueError):
            return None
        if not (low > 0 and typ > 0):
            return None
        g = self.growth_um("fill" if key == "pad" else key)
        if abs(g - typ) > GROWTH_MATCH_TOL * max(1.0, typ):
            return None
        return min(low, typ), typ

    def lean_growth_factor(self, kind: Optional[str] = "pillar") -> float:
        """The share of the layer spacing the leans of type `kind` are judged and designed at: low / typical of the
        type's range (`growth_low_end`), times (1 − `growth_margin`).  Exactly 1.0 with neither (every shipped preset):
        every lean as before.  `kind` None: the smallest factor over the three types — for a layer's section, which
        prints walls, fills and drops together (the SUPPORT rule, the slicer's step limits, the optimizer's)."""
        if kind is None:
            return min(self.lean_growth_factor(k) for k in GROWTH_RANGE_KINDS)
        f = 1.0
        le = self.growth_low_end(kind)
        if le is not None and le[0] < le[1]:
            f = le[0] / le[1]
        m = float(self.growth_margin or 0.0)
        if m:
            f *= 1.0 - m
        return f

    def lean_dz_mm(self, dz_mm: float, kind: Optional[str] = "pillar") -> float:
        """The growth a lean over the layer spacing `dz_mm` is judged and designed at: `dz_mm` itself when the factor
        is 1 (no range, no margin), else `dz_mm` × `lean_growth_factor(kind)`."""
        f = self.lean_growth_factor(kind)
        return dz_mm if f == 1.0 else dz_mm * f

    def lean_growth_text(self, kind: Optional[str] = "pillar") -> Optional[str]:
        """Which growth the leans of `kind` are judged at, in words, or None when it is the layer spacing (factor 1):
        'judged at the low end of the preset's measured pillar growth, 2.9 µm per layer (typical 3.6)'."""
        f = self.lean_growth_factor(kind)
        if f == 1.0:
            return None
        h = float(self.layer_height_um)
        g = h * f
        m = float(self.growth_margin or 0.0)
        kinds = list(GROWTH_RANGE_KINDS) if kind is None else ["pad" if kind == "fill" else kind]
        lows = [(k, self.growth_low_end(k)) for k in kinds]
        lows = [(k, le) for k, le in lows if le is not None and le[0] < le[1]]
        if kind is None and lows:                      # the type that sets the smallest factor
            lows = [min(lows, key=lambda t: t[1][0] / t[1][1])]
        margin = f" less the {m * 100:g} % growth margin" if m else ""
        if lows:
            k, (low, typ) = lows[0]
            if abs(h - typ) <= GROWTH_MATCH_TOL * max(1.0, typ):
                return (f"judged at the low end of the preset's measured {k} growth{margin}, {g:.3g} µm per layer "
                        f"(typical {typ:.3g})")
            return (f"judged at {g:.3g} µm per layer: the {h:g} µm layer height scaled to the low end of the preset's "
                    f"measured {k} growth, {low:.3g} of typical {typ:.3g} µm{margin}")
        return f"judged at {g:.3g} µm per layer: the {h:g} µm layer height{margin}"

    def is_measured(self, f: str) -> bool:
        """v1.6.0 (UI review UI-02): field `f` holds a measured preset value — the preset's note says "measured" and
        the value is the preset's own.  Typed again, or confirmed with *These are my values*, it is still measured (the
        intake rule: a measured preset is a fine answer when the user says to use it); a different value is the user's."""
        note = str(self.preset_notes.get(f, "") or "")
        if not note.startswith("measured"):
            return False
        entry = NOZZLE_PRESETS.get(self.nozzle_um)
        if not isinstance(entry, dict) or entry.get(f) is None:
            return f not in self.user_supplied
        try:
            v, v0 = float(getattr(self, f)), float(entry[f])
        except (TypeError, ValueError):
            return False
        return abs(v - v0) <= 1e-9 * max(1.0, abs(v0))

    def provenance_lines(self, named: bool = False) -> list[str]:
        """One line per preset-derived value that carries a marker — for headers and run sheets.

        The layer height is ALWAYS reported as an estimate, user-typed or not.  ``named`` (the .lsp header, the run
        sheet): the arc diameter and the bead width are called by those names, with the table's key in brackets
        (the summary's lines keep the keys alone).
        """
        lines = []
        for f in _PRESET_FIELDS:
            if f in self.user_supplied or f == "layer_height_um":   # layer height: always the line below
                continue
            note = self.preset_notes.get(f)
            if note:
                name = f"{NAMED_FIELDS[f]} ({record_key(f)})" if named and f in NAMED_FIELDS else record_key(f)
                lines.append(f"{name} = {getattr(self, f)} (preset {self.preset_label}): {note}")
        if not self.pillar_max_diam_um and deposit_reads_bead_width(self):
            lines.append(f"pillar_max_diam_um = {4.0 * deposit_um(self):g} (= 4 x bead width at one layer, deposit "
                         "from bead width) [ASSUMED] — compact sections up to this diameter print as pillar Arcs")
        elif not self.pillar_max_diam_um and named:
            lines.append(f"pillar_max_diam_um = {4.0 * self.arc_diameter_um:g} (= 4 x arc diameter, default) "
                         "[ASSUMED] — compact sections up to this diameter print as pillar Arcs")
        elif not self.pillar_max_diam_um:
            lines.append(f"pillar_max_diam_um = {4.0 * self.arc_diameter_um:g} (= 4 x droplet, default) [ASSUMED] — "
                         "compact sections up to this diameter print as pillar Arcs")
        note = self.preset_notes.get("layer_height_um", "")
        if self.is_measured("layer_height_um"):              # v1.6.0: confirmed or typed again, still measured
            # v0.5.2: a preset fitted from the calibration coupon — measured, not assumed (still check real parts)
            lines.append(f"layer_height_um = {self.layer_height_um} (preset {self.preset_label}): {note} "
                         "[VERIFY on your part] — drives lean angles and the band Z-raise schedule")
        else:
            lines.append(f"layer_height_um = {self.layer_height_um} [ASSUMED] user estimate — "
                         "drives lean angles and the band Z-raise schedule")
        return lines

    @property
    def line_width_mm(self) -> float:
        """Printed width of one continuous trace (walls / outlines / fills), mm. Pillar layers are discs of 2·ArcR.
        Without a bead width the fallback `default_bead_width_um` (55 / 30 × the deposit size)."""
        return mm(self.line_width_um if self.line_width_um else default_bead_width_um(self))

    @property
    def arc_stroke_mm(self) -> float:
        """v1.6 (M1): the printed stroke of one Arc, mm — `arc_stroke_um`, else the line width [ASSUMED]."""
        return mm(self.arc_stroke_um) if self.arc_stroke_um else self.line_width_mm

    @property
    def pillar_max_diam_mm(self) -> float:
        """The widest compact section printed as one drop column, mm: `pillar_max_diam_um`, else 4 × the deposit size
        (`deposit_um` at one layer: the arc diameter unless `deposit_from_bead_width`)."""
        return mm(self.pillar_max_diam_um if self.pillar_max_diam_um else 4.0 * deposit_um(self))

    # Derived, in mm
    @property
    def droplet_mm(self) -> float: return mm(self.arc_diameter_um)
    @property
    def arc_r_mm(self) -> float: return mm(self.arc_diameter_um) / 2.0
    @property
    def layer_height_mm(self) -> float: return mm(self.layer_height_um)
    @property
    def min_trace_mm(self) -> float: return mm(self.min_trace_um)
    @property
    def clearance_mm(self) -> float: return mm(self.clearance_um)

    def max_dx_mm(self, growth: str = "auto") -> float:
        """Largest per-layer XY drift that still meets the critical angle — and, v0.7, the measured lateral-step limit
        per drop (`max_lean_step_um`) when the preset has one, for the drops that get printed: one per layer without
        growth matching; with it, extra drops sit at the same centre (the whole layer step is one drop's step) and a
        left-out drop puts up to ceil(drop / layer) layer steps into one (`growth` = the pipeline's mode).  With a
        fitted growth range or a growth margin the angle's limit is taken at the growth the leans are judged at
        (`lean_dz_mm`, the smallest over the types); without either, at the layer height as before."""
        import math
        lim = self.lean_dz_mm(self.layer_height_mm, None) / math.tan(math.radians(self.critical_angle_deg))
        if self.max_lean_step_um:
            lim = min(lim, mm(self.max_lean_step_um) / self.layers_per_printed_drop(growth))
        return lim

    def layers_per_printed_drop(self, growth: str = "auto") -> int:
        """The most layer steps between two printed drops of a pillar: 1, or ceil(drop / layer) when growth matching
        leaves drops out (slicer.growth: a drop taller than the layer height)."""
        import math
        from .slicer.growth import growth_active, GROWTH_TOL
        if not growth_active(self, growth) or self.layer_height_um <= 0:
            return 1
        r = self.layer_height_mm / self.pillar_drop_mm
        if r >= 1.0 - GROWTH_TOL:
            return 1
        return int(math.ceil(1.0 / r - 1e-9))

    # ---- v0.7: growth per feature type, width / clearance vs stack height (the NMC coupon, 2026-10-28) ----
    @property
    def pillar_drop_mm(self) -> float:
        """Build height of one pillar drop (one Arc), mm; the layer height unless the preset measured it."""
        return mm(self.pillar_drop_um) if self.pillar_drop_um else self.layer_height_mm

    def growth_um(self, kind: str) -> float:
        """Build height per pass, µm, of a feature kind: 'pillar' / 'fill' / any path kind (wall, outline, frame)."""
        if kind == "pillar":
            return float(self.pillar_drop_um or self.layer_height_um)
        if kind == "fill":
            return float(self.fill_layer_um or self.path_layer_um or self.layer_height_um)
        return float(self.path_layer_um or self.layer_height_um)

    def growth_differs(self, tol: float = 0.05) -> bool:
        """True when some feature type builds more than `tol` faster or slower per pass than the layer height."""
        h = float(self.layer_height_um)
        return any(abs(self.growth_um(k) - h) > tol * h for k in ("pillar", "wall", "fill"))

    def width_table(self) -> list[tuple[int, float]]:
        """The width table as sorted (layers, µm) pairs ([] when the preset has none)."""
        t = self.line_width_by_layers or {}
        out = []
        for n, w in t.items():
            try:
                out.append((int(n), float(w)))
            except (TypeError, ValueError):
                continue
        return sorted(p for p in out if p[0] >= 1 and p[1] > 0)

    def pad_pitch_at_um(self, n_layers: int) -> Optional[float]:
        """The dense spiral-pad pitch for a pad `n_layers` deep, µm: from `pad_pitch_by_layers` (linear between the
        measured layer counts, the nearest measured one outside them), else `pad_pitch_um`, else None."""
        pts = []
        for n, v in (self.pad_pitch_by_layers or {}).items():
            try:
                pts.append((int(n), float(v)))
            except (TypeError, ValueError):
                continue
        pts = sorted(p for p in pts if p[0] >= 1 and p[1] > 0)
        if not pts:
            return float(self.pad_pitch_um) if self.pad_pitch_um else None
        n = max(1, int(n_layers))
        if n <= pts[0][0]:
            return pts[0][1]
        if n >= pts[-1][0]:
            return pts[-1][1]
        for (n0, v0), (n1, v1) in zip(pts, pts[1:]):
            if n0 <= n <= n1:
                return v0 + (v1 - v0) * (n - n0) / (n1 - n0)
        return pts[-1][1]

    def line_width_at_um(self, n_layers: int) -> float:
        """Printed (optical) width of a stack of `n_layers` layers of one trace, µm: log-linear between the table's
        points, held at the end values outside them (no data beyond the tallest measured stack [ASSUMED]); without a
        table the line width."""
        tab = self.width_table()
        base = self.line_width_mm * 1000.0
        if not tab:
            return base
        import math
        n = max(1, int(n_layers))
        if n <= tab[0][0]:
            return tab[0][1]
        if n >= tab[-1][0]:
            return tab[-1][1]
        for (n0, w0), (n1, w1) in zip(tab, tab[1:]):
            if n0 <= n <= n1:
                t = (math.log(n) - math.log(n0)) / (math.log(n1) - math.log(n0)) if n1 > n0 else 0.0
                return w0 + t * (w1 - w0)
        return tab[-1][1]

    def clearance_at_um(self, n_layers: int) -> float:
        """Edge-to-edge design gap (at the 1-layer line width) that stays open for features `n_layers` tall: the
        clearance measured at `clearance_layers` plus the width growth from there to `n_layers`, never below the min
        trace [ASSUMED floor]; the plain clearance without a width table."""
        if not self.width_table() or not self.clearance_layers:
            return float(self.clearance_um)
        grow = self.line_width_at_um(n_layers) - self.line_width_at_um(int(self.clearance_layers))
        return max(float(self.min_trace_um), float(self.clearance_um) + grow)

    def clearance_at_mm(self, n_layers: int) -> float:
        return mm(self.clearance_at_um(n_layers))

    def below_critical(self, angle_deg: float) -> bool:
        """True only when the angle is below critical by more than float noise (ANGLE_EPS_DEG)."""
        return angle_deg < self.critical_angle_deg - ANGLE_EPS_DEG

    def angle_from_dx(self, dx_mm: float) -> float:
        import math
        if dx_mm <= 0: return 90.0
        return math.degrees(math.atan(self.layer_height_mm / dx_mm))


# --------------------------------------------------------------------------- #
# Geometry produced by the slicer
# --------------------------------------------------------------------------- #
@dataclass
class SliceLayer:
    """One Z-slice. polygons are shapely Polygons (exterior + holes) in mm."""
    k: int
    z_mm: float
    polygons: list = field(default_factory=list)   # list[shapely.Polygon]
    dropped_subtrace: int = 0                       # contours below min_trace, dropped
    # v0.4.2: what the min-trace filter dropped on this layer (drawn grey in the frame; DROPPED flags)
    dropped_polygons: list = field(default_factory=list)
    dropped_area_mm2: float = 0.0
    # v0.6: contours thinner than the min trace kept and printed as ONE trace (slicer.widen); they
    # are also in `polygons`
    widened_polygons: list = field(default_factory=list)
    widened_area_mm2: float = 0.0
    # v0.6: holes narrower than the min trace that the slicer printed over (closed gaps of the design; slicer.widen)
    filled_holes: list = field(default_factory=list)
    # v0.6: widened features whose one-trace beads overlap print as ONE region (slicer.widen): the regions (in
    # `polygons`), how many widened features went into them, and [(factor, area)] = the size keeping them apart (est.)
    merged_polygons: list = field(default_factory=list)
    merged_features: int = 0
    merge_needs: list = field(default_factory=list)


class ColumnKind(str, Enum):
    PILLAR = "pillar"      # compact contour tracked layer-to-layer → Arc entities


@dataclass
class Column:
    """A pillar-like feature tracked across layers. One Arc entity per layer."""
    id: str
    centers: list[tuple[int, float, float]]   # (k, x_mm, y_mm) — GLOBAL k, absolute xy
    radius_mm: float                           # commanded arc radius (droplet/2 unless overridden)
    base_xy: tuple[float, float] = (0.0, 0.0)
    lean_deg: list[float] = field(default_factory=list)   # per-step angle from substrate
    min_lean_deg: float = 90.0
    flags: list[str] = field(default_factory=list)
    layer_name: str = ""
    # v0.7 growth matching (slicer.growth): drops on top of the one per layer, {k: n} — a pillar that builds less per
    # drop than the layer height gets two Arcs on some layers (n = 1: same centre, consecutive in the file); n = -1 =
    # that layer's drop is left out (a pillar that builds MORE per drop than the layer height).  The centre list keeps
    # every layer either way (the rules and reports see the geometry; only the emitted Arcs change).
    extra_drops: dict = field(default_factory=dict)
    # v1.6: a drop size per layer — {k: ArcR mm} for ONLY the layers
    # whose Arc differs from `radius_mm` (the classifier sets it where one ArcR would print a layer's edge more than
    # one allowed step off its own section).  Empty = today's column: one ArcR on every layer, every output unchanged.
    radii: dict = field(default_factory=dict)

    def radius_at(self, k: int) -> float:
        """The ArcR this column prints on layer k (mm): its per-layer radius there, else `radius_mm`."""
        r = getattr(self, "radii", None)         # (a column pickled before v1.6 has no `radii`)
        return float(r.get(k, self.radius_mm)) if r else self.radius_mm

    @property
    def max_radius_mm(self) -> float:
        """The widest ArcR the column prints on any layer (= `radius_mm` for a column of one radius)."""
        r = getattr(self, "radii", None)
        return max(self.radius_mm, max(r.values())) if r else self.radius_mm

    def drops_at(self, k: int) -> int:
        """Arcs this column prints on layer k (0 when it has no centre there or its drop is left out)."""
        return max(0, 1 + int(self.extra_drops.get(k, 0))) if self.center_at(k) is not None else 0

    @property
    def n_drops(self) -> int:
        return sum(max(0, 1 + int(self.extra_drops.get(k, 0))) for (k, _, _) in self.centers)

    @property
    def k_start(self) -> int: return self.centers[0][0]
    @property
    def k_end(self) -> int: return self.centers[-1][0] + 1   # exclusive

    def center_at(self, k: int) -> Optional[tuple[float, float]]:
        for kk, x, y in self.centers:
            if kk == k: return (x, y)
        return None


PathKind = Literal["wall", "outline", "fill", "frame"]


@dataclass
class PathFeature:
    """A continuous deposited path on ONE layer → ONE LWPOLYLINE entity.

    bulge[i] is the bulge of the segment from vertex i to i+1 (AutoCAD convention,
    tan(θ/4); ±1 = semicircle). len(bulges) == len(vertices); last is ignored on
    open paths.
    """
    k: int
    kind: PathKind
    vertices: list[tuple[float, float]]
    bulges: list[float]
    closed: bool = False
    layer_name: str = ""
    id: str = ""
    # v0.7 growth matching (slicer.growth): 0 = the layer's own pass; n ≥ 1 = the n-th repeat of the same path on
    # the same layer (a feature type that builds less per pass than the layer height)
    repeat: int = 0


class Severity(str, Enum):
    INFO = "info"
    WARN = "warn"
    FAIL = "fail"


@dataclass
class Flag:
    severity: Severity
    code: str            # e.g. "ANGLE", "SUBTRACE", "CLEARANCE", "DRIFT", "SHUTTER"
    message: str
    k: Optional[int] = None
    xy_mm: Optional[tuple[float, float]] = None
    feature_id: Optional[str] = None
    feature_ids: tuple[str, ...] = ()      # pairwise flags (CLEARANCE) list both ids here


@dataclass
class BandSpec:
    """One print file in a multi-band sequence. k is GLOBAL."""
    index: int                 # 1-based
    k_start: int
    k_end: int                 # exclusive
    arc_diameter_um: float
    scan_speed_mm_s: float
    z_raise_um: float          # nozzle raise before this band (hold standoff)
    note: str = ""

    @property
    def label(self) -> str:
        """File-stem suffix, defined once: 'B1', 'B2', …"""
        return f"B{self.index}"


@dataclass
class BuildPlan:
    """Everything needed to emit AutoLISP / DXF and to preview."""
    name: str                         # command name == file stem (see rules.validate_name)
    profile: ProcessProfile
    layers: list[SliceLayer] = field(default_factory=list)
    columns: list[Column] = field(default_factory=list)
    paths: list[PathFeature] = field(default_factory=list)
    passes: int = 1                   # repeat copies for 2D structures (pads/walls)
    cal_box_mm: Optional[float] = 10.0   # None = no calibration square
    flags: list[Flag] = field(default_factory=list)
    source_stl: Optional[str] = None
    scale_note: str = ""
    extra_header: list[str] = field(default_factory=list)
    # v0.7 (builds ordered for build speed): the order features are printed in within
    # a layer — "rows" (v0.1-v0.6, the generators' known-good files) or "nearest" (lisp.order; sliced parts, coupon)
    order: str = "rows"
    # v0.7: slicer.growth report when growth matching ran on this plan (None = not applied)
    growth: Optional[dict] = None
    # v0.7: the growth mode the pipeline WILL apply after the checks ("off" for plans built directly — generators,
    # coupon); the STEP rule reads it to know which drops get printed
    growth_mode: str = "off"
    # v1.0 (frozen contract, 2026-10-31): the area each layer is MEANT to cover, k -> shapely geometry (mm), for
    # plans built directly (generators, coupon, optimizer stacks); sliced plans use their slice sections instead.
    # preview.coverage compares the deposited beads with it (gaps / spill / coverage %).
    design: dict = field(default_factory=dict)
    # the reference set printed beside the part in every file (`ajslice.refset.ReferenceSet`, attached at export after
    # the checks; None = none, every output as without it)
    reference_set: Optional[object] = None
    # a path's start changes from one layer to the next (open paths: the other end; closed: the opposite seam) and a
    # closed path's lead-in (`lisp.order`); both off by default, the geometry is the same [VERIFY by a print]
    alternate_starts: bool = False
    lead_in: bool = False

    @property
    def n_layers(self) -> int:
        if self.layers: return len(self.layers)
        ks = [c.k_end for c in self.columns] + [p.k + 1 for p in self.paths]
        return max(ks) if ks else 0

    def predicted_features(self, k_start: int = 0, k_end: Optional[int] = None,
                           include_cal_box: bool = False) -> int:
        """VMTools: one AutoCAD entity == one PRG feature (×passes).

        Geometry only by default. The CALIB_BOX polyline IS a convertible entity
        and it prints (M7: the box prints, its text does not —
        emit's CAL_BOX_LINE), so a file that draws it expects one feature more:
        pass include_cal_box=True for that file. Only the first file of a print
        draws the square (A10); later band / segment / run
        files do not, and their predicted count is the whole file.
        """
        k_end = self.n_layers if k_end is None else k_end
        n_arcs = sum(max(0, 1 + int(c.extra_drops.get(k, 0))) for c in self.columns for (k, _, _) in c.centers
                     if k_start <= k < k_end)
        n_paths = sum(1 for p in self.paths if k_start <= p.k < k_end)
        rs = getattr(self, "reference_set", None)
        if rs is not None:                       # the reference set prints with the file: one Arc + one polyline a layer
            n_paths += rs.count(self, k_start, k_end)
        n = (n_arcs + n_paths) * max(1, self.passes)
        if include_cal_box and self.cal_box_mm:
            n += 1
        return n

    def worst_flag(self) -> Severity:
        order = {Severity.INFO: 0, Severity.WARN: 1, Severity.FAIL: 2}
        return max((f.severity for f in self.flags), key=lambda s: order[s], default=Severity.INFO)
