"""
ajslice.inks — ink records by class: the user's inks and the built-in ones (Qt-free: the app and the command line).

An **ink record** is one ink: its id, a name, its **class** (polymer, metal, ceramic or composite), the id of the
**process preset** it slices with, and its **material values** (dried density, solids fraction, active fraction —
used by the electrode metrics only), with notes.  The process values themselves stay in the preset (the preset
library's files, or the packaged table): a record points at one, so a slice reads exactly what it read before.

**The fields, grouped by what they do** (read from the code: `gui.presets_page.validate_entry`, `model.ProcessProfile`,
`services.helpers.CRITICAL_USER_FIELDS`, the `.lsp` writer and the time estimate):

* *needed to slice* (`NEEDED_TO_SLICE`) — a preset is refused without them: the arc diameter, the layer height, the min
  trace and the clearance (and a label).  The arc diameter and the layer height are also two of the three values a
  slice waits for until the user confirms them.
* *has a default — changes the output* (`HAS_DEFAULT`) — without a value the loader's default or a stand-in is used:
  the critical angle (40°, assumed; the third value a slice waits for), the bead width (from the arc diameter), the
  leaning clearance, the rapid speed; the coupon's measured values (bead width by layers, growth per feature type,
  lean step, ledge limit, arc stroke, pad pitch, joint gap, span and fit; absent = the behaviour without them); and the
  values only the `.lsp` header and the time estimate read (scan speed, focus ratio, time per feature).  The pillar
  cutoff and the arc sweep and rotation also have defaults and change the output, but they are not preset values:
  they are set per session (Settings).
* *used by the models only* (`MODELS_ONLY`) — the material values; a slice and its `.lsp` never read them.

**Storage.** The user's records are one file in the app's own data folder, beside the preset library:
`ink_records.json` = ``{"schema": "ajslice.ink_records/1", "inks": [{"ink_id", "name", "class", "preset", "values":
{…}, "notes"}]}``, written atomically (a temporary file, then a rename).  An empty value is ``null``: never a typical
value.  The ink table of an earlier version (`ink_table.csv`) is read into it once, on the first start, and left as it
was; the values of an even older `inks.json` are moved once as before.  A records file that cannot be read is left as
it is and nothing is written over it.

**Built-in records.** One per preset of the packaged preset table (`config/nozzles.json`), read only and never
stored: its process preset is that preset; its material values are empty; its class is set only where the shipped
preset names the material (LFP or NMC → composite, `[ASSUMED]`) — otherwise the class is empty and the record is
incomplete.  Copy to edit makes a record of the user's own.

Saving a record checks it first (`validate_record`): a missing needed field, class or preset is refused, naming the
field in the user's words; nothing is written then.  Rows of an older ink table load as they are, marked incomplete
until their class and preset are set.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence


class PresetError(ValueError):
    """A preset or an ink record that cannot be used as given (one sentence naming the field; nothing was written)."""


# --------------------------------------------------------------------------- #
# names, files and the fields
# --------------------------------------------------------------------------- #
#: the four ink classes (one ink per class in the planned print test matrix)
CLASSES = ("polymer", "metal", "ceramic", "composite")
RECORDS_FILE = "ink_records.json"
RECORDS_SCHEMA = "ajslice.ink_records/1"
#: the preset library's file schema (`gui.presets_page.PRESET_SCHEMA`): a user preset the command line reads as stored
PRESET_FILE_SCHEMA = "ajslice.preset/1"
#: the preset library's id rule (`gui.presets_page.ID_RE`): a record's id names the family of its own process values
INK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")
#: the ink table of 1.1 – 1.8 (read once into the records, left as it was), the app's ink state, and the older store
INK_TABLE_FILE = "ink_table.csv"
INK_STATE_FILE = "ink_state.json"
INKS_FILE = "inks.json"
INK_SCHEMA = "ajslice.ink_values/1"
MISSING_CELL = "[MISSING]"

#: the material values (`electrode.INK_KEYS` + the optional active fraction): (key, label, unit, min, max)
MATERIAL_VALUES = (("dried_density_g_cm3", "Dried density", "g/cm³", 0.001, 30.0),
                   ("solids_fraction", "Solids fraction (dried deposit)", "", 0.001, 1.0),
                   ("active_fraction", "Active fraction (optional)", "", 0.001, 1.0))
MATERIAL_KEYS = tuple(k for k, *_ in MATERIAL_VALUES)
#: the columns of the ink table (the app's Inks tab and Import / Export CSV); class and preset come last so a CSV of
#: an earlier version reads the same
INK_TABLE_COLUMNS = ("ink_id", "name", "dried_density_g_cm3", "solids_fraction", "active_fraction", "notes", "class",
                     "preset")
INK_TABLE_HEADERS = {"ink_id": "Ink ID", "name": "Name", "dried_density_g_cm3": "Dried density (g/cm³)",
                     "solids_fraction": "Solids fraction (dried deposit)", "active_fraction": "Active fraction "
                                                                                              "(optional)",
                     "notes": "Notes", "class": "Class", "preset": "Process preset"}

#: (preset key, the name the user meets, unit, what it does) — a preset is refused without these
NEEDED_TO_SLICE = (
    ("arc_diameter_um", "Arc diameter", "µm", "the circle the toolpath draws for one drop; a slice waits until you confirm "
                                         "it"),
    ("layer_height_um", "Layer height", "µm", "every angle and step; a slice waits until you confirm it"),
    ("min_trace_um", "Min trace", "µm", "the narrowest line printed; narrower contours are dropped and counted"),
    ("clearance_um", "Clearance", "µm", "how close two separate features may print before they fuse"),
)
#: (preset key, name, unit, what it does without a value) — a default or a stand-in is used when empty
HAS_DEFAULT = (
    ("critical_angle_deg", "Critical angle", "°", "how far a layer may pass the one below; empty: 40° (assumed), and "
                                                 "a slice waits until you confirm it"),
    ("line_width_um", "Bead width", "µm", "how wide every wall, outline and fill bead prints; empty: from the arc "
                                         "diameter"),
    ("leaning_clearance_um", "Leaning clearance", "µm", "the centre gap of leaning columns; empty: 300 µm (assumed)"),
    ("rapid_speed_mm_s", "Rapid speed", "mm/s", "travel between features, in the time estimate; empty: 12 mm/s"),
    ("line_width_by_layers", "Bead width by layers", "µm", "measured widths by layer count; empty: the bead width at "
                                                          "every height"),
    ("clearance_layers", "Clearance measured at", "layers", "the layer count the clearance was measured at; empty: "
                                                           "the clearance at every height"),
    ("pillar_drop_um", "Pillar drop", "µm", "height per pillar drop; empty: the layer height"),
    ("path_layer_um", "Wall layer", "µm", "height per wall layer; empty: the layer height"),
    ("fill_layer_um", "Fill layer", "µm", "height per fill layer; empty: the wall layer, else the layer height"),
    ("max_lean_step_um", "Max lean step", "µm", "the largest step per drop that stood; empty: the angle only"),
    ("flat_ledge_um", "Ledge limit", "µm", "the largest one-layer jut that stood; empty: the steps of the angle"),
    ("arc_stroke_um", "Arc stroke", "µm", "how wide one Arc prints; empty: one bead width (assumed)"),
    ("pad_pitch_um", "Pad pitch", "µm", "the spiral pitch of a dense pad; empty: from the bead width (assumed)"),
    ("pad_pitch_by_layers", "Pad pitch by layers", "µm", "the pad pitch by layer count; empty: the pad pitch"),
    ("joint_min_gap_um", "Joint min gap", "µm", "the smallest gap that stays open between bodies; empty: the "
                                                "clearance and a margin (assumed)"),
    ("joint_max_span_um", "Joint max span", "µm", "the longest joint arch that stands; empty: not limited"),
    ("joint_fit_um", "Pin hinge fit", "µm", "a pin's clearance in its hole; empty: the joint gap"),
    ("scan_speed_mm_s", "Scan speed (intended)", "mm/s", "written in the .lsp header and used by the time estimate"),
    ("focus_ratio", "Focus ratio (intended)", "", "written in the .lsp header only"),
    ("shutter_cycle_s", "Time per feature", "s", "used by the time estimate only; empty: not counted"),
)
#: (key, name, unit, what it does) — a slice never reads these
MODELS_ONLY = (
    ("dried_density_g_cm3", "Dried density", "g/cm³", "the areal loading of the electrode metrics"),
    ("solids_fraction", "Solids fraction", "", "the solid share of the printed, dried deposit (0–1)"),
    ("active_fraction", "Active fraction", "", "the active share of the solids (0–1), optional"),
)
#: the three groups of the add / edit form, in order: (key, title, fields)
FIELD_GROUPS = (("needed", "Needed to slice", NEEDED_TO_SLICE),
                ("default", "Has a default — changes the output", HAS_DEFAULT),
                ("models", "Used by the models only", MODELS_ONLY))
#: the preset fields that hold a table by layer count (shown, not typed, in the form)
TABLE_FIELDS = ("line_width_by_layers", "pad_pitch_by_layers")
INT_FIELDS = ("clearance_layers",)
NAMES = {k: n for _g, _t, fs in FIELD_GROUPS for k, n, _u, _w in fs}
UNITS = {k: u for _g, _t, fs in FIELD_GROUPS for k, _n, u, _w in fs}
PROCESS_KEYS = tuple(k for k, *_ in NEEDED_TO_SLICE + HAS_DEFAULT)

#: the material a shipped preset names (its label or its coupon's ink) → the class of its built-in record.
#: [ASSUMED]: an LFP or NMC electrode ink is active particles, a conductive additive and a binder — a composite
BUILTIN_CLASS = {"LFP": "composite", "NMC": "composite"}
_MATERIAL_RE = re.compile(r"\b(" + "|".join(BUILTIN_CLASS) + r")\b")


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _num_cell(key: str, text: Any) -> Optional[float]:
    """A material value as typed: "" → None; else a number within the key's range (PresetError otherwise)."""
    t = str("" if text is None else text).strip()
    if t == "" or t == MISSING_CELL:
        return None
    lim = {k: (lo, hi) for k, _l, _u, lo, hi in MATERIAL_VALUES}
    try:
        v = float(t.replace(",", ".")) if t.count(",") == 1 and "." not in t else float(t)
    except ValueError:
        raise PresetError(f"{key}: must be a number (got {t!r})") from None
    if not math.isfinite(v):
        raise PresetError(f"{key}: must be a number (got {t!r})")
    lo, hi = lim[key]
    if not lo <= v <= hi:
        raise PresetError(f"{key}: between {lo:g} and {hi:g} (got {t})")
    return v


def _cell_text(v: Optional[float]) -> str:
    return "" if v is None else f"{float(v):.10g}"


def _class_cell(text: Any) -> str:
    """A class as typed: "" (not given) or one of `CLASSES` (any case); PresetError otherwise."""
    t = str("" if text is None else text).strip().lower()
    if t and t not in CLASSES:
        raise PresetError(f"class: one of {', '.join(CLASSES)} (got {text!r})")
    return t


def fmt_value(v: Any, unit: str = "") -> str:
    """A value as the form and the command line show it ("—" for none; a table by layers as "1: 56.3, 10: 104 µm")."""
    sep = "" if unit in ("°", "") else " "
    if v is None or v == "":
        return "—"
    if isinstance(v, Mapping):
        items = sorted(v.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0)
        return ", ".join(f"{k}: {fmt_value(x)}" for k, x in items) + (f"{sep}{unit}" if unit else "")
    if _is_num(v):
        return f"{float(v):.6g}" + (f"{sep}{unit}" if unit else "")
    return str(v)


# --------------------------------------------------------------------------- #
# the presets a record points at
# --------------------------------------------------------------------------- #
def _data_dir() -> Path:
    from .appinfo import data_dir
    return data_dir()


def preset_key(pid: Any) -> Any:
    """A preset id as the preset table keys it ("300" → 300)."""
    return int(pid) if str(pid).isdigit() else str(pid)


def packaged_presets() -> dict:
    """{id: entry} of the packaged preset table (config/nozzles.json), in its own order — the built-in presets."""
    from .model import _DEFAULT_PRESET_FILE, resolve_preset_aliases
    raw = json.loads(Path(_DEFAULT_PRESET_FILE).read_text(encoding="utf-8")).get("presets") or {}
    return {str(k): dict(resolve_preset_aliases(dict(v), f"preset {k}")) for k, v in raw.items()}


def preset_entry(pid: Any, root: Optional[Path] = None) -> Optional[dict]:
    """The values of preset `pid`: the active preset table's row (the packaged table, `$AJSLICE_NOZZLES`, or a user
    preset the app has registered), else the app's own preset file `presets/<pid>.json` as stored (the app checks it
    when it loads it); None when there is none."""
    if pid is None or str(pid).strip() == "":
        return None
    from .model import NOZZLE_PRESETS, PresetTableError, resolve_preset_aliases
    k = preset_key(str(pid).strip())
    if k in NOZZLE_PRESETS:
        return dict(NOZZLE_PRESETS[k])
    from .appinfo import presets_dir
    p = presets_dir(root if root is not None else _data_dir()) / f"{pid}.json"
    try:
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(doc, dict) and doc.get("schema") == PRESET_FILE_SCHEMA and isinstance(doc.get("entry"), dict):
            return dict(resolve_preset_aliases(dict(doc["entry"]), str(pid)))
    except (OSError, ValueError, PresetTableError):
        pass
    return None


def shipped_material(entry: Mapping) -> Optional[str]:
    """The ink material a shipped preset names (its label, or its coupon record's ink), or None."""
    for text in (str(entry.get("label") or ""), str((entry.get("calibration") or {}).get("ink") or "")):
        m = _MATERIAL_RE.search(text)
        if m:
            return m.group(1)
    return None


# --------------------------------------------------------------------------- #
# one record
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class InkRecord:
    """One ink record (`kind` "built-in": read only, never stored; "user": a row of the user's records)."""
    ink_id: str
    name: str
    cls: str                       # one of CLASSES, "" = not given
    preset: str                    # the process preset's id, "" = not given
    values: dict = field(default_factory=dict)      # material key → float | None
    notes: str = ""
    kind: str = "user"
    class_note: str = ""           # where the class comes from (a built-in's: [ASSUMED] from the preset's name)

    @property
    def builtin(self) -> bool:
        return self.kind == "built-in"

    def as_row(self) -> dict:
        """The record as a row of the ink table (text cells)."""
        row = {"ink_id": self.ink_id, "name": self.name, "notes": self.notes, "class": self.cls,
               "preset": self.preset}
        row.update({k: _cell_text(self.values.get(k)) for k in MATERIAL_KEYS})
        return {k: row.get(k, "") for k in INK_TABLE_COLUMNS}

    def as_dict(self) -> dict:
        """The record as its file stores it (+ kind and the class note)."""
        return {"ink_id": self.ink_id, "name": self.name, "class": self.cls or None, "preset": self.preset or None,
                "values": {k: self.values.get(k) for k in MATERIAL_KEYS}, "notes": self.notes, "kind": self.kind,
                "class_note": self.class_note}


def _record_from_row(row: Mapping, kind: str = "user", class_note: str = "") -> InkRecord:
    vals = {}
    for k in MATERIAL_KEYS:
        try:
            vals[k] = _num_cell(k, row.get(k, ""))
        except PresetError:
            vals[k] = None
    return InkRecord(str(row.get("ink_id") or ""), str(row.get("name") or ""), str(row.get("class") or ""),
                     str(row.get("preset") or ""), vals, str(row.get("notes") or ""), kind, class_note)


def builtin_records() -> list[InkRecord]:
    """One read-only record per packaged preset: its preset is itself, its material values are empty, its class is
    set only where the shipped preset names the material (`BUILTIN_CLASS`, [ASSUMED]) — otherwise empty."""
    out = []
    for pid, entry in packaged_presets().items():
        mat = shipped_material(entry)
        cls = BUILTIN_CLASS.get(mat or "", "")
        note = (f"[ASSUMED] from the preset's name: an {mat} ink is a composite (active particles, a conductive "
                "additive and a binder)" if cls else
                "[MISSING] the shipped preset names no ink material — Copy to edit and pick the class")
        out.append(InkRecord(pid, str(entry.get("label") or pid), cls, pid, {k: None for k in MATERIAL_KEYS}, "",
                             "built-in", note))
    return out


def needed_missing(entry: Optional[Mapping]) -> list[str]:
    """The needed-to-slice values (names) a preset entry does not hold (all of them for no entry)."""
    e = entry or {}
    return [n.lower() for k, n, _u, _w in NEEDED_TO_SLICE if e.get(k) is None or e.get(k) == ""]


def validate_record(rec: Mapping, entry: Optional[Mapping], *, where: str = "ink",
                    builtin_ids: Iterable[str] = (), taken: Iterable[str] = ()) -> None:
    """Refuse a record that cannot be kept as meant — the first problem, naming the field in the user's words
    (`ink <id> › <field>: …`).  `rec` = {ink_id, name, class, preset, values, notes}; `entry` = the values of the
    preset it slices with (None: not found).  Needed: an id (the preset library's id rule; not a built-in's and not in
    `taken`), a name, a class, a preset that is found, and every value needed to slice; the material values are
    optional, within their ranges."""
    ink_id = str(rec.get("ink_id") or "").strip()
    w = f"{where} {ink_id}" if ink_id else where
    if not ink_id:
        raise PresetError(f"{where} › ink ID: missing — every ink record has one")
    if not INK_ID_RE.match(ink_id):
        raise PresetError(f"{w} › ink ID: letters, digits and . _ + - only (up to 64), e.g. AG-INK-1")
    if ink_id.isdigit():
        raise PresetError(f"{w} › ink ID: a number alone is a nozzle id of the built-in table — add a name "
                          f"(e.g. {ink_id}-ink)")
    if ink_id in set(map(str, builtin_ids)):
        raise PresetError(f"{w} › ink ID: a built-in ink has this ID — pick another")
    if ink_id in set(map(str, taken)):
        raise PresetError(f"{w} › ink ID: already one of your inks")
    if not str(rec.get("name") or "").strip():
        raise PresetError(f"{w} › name: missing — every ink record has one")
    cls = str(rec.get("class") or "").strip().lower()
    if not cls:
        raise PresetError(f"{w} › class: missing — pick {', '.join(CLASSES[:-1])} or {CLASSES[-1]}")
    if cls not in CLASSES:
        raise PresetError(f"{w} › class: one of {', '.join(CLASSES)} (got {rec.get('class')!r})")
    preset = str(rec.get("preset") or "").strip()
    if not preset:
        raise PresetError(f"{w} › process preset: missing — the preset it slices with")
    if entry is None:
        raise PresetError(f"{w} › process preset {preset}: not found in your presets or the built-in table")
    for k, name, unit, _what in NEEDED_TO_SLICE:
        v = entry.get(k)
        if v is None or v == "":
            raise PresetError(f"{w} › {name.lower()}: missing — needed to slice")
        if not _is_num(v) or float(v) <= 0:
            raise PresetError(f"{w} › {name.lower()}: a number above 0 {unit} (got {v!r})".replace("  ", " "))
    vals = rec.get("values") or {}
    for k, name, unit, lo, hi in MATERIAL_VALUES:
        v = vals.get(k)
        if v is None or v == "":
            continue
        if not _is_num(v) or not lo <= float(v) <= hi:
            raise PresetError(f"{w} › {name.split(' (')[0].lower()}: between {lo:g} and {hi:g} (got {v!r})")


# --------------------------------------------------------------------------- #
# the library: the user's records (one file) + the built-in ones
# --------------------------------------------------------------------------- #
class InkLibrary:
    """The user's ink records (`root/ink_records.json`) and the built-in ones (read only).  `rows()` / `ink_ids()`
    are the user's records as the ink table shows them (text cells; an empty material cell is [MISSING] and ajslice
    never fills in a typical value); `records()` adds the built-in ones.  The registry's `inks.csv` is never written.
    The header's ink (`selected`) is app state: `root/ink_state.json`.  `write=False` (the command line) reads
    without writing anything — not even the one-time move of an older table."""

    def __init__(self, root: Optional[Path] = None, *, write: bool = True) -> None:
        self.root = Path(root) if root is not None else _data_dir()
        self.path = self.root / RECORDS_FILE
        self.table_path = self.root / INK_TABLE_FILE
        self.state_path = self.root / INK_STATE_FILE
        self.legacy_path = self.root / INKS_FILE
        self.writable = bool(write)
        self.load_problems: list[str] = []
        self.migrated: Optional[str] = None
        self._broken: Optional[str] = None
        self._builtins: Optional[list[InkRecord]] = None
        self._state = self._read_state()
        self._from_table = 0
        self._rows = self._read()
        self._migrate()

    # ---- files
    def _read(self) -> list[dict]:
        self.load_problems = []
        if self.path.is_file():
            return self._read_records()
        if self.table_path.is_file():
            rows = self._read_table(self.table_path)
            self._from_table = len(rows)
            return rows
        return []

    def _read_records(self) -> list[dict]:
        name = self.path.name
        try:
            doc = json.loads(self.path.read_bytes().decode("utf-8-sig"))
        except (OSError, UnicodeDecodeError, ValueError) as e:
            self._broken = f"{name}: cannot be read ({e.__class__.__name__}) — left as it is; nothing is written over it"
            self.load_problems.append(self._broken)
            return []
        if not isinstance(doc, dict) or doc.get("schema") != RECORDS_SCHEMA or not isinstance(doc.get("inks"), list):
            got = doc.get("schema") if isinstance(doc, dict) else None
            self._broken = (f"{name}: not this version's ink records (schema {got!r}, this version reads "
                            f"{RECORDS_SCHEMA}) — left as it is; nothing is written over it")
            self.load_problems.append(self._broken)
            return []
        rows = []
        for i, rec in enumerate(doc["inks"], 1):
            if not isinstance(rec, dict):
                self.load_problems.append(f"{name} ink {i}: not a record — left out")
                continue
            row = {k: "" for k in INK_TABLE_COLUMNS}
            for k in ("ink_id", "name", "notes", "preset"):
                row[k] = str(rec.get(k) or "").strip()
            try:
                row["class"] = _class_cell(rec.get("class"))
            except PresetError as e:
                self.load_problems.append(f"{name} ink {row['ink_id'] or i}: {e} — read as not given")
            vals = rec.get("values") if isinstance(rec.get("values"), dict) else {}
            for k in MATERIAL_KEYS:
                v = vals.get(k)
                try:
                    row[k] = _cell_text(_num_cell(k, "" if v is None else (repr(float(v)) if _is_num(v) else v)))
                except PresetError as e:
                    self.load_problems.append(f"{name} ink {row['ink_id'] or i}: {e} — read as [MISSING]")
            rows.append(row)
        return rows

    def _read_table(self, path: Path) -> list[dict]:
        """The rows of an ink table CSV (1.1 – 1.8: ink_id, name, the three values, notes; class and preset when the
        file has them) — a bad cell is read as empty and said."""
        try:
            text = path.read_bytes().decode("utf-8-sig")
        except (OSError, UnicodeDecodeError) as e:
            self.load_problems.append(f"{path.name}: cannot read ({e}) — left as it is")
            return []
        rd = csv.DictReader(io.StringIO(text, newline=""))
        if not rd.fieldnames or "ink_id" not in rd.fieldnames:
            self.load_problems.append(f"{path.name}: no ink_id column — left as it is")
            return []
        rows = []
        for i, r in enumerate(rd, 2):
            row = {k: str(r.get(k) or "").strip() for k in INK_TABLE_COLUMNS}
            for k in MATERIAL_KEYS:
                try:
                    _num_cell(k, row[k])
                except PresetError as e:
                    self.load_problems.append(f"{path.name} line {i}: {e} — read as [MISSING]")
            try:
                row["class"] = _class_cell(row["class"])
            except PresetError as e:
                self.load_problems.append(f"{path.name} line {i}: {e} — read as not given")
                row["class"] = ""
            rows.append(row)
        return rows

    def _atomic(self, path: Path, text: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=str(self.root))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def _check_writable(self) -> None:
        if self._broken:
            raise PresetError(f"Not saved: {self._broken}")
        if not self.writable:
            raise PresetError("Not saved: this ink library was opened read only")

    def _write(self) -> None:
        self._check_writable()
        self._atomic(self.path, self.to_json())

    def to_json(self) -> str:
        """The user's records as their file stores them."""
        inks = []
        for r in self._rows:
            vals = {}
            for k in MATERIAL_KEYS:
                try:
                    vals[k] = _num_cell(k, r.get(k, ""))
                except PresetError:
                    vals[k] = None
            inks.append({"ink_id": r.get("ink_id", ""), "name": r.get("name", ""), "class": r.get("class") or None,
                         "preset": r.get("preset") or None, "values": vals, "notes": r.get("notes", "")})
        doc = {"schema": RECORDS_SCHEMA,
               "about": "Your ink records: one per ink, with its class, the process preset it slices with and its "
                        "material values (used by the electrode metrics only). An empty value is null, never a "
                        "typical value. Built-in inks are not stored here.",
               "inks": inks}
        return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"

    def to_csv(self) -> str:
        buf = io.StringIO(newline="")
        w = csv.DictWriter(buf, fieldnames=list(INK_TABLE_COLUMNS), lineterminator="\r\n")
        w.writeheader()
        for r in self._rows:
            w.writerow({k: r.get(k, "") for k in INK_TABLE_COLUMNS})
        return buf.getvalue()

    def _read_state(self) -> dict:
        try:
            d = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except (OSError, ValueError):
            pass
        return {}

    def _write_state(self) -> None:
        if self.writable:
            self._atomic(self.state_path, json.dumps(self._state, indent=2, ensure_ascii=False))

    def _migrate(self) -> None:
        """Once, on the first start: the rows of the earlier ink table (`ink_table.csv`, left as it was) become the
        records file; then, as before, the values an older ajslice kept in inks.json become rows (only the values
        typed there; nothing is filled in).  `migrated` is the one line saying so.  Nothing is written when the
        library is read only."""
        lines = []
        if self._from_table and self.writable and not self._broken:
            self._write()
            n = self._from_table
            lines.append(f"{n} ink of the earlier ink table is now an ink record — set its class and process preset."
                         if n == 1 else f"{n} inks of the earlier ink table are now ink records — set their class "
                                        "and process preset.")
        if self._state.get("moved_from_inks_json") is None and self.legacy_path.is_file() and self.writable \
                and not self._broken:
            moved = self._move_inks_json()
            if moved:
                lines.append(moved)
        self.migrated = " ".join(lines) or None

    def _move_inks_json(self) -> Optional[str]:
        try:
            d = json.loads(self.legacy_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(d, dict) or d.get("schema") != INK_SCHEMA or not isinstance(d.get("inks"), dict):
            return None
        have = set(self.ink_ids())
        n = 0
        for ink_id, rec in d["inks"].items():
            vals = dict((rec or {}).get("values") or {})
            ink_id = str(ink_id).strip()
            if not ink_id or ink_id in have:
                continue
            row = {k: "" for k in INK_TABLE_COLUMNS}
            row["ink_id"] = ink_id
            for k in MATERIAL_KEYS:
                v = vals.get(k)
                if v is not None and _is_num(v):
                    row[k] = _cell_text(float(v))
            self._rows.append(row)
            have.add(ink_id)
            n += 1
        when = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        self._state["moved_from_inks_json"] = {"inks": n, "at": when}
        if d.get("selected") and not self._state.get("selected"):
            self._state["selected"] = str(d["selected"])
        if n:
            self._write()
        self._write_state()
        if not n:
            return None
        return f"Moved the values of {n} ink{'s' if n != 1 else ''} from inks.json into this table (once; inks.json " \
               f"is left as it was)."

    # ---- the user's records as the ink table shows them
    def rows(self) -> list[dict]:
        return [dict(r) for r in self._rows]

    def ink_ids(self) -> list[str]:
        out: list[str] = []
        for r in self._rows:
            i = r.get("ink_id") or ""
            if i and i not in out:
                out.append(i)
        return out

    def row_index(self, ink_id: Optional[str]) -> Optional[int]:
        return next((i for i, r in enumerate(self._rows) if ink_id and r.get("ink_id") == str(ink_id)), None)

    def _check_id(self, ink_id: str, row: Optional[int]) -> str:
        ink_id = str(ink_id or "").strip()
        if ink_id and any(r.get("ink_id") == ink_id for j, r in enumerate(self._rows) if j != row):
            raise PresetError(f"ink_id {ink_id!r} is already a row of the table")
        if ink_id and ink_id in self.builtin_ids():
            raise PresetError(f"ink_id {ink_id!r} is a built-in ink — pick another")
        return ink_id

    def add_row(self, ink_id: str = "", **cells: Any) -> int:
        """A new row with only what is given (its other cells empty = [MISSING]; an incomplete record until its class
        and preset are set); returns its index.  The app's *Add an ink…* form adds a whole record (`add_record`)."""
        self._check_writable()
        row = {k: "" for k in INK_TABLE_COLUMNS}
        row["ink_id"] = self._check_id(ink_id, None)
        for k, v in cells.items():
            row[k] = self._clean(k, v)
        self._rows.append(row)
        self._write()
        return len(self._rows) - 1

    def delete_row(self, index: int) -> dict:
        self._check_writable()
        gone = self._rows.pop(int(index))
        if gone.get("ink_id") and gone["ink_id"] == self._state.get("selected"):
            self._state["selected"] = None
            self._write_state()
        self._write()
        return gone

    def _clean(self, key: str, text: Any) -> str:
        if key not in INK_TABLE_COLUMNS:
            raise PresetError(f"{key}: not a column of the ink table ({', '.join(INK_TABLE_COLUMNS)})")
        if key in MATERIAL_KEYS:
            return _cell_text(_num_cell(key, text))
        if key == "class":
            return _class_cell(text)
        return str("" if text is None else text).strip()

    def set_cell(self, index: int, key: str, text: Any) -> str:
        """One cell as the user typed it (validated: an ink_id once, a number in range, a class of `CLASSES`, "" =
        [MISSING]); the records file is written at once.  Returns the stored text."""
        index = int(index)
        if key == "ink_id":
            val = self._check_id(text, index)
        else:
            val = self._clean(key, text)
        if self._rows[index].get(key) != val:
            self._check_writable()
            old = self._rows[index].get("ink_id")
            self._rows[index][key] = val
            if key == "ink_id" and old and old == self._state.get("selected"):
                self._state["selected"] = val or None
                self._write_state()
            self._write()
        return val

    # ---- by ink_id (the header, Settings › Ink, the electrode card, the records)
    def values(self, ink_id: Optional[str]) -> dict:
        """{key: float | None} for the three material values (None = [MISSING]; a built-in ink has none)."""
        i = self.row_index(ink_id)
        r = self._rows[i] if i is not None else {}
        out = {}
        for k in MATERIAL_KEYS:
            try:
                out[k] = _num_cell(k, r.get(k, ""))
            except PresetError:
                out[k] = None
        return out

    def set_values(self, ink_id: str, values: Mapping[str, Optional[float]]) -> dict:
        """The values typed for `ink_id` (Settings › Ink while it is the header's ink; None clears one) → its row (a
        new row when the table has none yet).  A built-in ink is read only: refused."""
        ink_id = str(ink_id or "").strip()
        if not ink_id:
            raise PresetError("an ink_id is needed")
        if self.is_builtin(ink_id):
            raise PresetError(f"{ink_id}: a built-in ink is read only — Copy to edit makes one of your own")
        clean = {}
        for k, v in values.items():
            if k not in MATERIAL_KEYS:
                raise PresetError(f"{k}: not an ink value ({', '.join(MATERIAL_KEYS)})")
            if v is not None and not _is_num(v):
                raise PresetError(f"{k}: must be a number (got {v!r})")
            clean[k] = _cell_text(_num_cell(k, "" if v is None else repr(float(v))))
        i = self.row_index(ink_id)
        if i is None:
            if not any(clean.values()):
                return self.values(ink_id)
            self._check_writable()
            self._rows.append({**{k: "" for k in INK_TABLE_COLUMNS}, "ink_id": ink_id})
            i = len(self._rows) - 1
        row = self._rows[i]
        if any(row.get(k) != v for k, v in clean.items()):
            self._check_writable()
            row.update(clean)
            self._write()
        return self.values(ink_id)

    def ink_dict(self, ink_id: Optional[str]) -> dict:
        """The ink for `electrode.electrode_metrics` — only the filled values, its name = the ink_id ({} = none)."""
        if not ink_id:
            return {}
        vals = {k: v for k, v in self.values(ink_id).items() if v is not None}
        return {**vals, "name": str(ink_id), "ink_id": str(ink_id)}

    def missing(self, ink_id: Optional[str]) -> list[str]:
        v = self.values(ink_id) if ink_id else {}
        return [k for k in ("dried_density_g_cm3", "solids_fraction") if v.get(k) is None]

    @property
    def selected(self) -> Optional[str]:
        s = self._state.get("selected")
        return str(s) if s else None

    def select(self, ink_id: Optional[str]) -> None:
        ink_id = (str(ink_id).strip() or None) if ink_id else None
        if self._state.get("selected") != ink_id:
            self._state["selected"] = ink_id
            self._write_state()

    # ---- records (built-in + yours)
    def builtin_records(self) -> list[InkRecord]:
        if self._builtins is None:
            self._builtins = builtin_records()
        return list(self._builtins)

    def builtin_ids(self) -> list[str]:
        return [r.ink_id for r in self.builtin_records()]

    def is_builtin(self, ink_id: Optional[str]) -> bool:
        """A built-in ink's id (and no row of yours holds it)."""
        return bool(ink_id) and str(ink_id) in self.builtin_ids() and self.row_index(ink_id) is None

    def user_records(self) -> list[InkRecord]:
        return [_record_from_row(r) for r in self._rows]

    def records(self) -> list[InkRecord]:
        """The built-in records (read only), then yours."""
        mine = set(self.ink_ids())
        return [b for b in self.builtin_records() if b.ink_id not in mine] + self.user_records()

    def all_ids(self) -> list[str]:
        """Every ink id the app offers: yours first, then the built-in ones."""
        mine = self.ink_ids()
        return mine + [i for i in self.builtin_ids() if i not in mine]

    def record(self, ink_id: Optional[str]) -> Optional[InkRecord]:
        i = self.row_index(ink_id)
        if i is not None:
            return _record_from_row(self._rows[i])
        return next((b for b in self.builtin_records() if ink_id and b.ink_id == str(ink_id)), None)

    def incomplete(self, rec: InkRecord, lookup: Optional[Callable[[str], Optional[Mapping]]] = None) -> list[str]:
        """What a record still lacks, in plain words ([] = complete): its class, its process preset (or the preset is
        not found), a value needed to slice."""
        out = []
        if not rec.cls:
            out.append("class")
        if not rec.preset:
            out.append("process preset")
        else:
            entry = (lookup or (lambda p: preset_entry(p, self.root)))(rec.preset)
            if entry is None:
                out.append(f"process preset {rec.preset} (not found)")
            else:
                out.extend(needed_missing(entry))
        return out

    def add_record(self, rec: Mapping, entry: Optional[Mapping]) -> int:
        """A whole record from the app's form: checked first (`validate_record`; nothing is written when refused),
        then a new row; returns its index."""
        validate_record(rec, entry, builtin_ids=self.builtin_ids(), taken=self.ink_ids())
        self._check_writable()
        self._rows.append(self._row_of(rec))
        self._write()
        return len(self._rows) - 1

    def update_record(self, ink_id: str, rec: Mapping, entry: Optional[Mapping]) -> int:
        """A record of yours saved again from the form (its id stays): checked first; a built-in ink is refused."""
        if self.is_builtin(ink_id):
            raise PresetError(f"ink {ink_id}: a built-in ink is read only — Copy to edit makes one of your own")
        i = self.row_index(ink_id)
        if i is None:
            raise PresetError(f"ink {ink_id}: not one of your inks")
        rec = {**dict(rec), "ink_id": ink_id}
        validate_record(rec, entry, builtin_ids=self.builtin_ids(),
                        taken=[x for j, x in enumerate(r.get("ink_id") for r in self._rows) if j != i and x])
        self._check_writable()
        self._rows[i] = self._row_of(rec)
        self._write()
        return i

    @staticmethod
    def _row_of(rec: Mapping) -> dict:
        row = {k: "" for k in INK_TABLE_COLUMNS}
        row.update({"ink_id": str(rec.get("ink_id") or "").strip(), "name": str(rec.get("name") or "").strip(),
                    "class": _class_cell(rec.get("class")), "preset": str(rec.get("preset") or "").strip(),
                    "notes": str(rec.get("notes") or "").strip()})
        vals = rec.get("values") or {}
        for k in MATERIAL_KEYS:
            v = vals.get(k)
            row[k] = _cell_text(_num_cell(k, "" if v is None else repr(float(v))))
        return row

    # ---- Import / Export CSV
    def export_csv(self, path: Path) -> Path:
        Path(path).write_text(self.to_csv(), encoding="utf-8", newline="")
        return Path(path)

    def import_csv(self, path: Path) -> tuple[int, int]:
        """Rows of a CSV with an ink_id column (the other known columns optional — an earlier version's table reads
        as it is —, unknown ones ignored) into your records: a new ink_id is a new row, an existing one gets the
        file's non-empty cells.  Every cell is checked first: a bad file is refused naming the line and the column,
        and nothing is written.  (added, updated)."""
        p = Path(path)
        try:
            text = p.read_bytes().decode("utf-8-sig")
        except (OSError, UnicodeDecodeError) as e:
            raise PresetError(f"{p.name}: cannot read ({e})") from None
        rd = csv.DictReader(io.StringIO(text, newline=""))
        if not rd.fieldnames or "ink_id" not in rd.fieldnames:
            raise PresetError(f"{p.name}: no ink_id column")
        cols = [c for c in INK_TABLE_COLUMNS if c in rd.fieldnames]
        got: list[dict] = []
        seen: set = set()
        builtin = set(self.builtin_ids())
        for i, r in enumerate(rd, 2):
            ink_id = str(r.get("ink_id") or "").strip()
            if not ink_id:
                continue
            if ink_id in seen:
                raise PresetError(f"{p.name} line {i}: ink_id {ink_id!r} twice")
            if ink_id in builtin:
                raise PresetError(f"{p.name} line {i}: ink_id {ink_id!r} is a built-in ink — rename it in the file")
            seen.add(ink_id)
            row = {}
            for k in cols:
                try:
                    row[k] = self._clean(k, r.get(k))
                except PresetError as e:
                    raise PresetError(f"{p.name} line {i}: {e}") from None
            row["ink_id"] = ink_id
            got.append(row)
        added = updated = 0
        for row in got:
            i = self.row_index(row["ink_id"])
            if i is None:
                self._rows.append({**{k: "" for k in INK_TABLE_COLUMNS}, **row})
                added += 1
            else:
                new = {k: v for k, v in row.items() if v != ""}
                if any(self._rows[i].get(k) != v for k, v in new.items()):
                    self._rows[i].update(new)
                    updated += 1
        if added or updated:
            self._write()
        return added, updated


# --------------------------------------------------------------------------- #
# the command line: `ajslice inks list | show <id>` (read only)
# --------------------------------------------------------------------------- #
def _state_text(lib: InkLibrary, rec: InkRecord) -> str:
    miss = lib.incomplete(rec)
    return "complete" if not miss else "incomplete: " + ", ".join(miss)


def _class_text(rec: InkRecord) -> str:
    if not rec.cls:
        return "— [MISSING]"
    return rec.cls + (" [ASSUMED]" if "[ASSUMED]" in rec.class_note else "")


def record_lines(lib: InkLibrary, rec: InkRecord) -> list[str]:
    """`ajslice inks show`: the record, its preset's values in the three groups (the names the user meets), and its
    material values; "—" where there is no value."""
    entry = preset_entry(rec.preset, lib.root) if rec.preset else None
    out = [f"ink {rec.ink_id} — {'built-in (read only)' if rec.builtin else 'yours'}",
           f"  name: {rec.name or '—'}",
           f"  class: {rec.cls or '—'}" + (f" — {rec.class_note}" if rec.class_note else ""),
           f"  process preset: {rec.preset or '— [MISSING]'}" + (" (not found)" if rec.preset and entry is None
                                                                  else ""),
           f"  record: {_state_text(lib, rec)}"]
    for g, title, fields in FIELD_GROUPS:
        out.append(f"  {title.lower()}:")
        for k, name, unit, what in fields:
            v = rec.values.get(k) if g == "models" else (entry or {}).get(k)
            out.append(f"    {name.lower()}: {fmt_value(v, unit)}" + ("" if v is not None or g == "models" else
                                                                       f"  ({what})" if g == "default" else ""))
    if rec.notes:
        out.append(f"  notes: {rec.notes}")
    return out


def cmd_list(a) -> int:
    lib = InkLibrary(Path(a.data) if a.data else None, write=False)
    recs = lib.records()
    if a.json:
        print(json.dumps({"file": str(lib.path), "problems": lib.load_problems,
                          "inks": [{**r.as_dict(), "incomplete": lib.incomplete(r)} for r in recs]},
                         indent=1, ensure_ascii=False))
        return 0
    cols = ("ink id", "kind", "class", "preset", "record", "name")
    table = [(r.ink_id, "built-in" if r.builtin else "yours", _class_text(r), r.preset or "—", _state_text(lib, r),
              r.name or "—") for r in recs]
    w = [max(len(c), *(len(t[i]) for t in table)) if table else len(c) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w[i]) for i, c in enumerate(cols)).rstrip())
    for t in table:
        print("  ".join(t[i].ljust(w[i]) for i in range(len(cols))).rstrip())
    n_b = sum(1 for r in recs if r.builtin)
    print(f"{len(recs)} ink record(s): {n_b} built-in, {len(recs) - n_b} yours — {lib.path} (read only here; add and "
          "edit inks in the app: Presets & inks › Inks)")
    for p in lib.load_problems:
        print(f"note: {p}")
    return 0


def cmd_show(a) -> int:
    lib = InkLibrary(Path(a.data) if a.data else None, write=False)
    rec = lib.record(a.ink_id)
    if rec is None:
        print(f"error: no ink {a.ink_id!r} — the ink ids: {', '.join(lib.all_ids()) or 'none'}", file=sys.stderr)
        return 2
    if a.json:
        from .model import record_key                     # the keys a record prints (an earlier name kept)
        entry = preset_entry(rec.preset, lib.root) if rec.preset else None
        print(json.dumps({**rec.as_dict(), "incomplete": lib.incomplete(rec),
                          "preset_values": {g: {record_key(k): (rec.values.get(k) if g == "models"
                                                                else (entry or {}).get(k))
                                                for k, *_ in fields} for g, _t, fields in FIELD_GROUPS}},
                         indent=1, ensure_ascii=False))
        return 0
    print("\n".join(record_lines(lib, rec)))
    return 0


def build_parser(sub) -> None:
    """`ajslice inks list | show <id>`: the ink records, read only (the app adds and edits them)."""
    p = sub.add_parser("inks", help="the ink records (built-in and yours), read only: list them or show one; add and "
                                    "edit inks in the app (Presets & inks › Inks)")
    s = p.add_subparsers(dest="inks_cmd", required=True)
    ls = s.add_parser("list", help="every ink record: its class, process preset and whether it is complete")
    ls.add_argument("--data", metavar="DIR", help="the app's data folder (default: the app's own, or $AJSLICE_DATA)")
    ls.add_argument("--json", action="store_true", help="print the records as JSON")
    ls.set_defaults(func=cmd_list)
    sh = s.add_parser("show", help="one ink record: its class, its preset's values in three groups (needed to slice / "
                                   "has a default — changes the output / used by the models only), its material "
                                   "values")
    sh.add_argument("ink_id", help="the ink's id (ajslice inks list)")
    sh.add_argument("--data", metavar="DIR", help="the app's data folder (default: the app's own, or $AJSLICE_DATA)")
    sh.add_argument("--json", action="store_true", help="print the record as JSON")
    sh.set_defaults(func=cmd_show)


__all__ = ["PresetError", "CLASSES", "RECORDS_FILE", "RECORDS_SCHEMA", "MATERIAL_VALUES", "MATERIAL_KEYS",
           "INK_TABLE_COLUMNS", "NEEDED_TO_SLICE", "HAS_DEFAULT", "MODELS_ONLY", "FIELD_GROUPS", "BUILTIN_CLASS",
           "InkRecord", "InkLibrary", "builtin_records", "preset_entry", "validate_record", "needed_missing",
           "record_lines", "build_parser"]
