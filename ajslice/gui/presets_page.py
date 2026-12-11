"""
ajslice.gui.presets_page — the preset and ink library (v1.1 D4, module; desktop GUI design notes).

*Presets & inks…* (the ⋯ menu, Settings › Machine's "Library…", the header ink button) opens one sheet with two tabs.

**Presets**
  * built-in: the packaged `config/nozzles.json` (read only, marked "built-in"); a table named by `$AJSLICE_NOZZLES`
    adds its own rows (read only, "from AJSLICE_NOZZLES");
  * yours: one JSON file each in the app-data presets folder — `%APPDATA%\\ajslice\\presets\\` on Windows, the
    platform's app-data dir elsewhere (`data_dir()`; `$AJSLICE_DATA` overrides it, the tests and the headless
    screenshots use a temporary one).  A file is written once and never replaced: a fit or an edit makes the next
    version `<family>_v02`, `_v03`, … (`PresetLibrary.save_new`, open mode "x").
  * every value shows its provenance — measured / borrowed / assumed / verify / preset / yours — with the coupon or
    image set and the date from the preset's own notes (`provenance`);
  * Use (the header preset), Duplicate & edit (a user copy; built-ins are never edited), Diff (only the values that
    differ), Import / Export JSON — validated against the loader's schema (`validate_entry`: `model._PRESET_FIELDS`
    + label / notes / calibration, the types `ProcessProfile` takes); a bad file is refused naming the field.
  * user presets are registered in the in-memory preset table (`model.NOZZLE_PRESETS`) so the header, the verdict,
    the optimizer and the export use them like any preset; the files on disk are never touched by that.

**Inks** (v1.1 fix round 2, F4 — process rule: "if we're going to have an ink record, make it just a table which
the user can fill in")
  * ONE editable table: a row per ink — `ink_id`, a name, the values the electrode metrics need
    (`dried_density_g_cm3`, `solids_fraction`: the solid share of the printed, dried volume), the optional
    `active_fraction`, and notes.  Rows are the user's to add and delete; new cells start empty ([MISSING]) and the app
    never fills in a typical value or works one out from a composition.
  * stored in the app's own data as `ink_table.csv` (the user can open it too); Import / Export CSV.
  * the registry's `inks.csv` (Settings › Records) is never written: its ink_ids are only suggested in the ink_id
    cell.  inks.csv's `solids_loading_wt_pct` is the wet ink's solids by weight — never copied across.
  * the values an older ajslice kept in `inks.json` are moved into the table once, on first start (said in one line).
"""
from __future__ import annotations

import copy
import csv
import datetime as dt
import hashlib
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

# --------------------------------------------------------------------------- #
# where the app keeps its own data
# --------------------------------------------------------------------------- #
ENV_DATA = "AJSLICE_DATA"
PRESET_SCHEMA = "ajslice.preset/1"
INK_SCHEMA = "ajslice.ink_values/1"
INKS_FILE = "inks.json"
VERSION_RE = re.compile(r"^(?P<family>.+?)_v(?P<n>\d{2,})$")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,63}$")


def data_dir() -> Path:
    """The app's own data folder: `$AJSLICE_DATA`, else `%APPDATA%\\ajslice` (Windows), `~/Library/Application
    Support/ajslice` (macOS), `$XDG_DATA_HOME/ajslice` or `~/.local/share/ajslice`."""
    env = os.environ.get(ENV_DATA)
    if env:
        return Path(env).expanduser()
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "ajslice"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ajslice"
    return Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "ajslice"


def presets_dir(root: Optional[Path] = None) -> Path:
    return Path(root or data_dir()) / "presets"


class PresetError(ValueError):
    """A preset that cannot be used as given (one sentence naming the field; nothing was written)."""


# --------------------------------------------------------------------------- #
# the schema (the loader's: model._PRESET_FIELDS + label / notes / calibration)
# --------------------------------------------------------------------------- #
def _preset_fields() -> tuple[str, ...]:
    from .. import model
    return tuple(model._PRESET_FIELDS)                     # noqa: SLF001 — the loader's own list, read only


META_FIELDS = ("label", "notes", "calibration")
DICT_FIELDS = ("line_width_by_layers", "pad_pitch_by_layers")
INT_FIELDS = ("clearance_layers",)
#: may be 0 (a gap of zero, an untimed feature); every other number must be > 0
ZERO_OK = ("clearance_um", "leaning_clearance_um", "shutter_cycle_s")
#: what every built-in preset has (a user preset without them would fall back to dataclass defaults silently)
REQUIRED = ("label", "droplet_um", "min_trace_um", "layer_height_um", "clearance_um")
#: the values shown in the library, in order: (field, label, unit)
SHOWN = (("droplet_um", "Droplet", "µm"), ("layer_height_um", "Layer height", "µm"),
         ("critical_angle_deg", "Critical angle", "°"), ("min_trace_um", "Min trace", "µm"),
         ("clearance_um", "Clearance", "µm"), ("clearance_layers", "Clearance measured at", "layers"),
         ("line_width_um", "Line width", "µm"), ("line_width_by_layers", "Line width by layers", "µm"),
         ("leaning_clearance_um", "Leaning clearance", "µm"), ("scan_speed_mm_s", "Scan speed (intended)", "mm/s"),
         ("focus_ratio", "Focus ratio (intended)", ""), ("rapid_speed_mm_s", "Rapid speed", "mm/s"),
         ("shutter_cycle_s", "Time per feature", "s"), ("pillar_drop_um", "Pillar drop", "µm"),
         ("path_layer_um", "Wall layer", "µm"), ("fill_layer_um", "Fill layer", "µm"),
         ("max_lean_step_um", "Max lean step", "µm"), ("pad_pitch_um", "Pad pitch", "µm"),
         ("pad_pitch_by_layers", "Pad pitch by layers", "µm"), ("joint_min_gap_um", "Joint min gap", "µm"),
         ("joint_max_span_um", "Joint max span", "µm"), ("joint_fit_um", "Pin hinge fit", "µm"))
LABELS = {f: lab for f, lab, _u in SHOWN}
UNITS = {f: u for f, _l, u in SHOWN}
#: the numbers Duplicate & edit offers (the dict tables keep the base's values)
EDITABLE = tuple(f for f, _l, _u in SHOWN if f not in DICT_FIELDS)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_entry(entry: Any, where: str = "preset") -> None:
    """Refuse an entry the preset loader would not take as meant — the first problem, naming the field
    (`<where> › <field>: …`).  The schema is the loader's: `model._PRESET_FIELDS` + label / notes / calibration,
    with the types `ProcessProfile` takes; then the entry must build a ProcessProfile."""
    if not isinstance(entry, Mapping):
        raise PresetError(f"{where}: a preset is a JSON object of fields (got {type(entry).__name__})")
    fields_ = _preset_fields()
    known = set(fields_) | set(META_FIELDS)
    for k in entry:
        if k not in known:
            raise PresetError(f"{where} › {k}: not a preset field (the loader knows {', '.join(fields_)}, label, "
                              "notes, calibration)")
    for k in REQUIRED:
        if k not in entry:
            raise PresetError(f"{where} › {k}: missing (every preset has {', '.join(REQUIRED)})")
    for k, v in entry.items():
        w = f"{where} › {k}"
        if k == "label":
            if not isinstance(v, str) or not v.strip():
                raise PresetError(f"{w}: must be a non-empty text")
        elif k == "notes":
            if not isinstance(v, Mapping) or any(not isinstance(a, str) or not isinstance(b, str)
                                                 for a, b in v.items()):
                raise PresetError(f"{w}: must map a field to its source text ({{\"droplet_um\": \"measured …\"}})")
            bad = [a for a in v if a not in fields_]
            if bad:
                raise PresetError(f"{w} › {bad[0]}: a note for a field that is not a preset field")
        elif k == "calibration":
            if not isinstance(v, Mapping):
                raise PresetError(f"{w}: must be a JSON object (the coupon's record)")
        elif k in DICT_FIELDS:
            if not isinstance(v, Mapping) or not v:
                raise PresetError(f"{w}: must map a layer count to µm ({{\"1\": 56.3, \"10\": 104}})")
            for n, val in v.items():
                if not re.fullmatch(r"\d+", str(n)) or int(n) < 1:
                    raise PresetError(f"{w} › {n}: a layer count must be a whole number ≥ 1")
                if not _is_num(val) or float(val) <= 0:
                    raise PresetError(f"{w} › {n}: must be a positive number of µm (got {val!r})")
        elif k in INT_FIELDS:
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise PresetError(f"{w}: must be a whole number ≥ 1 (got {v!r})")
        else:
            if not _is_num(v):
                raise PresetError(f"{w}: must be a number (got {v!r})")
            if k == "critical_angle_deg" and not 0 < float(v) <= 90:
                raise PresetError(f"{w}: from the substrate, above 0 and at most 90° (got {v!r})")
            if float(v) < 0 or (float(v) == 0 and k not in ZERO_OK):
                raise PresetError(f"{w}: must be {'≥ 0' if k in ZERO_OK else '> 0'} (got {v!r})")
    try:
        from ..model import ProcessProfile
        ProcessProfile(nozzle_um=0, **{k: entry[k] for k in fields_ if k in entry})
    except Exception as exc:                                # pragma: no cover — the checks above catch it first
        raise PresetError(f"{where}: the preset loader cannot use it ({exc.__class__.__name__}: {exc})") from exc


def check_id(pid: str) -> None:
    if not isinstance(pid, str) or not ID_RE.match(pid):
        raise PresetError(f"preset id {pid!r}: letters, digits and . _ + - only (up to 64), e.g. 300-LFP-INK-8")
    if pid.isdigit():
        raise PresetError(f"preset id {pid!r}: a number alone is a nozzle id of the built-in table — add a name "
                          f"(e.g. {pid}-mine)")


def family_of(pid: Any) -> str:
    """'300-measured_v02' → '300-measured' (a preset without a version suffix is its own family)."""
    m = VERSION_RE.match(str(pid))
    return m.group("family") if m else str(pid)


def version_of(pid: Any) -> Optional[int]:
    m = VERSION_RE.match(str(pid))
    return int(m.group("n")) if m else None


def _canon(v: Any) -> Any:
    """A value in a form two presets can be compared by (numbers as floats, dict keys as text)."""
    if isinstance(v, Mapping):
        return {str(k): _canon(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if _is_num(v):
        return round(float(v), 9)
    return v


def entry_hash(entry: Mapping) -> str:
    """SHA-256 of the entry's VALUES (the notes and the label are left out: the same numbers are the same preset)."""
    vals = {k: _canon(v) for k, v in entry.items() if k not in META_FIELDS}
    return hashlib.sha256(json.dumps(vals, sort_keys=True).encode()).hexdigest()


def _short(t: str, n: int = 40) -> str:
    return t if len(t) <= n else t[: n - 1] + "…"


def fmt_value(v: Any, unit: str = "") -> str:
    sep = "" if unit in ("°", "") else " "
    if v is None or v == "":
        return "—"
    if isinstance(v, Mapping):
        return ", ".join(f"{k}: {fmt_value(x)}" for k, x in sorted(v.items(), key=lambda kv: int(kv[0])
                                                                      if str(kv[0]).isdigit() else 0)) + \
            (f"{sep}{unit}" if unit else "")
    if _is_num(v):
        s = f"{float(v):.6g}"
        return s + (f"{sep}{unit}" if unit else "")
    return str(v)


# --------------------------------------------------------------------------- #
# provenance of one value
# --------------------------------------------------------------------------- #
#: tag → the TagLabel style the settings panel uses (adapters.TAG_STYLE) + borrowed
TAG_STYLE = {"measured": "measured", "borrowed": "verify", "assumed": "assumed", "verify": "verify",
             "preset": "preset", "yours": "user", "default": "default"}


def provenance(entry: Mapping, f: str, user_fields: Iterable[str] = ()) -> tuple[str, str]:
    """(tag, source) of field `f` of a preset entry: "yours" (typed in Duplicate & edit), "measured" (a note that
    starts with "measured": the coupon or image set + its date are in it), "borrowed" (BORROWED from another
    ink), "assumed" / "verify" (the note's marker), "preset" (a note without a marker), "default" (not in the preset:
    the loader's default)."""
    notes = entry.get("notes") or {}
    note = str(notes.get(f, "") or "")
    if f in set(user_fields):
        return "yours", note or "typed in the preset library"
    if f not in entry:
        return "default", "not in this preset — the loader's default"
    low = note.lower()
    if low.startswith("measured"):
        return "measured", note
    if "borrowed" in low:
        return "borrowed", note
    if "[assumed" in low:
        return "assumed", note
    if "[verify" in low:
        return "verify", note
    if f == "layer_height_um" and not low.startswith("measured"):
        return "assumed", note or "[ASSUMED] layer height estimate"
    if note:
        return "preset", note
    return "preset", "preset value (no source note)"


# --------------------------------------------------------------------------- #
# v1.6 work-package: the Assumptions tab — the process values of a preset, measured or assumed, with the date when measured
# --------------------------------------------------------------------------- #
#: (field, label, unit, what it decides, the print that measures it)
PROCESS_VALUES = (
    ("layer_height_um", "Layer height", "µm", "every angle and step: a layer may pass the one below by the layer height "
     "÷ tan(critical angle)", "the coupon's pillar rows (height per drop)"),
    ("critical_angle_deg", "Critical angle", "°", "how far a layer may pass the one below, and how steep added support "
     "and struts rise (from the substrate; 90° is vertical)", "the coupon's lean rows"),
    ("droplet_um", "Droplet", "µm", "the size of a drop column and of a pin of one drop; the noise limits",
     "the R15 pillar array"),
    ("line_width_um", "Line width", "µm", "how wide every wall, outline and fill bead prints", "the coupon's line rows"),
    ("arc_stroke_um", "Arc stroke", "µm", "how wide a drop column prints: stroke ÷ 2 + Arc radius − droplet ÷ 2",
     "the coupon's Arc row"),
    ("clearance_um", "Clearance", "µm", "how close two separate features may print before they fuse",
     "the coupon's gap comb"),
    ("joint_fit_um", "Pin fit", "µm", "a pin's clearance in its hole, each side", "the joint coupon's fit row"),
)
_DATE_RE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")


def assumption_status(note: str, tag: str = "") -> dict:
    """{"status": "measured 2026-10-28" | "assumed" | "borrowed" | …, "_tip_status": the note, "_badge_status": "warn"
    for an assumed value} — the Measured / assumed cell of the Assumptions tab."""
    note = str(note or "")
    low = note.lower()
    if not tag:
        tag = "measured" if low.startswith("measured") else ("borrowed" if "borrowed" in low else "assumed")
    # the measurement's date: the coupon's (or the image set's) when the note names one, else the note's last date
    m = re.search(r"(?:coupon|images?)\D{0,24}(20\d\d-\d\d-\d\d)", note) or (list(_DATE_RE.finditer(note)) or [None])[-1]
    status = {"measured": f"measured {m.group(1)}" if m else "measured", "yours": "your value",
              "borrowed": "borrowed (another ink's measurement)", "verify": "to verify",
              "preset": "validated" if low.startswith("validated") else "preset value",
              "default": "assumed (the default)"}.get(tag, "assumed")
    out = {"status": status, "_tip_status": ui_marks(note) if note else status}
    if not status.startswith(("measured", "your value", "validated")):
        out["_badge_status"] = "warn"
    return out


def process_rows(entry: Mapping, user_fields: Iterable[str] = ()) -> list[dict]:
    """The Assumptions tab's process rows of a preset entry: the value now, measured (with its date) or assumed, what it
    decides and the print that measures it.  A value the preset does not hold says what stands in for it (the Arc
    stroke: one line width; the pin fit: half a droplet; the critical angle: the loader's 40°) and is assumed."""
    rows = []
    lw = entry.get("line_width_um")
    d = entry.get("droplet_um")
    for f, lab, unit, decides, by in PROCESS_VALUES:
        tag, note = provenance(entry, f, user_fields)
        v = entry.get(f)
        if v is None:
            stand_in = {"arc_stroke_um": (lw, "one line width until the coupon's Arc row is measured [ASSUMED]"),
                        "joint_fit_um": (None if d is None else 0.5 * float(d),
                                         "half a droplet until the joint coupon's fit row is printed [ASSUMED]"),
                        "critical_angle_deg": (40.0, "the loader's default 40° [ASSUMED]; you confirm it")}.get(f)
            if stand_in is None:
                continue
            v, note = stand_in
            tag = "default"
        rows.append({"field": f, "label": lab, "value": fmt_value(v, unit), "decides": decides, "measured_by": by,
                     **assumption_status(note, tag)})
    return rows


#: v1.3 fix round (2026-11-07): what the Source column shows for a tag — a short kind; the marker tags show as a
#: badge word; the full note is the cell's tooltip
SOURCE_KIND = {"measured": "measured", "yours": "your value", "preset": "preset", "default": "default",
               "borrowed": "borrowed", "assumed": "ASSUMED", "verify": "VERIFY"}


def source_cells(key: str, tag: str, note: str) -> dict:
    """{key: the short kind, _tip_key: the full note (µm, "(est.)"), _badge_key: "warn" for ASSUMED / VERIFY} — the
    Source cell of a values or diff row (display only: the preset file keeps its note as it is)."""
    if not tag:
        return {key: "", f"_tip_{key}": ""}
    out = {key: SOURCE_KIND.get(tag, tag), f"_tip_{key}": ui_marks(note)}
    if tag in ("assumed", "verify"):
        out[f"_badge_{key}"] = "warn"
        out[f"_tip_{key}"] = badge_tip(SOURCE_KIND[tag], ui_marks(note))     # v1.6 work-package: what, and what checks it
    return out


# --------------------------------------------------------------------------- #
# the library
# --------------------------------------------------------------------------- #
@dataclass
class PresetInfo:
    id: Any                          # the preset id (int for numeric built-ins, as the loader keys them)
    kind: str                        # "built-in" | "table" (from $AJSLICE_NOZZLES) | "user"
    entry: dict
    doc: dict = field(default_factory=dict)       # the user preset file (kind "user")
    path: Optional[Path] = None

    @property
    def label(self) -> str:
        return str(self.entry.get("label") or self.id)

    @property
    def user_fields(self) -> list:
        return list(self.doc.get("user_fields") or [])

    @property
    def editable(self) -> bool:
        return False                 # a preset file is never edited: Duplicate & edit makes a new version

    def is_measured(self) -> bool:
        if self.entry.get("calibration"):
            return True
        return any(str(v).lower().startswith("measured") for v in (self.entry.get("notes") or {}).values())


def _load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise PresetError(f"{Path(path).name}: not JSON (line {e.lineno}, column {e.colno}: {e.msg})") from None
    except OSError as e:
        raise PresetError(f"{Path(path).name}: cannot read ({e})") from None


def packaged_table() -> dict:
    from ..model import _DEFAULT_PRESET_FILE
    return json.loads(Path(_DEFAULT_PRESET_FILE).read_text(encoding="utf-8"))


class PresetLibrary:
    """The built-in presets (read only) + the user's preset files (`root/presets/*.json`)."""

    def __init__(self, root: Optional[Path] = None, *, register: bool = True) -> None:
        self.root = Path(root) if root is not None else data_dir()
        self.dir = presets_dir(self.root)
        self._registered: set = set()
        self.load_errors: list[str] = []
        if register:
            self.register()

    # ---- reading
    def builtin_entries(self) -> dict:
        """{id: entry} of the packaged config/nozzles.json (ids as the loader keys them: "300" → 300)."""
        raw = packaged_table().get("presets") or {}
        return {(int(k) if str(k).isdigit() else k): dict(v) for k, v in raw.items()}

    def table_entries(self) -> dict:
        """The active table's rows that are not packaged (a `$AJSLICE_NOZZLES` table: e.g. my_nozzles.json)."""
        from ..model import NOZZLE_PRESETS
        pk = self.builtin_entries()
        return {k: dict(v) for k, v in NOZZLE_PRESETS.items() if k not in pk and k not in self._registered
                and k not in self._user_ids()}

    def _user_ids(self) -> set:
        return {d.id for d in self.user_presets()}

    def user_presets(self) -> list[PresetInfo]:
        out, errs = [], []
        if self.dir.is_dir():
            for p in sorted(self.dir.glob("*.json")):
                try:
                    doc = _load_json(p)
                    if not isinstance(doc, dict) or doc.get("schema") != PRESET_SCHEMA:
                        raise PresetError(f"{p.name}: not an ajslice preset file (schema {PRESET_SCHEMA})")
                    pid = str(doc.get("id") or p.stem)
                    check_id(pid)
                    validate_entry(doc.get("entry"), pid)
                    out.append(PresetInfo(pid, "user", dict(doc["entry"]), doc, p))
                except PresetError as e:
                    errs.append(str(e))
        self.load_errors = errs
        return sorted(out, key=lambda i: (family_of(i.id).lower(), version_of(i.id) or 0, str(i.id)))

    def all(self) -> list[PresetInfo]:
        b = self.builtin_entries()
        rows = [PresetInfo(k, "built-in", v) for k, v in sorted(b.items(), key=lambda kv: (kv[0] != 300,
                                                                                          str(kv[0])))]
        users = self.user_presets()
        uid = {u.id for u in users}
        from ..model import NOZZLE_PRESETS
        rows += [PresetInfo(k, "table", dict(v)) for k, v in NOZZLE_PRESETS.items()
                 if k not in b and k not in uid]
        return rows + users

    def get(self, pid: Any) -> Optional[PresetInfo]:
        for i in self.all():
            if i.id == pid or str(i.id) == str(pid):
                return i
        return None

    # ---- the in-memory table (the header, the profile, the export use it; files untouched)
    def register(self) -> list:
        from ..model import NOZZLE_PRESETS
        added = []
        mine = getattr(self, "_mine", None)
        if mine is None:
            mine = self._mine = {}
        for u in self.user_presets():
            if u.id in NOZZLE_PRESETS and NOZZLE_PRESETS[u.id] is not mine.get(u.id):
                continue                                    # never shadows a table preset (or another library's)
            entry = dict(u.entry)
            NOZZLE_PRESETS[u.id] = entry
            mine[u.id] = entry
            self._registered.add(u.id)
            added.append(u.id)
        return added

    def unregister(self) -> None:
        """Take this library's presets out of the in-memory table again (only the entries IT put there)."""
        from ..model import NOZZLE_PRESETS
        mine = getattr(self, "_mine", {}) or {}
        for k in list(self._registered):
            if NOZZLE_PRESETS.get(k) is mine.get(k):
                NOZZLE_PRESETS.pop(k, None)
        self._registered.clear()
        mine.clear()

    def registered(self) -> set:
        return set(self._registered)

    # ---- versions
    def versions(self, family: str) -> list[int]:
        out = []
        names = {p.stem for p in self.dir.glob("*.json")} if self.dir.is_dir() else set()
        names |= {str(i.id) for i in self.user_presets()}
        for n in names:
            if family_of(n) == family and version_of(n) is not None:
                out.append(int(version_of(n)))
        return sorted(out)

    def next_id(self, family: str) -> str:
        family = family_of(family)
        check_id(family + "_v01")
        vs = self.versions(family)
        return f"{family}_v{(max(vs) + 1 if vs else 1):02d}"

    def latest(self, family: str) -> Optional[PresetInfo]:
        same = [u for u in self.user_presets() if family_of(u.id) == family_of(family)]
        return same[-1] if same else None

    # ---- writing (a new file each time; never replaced)
    def save_new(self, entry: Mapping, *, family: str, origin: str, based_on: Any = None,
                 source: Optional[Mapping] = None, user_fields: Iterable[str] = (), note: str = "") -> PresetInfo:
        """The next version of `family` as a new file (`<family>_vNN.json`, created exclusively), registered."""
        entry = copy.deepcopy(dict(entry))
        family = family_of(family.strip())
        pid = self.next_id(family)
        validate_entry(entry, pid)
        builtins = self.builtin_entries()
        if pid in builtins or str(pid) in {str(k) for k in builtins}:
            raise PresetError(f"{pid}: that is a built-in preset id — pick another name")
        doc = {"schema": PRESET_SCHEMA, "id": pid, "family": family, "version": version_of(pid),
               "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               "based_on": None if based_on is None else str(based_on), "origin": origin,
               "source": dict(source or {}), "user_fields": sorted(set(user_fields)), "note": note,
               "entry": entry,
               "about": "ajslice user preset: written once, never replaced — a fit or an edit makes the next version."}
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{pid}.json"
        with open(path, "x", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, ensure_ascii=False)
        self.register()
        return PresetInfo(pid, "user", entry, doc, path)

    def duplicate(self, base_id: Any, values: Mapping[str, Any], *, family: str, label: Optional[str] = None
                  ) -> PresetInfo:
        """Duplicate & edit: the base's entry with `values` on top; every value that differs from the base is
        "yours" (its note says so, with the base's value).  Built-ins and earlier versions stay as they are."""
        base = self.get(base_id)
        if base is None:
            raise PresetError(f"no preset {base_id!r}")
        entry = copy.deepcopy(base.entry)
        notes = dict(entry.get("notes") or {})
        today = dt.date.today().isoformat()
        mine = set(base.user_fields)
        for f, v in values.items():
            if f not in _preset_fields():
                raise PresetError(f"{f}: not a preset field")
            old = entry.get(f)
            if v is None:
                if f in entry and f not in REQUIRED:
                    entry.pop(f)
                    notes.pop(f, None)
                    mine.discard(f)
                continue
            if old is not None and _canon(old) == _canon(v):
                continue
            entry[f] = int(v) if f in INT_FIELDS else float(v)
            notes[f] = (f"yours: typed in the preset library {today} (was {fmt_value(old, UNITS.get(f, ''))} in "
                        f"{base.id})" if old is not None else f"yours: typed in the preset library {today}")
            mine.add(f)
        if label:
            entry["label"] = label
        entry["notes"] = notes
        return self.save_new(entry, family=family, origin="duplicate & edit", based_on=base.id, user_fields=mine)

    # ---- diff
    def diff(self, a: Any, b: Any) -> list[dict]:
        """Only the values that differ: [{field, label, a, b, tag_a, tag_b, source_a, source_b}]."""
        A_, B_ = self.get(a), self.get(b)
        if A_ is None or B_ is None:
            raise PresetError(f"no preset {a if A_ is None else b!r}")
        rows = []
        for f in ("label",) + tuple(fl for fl, _l, _u in SHOWN) + tuple(
                x for x in _preset_fields() if x not in LABELS):
            va, vb = A_.entry.get(f), B_.entry.get(f)
            if _canon(va) == _canon(vb):
                continue
            ta, sa = provenance(A_.entry, f, A_.user_fields) if f != "label" else ("", "")
            tb, sb = provenance(B_.entry, f, B_.user_fields) if f != "label" else ("", "")
            a_, b_ = fmt_value(va, UNITS.get(f, "")), fmt_value(vb, UNITS.get(f, ""))
            rows.append({"field": f, "label": LABELS.get(f, f), "a": _short(a_), "b": _short(b_), "tag_a": ta,
                         "tag_b": tb, "source_a": sa, "source_b": sb, "a_full": a_, "b_full": b_})
        return rows

    # ---- import / export
    def import_file(self, path: Path) -> list[PresetInfo]:
        """A preset file (this library's format) or a whole preset table (`{"presets": …}`: my_nozzles.json from
        Save preset table… / `calibrate-fit --out`).  Every entry is validated first; one bad entry refuses the
        whole file (naming the field).  An entry already in the library (same values) is not added again; a table's
        built-in rows are skipped.  Each import is a NEW version of its family."""
        doc = _load_json(path)
        name = Path(path).name
        items: list[tuple[str, dict, dict]] = []
        if isinstance(doc, dict) and doc.get("schema") == PRESET_SCHEMA:
            pid = str(doc.get("id") or Path(path).stem)
            validate_entry(doc.get("entry"), f"{name} › {pid}")
            items.append((family_of(doc.get("family") or pid), dict(doc["entry"]),
                          {"user_fields": list(doc.get("user_fields") or []), "source": doc.get("source") or {},
                           "based_on": doc.get("based_on")}))
        elif isinstance(doc, dict) and isinstance(doc.get("presets"), dict):
            for k, e in doc["presets"].items():
                validate_entry(e, f"{name} › presets › {k}")
            built = {str(k): v for k, v in self.builtin_entries().items()}
            for k, e in doc["presets"].items():
                if str(k) in built and entry_hash(built[str(k)]) == entry_hash(e):
                    continue
                fam = f"{k}-imported" if (str(k) in built or str(k).isdigit()) else family_of(str(k))
                items.append((fam, dict(e), {"user_fields": [], "source": {}, "based_on": None}))
        else:
            raise PresetError(f"{name}: not a preset file — expected an ajslice preset ({PRESET_SCHEMA}) or a preset "
                              "table ({\"presets\": {…}}, the shape of config/nozzles.json)")
        have = {entry_hash(u.entry): u for u in self.user_presets()}
        out = []
        for fam, e, meta in items:
            check_id(fam + "_v01")
            h = entry_hash(e)
            if h in have:
                out.append(have[h])
                continue
            src = dict(meta["source"] or {})
            src.setdefault("imported_from", str(path))
            src.setdefault("imported", dt.date.today().isoformat())
            info = self.save_new(e, family=fam, origin="import", based_on=meta.get("based_on"), source=src,
                                 user_fields=meta["user_fields"])
            have[h] = info
            out.append(info)
        return out

    def export_preset(self, pid: Any, path: Path) -> Path:
        """One preset in this library's file format (a built-in too: its entry, marked built-in)."""
        i = self.get(pid)
        if i is None:
            raise PresetError(f"no preset {pid!r}")
        doc = dict(i.doc) if i.kind == "user" else {
            "schema": PRESET_SCHEMA, "id": str(i.id), "family": family_of(str(i.id)), "version": None,
            "created": None, "based_on": None, "origin": i.kind, "source": {}, "user_fields": [], "entry": i.entry}
        doc["exported"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        Path(path).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        return Path(path)

    def export_table(self, pids: Sequence[Any], path: Path) -> Path:
        """The packaged table + these presets, in config/nozzles.json's shape — for the command line
        (`AJSLICE_NOZZLES=<file>` then `--nozzle <id>`)."""
        t = packaged_table()
        for pid in pids:
            i = self.get(pid)
            if i is None:
                raise PresetError(f"no preset {pid!r}")
            t["presets"][str(i.id)] = i.entry
        Path(path).write_text(json.dumps(t, indent=1, ensure_ascii=False), encoding="utf-8")
        return Path(path)

    def merged_table_file(self) -> Optional[Path]:
        """The active table file (`$AJSLICE_NOZZLES` or the packaged one, as it is) + every user preset, in one
        temporary JSON — for `calibration.preset_table`, which reads a table file.  None when there is no user
        preset (the active file itself is then the table).  The caller removes the file."""
        users = self.user_presets()
        if not users:
            return None
        from ..model import _DEFAULT_PRESET_FILE
        src = Path(os.environ.get("AJSLICE_NOZZLES") or _DEFAULT_PRESET_FILE)
        t = json.loads(src.read_text(encoding="utf-8"))
        for u in users:
            t.setdefault("presets", {}).setdefault(str(u.id), u.entry)
        fd, p = tempfile.mkstemp(prefix="ajslice_presets_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(t, fh, ensure_ascii=False)
        return Path(p)

    # ---- fits (coupon / photos): a NEW version, never over one
    def fit_version(self, table_fn: Callable[[str, str], dict], base_id: Any, *, family: str, origin: str,
                    source: Optional[Mapping] = None, source_note: str = "") -> tuple[PresetInfo, bool]:
        """`table_fn(preset_id, table_path)` = the existing fit's table developer (`calibration.preset_table(res,
        base, preset_id=…, table_path=…)` or `joint_coupon.joint_preset_table(…)`); its new entry becomes the next
        version of `family`.  (info, created): the same values as the family's latest version → that one, not a
        duplicate.  `source_note` is appended to each measured field's note (the image set, its SHA-256, the date)."""
        tmp_id = "__ajslice_fit__"
        table_path = self.merged_table_file()
        try:
            table = table_fn(tmp_id, str(table_path) if table_path else None)
        finally:
            if table_path is not None:
                table_path.unlink(missing_ok=True)
        entry = dict(table["presets"][tmp_id])
        if source_note:
            notes = dict(entry.get("notes") or {})
            for f, n in list(notes.items()):
                if str(n).lower().startswith("measured") and "ajslice" in str(n) and source_note not in str(n):
                    notes[f] = f"{n} — {source_note}"
            entry["notes"] = notes
        last = self.latest(family)
        if last is not None and entry_hash(last.entry) == entry_hash(entry) and \
                dict(last.doc.get("source") or {}).get("sha256") == dict(source or {}).get("sha256"):
            return last, False
        return self.save_new(entry, family=family, origin=origin, based_on=base_id, source=source), True


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_path(p: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# inks: the user's ink table (app data, v1.1 fix round 2) — inks.csv only read, for ink_id suggestions
# --------------------------------------------------------------------------- #
#: the values the electrode metrics need (electrode.INK_KEYS + the optional active fraction): (key, label, unit,
#: min, max)
INK_VALUES = (("dried_density_g_cm3", "Dried density", "g/cm³", 0.001, 30.0),
              ("solids_fraction", "Solids fraction (dried deposit)", "", 0.001, 1.0),
              ("active_fraction", "Active fraction (optional)", "", 0.001, 1.0))
INK_VALUE_KEYS = tuple(k for k, *_ in INK_VALUES)
#: inks.csv columns shown in the list (when present)
INK_COLUMNS = ("ink_id", "lab_name", "prep_date", "active_material", "composition_wt", "solids_loading_wt_pct",
               "solvent", "notes")


def read_inks_csv(path: Optional[Path]) -> tuple[list[dict], Optional[str]]:
    """(rows, problem) of inks.csv — read only (the bytes are only read); rows without an ink_id are left out."""
    if path is None:
        return [], "no registry folder set (Settings › Records)"
    p = Path(path)
    if not p.is_file():
        return [], f"{p}: no such file"
    try:
        text = p.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as e:
        return [], f"{p.name}: cannot read ({e})"
    rd = csv.DictReader(io.StringIO(text, newline=""))
    if not rd.fieldnames or "ink_id" not in rd.fieldnames:
        return [], f"{p.name}: no ink_id column"
    return [dict(r) for r in rd if (r.get("ink_id") or "").strip()], None


#: v1.1 fix round 2 (F4) — process rule: "if we're going to have an ink record, make it just a table which the
#: user can fill in": ONE table, a CSV in the app's own data that the user can open too
INK_TABLE_FILE = "ink_table.csv"
INK_STATE_FILE = "ink_state.json"
INK_TABLE_COLUMNS = ("ink_id", "name", "dried_density_g_cm3", "solids_fraction", "active_fraction", "notes")
INK_TABLE_HEADERS = {"ink_id": "Ink ID", "name": "Name", "dried_density_g_cm3": "Dried density (g/cm³)",
                     "solids_fraction": "Solids fraction (dried deposit)", "active_fraction": "Active fraction "
                                                                                              "(optional)",
                     "notes": "Notes"}
MISSING_CELL = "[MISSING]"


def _num_cell(key: str, text: Any) -> Optional[float]:
    """A numeric cell as typed: "" → None; else a number within the key's range (PresetError otherwise)."""
    t = str("" if text is None else text).strip()
    if t == "" or t == MISSING_CELL:
        return None
    lim = {k: (lo, hi) for k, _l, _u, lo, hi in INK_VALUES}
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


class InkLibrary:
    """The user's ink table (v1.1 fix round 2, F4): one row per ink — `ink_id`, a name, the values the electrode
    metrics need (`electrode.INK_KEYS`: `dried_density_g_cm3`, `solids_fraction`), the optional `active_fraction`, and
    notes — kept as `root/ink_table.csv` (UTF-8, a header row; the user may open it in a spreadsheet too).  Rows are the
    user's to add, fill and delete; an empty cell is [MISSING] and ajslice never fills in a typical value or works one
    out from a composition.  The registry's `inks.csv` is never written (its ink_ids are only suggested).  The values
    an older ajslice kept in `inks.json` are moved into the table once, on first start (`migrated` says so); inks.json
    itself is left as it was.  The header's ink (`selected`) is app state: `root/ink_state.json`."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self.root = Path(root) if root is not None else data_dir()
        self.path = self.root / INK_TABLE_FILE
        self.state_path = self.root / INK_STATE_FILE
        self.legacy_path = self.root / INKS_FILE
        self.load_problems: list[str] = []
        self.migrated: Optional[str] = None
        self._state = self._read_state()
        self._rows = self._read()
        self._migrate()

    # ---- files
    def _read(self) -> list[dict]:
        self.load_problems = []
        if not self.path.is_file():
            return []
        try:
            text = self.path.read_bytes().decode("utf-8-sig")
        except (OSError, UnicodeDecodeError) as e:
            self.load_problems.append(f"{self.path.name}: cannot read ({e}) — left as it is")
            return []
        rd = csv.DictReader(io.StringIO(text, newline=""))
        if not rd.fieldnames or "ink_id" not in rd.fieldnames:
            self.load_problems.append(f"{self.path.name}: no ink_id column — left as it is")
            return []
        rows = []
        for i, r in enumerate(rd, 2):
            row = {k: str(r.get(k) or "").strip() for k in INK_TABLE_COLUMNS}
            for k in INK_VALUE_KEYS:
                try:
                    _num_cell(k, row[k])
                except PresetError as e:
                    self.load_problems.append(f"{self.path.name} line {i}: {e} — read as [MISSING]")
            rows.append(row)
        return rows

    def _atomic(self, path: Path, text: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=path.suffix, dir=str(self.root))
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)

    def _write(self) -> None:
        self._atomic(self.path, self.to_csv())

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
        self._atomic(self.state_path, json.dumps(self._state, indent=2, ensure_ascii=False))

    def _migrate(self) -> None:
        """Once, on first start: the values per ink_id an older ajslice kept in inks.json → rows of the table (only the
        values typed there; nothing is filled in).  inks.json stays as it was; `migrated` is the one line saying so."""
        if self._state.get("moved_from_inks_json") is not None or not self.legacy_path.is_file():
            return
        try:
            d = json.loads(self.legacy_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(d, dict) or d.get("schema") != INK_SCHEMA or not isinstance(d.get("inks"), dict):
            return
        have = set(self.ink_ids())
        n = 0
        for ink_id, rec in d["inks"].items():
            vals = dict((rec or {}).get("values") or {})
            ink_id = str(ink_id).strip()
            if not ink_id or ink_id in have:
                continue
            row = {k: "" for k in INK_TABLE_COLUMNS}
            row["ink_id"] = ink_id
            for k in INK_VALUE_KEYS:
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
            self.migrated = (f"Moved the values of {n} ink{'s' if n != 1 else ''} from inks.json into this table "
                             f"(once; inks.json is left as it was).")
        self._write_state()

    # ---- the table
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
        return ink_id

    def add_row(self, ink_id: str = "", **cells: Any) -> int:
        """A new row (its cells empty = [MISSING] unless given); returns its index."""
        row = {k: "" for k in INK_TABLE_COLUMNS}
        row["ink_id"] = self._check_id(ink_id, None)
        for k, v in cells.items():
            row[k] = self._clean(k, v)
        self._rows.append(row)
        self._write()
        return len(self._rows) - 1

    def delete_row(self, index: int) -> dict:
        gone = self._rows.pop(int(index))
        if gone.get("ink_id") and gone["ink_id"] == self._state.get("selected"):
            self._state["selected"] = None
            self._write_state()
        self._write()
        return gone

    def _clean(self, key: str, text: Any) -> str:
        if key not in INK_TABLE_COLUMNS:
            raise PresetError(f"{key}: not a column of the ink table ({', '.join(INK_TABLE_COLUMNS)})")
        if key in INK_VALUE_KEYS:
            return _cell_text(_num_cell(key, text))
        return str("" if text is None else text).strip()

    def set_cell(self, index: int, key: str, text: Any) -> str:
        """One cell as the user typed it (validated: an ink_id once, a number in range, "" = [MISSING]); the table
        is written at once.  Returns the stored text."""
        index = int(index)
        if key == "ink_id":
            val = self._check_id(text, index)
        else:
            val = self._clean(key, text)
        if self._rows[index].get(key) != val:
            old = self._rows[index].get("ink_id")
            self._rows[index][key] = val
            if key == "ink_id" and old and old == self._state.get("selected"):
                self._state["selected"] = val or None
                self._write_state()
            self._write()
        return val

    # ---- by ink_id (the header, Settings › Ink, the electrode card, the records)
    def values(self, ink_id: Optional[str]) -> dict:
        """{key: float | None} for the three values (None = [MISSING])."""
        i = self.row_index(ink_id)
        r = self._rows[i] if i is not None else {}
        out = {}
        for k in INK_VALUE_KEYS:
            try:
                out[k] = _num_cell(k, r.get(k, ""))
            except PresetError:
                out[k] = None
        return out

    def set_values(self, ink_id: str, values: Mapping[str, Optional[float]]) -> dict:
        """The values typed for `ink_id` (Settings › Ink while it is the header's ink; None clears one) → its row (a
        new row when the table has none yet)."""
        ink_id = str(ink_id or "").strip()
        if not ink_id:
            raise PresetError("an ink_id is needed")
        clean = {}
        for k, v in values.items():
            if k not in INK_VALUE_KEYS:
                raise PresetError(f"{k}: not an ink value ({', '.join(INK_VALUE_KEYS)})")
            if v is not None and not _is_num(v):
                raise PresetError(f"{k}: must be a number (got {v!r})")
            clean[k] = _cell_text(_num_cell(k, "" if v is None else repr(float(v))))
        i = self.row_index(ink_id)
        if i is None:
            if not any(clean.values()):
                return self.values(ink_id)
            self._rows.append({**{k: "" for k in INK_TABLE_COLUMNS}, "ink_id": ink_id})
            i = len(self._rows) - 1
        row = self._rows[i]
        if any(row.get(k) != v for k, v in clean.items()):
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

    # ---- Import / Export CSV
    def export_csv(self, path: Path) -> Path:
        Path(path).write_text(self.to_csv(), encoding="utf-8", newline="")
        return Path(path)

    def import_csv(self, path: Path) -> tuple[int, int]:
        """Rows of a CSV with an ink_id column (the other known columns optional, unknown ones ignored) into the
        table: a new ink_id is a new row, an existing one gets the file's non-empty cells.  Every cell is checked
        first: a bad file is refused naming the line and the column, and nothing is written.  (added, updated)."""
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
        for i, r in enumerate(rd, 2):
            ink_id = str(r.get("ink_id") or "").strip()
            if not ink_id:
                continue
            if ink_id in seen:
                raise PresetError(f"{p.name} line {i}: ink_id {ink_id!r} twice")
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


# =========================================================================== #
# the sheet (Qt)
# =========================================================================== #
from PySide6.QtCore import Qt, Signal  # noqa: E402
from PySide6.QtWidgets import (QComboBox, QFrame, QGridLayout, QHBoxLayout, QLineEdit, QListWidget,  # noqa: E402
                               QListWidgetItem, QStyledItemDelegate, QTabWidget, QVBoxLayout, QWidget)

from . import tokens as T  # noqa: E402
from .adapters import ui_marks, um_text  # noqa: E402
from .sheets import Sheet  # noqa: E402
from .widgets import (Banner, Button, DataTable, NumberField, RowsModel, TagLabel, badge_tip, label,  # noqa: E402
                      overline)

SP = T.SPACE
KIND_TEXT = {"built-in": "built-in", "table": "your table", "user": "yours"}   # v1.3 fix round: not the variable


def _tag(tag: str, tip: str = "") -> TagLabel:
    return TagLabel(tag, TAG_STYLE.get(tag, "default"), tip)


class FullSheet(Sheet):
    """A working sheet: 88 % of the window's height (its tables need the room)."""

    def _place(self) -> None:
        r = self.rect()
        w = min(self._w, max(320, r.width() - 64))
        h = max(200, int(r.height() * 0.88))
        self.card.setGeometry((r.width() - w) // 2, max(16, (r.height() - h) // 2), w, h)


class PresetsSheet(FullSheet):
    """*Presets & inks…*: the preset list (built-in / yours), a preset's values with their provenance, Use, Duplicate &
    edit, Diff, Import / Export; the user's ink table (v1.1 fix round 2: one editable table, its CSV in the app data)."""

    useRequested = Signal(object)            # a preset id → the header
    inkSelected = Signal(object)             # an ink_id (or None) → the header, Settings › Ink, the electrode card
    inkValuesChanged = Signal(str)

    def __init__(self, host: QWidget, *, presets: PresetLibrary, inks: InkLibrary,
                 inks_csv: Callable[[], Optional[Path]], current: Callable[[], Any],
                 open_path: Callable[..., Optional[str]], save_path: Callable[..., Optional[str]],
                 toast: Callable[..., Any], set_registry: Optional[Callable[[], None]] = None) -> None:
        super().__init__(host, "Presets & inks", width=1180, tall=True,
                         subtitle="Built-in presets are read only; a fit or an edit makes a new version.")
        self.subtitle.setToolTip("Yours are files in the app's presets folder. Your inks are one table in the app's "
                                 "data, never in inks.csv.")
        self.lib, self.inks = presets, inks
        self._inks_csv, self._current = inks_csv, current
        self._open_path, self._save_path, self._toast = open_path, save_path, toast
        self._set_registry = set_registry
        self._sel: Any = None
        self._ink_sel: Optional[str] = None
        self._editing: Optional[dict] = None
        self.tabs = QTabWidget(self)
        self.body.addWidget(self.tabs, 1)
        self._build_presets()
        self._build_inks()
        self._build_assumptions()                   # v1.6 work-package
        self.tabs.currentChanged.connect(lambda i: self.fill_assumptions() if i == self.ASSUMPTIONS_TAB else None)
        self.refresh()

    # ------------------------------------------------------------------ presets tab
    def _build_presets(self) -> None:
        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(8)
        left.addWidget(overline("Presets"))
        self.plist = QListWidget()
        self.plist.setMinimumWidth(300)
        self.plist.setMaximumWidth(380)
        self.plist.currentItemChanged.connect(lambda cur, _p: self.select(cur.data(Qt.ItemDataRole.UserRole)
                                                                         if cur is not None else None))
        left.addWidget(self.plist, 1)
        row = QHBoxLayout()
        self.b_import = Button("Import…", "secondary", icon_name="file-up",
                               tooltip="A preset file, or a whole preset table (my_nozzles.json, calibrate-fit --out) "
                                       "— checked first; a bad file is refused naming the field")
        self.b_import.clicked.connect(self.import_clicked)
        row.addWidget(self.b_import)
        row.addStretch(1)
        left.addLayout(row)
        self.folder_lbl = label("", "caption", wrap=True)
        left.addWidget(self.folder_lbl)
        self.load_banner = Banner("warn", "")
        self.load_banner.hide()
        left.addWidget(self.load_banner)
        lay.addLayout(left, 0)

        right = QVBoxLayout()
        right.setSpacing(8)
        head = QHBoxLayout()
        self.p_title = label("", "heading", wrap=True)
        head.addWidget(self.p_title, 1)
        self.p_kind = TagLabel("built-in", "preset")
        head.addWidget(self.p_kind, 0, Qt.AlignmentFlag.AlignTop)
        right.addLayout(head)
        self.p_meta = label("", "caption", wrap=True)
        right.addWidget(self.p_meta)
        acts = QHBoxLayout()
        acts.setSpacing(6)
        self.b_use = Button("Use", "primary", icon_name="check", tooltip="Make it the header's preset (every value "
                                                                         "restarts from it)")
        self.b_use.clicked.connect(self.use_clicked)
        self.b_dup = Button("Duplicate && edit…", "secondary", icon_name="plus",
                            tooltip="A copy of your own (the next version of its name) — this preset stays as it is")
        self.b_dup.clicked.connect(lambda: self.start_edit())
        self.b_export = Button("Export…", "secondary", icon_name="download", tooltip="This preset as a JSON file")
        self.b_export.clicked.connect(self.export_clicked)
        self.b_table = Button("Export CLI table…", "ghost", icon_name="file-code",
                              tooltip="config/nozzles.json + this preset — AJSLICE_NOZZLES=<file>, then --nozzle <id>")
        self.b_table.clicked.connect(self.export_table_clicked)
        for b in (self.b_use, self.b_dup, self.b_export, self.b_table):
            acts.addWidget(b)
        acts.addStretch(1)
        right.addLayout(acts)
        # v1.3 fix round (2026-11-07): one Source column — the short kind (measured / your value / preset / an
        # ASSUMED or VERIFY badge); the note it comes from is the cell's tooltip
        self.vals_model = RowsModel([("label", "Field", "text"), ("value", "Value", "mono"),
                                     ("kind", "Source", "text")],
                                    tooltips={"kind": "Where the value comes from — hover a cell for its note"})
        self.vals = DataTable(self.vals_model, sortable=False, stretch_col=2)
        right.addWidget(self.vals)
        # the diff
        drow = QHBoxLayout()
        drow.addWidget(label("Diff with", "label"))
        self.diff_combo = QComboBox()
        self.diff_combo.setMinimumWidth(260)
        self.diff_combo.activated.connect(lambda _i: self.show_diff())
        drow.addWidget(self.diff_combo)
        self.b_diff_close = Button("Close the diff", "ghost", icon_name="x")
        self.b_diff_close.clicked.connect(self.close_diff)
        drow.addWidget(self.b_diff_close)
        drow.addStretch(1)
        right.addLayout(drow)
        self.diff_title = label("", "label", wrap=True)
        right.addWidget(self.diff_title)
        self.diff_model = RowsModel([("label", "Field", "text"), ("a", "A", "mono"), ("kind_a", "A from", "text"),
                                     ("b", "B", "mono"), ("kind_b", "B from", "text")])
        self.diff_table = DataTable(self.diff_model, sortable=False, stretch_col=3)
        self.diff_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right.addWidget(self.diff_table)
        self.diff_title.hide()
        self.diff_table.hide()
        self.b_diff_close.hide()
        # the editor (Duplicate & edit)
        self.editor = QFrame()
        self.editor.setProperty("role", "card")
        el = QVBoxLayout(self.editor)
        el.setContentsMargins(12, 10, 12, 12)
        el.setSpacing(6)
        self.ed_title = label("", "title", wrap=True)
        el.addWidget(self.ed_title)
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(4)
        self.ed_family = QLineEdit()
        self.ed_family.setToolTip("Your preset's name; it is saved as the next version (<name>_v01, _v02, …)")
        self.ed_label = QLineEdit()
        g.addWidget(label("Name", "label"), 0, 0)
        g.addWidget(self.ed_family, 0, 1)
        g.addWidget(label("Label", "label"), 0, 2)
        g.addWidget(self.ed_label, 0, 3)
        self.ed_fields: dict = {}
        for i, f in enumerate(EDITABLE):
            fl = NumberField(minimum=0.0 if f in ZERO_OK else 1e-6, maximum=1e6, step=1.0, decimals=4,
                             integer=f in INT_FIELDS, optional=f not in REQUIRED, unit=UNITS.get(f, ""))
            r, c = divmod(i, 2)
            g.addWidget(label(LABELS.get(f, f), "muted"), 1 + r, 2 * c)
            g.addWidget(fl, 1 + r, 2 * c + 1)
            self.ed_fields[f] = fl
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        el.addLayout(g)
        self.ed_msg = label("", "caption", wrap=True)
        el.addWidget(self.ed_msg)
        er = QHBoxLayout()
        self.b_ed_save = Button("Save as a new preset", "primary", icon_name="save")
        self.b_ed_save.clicked.connect(self.save_edit)
        self.b_ed_cancel = Button("Cancel", "secondary")
        self.b_ed_cancel.clicked.connect(self.cancel_edit)
        er.addWidget(self.b_ed_save)
        er.addWidget(self.b_ed_cancel)
        er.addStretch(1)
        el.addLayout(er)
        self.editor.hide()
        right.addWidget(self.editor)
        right.addStretch(1)
        lay.addLayout(right, 1)
        self.tabs.addTab(page, "Presets")

    # ------------------------------------------------------------------ inks tab (v1.1 fix round 2, F4: one table)
    def _build_inks(self) -> None:
        from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(8)
        self.ink_banner = Banner("info", "")
        self.b_set_registry = Button("Set the registry folder…", "secondary", icon_name="folder-open")
        self.b_set_registry.clicked.connect(lambda: self._set_registry() if self._set_registry else None)
        self.ink_banner.add_action(self.b_set_registry)
        self.ink_banner.finish_actions()
        lay.addWidget(self.ink_banner)
        self.ink_table = QTableWidget(0, len(INK_TABLE_COLUMNS))
        self.ink_table.setHorizontalHeaderLabels([INK_TABLE_HEADERS[c] for c in INK_TABLE_COLUMNS])
        self.ink_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.ink_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.ink_table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                       | QAbstractItemView.EditTrigger.EditKeyPressed
                                       | QAbstractItemView.EditTrigger.AnyKeyPressed)
        self.ink_table.verticalHeader().setVisible(False)
        hh = self.ink_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(True)
        for i, w in enumerate((200, 200, 150, 190, 160)):
            self.ink_table.setColumnWidth(i, w)
        for i, c in enumerate(INK_TABLE_COLUMNS):
            it = self.ink_table.horizontalHeaderItem(i)
            if it is not None:
                it.setToolTip({"ink_id": "Your id for the ink — the CSV's ink_id column (inks.csv's ids are suggested "
                                         "when the registry is set)",
                               "name": "A name you choose",
                               "dried_density_g_cm3": "Density of the dried solids, g/cm³ — yours to fill, never a "
                                                      "typical value",
                               "solids_fraction": "Share of the printed, dried volume that is solid (0–1) — not "
                                                  "inks.csv's wet solids by weight",
                               "active_fraction": "Active-material share of the solids (0–1), optional",
                               "notes": "Anything you want to keep with the ink"}[c])
        self._ink_delegate = _InkCellDelegate(self.ink_table, suggestions=lambda: self.ink_suggestions())
        self.ink_table.setItemDelegate(self._ink_delegate)
        self.ink_table.itemChanged.connect(self._ink_item_changed)
        self.ink_table.itemSelectionChanged.connect(self._ink_selection_changed)
        lay.addWidget(self.ink_table, 1)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.b_ink_add = Button("Add an ink", "secondary", icon_name="plus", tooltip="A new row; its cells start "
                                                                                     "empty ([MISSING])")
        self.b_ink_add.clicked.connect(lambda: self.add_ink())
        self.b_ink_del = Button("Delete the ink", "secondary", icon_name="minus", tooltip="Delete the selected row")
        self.b_ink_del.clicked.connect(lambda: self.delete_ink())
        self.b_ink_use = Button("Use this ink", "primary", icon_name="check",
                                tooltip="The header's ink: the Electrode card and the print record's ink_id")
        self.b_ink_use.clicked.connect(lambda: self.use_ink())
        self.b_ink_import = Button("Import CSV…", "secondary", icon_name="file-up",
                                   tooltip="Rows of a CSV with an ink_id column: new inks are added, existing ones get "
                                           "the file's filled cells")
        self.b_ink_import.clicked.connect(self.import_inks_clicked)
        self.b_ink_export = Button("Export CSV…", "secondary", icon_name="download", tooltip="The table as a CSV")
        self.b_ink_export.clicked.connect(self.export_inks_clicked)
        for b in (self.b_ink_add, self.b_ink_del, self.b_ink_use):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.b_ink_import)
        row.addWidget(self.b_ink_export)
        lay.addLayout(row)
        self.ink_msg = label("", "caption", wrap=True)
        lay.addWidget(self.ink_msg)
        self.ink_file = label("", "caption", wrap=True, selectable=True)
        lay.addWidget(self.ink_file)
        self._ink_filling = False
        self.tabs.addTab(page, "Inks")

    # ------------------------------------------------------------------ refresh
    def refresh(self, select: Any = None) -> None:
        cur = select if select is not None else (self._sel if self._sel is not None else self._current())
        self.plist.blockSignals(True)
        self.plist.clear()
        groups = {"built-in": "BUILT-IN", "table": "YOUR TABLE", "user": "YOURS"}     # v1.3 fix round: no file names
        last = None
        sel_row = 0
        for info in self.lib.all():
            if info.kind != last:
                it = QListWidgetItem(groups[info.kind])
                it.setFlags(Qt.ItemFlag.NoItemFlags)
                self.plist.addItem(it)
                last = info.kind
            tags = []
            if info.is_measured():
                tags.append("measured")
            it = QListWidgetItem(f"{info.id}   ·   {KIND_TEXT[info.kind]}" + (f" · {', '.join(tags)}" if tags else ""))
            it.setToolTip(info.label)
            it.setData(Qt.ItemDataRole.UserRole, info.id)
            self.plist.addItem(it)
            if cur is not None and str(info.id) == str(cur):
                sel_row = self.plist.count() - 1
        if self.lib.user_presets() == []:
            # v1.4 (R19): fits the list; how to make one is its tooltip
            it = QListWidgetItem("YOURS — none yet")
            it.setToolTip("Duplicate & edit, a fit from a coupon or Import makes one.")
            it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.plist.addItem(it)
        self.plist.blockSignals(False)
        if sel_row == 0:
            sel_row = 1
        self.plist.setCurrentRow(sel_row)
        self.select(self.plist.item(sel_row).data(Qt.ItemDataRole.UserRole) if self.plist.item(sel_row) else None)
        d = Path(self.lib.dir)                          # v1.3 (item 3): one line — the full folder in the tooltip
        self.folder_lbl.setText(f"Your presets: …/{d.parent.name}/{d.name}" if d.parent.name else
                                f"Your presets: {d}")
        self.folder_lbl.setToolTip(str(d))
        errs = self.lib.load_errors
        self.load_banner.setVisible(bool(errs))
        if errs:
            self.load_banner.set("warn", "Not loaded (left as they are): " + "; ".join(A_esc(e) for e in errs[:4]))
        self.refresh_inks()

    def select(self, pid: Any) -> None:
        if pid is None:
            return
        info = self.lib.get(pid)
        if info is None:
            return
        self._sel = info.id
        # v1.3 (item 3): a title ≤ 6 words — a built-in's machine only (its note, [ASSUMED], dates: the tooltip); your
        # own preset's label as you typed it
        short = um_text(str(info.label).split(" — ", 1)[0].split(" (", 1)[0].split(" [", 1)[0])
        self.p_title.setText(f"{info.id} — {info.label}" if info.kind == "user" else f"{info.id} — {short}")
        self.p_title.setProperty("uiText", "user" if info.kind == "user" else "")
        self.p_title.setToolTip(um_text(f"{info.id} — {info.label}"))
        self.p_kind.set_tag(KIND_TEXT[info.kind], "preset" if info.kind != "user" else "user",
                            "read only" if info.kind != "user" else "your file — never replaced; edits make a new "
                                                                    "version")
        self.p_meta.setToolTip("")
        if info.kind == "user":
            d = info.doc
            src = dict(d.get("source") or {})
            bits = [f"version {d.get('version') or '—'} of {d.get('family')}", f"{d.get('origin')}",
                    f"based on {d.get('based_on')}" if d.get("based_on") else ""]
            tip = [str(info.path), f"created {d.get('created')}"]
            if src.get("sheet"):
                tip.append(f"from {src.get('kind', 'the')} sheet {Path(str(src['sheet'])).name}"
                           + (f" (sha256 {str(src.get('sha256'))[:12]}…)" if src.get("sha256") else "")
                           + (f", {src['date']}" if src.get("date") else ""))
            # v1.3 (item 3): one line; v1.3 fix round (2026-11-07): the dates and the sheet are the tooltip
            self.p_meta.setText(" · ".join(b for b in bits if b))
            self.p_meta.setToolTip("\n".join(tip))
        elif info.kind == "table":
            self.p_meta.setText("From your preset table — read only here.")      # v1.3 fix round: the file: tip
            self.p_meta.setToolTip(f"The table $AJSLICE_NOZZLES names: {os.environ.get('AJSLICE_NOZZLES', '')}")
        else:
            self.p_meta.setText("Built into Tartnik — read only. Duplicate & edit makes a copy of your own.")
            self.p_meta.setToolTip("The packaged preset table, config/nozzles.json")
        rows = []
        for f, lab, unit in SHOWN:
            if f not in info.entry and f not in ("critical_angle_deg",):
                continue
            tag, src = provenance(info.entry, f, info.user_fields)
            v = info.entry.get(f)
            if f == "critical_angle_deg" and v is None:
                v, tag, src = 40.0, "default", "not in this preset — the loader's default 40° [ASSUMED]; you confirm it"
            rows.append({"field": f, "label": lab, "value": fmt_value(v, unit), "tag": tag,
                         "source": ui_marks(src), **source_cells("kind", tag, src)})   # (the note: the tooltip)
        self.vals_model.set_rows(rows)
        self.vals.fit_height(min(14, max(4, len(rows))))
        self.vals.setToolTip("")
        is_cur = str(info.id) == str(self._current())
        self.b_use.setEnabled(not is_cur)
        self.b_use.setToolTip("Already the header's preset" if is_cur else "Make it the header's preset (every value "
                                                                            "restarts from it)")
        self.diff_combo.blockSignals(True)
        self.diff_combo.clear()
        self.diff_combo.addItem("— pick a preset —", None)
        for o in self.lib.all():
            if str(o.id) != str(info.id):
                self.diff_combo.addItem(str(o.id), o.id)
        self.diff_combo.blockSignals(False)
        self.close_diff()

    def selected(self) -> Any:
        return self._sel

    # ------------------------------------------------------------------ actions
    def use_clicked(self) -> None:
        if self._sel is not None:
            self.useRequested.emit(self._sel)
            self.select(self._sel)

    def show_diff(self, other: Any = None) -> list:
        if other is not None:
            i = self.diff_combo.findData(other)
            if i < 0:
                i = next((j for j in range(self.diff_combo.count()) if str(self.diff_combo.itemData(j)) == str(other)),
                         -1)
            if i >= 0:
                self.diff_combo.setCurrentIndex(i)
        b = self.diff_combo.currentData()
        if b is None or self._sel is None:
            self.close_diff()
            return []
        rows = self.lib.diff(self._sel, b)
        for r in rows:                                  # v1.3 fix round (2026-11-07): the kind; the note its tooltip
            r.update(source_cells("kind_a", r["tag_a"], r["source_a"]))
            r.update(source_cells("kind_b", r["tag_b"], r["source_b"]))
            if r["field"] == "label":
                r.update({"label": "Name", "a": um_text(r["a"]), "b": um_text(r["b"]), "_tip_a": um_text(r["a_full"]),
                          "_tip_b": um_text(r["b_full"])})
        self.diff_model.set_rows(rows)
        self.diff_title.setText(f"A = {self._sel}   ·   B = {b}   —   "                  # v1.3 (item 3): ≤ 6 words
                                + (f"{len(rows)} differ" if rows else "the same"))
        self.diff_title.setToolTip("Only the values that differ are listed." if rows else "The same values.")
        self.diff_title.show()
        self.diff_table.setVisible(bool(rows))
        self.diff_table.fit_height(min(12, len(rows) + 1))
        self.b_diff_close.show()
        return rows

    def close_diff(self) -> None:
        self.diff_title.hide()
        self.diff_table.hide()
        self.b_diff_close.hide()

    def start_edit(self, base: Any = None) -> None:
        info = self.lib.get(base if base is not None else self._sel)
        if info is None:
            return
        self._editing = {"base": info.id}
        fam = family_of(str(info.id)) if info.kind == "user" else f"{info.id}-mine"
        self.ed_family.setText(fam)
        self.ed_label.setText(info.label if info.kind == "user" else f"{info.label} — mine")
        for f, fl in self.ed_fields.items():
            v = info.entry.get(f)
            fl.setValue(None if v is None else float(v))
        self.ed_title.setText(f"Duplicate & edit — based on {info.id} (it stays as it is). Saved as "
                              f"{self.lib.next_id(fam) if ID_RE.match(fam + '_v01') else '…'}; every value you change "
                              "is tagged \"yours\".")
        self.ed_msg.setText("")
        self.editor.show()
        self.vals.hide()

    def edit_values(self) -> dict:
        return {f: fl.value() for f, fl in self.ed_fields.items()}

    def save_edit(self) -> Optional[PresetInfo]:
        if not self._editing:
            return None
        bad = [LABELS.get(f, f) for f, fl in self.ed_fields.items() if not fl.isValid()]
        if bad:
            self.ed_msg.setText("Fix: " + ", ".join(bad))
            return None
        try:
            info = self.lib.duplicate(self._editing["base"], self.edit_values(), family=self.ed_family.text().strip(),
                                      label=self.ed_label.text().strip() or None)
        except (PresetError, OSError) as e:
            self.ed_msg.setText(str(e))
            return None
        self._editing = None
        self.editor.hide()
        self.vals.show()
        self.refresh(select=info.id)
        self._toast("ok", f"Saved preset {info.id} (your file: {info.path.name})")
        return info

    def cancel_edit(self) -> None:
        self._editing = None
        self.editor.hide()
        self.vals.show()

    def import_clicked(self) -> list:
        p = self._open_path("Import a preset (JSON)", "", "JSON (*.json)")
        if not p:
            return []
        return self.import_path(Path(p))

    def import_path(self, p: Path) -> list:
        try:
            got = self.lib.import_file(p)
        except PresetError as e:
            self.load_banner.set("fail", A_esc(str(e)), title="Not imported — nothing was written")
            self.load_banner.show()
            self._toast("fail", f"Not imported: {e}")
            return []
        self.refresh(select=got[-1].id if got else None)
        if got:
            self._toast("ok", f"Imported {', '.join(str(g.id) for g in got[:4])}" + ("…" if len(got) > 4 else ""))
        else:
            self._toast("info", f"{p.name}: nothing new (only built-in presets)")
        return got

    def export_clicked(self) -> Optional[Path]:
        if self._sel is None:
            return None
        p = self._save_path(f"Export preset {self._sel}", f"{self._sel}.json", "JSON (*.json)")
        if not p:
            return None
        out = self.lib.export_preset(self._sel, Path(p))
        self._toast("ok", f"Exported {out.name}")
        return out

    def export_table_clicked(self) -> Optional[Path]:
        if self._sel is None:
            return None
        p = self._save_path("Preset table for the command line", "my_nozzles.json", "JSON (*.json)")
        if not p:
            return None
        out = self.lib.export_table([self._sel] if self.lib.get(self._sel).kind != "built-in" else [], Path(p))
        self._toast("ok", f"Wrote {out.name}: set AJSLICE_NOZZLES={out} and use --nozzle {self._sel}")
        return out

    # ------------------------------------------------------------------ inks (v1.1 fix round 2, F4: one table)
    def ink_suggestions(self) -> list:
        """The registry's inks.csv ink_ids (read only) — offered in the ink_id cell, nothing more."""
        rows, _p = read_inks_csv(self._inks_csv())
        return [r["ink_id"] for r in rows]

    def refresh_inks(self) -> None:
        path = self._inks_csv()
        sug, prob = read_inks_csv(path)
        bits = [f"Your inks: one row each — empty cells are {MISSING_CELL}; Tartnik never fills in a typical value."]
        # v1.3 (item 3): the banner shows one line; the rest (inks.csv, problems) is its tooltip
        head = ("Your inks: some rows were not loaded (hover for why)." if self.inks.load_problems else
                self.inks.migrated or "Your inks: one row each — Tartnik never fills in a typical value.")
        if self.inks.migrated:
            bits.append(self.inks.migrated)
        if self.inks.load_problems:
            bits.append("; ".join(self.inks.load_problems[:3]))
        if path is None:
            bits.append("No registry folder set (Settings › Records): with it, inks.csv's ink_ids are suggested in "
                        "the ink_id cell.")
        elif prob:
            bits.append(f"inks.csv: {prob}.")
        else:
            bits.append(f"inks.csv ({len(sug)} ink_id{'s' if len(sug) != 1 else ''}) is only read: its ids are "
                        "suggested in the ink_id cell, and it is never written.")
        self.ink_banner.set("warn" if self.inks.load_problems else "info", A_esc(head))
        self.ink_banner.setToolTip(" ".join(bits))
        self.b_set_registry.setVisible(path is None and self._set_registry is not None)
        # v1.3 fix round (2026-11-07): one note line under the table (the selected ink's); the banner shows only when
        # there is something to act on, and the rule and the file are the table's tooltip
        self.ink_banner.setVisible(bool(self.inks.load_problems or self.inks.migrated or
                                        (path is None and self._set_registry is not None)))
        self.ink_table.setToolTip(f"{' '.join(bits)} Kept in the app's data: {self.inks.path}.")
        self._fill_ink_table()
        self.ink_file.setText(f"Kept in the app's data: {self.inks.path.name}")
        self.ink_file.setToolTip(f"{self.inks.path} — a CSV you can open too.")
        self.ink_file.hide()
        self.b_ink_export.setToolTip(f"The table as a CSV (the app keeps it in {self.inks.path})")

    def _fill_ink_table(self, select_row: Optional[int] = None) -> None:
        from PySide6.QtWidgets import QTableWidgetItem
        rows = self.inks.rows()
        cur = select_row if select_row is not None else self._ink_row()
        self._ink_filling = True
        try:
            self.ink_table.setRowCount(len(rows))
            for i, r in enumerate(rows):
                for j, c in enumerate(INK_TABLE_COLUMNS):
                    it = QTableWidgetItem(str(r.get(c, "")))
                    if c in INK_VALUE_KEYS:
                        it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.ink_table.setItem(i, j, it)
        finally:
            self._ink_filling = False
        if rows:
            want = cur if cur is not None and 0 <= cur < len(rows) else self.inks.row_index(
                self._ink_sel or self.inks.selected)
            self.ink_table.selectRow(want if want is not None else 0)
        self._ink_selection_changed()

    def _ink_row(self) -> Optional[int]:
        sel = self.ink_table.selectionModel().selectedRows() if self.ink_table.selectionModel() else []
        return sel[0].row() if sel else None

    def _ink_selection_changed(self) -> None:
        i = self._ink_row()
        rows = self.inks.rows()
        r = rows[i] if i is not None and i < len(rows) else None
        self._ink_sel = (r or {}).get("ink_id") or None
        self.b_ink_del.setEnabled(r is not None)
        self.b_ink_use.setEnabled(bool(self._ink_sel))
        self.b_ink_use.setToolTip("The header's ink: the Electrode card and the print record's ink_id" if self._ink_sel
                                  else "Give the row an ink_id first")
        if r is None:
            self.ink_msg.setText("No ink yet — Add an ink makes a row." if not rows else "")
        elif not self._ink_sel:
            self.ink_msg.setText("This row has no ink_id yet: type one (inks.csv's ids are suggested).")
        else:
            miss = self.inks.missing(self._ink_sel)
            self.ink_msg.setText(f"{self._ink_sel}: " + ("needs " + ", ".join(miss) + " — the areal loading "
                                                         "waits for them." if miss else
                                                         "the Electrode card's areal loading uses these values (est., "
                                                         "with this ink)."))

    def _ink_item_changed(self, it) -> None:
        if self._ink_filling or it is None:
            return
        key = INK_TABLE_COLUMNS[it.column()]
        row = it.row()
        old_id = (self.inks.rows()[row] if row < len(self.inks.rows()) else {}).get("ink_id")
        try:
            val = self.inks.set_cell(row, key, it.text())
        except PresetError as e:
            self._ink_filling = True
            it.setText(self.inks.rows()[row].get(key, ""))
            self._ink_filling = False
            self.ink_msg.setText(f"Not saved: {e}")
            return
        if it.text() != val:
            self._ink_filling = True
            it.setText(val)
            self._ink_filling = False
        self._ink_selection_changed()
        ink_id = self.inks.rows()[row].get("ink_id")
        for i in {old_id, ink_id} - {None, ""}:
            self.inkValuesChanged.emit(i)

    # the actions (the buttons, and for callers / tests)
    def add_ink(self, ink_id: str = "") -> Optional[int]:
        try:
            i = self.inks.add_row(ink_id)
        except PresetError as e:
            self.ink_msg.setText(f"Not added: {e}")
            return None
        self._fill_ink_table(select_row=i)
        self.ink_table.setCurrentCell(i, 0 if not ink_id else 1)       # typing fills the cell (its ink_id / name)
        self.ink_table.setFocus()
        return i

    def delete_ink(self, which: Any = None) -> Optional[dict]:
        i = self.inks.row_index(which) if isinstance(which, str) else (which if which is not None else self._ink_row())
        if i is None:
            return None
        gone = self.inks.delete_row(i)
        self._fill_ink_table(select_row=max(0, i - 1))
        if gone.get("ink_id"):
            self.inkValuesChanged.emit(gone["ink_id"])
            self._toast("ok", f"Deleted the ink {gone['ink_id']} (your ink table)")
        return gone

    def edit_cell(self, which: Any, key: str, text: str) -> bool:
        """Type `text` into a cell as the user does (validated; the table is written at once).  `which`: a row index
        or an ink_id."""
        i = self.inks.row_index(which) if isinstance(which, str) else int(which)
        if i is None:
            return False
        it = self.ink_table.item(i, INK_TABLE_COLUMNS.index(key))
        before = self.inks.rows()[i].get(key)
        it.setText(str(text))
        return self.inks.rows()[i].get(key) != before or str(text).strip() == before

    def use_ink(self, which: Any = None) -> None:
        ink_id = which if isinstance(which, str) else self._ink_sel
        if ink_id:
            self.inkSelected.emit(ink_id)

    def import_inks_clicked(self) -> Optional[tuple]:
        p = self._open_path("Import inks (CSV)", "", "CSV (*.csv)")
        return self.import_inks(Path(p)) if p else None

    def import_inks(self, p: Path) -> Optional[tuple]:
        try:
            added, updated = self.inks.import_csv(p)
        except PresetError as e:
            self.ink_msg.setText(f"Not imported — nothing was written: {e}")
            self._toast("fail", f"Not imported: {e}")
            return None
        self._fill_ink_table()
        for i in self.inks.ink_ids():
            self.inkValuesChanged.emit(i)
        self._toast("ok", f"{Path(p).name}: {added} ink(s) added, {updated} updated (your ink table)")
        return added, updated

    def export_inks_clicked(self) -> Optional[Path]:
        p = self._save_path("Export the ink table (CSV)", "inks_ajslice.csv", "CSV (*.csv)")
        if not p:
            return None
        out = self.inks.export_csv(Path(p))
        self._toast("ok", f"Exported {out.name}")
        return out

    def open_tab(self, which: str) -> None:
        self.tabs.setCurrentIndex({"inks": 1, "assumptions": self.ASSUMPTIONS_TAB}.get(which, 0))

    # ------------------------------------------------------------------ v1.6 work-package: the Assumptions tab (read only)
    ASSUMPTIONS_TAB = 2

    def _build_assumptions(self) -> None:
        from .widgets import CollapsibleSection
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(label("The values Tartnik assumes rather than measures, and what each one decides. Read only: "
                            "a coupon print replaces an assumed value with a measured one.", "caption", wrap=True))
        self.as_proc_title = overline("Process values")
        lay.addWidget(self.as_proc_title)
        self.as_proc_model = RowsModel([("label", "Value", "text"), ("value", "Now", "mono"),
                                        ("status", "Measured / assumed", "text"), ("decides", "What it decides", "text"),
                                        ("measured_by", "Measured by", "text")],
                                       tooltips={"status": "Measured, with its date, or assumed — hover for the note"})
        self.as_proc = DataTable(self.as_proc_model, sortable=False, stretch_col=3)
        lay.addWidget(self.as_proc)
        frow = QHBoxLayout()
        frow.addWidget(overline("Thresholds in the program"))
        frow.addStretch(1)
        self.as_filter = QLineEdit()
        self.as_filter.setPlaceholderText("Filter: a name or a word")
        self.as_filter.setClearButtonEnabled(True)
        self.as_filter.setFixedWidth(260)
        self.as_filter.textChanged.connect(lambda _t: self.fill_assumptions())
        frow.addWidget(self.as_filter)
        lay.addLayout(frow)
        cols = [("name", "Name", "mono"), ("value", "Value", "mono"), ("unit", "Unit", "text"),
                ("decides", "What it decides", "text"), ("source", "Source", "text"),
                ("status", "Measured / assumed", "text")]
        self.as_model = RowsModel(cols, tooltips={"name": "The constant's name in the program — hover for its module"})
        self.as_table = DataTable(self.as_model, sortable=True, stretch_col=3,
                                  initial_sort=(0, Qt.SortOrder.AscendingOrder))
        lay.addWidget(self.as_table, 2)
        self.as_inner = CollapsibleSection("Numerical tolerances and time limits", expanded=False)
        self.as_inner_model = RowsModel(cols)
        self.as_inner_table = DataTable(self.as_inner_model, sortable=True, stretch_col=3,
                                        initial_sort=(0, Qt.SortOrder.AscendingOrder))
        self.as_inner.body.addWidget(self.as_inner_table)
        lay.addWidget(self.as_inner, 1)
        self.as_note = label("", "caption", wrap=True)
        lay.addWidget(self.as_note)
        self.tabs.addTab(page, "Assumptions")

    def assumption_rows(self) -> tuple[list, list]:
        """(the rows that decide a verdict, a size or a design; the program's inner tolerances and time limits), from
        the registry (`ajslice.assumptions`, each value read from its constant now), filtered by the filter field."""
        from .. import assumptions as AS
        q = self.as_filter.text().strip().lower() if hasattr(self, "as_filter") else ""
        dec, inner = [], []
        for a in AS.all_assumptions():
            vt = AS.value_text(a)
            row = {"name": a.name, "_tip_name": f"{a.module}.{a.name}", "value": _short(vt, 16), "_tip_value": vt,
                   "unit": a.unit, "_tip_unit": a.unit,
                   "decides": a.decides, "_tip_decides": a.decides, "source": ui_marks(a.source),
                   "_tip_source": ui_marks(a.source) + (f"\nMeasured by: {a.measured_by}" if a.measured_by else ""),
                   **assumption_status(a.source)}
            if q and not any(q in str(row.get(k, "")).lower() for k in ("name", "decides", "source", "_tip_name")):
                continue
            (inner if a.group == "inner" else dec).append(row)
        return dec, inner

    def fill_assumptions(self) -> None:
        """The tab's tables: the process values of the preset selected (else the one in use), then the registry."""
        pid = self._sel if self._sel is not None else self._current()
        info = self.lib.get(pid) if pid is not None else None
        self.as_proc_title.setText((f"Process values — {info.label}" if info is not None else "Process values").upper())
        self.as_proc_model.set_rows(process_rows(info.entry, info.user_fields) if info is not None else [])
        self.as_proc.fit_height(len(PROCESS_VALUES))
        dec, inner = self.assumption_rows()
        self.as_model.set_rows(dec)
        self.as_inner_model.set_rows(inner)
        from PySide6.QtWidgets import QHeaderView
        for t in (self.as_table, self.as_inner_table):          # the long columns at a set width (hover: the whole)
            hh = t.horizontalHeader()
            for col, w in ((1, 110), (2, 120), (4, 230)):
                hh.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
                t.setColumnWidth(col, w)
        self.as_inner.set_title(f"Numerical tolerances and time limits ({len(inner)})")
        from .. import assumptions as AS
        errs = "; ".join(f"{k}: {v}" for k, v in AS.LOAD_ERRORS.items())
        self.as_note.setText(f"{len(dec) + len(inner)} values, each read from the program as it runs."
                             + (f" Not loaded in this build: {errs}" if errs else ""))


class _InkCellDelegate(QStyledItemDelegate):
    """The ink table's cells: an empty value cell reads [MISSING] (its editor starts empty); the ink_id cell suggests
    inks.csv's ids (a QCompleter) — nothing more."""

    def __init__(self, parent=None, *, suggestions: Optional[Callable[[], list]] = None) -> None:
        super().__init__(parent)
        self._suggestions = suggestions

    def initStyleOption(self, option, index) -> None:          # noqa: N802 (Qt name)
        super().initStyleOption(option, index)
        key = INK_TABLE_COLUMNS[index.column()] if 0 <= index.column() < len(INK_TABLE_COLUMNS) else ""
        if not str(index.data() or "").strip():
            if key in INK_VALUE_KEYS:
                option.text = MISSING_CELL
            elif key == "ink_id":
                option.text = "(type an ink_id)"

    def createEditor(self, parent, option, index):             # noqa: N802 (Qt name)
        ed = super().createEditor(parent, option, index)
        if INK_TABLE_COLUMNS[index.column()] == "ink_id" and isinstance(ed, QLineEdit) and self._suggestions:
            from PySide6.QtWidgets import QCompleter
            ids = list(self._suggestions() or [])
            if ids:
                c = QCompleter(ids, ed)
                c.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
                ed.setCompleter(c)
        return ed


def A_esc(text: Any) -> str:
    import html
    return html.escape(str(text), quote=False)


__all__ = ["data_dir", "presets_dir", "PresetError", "validate_entry", "check_id", "family_of", "version_of",
           "entry_hash", "provenance", "PresetInfo", "PresetLibrary", "InkLibrary", "read_inks_csv", "INK_VALUES",
           "INK_TABLE_COLUMNS", "INK_TABLE_FILE", "PresetsSheet"]
