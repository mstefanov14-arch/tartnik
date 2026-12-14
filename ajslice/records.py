"""
ajslice.records — print records (v1.1 E, the core; builds the *Log this print* form on it).

The print log is the lab registry's `registry/prints.csv` (one row per print run on the AJ300; its rules are in the
registry's README).  ajslice only ever APPENDS to it:

  * At Export the app keeps a *pending record* next to the .lsp — `<name>.print_record.json` — with what the app knows:
    the date, the design name (`lab_name`), the nozzle, the layer count, the .lsp (path; name + SHA-256 in the notes),
    the active profile (id + values, in the notes) and `compensation` "none".  Everything the app does not know stays
    EMPTY (flows, standoff, stage speed actually used, temperatures, ink, operator, atomizer, …): never a "typical"
    value.  The focusing ratio is computed from the flows (sheath / carrier) and never written.
  * After printing, the user logs the print (`ajslice records log --csv … --from <name>.print_record.json --set …`, later
    the app's form): the row is shown, the user confirms (y/N), and ONE row is appended with the next free `print_id`
    `P-YYYY-MM-DD-NN` for that date.  The per-feature outcome, image paths and photo-calibration results go into a
    sidecar `<print_id>.outcome.json` next to the export, referenced from the row's `notes`.
  * Existing rows are never edited: the new file is the old bytes + one line, checked byte for byte before it replaces
    the old file (`append_print`).

`read_prints` reads the table for the later Prints tab.  Qt-free; stdlib only.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

#: The `registry/prints.csv` header, exactly (staged copy, 2026-11-02).  A file with any other header is refused.
PRINTS_HEADER: tuple[str, ...] = (
    "print_id", "lab_name", "date", "operator", "area", "purpose", "ink_id", "atomizer", "sheath_flow_sccm",
    "atomizer_flow_sccm", "exhaust_flow_sccm", "nozzle_diameter_um", "standoff_mm", "stage_speed_mm_s",
    "platen_temp_C", "ink_bath_temp_C", "ua_drive", "layers", "lisp_script", "printer_program", "compensation",
    "post_process", "sample_ids", "notes")
#: the fields ajslice prefills at Export (everything else stays empty until the user types it)
PREFILLED = ("lab_name", "date", "nozzle_diameter_um", "layers", "lisp_script", "compensation", "notes")
#: numbers (a typed value must parse as one; the unit is in the column name)
NUMERIC_FIELDS = ("sheath_flow_sccm", "atomizer_flow_sccm", "exhaust_flow_sccm", "nozzle_diameter_um", "standoff_mm",
                  "stage_speed_mm_s", "platen_temp_C", "ink_bath_temp_C")
INTEGER_FIELDS = ("layers",)
#: aj_printing.md: "PA (pneumatic — current) / UA (ultrasonic — possible later)"; "none / linear / compensated"
ATOMIZERS = ("PA", "UA")
COMPENSATIONS = ("none", "linear", "compensated")
#: computed from the flows (sheath / carrier) by scripts — never a column, never typed (aj_printing.md)
NEVER_STORED = ("focusing_ratio", "focus_ratio", "fr")

PENDING_SCHEMA = "ajslice.print_record/1"
OUTCOME_SCHEMA = "ajslice.print_outcome/1"
PENDING_SUFFIX = ".print_record.json"
OUTCOME_SUFFIX = ".outcome.json"
PRINT_ID_RE = re.compile(r"^P-(\d{4}-\d{2}-\d{2})-(\d{2,})$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LOCK_SUFFIX = ".ajslice-lock"


class RecordError(ValueError):
    """A record that cannot be written as asked (one plain sentence; nothing was written)."""


class HeaderMismatch(RecordError):
    """The CSV's header is not the registry's prints.csv header."""


# --------------------------------------------------------------------------- #
# the pending record (at Export)
# --------------------------------------------------------------------------- #
def sha256_file(path: Union[str, Path], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _num(v: Any) -> str:
    """A number as the CSV shows it: 300 → '300', 0.25 → '0.25', 2.0 → '2' (shortest exact text)."""
    if v is None or v == "":
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else repr(v)
    return str(v)


def nozzle_diameter_um(profile: Any) -> Optional[float]:
    """The nozzle diameter the preset is for: a numeric preset id (300), a preset's own `nozzle_diameter_um`, or its
    label's "<N> um nozzle" ("Optomec AJ300, 300 um nozzle — LFP …").  None when the preset does not say."""
    explicit = _get(profile, "nozzle_diameter_um")
    if isinstance(explicit, (int, float)) and explicit > 0:
        return float(explicit)
    nid = _get(profile, "nozzle_um")
    if isinstance(nid, (int, float)) and not isinstance(nid, bool) and nid > 0:
        return float(nid)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:um|µm|micron)\s+nozzle", str(_get(profile, "preset_label", "") or ""), re.I)
    return float(m.group(1)) if m else None


#: profile values noted with every record: (field, label, unit)
_PROFILE_NOTE_FIELDS = (("arc_diameter_um", "droplet", "um"), ("layer_height_um", "layer", "um"),
                        ("critical_angle_deg", "critical angle", "deg"), ("min_trace_um", "min trace", "um"),
                        ("clearance_um", "clearance", "um"), ("line_width_um", "line width", "um"),
                        ("scan_speed_mm_s", "scan speed (intended)", "mm/s"),
                        ("shutter_cycle_s", "shutter cycle", "s"))


def profile_note(profile: Any) -> str:
    """'profile 300 (Optomec AJ300, 300 um nozzle): droplet 30 um (yours), layer 2 um (yours) [ASSUMED], …' — ASCII
    (Excel shows a UTF-8 CSV without a BOM as mojibake).  The focusing ratio is left out: it is computed from the
    recorded flows, never taken from a preset."""
    if profile is None:
        return ""
    from .model import field_name, read_record_value
    supplied = {field_name(f) for f in (_get(profile, "user_supplied", ()) or ())}   # a record's names: earlier keys
    notes = _get(profile, "preset_notes", {}) or {}
    parts = []
    for f, lab, unit in _PROFILE_NOTE_FIELDS:
        v = read_record_value(profile, f) if isinstance(profile, Mapping) else _get(profile, f)
        if v is None:
            continue
        src = "yours" if f in supplied else "preset"
        tag = ""
        if f == "layer_height_um" and not str(notes.get(f, "")).startswith("measured"):
            tag = " [ASSUMED]"
        parts.append(f"{lab} {_num(v)} {unit} ({src}){tag}")
    pid = _get(profile, "nozzle_um")
    label = _get(profile, "preset_label", "") or ""
    head = f"profile {pid}" + (f" ({label})" if label and label != str(pid) else "")
    return head + ": " + ", ".join(parts)


def _plan_counts(plan: Any) -> tuple[Optional[str], Optional[int], int]:
    """(name, n_layers, passes) of a BuildPlan or a plan / summary dict."""
    name = _get(plan, "name")
    n = _get(plan, "n_layers")
    if n is None:
        n = _get(plan, "layers")
    passes = _get(plan, "passes", 1) or 1
    try:
        n = int(n) if n is not None else None
    except (TypeError, ValueError):
        n = None
    return (str(name) if name else None), n, int(passes)


def pending_record(plan: Any, profile: Any, export_paths: Union[Mapping[str, Any], Sequence[Any]], *,
                   name: Optional[str] = None, when: Optional[dt.datetime] = None, lsp: Optional[Any] = None,
                   compensation: Optional[str] = None, design_note: str = "", ajslice_version: Optional[str] = None) -> dict:
    """The record prefilled at Export: date (the export date — the print date is set when the print is logged),
    `lab_name` (the design name), `nozzle_diameter_um`, `layers`, `lisp_script` (the exported .lsp path as given; its
    name + SHA-256 in the notes), the profile id + values (notes) and `compensation` "none" unless known.  Everything
    else stays EMPTY.

    `plan`: a BuildPlan (or its plan / summary dict); `profile`: the ProcessProfile the export used (or a dict);
    `export_paths`: the written files ({kind: path} or a list); `lsp`: the .lsp (default: the first *.lsp of them)."""
    paths = list(export_paths.values()) if isinstance(export_paths, Mapping) else list(export_paths or ())
    paths = [Path(p) for p in paths if p]
    lsp_path = Path(lsp) if lsp is not None else next((p for p in paths if p.suffix.lower() == ".lsp"), None)
    if lsp_path is None:
        raise RecordError("no .lsp among the exported files — a print record belongs to an exported .lsp")
    pname, n_layers, passes = _plan_counts(plan)
    design = name or pname or lsp_path.stem
    when = when or dt.datetime.now().astimezone()
    if compensation is not None and compensation not in COMPENSATIONS:
        raise RecordError(f"compensation must be one of {', '.join(COMPENSATIONS)} (got {compensation!r})")
    row = {k: "" for k in PRINTS_HEADER}
    row["lab_name"] = design
    row["date"] = when.date().isoformat()
    nd = nozzle_diameter_um(profile)
    row["nozzle_diameter_um"] = _num(nd) if nd is not None else ""
    if n_layers is not None:
        row["layers"] = str(n_layers * passes)
    row["lisp_script"] = str(lsp_path)
    row["compensation"] = compensation or "none"
    files = []
    for p in paths:
        if p.is_file():
            files.append({"file": p.name, "sha256": sha256_file(p), "bytes": p.stat().st_size})
    lsp_sha = sha256_file(lsp_path) if lsp_path.is_file() else None
    app_notes = []
    app_notes.append(f"lsp {lsp_path.name} sha256 {lsp_sha}" if lsp_sha else f"lsp {lsp_path.name} (not found at "
                                                                              "export: no hash) [VERIFY]")
    if n_layers is not None and passes > 1:
        app_notes.append(f"layers = {n_layers} layer(s) x {passes} passes")
    pn = profile_note(profile)
    if pn:
        app_notes.append(pn)
    if design_note:
        app_notes.append(design_note)
    if ajslice_version is None:
        try:
            from . import __version__ as ajslice_version
        except Exception:                                   # pragma: no cover
            ajslice_version = ""
    app_notes.append(f"exported by ajslice {ajslice_version} {when.isoformat(timespec='seconds')}")
    prof_d = None
    if profile is not None:
        try:
            from dataclasses import asdict, is_dataclass
            from .model import profile_asdict, record_dict
            prof_d = record_dict(profile_asdict(profile)) if is_dataclass(profile) else dict(profile)
        except Exception:
            prof_d = None
        if prof_d is not None:
            prof_d.pop("preset_notes", None)
            prof_d.pop("focus_ratio", None)                 # never carried into a record (computed from the flows)
    rec = {"schema": PENDING_SCHEMA, "created": when.isoformat(timespec="seconds"),
           "ajslice_version": ajslice_version, "row": row, "app_notes": app_notes,
           "export": {"folder": str(lsp_path.parent), "lsp": str(lsp_path), "lsp_sha256": lsp_sha, "files": files},
           "profile": prof_d, "outcome": None, "logged": [],
           "about": ("ajslice pending print record: the values ajslice knows at Export. Empty fields stay empty until "
                     "you type them when you log the print (ajslice records log). Nothing here is a typical value.")}
    if hasattr(_get(plan, "reference_set"), "file_range"):   # the reference set printed beside the part (ajslice.refset)
        from .refset import record_block
        rec["reference_set"] = record_block(plan)
    return rec


def pending_path_for(lsp: Union[str, Path]) -> Path:
    """`<name>.print_record.json` next to the .lsp."""
    p = Path(lsp)
    return p.with_name(p.stem + PENDING_SUFFIX)


def write_pending(record: dict, path: Optional[Union[str, Path]] = None, *, overwrite: bool = False) -> Path:
    """Write the pending record next to its .lsp (`<name>.print_record.json`); refuses to replace one unless
    `overwrite` (a re-export of the same name)."""
    p = Path(path) if path is not None else pending_path_for(record["export"]["lsp"])
    if p.exists() and not overwrite:
        raise RecordError(f"{p} exists (a pending record for this export)")
    p.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_pending(path: Union[str, Path]) -> dict:
    p = Path(path)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RecordError(f"{p}: not a readable print record ({e})") from e
    if not isinstance(d, dict) or d.get("schema") != PENDING_SCHEMA or not isinstance(d.get("row"), dict):
        raise RecordError(f"{p}: not an ajslice print record (schema {PENDING_SCHEMA})")
    unknown = [k for k in d["row"] if k not in PRINTS_HEADER]
    if unknown:
        raise RecordError(f"{p}: fields not in prints.csv: {', '.join(unknown)}")
    d["_path"] = str(p)
    return d


# --------------------------------------------------------------------------- #
# values typed when the print is logged
# --------------------------------------------------------------------------- #
def check_value(field_name: str, value: str) -> Optional[str]:
    """A problem with one typed value (None = fine); empty is always fine (it stays empty)."""
    v = "" if value is None else str(value)
    if field_name in NEVER_STORED or field_name.lower().replace(" ", "_") in NEVER_STORED:
        return "the focusing ratio is computed from the flows (sheath / carrier), never typed or stored"
    if field_name not in PRINTS_HEADER:
        return f"'{field_name}' is not a prints.csv column"
    if field_name == "print_id":
        return "print_id is assigned when the row is appended (the next free P-YYYY-MM-DD-NN)"
    if v == "":
        return None
    if field_name == "date":
        if not DATE_RE.match(v):
            return f"date must be YYYY-MM-DD (got {v!r})"
        try:
            dt.date.fromisoformat(v)
        except ValueError:
            return f"date {v!r} is not a calendar date"
    if field_name in NUMERIC_FIELDS:
        try:
            float(v)
        except ValueError:
            return f"{field_name} must be a number (the unit is in the column name; got {v!r})"
    if field_name in INTEGER_FIELDS and not re.fullmatch(r"\d+", v):
        return f"{field_name} must be a whole number (got {v!r})"
    if field_name == "compensation" and v not in COMPENSATIONS:
        return f"compensation is one of {', '.join(COMPENSATIONS)} (aj_printing.md; got {v!r})"
    return None


def warnings_for(row: Mapping[str, str], *, ink_ids: Optional[Iterable[str]] = None) -> list[str]:
    """Things to look at before confirming (never a refusal): an atomizer other than PA / UA, an ink not in
    inks.csv, a date that is the export date."""
    out = []
    a = (row.get("atomizer") or "").strip()
    if a and a not in ATOMIZERS:
        out.append(f"atomizer {a!r} is not PA or UA (aj_printing.md)")
    ink = (row.get("ink_id") or "").strip()
    if ink and ink_ids is not None and ink not in set(ink_ids):
        out.append(f"ink_id {ink!r} is not in inks.csv (log the ink there first, or check the id)")
    return out


def apply_sets(record: dict, sets: Union[Mapping[str, str], Sequence[str], None]) -> dict:
    """`field=value` assignments (CLI `--set`) onto the record's row.  `notes=…` is YOUR note: ajslice's own notes
    (the .lsp hash, the profile) are kept and joined after it.  Raises RecordError naming every bad one."""
    if not sets:
        return record
    pairs = []
    if isinstance(sets, Mapping):
        pairs = [(str(k), "" if v is None else str(v)) for k, v in sets.items()]
    else:
        for s in sets:
            if "=" not in str(s):
                raise RecordError(f"--set {s!r}: expected field=value (e.g. sheath_flow_sccm=40)")
            k, v = str(s).split("=", 1)
            pairs.append((k.strip(), v.strip()))
    probs = [f"{k}: {p}" for k, v in pairs for p in [check_value(k, v)] if p]
    if probs:
        raise RecordError("; ".join(probs))
    for k, v in pairs:
        record["row"][k] = v
    return record


# --------------------------------------------------------------------------- #
# outcome (after printing)
# --------------------------------------------------------------------------- #
def outcome_summary(outcome: Optional[Mapping[str, Any]], sidecar_name: str = "") -> str:
    """'outcome: 5/6 features pass (fail: pillar_3); 4 image(s); photo calibration measurements.csv — P-…outcome.json'
    (one line for the row's notes)."""
    if not outcome:
        return ""
    parts = []
    feats = list(outcome.get("features") or [])
    if feats:
        res = [(str(f.get("feature", f.get("name", "?"))), str(f.get("result", "")).lower()) for f in feats]
        npass = sum(1 for _, r in res if r == "pass")
        fails = [n for n, r in res if r == "fail"]
        s = f"{npass}/{len(res)} features pass"
        if fails:
            s += " (fail: " + ", ".join(fails[:6]) + (", ..." if len(fails) > 6 else "") + ")"
        parts.append(s)
    imgs = list(outcome.get("images") or [])
    if imgs:
        parts.append(f"{len(imgs)} image(s)")
    pc = outcome.get("photo_calibration")
    if pc:
        parts.append("photo calibration " + (Path(str(pc.get("csv"))).name if isinstance(pc, Mapping) and pc.get("csv")
                                             else "attached"))
    if outcome.get("notes"):
        parts.append(str(outcome["notes"]).replace("\n", " ").strip())
    if not parts:
        return ""
    return "outcome: " + "; ".join(parts) + (f" (see {sidecar_name})" if sidecar_name else "")


def check_outcome(outcome: Mapping[str, Any]) -> None:
    feats = outcome.get("features") or []
    if not isinstance(feats, list):
        raise RecordError("outcome 'features' must be a list of {feature, result: pass|fail}")
    for f in feats:
        r = str((f or {}).get("result", "")).lower()
        if r not in ("pass", "fail", ""):
            raise RecordError(f"outcome feature {f!r}: result must be pass or fail")
    if not isinstance(outcome.get("images") or [], list):
        raise RecordError("outcome 'images' must be a list of paths (they stay where they are; read only)")


def load_outcome(path: Union[str, Path]) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RecordError(f"{path}: not a readable outcome JSON ({e})") from e
    if not isinstance(d, dict):
        raise RecordError(f"{path}: an outcome is a JSON object (features, images, photo_calibration, notes)")
    check_outcome(d)
    return d


# --------------------------------------------------------------------------- #
# the CSV
# --------------------------------------------------------------------------- #
@dataclass
class CsvFile:
    path: Path
    raw: bytes                      # the file's bytes, exactly
    header: list[str]
    rows: list[dict]
    newline: str                    # the file's line ending ("\n" or "\r\n")
    bom: bool


def _line_ending(raw: bytes) -> Optional[str]:
    i = raw.find(b"\n")
    if i < 0:
        return None
    return "\r\n" if i > 0 and raw[i - 1:i] == b"\r" else "\n"


def read_csv_file(csv_path: Union[str, Path]) -> CsvFile:
    p = Path(csv_path)
    try:
        raw = p.read_bytes()
    except FileNotFoundError:
        raise RecordError(f"{p}: no such file (ajslice appends to an existing prints.csv; it never creates one)") \
            from None
    except OSError as e:
        raise RecordError(f"{p}: cannot read ({e})") from e
    bom = raw.startswith(b"\xef\xbb\xbf")
    try:
        text = raw[3:].decode("utf-8") if bom else raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise RecordError(f"{p}: not UTF-8 text ({e}); save it as CSV UTF-8 first") from e
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration:
        raise HeaderMismatch(f"{p} is empty: expected the prints.csv header ({', '.join(PRINTS_HEADER)})") from None
    rows = []
    for i, r in enumerate(reader, start=2):
        if not r or all(c == "" for c in r) and len(r) <= 1:
            continue                                        # a blank line
        rows.append(dict(zip(header, r + [""] * (len(header) - len(r)))))
    return CsvFile(p, raw, header, rows, _line_ending(raw) or "\n", bom)


def header_problem(header: Sequence[str]) -> Optional[str]:
    """None when `header` is exactly PRINTS_HEADER, else one sentence naming the difference."""
    h = [c for c in header]
    if tuple(h) == PRINTS_HEADER:
        return None
    missing = [c for c in PRINTS_HEADER if c not in h]
    extra = [c for c in h if c not in PRINTS_HEADER]
    bits = []
    if missing:
        bits.append("missing " + ", ".join(missing))
    if extra:
        bits.append("not expected " + ", ".join(repr(c) for c in extra))
    if not missing and not extra:
        if len(h) != len(PRINTS_HEADER):
            dup = sorted({c for c in h if h.count(c) > 1})
            bits.append("repeated " + ", ".join(dup))
        else:
            k = next(i for i, (a, b) in enumerate(zip(h, PRINTS_HEADER)) if a != b)
            bits.append(f"column {k + 1} is {h[k]!r} where prints.csv has {PRINTS_HEADER[k]!r} (same columns, "
                        "different order)")
    return "the header is not the prints.csv header: " + "; ".join(bits)


def check_header(header: Sequence[str], path: Union[str, Path] = "") -> None:
    prob = header_problem(header)
    if prob:
        raise HeaderMismatch((f"{path}: " if path else "") + prob + " — nothing written")


def read_prints(csv_path: Union[str, Path], *, strict: bool = True) -> list[dict]:
    """The rows of prints.csv as {column: text} dicts, in file order (for the Prints tab).  `strict`: refuse a file
    whose header is not the prints.csv header."""
    f = read_csv_file(csv_path)
    if strict:
        check_header(f.header, f.path)
    return f.rows


def read_ink_ids(inks_csv: Union[str, Path]) -> Optional[list[str]]:
    """The ink_id column of inks.csv (read only); None when the file is missing or has no ink_id column."""
    p = Path(inks_csv)
    if not p.is_file():
        return None
    try:
        text = p.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return None
    rd = csv.DictReader(io.StringIO(text, newline=""))
    if not rd.fieldnames or "ink_id" not in rd.fieldnames:
        return None
    return [r["ink_id"] for r in rd if r.get("ink_id")]


def focusing_ratio(row: Mapping[str, str]) -> Optional[float]:
    """Sheath / carrier (atomizer) flow of a logged row — computed for display, never stored (aj_printing.md).  None
    when either flow is empty or not a positive number."""
    try:
        s = float(row.get("sheath_flow_sccm") or "")
        c = float(row.get("atomizer_flow_sccm") or "")
    except ValueError:
        return None
    return s / c if c > 0 and s >= 0 else None


def next_print_id(rows: Iterable[Mapping[str, str]], date: str) -> str:
    """`P-<date>-NN`: one more than the highest NN already used for that date in the file (01 for the first);
    numbers are never reused, so a gap stays a gap."""
    if not DATE_RE.match(date or ""):
        raise RecordError(f"the print date must be YYYY-MM-DD to make the print_id (got {date!r}) — "
                          "set it with --set date=YYYY-MM-DD")
    used = []
    for r in rows:
        m = PRINT_ID_RE.match((r.get("print_id") or "").strip())
        if m and m.group(1) == date:
            used.append(int(m.group(2)))
    return f"P-{date}-{(max(used) + 1 if used else 1):02d}"


def final_notes(record: Mapping[str, Any], outcome_line: str = "") -> str:
    """YOUR note, then the outcome line, then ajslice's notes — one line ('; ' between the app's, ' | ' between
    the parts)."""
    row = record["row"]
    mine = (row.get("notes") or "").replace("\r", " ").replace("\n", " ").strip()
    app = "; ".join(str(x) for x in (record.get("app_notes") or []) if x)
    return " | ".join(x for x in (mine, outcome_line, ("ajslice: " + app) if app else "") if x)


def build_row(record: Mapping[str, Any], rows: Sequence[Mapping[str, str]], *, outcome_line: str = "") -> dict:
    """The row to append: the record's values (empty stays empty), the next print_id for its date, the final notes."""
    src = record["row"]
    probs = [f"{k}: {p}" for k in src for p in [check_value(k, src.get(k, ""))] if p and k != "print_id"]
    if probs:
        raise RecordError("; ".join(probs))
    row = {k: ("" if src.get(k) is None else str(src.get(k))) for k in PRINTS_HEADER}
    row["print_id"] = next_print_id(rows, row["date"])
    row["notes"] = final_notes(record, outcome_line)
    for k in NEVER_STORED:
        row.pop(k, None)
    return row


def render_row(row: Mapping[str, str], newline: str) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=newline, quoting=csv.QUOTE_MINIMAL)
    w.writerow([row.get(k, "") for k in PRINTS_HEADER])
    return buf.getvalue().encode("utf-8")


def row_lines(row: Mapping[str, str]) -> list[str]:
    """The row as the console shows it before asking (one 'field: value' line each; empty fields marked)."""
    w = max(len(k) for k in PRINTS_HEADER)
    return [f"  {k.ljust(w)}  {row.get(k) if row.get(k) else '(empty)'}" for k in PRINTS_HEADER]


@dataclass
class Prepared:
    csv: CsvFile
    record: dict
    row: dict
    line: bytes
    outcome: Optional[dict] = None
    outcome_path: Optional[Path] = None
    warnings: list = field(default_factory=list)


def prepare_row(csv_path: Union[str, Path], record: dict, *, outcome: Optional[Mapping[str, Any]] = None,
                outcome_dir: Optional[Union[str, Path]] = None, ink_ids: Optional[Iterable[str]] = None) -> Prepared:
    """Read prints.csv, check its header, and make the row (print_id, notes) WITHOUT writing anything — what the
    user confirms."""
    f = read_csv_file(csv_path)
    check_header(f.header, f.path)
    oc = dict(outcome) if outcome else (dict(record["outcome"]) if record.get("outcome") else None)
    opath = None
    oline = ""
    if oc:
        check_outcome(oc)
        pid = next_print_id(f.rows, record["row"].get("date", ""))
        folder = Path(outcome_dir) if outcome_dir else Path((record.get("export") or {}).get("folder") or Path(f.path).parent)
        opath = folder / f"{pid}{OUTCOME_SUFFIX}"
        if opath.exists():
            raise RecordError(f"{opath} exists — an outcome for that print_id is already there; nothing written")
        oline = outcome_summary(oc, opath.name)
    row = build_row(record, f.rows, outcome_line=oline)
    if ink_ids is None:
        ink_ids = read_ink_ids(Path(f.path).with_name("inks.csv"))
    return Prepared(f, record, row, render_row(row, f.newline), oc, opath, warnings_for(row, ink_ids=ink_ids))


def ask_stdin(prep: "Prepared", *, stdin=None, stdout=None) -> bool:
    """The console confirmation: the row, then 'Append this row to <csv>? [y/N]' — only y / yes appends (EOF = no)."""
    import sys
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    print(f"New row for {prep.csv.path} ({len(prep.csv.rows)} row(s) there now; they are not changed):", file=stdout)
    for line in row_lines(prep.row):
        print(line, file=stdout)
    if prep.outcome_path is not None:
        print(f"  + outcome sidecar {prep.outcome_path}", file=stdout)
    for w in prep.warnings:
        print(f"  check: {w}", file=stdout)
    print(f"Append this row to {prep.csv.path.name}? [y/N] ", end="", file=stdout, flush=True)
    try:
        ans = stdin.readline()
    except (OSError, ValueError):
        ans = ""
    if not ans:
        print("", file=stdout)
    return ans.strip().lower() in ("y", "yes")


@dataclass
class AppendResult:
    print_id: str
    row: dict
    csv_path: Path
    outcome_path: Optional[Path]
    rows_before: int


class _Lock:
    """`<csv>.ajslice-lock` created exclusively (one writer at a time); removed on exit."""

    def __init__(self, csv_path: Path) -> None:
        self.path = csv_path.with_name(csv_path.name + LOCK_SUFFIX)
        self.fd: Optional[int] = None

    def __enter__(self) -> "_Lock":
        try:
            self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RecordError(f"{self.path} exists: another ajslice is logging a print to this file (or one stopped "
                              "mid-way — delete the lock file if no other ajslice is running); nothing written") from None
        os.write(self.fd, f"ajslice pid {os.getpid()}\n".encode())
        return self

    def __exit__(self, *exc) -> None:
        if self.fd is not None:
            os.close(self.fd)
        try:
            self.path.unlink()
        except OSError:
            pass


def append_print(csv_path: Union[str, Path], record: dict, *,
                 confirm: Union[bool, Callable[["Prepared"], bool]] = True,
                 outcome: Optional[Mapping[str, Any]] = None, outcome_dir: Optional[Union[str, Path]] = None,
                 ink_ids: Optional[Iterable[str]] = None) -> Optional[AppendResult]:
    """Append ONE row for `record` to prints.csv, after the user confirms it.

    `confirm`: True = ask on the console (y/N, `ask_stdin`); or a callable given the Prepared row (the app's form)
    that returns True only when the user said yes.  False is refused: a row is never appended unconfirmed.
    Returns None when the user declined (nothing written).

    The header must match exactly (HeaderMismatch names the difference).  The print_id is the next free number for
    the row's date.  The new file is written to a temporary copy in the same folder — the old bytes, exactly, + the
    new line in the file's own line ending (csv quoting, UTF-8) — read back and checked (old bytes unchanged, one
    more row, the new row as confirmed), then it replaces the file (os.replace).  The outcome sidecar
    `<print_id>.outcome.json` (features / images / photo calibration) is written next to the export first and
    removed again if the append fails."""
    if confirm is False or confirm is None:
        raise RecordError("a print record is appended only after the user confirms it (confirm=True asks on the "
                          "console; the app passes its form's answer)")
    asker = ask_stdin if confirm is True else confirm
    prep = prepare_row(csv_path, record, outcome=outcome, outcome_dir=outcome_dir, ink_ids=ink_ids)
    if not asker(prep):
        return None
    path = prep.csv.path
    with _Lock(path):
        try:
            now = path.read_bytes()
        except OSError as e:
            raise RecordError(f"{path}: cannot read ({e}); nothing written") from e
        if now != prep.csv.raw:
            raise RecordError(f"{path} changed while the row was being confirmed — nothing written; log it again "
                              "(the print_id may change)")
        old = prep.csv.raw
        sep = b"" if not old or old.endswith(b"\n") else prep.csv.newline.encode()
        new = old + sep + prep.line
        written_outcome = None
        if prep.outcome is not None and prep.outcome_path is not None:
            prep.outcome_path.parent.mkdir(parents=True, exist_ok=True)
            doc = {"schema": OUTCOME_SCHEMA, "print_id": prep.row["print_id"], "csv": str(path),
                   "lab_name": prep.row["lab_name"], "date": prep.row["date"],
                   "lsp": (record.get("export") or {}).get("lsp"),
                   "lsp_sha256": (record.get("export") or {}).get("lsp_sha256"), **prep.outcome}
            with open(prep.outcome_path, "x", encoding="utf-8") as fh:
                json.dump(doc, fh, indent=2, ensure_ascii=False)
            written_outcome = prep.outcome_path
        tmp = None
        try:
            fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp", dir=str(path.parent))
            with os.fdopen(fd, "wb") as fh:
                fh.write(new)
                fh.flush()
                os.fsync(fh.fileno())
            back = Path(tmp).read_bytes()
            if back != new or not back.startswith(old):
                raise RecordError("the temporary copy did not read back as written; nothing changed")
            chk = read_csv_file(tmp)
            if chk.header != prep.csv.header or len(chk.rows) != len(prep.csv.rows) + 1 \
                    or chk.rows[:-1] != prep.csv.rows or [chk.rows[-1].get(k, "") for k in PRINTS_HEADER] \
                    != [prep.row[k] for k in PRINTS_HEADER]:
                raise RecordError("the new row did not parse back as confirmed; nothing changed")
            try:
                import shutil
                shutil.copymode(path, tmp)
            except OSError:
                pass
            try:
                os.replace(tmp, path)
            except PermissionError as e:
                raise RecordError(f"{path} is open in another program (Excel?) — close it and log again; nothing "
                                  f"changed ({e})") from e
            tmp = None
        except BaseException:
            if tmp is not None:
                Path(tmp).unlink(missing_ok=True)
            if written_outcome is not None:
                written_outcome.unlink(missing_ok=True)
            raise
        if path.read_bytes() != new:                        # pragma: no cover — a sync client rewrote it meanwhile
            raise RecordError(f"{path} does not read back as written — check it (the old rows were not edited)")
    return AppendResult(prep.row["print_id"], prep.row, path, written_outcome, len(prep.csv.rows))


def mark_logged(record: dict, result: AppendResult) -> Optional[Path]:
    """Note in the pending record (`logged`) that it was logged as print_id (a design can be printed again: each print
    is its own row)."""
    p = record.get("_path")
    if not p:
        return None
    # the file as it was exported (re-read: the values typed for THIS print must not prefill the next print of it)
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    d.setdefault("logged", []).append({"print_id": result.print_id, "csv": str(result.csv_path),
                                       "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                                       "outcome": str(result.outcome_path) if result.outcome_path else None})
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    return Path(p)
