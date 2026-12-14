"""
ajslice.runs — a run record per print, and a preset fitted across runs (Qt-free; stdlib and the package).

**A run record** is one JSON file per print run (`<runs folder>/<run id>.run.json`, schema `ajslice.run_record/1`):
what was printed and what was measured on it.  It holds the date of the print (typed; never read from the clock), the
ink (an id of the ink records, `ajslice.inks`), the stage speed, the layers, the design file's name and SHA-256, the
measured values of the reference features (the reference set's sheet, `ajslice.refset`) or of a calibration coupon
(the coupon's sheet), each with its `source`, the fit of those values (growth per layer per feature type, as a range;
the bead width at its layer count), pointers to the pending print record and the outcome sidecar of
`ajslice.records`, and free notes.  A value that was not given stays empty: never a typical value.  Storing a run
writes only its own file; the print table (`prints.csv`) is written only by `records log`, after its confirm step.

**A fit across runs** pools the runs' points into one fitted preset: per feature type (pillars, walls, pads) a growth
range across the runs (`calibration.GrowthRange`: low / typical / high, n, every point with its run) whose typical
value is the median of the runs' own typical values (`ACROSS_RUNS_TYPICAL`) and whose low / high are the smallest /
largest reading of any run; the bead width at each layer count is the mean of the runs that measured it.  The preset
is the base preset with those values on top (the layer height from `layer_from`), its `calibration` block recording
the ranges (`growth_range_um`, as a coupon fit records them) and the runs it used; every other value stays the base
preset's.  Runs of different inks, or different stage speeds, are refused together (an ink or speed not recorded counts
as different) unless the caller pools them (`pool_inks` / `pool_speeds`; the command line's `--pool-inks` /
`--pool-speeds`), which the record then says.

The command line: `runs store SHEET …`, `runs list`, `runs fit …`.  All numbers here are ours (fitted from the values
typed into the sheets).
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from .assumptions import Assumption, register

RUN_SCHEMA = "ajslice.run_record/1"
RUN_SUFFIX = ".run.json"
KINDS = ("reference set", "coupon")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
SYNTH_PREFIX = "SYNTH_"
#: the typical value of a feature type across runs: the median of the runs' own typical values (each run's by the
#: coupon fit's rule, its tallest feature's height / layers), so one run far off does not set the preset [ASSUMED]
ACROSS_RUNS_TYPICAL = "median"
#: two stage speeds closer than this (mm/s) are the same speed (float noise of typed values) [ASSUMED]
SPEED_TOL_MM_S = 1e-9

register(Assumption(
    "ACROSS_RUNS_TYPICAL", __name__, lambda: ACROSS_RUNS_TYPICAL, "",
    "the typical growth per layer of a feature type in a preset fitted over several print runs: the "
    "median of the runs' own typical values; low / high are the smallest / largest reading of any run",
    "ours: the median, so that one run far from the others does not set the preset; each run's own value is the "
    "coupon fit's (the tallest feature's height / layers) [ASSUMED]", "more runs of the same ink and speed"))
register(Assumption(
    "SPEED_TOL_MM_S", __name__, lambda: SPEED_TOL_MM_S, "mm/s",
    "two print runs whose stage speeds differ by no more than this are at one speed (a preset fitted over runs)",
    "ours: float noise of typed values [ASSUMED]", "", "inner"))

#: what the fitted preset's record says about its growth range
RUNS_RANGE_NOTE = ("growth per layer (per drop for pillars) of each feature type across print runs, um: typical = the "
                   "median of the runs' own typical values (each the tallest feature's height / layers of that run); "
                   "low / high = the smallest / largest reading of any run (each point's height / layers and each "
                   "run's fitted slope, when positive); slope and intercept = a least-squares line over every run's "
                   "points; points = (run:feature, layers, height um); the spread between runs. Nothing in slicing "
                   "reads this range yet.")
#: the sheet columns a run keeps for every measured value
FEATURE_KEYS = ("feature_id", "group", "n_layers", "design", "measure", "unit", "measured", "notes", "source")


class RunError(ValueError):
    """A run that cannot be stored or read as asked (one sentence; nothing was written)."""


class PoolError(RunError):
    """Runs that are not fitted together unless pooled (different inks or speeds)."""


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _file_ref(path: Optional[Union[str, Path]]) -> Optional[dict]:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise RunError(f"{p}: no such file")
    return {"file": p.name, "sha256": _sha256(p), "bytes": p.stat().st_size}


def _num(v: Any) -> Optional[float]:
    try:
        s = str(v).strip().replace(",", ".")
        return float(s) if s else None
    except (TypeError, ValueError):
        return None


def _int(v: Any) -> Optional[int]:
    n = _num(v)
    return int(round(n)) if n is not None and n > 0 else None


def _measured(v: Any) -> Any:
    """A typed value as the record keeps it: a number, the text as typed (yes / no …), or None when blank."""
    s = str(v if v is not None else "").strip()
    if not s:
        return None
    n = _num(s)
    return n if n is not None else s


def safe_id(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("._-")
    return (s or "run")[:96]


# --------------------------------------------------------------------------- #
# the sheet
# --------------------------------------------------------------------------- #
def read_rows(sheet: Union[str, Path, Sequence[Mapping]]) -> list[dict]:
    from .calibration import read_sheet
    if isinstance(sheet, (str, Path)) and not Path(sheet).is_file():
        raise RunError(f"{sheet}: no such file")
    rows = read_sheet(Path(sheet) if isinstance(sheet, (str, Path)) else list(sheet))
    if not rows or not any({"group", "measure", "measured"} <= set(r) for r in rows):
        raise RunError("not a measurement sheet (no 'group', 'measure' and 'measured' columns)")
    return rows


def sheet_kind(rows: Sequence[Mapping]) -> str:
    """'reference set' (every row a reference feature's), 'coupon' (none); a sheet with both is refused."""
    from .refset import is_reference_row
    ref = [bool(is_reference_row(r)) for r in rows]
    if all(ref):
        return "reference set"
    if not any(ref):
        return "coupon"
    raise RunError("the sheet holds reference-set rows and coupon rows: store them as two runs (one sheet each)")


def file_labels(rows: Sequence[Mapping]) -> list[str]:
    """The files of a reference sheet, in sheet order ('' = the whole-plan file; 'B2', 'S1' … otherwise)."""
    from .refset import row_label
    out: list[str] = []
    for r in rows:
        lab = row_label(r)
        if lab not in out:
            out.append(lab)
    return out


def _design_name(rows: Sequence[Mapping]) -> str:
    """The .lsp a reference sheet's rows name (the last word of their design text)."""
    for r in rows:
        m = re.search(r"([A-Za-z0-9_]+\.lsp)\s*$", str(r.get("design") or ""))
        if m:
            return m.group(1)
    return ""


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def ink_ids(data_root: Optional[Union[str, Path]] = None) -> list[str]:
    """Every ink id of the ink records (built-in and the user's), read without writing."""
    from .inks import InkLibrary
    return InkLibrary(Path(data_root) if data_root else None, write=False).all_ids()


def make_run(sheet: Union[str, Path, Sequence[Mapping]], *, run_id: str = "", date: str = "", ink_id: str = "",
             stage_speed_mm_s: Optional[float] = None, file_label: Optional[str] = None,
             design: Optional[Union[str, Path]] = None, print_record: Optional[Union[str, Path]] = None,
             outcome: Optional[Union[str, Path]] = None, notes: str = "", synthetic: bool = False,
             known_inks: Optional[Sequence[str]] = None) -> dict:
    """The run record of one print from its filled sheet (a reference set's or a coupon's).  `file_label` picks one
    file's rows of a reference sheet that holds several ('' or 'whole' = the whole-plan file).  `known_inks`: the ink
    ids `ink_id` must be one of (None: not checked).  Nothing given is filled in."""
    from . import __version__
    rows = read_rows(sheet)
    kind = sheet_kind(rows)
    label = None
    if kind == "reference set":
        from .refset import row_label
        labels = file_labels(rows)
        want = None if file_label is None else ("" if str(file_label).strip().lower() in ("", "whole") else
                                                str(file_label).strip())
        if want is None:
            if len(labels) > 1:
                raise RunError("the sheet holds the reference sets of several files ("
                               + ", ".join(lab or "whole" for lab in labels) + "): say which was printed (--file)")
            want = labels[0]
        if want not in labels:
            raise RunError(f"no file {want or 'whole'} in the sheet (it has: "
                           + ", ".join(lab or "whole" for lab in labels) + ")")
        rows = [r for r in rows if row_label(r) == want]
        label = want
    date = str(date or "").strip()
    if date and not DATE_RE.match(date):
        raise RunError(f"date {date!r}: YYYY-MM-DD")
    rec = None
    if print_record:
        from .records import RecordError, load_pending
        try:
            rec = load_pending(print_record)
        except RecordError as e:
            raise RunError(str(e)) from e
    ink_id = str(ink_id or "").strip() or str(((rec or {}).get("row") or {}).get("ink_id") or "").strip()
    if ink_id and known_inks is not None and ink_id not in known_inks:
        raise RunError(f"ink {ink_id!r} is not an ink record (the ink ids: {', '.join(known_inks) or 'none'})")
    if stage_speed_mm_s is None and rec is not None:
        stage_speed_mm_s = _num((rec.get("row") or {}).get("stage_speed_mm_s"))
    if stage_speed_mm_s is not None and not float(stage_speed_mm_s) > 0:
        raise RunError(f"stage speed {stage_speed_mm_s}: a speed > 0 mm/s")
    if design:
        dref = _file_ref(design)
    elif rec is not None:
        exp = rec.get("export") or {}
        dref = {"file": Path(str(exp.get("lsp") or "")).name, "sha256": exp.get("lsp_sha256"), "bytes": None}
    else:
        nm = _design_name(rows) if kind == "reference set" else ""
        dref = {"file": nm, "sha256": None, "bytes": None} if nm else None
    oref = None
    if outcome:
        from .records import RecordError, load_outcome
        try:
            load_outcome(outcome)
        except RecordError as e:
            raise RunError(str(e)) from e
        oref = _file_ref(outcome)
    sheet_ref = _file_ref(sheet) if isinstance(sheet, (str, Path)) else None
    if not run_id:
        stem = Path((dref or {}).get("file") or (sheet_ref or {}).get("file") or "run").stem
        run_id = safe_id(f"{date or 'undated'}_{stem}" + (f"_{label}" if label else ""))
        if synthetic and not run_id.startswith(SYNTH_PREFIX):
            run_id = SYNTH_PREFIX + run_id
    if not RUN_ID_RE.match(run_id):
        raise RunError(f"run id {run_id!r}: letters, digits, '.', '_' and '-' (up to 96)")
    if run_id.startswith(SYNTH_PREFIX):
        synthetic = True
    elif synthetic:
        raise RunError(f"a synthetic run's id starts with {SYNTH_PREFIX} (got {run_id!r})")
    feats = []
    for r in rows:
        f = {k: str(r.get(k) or "").strip() for k in FEATURE_KEYS}
        f["n_layers"] = _int(r.get("n_layers"))
        f["measured"] = _measured(r.get("measured"))
        feats.append(f)
    layers = None
    if kind == "reference set":
        ns = {f["n_layers"] for f in feats if f["n_layers"]}
        layers = ns.pop() if len(ns) == 1 else None
    run = {"schema": RUN_SCHEMA, "run_id": run_id, "kind": kind, "is_synthetic": bool(synthetic),
           "date": date, "ink_id": ink_id, "stage_speed_mm_s": None if stage_speed_mm_s is None else
           float(stage_speed_mm_s), "layers": layers, "file_label": label, "design": dref, "sheet": sheet_ref,
           "features": feats, "fit": None, "print_record": None, "outcome": oref, "notes": str(notes or ""),
           "ajslice_version": __version__,
           "about": ("ajslice run record: one print run, what was printed and what was measured on it. Empty values "
                     "were not given; nothing here is a typical value. Fits are ours.")}
    if rec is not None:
        run["print_record"] = {**(_file_ref(print_record) or {}),
                               "print_ids": [x.get("print_id") for x in (rec.get("logged") or []) if
                                             isinstance(x, dict) and x.get("print_id")]}
    run["fit"] = run_fit(run)
    return run


def run_rows(run: Mapping) -> list[dict]:
    """The run's measured values as sheet rows (text cells), for the coupon fit."""
    out = []
    for f in run.get("features") or ():
        r = {k: ("" if f.get(k) is None else str(f.get(k))) for k in FEATURE_KEYS}
        m = f.get("measured")
        r["measured"] = "" if m is None else (format(m, "g") if isinstance(m, (int, float)) else str(m))
        out.append(r)
    return out


def _fit_result(run: Mapping):
    from .calibration import fit
    try:
        return fit(run_rows(run))
    except ValueError as e:
        raise RunError(f"run {run.get('run_id')}: {e}") from e


def run_fit(run: Mapping) -> dict:
    """The fit of one run's values (the coupon fit's rules): growth per layer per feature type as a range, the bead
    width at each layer count (walls at theirs, single lines at one), each pillar's diameter at its drops, the sources
    of the heights.  Empty where nothing was measured."""
    from .calibration import GROWTH_FIELDS
    res = _fit_result(run)
    pil = {}
    for f in run.get("features") or ():
        if f.get("group") == "pillar" and f.get("measure") == "diameter" and isinstance(f.get("measured"), float) \
                and f.get("n_layers"):
            pil.setdefault(str(f["n_layers"]), []).append(f["measured"])
    return {"growth_um": {k: res.growth_range[k].record(fld) for k, fld in GROWTH_FIELDS if k in res.growth_range},
            "bead_width_um": {str(n): w for n, w in sorted(res.width_by_layers.items())},
            "pillar_diameter_um": {n: round(sum(v) / len(v), 3) for n, v in sorted(pil.items(), key=lambda t: int(t[0]))},
            "height_sources": dict(sorted(res.height_sources.items())),
            "heights_left_out": dict(sorted(res.heights_left_out.items())),
            "lines": res.lines(), "basis": "the coupon fit's rules on this run's values (ours)"}


# --------------------------------------------------------------------------- #
# the folder of runs
# --------------------------------------------------------------------------- #
def run_path(runs_dir: Union[str, Path], run_id: str) -> Path:
    return Path(runs_dir) / f"{run_id}{RUN_SUFFIX}"


def store(run: Mapping, runs_dir: Union[str, Path], *, overwrite: bool = False) -> Path:
    """Write the run to `<runs_dir>/<run id>.run.json`; an existing run of that id is replaced only with `overwrite`."""
    check_run(run)
    d = Path(runs_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = run_path(d, run["run_id"])
    if p.exists() and not overwrite:
        raise RunError(f"{p} exists (a run of that id; give another --id, or --overwrite)")
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)
    return p


def check_run(run: Any) -> None:
    if not isinstance(run, Mapping) or run.get("schema") != RUN_SCHEMA:
        raise RunError(f"not an ajslice run record (schema {RUN_SCHEMA})")
    for k in ("run_id", "kind", "features"):
        if k not in run:
            raise RunError(f"run record without {k!r}")
    if run["kind"] not in KINDS:
        raise RunError(f"run kind {run['kind']!r}: one of {', '.join(KINDS)}")


def load(path: Union[str, Path]) -> dict:
    p = Path(path)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise RunError(f"{p}: not a readable run record ({e})") from e
    check_run(d)
    return d


def list_runs(runs_dir: Union[str, Path]) -> list[dict]:
    """Every run record of the folder, by run id (a file that is not one is skipped)."""
    d = Path(runs_dir)
    out = []
    for p in sorted(d.glob(f"*{RUN_SUFFIX}")) if d.is_dir() else ():
        try:
            out.append(load(p))
        except RunError:
            continue
    return sorted(out, key=lambda r: r["run_id"])


def pick(runs: Sequence[Mapping], ids: Optional[Sequence[str]]) -> list[dict]:
    if not ids:
        return [dict(r) for r in runs]
    by = {r["run_id"]: r for r in runs}
    miss = [i for i in ids if i not in by]
    if miss:
        raise RunError(f"no run {', '.join(miss)} (the runs: {', '.join(by) or 'none'})")
    return [dict(by[i]) for i in ids]


# --------------------------------------------------------------------------- #
# the fit across runs
# --------------------------------------------------------------------------- #
def check_pool(runs: Sequence[Mapping], *, pool_inks: bool = False, pool_speeds: bool = False) -> list[str]:
    """Refuse runs of different inks or stage speeds together (a value not recorded counts as different) unless
    pooled; returns the pooling notes."""
    if len(runs) < 2:
        return []
    notes = []
    inks = {r["run_id"]: str(r.get("ink_id") or "") for r in runs}
    if len(set(inks.values())) > 1 or "" in inks.values():
        what = "; ".join(f"{k}: {v or 'not recorded'}" for k, v in inks.items())
        if not pool_inks:
            raise PoolError(f"the runs are not of one recorded ink ({what}): they are not fitted together unless "
                            "pooled (--pool-inks)")
        notes.append(f"inks pooled: {what}")
    speeds = {r["run_id"]: r.get("stage_speed_mm_s") for r in runs}
    vals = [v for v in speeds.values() if v is not None]
    if None in speeds.values() or (vals and max(vals) - min(vals) > SPEED_TOL_MM_S):
        what = "; ".join(f"{k}: {'not recorded' if v is None else format(v, 'g') + ' mm/s'}" for k, v in speeds.items())
        if not pool_speeds:
            raise PoolError(f"the runs are not at one recorded stage speed ({what}): they are not fitted together "
                            "unless pooled (--pool-speeds)")
        notes.append(f"speeds pooled: {what}")
    return notes


def across(runs: Sequence[Mapping]) -> dict:
    """Per feature type the growth range across `runs` ({type: GrowthRange}), the bead width per layer count
    ({layers: (mean µm, [run ids])}) and the heights' sources ({run:feature: source}).  Each run is fitted by
    itself first (its own points, slope and typical value), so one run's sheet never reads as another's."""
    from .calibration import GROWTH_FIELDS, GrowthRange, _slope
    fits = [(r, _fit_result(r)) for r in runs]
    ranges: dict = {}
    for kind, _fld in GROWTH_FIELDS:
        have = [(r, res.growth_range[kind]) for r, res in fits if kind in res.growth_range]
        if not have:
            continue
        typ = [g.typical for _r, g in have]
        typical = float(statistics.median(typ))
        pts = [(f"{r['run_id']}:{f}", int(n), float(h)) for r, g in have for f, n, h in g.points]
        line = _slope([(n, h) for _f, n, h in pts])
        low = min([g.low for _r, g in have] + [typical])
        high = max([g.high for _r, g in have] + [typical])
        note = (f"across {len(have)} run(s): typical = the {ACROSS_RUNS_TYPICAL} of the runs' own typical values "
                f"({', '.join(format(t, '.4g') for t in typ)})")
        ranges[kind] = GrowthRange(low=low, typical=typical, high=high, n_points=len(pts), slope=line.per_layer_um,
                                   intercept=line.offset_um, points=pts, note=note)
    widths: dict = {}
    for r, res in fits:
        for n, w in res.width_by_layers.items():
            widths.setdefault(int(n), []).append((r["run_id"], float(w)))
    bead = {n: (round(sum(w for _i, w in v) / len(v), 2), [i for i, _w in v]) for n, v in sorted(widths.items())}
    sources = {f"{r['run_id']}:{f}": s for r, res in fits for f, s in sorted(res.height_sources.items())}
    return {"ranges": ranges, "bead_width": bead, "sources": sources}


def fit_lines(runs: Sequence[Mapping], acr: Mapping) -> list[str]:
    what = {"pillar": ("pillars", "drop"), "wall": ("walls", "layer"), "pad": ("pads", "layer")}
    out = [f"runs: {', '.join(r['run_id'] for r in runs)}"]
    out += [acr["ranges"][k].text(*what[k]) for k in ("pillar", "wall", "pad") if k in acr["ranges"]]
    if acr["bead_width"]:
        out.append("bead width by layers (mean over the runs that measured it, µm): "
                   + ", ".join(f"{n} → {w:g} ({len(ids)} run(s))" for n, (w, ids) in acr["bead_width"].items()))
    if not acr["ranges"]:
        out.append("no height measured in these runs: no growth to fit")
    return out


def preset_over_runs(runs: Sequence[Mapping], base_nozzle: Any, *, preset_id: str, layer_from: str = "pillars",
                     date: str = "", pool_inks: bool = False, pool_speeds: bool = False,
                     table_path: Optional[str] = None) -> tuple[dict, dict, list[str]]:
    """(the preset table with the entry `preset_id` fitted over `runs`, the across-runs fit, the pooling notes).
    Refuses (PoolError) runs of different inks or speeds unless pooled; a typed `date` (else the latest run's; else
    'undated') dates the entry — never the clock."""
    from .calibration import (GROWTH_FIELDS, LAYER_FROM, CalibrationResult, Rate, preset_table)
    runs = [dict(r) for r in runs]
    if not runs:
        raise RunError("no run to fit")
    if layer_from not in LAYER_FROM:
        raise RunError(f"layer_from must be one of {', '.join(LAYER_FROM)}")
    if date and not DATE_RE.match(date):
        raise RunError(f"date {date!r}: YYYY-MM-DD")
    notes = check_pool(runs, pool_inks=pool_inks, pool_speeds=pool_speeds)
    acr = across(runs)
    if not acr["ranges"]:
        raise RunError("no height measured in these runs: no growth to fit")
    when = date or max((str(r.get("date") or "") for r in runs), default="") or "undated"
    inks = sorted({str(r.get("ink_id") or "") for r in runs} - {""})
    ink = inks[0] if len(inks) == 1 and not notes else ("pooled: " + ", ".join(inks) if inks else "")
    res = CalibrationResult()
    for kind, attr in (("pillar", "pillar_rate"), ("wall", "wall_rate"), ("pad", "pad_rate")):
        g = acr["ranges"].get(kind)
        if g is not None:                    # the notes preset_table writes for it are replaced below
            setattr(res, attr, Rate(g.typical, 1, g.typical))
    res.growth_range = dict(acr["ranges"])
    res.width_by_layers = {n: w for n, (w, _ids) in acr["bead_width"].items()}
    res.height_sources = dict(acr["sources"])
    try:
        table = preset_table(res, base_nozzle, preset_id=preset_id, ink=ink, when=when, layer_from=layer_from,
                             table_path=table_path)
    except KeyError as e:
        raise RunError(str(e).strip("'\"")) from e
    entry = table["presets"][str(preset_id)]
    base = table["presets"].get(str(base_nozzle)) or {}
    ids = [r["run_id"] for r in runs]
    tag = (f"fitted {when} over {len(runs)} print run(s) ({', '.join(ids)})" + (f", ink {ink}" if ink else "")
           + " — ours")
    n_notes = entry.setdefault("notes", {})
    for kind, fld in GROWTH_FIELDS:
        if kind in acr["ranges"]:
            n_notes[fld] = (f"{tag}: {kind} growth per layer, the {ACROSS_RUNS_TYPICAL} of the runs' own values "
                            f"(range {acr['ranges'][kind].low:.4g}-{acr['ranges'][kind].high:.4g} um)")
    lf = {"pillars": "pillar", "walls": "wall", "pads": "pad"}[layer_from]
    if lf in acr["ranges"]:
        n_notes["layer_height_um"] = f"{tag}: the {lf} growth per layer across the runs ({ACROSS_RUNS_TYPICAL})"
    if "line_width_by_layers" in entry and len(acr["bead_width"]) >= 2:
        n_notes["line_width_by_layers"] = (f"{tag}: the mean bead width of the runs at each layer count ("
                                           + "; ".join(f"{n}: {', '.join(i)}" for n, (_w, i) in
                                                       acr["bead_width"].items()) + ")")
    entry["label"] = (f"{base.get('label', base_nozzle)} — fitted over {len(runs)} run(s), {when}"
                      + (f" ({ink})" if ink else ""))
    cal = entry.setdefault("calibration", {})
    cal["growth_range_note"] = RUNS_RANGE_NOTE
    cal["across_runs"] = {"typical": ACROSS_RUNS_TYPICAL, "pooled": notes,
                          "bead_width_um": {str(n): {"mean": w, "runs": i} for n, (w, i) in acr["bead_width"].items()}}
    cal["runs"] = [{"run_id": r["run_id"], "kind": r.get("kind"), "date": r.get("date") or "",
                    "ink_id": r.get("ink_id") or "", "stage_speed_mm_s": r.get("stage_speed_mm_s"),
                    "layers": r.get("layers"), "design": (r.get("design") or {}).get("file") or "",
                    "design_sha256": (r.get("design") or {}).get("sha256"), "is_synthetic": bool(r.get("is_synthetic"))}
                   for r in runs]
    cal["note"] = ("fitted over print runs (ajslice runs): growth per feature type and the bead width by layers; every "
                   "other value is the base preset's")
    return table, acr, notes


# --------------------------------------------------------------------------- #
# the command line
# --------------------------------------------------------------------------- #
def _speed_text(v) -> str:
    return "—" if v is None else f"{v:g} mm/s"


def cmd_store(a) -> int:
    try:
        known = ink_ids(a.inks_data)
        run = make_run(a.sheet, run_id=a.id or "", date=a.date or "", ink_id=a.ink or "",
                       stage_speed_mm_s=a.stage_speed, file_label=a.file, design=a.design, print_record=a.record,
                       outcome=a.outcome, notes=a.notes or "", synthetic=a.synthetic, known_inks=known)
        p = store(run, a.runs, overwrite=a.overwrite)
    except RunError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"stored run {run['run_id']} ({run['kind']}): {p}")
    print(f"  date {run['date'] or '— (not given)'} | ink {run['ink_id'] or '— (not given)'} | stage speed "
          f"{_speed_text(run['stage_speed_mm_s'])} | layers {run['layers'] or '—'} | design "
          f"{(run['design'] or {}).get('file') or '—'}")
    for k, g in (run["fit"] or {}).get("growth_um", {}).items():
        print(f"  {k}: growth {g['typical']:g} µm per {'drop' if k == 'pillar' else 'layer'} (low {g['low']:g}, high "
              f"{g['high']:g}, {g['n']} point(s))")
    for n, w in (run["fit"] or {}).get("bead_width_um", {}).items():
        print(f"  bead width at {n} layers: {w:g} µm")
    if run["is_synthetic"]:
        print("  SYNTHETIC — placeholder values, never for a submission")
    return 0


def cmd_list(a) -> int:
    runs = list_runs(a.runs)
    if a.json:
        print(json.dumps([{k: r.get(k) for k in ("run_id", "kind", "is_synthetic", "date", "ink_id",
                                                  "stage_speed_mm_s", "layers", "design", "fit")} for r in runs],
                         indent=1, ensure_ascii=False))
        return 0
    for r in runs:
        g = (r.get("fit") or {}).get("growth_um") or {}
        gt = ", ".join(f"{k} {v['typical']:g}" for k, v in g.items()) or "no growth measured"
        print(f"{r['run_id']}  {r['kind']}  {r.get('date') or '—'}  ink {r.get('ink_id') or '—'}  "
              f"{_speed_text(r.get('stage_speed_mm_s'))}  layers {r.get('layers') or '—'}  growth µm/layer: {gt}"
              + ("  [SYNTHETIC]" if r.get("is_synthetic") else ""))
    print(f"{len(runs)} run(s) in {a.runs}")
    return 0


def cmd_fit(a) -> int:
    try:
        ids = [i for s in (a.use or ()) for i in str(s).split(",") if i.strip()]
        runs = pick(list_runs(a.runs), [i.strip() for i in ids])
        out = Path(a.out)
        if out.exists() and not a.overwrite:
            raise RunError(f"{out} exists (add --overwrite)")
        table, acr, notes = preset_over_runs(runs, a.base, preset_id=a.id, layer_from=a.layer_from,
                                             date=a.date or "", pool_inks=a.pool_inks, pool_speeds=a.pool_speeds)
    except RunError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for ln in fit_lines(runs, acr) + [f"note: {n}" for n in notes]:
        print(ln)
    from .model import saved_preset_table                     # 1.9: readable by 1.8.3 too
    out.write_bytes(json.dumps(saved_preset_table(table), indent=1, ensure_ascii=False).encode("utf-8"))
    e = table["presets"][a.id]
    print(f"wrote {out}: preset {a.id!r} — layer height {e.get('layer_height_um')} µm (from {a.layer_from}); "
          f"pillars {e.get('pillar_drop_um', '—')}, walls {e.get('path_layer_um', '—')}, pads "
          f"{e.get('fill_layer_um', '—')} µm per layer; fitted over {len(runs)} run(s)")
    if any(r.get("is_synthetic") for r in runs):
        print("SYNTHETIC runs in this fit — placeholder values, never for a submission")
    return 0


def build_parser(sub) -> None:
    """`runs store | list | fit`: a run record per print, a preset fitted over runs."""
    p = sub.add_parser("runs", help="a run record per print (the reference set's or a coupon's measured sheet): store "
                                    "one, list them, fit a preset over several")
    s = p.add_subparsers(dest="runs_cmd", required=True)
    st = s.add_parser("store", help="store one print run from its filled sheet (reference set or coupon)")
    st.add_argument("sheet", help="the filled <name>_reference.csv or coupon measurement sheet")
    st.add_argument("--runs", required=True, metavar="DIR", help="the folder of run records")
    st.add_argument("--id", help="the run's id (default: <date>_<design>[_<file>])")
    st.add_argument("--date", help="the print's date, YYYY-MM-DD (typed; empty when not given)")
    st.add_argument("--ink", help="the ink's id (one of the ink records: ajslice inks list)")
    st.add_argument("--speed", "--stage-speed", dest="stage_speed", type=float, metavar="MM_S",
                    help="the stage speed used, mm/s")
    st.add_argument("--file", help="which file's reference set was printed, when the sheet holds several (whole, B1, "
                                   "S2 …)")
    st.add_argument("--design", metavar="LSP", help="the printed .lsp (its name and SHA-256 are recorded)")
    st.add_argument("--record", metavar="PRINT_RECORD", help="the export's <name>.print_record.json (pointed at)")
    st.add_argument("--outcome", metavar="OUTCOME", help="the print's <print_id>.outcome.json (pointed at)")
    st.add_argument("--notes", default="", help="free notes")
    st.add_argument("--synthetic", action="store_true", help="placeholder values (the id starts with SYNTH_)")
    st.add_argument("--inks-data", dest="inks_data", metavar="DIR",
                    help="the app's data folder holding the ink records (default: the app's own, or $AJSLICE_DATA)")
    st.add_argument("--overwrite", action="store_true", help="replace a stored run of the same id")
    st.set_defaults(func=cmd_store)
    ls = s.add_parser("list", help="the stored runs")
    ls.add_argument("--runs", required=True, metavar="DIR")
    ls.add_argument("--json", action="store_true")
    ls.set_defaults(func=cmd_list)
    ft = s.add_parser("fit", help="fit a preset over stored runs (one ink and stage speed unless pooled)")
    ft.add_argument("--runs", required=True, metavar="DIR")
    ft.add_argument("--use", action="append", metavar="ID[,ID…]", help="the runs to fit (default: every run)")
    ft.add_argument("--base", default="300", help="the preset the fitted entry starts from (300)")
    ft.add_argument("--id", required=True, help="the fitted preset's id")
    ft.add_argument("--out", required=True, help="write the preset table (all presets + the fitted one) here")
    ft.add_argument("--layer-from", dest="layer_from", default="pillars", help="layer height from pillars (default) | "
                                                                               "walls | pads")
    ft.add_argument("--date", help="date the fitted entry, YYYY-MM-DD (default: the latest run's)")
    ft.add_argument("--pool-inks", dest="pool_inks", action="store_true",
                    help="fit runs of different (or unrecorded) inks together")
    ft.add_argument("--pool-speeds", dest="pool_speeds", action="store_true",
                    help="fit runs at different (or unrecorded) stage speeds together")
    ft.add_argument("--overwrite", action="store_true")
    ft.set_defaults(func=cmd_fit)


__all__ = ["RUN_SCHEMA", "RUN_SUFFIX", "KINDS", "ACROSS_RUNS_TYPICAL", "RunError", "PoolError", "read_rows",
           "sheet_kind", "file_labels", "make_run", "run_fit", "run_rows", "store", "load", "list_runs", "pick",
           "check_pool", "across", "fit_lines", "preset_over_runs", "build_parser"]
