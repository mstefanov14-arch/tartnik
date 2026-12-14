"""
ajslice.gui.project — `.ajslice` project files, recent projects, the recovery autosave (v1.1 Phase 3;
docs/PLAN_v1.1.md D1).

A project is a zip:

    project.json            format, format_version, the model (path + SHA-256, or embedded), the active profile
                            (preset + values + provenance), every setting, the size, the parametric card, the notes, a
                            short history; 1.9: the optimizer's choices when one is not its default ("optimizer":
                            *Same designs on any computer*, the intent, *Also offer a trimmed design*, *Allow
                            elements that cannot print to be lost*) and the parametric result as what Generate was
                            called with and the inputs it was made from ("param_result": made again, in the
                            background, when the project opens — Generate is deterministic — unless the result on
                            screen was made from exactly those); 1.9 (E5): the Echem tab's edits when the user made
                            any ("echem": C-rates, wall porosity, material, battery parameters) and its map's view
                            when not the default ("echem_view": mode, C-rate, cut axis and position)
    model/<file>            the model, only when "Embed the model" is ticked
    design/candidate.json   the chosen optimized design: name, intent, the operators' reports, the scores
    design/record.json      `candidates.candidate_record` (what changed, the scores, provenance) — for people
    design/plan.json        `H.plan_to_json` of the design's own slice — for people and checks
    design/stack.json       the design's layer stack (z, pillars, provenance) + design/sections.npz (each layer's
                            section as WKB) + design/mesh.npz (its mesh — every body its own shell, as the optimizer
                            made it — and heat map) + design/mesh_meta.json

An unsaved optimized design survives a save / reopen WITHOUT re-running the optimizer: the stack comes back as it was
and is re-checked with `pipeline.slice_sections` (the optimizer's own slice of it; the plan is compared with the saved
plan.json).  No pickle: a project from someone else is data (json, npz without pickle, WKB).

`format_version` 1.  A newer version is refused politely; older versions load.

Nothing is written but the file the user saves to (atomically: a temporary file in the same folder, then a rename) —
and the recovery file in the app's own data folder (`RecoveryStore`: every 2 min while there are unsaved changes
[ASSUMED]; never over the user's file).  Recovery after a crash: "Recover the unsaved project from HH:MM?".

`ProjectMixin` is the window side (MainWindow inherits it): Open / Save / Save as / Recent projects (8), the drop, the
missing / changed model, the title "name.ajslice*", Save / Discard / Cancel on close (one prompt together with the
unsaved-design question), undo / redo actions (`gui.undo`), the optimizer worker's state in the status bar,
Help › Save diagnostics… (`gui.diagnostics`).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import io
import json
import logging
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

log = logging.getLogger("ajslice.gui")

FORMAT = "ajslice-project"
FORMAT_VERSION = 1
SUFFIX = ".ajslice"
FILTER = "ajslice project (*.ajslice);;All files (*)"
#: the recovery autosave while there are unsaved changes [ASSUMED] (PLAN_v1.1 D1: "every 2 min while dirty")
AUTOSAVE_MS = 120_000
RECENT_N = 8
HISTORY_N = 50
MEMBERS = ("project.json",)


def missing_preset_text(missing: Any, current: Any) -> str:
    """The toast when a project names a preset this computer does not have (v1.1 follow-up)."""
    return (f"This project used the preset “{missing}”, which is not on this computer. It opened on “{current}” with "
            f"the project's values. To use “{missing}” itself, import it in Presets & inks… (⋯ menu).")


class ProjectError(Exception):
    """A project that cannot be read (said in one line)."""


class NewerFormat(ProjectError):
    """A project written by a newer ajslice (format_version above ours)."""


# --------------------------------------------------------------------------- #
# JSON-safe values (the stack's provenance, the reports, the profile)
# --------------------------------------------------------------------------- #
def to_jsonable(o: Any) -> Any:
    """Plain JSON: numpy → lists / numbers, tuples → lists, shapely → {"__wkb__"}, dicts with non-string keys →
    {"__items__": [[k, v], …]} (so int keys come back as ints)."""
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, (int, float)):
        return o
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return {"__nd__": o.tolist(), "dtype": str(o.dtype)}
    if isinstance(o, dict):
        if all(isinstance(k, str) for k in o):
            return {k: to_jsonable(v) for k, v in o.items()}
        return {"__items__": [[to_jsonable(k), to_jsonable(v)] for k, v in o.items()]}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in o]
    if hasattr(o, "geom_type") and hasattr(o, "wkb"):
        return {"__wkb__": bytes(o.wkb).hex()}
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {k: to_jsonable(v) for k, v in dataclasses.asdict(o).items()}
    if isinstance(o, Path):
        return str(o)
    return {"__repr__": repr(o)}


def from_jsonable(o: Any) -> Any:
    if isinstance(o, list):
        return [from_jsonable(v) for v in o]
    if isinstance(o, dict):
        if "__nd__" in o:
            return np.asarray(o["__nd__"], dtype=o.get("dtype") or None)
        if "__wkb__" in o:
            import shapely
            return shapely.from_wkb(bytes.fromhex(o["__wkb__"]))
        if "__items__" in o:
            return {_key(from_jsonable(k)): from_jsonable(v) for k, v in o["__items__"]}
        if "__repr__" in o and len(o) == 1:
            return o["__repr__"]
        return {k: from_jsonable(v) for k, v in o.items()}
    return o


def _key(k: Any) -> Any:
    return tuple(k) if isinstance(k, list) else k


def profile_to_dict(p: Any) -> Optional[dict]:
    if p is None:
        return None
    from ..model import profile_asdict, saved_profile
    return to_jsonable(saved_profile(profile_asdict(p)))      # 1.9: the arc diameter under both names (1.8.3 reads it)


def saved_settings(state: Optional[dict]) -> Optional[dict]:
    """A Settings state (`undo.settings_state`) as a project saves it: its values as `model.saved_profile` writes them
    (1.9: the arc diameter under both names, so that 1.8.3 opens the project at the same values)."""
    if not state or state.get("values") is None:
        return state
    from ..model import saved_profile
    return dict(state, values=saved_profile(state["values"]))


def profile_from_dict(d: Optional[dict]) -> Any:
    """A ProcessProfile exactly as saved (every field; the preset table is not consulted)."""
    if not d:
        return None
    from ..model import ProcessProfile, read_old_names
    d = read_old_names(from_jsonable(d), "The project's profile")   # a project saved with an earlier name: its field
    names = {f.name for f in dataclasses.fields(ProcessProfile)}
    kw = {k: v for k, v in d.items() if k in names}
    if "user_supplied" in kw:
        kw["user_supplied"] = tuple(kw["user_supplied"] or ())
    return ProcessProfile(**kw)


# --------------------------------------------------------------------------- #
# the design (an optimizer Candidate) ⇄ files
# --------------------------------------------------------------------------- #
def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _unnpz(data: bytes) -> dict:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def encode_design(cand: Any) -> tuple[dict, dict[str, bytes]]:
    """(design/… block of project.json, {member: bytes}) for a contracts.Candidate."""
    import shapely
    st = cand.stack
    secs = list(st.sections)
    wkbs = [b"" if g is None else bytes(shapely.to_wkb(g)) for g in secs]
    offsets = np.cumsum([0] + [len(b) for b in wkbs]).astype(np.int64)
    members: dict[str, bytes] = {
        "design/sections.npz": _npz(offsets=offsets, data=np.frombuffer(b"".join(wkbs) or b"\0", dtype=np.uint8),
                                    none=np.array([g is None for g in secs], dtype=bool)),
        "design/stack.json": json.dumps({"name": st.name, "layer_height_mm": float(st.layer_height_mm),
                                         "z_mm": [float(z) for z in st.z_mm],
                                         "pillars": [to_jsonable(p) for p in (st.pillars or [])],
                                         "meta": to_jsonable(st.meta or {})}, indent=1).encode("utf-8"),
        "design/candidate.json": json.dumps({"name": cand.name, "intent": cand.intent,
                                             "ops": [to_jsonable(r) for r in (cand.ops or [])],
                                             "metrics": to_jsonable(cand.metrics) if cand.metrics is not None
                                             else None}, indent=1).encode("utf-8")}
    mesh = getattr(cand, "mesh", None)
    if mesh is not None:
        arr = dict(vertices=np.asarray(mesh.vertices, dtype=np.float64), faces=np.asarray(mesh.faces, dtype=np.int64))
        if getattr(cand, "heat", None) is not None and len(np.asarray(cand.heat)) == len(arr["vertices"]):
            arr["heat"] = np.asarray(cand.heat, dtype=np.float64)
        members["design/mesh.npz"] = _npz(**arr)
        md = {k: v for k, v in dict(getattr(mesh, "metadata", None) or {}).items()
              if isinstance(v, (str, int, float, bool)) or v is None}      # e.g. "bodies" (per-body shells, A7)
        members["design/mesh_meta.json"] = json.dumps(md, indent=1).encode("utf-8")
    res = getattr(cand, "result", None)
    plan = getattr(res, "plan", None)
    meta = {"name": cand.name, "plan_name": getattr(plan, "name", None),
            "profile": profile_to_dict(getattr(plan, "profile", None)),
            "n_layers": int(getattr(plan, "n_layers", 0) or 0),
            "features": int(plan.predicted_features()) if plan is not None else None}
    try:
        from ..optimize.candidates import candidate_record
        members["design/record.json"] = json.dumps(to_jsonable(candidate_record(cand)), indent=1).encode("utf-8")
    except Exception:
        log.info("project: the candidate record could not be written", exc_info=True)
    if plan is not None:
        try:
            from ..services import helpers as H
            members["design/plan.json"] = H.plan_to_json(plan).encode("utf-8")
        except Exception:
            log.info("project: the design's plan.json could not be written", exc_info=True)
    return meta, members


def decode_design(meta: dict, members: dict) -> Any:
    """The Candidate back from its files (without its slice result: `reslice_design` re-checks it)."""
    import shapely
    from ..optimize.contracts import Candidate, Metrics, OpReport, PillarSpec, SectionStack
    sj = json.loads(members["design/stack.json"].decode("utf-8"))
    z = _unnpz(members["design/sections.npz"])
    off, data, none = z["offsets"], z["data"].tobytes(), z["none"]
    secs = []
    for i in range(len(off) - 1):
        if bool(none[i]):
            secs.append(None)
        else:
            secs.append(shapely.from_wkb(data[int(off[i]):int(off[i + 1])]))
    pillars = []
    for p in sj.get("pillars") or []:
        p = from_jsonable(p)
        pillars.append(PillarSpec(id=str(p["id"]), k0=int(p["k0"]),
                                  centers=[None if c is None else tuple(c) for c in p.get("centers") or []],
                                  radius_mm=float(p["radius_mm"])))
    stack = SectionStack(sections=secs, z_mm=list(sj.get("z_mm") or []), layer_height_mm=float(sj["layer_height_mm"]),
                         name=str(sj.get("name") or ""), pillars=pillars, meta=from_jsonable(sj.get("meta") or {}))
    cj = json.loads(members["design/candidate.json"].decode("utf-8"))
    op_names = {f.name for f in dataclasses.fields(OpReport)}
    ops = [OpReport(**{k: v for k, v in from_jsonable(r).items() if k in op_names}) for r in cj.get("ops") or []]
    m = None
    if cj.get("metrics"):
        md = from_jsonable(cj["metrics"])
        names = {f.name for f in dataclasses.fields(Metrics)}
        md = {k: v for k, v in md.items() if k in names}
        md["elements"] = {k: tuple(v) if isinstance(v, list) else v for k, v in (md.get("elements") or {}).items()}
        m = Metrics(**md)
    mesh = heat = None
    if "design/mesh.npz" in members:
        import trimesh
        mz = _unnpz(members["design/mesh.npz"])
        mesh = trimesh.Trimesh(vertices=mz["vertices"], faces=mz["faces"], process=False)   # every shell as saved
        heat = mz.get("heat")
        if members.get("design/mesh_meta.json"):
            mesh.metadata.update(json.loads(members["design/mesh_meta.json"].decode("utf-8")))
    return Candidate(name=str(cj.get("name") or meta.get("name") or "design"), intent=str(cj.get("intent") or ""),
                     ops=ops, stack=stack, metrics=m, result=None, mesh=mesh, heat=heat)


def reslice_design(cand: Any, meta: dict) -> tuple[Any, list[str]]:
    """(the design's SliceResult — `slice_sections` of its own stack with its own profile, named as saved, with the
    optimizer's provenance line —, notes).  This is the optimizer's own check of the design, never a new run."""
    from ..optimize.candidates import optimized_line
    from ..pipeline import slice_sections
    prof = profile_from_dict(meta.get("profile"))
    if prof is None:
        raise ProjectError("the design has no saved profile")
    name = meta.get("plan_name") or cand.name
    res = slice_sections(cand.stack, prof, name=name)
    res.plan.name = name
    line = optimized_line(cand.stack, cand.intent, cand.ops)
    if line not in res.plan.extra_header:
        res.plan.extra_header.append(line)
    notes = []
    n0, f0 = meta.get("n_layers"), meta.get("features")
    if n0 is not None and int(res.plan.n_layers) != int(n0) or f0 is not None and int(
            res.plan.predicted_features()) != int(f0):
        notes.append(f"the design's slice differs from the saved one ({res.plan.n_layers} layers, "
                     f"{res.plan.predicted_features()} features; saved {n0} / {f0}) [VERIFY]")
    cand.result = res
    return res, notes


# --------------------------------------------------------------------------- #
# the file
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_project(path: Path, data: dict, members: Optional[dict] = None) -> Path:
    """Write the zip atomically (a temporary file next to it, then a rename).  Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", json.dumps(data, indent=1, ensure_ascii=False))
            for name, blob in (members or {}).items():
                z.writestr(name, blob, compress_type=zipfile.ZIP_STORED if name.endswith(".npz")
                           else zipfile.ZIP_DEFLATED)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return path


class Project:
    """A project read from disk: `data` (project.json) and its members (read on demand)."""

    def __init__(self, path: Path, data: dict, names: list[str]) -> None:
        self.path, self.data, self.names = Path(path), data, list(names)
        self._cache: dict[str, bytes] = {}

    def member(self, name: str) -> Optional[bytes]:
        if name not in self.names:
            return None
        if name not in self._cache:
            with zipfile.ZipFile(self.path) as z:
                self._cache[name] = z.read(name)
        return self._cache[name]

    def members(self, prefix: str) -> dict:
        return {n: self.member(n) for n in self.names if n.startswith(prefix)}


def read_project(path: Path) -> Project:
    """Read and check a project: format, version (a newer one is refused politely; older ones load)."""
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if "project.json" not in names:
                raise ProjectError(f"{path.name} is not an ajslice project (no project.json inside)")
            data = json.loads(z.read("project.json").decode("utf-8"))
    except zipfile.BadZipFile as exc:
        raise ProjectError(f"{path.name} is not an ajslice project (not a zip: {exc})") from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProjectError(f"{path.name}: project.json cannot be read ({exc})") from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ProjectError(f"{path.name} is not an ajslice project (format {data.get('format')!r})"
                           if isinstance(data, dict) else f"{path.name} is not an ajslice project")
    try:
        v = int(data.get("format_version", 0))
    except (TypeError, ValueError):
        raise ProjectError(f"{path.name}: format_version {data.get('format_version')!r} is not a number")
    if v > FORMAT_VERSION:
        made = (data.get("app") or {}).get("ajslice") or "a newer version"
        raise NewerFormat(f"{path.name} was saved by Tartnik {made} (project format {v}); this version reads format "
                          f"{FORMAT_VERSION} and older — open it with that version or newer.")
    return Project(path, upgrade(data, v), names)


def upgrade(data: dict, v: int) -> dict:
    """An older format brought to this one (version 1 is the first: nothing to do yet)."""
    data = dict(data)
    data.setdefault("history", [])
    data.setdefault("notes", "")
    data["format_version"] = FORMAT_VERSION
    return data


def load_model_bytes(blob: bytes, name: str, path: str = "") -> Any:
    """A ModelState from a model's bytes (an embedded copy): same reading as `stl_panel.load_model`, in memory."""
    import trimesh
    from ..services import helpers as H
    from .stl_panel import ModelState, design_of
    ext = Path(name).suffix.lower().lstrip(".") or "stl"
    mesh = trimesh.load(io.BytesIO(blob), file_type=ext, force="mesh", process=True)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ProjectError(f"the embedded model {name} is not a triangle mesh")
    mesh.metadata["file_name"] = Path(name).name
    if path:
        mesh.metadata["file_path"] = str(path)
    m = ModelState(path=Path(path or name), disp=Path(name).name, sha=H.sha256_bytes(blob), mesh=mesh,
                   info=H.mesh_preview_info(mesh, Path(name).name),
                   design=design_of(blob) if ext == "stl" else None)     # v1.1 fix round (F2): an ajslice export
    m._g3_bytes = blob                                   # an embedded model: the bytes stay for the next save
    return m


class BatchModel(type(Path())):
    """The model file a batch runs for a project (a Path), with the project's `profile` ({nozzle, values, confirmed})
    and `size` (the size card) and `name` as attributes."""
    profile: Optional[dict] = None
    size: Optional[dict] = None
    project_name: str = ""


def model_for_batch(path: Any, dest_dir: Any) -> BatchModel:
    """For `ajslice batch`: the project's model as a file to run — its own path when it is there and its
    SHA-256 matches, else the embedded copy written into `dest_dir` (the batch's scratch folder; never over a file).
    A missing or changed model without an embedded copy raises ProjectError (the batch reports it; it never runs
    another file than the one the project was saved with).  No question is asked (a batch is not interactive)."""
    proj = read_project(Path(path))
    mb = proj.data.get("model") or None
    if not mb:
        raise ProjectError(f"{Path(path).name} has no model (a project of a parametric structure)")
    want = str(mb.get("sha256") or "")
    cands = [Path(str(mb["path"]))] if mb.get("path") else []
    if mb.get("path_relative"):
        cands.append((proj.path.parent / str(mb["path_relative"])).resolve())
    found = next((p for p in cands if p.is_file()), None)
    chosen: Optional[Path] = None
    if found is not None and (not want or sha256_file(found) == want):
        chosen = found
    elif mb.get("embedded") and proj.member(mb["embedded"]) is not None:
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        name = Path(str(mb.get("name") or "model.stl")).name
        out = dest / name
        i = 2
        while out.exists():
            out = dest / f"{Path(name).stem}_{i}{Path(name).suffix}"
            i += 1
        out.write_bytes(proj.member(mb["embedded"]))
        chosen = out
    elif found is not None:
        raise ProjectError(f"{found.name} changed since the project was saved (its SHA-256 differs) and the project "
                           "has no embedded copy — open the project in the app to choose")
    else:
        raise ProjectError(f"the project's model {mb.get('name')} is not at {mb.get('path')} and the project has no "
                           "embedded copy")
    bm = BatchModel(chosen)
    bm.profile = {k: (proj.data.get("profile") or {}).get(k) for k in ("nozzle", "values", "confirmed")}
    bm.size = proj.data.get("size")
    bm.project_name = str(proj.data.get("name") or proj.path.stem)
    return bm


#: batch.py looks for either name (feature detection)
extract_model = model_for_batch


def home_short(p: Any) -> str:
    """A path inside the user's home as ~/… (diagnostics, history)."""
    s = str(p)
    h = str(Path.home())
    return "~" + s[len(h):] if h and s.startswith(h) else s


def now_iso() -> str:
    return _dt.datetime.now().replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- #
# the recovery file (the app's own data folder only)
# --------------------------------------------------------------------------- #
class RecoveryStore:
    """One recovery file per running session (`session-<time>-<pid>.ajslice`, held by a QLockFile).  A file whose
    lock no live process holds is from a session that crashed: `pending()` lists it for the prompt."""

    def __init__(self, folder: Path) -> None:
        from PySide6.QtCore import QLockFile
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.id = f"session-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        self.path = self.dir / f"{self.id}{SUFFIX}"
        self.lock = QLockFile(str(self.dir / f"{self.id}.lock"))
        self.lock.setStaleLockTime(0)                       # never "stale" by age: only a dead owner frees it
        self.lock.tryLock(0)
        self.written: Optional[float] = None

    def write(self, data: dict, members: dict) -> Path:
        d = dict(data)
        d["recovery"] = dict(d.get("recovery") or {}, session=self.id, pid=os.getpid(), saved=now_iso())
        write_project(self.path, d, members)
        self.written = time.time()
        return self.path

    def pending(self) -> list[dict]:
        """Recovery files of sessions that ended without closing (newest first): {path, saved, project_path, name}."""
        from PySide6.QtCore import QLockFile
        out = []
        files = sorted(self.dir.glob(f"session-*{SUFFIX}"), key=lambda f: f.stat().st_mtime, reverse=True)
        for f in files:
            if f == self.path:
                continue
            lk = QLockFile(str(f.with_suffix(".lock")))
            lk.setStaleLockTime(0)
            if not lk.tryLock(0):
                continue                                    # a live instance owns it
            lk.unlock()
            try:
                p = read_project(f)
            except ProjectError as exc:
                log.info("recovery: %s unreadable: %s", f.name, exc)
                continue
            rec = p.data.get("recovery") or {}
            out.append(dict(path=f, saved=rec.get("saved") or "", project_path=rec.get("project_path") or "",
                            name=p.data.get("name") or "", mtime=f.stat().st_mtime))
        return out

    def discard(self, f: Path) -> None:
        for p in (Path(f), Path(f).with_suffix(".lock")):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                log.warning("recovery: could not remove %s", p)

    def close(self) -> None:
        """A clean exit: this session's recovery file goes (there is nothing to recover)."""
        self.discard(self.path)
        try:
            self.lock.unlock()
        except Exception:
            pass


def recovery_prompt(info: dict) -> tuple[str, str, list]:
    """(title, text, choices) of the recovery question — "Recover the unsaved project from HH:MM?"."""
    when = info.get("saved") or ""
    try:
        t = _dt.datetime.fromisoformat(when)
        hm = t.strftime("%H:%M")
        if t.date() != _dt.date.today():
            hm = t.strftime("%Y-%m-%d %H:%M")
    except ValueError:
        hm = when or "the last session"
    name = Path(info.get("project_path") or "").name or (info.get("name") or "an untitled project")
    text = (f"Recover the unsaved project from {hm}?\n\nTartnik did not close normally last time. The recovery file "
            f"holds {name} as it was at {hm} — the model, the settings, the card and any optimized design not yet "
            "exported. Your own project files were not changed.")
    return "Recover unsaved work", text, [("recover", "Recover"), ("discard", "Discard it"), ("later", "Not now")]


def recovery_dir(prefs: Any) -> Path:
    """$AJSLICE_RECOVERY_DIR, else <AppLocalData>/recovery (%LOCALAPPDATA%\\ajslice\\recovery on Windows); with a
    temporary Prefs (tests, screenshots) the folder next to its settings file — never the user's."""
    env = os.environ.get("AJSLICE_RECOVERY_DIR")
    if env:
        return Path(env).expanduser()
    if prefs is not None and getattr(prefs, "temporary", False):
        fn = ""
        try:
            fn = prefs.s.fileName()
        except Exception:
            pass
        if fn:
            return Path(fn).parent / "recovery"
        import tempfile
        return Path(tempfile.mkdtemp(prefix="ajslice_recovery_"))
    try:
        from PySide6.QtCore import QCoreApplication, QStandardPaths
        if not QCoreApplication.applicationName():
            QCoreApplication.setApplicationName("ajslice")
        d = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
        if d:
            return Path(d) / "recovery"
    except Exception:
        pass
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "ajslice" / "recovery"


# --------------------------------------------------------------------------- #
# the window side (MainWindow inherits this; everything here is called from window.py's G3 hooks)
# --------------------------------------------------------------------------- #
def _notes_sheet_class():
    from PySide6.QtWidgets import QPlainTextEdit
    from .sheets import Sheet
    from .widgets import Button, label

    class ProjectNotesSheet(Sheet):
        """Free notes kept in the project (the ink batch, what this run is for …) — saved with it, not undoable."""

        def __init__(self, host, text: str, on_close: Callable[[str], None]) -> None:
            super().__init__(host, "Project notes", width=640,
                             subtitle="Kept in the .ajslice file with the model, the profile and the design.")
            self._on_close = on_close
            self.edit = QPlainTextEdit()
            self.edit.setPlaceholderText("What this project is for, the ink batch, what to try next …")
            self.edit.setPlainText(text or "")
            self.edit.setMinimumHeight(220)
            self.body.addWidget(self.edit)
            self.body.addWidget(label("Saved with the project (Save project, Ctrl+S). Notes are not part of undo.",
                                      "caption", wrap=True))
            foot = self.use_footer()
            foot.addStretch(1)
            done = Button("Done", "primary")
            done.clicked.connect(self.close_sheet)
            foot.addWidget(done)

        def close_sheet(self) -> None:
            if self.isVisible():
                self._on_close(self.edit.toPlainText())
            super().close_sheet()

    return ProjectNotesSheet


class ProjectMixin:
    """v1.1 Phase 3: projects, recovery, undo / redo, the optimizer worker's state, diagnostics."""

    # ------------------------------------------------------------------ set-up (window.__init__ calls _g3_init last)
    def _g3_init(self) -> None:
        from PySide6.QtCore import QTimer
        from .undo import UndoRecorder
        self.project_path: Optional[Path] = None
        self._g3_file_sha: Optional[str] = None          # the project file as we last read / wrote it
        self._g3_extra_dirty = False                     # a change undo does not track (a model opened, notes …)
        self._g3_recovery_dirty = False
        self._g3_loading = 0
        self._g3_notes = ""
        self._g3_history: list = []
        self._g3_embed = False
        self._g3_recovery: Optional[RecoveryStore] = None
        self._g3_notes_sheet = None
        self._g3_diag_sheet = None
        self._g3_recovered_untitled = False
        self.undo = UndoRecorder(self)
        self.undo.design_apply = self.g3_apply_design
        self.undo.stackChanged.connect(self._g3_stack_changed)
        self.undo.pushed.connect(self._g3_pushed)
        self.undo.applied.connect(lambda how, text: self._g3_history_add(f"{how.capitalize()}: {text}"))
        self._g3_actions()
        self._g3_autosave_timer = QTimer(self)
        env_ms = os.environ.get("AJSLICE_AUTOSAVE_MS")
        self._g3_autosave_timer.setInterval(int(env_ms) if env_ms else AUTOSAVE_MS)
        self._g3_autosave_timer.timeout.connect(self._g3_autosave)
        if env_ms or not getattr(self.prefs, "temporary", False):     # tests / screenshots: only when asked
            self._g3_autosave_timer.start()
        self._g3_opt_timer = QTimer(self)
        self._g3_opt_timer.setInterval(500)
        self._g3_opt_timer.timeout.connect(self._g3_opt_tick)
        self.setAcceptDrops(True)
        self._g3_refresh()

    def _g3_actions(self) -> None:
        from PySide6.QtGui import QAction
        from PySide6.QtWidgets import QMenu
        from .undo import NOT_UNDOABLE, NOT_UNDOABLE_TIP
        a = self._act
        self.a_proj_open = a("Open project…", self.open_project_dialog, ["Ctrl+Alt+O"], icon="folder-open",
                             tip="Open an .ajslice project: the model, the profile, the settings, the card and the "
                                 "optimized design (Ctrl+Alt+O)")
        self.a_proj_save = a("Save project", self.save_project, ["Ctrl+S"], icon="save",
                             tip="Save the project (.ajslice) — the model's path and SHA-256, the profile, every "
                                 "setting, the card and an unsaved optimized design (Ctrl+S)")
        self.a_proj_save_as = a("Save project as…", self.save_project_as, ["Ctrl+Alt+S"],
                                tip="Save the project under a new name (Ctrl+Alt+S)")
        self.a_proj_embed = a("Embed the model in the project", self._g3_toggle_embed, checkable=True,
                              tip="Off: the project keeps the model's path and SHA-256 (the file stays where it is). "
                                  "On: a copy of the model goes into the .ajslice file too.")
        self.a_proj_notes = a("Project notes…", self.open_project_notes, icon="file-text",
                              tip="Free notes saved in the project")
        self.a_undo = a("Undo", self.do_undo, ["Ctrl+Z"], icon="rotate-ccw")
        self.a_redo = a("Redo", self.do_redo, ["Ctrl+Y", "Ctrl+Shift+Z"])
        self.a_back_original = a("Back to the original model", self.back_to_original, icon="history",
                                 tip="The model the optimizer redesigned, as it was before Use this design (undoable)")
        self.a_not_undoable = QAction(NOT_UNDOABLE, self)
        self.a_not_undoable.setEnabled(False)
        self.a_not_undoable.setToolTip(NOT_UNDOABLE_TIP + " Undo covers the settings, the size, the card's values, "
                                       "the lattice, the design choice (Use this design / Back to the original) "
                                       "and the material map.")
        self.a_diagnostics = a("Save diagnostics…", self.open_diagnostics, icon="activity",
                               tip="A zip for a bug report: the log, versions, OpenGL, the settings, the last plan "
                                   "summary — no model geometry unless you tick it")
        m = self.menu
        self.project_menu = QMenu("Project", m)
        self.project_menu.setToolTipsVisible(True)
        for x in (self.a_proj_open, self.a_proj_save, self.a_proj_save_as):
            self.project_menu.addAction(x)
        self.recent_proj_sub = self.project_menu.addMenu("Recent projects")
        self.project_menu.addSeparator()
        self.project_menu.addAction(self.a_proj_embed)
        self.project_menu.addAction(self.a_proj_notes)
        self.edit_menu = QMenu("Edit", m)
        self.edit_menu.setToolTipsVisible(True)
        for x in (self.a_undo, self.a_redo):
            self.edit_menu.addAction(x)
        self.edit_menu.addSeparator()
        self.edit_menu.addAction(self.a_back_original)
        self.edit_menu.addSeparator()
        self.edit_menu.addAction(self.a_not_undoable)
        first = m.actions()[0] if m.actions() else None
        m.insertMenu(first, self.project_menu)
        m.insertMenu(first, self.edit_menu)
        m.insertSeparator(first)
        acts = m.actions()
        anchor = next((a for a in (getattr(self, "a_whats_new", None), self.a_about) if a is not None and a in acts),
                      None)                                  # Help: About · What's new · Save diagnostics…
        i = acts.index(anchor) if anchor is not None else -1
        after = acts[i + 1] if 0 <= i < len(acts) - 1 else None
        if after is not None:
            m.insertAction(after, self.a_diagnostics)
        else:
            m.addAction(self.a_diagnostics)
        self._g3_fill_recent()

    # ------------------------------------------------------------------ questions
    def _g3_ask(self, title: str, text: str, choices, default: str):
        ask = getattr(self.dialogs, "ask", None)
        if not callable(ask):                       # a test / headless stub without the question: nothing blocks
            return default
        return ask(title, text, choices)

    def g3_message_box(self, title: str, text: str, choices):
        """The same question as `Dialogs.ask`, as a box that is NOT run (headless screenshots show it)."""
        from PySide6.QtWidgets import QMessageBox
        from .widgets import set_box_text
        box = QMessageBox(self)
        box.setWindowTitle(title)
        set_box_text(box, text)                        # v1.3: the question in one line, the rest Details
        box.setIcon(QMessageBox.Icon.Question)
        for _k, t in choices:
            box.addButton(t, QMessageBox.ButtonRole.ActionRole)
        return box

    # ------------------------------------------------------------------ dirty / title
    def g3_dirty(self) -> bool:
        return bool(self._g3_extra_dirty or not self.undo.stack.is_clean())

    def _g3_mark_dirty(self, what: str = "") -> None:
        if self._g3_loading:
            return
        self._g3_extra_dirty = True
        self._g3_recovery_dirty = True
        if what:
            self._g3_history_add(what)
        self._g3_refresh()

    def _g3_mark_clean(self) -> None:
        self._g3_extra_dirty = False
        self.undo.stack.mark_clean()
        self._g3_refresh()

    def _g3_history_add(self, what: str) -> None:
        if self._g3_loading:
            return
        self._g3_history.append({"t": now_iso(), "what": str(what)})
        del self._g3_history[:-HISTORY_N]

    def _g3_pushed(self, text: str, merged: bool) -> None:
        self._g3_recovery_dirty = True
        if merged and self._g3_history:
            self._g3_history[-1] = {"t": now_iso(), "what": text}
        else:
            self._g3_history_add(text)

    def _g3_stack_changed(self) -> None:
        self._g3_recovery_dirty = True
        self._g3_refresh()

    def g3_title(self, base: str) -> str:
        """"name.ajslice* — <the design> — Tartnik" when a project is open (* = unsaved changes; v1.3 fix round,
        2026-11-07: the usual mark, was " •"); else `base`."""
        if getattr(self, "project_path", None) is None and not getattr(self, "_g3_recovered_untitled", False):
            return base
        dot = "*" if self.g3_dirty() else ""
        app = "Tartnik"                                # v1.2 (2026-11-05): the display name
        rest = base[len(f"{app} — "):] if base.startswith(f"{app} — ") else ""
        name = self.project_path.name if self.project_path is not None else "Recovered project"
        return f"{name}{dot} — " + (f"{rest} — {app}" if rest else app)

    def _g3_refresh(self) -> None:
        """The Edit menu's texts, the actions' states, the title."""
        if not hasattr(self, "a_undo"):
            return
        st = self.undo.stack
        ut, rt = st.undo_text(), st.redo_text()
        self.a_undo.setText(f"Undo {ut}" if ut else "Undo")
        self.a_undo.setEnabled(bool(ut))
        self.a_undo.setToolTip(f"Undo {ut} (Ctrl+Z)" if ut else "Nothing to undo (Ctrl+Z)")
        self.a_redo.setText(f"Redo {rt}" if rt else "Redo")
        self.a_redo.setEnabled(bool(rt))
        self.a_redo.setToolTip(f"Redo {rt} (Ctrl+Y)" if rt else "Nothing to redo (Ctrl+Y)")
        ps = self._plans.get("stl") if hasattr(self, "_plans") else None
        back = ps is not None and bool(ps.optimized) and bool((ps.optimized or {}).get("g3_before"))
        self.a_back_original.setEnabled(back)
        self.a_back_original.setToolTip("The model the optimizer redesigned, as before Use this design (undoable)"
                                        if back else "Shown after Use this design — the original model comes back")
        self.a_proj_embed.blockSignals(True)
        self.a_proj_embed.setChecked(bool(self._g3_embed))
        self.a_proj_embed.blockSignals(False)
        try:
            self._update_status()                   # the title (window.py composes it through g3_title)
        except Exception:
            log.debug("title refresh", exc_info=True)

    # ------------------------------------------------------------------ undo / redo
    def do_undo(self) -> None:
        if self.undo.undo() is None:
            self.toast("info", "Nothing to undo.")
        self._g3_refresh()

    def do_redo(self) -> None:
        if self.undo.redo() is None:
            self.toast("info", "Nothing to redo.")
        self._g3_refresh()

    # ------------------------------------------------------------------ the design as an undo step
    def g3_design_state(self) -> dict:
        from .undo import size_state
        return {"model": self.model, "ps": self._plans.get("stl"),
                "size": size_state(self.model_card) if self.model is not None else None,
                "collapsed": bool(self.model_card.collapsed()) if self.model is not None else False}

    def g3_design_step(self, text: str, fn: Callable[[], None]) -> None:
        """Run `fn` (Use this design) as ONE undo step: the state before and after it."""
        before = self.g3_design_state()
        with self.undo.suspended():
            fn()
        after = self.g3_design_state()
        if after["ps"] is before["ps"] and after["model"] is before["model"]:
            return                                  # nothing happened (no result to open)
        ps = after["ps"]
        if ps is not None and ps.optimized is not None:
            ps.optimized.setdefault("g3_before", before)   # Back to the original returns here
        self.undo.push_design(text, before, after)
        self._g3_refresh()

    def g3_apply_design(self, st: dict) -> None:
        """Put a design state back (undo / redo of Use this design, Back to the original): the model, its plan, the
        size — from memory, never the optimizer."""
        from .undo import apply_size_state
        model, ps = st.get("model"), st.get("ps")
        cur = self._plans.get("stl")
        self.model = model
        if model is not None:
            self.model_card.set_model(model)
            prof = self.settings.state().prof
            self.model_card.set_facts(model, float(prof.critical_angle_deg) if prof is not None else 40.0, None)
            if getattr(model, "candidate", None) is not None:
                from . import design as D
                h = D.design_height_mm(model.candidate)
                if h:
                    self.model_card.set_design_size(model.sha, h * 1000.0)
        self.est, self.est_key, self._ov_key = None, None, None
        if cur is not None and (ps is None or cur.key != ps.key):
            self._drop_export("stl")
        self._plans["stl"] = ps
        if self._view == "stl":
            if model is not None:
                self._ws_has_plan = False
                self._ws_show_model(model)
            if ps is not None:
                self._display(ps)
            else:
                self._clear_display()
                if model is None:
                    self._show_empty("stl")
        if model is not None:
            apply_size_state(self.model_card, st.get("size"))
            self.model_card.set_collapsed(bool(st.get("collapsed")))
            self.inspector.setup_stack.setCurrentWidget(self.model_card) if self.source == "stl" else None
        elif self.source == "stl":
            self.inspector.setup_stack.setCurrentWidget(self.open_card)
        self._inputs_changed()
        self._refresh_all()

    def back_to_original(self) -> None:
        ps = self._plans.get("stl")
        before = (ps.optimized or {}).get("g3_before") if ps is not None else None
        if not before:
            self.toast("info", "Back to the original works after Use this design.")
            return
        self.g3_design_step("Back to the original", lambda: self.g3_apply_design(before))

    # ------------------------------------------------------------------ the optimizer worker (window usable)
    def _g3_opt_run_changed(self, on: bool) -> None:
        if on:
            self._g3_opt_timer.start()
        else:
            self._g3_opt_timer.stop()
            self._update_status()

    def _g3_opt_tick(self) -> None:
        sh = getattr(self, "_opt_sheet", None)
        if sh is None or not sh.running():
            self._g3_opt_timer.stop()
            return
        if self.job is None or not self.job.running:            # a slice's own line wins
            self.statusbar_w.job.setText(sh.status_line())
            self.statusbar_w.job.setToolTip("The optimizer runs in its own process — Optimize for AJ… "
                                            "(Ctrl+Shift+O) shows it.")

    def _g3_opt_finished(self, sev: str, text: str) -> None:
        sh = getattr(self, "_opt_sheet", None)
        self._update_status()
        if sh is not None and not sh.isVisible() and text:
            self.toasts.show_toast(sev if sev in ("ok", "info", "warn", "fail") else "info", text,
                                   action=("Show", self.open_optimizer))

    def g3_closing(self) -> None:
        """The window closes (after the user agreed): the worker ends, the recovery file goes."""
        sh = getattr(self, "_opt_sheet", None)
        job = getattr(sh, "job", None) if sh is not None else None
        if job is not None and job.running:
            job.cancel()
            try:
                job.wait(3.0)
            except Exception:
                pass
        self._g3_autosave_timer.stop()
        if self._g3_recovery is not None:
            self._g3_recovery.close()

    # ------------------------------------------------------------------ drops
    def dragEnterEvent(self, ev) -> None:                # noqa: N802 (Qt name)
        urls = ev.mimeData().urls() if ev.mimeData() is not None else []
        if any(u.toLocalFile().lower().endswith(SUFFIX) for u in urls):
            ev.acceptProposedAction()
            return
        super().dragEnterEvent(ev)

    def dropEvent(self, ev) -> None:                     # noqa: N802 (Qt name)
        urls = ev.mimeData().urls() if ev.mimeData() is not None else []
        for u in urls:
            p = u.toLocalFile()
            if p.lower().endswith(SUFFIX):
                ev.acceptProposedAction()
                self.open_project(p)
                return
        super().dropEvent(ev)

    def g3_dropped(self, path: str) -> bool:
        """The workspace got a file dropped: a project opens here (True); anything else goes on as before."""
        if str(path).lower().endswith(SUFFIX):
            self.open_project(path)
            return True
        return False

    # ------------------------------------------------------------------ recent projects
    def _g3_recent(self) -> list[str]:
        try:
            v = json.loads(self.prefs.get("files/recent_projects", "[]") or "[]")
            return [str(x) for x in v][:RECENT_N]
        except Exception:
            return []

    def _g3_add_recent(self, path: Path) -> None:
        r = [str(path)] + [p for p in self._g3_recent() if p != str(path)]
        self.prefs.set("files/recent_projects", json.dumps(r[:RECENT_N]))
        self._g3_fill_recent()

    def _g3_fill_recent(self) -> None:
        menu = self.recent_proj_sub
        menu.clear()
        recent = [p for p in self._g3_recent() if Path(p).is_file()]
        for p in recent:
            a = menu.addAction(Path(p).name)
            a.setToolTip(p)
            a.triggered.connect(lambda _=False, p=p: self.open_project(p))
        if recent:
            menu.addSeparator()
            a = menu.addAction("Clear recent projects")
            a.triggered.connect(lambda: (self.prefs.set("files/recent_projects", "[]"), self._g3_fill_recent()))
        else:
            a = menu.addAction("No recent projects")
            a.setEnabled(False)
            a.setToolTip("Projects you open or save appear here (the 8 most recent)")

    # ------------------------------------------------------------------ the project's content
    def _g3_origin(self) -> Any:
        m = self.model
        if m is not None and getattr(m, "unsaved", False):
            return m.origin
        return m

    def _g3_design_ps(self) -> Any:
        ps = self._plans.get("stl")
        if ps is not None and ps.optimized and ps.optimized.get("candidate") is not None and \
                self.model is not None and getattr(self.model, "candidate", None) is ps.optimized.get("candidate"):
            return ps
        return None

    def _g3_has_content(self) -> bool:
        return self.model is not None or any(p is not None for p in self._plans.values())

    def g3_capture(self, *, embed: Optional[bool] = None, recovery: bool = False) -> tuple[dict, dict]:
        """(project.json, members) of the state on screen (main thread; the design's arrays are encoded here too)."""
        import ajslice
        from ..services import helpers as H
        from .undo import settings_state
        rec = self.undo.snapshot()
        embed = self._g3_embed if embed is None else bool(embed)
        members: dict = {}
        origin = self._g3_origin()
        dps = self._g3_design_ps()
        size = rec.get("size")
        if dps is not None:                          # the original's size is the one before Use this design
            before = (dps.optimized or {}).get("g3_before") or {}
            size = before.get("size") if before.get("model") is origin else None
        model = None
        if origin is not None:
            p = Path(str(origin.path))
            model = {"name": origin.disp, "path": str(p) if not getattr(origin, "unsaved", False) else "",
                     "sha256": origin.sha, "embedded": None}
            try:
                model["path_relative"] = os.path.relpath(p, self.project_path.parent) if self.project_path else None
            except ValueError:
                model["path_relative"] = None
            if embed or recovery and not p.is_file():
                blob = getattr(origin, "_g3_bytes", None)
                if blob is None and p.is_file():
                    blob = p.read_bytes()
                if blob is not None:
                    member = f"model/{Path(origin.disp).name}"
                    members[member] = blob
                    model["embedded"] = member
        st = self.settings.state()
        prof = st.prof
        prov = {}
        from ..model import saved_profile
        if prof is not None:
            from .settings import NUM
            for f in NUM:
                try:
                    prov[f] = list(H.field_provenance(prof, f))
                except Exception:
                    pass
        data = {"format": FORMAT, "format_version": FORMAT_VERSION,
                "app": {"ajslice": getattr(ajslice, "__version__", ""), "saved": now_iso()},
                "name": (self.project_path.stem if self.project_path is not None else
                         (Path(str(origin.disp)).stem if origin is not None else "untitled")),
                "source": self._view if self._view in ("stl", "param") else "stl",
                "model": model,
                "profile": {"nozzle": st.nozzle, "label": H.nozzle_label(st.nozzle) if st.nozzle is not None else "",
                            "values": (saved_settings(rec["settings"]) or {}).get("values"),
                            "confirmed": rec["settings"].get("confirmed"),
                            "provenance": saved_profile(prov), "preset_table": _preset_table_info()},
                "settings": saved_settings(rec["settings"] or settings_state(self.settings)),
                "size": size, "card": rec["card"], "design": None,
                "notes": self._g3_notes, "history": list(self._g3_history[-HISTORY_N:]), "embed_model": embed}
        mat = self.material_capture() if hasattr(self, "material_capture") else None
        if mat is not None:                          # 1.9 (C4): the material map, only when the user set something
            data["materials"] = mat
        from .undo import optimizer_state
        opt = optimizer_state(self)
        if opt != {"work_budget": False}:            # 1.9: the optimizer's choices, when one is not its default
            data["optimizer"] = opt
        ech = self.echem_capture() if hasattr(self, "echem_capture") else None
        if ech is not None:                          # 1.9 (E5): the Echem tab's edits, only when the user made any
            data["echem"] = ech
        ev = self.echem_view_capture() if hasattr(self, "echem_view_capture") else None
        if ev is not None:                           # 1.9: the Echem map's view, when it is not the default
            data["echem_view"] = ev
        pr = self.param_result_state() if hasattr(self, "param_result_state") else None
        if pr is not None:                           # 1.9: the parametric result (made again when the project opens)
            data["param_result"] = to_jsonable(pr)
        if dps is not None:
            cand = dps.optimized["candidate"]
            meta, mem = encode_design(cand)
            o = dps.optimized
            meta.update(label=o.get("label") or "", unsaved=bool(o.get("unsaved")), saved_to=o.get("saved_to"),
                        dirty=bool(o.get("dirty")), size=rec.get("size"))
            data["design"] = meta
            members.update(mem)
        if recovery:
            data["recovery"] = {"project_path": str(self.project_path) if self.project_path else ""}
        return data, members

    # ------------------------------------------------------------------ save
    def save_project(self) -> bool:
        if self.project_path is None:
            return self.save_project_as()
        p = self.project_path
        if p.is_file() and self._g3_file_sha is not None:
            try:
                changed = sha256_file(p) != self._g3_file_sha
            except OSError:
                changed = False
            if changed:                              # someone else wrote it: never over it without the user's say
                ans = self._g3_ask("The project changed on disk",
                                   f"{p.name} was changed on disk since it was opened or saved here (another window or "
                                   "program). Replace it with what is on screen?",
                                   [("replace", "Replace it"), ("saveas", "Save as…"), ("cancel", "Cancel")],
                                   "cancel")
                if ans == "saveas":
                    return self.save_project_as()
                if ans != "replace":
                    return False
        return self._g3_write(p)

    def save_project_as(self) -> bool:
        start = Path(self._start_dir("project")) / ((self.project_path.name if self.project_path else None) or
                                                    f"{self._g3_default_name()}{SUFFIX}")
        got = self.dialogs.save_path("Save project", str(start), FILTER)
        if not got:
            return False
        p = Path(got)
        if p.suffix.lower() != SUFFIX:
            p = p.with_name(p.name + SUFFIX)
        src = self._g3_origin()
        if src is not None and not getattr(src, "unsaved", False) and Path(str(src.path)).resolve() == p.resolve():
            self.toast("fail", "That is the model file itself — choose another name for the project.")
            return False
        return self._g3_write(p)

    def _g3_default_name(self) -> str:
        o = self._g3_origin()
        return Path(str(o.disp)).stem if o is not None else "untitled"

    def _g3_write(self, p: Path) -> bool:
        old = self.project_path
        self.project_path = p
        try:
            self._g3_history_add(f"Saved {p.name}")
            data, members = self.g3_capture()
            write_project(p, data, members)
            self._g3_file_sha = sha256_file(p)
        except Exception as exc:
            log.exception("save project")
            self.project_path = old
            self.toast("fail", f"Could not save {p.name}: {exc}")
            return False
        self.prefs.set_last_dir("project", p.parent)
        self._g3_recovered_untitled = False
        self._g3_add_recent(p)
        self._g3_mark_clean()
        self._g3_recovery_dirty = False
        self.toast("ok", f"Saved {p.name}", folder=p)
        return True

    def _g3_toggle_embed(self, on: bool) -> None:
        self._g3_embed = bool(on)
        self._g3_mark_dirty("Embed the model " + ("on" if on else "off"))

    def open_project_notes(self) -> None:
        if self._g3_notes_sheet is None:
            self._g3_notes_sheet = _notes_sheet_class()(self.centralWidget(), self._g3_notes, self._g3_notes_closed)
        else:
            self._g3_notes_sheet.edit.setPlainText(self._g3_notes)
        self._g3_notes_sheet.open_sheet()
        self._g3_notes_sheet.edit.setFocus()

    def _g3_notes_closed(self, text: str) -> None:
        if text != self._g3_notes:
            self._g3_notes = text
            self._g3_mark_dirty("Notes edited")

    # ------------------------------------------------------------------ close / replace
    def g3_confirm_close(self, doing: str = "Closing Tartnik") -> bool:
        """ONE question before the session's work goes: an open project with unsaved changes → Save / Discard /
        Cancel (with Export… too when it holds an unsaved optimized design); else v1.1's Export / Discard / Cancel for
        an unsaved design.  True = go on."""
        titled = self.project_path is not None or getattr(self, "_g3_recovered_untitled", False)
        if not titled or not self.g3_dirty():
            return self.confirm_unsaved(doing)
        ps = self.unsaved_design()
        name = self.project_path.name if self.project_path is not None else "The recovered project"
        text = f"{name} has unsaved changes."
        choices = [("save", "Save project")]
        if ps is not None:
            lab = ps.plan.name                  # v1.1 fix round (F2): the title's name, as the Export question
            text += (f" It holds “{lab}”, an optimized design that is not exported — Save project keeps it in the "
                     "project; Export… writes its files.")
            choices.append(("export", "Export…"))
        text += f" {doing} discards them."
        choices += [("discard", "Discard"), ("cancel", "Cancel")]
        ans = self._g3_ask("Unsaved changes", text, choices, "discard")
        if ans == "save":
            return self.save_project()
        if ans == "export":
            if self._view != "stl":
                self.set_source("stl")
            self.open_export()
            return False
        if ans == "discard":
            if ps is not None:
                ps.optimized["unsaved"] = False
                ps.optimized["discarded"] = True
            return True
        return False

    # ------------------------------------------------------------------ open
    def open_project_dialog(self) -> None:
        p = self.dialogs.open_path("Open a project", self._start_dir("project"), FILTER)
        if p:
            self.open_project(p)

    def open_project(self, path: Any, *, recovered: Optional[dict] = None) -> None:
        """Open a project: the question about the work on screen first, then the file in the background."""
        path = Path(str(path))
        if recovered is None and not self.g3_confirm_close("Opening a project"):
            return
        if self.job is not None and self.job.running:
            self.job.cancel()
        self.toast("info", f"Opening {path.name}…", timeout_ms=2500)
        self.bg.submit("project", read_project, path,
                       on_done=lambda proj, rec=recovered: self._g3_read_done(proj, rec),
                       on_error=lambda e, p=path: self._g3_open_failed(p, e))

    def _g3_open_failed(self, path: Path, exc: BaseException) -> None:
        self._g3_end_load()
        if isinstance(exc, NewerFormat):
            self.toast("warn", str(exc))
        elif isinstance(exc, (ProjectError, FileNotFoundError, OSError)):
            self.toast("fail", f"Could not open {Path(path).name}: {exc}")
        else:
            log.error("open project failed", exc_info=exc)
            self.toast("fail", f"Could not open {Path(path).name}: {exc.__class__.__name__}: {exc}")

    def _g3_begin_load(self) -> None:
        if not self._g3_loading:
            self.undo._suspend += 1
        self._g3_loading += 1

    def _g3_end_load(self) -> None:
        if self._g3_loading:
            self._g3_loading = 0
            self.undo._suspend = max(0, self.undo._suspend - 1)
            self.undo.rebase()

    def _g3_read_done(self, proj: Project, recovered: Optional[dict]) -> None:
        data = proj.data
        mb = data.get("model") or None
        choice = self._g3_resolve_model(proj, mb) if mb else ("none", None)
        if choice[0] == "cancel":
            self.toast("info", f"{proj.path.name} was not opened.")
            return
        self._g3_begin_load()
        try:
            from .undo import apply_card_state, apply_settings_state
            # the session's own state goes: the plans, the model, the undo stack — 1.9: except a parametric result
            # made from exactly the project's inputs, which stays (it is not made again)
            if self.job is not None and self.job.running:
                self.job.cancel()
            keep_param = self._g3_same_param_result(data.get("param_result"))
            self.model = None
            self._clear_plan("stl")
            if not keep_param:
                self._clear_plan("param")
            self._g3_missing_preset = apply_settings_state(self.settings, data.get("settings") or {})
            apply_card_state(self.struct_card, data.get("card") or {})
            self._g3_notes = str(data.get("notes") or "")
            self._g3_history = list(data.get("history") or [])[-HISTORY_N:]
            self._g3_embed = bool(data.get("embed_model"))
            if hasattr(self, "material_restore"):    # 1.9 (C4): the project's material map (none: an empty one)
                self.material_restore(data.get("materials"))
            from .undo import apply_optimizer_state
            apply_optimizer_state(self, data.get("optimizer"))      # 1.9: none = off, as before
            if hasattr(self, "echem_restore"):       # 1.9 (E5): the Echem tab's edits (none: its defaults)
                self.echem_restore(data.get("echem"))
            if hasattr(self, "echem_view_restore"):  # 1.9: the Echem map's view (none: its defaults)
                self.echem_view_restore(data.get("echem_view"))
            if data.get("param_result") and not keep_param and hasattr(self, "restore_param_result"):
                self.restore_param_result(from_jsonable(data["param_result"]))    # 1.9: made again, in the background
            self.undo.stack.clear()
            self._g3_proj = proj
            self._g3_recovered = recovered
        except Exception as exc:
            log.exception("apply project")
            self._g3_end_load()
            self.toast("fail", f"Could not open {proj.path.name}: {exc}")
            return
        kind, src = choice
        if kind == "none":
            self._g3_open_finish()
            return
        if kind == "embedded":
            self.bg.submit("mesh", load_model_bytes, src[0], src[1], src[2],
                           on_done=self._g3_model_loaded, on_error=lambda e: self._g3_model_failed(e))
        else:
            from .stl_panel import load_model
            self.bg.submit("mesh", load_model, str(src), on_done=self._g3_model_loaded,
                           on_error=lambda e: self._g3_model_failed(e))
        self.set_source("stl")
        self.model_card.set_loading(f"Reading the project's model {Path(str(mb.get('name') or '')).name}…")
        self.inspector.setup_stack.setCurrentWidget(self.model_card)

    def _g3_same_param_result(self, saved: Any) -> bool:
        """1.9: True when the parametric result on screen was made from exactly what the project's result was made
        from (`param_result_state`: Generate's arguments and the inputs, the profile among them) and no Generate runs —
        Generate is deterministic, so opening the project keeps it instead of making it again."""
        if not saved or not hasattr(self, "param_result_state") or self.bg.busy("generate"):
            return False
        cur = self.param_result_state()
        if cur is None:
            return False
        try:
            return json.loads(json.dumps(to_jsonable(cur))) == saved
        except (TypeError, ValueError):
            return False

    def _g3_resolve_model(self, proj: Project, mb: dict) -> tuple[str, Any]:
        """("path", Path) | ("embedded", (bytes, name, path)) | ("none", None) | ("cancel", None): the file when it is
        there and unchanged; a changed one says so (use the new file / the copy in the project / cancel); a missing
        one asks to locate it."""
        name = str(mb.get("name") or "model.stl")
        want = str(mb.get("sha256") or "")
        member = mb.get("embedded")
        blob = proj.member(member) if member else None
        cands = []
        if mb.get("path"):
            cands.append(Path(str(mb["path"])))
        if mb.get("path_relative"):
            cands.append((proj.path.parent / str(mb["path_relative"])).resolve())
        found = next((p for p in cands if p.is_file()), None)
        emb = ("embedded", (blob, name, str(mb.get("path") or ""))) if blob is not None else None
        while True:
            if found is not None:
                try:
                    sha = sha256_file(found)
                except OSError:
                    sha = ""
                if not want or sha == want:
                    return "path", found
                choices = [("new", "Use the new file")] + ([("embedded", "Use the copy in the project")] if emb
                                                            else []) + [("cancel", "Cancel")]
                ans = self._g3_ask("The model changed",
                                   f"{found.name} is not the file this project was saved with: its SHA-256 differs "
                                   f"({sha[:12]}… now, {want[:12]}… in the project). The project's size, settings and "
                                   "design were made for the saved file.", choices, "cancel")
                if ans == "new":
                    return "path", found
                if ans == "embedded" and emb:
                    return emb
                return "cancel", None
            if emb is not None:
                return emb                              # the copy in the project (the file is not where it was)
            ans = self._g3_ask("The model is missing",
                               f"The project's model {name} is not at {mb.get('path') or '(no path)'}. Locate it?",
                               [("locate", "Locate…"), ("without", "Open without the model"), ("cancel", "Cancel")],
                               "cancel")
            if ans == "without":
                return "none", None
            if ans != "locate":
                return "cancel", None
            got = self.dialogs.open_path(f"Locate {name}", self._start_dir("mesh"), "Meshes (*.stl *.obj *.ply "
                                         "*.off);;All files (*)")
            if not got:
                return "cancel", None
            found = Path(got)

    def _g3_model_failed(self, exc: BaseException) -> None:
        self.model_card.set_loading("")
        self.toast("fail", f"The project's model could not be read: {exc}")
        self._g3_open_finish()

    def _g3_model_loaded(self, model: Any) -> None:
        from .undo import apply_size_state
        proj = getattr(self, "_g3_proj", None)
        self._model_loaded(model)                    # the window's own model install (suspended: not an undo step)
        if proj is not None:
            apply_size_state(self.model_card, proj.data.get("size"))
        d = proj.data.get("design") if proj is not None else None
        if d:
            self.bg.submit("design", self._g3_rebuild_design, proj, d,
                           on_done=lambda out, d=d: self._g3_design_rebuilt(out, d),
                           on_error=lambda e: (self.toast("fail", f"The project's optimized design could not be read: "
                                                                  f"{e}"), self._g3_open_finish()))
        else:
            self._g3_open_finish()

    @staticmethod
    def _g3_rebuild_design(proj: Project, d: dict) -> tuple:
        cand = decode_design(d, proj.members("design/"))
        _res, notes = reslice_design(cand, d)
        return cand, notes

    def _g3_design_rebuilt(self, out: tuple, d: dict) -> None:
        from .undo import apply_size_state
        cand, notes = out
        origin = self.model
        before = self.g3_design_state()
        self.install_candidate(cand, origin=origin)
        ps = self._plans.get("stl")
        if ps is not None and ps.optimized is not None:
            ps.optimized.update(unsaved=bool(d.get("unsaved", True)), saved_to=d.get("saved_to"),
                                g3_before=before)
            if d.get("label"):
                ps.optimized["label"] = d["label"]
            if d.get("saved_to") and self.model is not None:
                self.model_card.mark_saved(str(d["saved_to"]))
        apply_size_state(self.model_card, d.get("size"))
        if notes:
            self.toast("warn", "; ".join(notes))
        self._g3_open_finish(design_dirty=bool(d.get("dirty")))

    def _g3_open_finish(self, design_dirty: bool = False) -> None:
        from PySide6.QtCore import QTimer
        proj = getattr(self, "_g3_proj", None)
        rec = getattr(self, "_g3_recovered", None)
        self._g3_proj = None
        if proj is None:
            self._g3_end_load()
            return
        src = proj.data.get("source")
        if src in ("stl", "param") and src != self.source:
            self.set_source(src)
        if self.model is None:
            self.model_card.set_loading("")
            if self._view == "stl":
                self._show_empty("stl")
            if self.source == "stl":
                self.inspector.setup_stack.setCurrentWidget(self.open_card)
        self._refresh_all()

        def done() -> None:                         # after the queued edits of the install have settled
            ps = self._plans.get("stl")
            if ps is not None and ps.optimized is not None:
                ps.optimized["dirty"] = design_dirty
                self._update_stale()
            self._g3_end_load()
            self.undo.stack.clear()
            if rec is not None:
                pp = rec.get("project_path")
                self.project_path = Path(pp) if pp else None
                self._g3_recovered_untitled = not pp       # untitled work recovered: it still asks before it goes
                self._g3_file_sha = sha256_file(self.project_path) if self.project_path and \
                    self.project_path.is_file() else None
                self._g3_extra_dirty = True          # recovered work is unsaved work
                self._g3_recovery_dirty = True
                self._g3_history_add("Recovered after a crash")
                self._g3_autosave(force=True)        # this session's own recovery file holds it now …
                self._g3_store().discard(Path(rec["path"]))      # … so the crashed session's one goes
                self.toast("ok", "Recovered the unsaved project — Save project (Ctrl+S) keeps it.")
            else:
                self.project_path = proj.path
                self._g3_file_sha = sha256_file(proj.path)
                self._g3_extra_dirty = False
                self.undo.stack.mark_clean()
                self._g3_add_recent(proj.path)
                self.prefs.set_last_dir("project", proj.path.parent)
                self.toast("ok", f"Opened {proj.path.name}")
            missing = getattr(self, "_g3_missing_preset", None)
            self._g3_missing_preset = None
            if missing:
                self.toast("warn", missing_preset_text(missing, self.settings.nozzle()), timeout_ms=12000)
            from ..model import take_name_notes              # a file that gave the arc diameter twice, once
            names = take_name_notes()
            if names:
                self.toast("warn", "; ".join(names), timeout_ms=12000)
            self._g3_refresh()
        QTimer.singleShot(400, done)

    # ------------------------------------------------------------------ model opened / reset (window hooks)
    def g3_model_changed(self, what: str) -> None:
        """A new model (Open, a drop, Recent) or New / Reset: a new document for undo; the project is changed."""
        if self._g3_loading:
            return
        self.undo.stack.clear()
        self.undo.rebase()
        self._g3_mark_dirty(what)

    # ------------------------------------------------------------------ the recovery autosave
    def _g3_store(self) -> RecoveryStore:
        if self._g3_recovery is None:
            self._g3_recovery = RecoveryStore(recovery_dir(self.prefs))
        return self._g3_recovery

    def _g3_autosave(self, force: bool = False) -> Optional[Path]:
        """Every AUTOSAVE_MS while there are unsaved changes: the recovery file (app data) — never the user's."""
        if self._g3_loading or not (force or self._g3_recovery_dirty) or not self._g3_has_content():
            return None
        try:
            data, members = self.g3_capture(recovery=True)
            p = self._g3_store().write(data, members)
        except Exception:
            log.exception("recovery autosave")
            return None
        self._g3_recovery_dirty = False
        log.info("recovery autosave: %s", p)
        return p

    def check_recovery(self) -> Optional[str]:
        """At start: a recovery file of a session that did not close → "Recover the unsaved project from HH:MM?"."""
        try:
            pend = self._g3_store().pending()
        except Exception:
            log.exception("recovery check")
            return None
        if not pend:
            return None
        info = pend[0]
        title, text, choices = recovery_prompt(info)
        ans = self._g3_ask(title, text, choices, "later")
        if ans == "recover":
            self.open_project(info["path"], recovered=info)
        elif ans == "discard":
            self._g3_store().discard(info["path"])
        return ans

    # ------------------------------------------------------------------ diagnostics (D7)
    def open_diagnostics(self) -> None:
        from .diagnostics import DiagnosticsSheet
        if self._g3_diag_sheet is None:
            self._g3_diag_sheet = DiagnosticsSheet(self.centralWidget(), win=self)
        self._g3_diag_sheet.refresh()
        self._g3_diag_sheet.open_sheet()


def _preset_table_info() -> dict:
    """The preset table in use: its path (~ for the home folder), SHA-256 and own version field when it has one."""
    try:
        from .adapters import preset_table_path
        p = Path(preset_table_path())
        d = {"path": home_short(p), "sha256": sha256_file(p) if p.is_file() else None}
        try:
            v = json.loads(p.read_text(encoding="utf-8")).get("version")
            if v is not None:
                d["version"] = v
        except Exception:
            pass
        return d
    except Exception:
        return {}
