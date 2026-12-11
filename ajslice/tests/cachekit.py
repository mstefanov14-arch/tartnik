"""An opt-in result cache on disk for test fixtures: `cached_slice(...)` and `cached_optimize(...)`.

A fixture that wants a shared result calls these instead of the pipeline; nothing else changes (the pipeline is never
patched, and a test that calls the pipeline itself always computes).  A result is stored once, keyed by

* the source: the bytes and name of an STL path, the vertices / faces / file name of a trimesh, or the pickled
  `SectionStack`;
* the profile (every field of the `ProcessProfile`) and the options (keyword arguments, as given);
* a hash of the source files the result depends on: for a slice `SLICE_FILES` (``ajslice/slicer/``, ``pipeline.py``,
  ``rules/``, ``model.py``, the presets ``config/nozzles.json``) plus every ``ajslice`` module those files import
  (one level); for an optimizer run also ``ajslice/optimize/`` and what it imports — so a change to a file the
  result depends on gives a new key, and every other cached result stays valid;
* the versions of numpy, scipy, shapely, trimesh and manifold3d, and the preset table named by $AJSLICE_NOZZLES.

Where: $AJSLICE_TEST_CACHE (a folder outside the repository; refused inside it), default
``<system temp>/ajslice-test-cache``.  ``AJSLICE_TEST_CACHE=off`` computes everything fresh and stores nothing.
A hit returns a new object read from disk (callers may change it); a miss stores the result before returning it.
`STATS` counts hits, misses and fresh runs in this process.
"""
from __future__ import annotations

import ast
import collections
import dataclasses
import enum
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]            # the ajslice package
REPO = PKG.parent

SLICE_FILES = ("slicer/", "pipeline.py", "rules/", "model.py", "config/nozzles.json")
OPTIMIZE_FILES = SLICE_FILES + ("optimize/",)
_KINDS = {"slice": SLICE_FILES, "optimize": OPTIMIZE_FILES}
_NOT_CACHEABLE = ("progress", "cancel", "_reporter")
_LIBS = ("numpy", "scipy", "shapely", "trimesh", "manifold3d")

STATS: collections.Counter = collections.Counter()
_file_hash_memo: dict = {}


# ---------------------------------------------------------------- where
def cache_dir():
    """The cache folder, or None when $AJSLICE_TEST_CACHE is "off"."""
    v = os.environ.get("AJSLICE_TEST_CACHE", "").strip()
    if v.lower() == "off":
        return None
    d = Path(v).expanduser() if v else Path(tempfile.gettempdir()) / "ajslice-test-cache"
    d = d.resolve()
    if d == REPO or REPO in d.parents:
        raise ValueError(f"AJSLICE_TEST_CACHE={d} is inside the repository {REPO}; the test cache lives outside it")
    return d


# ---------------------------------------------------------------- what the result depends on
def _module_file(root: Path, parts: list):
    if not parts or parts[0] != "ajslice":
        return None
    p = root.joinpath(*parts[1:])
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    return None


def _imports(root: Path, f: Path) -> set:
    """The ajslice module files `f` imports anywhere in it (relative or absolute; one level, not followed)."""
    st = f.stat()
    memo = ("imports", str(root), str(f), st.st_mtime_ns, st.st_size)
    if memo not in _file_hash_memo:
        _file_hash_memo[memo] = _imports_of(root, f)
    return _file_hash_memo[memo]


def _imports_of(root: Path, f: Path) -> set:
    rel = f.relative_to(root).with_suffix("").parts
    pkg = ["ajslice", *rel[:-1]] if rel[-1] != "__init__" else ["ajslice", *rel[:-1]]
    out = set()
    for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
        targets = []
        if isinstance(n, ast.ImportFrom):
            if n.level:
                base = pkg[: len(pkg) - (n.level - 1)] if n.level > 1 else list(pkg)
            elif n.module and n.module.split(".")[0] == "ajslice":
                base = []
            else:
                continue
            mod = base + (n.module.split(".") if n.module else [])
            targets.append(mod)
            targets += [mod + [a.name] for a in n.names]
        elif isinstance(n, ast.Import):
            targets += [a.name.split(".") for a in n.names if a.name.split(".")[0] == "ajslice"]
        for t in targets:
            m = _module_file(root, t)
            if m is not None:
                out.add(m)
    return out


def source_files(kind: str, root=None) -> list:
    """The files a `kind` ("slice" | "optimize") result depends on, relative to the package root, sorted."""
    root = Path(root).resolve() if root is not None else PKG
    base = set()
    for spec in _KINDS[kind]:
        p = root / spec
        if spec.endswith("/"):
            base |= {q for q in p.rglob("*") if q.is_file() and q.suffix in (".py", ".json")
                     and "__pycache__" not in q.parts}
        elif p.is_file():
            base.add(p)
    files = set(base)
    for f in base:
        if f.suffix == ".py":
            files |= _imports(root, f)
    return sorted(f.relative_to(root).as_posix() for f in files)


def code_hash(kind: str, root=None) -> str:
    root = Path(root).resolve() if root is not None else PKG
    h = hashlib.sha256()
    for rel in source_files(kind, root):
        p = root / rel
        st = p.stat()
        memo = (str(p), st.st_mtime_ns, st.st_size)
        d = _file_hash_memo.get(memo)
        if d is None:
            d = _file_hash_memo[memo] = hashlib.sha256(p.read_bytes()).hexdigest()
        h.update(rel.encode() + b"\0" + d.encode() + b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------- the key
def _canon(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, os.PathLike):
        return {"path": os.fspath(v)}
    if isinstance(v, enum.Enum):
        return {"enum": f"{type(v).__name__}.{v.name}"}
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {"dataclass": type(v).__name__, "fields": _canon(dataclasses.asdict(v))}
    try:
        import numpy as np
        if isinstance(v, np.generic):
            return _canon(v.item())
        if isinstance(v, np.ndarray):
            a = np.ascontiguousarray(v)
            return {"ndarray": hashlib.sha256(a.tobytes()).hexdigest(), "dtype": str(a.dtype), "shape": a.shape}
    except ImportError:
        pass
    raise TypeError(f"cachekit: an option of type {type(v).__name__} cannot be part of a cache key")


def _source_id(source) -> dict:
    if isinstance(source, (str, os.PathLike)):
        p = Path(source)
        return {"stl": hashlib.sha256(p.read_bytes()).hexdigest(), "name": p.name}
    if hasattr(source, "vertices") and hasattr(source, "faces"):
        import numpy as np
        v = np.ascontiguousarray(np.asarray(source.vertices, dtype=np.float64))
        f = np.ascontiguousarray(np.asarray(source.faces, dtype=np.int64))
        name = (getattr(source, "metadata", None) or {}).get("file_name")
        return {"mesh": hashlib.sha256(v.tobytes() + b"|" + f.tobytes()).hexdigest(), "name": name}
    if hasattr(source, "sections") and hasattr(source, "n_layers"):
        return {"stack": hashlib.sha256(pickle.dumps(source, protocol=4)).hexdigest()}
    raise TypeError(f"cachekit: cannot key a source of type {type(source).__name__}")


def _versions() -> dict:
    out = {}
    for m in _LIBS:
        try:
            out[m] = __import__(m).__version__
        except Exception:                                  # not installed, or no version: part of the key as such
            out[m] = None
    env = os.environ.get("AJSLICE_NOZZLES")
    if env:
        p = Path(env)
        out["AJSLICE_NOZZLES"] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else env
    return out


def key(kind: str, entry: str, source, profile, options: dict, root=None) -> tuple:
    """(sha256 hex, the key document) of one call."""
    bad = [k for k in _NOT_CACHEABLE if k in options]
    if bad:
        raise TypeError(f"cachekit: {', '.join(bad)} cannot be cached; call the pipeline directly")
    doc = {"kind": kind, "entry": entry, "source": _source_id(source), "profile": _canon(profile),
           "options": _canon(options), "code": code_hash(kind, root), "libs": _versions()}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest(), doc


# ---------------------------------------------------------------- the two calls
def _through(kind: str, entry: str, fn, source, profile, options: dict):
    d = cache_dir()
    if d is None:
        STATS[kind + ":fresh"] += 1
        return fn(source, profile, **options)
    k, doc = key(kind, entry, source, profile, options)
    p = d / kind / k[:2] / (k + ".pkl")
    if p.is_file():
        try:
            with open(p, "rb") as fh:
                out = pickle.load(fh)
            STATS[kind + ":hit"] += 1
            return out
        except Exception:                              # a broken entry is recomputed and replaced
            pass
    out = fn(source, profile, **options)
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, p)
    p.with_suffix(".json").write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
    STATS[kind + ":miss"] += 1
    return out


def cached_slice(source, profile, **options):
    """The slice of `source` with `profile`: `slice_stl` for a path, `slice_mesh_obj` for a trimesh, `slice_sections`
    for a `SectionStack`, with `options` as their keyword arguments — from the cache when the same call was stored
    with the same code (module doc)."""
    from ajslice import pipeline
    if isinstance(source, (str, os.PathLike)):
        entry = "slice_stl"
    elif hasattr(source, "vertices") and hasattr(source, "faces"):
        entry = "slice_mesh_obj"
    else:
        entry = "slice_sections"
    return _through("slice", entry, getattr(pipeline, entry), source, profile, options)


def cached_optimize(source, profile, **options):
    """`ajslice.optimize.candidates.optimize(source, profile, **options)` — from the cache when the same call was
    stored with the same code (module doc).  `intent` is a keyword option as in `optimize`."""
    from ajslice.optimize import candidates
    return _through("optimize", "optimize", candidates.optimize, source, profile, options)


# ---------------------------------------------------------------- comparing results
def fingerprint(res) -> dict:
    """A slice's fingerprint as the 1.6.0 baselines define it (`docs/qa/baselines/1.6.0/tools/wp0_slice_rec.py`):
    sha256 of the per-layer rows [k, design area in µm² rounded to 1, drops (Arcs), paths (LWPOLYLINEs), status],
    beside the rows, the flag counts and the FAIL / WARN / ok layer counts."""
    import shapely
    plan = res.plan
    status = {s.k: (s.severity, list(s.codes)) for s in res.layer_status()}
    arcs = collections.Counter(k for c in plan.columns for k, _x, _y in c.centers)
    paths = collections.Counter(p.k for p in plan.paths)
    rows = []
    for L in plan.layers:
        polys = [p for p in (L.polygons or []) if p is not None and not p.is_empty]
        a = float(shapely.union_all(polys).area) * 1e6 if polys else 0.0
        rows.append([int(L.k), round(a, 1), int(arcs.get(L.k, 0)), int(paths.get(L.k, 0)),
                     status.get(L.k, ("?", []))[0]])
    flags = collections.Counter(f"{getattr(f.severity, 'value', f.severity)}:{f.code}" for f in plan.flags)
    return {"fingerprint": hashlib.sha256(json.dumps(rows).encode()).hexdigest(), "rows": rows,
            "flags": dict(sorted(flags.items())), "status_counts": res.layer_status_counts()}
