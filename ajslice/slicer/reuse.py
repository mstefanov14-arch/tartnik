"""Reuse a layer's results inside one optimizer call or one repair loop when nothing they depend on has changed.

`docs/v1.8/INCREMENTAL_SLICE.md` is the map of what each stage's result for layer k depends on; a stage takes part only
when that list is exactly the arguments of one pure function call (`classify._layer_pass`, `widen.thin_wall_pieces`).

How a call is reused (`Store.call`):

* **Key = the exact inputs.** The call's arguments in an exact canonical form (`_canon`: numbers and strings by value,
  floats as their 8 bytes, polygons as their WKB, every other object by its content and by which objects it shares).
  The bytes are the key: looked up by their SHA-256 and then compared in full.  Equal bytes = equal inputs.  (A string
  counts by its value, not by which string object holds it: the records read strings so.)
* **Same objects out.** What is kept is the pickle of (the result, every attribute the call set on an argument object).
  An object of the result that IS an argument object is kept as its position in the arguments' canonical form and given back
  as the current call's object at that position, so a reused result shares exactly the objects a computed one would.
* **Proof mode (``verify``, off in normal runs).**  With it on, a result is kept only after its replay on a copy of
  the arguments as they were before the call reproduces the real arguments after the call and the real result, and
  every reuse is checked against the stage computed afresh (that computed result is returned, so proof mode never
  changes a result); `stats[stage]` counts stored, replayed and mismatches.  The tests and one full pass of the
  equality harness run with it on.  Normal runs rely on `docs/v1.8/INCREMENTAL_SLICE.md`: the dependency map plus 0
  mismatches over those runs — evidence over those runs, not a proof for every input.

The store lives in memory for one repair loop (`optimize.repair.repair_until_printable`, `scope`) — the only place
where layers were measured to come back unchanged; never on disk, never across runs; bounded
by `REUSE_STORE_MAX_BYTES` (least recently used dropped first: it decides only what is kept, never a result).  With no
store open every stage runs exactly as before.  No clock decides anything here.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import io
import enum
import pickle
import struct
import types
from collections import OrderedDict, defaultdict
from typing import Any, Callable, Iterator, Optional

#: the most bytes one store keeps (kept inputs + kept results); past it the least recently used entries are dropped.
#: A program limit, not a result: a dropped entry is computed again, to the same bytes.  [ASSUMED] (ours: ≈ 20 slices of
#: a 250-layer Benchy design; the build machine has 7 GB for three builders)
REUSE_STORE_MAX_BYTES = 256 * 1024 * 1024

_PROTOCOL = 5
#: values with no identity that matter (a result is the same whatever object holds them; the harness reads them so)
_SCALARS = (int, float, complex, str, bytes, bool, type(None))
_NAMED = (type, types.FunctionType, types.BuiltinFunctionType, types.ModuleType)

_ACTIVE: contextvars.ContextVar = contextvars.ContextVar("ajslice_reuse_store", default=None)

#: per stage: hits, misses, unkept — summed over every store of this process (the ruler reads it; never a result)
stats: dict = defaultdict(lambda: {"hits": 0, "misses": 0, "unkept": 0, "stored": 0, "replayed": 0, "mismatches": 0})


_D = struct.Struct("<d").pack
_Q = struct.Struct("<Q").pack
_PAIR = b"o" + struct.pack("<I", len(b"builtins.tuple")) + b"builtins.tuple" + struct.pack("<Q", 2) + b"f"


class _Opaque(Exception):
    """An object the canonical form cannot see into: the call is computed and nothing is kept."""


def _canon(root, pos: Optional[dict] = None) -> tuple[bytes, list, dict]:
    """The exact canonical form of `root`: (bytes, every object with an identity in the order met, id → position).
    Numbers, strings and bytes by value (floats as their 8 bytes); a polygon or any geometry by its WKB; lists,
    tuples, dicts, numpy arrays and objects (their instance dict and slots) by content — and an object met a second
    time as a reference to its first position, so equal bytes = equal values AND the same objects shared.  With `pos`
    (the arguments' positions), an argument object is written as its argument position."""
    import numpy as np
    out = io.BytesIO()
    w = out.write
    objs: list = []
    seen: dict = {}

    def walk(x) -> None:
        t = type(x)
        if t is float:
            w(b"f" + _D(x))
            return
        if t is int or t is bool:
            r = repr(x).encode()
            w(b"i" + struct.pack("<I", len(r)) + r)
            return
        if t is str:
            b = x.encode("utf-8", "surrogatepass")
            w(b"s" + struct.pack("<I", len(b)) + b)
            return
        if x is None:
            w(b"N")
            return
        if isinstance(x, _SCALARS):
            r = repr(x).encode() if not isinstance(x, (bytes, str)) else (x if isinstance(x, bytes) else
                                                                           x.encode("utf-8", "surrogatepass"))
            w(b"v" + t.__qualname__.encode() + b":" + struct.pack("<I", len(r)) + r)
            return
        if isinstance(x, _NAMED):
            n = f"{getattr(x, '__module__', '')}.{getattr(x, '__qualname__', getattr(x, '__name__', ''))}".encode()
            w(b"n" + struct.pack("<I", len(n)) + n)
            return
        i = id(x)
        if pos is not None and i in pos:
            w(b"A" + struct.pack("<Q", pos[i]))
            return
        if i in seen:
            w(b"R" + struct.pack("<Q", seen[i]))
            return
        seen[i] = len(objs)
        objs.append(x)                            # (kept alive: no id is reused while the call runs)
        tn = (t.__module__ + "." + t.__qualname__).encode()
        w(b"o" + struct.pack("<I", len(tn)) + tn)
        if isinstance(x, (list, tuple)):
            w(struct.pack("<Q", len(x)))
            for v in x:
                tv = type(v)
                if tv is float:                   # (inline: the same bytes as `walk(v)`, fewer calls)
                    w(b"f" + _D(v))
                    continue
                if tv is tuple and len(v) == 2 and type(v[0]) is float and type(v[1]) is float:
                    j = id(v)
                    if pos is not None and j in pos:
                        w(b"A" + _Q(pos[j]))
                    elif j in seen:
                        w(b"R" + _Q(seen[j]))
                    else:
                        seen[j] = len(objs)
                        objs.append(v)
                        w(_PAIR + _D(v[0]) + b"f" + _D(v[1]))
                    continue
                walk(v)
            if t is list or t is tuple:
                return
        elif isinstance(x, dict):
            w(struct.pack("<Q", len(x)))
            for k, v in x.items():
                walk(k)
                walk(v)
            if t is dict:
                return
        elif isinstance(x, (set, frozenset)):
            parts = sorted(_canon(v)[0] for v in x)
            w(struct.pack("<Q", len(parts)))
            for b in parts:
                w(struct.pack("<Q", len(b)) + b)
            return
        elif isinstance(x, np.ndarray):
            if x.dtype == object:
                w(repr(x.shape).encode())
                for v in x.ravel().tolist():
                    walk(v)
            else:
                b = np.ascontiguousarray(x).tobytes()
                w(str(x.dtype).encode() + repr(x.shape).encode() + struct.pack("<Q", len(b)) + b)
            return
        elif isinstance(x, np.generic):
            b = np.asarray(x).tobytes()
            w(str(x.dtype).encode() + struct.pack("<Q", len(b)) + b)
            return
        elif hasattr(x, "geom_type") and hasattr(x, "wkb"):
            import shapely
            b = shapely.to_wkb(x, output_dimension=3, include_srid=True)
            w(struct.pack("<Q", len(b)) + b)
            return
        elif isinstance(x, enum.Enum):
            walk(x.name)
            return
        d = getattr(x, "__dict__", None)
        slots = [sl for c in t.__mro__ for sl in ((c.__dict__.get("__slots__", ()),) if isinstance(
            c.__dict__.get("__slots__", ()), str) else c.__dict__.get("__slots__", ()))]
        if d is None and not slots:
            if isinstance(x, (list, tuple, dict)):   # a container subclass with nothing but its content (a namedtuple)
                return
            raise _Opaque(t.__qualname__)
        if d is not None:
            w(b"D" + struct.pack("<Q", len(d)))
            for k, v in d.items():
                walk(k)
                walk(v)
        for sl in slots:
            if sl in ("__dict__", "__weakref__"):
                continue
            w(b"S")
            walk(sl)
            if hasattr(x, sl):
                walk(getattr(x, sl))
            else:
                w(b"U")                           # an unset slot
    walk(root)
    return out.getvalue(), objs, seen


class _OutPickler(pickle.Pickler):
    """Pickles a result; an argument object in it is written as its position in the arguments' canonical form."""

    def __init__(self, f, pos: dict):
        super().__init__(f, protocol=_PROTOCOL)
        self._pos = pos

    def persistent_id(self, obj):
        if not isinstance(obj, _SCALARS):
            return self._pos.get(id(obj))
        return None


class _OutUnpickler(pickle.Unpickler):
    def __init__(self, f, objs: list):
        super().__init__(f)
        self._objs = objs

    def persistent_load(self, pid):
        return self._objs[pid]


def _pickle_out(x, pos: dict) -> bytes:
    buf = io.BytesIO()
    _OutPickler(buf, pos).dump(x)
    return buf.getvalue()


def _state(objs: list) -> list:
    """(position, a shallow copy of the instance dict) of every argument object that has one."""
    out = []
    for i, o in enumerate(objs):
        d = getattr(o, "__dict__", None)
        if isinstance(d, dict) and not isinstance(o, _NAMED):
            out.append((i, dict(d)))
    return out


def _changes(objs: list, before: list) -> list:
    """[(position, {attribute: new value}, [attributes removed])] the call made on argument objects."""
    out = []
    for i, old in before:
        d = objs[i].__dict__
        set_ = {k: v for k, v in d.items() if k not in old or old[k] is not v}
        gone = [k for k in old if k not in d]
        if set_ or gone:
            out.append((i, set_, gone))
    return out


def _apply(objs: list, changes: list) -> None:
    for i, set_, gone in changes:
        d = objs[i].__dict__
        for k in gone:
            d.pop(k, None)
        d.update(set_)


class Store:
    """One in-memory store (module doc).  ``verify`` (proof mode, off in normal runs): a result is kept only after its
    replay on a copy of the arguments reproduces it, and every reuse is checked against the stage computed afresh (the
    computed result is the one returned); counts in `stats`: stored, replayed, mismatches."""

    def __init__(self, max_bytes: int = REUSE_STORE_MAX_BYTES, verify: bool = False):
        self.max_bytes = int(max_bytes)
        self.verify = bool(verify)
        self.nbytes = 0
        self._d: OrderedDict = OrderedDict()      # (stage, sha256 of the input bytes) → (input bytes, kept bytes)

    def call(self, stage: str, fn: Callable, *args) -> Any:
        """``fn(*args)``, or its kept result when ``args`` are exactly those of a kept call (module doc)."""
        st = stats[stage]
        try:
            key_bytes, objs, pos = _canon(args)
        except _Opaque:
            st["misses"] += 1
            st["unkept"] += 1
            return fn(*args)
        key = (stage, hashlib.sha256(key_bytes).digest())
        hit = self._d.get(key)
        if hit is not None and hit[0] == key_bytes:
            self._d.move_to_end(key)
            st["hits"] += 1
            if self.verify:
                return self._checked_reuse(st, fn, args, key_bytes, objs, pos, hit[1])
            res, changes = _OutUnpickler(io.BytesIO(hit[1]), objs).load()
            _apply(objs, changes)
            return res
        st["misses"] += 1
        before = _state(objs)
        pre = None
        if self.verify:
            try:
                pre = pickle.dumps(args, protocol=_PROTOCOL)   # the arguments before the call (the proof's copy)
            except Exception:
                pre = None
        res = fn(*args)
        if self.verify:
            kept = self._proved(args, key_bytes, objs, pos, before, res, pre) if pre is not None else None
            if kept is None:
                st["mismatches"] += 1
        else:
            try:
                kept = _pickle_out((res, _changes(objs, before)), pos)
            except Exception:                              # a result pickle cannot carry: not kept
                kept = None
        if kept is not None:
            self._keep(key, key_bytes, kept)
            st["stored"] += 1
        else:
            st["unkept"] += 1
        return res

    @staticmethod
    def _checked_reuse(st, fn, args, key_bytes, objs, pos, kept):
        """Proof mode, a reuse: the stage computed on the real arguments, the kept result replayed on a copy of them;
        both must have the same exact form (result and arguments after).  Returns the computed result."""
        try:
            copy = pickle.loads(pickle.dumps(args, protocol=_PROTOCOL))
            c_bytes, c_objs, c_pos = _canon(copy)
        except Exception:
            copy = None
        res = fn(*args)
        st["replayed"] += 1
        try:
            if copy is None or c_bytes != key_bytes:
                raise ValueError("copy")
            res_c, ch_c = _OutUnpickler(io.BytesIO(kept), c_objs).load()
            _apply(c_objs, ch_c)
            same = (_canon(copy)[0] == _canon(args)[0]
                    and _canon(res_c, c_pos)[0] == _canon(res, pos)[0])
        except Exception:
            same = False
        if not same:
            st["mismatches"] += 1
        return res

    @staticmethod
    def _proved(args, key_bytes: bytes, objs: list, pos: dict, before: list, res, pre: bytes) -> Optional[bytes]:
        """The kept bytes of this call, once the replay check of the module doc holds on a copy of the arguments as
        they were before the call; None when it does not (nothing is kept)."""
        try:
            changes = _changes(objs, before)
            kept = _pickle_out((res, changes), pos)
            after = _canon(args)[0]                        # the real arguments after the call
            copy = pickle.loads(pre)
            c_bytes, c_objs, c_pos = _canon(copy)
            if c_bytes != key_bytes:                       # the copy is not the arguments as they were: no proof
                return None
            res_c, ch_c = _OutUnpickler(io.BytesIO(kept), c_objs).load()
            _apply(c_objs, ch_c)
            if _canon(copy)[0] != after:
                return None
            if _canon((res_c, ch_c), c_pos)[0] != _canon((res, changes), pos)[0]:
                return None
            return kept
        except Exception:                                  # anything the pickle or the form cannot carry: not kept
            return None

    def _keep(self, key, key_bytes: bytes, kept: bytes) -> None:
        n = len(key_bytes) + len(kept)
        if n > self.max_bytes:
            return
        old = self._d.pop(key, None)
        if old is not None:
            self.nbytes -= len(old[0]) + len(old[1])
        self._d[key] = (key_bytes, kept)
        self.nbytes += n
        while self.nbytes > self.max_bytes and self._d:
            _k, (a, b) = self._d.popitem(last=False)
            self.nbytes -= len(a) + len(b)


#: proof mode for every store a scope opens without ``verify=`` (off in normal runs; the tests and the harness's proof
#: pass set it).  It never changes a result: with it on, the stage is computed every time and that result returned
VERIFY = False

_OFF = object()          # `scope(enabled=False)`: no store, and none opens inside


def active() -> Optional[Store]:
    """The store open in this context, or None."""
    st = _ACTIVE.get()
    return None if st is _OFF else st


@contextlib.contextmanager
def scope(max_bytes: int = REUSE_STORE_MAX_BYTES, enabled: bool = True,
          verify: Optional[bool] = None) -> Iterator[Optional[Store]]:
    """Open a store for the block (a store already open is used as it is); ``enabled=False`` runs the block with none,
    and no scope inside it opens one (every stage computed, as with no store: for tests and comparisons)."""
    cur = _ACTIVE.get()
    if cur is not None and (enabled or cur is _OFF):
        yield active()
        return
    tok = _ACTIVE.set(Store(max_bytes, VERIFY if verify is None else verify) if enabled else _OFF)
    try:
        yield active()
    finally:
        _ACTIVE.reset(tok)


def call(stage: str, fn: Callable, *args) -> Any:
    """``fn(*args)`` through the open store, or directly when none is open."""
    st = active()
    if st is None:
        return fn(*args)
    return st.call(stage, fn, *args)


__all__ = ["REUSE_STORE_MAX_BYTES", "Store", "active", "call", "scope", "stats"]
