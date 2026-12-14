"""
ajslice.battery.chemistry — the battery check's parameter sets per chemistry (1.9, row E5b): one data file
(`config/echem_parameters.json`), every value with its citation key, and the rule that decides whether a set may run.

    sets()                      {name: set} of the data file (read once)
    get(name)                   one set (KeyError for a name the file does not hold)
    value(name, key)            one row's value (None when the source was not read or does not give it)
    from_texts(*texts)          the chemistry the first text that names one names: a set's name ("LFP", "NMC811",
                                "LCO"), NMC_UNNAMED for an NMC whose ratio is not given, or None
    resolve(choice, *texts)     (name or None, how) for the page's Material choice ("auto" reads the texts)
    status(name)                (runs, plain line) — what the Echem tab shows
    require_runnable(name)      raises `Unrunnable(line)` unless the set may run
    citation_keys()             every key the data file cites

**When a set runs.**  Only when the maintainer has checked its citations (``"checked": true`` in the data file) and
every value the model needs (``required``) is filled — or when it is the built-in set (``"builtin"``: LFP), the one the
check has run since 1.2.  LFP's values in the file are those of `battery/model.py` and `battery/params.py` (a test keeps
them equal); its citations wait for the same check, and the tab says so.  Every other set is shown with "parameters
awaiting your check — not used" and the check does not run with it.

**Which set an ink takes.**  The ink record's own words (its name, id, notes and its preset's label), then the process
preset's label: the first chemistry one of them names (``match`` patterns in the data file; NMC811 before a bare NMC).
An NMC without its ratio is not read as NMC811: the tab asks for a choice.  No material named: LFP, as before.

Qt-free and PyBaMM-free.  The values are not "typical" ones: each is a published value with its table or page, or empty.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional

DATA_FILE = Path(__file__).resolve().parents[1] / "config" / "echem_parameters.json"
SCHEMA = "ajslice.echem_parameters/1"
#: the built-in set (the one the battery check has run since 1.2)
DEFAULT = "LFP"
#: an ink that names NMC without its ratio
NMC_UNNAMED = "NMC"
_NMC_RE = re.compile(r"\bN(?:MC|CM)\b")
#: the page's Material choice that follows the ink
AUTO = "auto"

#: what each row is (key → label, unit, the PyBaMM parameter it sets or None)
ROWS = {
    "c_max": ("Maximum Li concentration", "mol m⁻³", "Maximum concentration in positive electrode [mol.m-3]"),
    "porosity_ref": ("Electrolyte volume fraction (source electrode)", "", None),
    "active_ref": ("Active material volume fraction (source electrode)", "", None),
    "particle_radius": ("Particle radius", "m", "Positive particle radius [m]"),
    "particle_D": ("Solid diffusivity", "m² s⁻¹", "Positive particle diffusivity [m2.s-1]"),
    "solid_conductivity": ("Solid conductivity", "S m⁻¹", "Positive electrode conductivity [S.m-1]"),
    "bruggeman_solid": ("Bruggeman exponent (solid)", "", "Positive electrode Bruggeman coefficient (electrode)"),
    "sto_start": ("Stoichiometry at the start of discharge (100 % SOC)", "", None),
    "sto_end": ("Stoichiometry at 0 % SOC", "", None),
    "ocp": ("Open-circuit potential U(sto)", "V", "Positive electrode OCP [V]"),
    "reaction_rate": ("Reaction rate constant", "A m⁻² (m³ mol⁻¹)^1.5", None),
    "activation_energy": ("Activation energy of the reaction", "J mol⁻¹", None),
    "alpha_ct": ("Charge-transfer coefficient", "", "Positive electrode charge transfer coefficient"),
    "v_lower": ("Lower cut-off voltage", "V", "Lower voltage cut-off [V]"),
    "v_upper": ("Upper cut-off voltage", "V", "Upper voltage cut-off [V]"),
}

REFUSED = "parameters awaiting your check — not used"


class Unrunnable(ValueError):
    """A set the battery check may not run (its message is the tab's plain line)."""


@lru_cache(maxsize=1)
def _load() -> dict:
    doc = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{DATA_FILE.name}: schema {doc.get('schema')!r} is not {SCHEMA}")
    return doc


def sets() -> dict:
    """{name: set} — each set: label, material, builtin, checked, base_set, source_line, match, rows [...]."""
    return _load()["sets"]


def names() -> list[str]:
    return list(sets())


def required() -> tuple:
    return tuple(_load().get("required") or ())


def get(name: str) -> dict:
    s = sets()
    if name not in s:
        raise KeyError(f"no parameter set {name!r} (one of {', '.join(s)})")
    return s[name]


def rows(name: str) -> dict:
    """{key: row} of one set."""
    return {r["key"]: r for r in get(name)["rows"]}


def value(name: str, key: str) -> Optional[float]:
    r = rows(name).get(key)
    v = None if r is None else r.get("value")
    return None if v is None else float(v)


def citation_keys() -> set:
    """Every citation key the data file uses (its rows' ``cite`` and ``via``)."""
    out = set()
    for s in sets().values():
        for r in s["rows"]:
            for k in ("cite", "via"):
                if r.get(k):
                    out.add(str(r[k]))
    return out


def missing(name: str) -> list[str]:
    """The required rows of a set that hold no value (their labels)."""
    rr = rows(name)
    return [ROWS.get(k, (k,))[0].lower() for k in required() if rr.get(k, {}).get("value") is None]


# --------------------------------------------------------------------------- #
# which set an ink names
# --------------------------------------------------------------------------- #
def _patterns() -> list[tuple[str, re.Pattern]]:
    out = []
    for name, s in sets().items():
        for p in s.get("match") or ():
            out.append((name, re.compile(p)))
    return out


def from_text(text: Any) -> Optional[str]:
    """The chemistry `text` names first (by position; at one position the longer match, so "NMC811" beats "NMC"),
    NMC_UNNAMED for a bare NMC, or None."""
    t = str(text or "")
    if not t.strip():
        return None
    hits = []
    for name, rx in _patterns():
        for m in rx.finditer(t):
            hits.append((m.start(), -(m.end() - m.start()), name))
    for m in _NMC_RE.finditer(t):
        if not any(s <= m.start() < s - ln for s, ln, _n in hits):
            hits.append((m.start(), -(m.end() - m.start()), NMC_UNNAMED))
    if not hits:
        return None
    hits.sort()
    return hits[0][2]


def from_texts(*texts: Any) -> Optional[str]:
    """The chemistry of the first text (in order) that names one."""
    for t in texts:
        c = from_text(t)
        if c is not None:
            return c
    return None


def resolve(choice: Optional[str], *texts: Any) -> tuple[Optional[str], str]:
    """(set name or None, how): `choice` a set name (the user's pick) or AUTO / None (the ink's texts decide).
    how: "picked" | "ink" | "unnamed NMC" | "none named" (then LFP, as before)."""
    if choice and choice != AUTO:
        get(choice)
        return choice, "picked"
    c = from_texts(*texts)
    if c is None:
        return DEFAULT, "none named"
    if c == NMC_UNNAMED:
        return None, "unnamed NMC"
    return c, "ink"


# --------------------------------------------------------------------------- #
# may it run
# --------------------------------------------------------------------------- #
def runnable(name: str) -> bool:
    s = get(name)
    if s.get("builtin"):
        return True
    return bool(s.get("checked")) and not missing(name)


def status(name: Optional[str], how: str = "picked") -> tuple[bool, str]:
    """(runs, one plain line ≤ 100 characters) for the tab."""
    if name is None:
        return False, "This ink names NMC without its ratio: pick a set under Material."
    s = get(name)
    lab = s.get("label") or name
    if s.get("builtin"):
        tail = " (the ink names no material)" if how == "none named" else ""
        line = (f"{lab} · {s.get('source_line', '')} · checked" if s.get("checked") else
                f"{lab} · {s.get('source_line', '')} · sources await your check") + tail
        return True, line
    if not s.get("checked"):
        return False, f"{lab}: {REFUSED}"
    miss = missing(name)
    if miss:
        line = f"{lab}: checked, but values are missing: " + ", ".join(miss)
        return False, line if len(line) <= 100 else line[:99] + "…"
    return True, f"{lab} · {s.get('source_line', '')} · checked"


def require_runnable(name: str) -> dict:
    """The set, or `Unrunnable` with the tab's line."""
    ok, line = status(name)
    if not ok:
        raise Unrunnable(line)
    return get(name)


def run_constants(name: str) -> dict:
    """What `battery.model` needs of a set beyond PyBaMM's base set: c_max, the active share of the solid
    f_AM = active_ref / (1 − porosity_ref), the start stoichiometry and the voltage window."""
    rr = {k: value(name, k) for k in ROWS}
    por, act = rr["porosity_ref"], rr["active_ref"]
    return {"c_max": rr["c_max"], "f_am": (act / (1.0 - por)) if (act is not None and por is not None) else None,
            "sto_start": rr["sto_start"], "v_lower": rr["v_lower"], "v_upper": rr["v_upper"],
            "particle_radius": rr["particle_radius"], "particle_D": rr["particle_D"],
            "solid_conductivity": rr["solid_conductivity"], "bruggeman_solid": rr["bruggeman_solid"],
            "base_set": get(name)["base_set"]}


def doc_keys(text: str) -> set:
    """The citation keys a document's key table lists (rows ``| `Key` | …``)."""
    return set(re.findall(r"^\|\s*`([A-Za-z0-9_.+-]+)`\s*\|", text, flags=re.M))


def texts_of_record(rec: Any, preset_label: str = "") -> list[str]:
    """The words of an ink record a material is read from: its name, id, notes and its preset's label (a dict or an
    `inks.InkRecord`)."""
    get_ = (lambda k: rec.get(k)) if isinstance(rec, dict) else (lambda k: getattr(rec, k, None))
    out = [str(get_(k) or "") for k in ("name", "ink_id", "notes")]
    out.append(str(preset_label or ""))
    return [t for t in out if t]


def iter_rows(name: str) -> Iterable[tuple[str, dict]]:
    for r in get(name)["rows"]:
        yield r["key"], r
