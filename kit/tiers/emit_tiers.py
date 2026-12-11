"""work-package (scratch): write ajslice/tests/tiers.py from gen_tiers.py's tiers_full.json.
Usage: python -I emit_tiers.py <tiers_full.json> <collect.txt> <out tiers.py>"""
import collections, json, sys

src, collect, out = sys.argv[1:4]
o = json.load(open(src))
order = [l.strip() for l in open(collect) if "::" in l]
tier, why = o["tier"], o["why"]
# Hand entries (read by hand; listed in the work-package return)
HAND = {
    "ajslice/tests/blind/test_v03_r4_progress.py::test_fraction_grows_to_one_and_eta_is_sensible":
        ("nightly", "the time-left estimate checked against real time (TESTING_v1.7.md §1.4: nightly)"),
}
for n, (t, w) in HAND.items():
    tier[n], why[n] = t, w

groups = collections.OrderedDict()
for n in order:
    t = tier[n]
    if t == "tier1":
        continue
    w = why[n]
    if w.startswith("60 s or more alone"):
        w = "60 s or more alone (its own seconds, or a module fixture / run cache it needs)"
    elif w == "fast":
        w = "under 0.5 s, no window, no process (checked in one process)"
    groups.setdefault((t, w), []).append(n)

head = '''"""Which tier each test is in (Tartnik test suite, from 1.7): `tier0` (the fast tier: one process, about 5 minutes),
`tier1` (the middle tier: one file per process, two at once) and `nightly` (everything else; the nightly run runs
every test).  Read by `pytest_collection_modifyitems` in `conftest.py`, which gives every collected test exactly one
of the three markers: an explicit `@pytest.mark.tier0` / `tier1` / `nightly` on a test wins; otherwise its node id
(``ajslice/tests/<file>::<test>[<params>]``) is looked up in `NIGHTLY` and `TIER0` below, then in `PATTERNS`; a
test with no entry is `tier1`.

How the lists were made (2026-11-13, from 1.6.0's per-test timings `docs/qa/TIMINGS_v1.6.0.json`, seconds (ours)):
- `TIER0`: passed or failed in that run (a real timing) in under 0.5 s, started no subprocess, needs no module- or
  session-scoped fixture or module-level run cache whose first user took 0.5 s or more, and, run all together in one
  process with a probe that forbids building a QApplication and counts started processes, passed in under 0.5 s,
  built no QApplication (so no window) and started no process.
- `NIGHTLY`: 60 s or more alone; a full default optimizer run (`optimize(...)` with neither `operators=` nor
  `max_candidates=`, reached from the test, its helpers or its fixtures); a command-line optimizer run in a
  subprocess; and the hand entries named in their group.
- Everything else, and every test with no real timing (skipped in that run), is `tier1` and is not listed.
A new or renamed test is `tier1` until it is listed here.
__UPDATED__"""
from __future__ import annotations

from fnmatch import fnmatchcase

TIERS = ("tier0", "tier1", "nightly")
DEFAULT = "tier1"


def _ids(block: str) -> tuple:
    return tuple(s.strip() for s in block.splitlines() if s.strip() and not s.strip().startswith("#"))

'''
import os
_lab = os.environ.get("TIERS_LABEL")
head = head.replace("__UPDATED__", "" if not _lab else
                    "Updated by kit/tiers/update_tiers.py from: " + _lab + ".\n`NIGHTLY` is what the same rules "
                    "give on that run's per-test seconds (ours);\n`TIER0` only lost entries (a test enters "
                    "it only through the one-process probe runs).\n")
parts = [head]
for t in ("nightly", "tier0"):
    var = t.upper()
    parts.append(f'{var} = _ids(r"""\n')
    for (tt, w), ns in groups.items():
        if tt != t:
            continue
        parts.append(f"# --- {w} ({len(ns)})\n")
        parts.extend(n + "\n" for n in ns)
    parts.append('""")\n\n')
parts.append('''#: (fnmatch pattern on the node id, tier), tried in order after the two lists; the first match wins.  In a pattern
#: a literal "[" is written "[[]".
PATTERNS: tuple = ()

_EXACT = {**{n: "nightly" for n in NIGHTLY}, **{n: "tier0" for n in TIER0}}
assert len(_EXACT) == len(NIGHTLY) + len(TIER0), "a node id is listed twice in tiers.py"


def tier_of(nodeid: str) -> str:
    """The tier of a test from its node id (``ajslice/tests/<file>::<test>[<params>]``); `DEFAULT` when unlisted."""
    t = _EXACT.get(nodeid)
    if t is not None:
        return t
    for pat, t in PATTERNS:
        if fnmatchcase(nodeid, pat):
            return t
    return DEFAULT
''')
open(out, "w").write("".join(parts))
c = collections.Counter(tier[n] for n in order)
print(dict(c))
