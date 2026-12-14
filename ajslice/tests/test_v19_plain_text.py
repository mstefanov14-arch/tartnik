"""1.9: the plain panel's CLEARANCE "Limit" row is the clearance the checks use.

Every CLEARANCE and CONVERGE check uses the measured clearance grown with the stack's height, c(n) at the plan's layer
count (`ProcessProfile.clearance_at_um`); the "Why ▾" panel showed the plain clearance.  Now the row shows c(n) with
its layer count, as the flags' own text does ("133 µm (clearance at 100 layers)"); a preset with no width table (300)
shows the plain clearance, as before.  Geometry: the synthetic fixture SYNTH_parts_apart (two strips 50 µm apart),
presets 300 and 300-LFP."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from ajslice import pipeline as PL
from ajslice.baseline import _profile
from ajslice.services import plain as P

REPO = Path(__file__).resolve().parents[2]
APART = REPO / "fixtures" / "optimizer" / "synthetic" / "SYNTH_parts_apart.stl"
PRESETS = ("300", "300-LFP")


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_the_limit_is_c_of_n(preset):
    p = _profile(preset)
    for n in (1, 25, 100, 400):
        c = p.clearance_at_um(n)
        want = f"{p.clearance_um:g} µm clearance" if abs(c - p.clearance_um) < 1e-6 else \
            f"{c:.0f} µm clearance (at {n} layers)"
        assert P.clearance_limit(p, n) == want
    assert P.clearance_limit(p) == f"{p.clearance_um:g} µm clearance"          # no layer count: as before
    if preset == "300-LFP":                            # a width table: the clearance grows with the stack
        assert P.clearance_limit(p, 100) == "133 µm clearance (at 100 layers)"
    else:
        assert P.clearance_limit(p, 100) == "60 µm clearance"


@pytest.mark.parametrize("preset", PRESETS)
def test_the_rationale_quotes_the_clearance_of_the_flags(preset):
    res = PL.slice_stl(str(APART), _profile(preset), workers=1)
    plan = res.plan
    fl = [f for f in plan.flags if f.code == "CLEARANCE" and f.severity.value == "warn"]
    assert fl
    r = P.range_rationale(["CLEARANCE"], [(0, 0)], "warn", profile=plan.profile, flags=fl,
                          stack_layers=plan.n_layers)
    limit = dict(r.rows)["Limit"]
    used = re.search(r"< (\d+) µm", fl[0].message).group(1)        # the clearance the check used, in its own text
    assert limit.startswith(f"{used} µm clearance")
    if preset == "300-LFP":
        assert limit == f"{used} µm clearance (at {plan.n_layers} layers)" and f"(clearance at {plan.n_layers} " \
            "layers)" in fl[0].message
    else:
        assert limit == "60 µm clearance"
