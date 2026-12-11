"""
Check 5 — bands (facts 5–6).  A 4-band pillar grid with a droplet taper: at each band boundary one dx
step and +90° start angle between Bi's last arc and Bi+1's first arc of every pillar; XY absolute (never
re-centred); k global; Z-raise = k_start × layer height (header, run sheet, summary); dx constant per
column across the 30/27/24/21 µm taper (only ArcR scales).  The same on a sliced STL.
"""
from __future__ import annotations

import math
import re

import pytest

from . import _bt

W = _bt.SCRATCH / "b05"
ANG = [90, 80, 70, 60, 50]
DROPS = [30, 27, 24, 21]
SPEEDS = [0.15, 0.2, 0.25, 0.3]


@pytest.fixture(scope="module")
def grid():
    import shutil
    shutil.rmtree(W, ignore_errors=True)
    r = _bt.cli("gen", "grid", "--angles", ",".join(map(str, ANG)), "--rows", 4, "--cell", 500, "--layers", 200,
                "--droplet", 30, "--layer", 2, "--crit", 40, "--bands", 4,
                "--speeds", ",".join(map(str, SPEEDS)), "--droplets", ",".join(map(str, DROPS)),
                "--name", "BT_Sweep", "--summary-json", "--out", W / "grid")
    assert r.rc == 0, r.both
    bands = [_bt.parse_lsp(W / "grid" / f"BT_Sweep_B{i}.lsp") for i in range(1, 5)]
    return bands, _bt.summary(W / "grid", "BT_Sweep"), (W / "grid" / "BT_Sweep_runsheet.md").read_text()


def _pillars(L):
    """(column index, row index) → arcs in k order, identified by absolute base position."""
    out = {}
    for a in L.arcs:
        out.setdefault((a.layer, round(a.y, 4)), []).append(a)
    for v in out.values():
        v.sort(key=lambda a: a.k)
    return out


def _dx_um(angle):
    return 0.0 if angle >= 90 else 2.0 / math.tan(math.radians(angle))


def test_boundary_one_dx_step_and_plus_90(grid):
    bands, _, _ = grid
    P = [_pillars(b) for b in bands]
    assert all(len(p) == 20 for p in P)
    for i in range(3):
        for key, arcs in P[i].items():
            last, first = arcs[-1], P[i + 1][key][0]
            assert first.k == last.k + 1, "k must continue globally across files"
            col = int(key[0].split("_C")[1])
            step = math.hypot(first.x - last.x, first.y - last.y) * 1000
            assert step == pytest.approx(_dx_um(ANG[col]), abs=0.011), f"B{i+1}->B{i+2} {key}: step {step:.4f} µm"
            d = (first.a0 - last.a0) % (2 * math.pi)
            assert d == pytest.approx(math.pi / 2, abs=1e-4), f"start angle must advance +90°, got {math.degrees(d)}"


def test_k_global_and_xy_absolute(grid):
    bands, _, _ = grid
    for b in bands:
        for (layer, y), arcs in _pillars(b).items():
            col = int(layer.split("_C")[1])
            for a in arcs:
                assert (a.a0 - (a.k * math.pi / 2) % (2 * math.pi)) == pytest.approx(0, abs=1e-4), "start = k·90°"
                assert math.degrees(a.a1 - a.a0) == pytest.approx(350.0, abs=1e-3)
                # absolute: base (col·500 µm) + k·dx, never re-centred on the previous file
                assert a.x * 1000 == pytest.approx(col * 500 + a.k * _dx_um(ANG[col]), abs=0.011)
    assert bands[1].arcs[0].k == 50 and bands[3].arcs[-1].k == 199


def test_dx_constant_across_taper_and_arcr_scales(grid):
    bands, _, _ = grid
    P = [_pillars(b) for b in bands]
    for key in P[0]:
        col = int(key[0].split("_C")[1])
        steps = []
        for bi in range(4):
            arcs = P[bi][key]
            assert {round(a.r * 1000, 3) for a in arcs} == {DROPS[bi] / 2}, "ArcR = band droplet / 2"
            steps += [math.hypot(b.x - a.x, b.y - a.y) * 1000 for a, b in zip(arcs, arcs[1:])]
        assert max(steps) - min(steps) < 0.011, f"{key}: dx must stay constant across bands"
        assert sum(steps) / len(steps) == pytest.approx(_dx_um(ANG[col]), abs=0.006)


def test_z_raise_everywhere(grid):
    bands, s, sheet = grid
    want = [0, 100, 200, 300]                                     # k_start × 2 µm
    for b, z in zip(bands, want):
        m = re.search(r"RAISE NOZZLE Z: \+(\d+) um", b.text)
        assert m and int(m.group(1)) == z, b.path.name
        assert "absolute from the band-1 datum [VERIFY]" in b.text
        assert f"RAISE Z +{z} um" in b.text                      # princ line and LABEL text
    assert [x["z_raise_um"] for x in s["bands"]] == want
    assert [x["k_start"] for x in s["bands"]] == [0, 50, 100, 150]
    rows = [ln for ln in sheet.splitlines() if re.match(r"\| [1-4] \|", ln)]
    assert [ln.split("|")[8].strip() for ln in rows] == [f"+{z}" for z in want]
    assert [float(ln.split("|")[7]) for ln in rows] == SPEEDS
    for z, sp in zip(want, SPEEDS):
        assert f"RAISE nozzle Z by +{z} µm" in sheet and f"set scan speed {sp:g} mm/s" in sheet


def test_sliced_stl_bands_continuous(tmp_path):
    """A sliced 60° strut in 4 bands with a taper: k global, XY absolute, constant dx, +90° at boundaries,
    Z-raise = k_start × 2 µm, ArcR = D/2 × band droplet / user droplet."""
    stl = _bt.write_mesh(_bt.tilted_cylinder(60, d_um=60, h_um=200), tmp_path / "BT_SYNTH_s60.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--bands", 4,
                "--droplets", "30,27,24,21", "--out", tmp_path / "o")
    assert r.rc == 0, r.both
    whole = _bt.parse_lsp(tmp_path / "o" / "BT_SYNTH_s60.lsp")
    parts = [_bt.parse_lsp(tmp_path / "o" / f"BT_SYNTH_s60_B{i}.lsp") for i in range(1, 5)]
    seq = [a for p in parts for a in p.arcs]
    assert [(a.k, a.x, a.y) for a in seq] == [(a.k, a.x, a.y) for a in whole.arcs]
    steps = [math.hypot(b.x - a.x, b.y - a.y) * 1000 for a, b in zip(seq, seq[1:])]
    assert max(steps) - min(steps) < 0.02 and sum(steps) / len(steps) == pytest.approx(2 / math.tan(math.radians(60)), abs=0.01)
    for a, b in zip(seq, seq[1:]):
        assert (b.a0 - a.a0) % (2 * math.pi) == pytest.approx(math.pi / 2, abs=1e-4)
    base_r = whole.arcs[0].r
    for p, d in zip(parts, [30, 27, 24, 21]):
        assert all(abs(a.r - base_r * d / 30) < 1.5e-5 for a in p.arcs)   # 5-dp print precision
        z = int(re.search(r"RAISE NOZZLE Z: \+(\d+) um", p.text).group(1))
        assert z == p.arcs[0].k * 2


def test_feature_budget_split(tmp_path):
    """Bonus D: `--budget N` → every band ≤ N predicted features, contiguous, Z-raise still k_start × dz."""
    r = _bt.cli("gen", "grid", "--angles", "90,70", "--rows", 3, "--layers", 100, "--droplet", 30, "--layer", 2,
                "--crit", 40, "--budget", 250, "--summary-json", "--name", "BT_budget", "--out", tmp_path / "o")
    assert r.rc == 0, r.both
    s = _bt.summary(tmp_path / "o", "BT_budget")
    b = s["bands"]
    assert all(x["predicted_features"] <= 250 for x in b) and sum(x["predicted_features"] for x in b) == 600
    assert [x["k_start"] for x in b] == [0] + [x["k_end"] for x in b[:-1]]
    assert all(x["z_raise_um"] == x["k_start"] * 2 for x in b)
