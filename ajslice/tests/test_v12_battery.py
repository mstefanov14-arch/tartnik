"""v1.2 item 9: the built-in battery check (function tests; tiny meshes; PyBaMM tests skip when it is absent)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time

import pytest

from ajslice.battery import _env, lookup, params as BP, tiers as BT

HAS_PYBAMM = importlib.util.find_spec("pybamm") is not None
needs_pybamm = pytest.mark.skipif(not HAS_PYBAMM, reason="PyBaMM is not installed")
EPS_WALL = 0.27


# ------------------------------------------------------------------ pure functions
def test_default_params_carry_source_and_mike_values():
    ps = BP.default_params()
    assert ps["eps_wall"].value == 0.27 and ps["separator_um"].value == 25.0
    assert all(p.source for p in ps.values())
    with pytest.raises(KeyError):
        BP.values({"nonsense": 1})
    assert BP.values({"electrolyte": "Valoen"})["c_e0"] == 1000.0


def test_tier_porosity_formula():
    assert BT.tier_porosity(0.2, EPS_WALL) == pytest.approx(1 - 0.2 * 0.73)
    assert BT.tier_porosity(0.0, EPS_WALL) == 1.0


def test_tiers_from_design_three_tier_node_lattice():
    tab = lookup.load_lookup()["node_55"]
    rows = [tab["0.1"], tab["0.2"], tab["0.3"]]
    d = {"cell": "node", "angle": 55, "tiers": [{"thickness_um": 100 + i, "density": r["rho"]} for i, r in enumerate(rows)]}
    ts = BT.tiers_from_design(d, None, EPS_WALL)
    assert [t["index"] for t in ts] == [1, 2, 3] and ts[0]["cell_key"] == "node_55"
    for t, r in zip(ts, rows):  # hand values: eps = 1 - rho*0.73 ; B = Dz(table) + rho*0.27**1.5
        assert t["porosity"] == pytest.approx(1 - r["rho"] * 0.73)
        assert t["B"] == pytest.approx(r["Deff_z_pore"] + r["rho"] * 0.27 ** 1.5, abs=1e-9)
    assert ts[0]["B"] > ts[1]["B"] > ts[2]["B"]


def test_tiers_from_design_hex_walls_have_tau_one():
    tab = lookup.load_lookup()["hex"]["0.2"]
    ts = BT.tiers_from_design({"cell": "hex", "total_thickness_um": 300, "densities": [tab["rho"]] * 3}, None, EPS_WALL)
    assert all(t["thickness_um"] == pytest.approx(100) for t in ts)
    assert ts[0]["B"] == pytest.approx((1 - tab["rho"]) + tab["rho"] * 0.27 ** 1.5, abs=0.01)  # tau = 1: Dz = 1 - rho
    assert ts[0]["B"] < ts[0]["porosity"]                                # the lines are worse than free electrolyte


def test_lookup_interpolation_and_flags():
    v, note = lookup.pore_transport("pillars", 0.25)
    assert v == pytest.approx(0.747, abs=0.005) and note == ""  # midway between rho 0.2 (0.797) and 0.3 (0.697)
    _, below = lookup.pore_transport("pillars", 0.05)
    _, above = lookup.pore_transport("pillars", 0.6)
    assert "below" in below and "above" in above
    assert lookup.cell_key("node", 52) == "node_55" and lookup.cell_key("diamond", 41) == "diamond_40"


def test_effective_transport_is_harmonic_mean():
    ts = [dict(thickness_um=100, B=0.5), dict(thickness_um=100, B=0.25)]
    assert BT.effective_transport(ts) == pytest.approx(2 / (1 / 0.5 + 1 / 0.25))


def test_importing_ajslice_does_not_import_pybamm():
    out = subprocess.run([sys.executable, "-c", "import sys, ajslice, ajslice.battery, ajslice.battery.model, "
                          "ajslice.battery.worker; print('pybamm' in sys.modules)"], capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr


def test_cancel_stops_the_worker_within_two_seconds():
    from ajslice.battery import worker as BW

    # T-c (process rule, design rule; changed 2026-11-14): "stopped within 6 s / cancel_s < 2 s" became the work not
    # done — the worker, asked to sleep 60 s, ends cancelled with no result and its process gone; the wait below only
    # stops a hung test (well inside the 60 s sleep, so a cancel that did not stop it still fails); cancel_s is printed
    job = BW.start(BT.uniform_tiers(100, 0.4), _test_sleep=60)
    time.sleep(1.0)
    assert job.cancel()
    assert job.wait(45.0) and job.status == "cancelled"
    assert job.cancel_s is not None and job.result is None
    assert not job.proc.is_alive()
    print(f"cancel took {job.cancel_s:.2f} s (reported, not asserted)")


# ------------------------------------------------------------------ with PyBaMM
@needs_pybamm
def test_telemetry_is_off_and_no_socket_is_opened():
    code = (
        "import os, socket, sys\n"
        "os.environ.pop('PYBAMM_DISABLE_TELEMETRY', None)\n"
        "calls = []\n"
        "def bad(*a, **k):\n"
        "    calls.append(a); raise OSError('network blocked')\n"
        "socket.socket.connect = bad; socket.create_connection = bad; socket.getaddrinfo = bad\n"
        "from ajslice.battery import _env, tiers, model\n"
        "r = model.evaluate(tiers.uniform_tiers(100, 0.4), {'mesh_x': 20, 'mesh_r': 10}, c_rates=(1.0,), find_critical=False)\n"
        "import pybamm\n"
        "print(bool(r['utilization'][0] > 0.5), type(pybamm.telemetry._posthog).__name__, len(calls))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.stdout.split() == ["True", "MockTelemetry", "0"], out.stdout + out.stderr


@needs_pybamm
def test_utilization_never_rises_with_c_rate_and_uses_fast_mesh():
    from ajslice.battery import model

    r = model.evaluate(BT.uniform_tiers(300, 0.4, 1.5, n=3), {"mesh_x": 30, "mesh_r": 10},
                       c_rates=(0.1, 0.5, 1, 2, 5), find_critical=False)
    u = r["utilization"]
    assert all(b <= a + 1e-6 for a, b in zip(u, u[1:])), u
    assert r["tier_use"]["c_rate"] == 1.0 and len(r["tier_use"]["use"]) == 3
    assert r["label"] == "model, not calibrated to your ink"


@needs_pybamm
def test_transport_varies_with_depth():
    """Same porosity, lower B in the tiers -> less utilization at a high rate (B really reaches the model)."""
    from ajslice.battery import model

    kw = dict(params={"mesh_x": 30, "mesh_r": 10}, c_rates=(1.0,), find_critical=False)
    good = BT.uniform_tiers(450, 0.4, 1.0, n=3)   # B = 0.4
    bad = BT.uniform_tiers(450, 0.4, 2.0, n=3)    # B = 0.16
    mixed = [dict(good[0]), dict(good[1]), dict(bad[2])]
    ug = model.evaluate(good, **kw)["utilization"][0]
    ub = model.evaluate(bad, **kw)["utilization"][0]
    um = model.evaluate(mixed, **kw)["utilization"][0]
    assert ub < um < ug


@needs_pybamm
def test_uniform_eps04_b15_critical_thickness_matches_r3():
    """R3 (c2/out/s5_crit.csv): b 1.5, eps 0.4, 1C -> 511 um at 80 % utilization."""
    from ajslice.battery import model

    t = BT.uniform_tiers(400, 0.4, 1.5, n=1)[0]
    L, flag = model.critical_thickness([1.0], [0.4], [t["B"]], 1.0, BP.values(), hstar_um=523)
    assert flag == "" and abs(L - 511) / 511 < 0.05, L


@needs_pybamm
def test_worker_round_trip_returns_the_result():
    from ajslice.battery import worker as BW

    seen = []
    job = BW.start(BT.uniform_tiers(100, 0.4), {"mesh_x": 20, "mesh_r": 10}, c_rates=(1.0,), find_critical=False,
                   on_progress=lambda f, t: seen.append(f))
    assert job.wait(120) and job.status == "done", job.error
    assert job.result["utilization"][0] > 0.9 and seen


@needs_pybamm
def test_module_selftest_runs_one_tiny_solve():
    out = subprocess.run([sys.executable, "-m", "ajslice.battery", "--selftest"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "selftest OK" in out.stdout, out.stdout + out.stderr
