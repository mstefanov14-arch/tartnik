"""
Blind QA (v1.0) — the calibration coupon's pad-pitch row (§3 C) and the joint coupon (§3 G6): files, sheet, map, fit
round trip, and the joint geometry itself (the two bodies of a joint never touch while the tongue prints).
"""
from __future__ import annotations

import csv
import io
import json

import numpy as np
import pytest

from ajslice.tests.blind.test_v10_common import cli, preset

pytest.importorskip("shapely")


# --------------------------------------------------------------------------- #
# coupon v1.0: the pitch row
# --------------------------------------------------------------------------- #
def test_coupon_has_the_pitch_row_40_to_100_at_1_and_4_layers():
    from ajslice.calibration import coupon, sheet_rows
    plan, feats = coupon(preset("300-NMC"))
    q = {(f.n, f.value) for f in feats if f.group == "pitch"}
    assert q == {(n, float(p)) for n in (1, 4) for p in (40, 50, 60, 80, 100)}
    rows = [r for r in sheet_rows(feats) if r["group"] == "pitch"]
    assert {r["measure"] for r in rows} >= {"dense"}
    # every pitch-row pad is really printed at its pitch and its layer count
    for f in feats:
        if f.group != "pitch":
            continue
        ks = sorted({pf.k for pf in plan.paths if pf.id.startswith(f.id + "_") or pf.id == f.id
                     or pf.id.split("_k")[0] == f.id})
        assert len(ks) == f.n, (f.id, ks)


def test_coupon_map_names_the_pitch_row(tmp_path):
    r = cli("gen", "coupon", "--nozzle", "300-LFP", "--out", tmp_path / "c")
    assert r.returncode == 0, r.stderr
    png = (tmp_path / "c" / "Calibration_Coupon_map.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    csv_text = (tmp_path / "c" / "Calibration_Coupon_measurements.csv").read_text(encoding="utf-8")
    assert sum(1 for ln in csv_text.splitlines() if ln.startswith("Q")) == 20


def _filled_pitch_sheet(feats, dense):
    from ajslice.calibration import sheet_rows
    rows = sheet_rows(feats)
    for r in rows:
        if r["group"] == "pitch" and r["measure"] == "dense":
            p = int(float(r["feature_id"][1:].split("x")[0]))
            r["measured"] = "yes" if dense(int(r["n_layers"]), p) else "no"
    return rows


def test_pitch_fit_round_trip_writes_pad_pitch_um_and_the_auto_pad_uses_it(tmp_path, monkeypatch):
    from ajslice.calibration import coupon, fit, preset_table
    plan, feats = coupon(preset("300-NMC"))
    rows = _filled_pitch_sheet(feats, lambda n, p: p <= (40 if n == 1 else 60))
    res = fit(rows)
    assert res.pad_pitch_by_layers == {1: 40.0, 4: 60.0}
    table = preset_table(res, "300-NMC", preset_id="QA-PITCH", ink="QA")
    assert table["presets"]["QA-PITCH"]["pad_pitch_um"] is not None
    p = tmp_path / "my_nozzles.json"
    p.write_text(json.dumps(table), encoding="utf-8")
    # v1.1 A5: the 4-layer pitch is the pitch of 4 stacked (unrotated) copies — rotated layers use the 1-layer pitch
    r = cli("gen", "pad", "--nozzle", "QA-PITCH", "--dia", "1", "--passes", "4", "--rotate", "0", "--out", tmp_path / "pad",
            env={"AJSLICE_NOZZLES": str(p)})
    assert r.returncode == 0, r.stderr
    # parent (2026-10-31): a 4-pass pad uses the pitch measured at 4 layers — QA's own m5 / the next test; this line
    # asserted the 1-layer value (`pad_pitch_um`, the fallback) before the m5 fix
    by = table["presets"]["QA-PITCH"]["pad_pitch_by_layers"]
    pitch = float(by.get("4", by.get(4)))
    assert f"auto pitch {pitch:.1f} um/rev" in (r.stdout + r.stderr)


def test_pitch_fit_keeps_the_layer_count_it_was_measured_at():
    """The pitch row is printed at 1 AND 4 layers because the dense pitch depends on the layer count (§3 C: pitch =
    printed width at N layers × (1 − overlap)).  A 4-layer pad must not be held to the 1-layer limit: the fitted
    preset has to carry the 4-layer answer too, and an auto pad of 4 passes must use it."""
    from ajslice.calibration import coupon, fit, preset_table
    from ajslice.generators import auto_pad_pitch
    from ajslice.model import ProcessProfile
    plan, feats = coupon(preset("300-NMC"))
    res = fit(_filled_pitch_sheet(feats, lambda n, p: p <= (40 if n == 1 else 60)))
    entry = preset_table(res, "300-NMC", preset_id="QA-PITCH2")["presets"]["QA-PITCH2"]
    fields = {k: v for k, v in entry.items() if k in ProcessProfile.__dataclass_fields__}
    prof = ProcessProfile(nozzle_um="QA-PITCH2", **{k: v for k, v in fields.items() if k != "nozzle_um"})
    info = auto_pad_pitch(1.0, 4, prof)
    assert info["pitch_mm"] * 1000.0 == pytest.approx(60.0, abs=0.5), info


# --------------------------------------------------------------------------- #
# the joint coupon
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def jc_out(tmp_path_factory):
    out = tmp_path_factory.mktemp("qa10_jc") / "jc"
    r = cli("gen", "joint-coupon", "--out", out)
    assert r.returncode == 0, r.stderr
    return out, r


def test_joint_coupon_cli_writes_lsp_sheet_and_map_on_300_lfp(jc_out):
    out, r = jc_out
    names = sorted(p.name for p in out.iterdir())
    assert "Joint_Coupon.lsp" in names and "Joint_Coupon_joint_measurements.csv" in names
    assert "Joint_Coupon_joint_map.png" in names
    lsp = (out / "Joint_Coupon.lsp").read_text(encoding="utf-8", errors="replace")
    assert "nozzle 300-LFP" in lsp                         # PLAN §2: the joint coupon uses 300-LFP by default
    assert (out / "Joint_Coupon_joint_map.png").read_bytes()[:4] == b"\x89PNG"


def test_joint_coupon_sweeps_angle_gap_and_strut_thickness(jc_out):
    out, _ = jc_out
    rows = list(csv.DictReader(io.StringIO((out / "Joint_Coupon_joint_measurements.csv").read_text("utf-8"))))
    joints = {(float(r["angle_deg"]), float(r["gap_um"]), int(r["struts"])) for r in rows if r["group"] == "joint"}
    assert {a for a, _, _ in joints} >= {55.0, 80.0}
    assert {g for _, g, _ in joints} >= {40.0, 120.0}
    assert {s for _, _, s in joints} >= {1, 3}
    assert any(r["group"] == "control" for r in rows)                  # plain two-body gaps
    assert {r["measure"] for r in rows if r["group"] == "joint"} >= {"gap_open", "arch_stood"}


def test_joint_fit_round_trip(jc_out):
    from ajslice.joint_coupon import fit_joint
    out, _ = jc_out
    rows = list(csv.DictReader(io.StringIO((out / "Joint_Coupon_joint_measurements.csv").read_text("utf-8"))))
    for r in rows:
        g = float(r["gap_um"])
        span = float(r["span_um"]) if r["span_um"] else None
        r["measured"] = {"gap_open": "yes" if g >= 60 else "no", "released": "yes",
                         "arch_stood": "yes" if (span or 0) <= 216.4 else "no"}.get(r["measure"], "")
    res = fit_joint(rows)
    assert res["joint_min_gap_um"] == pytest.approx(60.0)
    assert res["joint_max_span_um"] == pytest.approx(216.3, abs=0.05)


def test_joint_fit_has_a_command_line_route(jc_out, tmp_path):
    """The calibration coupon fits on the command line (calibrate-fit); the joint coupon's fit must have a route there
    too — at least calibrate-fit must not silently write a preset without the joint values from a joint sheet."""
    out, _ = jc_out
    rows = list(csv.DictReader(io.StringIO((out / "Joint_Coupon_joint_measurements.csv").read_text("utf-8"))))
    for r in rows:
        r["measured"] = "yes"
    p = tmp_path / "filled.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    r = cli("calibrate-fit", p, "--base", "300-LFP", "--id", "QA-J", "--out", tmp_path / "t.json")
    if r.returncode == 0:
        entry = json.loads((tmp_path / "t.json").read_text())["presets"]["QA-J"]
        assert entry.get("joint_min_gap_um") is not None, "calibrate-fit wrote a preset without the joint fit"


def test_joint_bodies_never_touch_while_the_tongue_prints():
    """Tongue and struts are separate bodies: at every layer, the gap between the tongue's bead and the nearest strut
    bead (printed widths at that height, the preset width table) stays > 0 for the gaps the coupon calls open-able
    (≥ the preset clearance)."""
    from shapely.geometry import LineString
    from ajslice.joint_coupon import joint_coupon
    prof = preset("300-LFP")
    plan, feats = joint_coupon(prof)
    clearance = prof.clearance_um
    for f in feats:
        if f.group != "joint" or f.gap_um < clearance:
            continue
        tongue = [pf for pf in plan.paths if pf.id.startswith(f.id + "t_k")]
        arch = [pf for pf in plan.paths if pf.id.startswith(f.id + "a_k") or pf.id.startswith(f.id + "b_k")]
        for t in tongue:
            w = prof.line_width_at_um(t.k + 1) / 1000.0
            tl = LineString(t.vertices).buffer(w / 2)
            for a in (p for p in arch if p.k == t.k):
                al = LineString(a.vertices).buffer(w / 2)
                assert tl.distance(al) > 0, (f.id, t.k, tl.distance(al))
