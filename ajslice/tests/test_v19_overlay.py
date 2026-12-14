"""
The as-printed overlay (1.9): a top view of any print registered on its design by the design's own spacing, and the
differences listed per design feature (`ajslice.calib_images.overlay`, `calibrate-images --overlay`).

SYNTHETIC images, drawn in the tests from a plan the program builds (a pillar grid whose columns lean by different
steps, plus one wall): a KNOWN scale, rotation and offset; one feature left out, one drawn wider, one extra deposit.
The registration must recover the transform, and the listing must name the missing, the widened and the extra one, at
two scales and at presets 300 and 300-LFP.  Further: two copies in one image, a part of the design, a repeating
pattern seen in part (said to be ambiguous, never forced), a `.lsp` the program wrote reads to the same features as
its plan, and the command line.

One test reads a real print image: only when $AJSLICE_PRINT_EVIDENCE names the evidence folder (skipped otherwise);
nothing derived from it is written into the repository.
"""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import numpy as np
import pytest

from ajslice import assumptions as AS
from ajslice.calib_images import overlay as OV
from ajslice.calib_images import synth
from ajslice.calib_images.scale import image_from_array
from ajslice.calib_images.types import Registration
from ajslice.generators import pillar_grid
from ajslice.model import PathFeature, ProcessProfile

PRESETS = [pytest.param("300-LFP", id="300-LFP"), pytest.param(300, id="300")]

#: drawn (truth) footprint widths, µm (synthetic)
COLUMN_UM, WIDE_UM, PATH_UM, EXTRA_UM = 70.0, 120.0, 60.0, 90.0
MISSING, WIDE = "C2R1", "C1R2"
EXTRA_AT_MM = (0.2, 0.2)                       # between grid points, inside the design area
#: one leaning column drawn with a thin tail beyond its tip (half its width, this long, µm): the deposit is not
#: symmetric about its centre, and its base must still be read at its rear end
TAIL, TAIL_UM = "C3R0", 80.0


def _plan(preset, name="SYNTH_overlay", cols=(0.0, 0.001, 0.002, 0.003), rows=3, layers=60, cell=0.4, wall=True):
    prof = ProcessProfile.from_nozzle(preset)
    plan = pillar_grid(prof, layers, cell, rows, col_dx_mm=list(cols), name=name)
    if wall:
        for k in range(10):
            plan.paths.append(PathFeature(k, "wall", [(0.0, -0.4), (0.8, -0.4)], [0.0, 0.0], layer_name="WALL",
                                          id=f"wall_k{k}"))
    return plan


def _render(fm, *, um_per_px, rotation_deg, offset_px, size, skip=(), widths=None, extras=(), shifts=((0.0, 0.0),),
            seed=1, tails=None):
    """Pixels of a top view of the feature map drawn through a known similarity (design mm → px), each copy shifted by
    one of `shifts` (mm); columns as capsules from base to tip, paths along their centre lines, extras as discs."""
    rng = np.random.default_rng(seed)
    H, W = size
    s = 1000.0 / um_per_px
    truth = Registration("top", s, rotation_deg, offset_px)
    cov = np.zeros((H, W), np.float32)
    widths = widths or {}

    def stamp(p0, p1, w_um):
        wpx = w_um / um_per_px
        r0 = int(max(0, min(p0[1], p1[1]) - wpx - 3)); r1 = int(min(H, max(p0[1], p1[1]) + wpx + 4))
        c0 = int(max(0, min(p0[0], p1[0]) - wpx - 3)); c1 = int(min(W, max(p0[0], p1[0]) + wpx + 4))
        if r1 <= r0 or c1 <= c0:
            return
        Y, X = np.mgrid[r0:r1, c0:c1].astype(np.float32)
        cov[r0:r1, c0:c1] = np.maximum(cov[r0:r1, c0:c1], synth._capsule_cov(X, Y, p0, p1, wpx))

    for sx, sy in shifts:
        def to_px(xy):
            return truth.to_image(np.array([xy[0] + sx, xy[1] + sy], float))
        for f in fm.features:
            if f.id in skip:
                continue
            if f.group == "column":
                pl = f.paths_mm[0] if f.paths_mm else [f.xy_mm, f.xy_mm]
                w = widths.get(f.id, COLUMN_UM)
                stamp(to_px(pl[0]), to_px(pl[-1]), w)
                if tails and f.id in tails and f.paths_mm:
                    (x0, y0), (x1, y1) = pl[0], pl[-1]
                    L = math.hypot(x1 - x0, y1 - y0)
                    end = (x1 + (x1 - x0) / L * tails[f.id] / 1000.0, y1 + (y1 - y0) / L * tails[f.id] / 1000.0)
                    stamp(to_px(pl[-1]), to_px(end), 0.5 * w)
            else:
                for pl in f.paths_mm:
                    for a, b in zip(pl, pl[1:]):
                        stamp(to_px(a), to_px(b), widths.get(f.id, PATH_UM))
        for xy, d in extras:
            c = to_px(xy)
            stamp(c, c, d)
    px = synth._finish(cov, rng, 1.0, 0.015, None)
    return px, truth


def _centred(um_per_px, rotation_deg, size, centre_mm=(0.69, 0.2)) -> tuple:
    """The offset (px) that puts the design point `centre_mm` at the middle of an image of `size` (H, W)."""
    probe = Registration("top", 1000.0 / um_per_px, rotation_deg, (0.0, 0.0))
    c = probe.to_image(np.asarray(centre_mm, float))
    return (size[1] / 2.0 - float(c[0]), size[0] / 2.0 - float(c[1]))


def _run(preset, um_per_px, rotation_deg, seed=1):
    plan = _plan(preset)
    fm = OV.plan_map(plan)
    n = int(2.0 * 1000.0 / um_per_px + 120)
    size = (n, n + 40)
    px, truth = _render(fm, um_per_px=um_per_px, rotation_deg=rotation_deg,
                        offset_px=_centred(um_per_px, rotation_deg, size), size=size, skip=(MISSING,),
                        widths={WIDE: WIDE_UM}, extras=[(EXTRA_AT_MM, EXTRA_UM)], seed=seed,
                        tails={TAIL: TAIL_UM})
    img = image_from_array(px, "SYNTH_overlay.png")
    # the given scale is 2 % off (a scale bar's error): the design's spacing sets the scale used
    res = OV.as_printed_overlay(img, plan, profile=preset, um_per_px=um_per_px * 1.02)
    return plan, fm, truth, res


CASES = [pytest.param("300-LFP", 4.0, 23.0, id="300-LFP-4um"), pytest.param(300, 7.0, -141.0, id="300-7um"),
         pytest.param("300-LFP", 7.0, 97.0, id="300-LFP-7um"), pytest.param(300, 4.0, -12.0, id="300-4um")]


@pytest.mark.tier0
@pytest.mark.parametrize("preset,um,rot", CASES)
def test_synthetic_registration_recovers_the_transform_and_lists_the_differences(preset, um, rot):
    plan, fm, truth, res = _run(preset, um, rot)
    assert len(res.copies) == 1, res.notes
    cf = res.copies[0]
    reg = cf.registration
    # the transform (ours, against the drawn truth)
    assert reg.scale_px_per_mm == pytest.approx(truth.scale_px_per_mm, rel=0.005)
    assert abs((reg.rotation_deg - rot + 180.0) % 360.0 - 180.0) < 0.3
    err = max(float(np.linalg.norm(reg.to_image(np.asarray(f.xy_mm)) - truth.to_image(np.asarray(f.xy_mm))))
              for f in fm.features)
    assert err < 1.5, err
    assert cf.rms_um < 1.5 * um
    # the given scale is the cross-check, 2 % off
    assert any("cross-check (+2." in n or "cross-check (+1.9" in n for n in res.notes), res.notes
    rows = {r["feature_id"]: r for r in res.rows if r["kind"] == "feature"}
    assert set(rows) == {f.id for f in fm.features}
    # the left-out feature is missing; every other one is found
    assert rows[MISSING]["status"] == "missing"
    assert all(r["status"] == "found" for k, r in rows.items() if k != MISSING), \
        {k: r["status"] for k, r in rows.items()}
    # widths at half depth: the widened column against the others, and against the drawn bead
    assert rows[WIDE]["width_um"] == pytest.approx(WIDE_UM, rel=0.1)
    others = [r["width_um"] for k, r in rows.items() if r["group"] == "column" and k not in (MISSING, WIDE)]
    assert np.median(others) == pytest.approx(COLUMN_UM, rel=0.1)
    assert rows["WALL"]["width_um"] == pytest.approx(PATH_UM, rel=0.15)
    for r in rows.values():
        if r["status"] == "found":
            assert r["width_minus_bead_um"] == pytest.approx(r["width_um"] - r["drawn_bead_um"], abs=0.11)
            assert r["offset_um"] < 3.0 * um and r["offset_unc_um"] > 0
            assert r["source_image"] == "SYNTH_overlay.png" and r["registration_rms_um"] is not None
    # shapes, and the trail of the leaning columns against the drawn step × layers
    assert rows["C0R0"]["shape"] == "disc" and rows["C3R0"]["shape"] == "streak"
    for k, r in rows.items():
        if r["status"] == "found" and r.get("drawn_travel_um") and k != TAIL:
            assert r["trail_ratio"] == pytest.approx(1.0, abs=0.12), (k, r)
    # the tailed column: its base is still read at its rear end; its trail is longer than drawn by about the tail
    assert rows[TAIL]["offset_um"] < 3.0 * um, rows[TAIL]
    assert rows[TAIL]["trail_um"] > rows[TAIL]["drawn_travel_um"] + 0.5 * TAIL_UM
    assert rows["C0R0"].get("arc_diameter_um") == pytest.approx(plan.profile.arc_diameter_um, abs=0.1)
    # the extra deposit, with its size, inside the design area
    ex = [r for r in res.rows if r["kind"] == "extra" and r["copy"] == 1]
    assert len(ex) == 1, ex
    assert ex[0]["width_um"] == pytest.approx(EXTRA_UM, rel=0.15)
    xy = reg.to_design(np.array([ex[0]["image_x_px"], ex[0]["image_y_px"]]))
    assert math.dist(xy, EXTRA_AT_MM) < 0.02
    # identical rows: the image cannot tell the design from its mirror image, and says so
    assert any("mirror image" in a for a in cf.ambiguous)
    text = "\n".join(OV.summary_lines(res))
    assert "registered on" in text and "residual" in text and "extras: 1 deposit(s) inside" in text


@pytest.mark.tier0
def test_two_copies_in_one_image_are_both_registered_and_listed():
    plan = _plan("300-LFP")
    fm = OV.plan_map(plan)
    um = 7.0
    px, truth = _render(fm, um_per_px=um, rotation_deg=8.0, offset_px=(160.0, 300.0), size=(560, 820),
                        shifts=((0.0, 0.0), (2.4, -0.5)))
    res = OV.as_printed_overlay(image_from_array(px, "SYNTH_two.png"), plan, um_per_px=um)
    assert len(res.copies) == 2, res.notes
    assert any("2 copies" in n for n in res.notes)
    for cf in res.copies:
        assert cf.n_registered == cf.n_features == len(fm.features)
        rows = [r for r in res.rows if r["kind"] == "feature" and r["copy"] == cf.number]
        assert all(r["status"] == "found" for r in rows)
    # copy 1 is the upper one in the image
    c1, c2 = (cf.registration.to_image(np.asarray(fm.features[0].xy_mm)) for cf in res.copies)
    assert c1[1] < c2[1]


@pytest.mark.tier0
def test_part_of_the_design_lists_the_rest_as_outside_the_image():
    plan = _plan(300)
    fm = OV.plan_map(plan)
    um = 5.0
    px, truth = _render(fm, um_per_px=um, rotation_deg=0.0, offset_px=(120.0, 420.0), size=(560, 560))
    # cut the image so that column C3 (x = 1.2 mm → px 360 + its trail) is out of the frame
    cut = int(truth.to_image(np.array([1.0, 0.0]))[0])
    img = image_from_array(np.ascontiguousarray(px[:, :cut]), "SYNTH_part.png")
    res = OV.as_printed_overlay(img, plan, um_per_px=um)
    assert len(res.copies) == 1
    rows = {r["feature_id"]: r for r in res.rows if r["kind"] == "feature"}
    assert all(rows[f"C3R{j}"]["status"] == "outside" for j in range(3))
    assert all(rows[f"C{i}R{j}"]["status"] == "found" for i in range(3) for j in range(3))
    text = "\n".join(OV.summary_lines(res))
    assert "(part of the design)" in text and "in the image: C0, C1, C2, WALL (all); outside: C3" in text, text


@pytest.mark.tier0
def test_a_repeating_pattern_seen_in_part_is_ambiguous_not_forced():
    plan = _plan(300, cols=(0.0,) * 6, rows=6, cell=0.4, wall=False)
    fm = OV.plan_map(plan)
    um = 5.0
    px, truth = _render(fm, um_per_px=um, rotation_deg=0.0, offset_px=(-300.0, 700.0), size=(420, 420))
    res = OV.as_printed_overlay(image_from_array(px, "SYNTH_repeat.png"), plan, um_per_px=um)
    assert len(res.copies) == 1
    cf = res.copies[0]
    assert any("shifted by one of its own steps" in a for a in cf.ambiguous), cf.ambiguous
    assert "ambiguous:" in "\n".join(OV.summary_lines(res))


@pytest.mark.tier0
@pytest.mark.parametrize("preset", PRESETS)
def test_a_written_lsp_reads_to_the_features_of_its_plan(preset, tmp_path):
    from ajslice.lisp import emit_lisp
    plan = _plan(preset, name="SYNTH_overlay_lsp")
    res = emit_lisp(plan, tmp_path)
    a, b = OV.plan_map(plan), OV.plan_map(Path(res.path))
    assert b.kind == "plan" and [f.id for f in a.features] == [f.id for f in b.features]
    for fa, fb in zip(a.features, b.features):
        assert fa.group == fb.group and fa.n_layers == fb.n_layers
        assert fb.xy_mm == pytest.approx(fa.xy_mm, abs=1e-5)
        if fa.group == "column":
            assert fb.radius_mm == pytest.approx(fa.radius_mm, abs=1e-6)
            assert OV.column_travel_mm(fb) == pytest.approx(OV.column_travel_mm(fa), abs=1e-5)
    assert {OV.series_of(f) for f in b.features} == {"C0", "C1", "C2", "C3", "WALL"}
    assert OV.header_preset(res.path) == str(preset)


@pytest.mark.tier0
def test_the_thresholds_are_registered_assumptions():
    names = {(a.module, a.name) for a in AS.all_assumptions()}
    for n in OV.thresholds():
        assert ("ajslice.calib_images.overlay", n) in names, n
    for n in ("PLAN_FOOTPRINT_LW", "PLAN_LENGTH_SLACK"):
        assert ("ajslice.calib_images.layout", n) in names, n
    a = AS.find("FOUND_TOL_LW", "ajslice.calib_images.overlay")
    assert "[ASSUMED]" in a.source and a.value() == OV.FOUND_TOL_LW


@pytest.mark.tier0
def test_command_line_writes_the_overlay_and_refuses_the_image_folder(tmp_path):
    from PIL import Image as PILImage
    from ajslice.cli import main
    from ajslice.lisp import emit_lisp
    plan = _plan(300, name="SYNTH_overlay_cli")
    lsp = emit_lisp(plan, tmp_path / "design").path
    fm = OV.plan_map(plan)
    px, _ = _render(fm, um_per_px=6.0, rotation_deg=-30.0, offset_px=(200.0, 330.0), size=(480, 520))
    (tmp_path / "img").mkdir()
    ip = tmp_path / "img" / "SYNTH_cli.png"
    PILImage.fromarray(px).save(ip)
    before = sorted(p.name for p in (tmp_path / "img").iterdir())
    assert main(["calibrate-images", "--overlay", str(ip), "--plan", str(lsp), "--um-per-px", "6",
                 "--out", str(tmp_path / "img" / "out")]) == 2
    assert sorted(p.name for p in (tmp_path / "img").iterdir()) == before
    out = tmp_path / "processed"
    assert main(["calibrate-images", "--overlay", str(ip), "--plan", str(lsp), "--um-per-px", "6",
                 "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {"overlay.png", "differences.csv", "summary.txt", "provenance.json"}
    rows = list(csv.DictReader((out / "differences.csv").open(encoding="utf-8")))
    assert {r["status"] for r in rows if r["kind"] == "feature"} == {"found"}
    assert main(["calibrate-images", "--overlay", str(ip), "--plan", str(lsp), "--um-per-px", "6",
                 "--out", str(out)]) == 2                  # differences.csv exists: --overwrite needed
    assert main(["calibrate-images", "--overlay", str(ip), "--um-per-px", "6", "--out", str(out)]) == 2


# --------------------------------------------------------------------------- #
# one real print image (read only; skipped unless the evidence folder is named)
# --------------------------------------------------------------------------- #
def _evidence(*parts) -> Path:
    root = os.environ.get("AJSLICE_PRINT_EVIDENCE")
    if not root:
        pytest.skip("AJSLICE_PRINT_EVIDENCE is not set (real print images stay outside the repository)")
    p = Path(root, *parts)
    if not p.is_file():
        pytest.skip(f"{p.name} is not in the evidence folder")
    return p


@pytest.mark.slow
def test_real_overview_of_two_copies_registers_and_lists_what_the_notes_saw():
    """The 2026-12-08 overview: two copies of a 9 × 5 sweep (one vertical column, eight leaning ones, 650 µm pitch).
    Seen in that print's notes: both copies on the disc, only the vertical column built pillars (compact discs from
    above), the leaning columns are streaks whose length follows the drawn step."""
    img = _evidence("top_2026-12-08", "overview.jpg")
    lsp = _evidence("top_2026-12-08", "design.lsp")
    res = OV.as_printed_overlay(img, lsp, bar_um=2000.0)
    assert len(res.copies) == 2, res.notes
    for cf in res.copies:
        assert cf.n_features == 45 and cf.n_registered >= 40
        assert cf.rms_um < 15.0
        assert abs(cf.registration.um_per_px / res.scale_given.um_per_px - 1.0) < 0.05
        rows = [r for r in res.rows if r["kind"] == "feature" and r["copy"] == cf.number]
        found = [r for r in rows if r["status"] == "found"]
        assert len(found) >= 40
        c0 = [r for r in found if r["series"] == "C0"]
        assert len(c0) >= 3 and sum(r["shape"] == "disc" for r in c0) >= 3
        lean = [r for r in found if r["series"] != "C0"]
        assert len(lean) >= 36 and all(r["shape"] == "streak" for r in lean)
        tf = OV.trail_fit(res, cf.number)
        assert tf is not None and 70.0 <= tf["layers"] <= 110.0
