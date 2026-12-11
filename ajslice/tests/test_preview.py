"""Tests for ajslice.preview — frames are in-memory, save() is the only writer."""
from __future__ import annotations

import io
import math

import numpy as np
import pytest

from ajslice.generators import pad_2d, pillar_grid, wavy_wall
from ajslice.model import ProcessProfile
from ajslice.preview import LayerSweep, bulge_arc_points, path_polyline, plan_bounds
from ajslice.preview.frames import STATUS_COLOR, column_status, index_flags
from ajslice.rules.constraints import run_all_checks

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(scope="module")
def profile() -> ProcessProfile:
    return ProcessProfile.from_nozzle(300)


@pytest.fixture(scope="module")
def wavy_plan(profile):
    plan = wavy_wall(4.0, 20, profile)
    run_all_checks(plan)
    return plan


@pytest.fixture(scope="module")
def grid_plan(profile):
    # 90° ok, 70° ok, 35° must FAIL at crit 40°
    plan = pillar_grid(profile, layers=30, cell_gap_mm=0.15, rows=2, col_angles_deg=[90.0, 70.0, 35.0])
    run_all_checks(plan)
    return plan


# ----------------------------------------------------------------- bulge math
def test_bulge_semicircle_passes_through_midpoint():
    pts = bulge_arc_points((-1.0, 0.0), (1.0, 0.0), 1.0)
    assert pts.shape[0] >= 2 * 12 + 1                 # 180° → 24 segments at 12/90°
    mid = pts[len(pts) // 2]
    assert np.allclose(mid, (0.0, -1.0), atol=1e-6)    # CCW from (-1,0) to (1,0) dips below
    assert np.allclose(pts[0], (-1.0, 0.0)) and np.allclose(pts[-1], (1.0, 0.0))
    # every sample lies on the unit circle
    assert np.allclose(np.hypot(pts[:, 0], pts[:, 1]), 1.0, atol=1e-9)


def test_bulge_sign_flips_side():
    pts = bulge_arc_points((-1.0, 0.0), (1.0, 0.0), -1.0)
    assert np.allclose(pts[len(pts) // 2], (0.0, 1.0), atol=1e-6)


def test_zero_bulge_is_straight():
    pts = bulge_arc_points((0.0, 0.0), (3.0, 4.0), 0.0)
    assert pts.shape == (2, 2)


def test_closed_outline_expands_to_full_circle(profile):
    plan = pad_2d(4.0, 1, profile)
    outline = next(p for p in plan.paths if p.kind == "outline")
    pts = path_polyline(outline)
    assert np.allclose(np.hypot(pts[:, 0], pts[:, 1]), 2.0, atol=1e-9)
    assert pts.shape[0] >= 48                          # two semicircles


# ------------------------------------------------------------------- bounds
def test_plan_bounds_square_window(grid_plan, wavy_plan):
    xmin, xmax, ymin, ymax = plan_bounds(grid_plan)
    assert math.isclose(xmax - xmin, ymax - ymin)
    assert xmin < 0.0 and xmax > 0.15                  # cells at 0 and 0.15 mm (+ drift)
    b = plan_bounds(wavy_plan)
    assert b[0] <= -2.0 and b[1] >= 2.0                # 4 mm wall


# ------------------------------------------------------------------- frames
def test_frame_is_png_and_in_memory(wavy_plan, grid_plan, tmp_path):
    assert list(tmp_path.iterdir()) == []
    for plan in (wavy_plan, grid_plan):
        sweep = LayerSweep(plan, size_px=(400, 400))
        b = sweep.frame(0)
        assert isinstance(b, bytes) and b.startswith(PNG_MAGIC)
        from PIL import Image
        im = Image.open(io.BytesIO(b))
        assert im.size == (400, 400)
    assert list(tmp_path.iterdir()) == []              # nothing written


def test_frames_generator_and_range(grid_plan):
    sweep = LayerSweep(grid_plan, size_px=(300, 300))
    out = list(sweep.frames(step=10))
    assert len(out) == 3                               # k = 0, 10, 20 of 30
    assert all(f.startswith(PNG_MAGIC) for f in out)
    with pytest.raises(IndexError):
        sweep.frame(grid_plan.n_layers)


def test_contact_sheet(grid_plan, wavy_plan):
    sweep = LayerSweep(grid_plan, size_px=(300, 300))
    b = sweep.contact_sheet(n=6, thumb_px=120, cols=3)
    assert b.startswith(PNG_MAGIC)
    from PIL import Image
    im = Image.open(io.BytesIO(b))
    assert im.size[0] == 3 * 120 and im.size[1] > 2 * 120
    assert sweep.sheet_layers(6) == [0, 6, 12, 17, 23, 29]
    # single-layer plan degrades to one thumb
    assert LayerSweep(wavy_plan).sheet_layers(12) == [0]
    assert LayerSweep(wavy_plan).contact_sheet(12, thumb_px=100).startswith(PNG_MAGIC)


def test_save_png_writes_only_on_request(grid_plan, tmp_path):
    folder = tmp_path / "sweep"
    sweep = LayerSweep(grid_plan, size_px=(300, 300))
    _ = sweep.frame(3)
    _ = sweep.contact_sheet(4, thumb_px=100)
    assert not folder.exists()                         # frames/sheet never touched disk
    rep = sweep.save(folder, fmt="png", step=5)
    assert rep.format == "png"
    files = sorted(folder.glob("*.png"))
    assert len(files) == 6 == rep.n_files              # k = 0,5,...,25
    assert files[0].name == f"{grid_plan.name}_k0000.png"
    assert files[0].read_bytes().startswith(PNG_MAGIC)


def test_save_movie_falls_back_or_writes_mp4(grid_plan, tmp_path, monkeypatch):
    folder = tmp_path / "movie"
    sweep = LayerSweep(grid_plan, size_px=(200, 200))
    rep = sweep.save(folder, fmt="mp4", step=10, fps=5)
    assert rep.n_files == 1 and rep.files[0].exists() and rep.files[0].stat().st_size > 0
    assert rep.format in ("mp4", "gif")
    # force the no-ffmpeg path → animated GIF with a note
    import ajslice.preview.frames as fr
    monkeypatch.setattr(fr.shutil, "which", lambda _: None)
    rep2 = sweep.save(tmp_path / "gif", fmt="mp4", step=10)
    assert rep2.format == "gif" and "ffmpeg" in rep2.note.lower()
    assert rep2.files[0].read_bytes()[:6] in (b"GIF87a", b"GIF89a")


# ---------------------------------------------------------------- colouring
def test_column_status_from_flags(grid_plan, profile):
    idx = index_flags(grid_plan)
    by_id = {c.id: c for c in grid_plan.columns}
    assert column_status(by_id["C2R0"], 5, idx) == "fail"          # 35° < 40°
    assert column_status(by_id["C0R0"], 5, idx) == "ok"            # vertical
    assert column_status(by_id["C2R0"], None, idx, profile.critical_angle_deg) == "fail"
    assert set(STATUS_COLOR) == {"ok", "warn", "fail"}


def _mid_lean_plan(profile):
    """One vertical column that leans 30° (< 40°) on layers 11–20 only: per-step ANGLE flags at k 11–20, and
    rules.check_columns also puts the summary "ANGLE" in c.flags."""
    plan = pillar_grid(profile, layers=30, cell_gap_mm=0.5, rows=1, col_angles_deg=[90.0], name="MidLean")
    c = plan.columns[0]
    step = profile.layer_height_mm / math.tan(math.radians(30.0))
    dx, new = 0.0, []
    for (k, x0, y0) in c.centers:
        if 11 <= k <= 20:
            dx += step
        new.append((k, x0 + dx, y0))
    c.centers = new
    run_all_checks(plan)
    assert "ANGLE" in c.flags and sorted(f.k for f in plan.flags if f.code == "ANGLE") == list(range(11, 21))
    return plan


def test_column_red_only_on_its_failing_layers(profile):
    """U-F1 (blind v0.3, 3.5): the column is FAIL on k 11–20 and ok on its printable layers — in the
    status helper, in the layer frame and in the 3D plan view (whose FAIL segments span z of k 10–20:
    the step k-1 → k takes the status of layer k)."""
    from ajslice.preview import plan_figure_3d
    plan = _mid_lean_plan(profile)
    c, idx = plan.columns[0], index_flags(plan)
    # 2026-12-03 (1.8 F2, design rule, triage item 4): a drop column's step past the allowed step is a warning while the
    # column over the last 2-5 layers stays within the angle (RULES P-4, as any section): the lean's first three steps
    # (k 11-13, 1.46 allowed steps each, the vertical column below them) are WARN, k 14-20 FAIL (was FAIL on 11-20)
    assert [k for k in range(30) if column_status(c, k, idx) == "fail"] == list(range(14, 21))
    assert [k for k in range(30) if column_status(c, k, idx) == "warn"] == [11, 12, 13]
    assert column_status(c, None, idx) == "fail"                     # the whole column still has a FAIL
    red = tuple(int(STATUS_COLOR["fail"][i:i + 2], 16) for i in (1, 3, 5))
    green = tuple(int(STATUS_COLOR["ok"][i:i + 2], 16) for i in (1, 3, 5))
    from PIL import Image

    def count(png, rgb):
        a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
        return int((np.abs(a - np.array(rgb)).sum(axis=2) < 30).sum())
    sw = LayerSweep(plan, size_px=(300, 300))
    ok_png, fail_png = sw.frame(5), sw.frame(15)
    # the legend's FAIL marker is on every frame; the deposit is what differs
    assert count(ok_png, green) > count(fail_png, green) + 50       # printable layer: the deposit is green
    assert count(fail_png, red) > count(ok_png, red) + 50           # failing layer: red deposit (+ ×, label)
    fig = plan_figure_3d(plan)
    by = {t.name: t for t in fig.data if t.name}
    zf = [z for z in by["column, FAIL layers"].z if z is not None]
    zo = [z for z in by["column ok"].z if z is not None]
    dz = profile.layer_height_mm
    assert min(zf) == pytest.approx(13 * dz) and max(zf) == pytest.approx(20 * dz)   # 2026-12-03 (F2): was 10 * dz
    assert min(zo) == pytest.approx(0.0) and max(zo) == pytest.approx(c.centers[-1][0] * dz)


def test_whole_column_angle_summary_only_without_per_step_flags(profile):
    """A v0.1-style plan whose column has only the summary c.flags = ["ANGLE"] (no per-step flags) is still
    drawn FAIL on every layer — there is nothing finer to go by."""
    plan = _mid_lean_plan(profile)
    plan.flags = [f for f in plan.flags if f.code != "ANGLE"]
    c, idx = plan.columns[0], index_flags(plan)
    assert all(column_status(c, k, idx) == "fail" for k in (0, 5, 15, 29))


def test_empty_plan_raises(profile):
    from ajslice.model import BuildPlan
    sweep = LayerSweep(BuildPlan(name="empty", profile=profile))
    with pytest.raises(ValueError):
        sweep.frame(0)


def test_plan_figure_3d_and_mesh_figure(grid_plan, wavy_plan):
    from ajslice.preview import mesh_figure, plan_figure_3d
    fig = plan_figure_3d(grid_plan)
    names = {d.name or "" for d in fig.data}
    assert any("FAIL" in n for n in names) and any("ok" in n for n in names)
    fig2 = plan_figure_3d(wavy_plan)
    assert any("wall" in (d.name or "") for d in fig2.data)

    class _M:                                           # minimal trimesh stand-in: a tetrahedron
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    fig3 = mesh_figure(_M(), face_mask=np.array([True, False, False, False]), title="tet")
    assert fig3.data[0].type == "mesh3d" and "25.0%" in fig3.layout.title.text


# ------------------------------------------------- v0.2: pairwise flags + area fraction
def test_feature_ids_colour_both_columns_and_any_code(profile):
    """Pairwise flags (CLEARANCE, CONVERGE) name both columns in Flag.feature_ids; a
    mesh-level code (OVERHANG) with no ids colours nothing and never breaks the sweep."""
    from ajslice.model import Flag, Severity
    plan = pillar_grid(profile, layers=10, cell_gap_mm=0.5, rows=1, col_angles_deg=[90.0, 90.0, 90.0])
    run_all_checks(plan)
    ids = [c.id for c in plan.columns]
    plan.flags = [f for f in plan.flags if f.severity != Severity.FAIL]
    plan.flags.append(Flag(Severity.WARN, "CONVERGE", "columns on a collision course", k=4,
                           xy_mm=(0.25, 0.0), feature_ids=(ids[0], ids[1])))
    plan.flags.append(Flag(Severity.FAIL, "OVERHANG", "17 % of the surface below 40°", k=0))
    idx = index_flags(plan)
    assert idx[ids[0]][4] == Severity.WARN and idx[ids[1]][4] == Severity.WARN
    assert ids[2] not in idx or 4 not in idx[ids[2]]
    assert column_status(plan.columns[0], 4, idx) == "warn"
    assert column_status(plan.columns[2], 4, idx) == "ok"
    png = LayerSweep(plan, size_px=(300, 300)).frame(4)
    assert png[:8] == PNG_MAGIC


def test_mesh_figure_quotes_area_fraction_and_has_colour_key():
    from ajslice.preview import mesh_figure

    class _M:
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    fig = mesh_figure(_M(), face_mask=np.array([True, False, False, False]), area_fraction=0.1734,
                      critical_deg=40.0)
    assert "17.34% of surface area below 40°" in fig.layout.title.text
    names = [d.name for d in fig.data if d.type == "scatter3d"]
    assert any("overhang" in n for n in names) and any("supported" in n for n in names)


def test_support_flag_colours_the_named_path(profile):
    """SUPPORT (addendum R2: any angled build obeys the pillar drop spacing) is rendered like any
    other code; a path named in feature_id is drawn in the status colour at its layer."""
    from ajslice.model import Flag, Severity
    from ajslice.preview.frames import path_status
    plan = wavy_wall(4.0, 1, profile)
    run_all_checks(plan)
    pf = next(p for p in plan.paths if p.id)
    plan.flags.append(Flag(Severity.FAIL, "SUPPORT", "step leans below critical", k=pf.k,
                           xy_mm=pf.vertices[0], feature_id=pf.id))
    idx = index_flags(plan)
    assert path_status(pf, idx) == "fail"
    others = [p for p in plan.paths if p.id and p.id != pf.id]
    assert all(path_status(p, idx) == "ok" for p in others)
    assert LayerSweep(plan, size_px=(300, 300)).frame(pf.k)[:8] == PNG_MAGIC


# ------------------------------------------------- v0.3: strip, thumbnail, labels, bands
def test_status_strip_bins_keep_a_single_failing_layer():
    """30,261 layers (the as-loaded size of a 60.5 mm model at 2 µm) on a 900 px strip: a single FAIL
    layer must still colour its bin (each bin shows its WORST layer)."""
    from ajslice.preview.frames import status_ranks, status_strip_png, strip_bins
    n = 30_261
    sev = ["ok"] * n
    sev[12_345] = "fail"
    sev[20_000:20_010] = ["warn"] * 10
    ranks = status_ranks(sev)
    bins = strip_bins(ranks, 900)
    assert len(bins) == 900 and int((bins == 2).sum()) == 1 and int((bins == 1).sum()) >= 1
    assert int(bins.max()) == 2
    # fewer layers than pixels → one cell per layer
    assert list(strip_bins(status_ranks(["ok", "warn", "fail"]), 900)) == [0, 1, 2]
    # LayerStatus objects (contract) and missing layers (−1 = no status reported)
    from ajslice.progress import LayerStatus
    r = status_ranks([LayerStatus(k=0, z_mm=0.001, severity="info"), LayerStatus(k=2, z_mm=0.005, severity="fail")])
    assert list(r) == [0, -1, 2]
    png = status_strip_png(sev, n, width_px=900, marker_k=12_345)
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert("RGB")
    assert png[:8] == PNG_MAGIC and im.size[0] == 900
    x = int((12_345 + 0.5) / n * 900)
    reds = [im.getpixel((xx, 12)) for xx in range(x - 3, x + 4)]
    assert any(p == (255, 255, 255) for p in reds)                 # the white marker on the layer shown


def test_polygons_thumbnail_in_memory(tmp_path):
    from shapely.geometry import Point, Polygon
    from ajslice.preview.frames import polygons_png
    ring = Point(0, 0).buffer(0.2).difference(Point(0, 0).buffer(0.1))
    png = polygons_png([ring, Polygon([(0.3, 0.3), (0.4, 0.3), (0.4, 0.4)])], size_px=200,
                       bounds=(-0.5, 0.5, -0.5, 0.5), title="k=12")
    from PIL import Image
    assert png[:8] == PNG_MAGIC and Image.open(io.BytesIO(png)).size == (200, 200)
    assert polygons_png([], size_px=120)[:8] == PNG_MAGIC              # an empty layer still draws
    assert list(tmp_path.iterdir()) == []


def test_frame_marks_flags_with_their_code_and_title_carries_the_layer_status(profile):
    from ajslice.model import Flag, Severity
    from ajslice.progress import LayerStatus
    plan = pillar_grid(profile, layers=10, cell_gap_mm=0.5, rows=1, col_angles_deg=[90.0, 90.0])
    run_all_checks(plan)
    plan.flags = [f for f in plan.flags if f.severity == Severity.INFO]
    cid = plan.columns[0].id
    plan.flags += [Flag(Severity.FAIL, "SUPPORT", "step too far", k=4, feature_id=cid),
                   Flag(Severity.WARN, "CLEARANCE", "gap", k=4, xy_mm=(0.25, 0.0)),
                   Flag(Severity.FAIL, "OVERHANG", "mesh", k=6, xy_mm=(0.0, 0.1))]
    sw = LayerSweep(plan, size_px=(300, 300))
    assert sw.layer_verdict(4) == ("fail", ("SUPPORT", "CLEARANCE")) and sw.layer_verdict(5) == ("ok", ())
    assert sw._feature_xy(plan.flags[-3], 4) == plan.columns[0].center_at(4)   # no xy → at the column
    assert column_status(plan.columns[0], 4, index_flags(plan)) == "fail"         # any code colours it
    assert sw.frame(4)[:8] == PNG_MAGIC and sw.frame(6)[:8] == PNG_MAGIC
    # with the pipeline's per-layer status (FULL slice) the title follows it
    st = [LayerStatus(k=k, z_mm=k * 0.002, severity="fail" if k == 5 else "ok", codes=("ANGLE",) if k == 5 else ())
          for k in range(10)]
    sw2 = LayerSweep(plan, size_px=(300, 300), layer_status=st)
    assert sw2.layer_verdict(5) == ("fail", ("ANGLE",)) and sw2.layer_verdict(4) == ("ok", ())
    assert sw2.contact_sheet(4, thumb_px=100)[:8] == PNG_MAGIC


def test_plan_figure_3d_draws_failure_ranges_as_bands(grid_plan, wavy_plan):
    from ajslice.preview import plan_figure_3d
    from ajslice.progress import FailureRange, LayerStatus
    rg = [FailureRange(k0=5, k1=9, z0_mm=0.011, z1_mm=0.019, severity="fail", codes=("ANGLE",), n_layers=5),
          FailureRange(k0=20, k1=20, z0_mm=0.041, z1_mm=0.041, severity="warn", codes=("CLEARANCE",), n_layers=1),
          FailureRange(k0=25, k1=26, z0_mm=0.051, z1_mm=0.053, severity="fail", codes=("ANGLE",), n_layers=2)]
    fig = plan_figure_3d(grid_plan, failure_ranges=rg)
    ruler = {d.name: d for d in fig.data if d.name and d.name.endswith(("range)", "ranges)"))}
    assert set(ruler) == {"layers with FAIL (2 ranges)", "layers with WARN (1 range)"}
    dz = grid_plan.profile.layer_height_mm
    z = [v for v in ruler["layers with FAIL (2 ranges)"].z if v is not None]
    assert z == pytest.approx([5 * dz, 10 * dz, 25 * dz, 27 * dz])         # layers k0..k1 → k0·dz … (k1+1)·dz
    assert "k 5–9 FAIL: ANGLE" in ruler["layers with FAIL (2 ranges)"].text
    assert not any((d.name or "").endswith("ranges)") for d in plan_figure_3d(grid_plan).data)
    # path features of a failing layer are drawn in the status colour (the wavy wall is one layer, k = 0)
    st = [LayerStatus(k=0, z_mm=0.001, severity="fail", codes=("SUPPORT",))]
    fig = plan_figure_3d(wavy_plan, failure_ranges=[FailureRange(0, 0, 0.001, 0.001, "fail", ("SUPPORT",), 1)],
                         layer_status=st)
    names = [d.name or "" for d in fig.data]
    assert any(n.startswith("wall in FAIL layers") for n in names)
    assert not any(n.startswith("wall polyline") for n in names)


# ----------------------------------------------------------------- v0.4: 3D build-up view (module, V1)
def _statuses(n, fail=(), warn=()):
    from ajslice.progress import LayerStatus
    return [LayerStatus(k=k, z_mm=(k + 0.5) * 0.002, severity="fail" if k in fail else "warn" if k in warn else "ok",
                        codes=("SUPPORT",) if k in fail else ("CLEARANCE",) if k in warn else ()) for k in range(n)]


def _deposit_traces(fig):
    return [d for d in fig.data if d.type == "scatter3d" and d.mode == "lines" and (d.name or "").startswith(
        ("printable layers", "layers below k with", "layer "))]


def _xyz(tr):
    return (np.asarray(tr.x, dtype=float), np.asarray(tr.y, dtype=float), np.asarray(tr.z, dtype=float))


def test_buildup_rings_are_the_lsp_arcs_at_k_times_layer_height(profile):
    """A pillar layer is drawn as the Arc the .lsp writes: radius ArcR, 350° sweep, start k·90° (k global),
    at z = k × layer height, in µm."""
    from ajslice.preview.buildup import build_buildup_data
    plan = pillar_grid(profile, layers=12, cell_gap_mm=0.5, rows=1, col_angles_deg=[90.0, 60.0])
    run_all_checks(plan)
    data = build_buildup_data(plan)
    assert data.n_layers == 12 and list(data.n_features) == [2] * 12
    c = plan.columns[1]
    for k in (0, 1, 5):
        blk = data.pts[data.off[k]:data.off[k + 1]]
        assert np.allclose(blk[~np.isnan(blk[:, 2]), 2], k * profile.layer_height_um)
        x0, y0 = c.center_at(k)
        ring = [seg for seg in np.split(blk, np.where(np.isnan(blk[:, 0]))[0]) if len(seg) > 2]
        ring = [r[~np.isnan(r[:, 0])] for r in ring]
        mine = min(ring, key=lambda r: abs(r[:, 0].mean() - x0 * 1000))
        rad = np.hypot(mine[:, 0] - x0 * 1000, mine[:, 1] - y0 * 1000)
        assert np.allclose(rad, c.radius_mm * 1000, atol=1e-3)                    # ArcR, µm
        a0 = math.degrees(math.atan2(mine[0, 1] - y0 * 1000, mine[0, 0] - x0 * 1000)) % 360
        a1 = math.degrees(math.atan2(mine[-1, 1] - y0 * 1000, mine[-1, 0] - x0 * 1000)) % 360
        assert a0 == pytest.approx((k * 90.0) % 360, abs=1e-3)
        assert (a1 - a0) % 360 == pytest.approx(350.0, abs=1e-3)


def test_buildup_paths_keep_their_bulges(profile):
    from ajslice.preview.buildup import build_buildup_data
    plan = pad_2d(1.0, 1, profile, outline=True)      # outline circle = bulge segments
    data = build_buildup_data(plan, tol_um=0.0)
    blk = data.pts[data.off[0]:data.off[1]]
    xy = blk[~np.isnan(blk[:, 0]), :2]
    r = np.hypot(xy[:, 0], xy[:, 1])
    assert r.max() == pytest.approx(500.0, abs=0.5)                # the 1 mm outline circle, expanded
    assert data.raw_points == sum(len(path_polyline(p)) for p in plan.paths)


def test_buildup_figure_is_cumulative_with_the_current_layer_on_top(profile):
    from ajslice.preview.buildup import build_buildup_data, buildup_figure
    plan = pillar_grid(profile, layers=20, cell_gap_mm=0.5, rows=1, col_angles_deg=[90.0, 80.0])
    run_all_checks(plan)
    data = build_buildup_data(plan, _statuses(20, fail={3, 4}, warn={8}))
    dz = profile.layer_height_um
    fig, info = buildup_figure(data, 10)
    assert info["k"] == 10 and info["stride"] == 1 and info["shown"] == 10 and not info["simplified"]
    tr = {d.name.split(" (")[0]: d for d in _deposit_traces(fig)}
    cur = next(d for d in _deposit_traces(fig) if d.name.startswith("layer 10"))
    assert set(np.unique(_xyz(cur)[2][~np.isnan(_xyz(cur)[2])])) == {10 * dz} and cur.line.width == 7
    zs = {round(z / dz) for d in _deposit_traces(fig) for z in _xyz(d)[2] if not math.isnan(z)}
    assert zs == set(range(11))                                     # layers 0..k, nothing above k
    assert {round(z / dz) for z in _xyz(tr["layers below k with FAIL"])[2] if not math.isnan(z)} == {3, 4}
    assert {round(z / dz) for z in _xyz(tr["layers below k with WARN"])[2] if not math.isnan(z)} == {8}
    assert info["counts"] == {"ok": 8, "warn": 1, "fail": 2}
    # no trace name / title line starts with "FAIL " (the blind app test reads the first such page line)
    assert not any((d.name or "").startswith("FAIL ") for d in fig.data)
    assert fig.layout.title.text.startswith("build-up to layer 10 of 19") and plan.name in fig.layout.title.text
    # the current layer in its status colour when it fails
    fig4, _ = buildup_figure(data, 4)
    cur4 = next(d for d in _deposit_traces(fig4) if d.name.startswith("layer 4"))
    assert cur4.line.color == STATUS_COLOR["fail"] and "FAIL" in cur4.name
    below = next(d for d in _deposit_traces(fig4) if d.name.startswith("layers below k with FAIL"))
    assert below.line.color != cur4.line.color                      # layer k stands out from the failing layers below
    ok_tr = [d for d in fig.data if (d.name or "").startswith("printable layers below k")]
    assert len(ok_tr) == 2 and sum(bool(d.showlegend is not False) for d in ok_tr) == 1   # one legend swatch


def test_buildup_axes_are_fixed_equal_aspect_um(profile):
    from ajslice.preview.buildup import build_buildup_data, buildup_figure
    plan = pillar_grid(profile, layers=30, cell_gap_mm=0.5, rows=2, col_angles_deg=[90.0, 70.0])
    run_all_checks(plan)
    data = build_buildup_data(plan)
    f1, _ = buildup_figure(data, 2)
    f2, _ = buildup_figure(data, 29)
    s1, s2 = f1.layout.scene, f2.layout.scene
    assert s1.xaxis.range == s2.xaxis.range and s1.zaxis.range == s2.zaxis.range     # no jump while sliding
    spans = [s1.xaxis.range[1] - s1.xaxis.range[0], s1.yaxis.range[1] - s1.yaxis.range[0],
             s1.zaxis.range[1] - s1.zaxis.range[0]]
    ar = [s1.aspectratio.x, s1.aspectratio.y, s1.aspectratio.z]
    assert s1.aspectmode == "manual" and np.allclose(np.array(ar) / max(ar), np.array(spans) / max(spans))
    assert s1.xaxis.title.text == "x (µm)" and s1.zaxis.title.text == "z (µm)"
    assert f1.layout.uirevision == f2.layout.uirevision            # the camera stays where the user put it


def test_buildup_decimates_for_display_and_says_so(profile):
    """Over the vertex budget only every s-th layer below k is drawn; layer k and the ruler stay complete."""
    from ajslice.preview.buildup import build_buildup_data, buildup_figure, pick_stride
    plan = pillar_grid(profile, layers=200, cell_gap_mm=0.2, rows=2, col_angles_deg=[90.0, 80.0, 70.0])
    run_all_checks(plan)
    fail = {37, 101}                                               # odd layers: a stride of 2+ skips them
    data = build_buildup_data(plan, _statuses(200, fail=fail))
    per_layer = int(data.off[1] - data.off[0])
    budget = 20 * per_layer
    k = 150
    fig, info = buildup_figure(data, k, max_points=budget)
    s = info["stride"]
    assert s == pick_stride(data, k, budget) and s > 1 and info["simplified"]
    assert info["points"] - per_layer <= budget                    # layers below k within the budget
    assert info["shown"] == len(range(0, k, s))
    assert f"every {s}th layer below k drawn" in info["note"] and "display simplified" in info["note"]
    assert "display simplified" in fig.layout.title.text
    cur = next(d for d in _deposit_traces(fig) if d.name.startswith(f"layer {k}"))
    assert np.count_nonzero(~np.isnan(_xyz(cur)[0])) == np.count_nonzero(~np.isnan(data.pts[data.off[k]:data.off[k + 1], 0]))
    ruler = next(d for d in fig.data if (d.name or "").startswith("ruler: FAIL"))
    rz = sorted(round(z / profile.layer_height_um) for z in ruler.z if z is not None)
    assert rz == [37, 38, 101, 102]                                # every failing layer ≤ k, whatever the stride
    _, info_small = buildup_figure(data, 5, max_points=budget)
    assert info_small["stride"] == 1 and not info_small["simplified"]


def test_buildup_ghost_is_the_scaled_mesh_from_the_slice_base(profile):
    import trimesh
    from types import SimpleNamespace
    from ajslice.model import BuildPlan, SliceLayer
    from ajslice.preview.buildup import build_buildup_data, buildup_figure
    m = trimesh.creation.cylinder(radius=0.1, height=0.04, sections=64)
    m.apply_translation([0, 0, 0.5 + 0.02])                          # mesh base at z = 0.5 mm
    plan = BuildPlan(name="SYNTH_ghost", profile=profile,
                     layers=[SliceLayer(k=k, z_mm=0.5 + (k + 0.5) * 0.002) for k in range(20)], cal_box_mm=None)
    data = build_buildup_data(plan, mesh=SimpleNamespace(vertices=m.vertices, faces=m.faces), ghost_faces=100)
    g = data.ghost
    assert g is not None and g["n_faces"] < g["n_faces_full"] == len(m.faces) and "display only" in g["note"]
    assert float(np.min(g["z"])) == pytest.approx(0.0, abs=1e-3) and float(np.max(g["z"])) == pytest.approx(40.0, abs=1e-2)
    fig, _ = buildup_figure(data, 10)
    mesh_tr = [d for d in fig.data if d.type == "mesh3d"]
    assert len(mesh_tr) == 1 and mesh_tr[0].opacity < 0.5
    fig_off, _ = buildup_figure(data, 10, show_ghost=False)
    assert not [d for d in fig_off.data if d.type == "mesh3d"]


def test_buildup_marks_the_overhang_spots_of_layer_k(profile):
    from ajslice.explain import OverhangSpot
    from ajslice.preview.buildup import build_buildup_data, buildup_figure
    plan = pillar_grid(profile, layers=6, cell_gap_mm=0.5, rows=1, col_angles_deg=[90.0])
    data = build_buildup_data(plan)
    sp = [OverhangSpot(xy_mm=(0.01, 0.02), protrusion_um=4.0, beyond_allowed_um=1.6, slope_deg=26.6, edge_len_um=30,
                       area_um2=50.0)]
    fig, _ = buildup_figure(data, 3, spots=sp)
    tr = next(d for d in fig.data if (d.name or "").startswith("overhang spots"))
    assert list(tr.x) == [10.0] and list(tr.y) == [20.0] and list(tr.z) == [3 * profile.layer_height_um]
    assert list(tr.text) == ["1"] and "4.00 µm beyond layer 2" in tr.hovertext[0]


def test_buildup_on_a_large_synthetic_plan_stays_within_the_budget(profile):
    """Speed / size guard (synthetic TEST FIXTURE, 450 layers × 20 paths × 300 vertices = 2.7 M vertices): the
    arrays are built once, a figure is a slice of them and never sends more than the budget + layer k."""
    import time
    from ajslice.model import BuildPlan, PathFeature, SliceLayer
    from ajslice.preview.buildup import MAX_POINTS, build_buildup_data, buildup_figure
    t = np.linspace(0, 2 * np.pi, 300)
    paths = []
    for k in range(450):
        for j in range(20):
            r = 0.2 + 0.01 * j + 0.0001 * k
            vx = (r * np.cos(t)).tolist()
            vy = (r * np.sin(t) + 0.003 * np.sin(17 * t)).tolist()
            paths.append(PathFeature(k=k, kind="wall", vertices=list(zip(vx, vy)), bulges=[0.0] * len(t),
                                     closed=False, id=f"W{k}_{j}"))
    plan = BuildPlan(name="SYNTH_big", profile=profile, layers=[SliceLayer(k=k, z_mm=(k + 0.5) * 0.002)
                                                                 for k in range(450)], paths=paths, cal_box_mm=None)
    t0 = time.perf_counter()
    data = build_buildup_data(plan, _statuses(450, fail=set(range(100, 300))))
    t1 = time.perf_counter()
    fig, info = buildup_figure(data, 449)
    t2 = time.perf_counter()
    assert data.raw_points == 450 * 20 * 300
    per_k = int(data.off[450] - data.off[449])
    assert info["points"] <= MAX_POINTS + per_k
    # T-c (process rule, design rule; changed 2026-11-14): "built < 60 s, figure < 5 s" became the work done — the
    # figure draws every stride-th layer below k, not all 449, and sends fewer points than the arrays hold; the
    # seconds are printed, not asserted
    assert info["stride"] > 1 and info["shown"] == len(range(0, 449, info["stride"])) < 449
    assert info["points"] < data.raw_points
    print(f"build-up arrays {t1 - t0:.2f} s, figure {t2 - t1:.2f} s (reported, not asserted)")
    import plotly.io as pio
    assert len(pio.to_json(fig, validate=False)) < 8_000_000


# ----------------------------------------------------------------- v0.4: "why does layer k fail?" picture (V2)
def _explain_fixture(profile):
    """TEST FIXTURE geometry (shapely, built here): layer k-1 = 200 µm square, layer k = the square grown 5 µm
    on its right side (a 5 µm step > 2.38 µm allowed) plus a 1 µm sliver on top."""
    from shapely.geometry import box
    from ajslice.explain import LayerExplain, OverhangSpot
    below = box(0, 0, 0.2, 0.2)
    sec = box(0, 0, 0.205, 0.2).union(box(0.05, 0.2, 0.06, 0.201))
    allowed = profile.layer_height_um / math.tan(math.radians(profile.critical_angle_deg))
    big = box(0.2 + allowed / 1000, 0, 0.205, 0.2)
    small = box(0.05, 0.2, 0.06, 0.201)
    spots = [OverhangSpot(xy_mm=(0.055, 0.2005), protrusion_um=1.0, beyond_allowed_um=1.0 - allowed, slope_deg=63.4,
                          edge_len_um=10.0, area_um2=10.0, polygon=small),
             OverhangSpot(xy_mm=(big.centroid.x, big.centroid.y), protrusion_um=5.0, beyond_allowed_um=5.0 - allowed,
                          slope_deg=21.8, edge_len_um=200.0, area_um2=big.area * 1e6, polygon=big)]
    return LayerExplain(k=34, z_mm=0.069, severity="fail", codes=("SUPPORT",), text="t", section=sec, below=below,
                        spots=spots, allowed_step_um=allowed, layer_height_um=profile.layer_height_um,
                        overhang_edge_fraction=0.25, other=["CLEARANCE: x"])


def test_explain_png_draws_the_spots_worst_first_and_is_not_square(profile, tmp_path):
    from PIL import Image
    from ajslice.model import Flag, Severity
    from ajslice.preview.explain_view import explain_png, ordered_spots, spot_rows
    ex = _explain_fixture(profile)
    assert [s.protrusion_um for s in ordered_spots(ex)] == [1.0, 5.0]       # explain_layer's own order is kept
    ex.spots.reverse()                                                      # module lists the worst first
    rows = spot_rows(ex)
    assert [r["spot"] for r in rows] == [1, 2] and rows[0]["reaches_beyond_k-1_um"] == 5.0
    assert rows[0]["past_the_allowed_step_um"] == pytest.approx(5.0 - ex.allowed_step_um, abs=0.01)
    assert rows[0]["x_um"] == pytest.approx(1000 * ordered_spots(ex)[0].xy_mm[0], abs=0.1)
    png = explain_png(ex, flags=[Flag(Severity.WARN, "CLEARANCE", "gap", k=34, xy_mm=(0.1, 0.1)),
                                 Flag(Severity.FAIL, "ANGLE", "other layer", k=33, xy_mm=(0.1, 0.1))])
    im = Image.open(io.BytesIO(png)).convert("RGB")
    assert png[:8] == PNG_MAGIC and im.size == (1100, 520) and im.size[0] != im.size[1]
    a = np.asarray(im).astype(int)
    red = np.array([int(STATUS_COLOR["fail"][i:i + 2], 16) for i in (1, 3, 5)])
    near = np.abs(a - red).sum(axis=2) < 70                                 # spot fill is blended (alpha 0.85)
    assert int(near.sum()) > 200                                            # the spots (and their rings) in red
    assert int(near[:, 700:].sum()) > 2000                                  # the zoom panel shows spot 1 big
    assert list(tmp_path.iterdir()) == []                                   # in memory only


def test_explain_png_and_rows_with_a_spot_that_has_nothing_below(profile):
    """A floating spot (builder S: nothing within reach on layer k-1) carries an infinite protrusion: shown as
    'nothing below', never as 'inf' or a crash."""
    from shapely.geometry import box
    from ajslice.explain import LayerExplain, OverhangSpot
    from ajslice.preview.buildup import build_buildup_data, buildup_figure
    from ajslice.preview.explain_view import explain_png, fmt_um, spot_rows
    part = box(0.3, 0.0, 0.32, 0.02)
    sp = OverhangSpot(xy_mm=(0.31, 0.01), protrusion_um=math.inf, beyond_allowed_um=math.inf, slope_deg=0.0,
                      edge_len_um=80.0, area_um2=400.0, polygon=part)
    ex = LayerExplain(k=7, z_mm=0.015, severity="fail", codes=("SUPPORT",), text="t", section=box(0, 0, 0.32, 0.1),
                      below=box(0, 0, 0.2, 0.1), spots=[sp], allowed_step_um=2.38, layer_height_um=2.0)
    r = spot_rows(ex)[0]
    assert r["reaches_beyond_k-1_um"] is None and "mid-air" in r["note"] and fmt_um(math.inf) == "nothing below"
    assert explain_png(ex)[:8] == PNG_MAGIC
    plan = pillar_grid(profile, layers=8, cell_gap_mm=0.5, rows=1, col_angles_deg=[90.0])
    fig, _ = buildup_figure(build_buildup_data(plan), 7, spots=[sp])
    tr = next(d for d in fig.data if (d.name or "").startswith("overhang spots"))
    assert "mid-air" in tr.hovertext[0]


def test_explain_png_without_spots_or_geometry(profile):
    from PIL import Image
    from ajslice.explain import LayerExplain
    from ajslice.preview.explain_view import explain_png
    ex = LayerExplain(k=3, z_mm=0.007, severity="fail", codes=("ANGLE",), text="t", allowed_step_um=2.38,
                      layer_height_um=2.0)
    dep = {"k": [np.array([[0.0, 0.0], [0.1, 0.0]])], "below": [np.array([[0.0, 0.01], [0.1, 0.01]])]}
    for d in (dep, None):
        png = explain_png(ex, deposits=d)
        im = Image.open(io.BytesIO(png))
        assert png[:8] == PNG_MAGIC and im.size[0] != im.size[1] and im.size[0] < 1100   # one panel


# --------------------------------------------------------------------------- #
# v0.4.2 (U3) — what the min-trace filter dropped is drawn (grey, dashed) and frames the view
# --------------------------------------------------------------------------- #
def _dropped_plan(profile):
    """TEST FIXTURE (built here, never data): a ring wall 20 µm thick (< the 30 µm min trace), Ø300 µm, 40 µm tall —
    the pipeline drops every contour (0 features), keeping them in SliceLayer.dropped_polygons."""
    import trimesh
    from ajslice.pipeline import slice_mesh_obj
    m = trimesh.creation.revolve(np.array([[0.13, 0.0], [0.15, 0.0], [0.15, 0.04], [0.13, 0.04], [0.13, 0.0]]),
                                 sections=64)
    res = slice_mesh_obj(m, profile, name="SYNTH_ring20", workers=1, thin="drop")  # v0.6: the drop mode draws them
    if not any(getattr(L, "dropped_polygons", None) for L in res.plan.layers):
        pytest.skip("this pipeline build keeps no SliceLayer.dropped_polygons (v0.4.2)")
    return res


def _px_near(png: bytes, hex_color: str, tol: int = 40) -> int:
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)])
    return int((np.abs(a - c).sum(axis=2) < tol).sum())


def test_v042_dropped_polygons_frame_the_view_and_are_drawn_grey_dashed(profile):
    from ajslice.preview.frames import DROPPED, DROPPED_LABEL
    res = _dropped_plan(profile)
    plan = res.plan
    assert plan.predicted_features() == 0 and not plan.paths and not plan.columns
    xmin, xmax, ymin, ymax = plan_bounds(plan)
    assert xmin <= -0.149 and xmax >= 0.149 and ymin <= -0.149 and ymax >= 0.149      # the part, not a 2 mm default
    sw = LayerSweep(plan, layer_status=res.layer_status())
    assert sw.dropped_polygons(5) and sw.dropped_polygons(99) == []
    with_dropped = sw.frame(5)
    # the same plan with the dropped polygons removed: the grey outline pixels disappear
    import copy
    bare = copy.deepcopy(plan)
    for L in bare.layers:
        L.dropped_polygons = []
    without = LayerSweep(bare, layer_status=res.layer_status()).frame(5)
    assert _px_near(with_dropped, DROPPED, 20) > _px_near(without, DROPPED, 20) + 500
    # the legend names it (matplotlib draws the legend from the handles: read them back)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 9), dpi=100)
    FigureCanvasAgg(fig)
    sw._draw(fig, 5)
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert DROPPED_LABEL in labels and not any(lb.startswith("arc ") for lb in labels)   # no pillars → no arc entries
    texts = " ".join(t.get_text() for t in fig.axes[0].texts)
    assert "nothing printed on this layer" in texts and "FAIL: DROPPED" in texts


def test_v042_dropped_flag_is_marked_on_the_dropped_polygon(profile):
    """A DROPPED flag's xy is the centroid (the empty middle of a ring): the × goes ON the dropped polygon."""
    res = _dropped_plan(profile)
    sw = LayerSweep(res.plan, layer_status=res.layer_status())
    f = next(f for f in res.plan.flags if f.code == "DROPPED" and f.k == 5)
    x, y = sw._feature_xy(f, 5)
    from shapely.geometry import Point
    assert any(p.buffer(1e-9).contains(Point(x, y)) for p in sw.dropped_polygons(5))
