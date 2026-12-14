"""
Blind v0.3 — requirement 3, unprintable layers highlighted.

Meshes I built (test_v03_common): a vertical Ø60 µm pillar with a 30°-leaning section in the middle, and a
thin bowl wall steep (70°) at the bottom and shallow (30°) at the top.  The expected failing band is computed
from the geometry, not from the tool:
* deposit layers k whose XY step from layer k−1 exceeds dz / tan(40°) = 2.384 µm (layers at (k + ½)·dz);
* OVERHANG layers = the layer slabs [k·dz, (k+1)·dz) that mesh faces below 40° enter (SPEC v0.3 #3: the
  mesh faces are mapped to the layers they span).
cylinder: steps fail for k 51–99, faces below 40° span z 100–200 µm → slabs 50–99 → band 50–99.
bowl:     steps fail for k 51–74, faces below 40° span z 100–150 µm → slabs 50–74 → band 50–74.
Then: `layer_status()` / `failure_ranges()` (in memory and through an STL file + the CLI, the user's path),
the strip image, the frame marks.  2026-11-30 (1.8.1): Previous / Next failure in the retired browser app
(AppTest) was removed (D-166 item 2; docs/v1.8/RETIRED_TESTS.md).
"""
from __future__ import annotations

import io

import numpy as np
import pytest

from . import test_v03_common as C


@pytest.fixture(scope="module", params=["cylinder", "bowl"])
def sliced(request):
    from ajslice.pipeline import slice_mesh_obj
    case = C.cylinder_lean_mid() if request.param == "cylinder" else C.bowl_wall()
    res = slice_mesh_obj(case.mesh, C.profile(), name=case.name, center_xy=False, workers=1)
    return case, res


_L_MM = 0.002 / np.tan(np.radians(40.0))     # one allowed step at 2 µm layers and 40° (mm)


def _r_out(case, k):
    """The mesh's outer radius at layer k's mid-plane (k + ½)·dz (mm) — the bowl's own section, not the tool's."""
    zmin = float(case.mesh.bounds[0][2])
    sec = case.mesh.section(plane_origin=[0, 0, zmin + (k + 0.5) * 0.002], plane_normal=[0, 0, 1])
    return float(np.hypot(sec.vertices[:, 0], sec.vertices[:, 1]).max())


def _deposit_fail(case):
    """parent edit (v0.4.2, 2026-10-25): Mike 2026-10-25 — an angled build is judged by its triangle over the last 5
    layers.  For the bowl (SUPPORT) the first failing layer is the first k of the per-step band whose OUTER radius grew
    by more than w × dz / tan 40° over the last w = min(5, k) layers, measured here on the mesh's own cross-sections
    (k + ½)·dz (≈ 70° up to k = 50, then 30°: 3 × 3.46 + 2 × 0.73 ≈ 11.84 µm vs 11.92 µm — the boundary is within the
    tessellation, hence measured, not hand-computed).  The cylinder is a column (ANGLE, judged per step): unchanged."""
    d0, d1 = case.deposit_fail
    if not ("SUPPORT" in case.deposit_codes and "ANGLE" not in case.deposit_codes):
        # 2026-12-04 (1.8 F2, design rule triage item 4; found by the wave 3 gate's full test run): a column's step past the
        # allowed step L is judged by the same band as the bowl's jut — a WARN under 3 L while some run of 2 … 5
        # layers of the column below stays within the angle, a FAIL after.  Measured here on the mesh's own sections
        # (the section's centre at (k + ½)·dz; the pillar's radius does not change): the lean starts half a step into
        # layer 50, so layers 51 and 52 stand within 5 × L of layer 46 / 47 (5.2 and 8.7 µm against 11.9 µm) and
        # layer 53 does not (12.1 µm) — the first failing layer is 53 (was 51: every step past L failed).
        return _column_first_fail(case, d0, d1), d1
    import math as _m
    dz, L = 0.002, 0.002 / _m.tan(_m.radians(40.0))
    zmin = float(case.mesh.bounds[0][2])

    def r_out(k):
        sec = case.mesh.section(plane_origin=[0, 0, zmin + (k + 0.5) * dz], plane_normal=[0, 0, 1])
        return float(np.hypot(sec.vertices[:, 0], sec.vertices[:, 1]).max())
    for k in range(d0, d1 + 1):
        w = min(5, k)
        if r_out(k) - r_out(k - w) > w * L * (1 + 1e-6):
            return k, d1
    return d1 + 1, d1


def _centre(case, k):
    """The centre of the mesh's section at layer k's mid-plane (mm): the middle of its bounding box."""
    zmin = float(case.mesh.bounds[0][2])
    sec = case.mesh.section(plane_origin=[0, 0, zmin + (k + 0.5) * 0.002], plane_normal=[0, 0, 1])
    v = sec.vertices[:, :2]
    return (v.min(axis=0) + v.max(axis=0)) / 2.0


def _column_first_fail(case, d0, d1):
    """The first layer of d0 … d1 whose step is a FAIL by the band (see `_deposit_fail`): a step of 3 L or more, or
    no run of j = 2 … 5 layers below within j × L."""
    for k in range(d0, d1 + 1):
        ck = _centre(case, k)
        step = float(np.hypot(*(ck - _centre(case, k - 1))))
        if step <= _L_MM * (1 + 1e-6):
            continue
        runs = [j for j in range(2, 6) if k - j >= 0
                and float(np.hypot(*(ck - _centre(case, k - j)))) <= j * _L_MM * (1 + 1e-6)]
        if step >= 3 * _L_MM or not runs:
            return k
    return d1 + 1


def test_layer_status_marks_exactly_the_failing_band(sliced):
    case, res = sliced
    st = res.layer_status()
    assert len(st) == case.n_layers == res.plan.n_layers
    assert [s.k for s in st] == list(range(case.n_layers))
    lo, hi = case.band
    d0, d1 = _deposit_fail(case)
    o0, o1 = case.overhang_layers
    for s in st:
        dep = set(s.codes) & set(case.deposit_codes)
        if d0 <= s.k <= d1:
            assert dep and s.severity == "fail", (s.k, s)
        elif dep:
            # v1.6 D5 (process rule; work-package): a one-layer jut past one allowed step L (and under 3 L) whose window
            # stays within the angle is a SUPPORT WARN, never a FAIL — the bowl's first 30° layers, where the 5-layer
            # triangle still passes; measured here on the mesh's own sections, as above
            assert s.severity == "warn", (s.k, s)
            if dep == {"ANGLE"}:                      # 2026-12-04 (1.8 F2): the leaning pillar's first steps
                jut = float(np.hypot(*(_centre(case, s.k) - _centre(case, s.k - 1))))
            else:
                assert dep == {"SUPPORT"}, (s.k, s)
                jut = _r_out(case, s.k) - _r_out(case, s.k - 1)
            assert _L_MM < jut < 3 * _L_MM, (s.k, jut, s)
        assert ("OVERHANG" in s.codes) == (o0 <= s.k <= o1), (s.k, s)
        if not lo <= s.k <= hi:
            assert s.severity in ("ok", "info") and not s.codes, (s.k, s)
    fr = res.failure_ranges()
    assert [(r.k0, r.k1, r.severity) for r in fr] == [(lo, hi, "fail")], fr
    assert fr[0].n_layers == hi - lo + 1 and "OVERHANG" in fr[0].codes
    assert fr[0].z0_mm == pytest.approx(C.z_mid_um(lo) / 1000) and fr[0].z1_mm == pytest.approx(C.z_mid_um(hi) / 1000)
    s = res.summary()
    assert s["failure_ranges"] == [{"k0": lo, "k1": hi, "z0_um": C.z_mid_um(lo), "z1_um": C.z_mid_um(hi),
                                    "n_layers": hi - lo + 1, "severity": "fail", "codes": list(fr[0].codes)}]
    # parent edit (v0.4.1, 2026-10-25): the mesh OVERHANG check marks a layer amber at most (pipeline.OVERHANG_LAYER_MAX_RANK);
    # the band layers that only the mesh faces enter (no deposit step) are WARN, the deposit layers FAIL
    n_dep = d1 - d0 + 1
    assert s["layer_status_counts"] == {"ok": case.n_layers - (hi - lo + 1), "info": 0, "warn": hi - lo + 1 - n_dep,
                                        "fail": n_dep}


def test_negative_control_nothing_fails_when_the_lean_is_above_critical():
    from ajslice.pipeline import slice_mesh_obj
    case = C.cylinder_lean_mid(lean_deg=50.0)
    res = slice_mesh_obj(case.mesh, C.profile(), center_xy=False, workers=1)
    assert res.failure_ranges() == [] and {s.severity for s in res.layer_status()} <= {"ok", "info"}


@pytest.mark.parametrize("kind", ["cylinder", "bowl"])
def test_failure_band_through_an_stl_file_and_the_cli(kind, tmp_path):
    """The user's path: an STL file (float32 vertices) → CLI slice → summary failure_ranges.  Must be the
    same band as in memory."""
    case = C.cylinder_lean_mid() if kind == "cylinder" else C.bowl_wall()
    stl = C.write_mesh(case.mesh, tmp_path / f"{case.name}.stl")
    out = tmp_path / "out"
    r = C.cli("slice", stl, *C.PROFILE_ARGS, "--summary-json", "--out", out)
    assert r.rc == 1, r.both[-1500:]                       # FAIL flags present → exit 1, files written
    s = C.summary(out, case.name)
    got = [(d["k0"], d["k1"], d["severity"]) for d in s["failure_ranges"]]
    assert got == [(*case.band, "fail")], (got, case.band)


def _strip_cells(png: bytes, n: int, width: int = 900, row: int = 10) -> list[tuple]:
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    return [tuple(int(v) for v in a[row, int((k + 0.5) / n * width)]) for k in range(n)]


def test_status_strip_shows_the_band(sliced):
    from ajslice.preview.frames import STATUS_COLOR, status_strip_png
    case, res = sliced
    st = res.layer_status()
    cells = _strip_cells(status_strip_png(st, len(st), width_px=900), len(st))
    red = tuple(int(STATUS_COLOR["fail"][i:i + 2], 16) for i in (1, 3, 5))
    green = tuple(int(STATUS_COLOR["ok"][i:i + 2], 16) for i in (1, 3, 5))
    amber = tuple(int(STATUS_COLOR["warn"][i:i + 2], 16) for i in (1, 3, 5))
    lo, hi = case.band
    d0, d1 = _deposit_fail(case)                          # parent edit (v0.4.1/v0.4.2, 2026-10-25): red = deposit layers, amber = mesh-only
    assert [k for k, c in enumerate(cells) if c == red] == list(range(d0, d1 + 1))
    assert [k for k, c in enumerate(cells) if c == amber] == [k for k in range(lo, hi + 1) if not d0 <= k <= d1]
    assert all(c == green for k, c in enumerate(cells) if not lo <= k <= hi)


def test_status_strip_never_bins_a_single_failing_layer_away():
    """30,000 layers in a 900 px strip: one failing layer must still show red (a bin shows its worst layer)."""
    from ajslice.preview.frames import STATUS_COLOR, status_strip_png
    from ajslice.progress import LayerStatus
    n = 30_000
    st = [LayerStatus(k=k, z_mm=k * 0.002, severity="fail" if k == 17_321 else "ok") for k in range(n)]
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(status_strip_png(st, n, width_px=900))).convert("RGB"))[10]
    red = np.array([int(STATUS_COLOR["fail"][i:i + 2], 16) for i in (1, 3, 5)])
    xs = np.nonzero(np.all(a == red, axis=1))[0]
    assert len(xs) >= 1 and abs(xs.mean() - 17_321 / n * 900) <= 2, xs


def _red_pixels(png: bytes) -> int:
    from PIL import Image
    from ajslice.preview.frames import STATUS_COLOR
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
    red = np.array([int(STATUS_COLOR["fail"][i:i + 2], 16) for i in (1, 3, 5)])
    return int((np.abs(a - red).sum(axis=2) < 30).sum())


def test_frame_marks_the_failing_feature_on_failing_layers(sliced):
    """In a failing layer the failing deposit is drawn in the FAIL colour with its code; the title carries
    the layer status from layer_status(); the layer below (k−1) is drawn (dashed ghost)."""
    from ajslice.preview.frames import LayerSweep, column_status, index_flags, path_status
    case, res = sliced
    sw = LayerSweep(res.plan, layer_status=res.layer_status())
    idx = index_flags(res.plan)
    k_fail = (case.deposit_fail[0] + case.deposit_fail[1]) // 2
    sev, codes = sw.layer_verdict(k_fail)
    assert sev == "fail" and set(codes) & set(case.deposit_codes)
    feats = ([column_status(c, k_fail, idx) for c in res.plan.columns if c.center_at(k_fail) is not None]
             + [path_status(p, idx) for p in res.plan.paths if p.k == k_fail])
    assert feats and all(f == "fail" for f in feats), feats
    assert _red_pixels(sw.frame(k_fail)) > _red_pixels(sw.frame(5)) + 100      # × marker, label, red deposit


def test_frame_does_not_mark_a_feature_red_on_its_printable_layers(sliced):
    """Layer 5 is printable (strip green, layer_status ok): no deposit of that layer may be drawn as FAIL,
    or the frame contradicts the strip."""
    from ajslice.preview.frames import LayerSweep, column_status, index_flags, path_status
    case, res = sliced
    sw = LayerSweep(res.plan, layer_status=res.layer_status())
    idx = index_flags(res.plan)
    for k in (5, case.band[0] - 2):
        assert sw.layer_verdict(k)[0] == "ok"
        feats = ([(c.id, column_status(c, k, idx)) for c in res.plan.columns if c.center_at(k) is not None]
                 + [(p.id, path_status(p, idx)) for p in res.plan.paths if p.k == k])
        assert feats and all(s == "ok" for _, s in feats), (k, feats)


def test_plan_3d_view_marks_the_failing_layers(sliced):
    from ajslice.preview import plan_figure_3d
    case, res = sliced
    fig = plan_figure_3d(res.plan, failure_ranges=res.failure_ranges(), layer_status=res.layer_status())
    ruler = [t for t in fig.data if (t.name or "").startswith("layers with FAIL")]
    assert ruler, [t.name for t in fig.data]
    zs = [z for z in ruler[0].z if z is not None]
    lo, hi = case.band
    dz = C.LAYER_UM / 1000
    assert min(zs) == pytest.approx(lo * dz) and max(zs) == pytest.approx((hi + 1) * dz)


# 2026-11-30 (1.8.1): `test_app_failure_list_and_previous_next_failure` drove the retired
# browser app (design rule item 2) and was removed; docs/v1.8/RETIRED_TESTS.md says what it checked and what covers it
# in the desktop app now.
