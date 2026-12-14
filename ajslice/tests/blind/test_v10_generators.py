"""
Blind QA (v1.0) — dense pads, the group pitch, wavy walls trimmed at the circle (docs/PLAN_v1.0.md §3 C, D).

Mike 2026-10-31: battery pads "should end up a fully 2D Dense circle"; wavy walls: "Cut at the circle, like the trim
function in AutoCAD."  Coverage is measured with our own geometry (test_v10_common), not preview.coverage.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from ajslice.tests.blind.test_v10_common import (REF_LSP, bead_union, cli, coverage_of, feature_points, preset)

pytest.importorskip("shapely")


@pytest.mark.parametrize("pre", ["300", "300-NMC", "300-LFP"])
@pytest.mark.parametrize("dia,passes", [(0.4, 4), (1.0, 1), (1.0, 8), (4.0, 8)])
def test_auto_pad_is_dense_in_our_own_bead_model(pre, dia, passes):
    from shapely.geometry import Point
    from ajslice.generators import pad_2d
    prof = preset(pre)
    plan = pad_2d(dia, passes, prof, pitch="auto")
    disc = Point(0, 0).buffer(dia / 2.0, quad_segs=256)
    dep = bead_union(plan, 0)
    cov, gmax = coverage_of(disc, dep, prof.line_width_mm)
    assert cov >= 0.9995 and gmax == 0.0, (pre, dia, passes, cov, gmax)


def test_pad_pitch_auto_is_the_user_default():
    """Every user-facing entry defaults to the dense pad: `gen pad` without --pitch prints an auto pitch."""
    import tempfile
    from pathlib import Path
    out = Path(tempfile.mkdtemp(prefix="qa10_pad_"))
    r = cli("gen", "pad", "--dia", "1", "--passes", "4", "--out", out / "p")
    assert r.returncode == 0, r.stderr
    assert "auto pitch" in (r.stdout + r.stderr)


def test_group_pitch_reproduces_the_reference_spiral(tmp_path):
    """"Group style 100 µm" stays a named option so the golden reference PRG still reproduces (§3 C)."""
    from ajslice.tests.test_emit_golden import parse_polylines
    r = cli("gen", "pad", "--dia", "4", "--passes", "8", "--pitch", "group", "--rotate", "0",   # v1.1: unrotated
            "--out", tmp_path / "g")
    assert r.returncode == 0, r.stderr
    ours = [p for p in parse_polylines((tmp_path / "g" / "Pad_2D_4mm_x8.lsp").read_text()) if not p["closed"]]
    ref = [p for p in parse_polylines((REF_LSP / "Pad_2D_4mm_x8.lsp").read_text()) if not p["closed"]]
    assert len(ours) == len(ref) == 1
    a, b = np.asarray(ours[0]["points"]), np.asarray(ref[0]["points"])
    assert a.shape == b.shape
    assert np.abs(a - b).max() < 1e-5


def test_group_pad_leaves_the_sem_gaps():
    """The group style is NOT dense at 1 layer (Mike's SEM: ~40-45 µm open between turns) — the coverage model must
    say so, or the dense default proves nothing."""
    from shapely.geometry import Point
    from ajslice.generators import pad_2d
    prof = preset("300-LFP")
    plan = pad_2d(1.0, 1, prof, pitch="group")
    cov, gmax = coverage_of(Point(0, 0).buffer(0.5, quad_segs=256), bead_union(plan, 0), prof.line_width_mm)
    assert cov < 0.8 and 35.0 < gmax < 50.0, (cov, gmax)


@pytest.mark.parametrize("pre", ["300", "300-LFP"])
@pytest.mark.parametrize("dia", [1.0, 4.0, 8.0])
def test_wavy_trim_no_point_outside_the_trim_circle(pre, dia):
    from ajslice.generators import wavy_wall
    prof = preset(pre)
    plan = wavy_wall(dia, 20, prof, trim=True)
    rt = dia / 2.0 - prof.line_width_mm / 2.0
    worst = -1.0
    for pf in plan.paths:
        if pf.kind != "wall":
            continue
        pts = feature_points(pf, 0.0002)
        worst = max(worst, float(np.hypot(pts[:, 0], pts[:, 1]).max() - rt))
    assert worst <= 1e-6, f"a wavy arc reaches {worst * 1000:.3f} µm past the trim circle"


def test_wavy_trim_is_the_cli_default_and_untrimmed_reproduces_the_reference(tmp_path):
    from ajslice.tests.test_emit_golden import parse_polylines
    r1 = cli("gen", "wavy", "--dia", "4", "--passes", "20", "--out", tmp_path / "t")
    r0 = cli("gen", "wavy", "--dia", "4", "--passes", "20", "--no-trim", "--out", tmp_path / "n")
    assert r1.returncode == 0 and r0.returncode == 0, (r1.stderr, r0.stderr)
    rows_t = [p for p in parse_polylines((tmp_path / "t" / "WavyWall_4mm_x20.lsp").read_text()) if not p["closed"]]
    rows_n = [p for p in parse_polylines((tmp_path / "n" / "WavyWall_4mm_x20.lsp").read_text()) if not p["closed"]]
    ref = [p for p in parse_polylines((REF_LSP / "WavyWall_4mm_x20.lsp").read_text()) if not p["closed"]]
    assert len(rows_n) == len(ref) == 22
    for a, b in zip(rows_n, ref):
        assert np.abs(np.asarray(a["points"]) - np.asarray(b["points"])).max() < 1e-5
    rt = 2.0 - preset("300").line_width_mm / 2.0
    from ajslice.tests.blind.test_v10_common import path_points
    for row in rows_t:
        pts = path_points([(x, y) for x, y, _ in row["points"]], [b for _, _, b in row["points"]], False, 0.0005)
        assert np.hypot(pts[:, 0], pts[:, 1]).max() <= rt + 1e-5      # 5 dp in the .lsp


def test_trimmed_arcs_keep_their_curvature():
    """"Partial arcs keep their curvature and end exactly on the trim boundary" (§3 D)."""
    from ajslice.generators import wavy_wall
    prof = preset("300-LFP")
    plan = wavy_wall(4.0, 1, prof, trim=True)
    rt = 2.0 - prof.line_width_mm / 2.0
    r_arc = 0.05
    for pf in plan.paths:
        if pf.kind != "wall":
            continue
        v = np.asarray(pf.vertices, float)
        for i, b in enumerate(pf.bulges[:-1]):
            c = float(np.linalg.norm(v[i + 1] - v[i]))
            if c < 1e-9 or abs(b) < 1e-12:
                continue
            th = 4 * math.atan(abs(b))
            r = c / (2 * math.sin(th / 2))
            assert r == pytest.approx(r_arc, rel=1e-6), (pf.id, i, r)
        for end in (v[0], v[-1]):
            rr = float(np.hypot(*end))
            # an end is either an untouched row end (inside) or ON the trim circle
            assert rr <= rt + 1e-9
