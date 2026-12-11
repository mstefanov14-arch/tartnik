"""
Check 7 — minimum trace (fact 8): a part with a feature narrower than the min trace → that contour is
dropped AND counted, never silently: in the summary, as a SUBTRACE flag, and where a user of the CLI or
of the .lsp would see it.
"""
from __future__ import annotations

import trimesh

from . import _bt


def _fin_and_pillar():
    """A 20 µm-thick fin (below the 30 µm min trace) beside a Ø60 µm pillar, both 50 µm tall."""
    fin = trimesh.creation.box(extents=[0.5, 0.02, 0.05])
    fin.apply_translation([0.3, 0.0, 0.025])
    return trimesh.util.concatenate([fin, _bt.tilted_cylinder(90, d_um=60, h_um=50)])


def test_subtrace_feature_dropped_and_counted():
    # v0.6 (parent): dropping is now thin="drop"; the default widens the fin to one trace (process rule,
    # tests/test_v060.py::test_fin_is_widened_and_counted)
    res = _bt.run_pipeline(_fin_and_pillar(), thin="drop")
    s = res.summary()
    assert s["layers"] == 25
    assert s["dropped_subtrace"] == 25, "one fin contour per layer must be dropped and counted"
    assert s["columns"] == 1 and s["paths"] == 0, "the fin must not be emitted"
    assert 0.5 < s["subtrace_area_fraction"] < 0.95
    sub = [f for f in res.plan.flags if f.code == "SUBTRACE"]
    assert len(sub) == 1 and sub[0].severity.value == "warn" and "25" in sub[0].message
    assert any("25 contour(s) narrower than the 30 µm min trace were dropped" in n for n in s["notes"])
    assert sum(L.dropped_subtrace for L in res.plan.layers) == 25


def test_all_subtrace_model_reports_zero_features_with_reason():
    res = _bt.run_pipeline(_bt.tilted_cylinder(90, d_um=10, h_um=40), thin="drop")      # v0.6: the drop mode
    s = res.summary()
    assert s["predicted_features"] == 0 and s["dropped_subtrace"] == 20
    assert any("0 printable features" in n and "min trace" in n for n in s["notes"])


def test_min_trace_is_the_users_value():
    """Lowering --min-trace to 15 µm keeps the 20 µm fin (as a wall)."""
    res = _bt.run_pipeline(_fin_and_pillar(), min_trace_um=15.0)
    s = res.summary()
    assert s["dropped_subtrace"] == 0 and s["paths"] == 25


def test_cli_tells_the_user_about_drops(tmp_path):
    """Without --summary-json, the CLI's console output is the user's only report: it should say how many
    contours were dropped (it prints only 'WARN 1')."""
    stl = _bt.write_mesh(_fin_and_pillar(), tmp_path / "BT_SYNTH_fin.stl")
    r = _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--out", tmp_path / "o")
    assert r.rc == 0
    assert "25" in r.both and ("dropped" in r.both or "sub-trace" in r.both.lower() or "SUBTRACE" in r.both), \
        f"CLI output does not mention the 25 dropped contours:\n{r.both}"


def test_lsp_header_records_drops(tmp_path):
    """The .lsp is the product; its header carries the counts and markers (CLI guide: 'its header
    already carries the counts').  The dropped sub-trace count should be among them."""
    stl = _bt.write_mesh(_fin_and_pillar(), tmp_path / "BT_SYNTH_fin.stl")
    _bt.cli("slice", stl, "--droplet", 30, "--layer", 2, "--crit", 40, "--out", tmp_path / "o")
    hdr = "\n".join(_bt.parse_lsp(tmp_path / "o" / "BT_SYNTH_fin.lsp").header_lines).lower()
    assert "dropped" in hdr or "sub-trace" in hdr or "subtrace" in hdr, "no sub-trace drop count in the header"


def test_subtrace_hole_not_emitted_as_feature():
    """A 6 µm through-hole in a Ø400 µm pad is a contour far below the 30 µm min trace: it should not
    become its own LWPOLYLINE (a full shutter cycle drawing a 6 µm ring)."""
    res = _bt.run_pipeline(_bt.disc(400, 10, hole_um=6))
    tiny = [p for p in res.plan.paths
            if max(abs(x) for v in p.vertices for x in v) < 0.015]          # entirely within r < 15 µm
    assert not tiny, f"{len(tiny)} sub-trace hole outline(s) emitted, e.g. {tiny[0].id} with {len(tiny[0].vertices)} vertices"
