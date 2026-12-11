"""v1.1 parent fixes between the fix rounds (SYNTHETIC fixtures only).

- QA2 defect 13, at the source (F4 hid it in the app; the CLI summary JSON still carried it): the lattice op's
  "What changed" lines never hold a "—" placeholder or an unchanged "a → a".
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import trimesh

from ajslice.model import ProcessProfile
from ajslice.optimize.pattern import _size_clause, _symmetry_clause, lattice_coarsen
from ajslice.optimize.stack import stack_from_mesh

OPT = Path(__file__).resolve().parents[2] / "fixtures" / "optimizer" / "synthetic"
_UNCHANGED = re.compile(r"(\d+(?:\.\d+)?)\s*(?:µm\s*)?→\s*≥?\s*\1(?!\d)")


def test_size_clause_says_only_measured_numbers():
    assert _size_clause("struts", None, None, None, "measured min", at_least=True) == ""
    assert _size_clause("struts", 12, 30, 28, "measured min", at_least=True) == "struts 12 → ≥ 30 µm (measured min 28 µm)"
    assert _size_clause("holes", 40, 40, None, "min") == "holes 40 µm (unchanged)"
    assert _size_clause("holes", None, 60, 55, "min") == "holes 60 µm (min 55 µm)"
    assert _symmetry_clause(1, 1) == "" and _symmetry_clause(6, 3) == "symmetry order 6 → 3"


@pytest.mark.parametrize("preset", [300, "300-LFP"])
def test_lattice_details_have_no_placeholder_and_no_unchanged_arrow(preset):
    prof = ProcessProfile.from_nozzle(preset)
    st = stack_from_mesh(trimesh.load(str(OPT / "SYNTH_hex_lattice_disc.stl")), prof, target_height_mm=0.5,
                         max_width_mm=4.0)
    for variant, intent in (("utilization", "solid"), ("fine", "preserve")):
        _, rep = lattice_coarsen(st, prof, intent=intent, variant=variant)
        assert rep.details, variant
        for line in [rep.summary, *rep.details]:
            assert "—" not in line, line
            assert not _UNCHANGED.search(line), line


# --------------------------------------------------------------------------- #
# F3 follow-up: a refused STL (ExportRefused) never stops `ajslice optimize` at that candidate
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def mushroom_cands():
    from ajslice.optimize.candidates import optimize
    lfp = ProcessProfile.from_nozzle("300-LFP")
    return optimize(trimesh.load(str(OPT / "SYNTH_mushroom.stl")), lfp, intent="solid", operators=("widen_below",))


def test_cli_optimize_writes_the_others_when_one_stl_is_refused(mushroom_cands, tmp_path, monkeypatch, capsys):
    import json

    import ajslice.optimize.candidates as cand_mod
    from ajslice.cli import main
    from ajslice.optimize.stack import ExportRefused
    assert len(mushroom_cands) >= 2
    real_save = cand_mod.save_candidate
    first = mushroom_cands[0]

    def save(c, folder, **kw):
        if c is first:
            Path(folder).mkdir(parents=True, exist_ok=True)        # as the real one: the folder, then the STL
            raise ExportRefused("the design STL is not written: test refusal")
        return real_save(c, folder, **kw)
    monkeypatch.setattr(cand_mod, "optimize", lambda mesh, prof, **kw: mushroom_cands)
    monkeypatch.setattr(cand_mod, "save_candidate", save)
    out = tmp_path / "opt"
    rc = main(["optimize", str(OPT / "SYNTH_mushroom.stl"), "--intent", "solid", "--out", str(out)])
    cap = capsys.readouterr()
    assert rc == 1                                                # the top candidate was not written
    assert "error: candidate #1" in cap.err and "test refusal" in cap.err
    folders = sorted(p for p in out.iterdir() if p.is_dir())
    assert len(folders) == len(mushroom_cands) - 1                 # the others are all written; no empty folder
    for f in folders:
        assert {p.suffix for p in f.iterdir()} >= {".stl", ".lsp", ".json"}
    summ = json.loads((out / "optimize_summary.json").read_text(encoding="utf-8"))
    assert summ["candidates"][0]["refused"].endswith("test refusal") and summ["candidates"][0]["files"] == {}
    assert all(c["files"] for c in summ["candidates"][1:])
    assert "not written: #1" in cap.out


# --------------------------------------------------------------------------- #
# S2 follow-up: a code the optimizer has no sentence of its own for gets the app's plain sentence, never the code
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("code", ["STRUT_DROP", "SUBTRACE", "FILL_GAP", "SKELETON", "SHUTTER", "FILLET"])
def test_optimizer_plain_fallback_never_shows_the_code(code):
    from ajslice.optimize.candidates import PLAIN, _plain_fallback
    assert code not in PLAIN
    for sev in ("warn", "fail"):
        s = ("Layers {r}: " + _plain_fallback(code, sev) + ".").format(r="44–51")
        assert s.startswith("Layers 44–51: ") and code.lower() not in s.lower() and "problem." not in s, s


def test_medial_axis_is_seeded(monkeypatch):
    """F9's finding (QA3 defect 3): `skimage.morphology.medial_axis` breaks pixel ties at random unless seeded, which
    moved Benchy's room ridge from run to run. Both callers pass a fixed `rng`, and the ridge is the same twice."""
    import numpy as np
    import skimage.morphology as M
    from shapely.geometry import Polygon
    from ajslice.optimize import openings, pattern
    seen = []
    real = M.medial_axis

    def spy(*a, **kw):
        seen.append(kw.get("rng"))
        return real(*a, **kw)
    monkeypatch.setattr(M, "medial_axis", spy)
    F = Polygon([(0, 0), (0.40, 0), (0.40, 0.24), (0, 0.24)])       # a rectangle: many equal-distance ties
    r1 = openings._skeleton(F, 0.004)
    r2 = openings._skeleton(F, 0.004)
    pattern.thin_skeleton(F, 0.05)
    assert seen and all(s is not None for s in seen), seen
    assert np.array_equal(np.asarray(r1[1]), np.asarray(r2[1]))
