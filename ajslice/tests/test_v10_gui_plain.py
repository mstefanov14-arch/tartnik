"""
v1.0: the plain-language table `ajslice/ui/plain.py` — framework-free, no Qt.

The critical words are the fail or warning layers, with a brief non-technical explanation of why, and the full
rationale in a dropdown — formatted for reading, not a wall of text.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from ajslice.model import Flag, ProcessProfile, Severity
from ajslice.progress import FailureRange
from ajslice.ui import _helpers as H
from ajslice.ui import plain as P

MEANING = {c: v[1] for c, v in H.CODE_INFO.items()}
CODES = ("SUPPORT", "OVERHANG", "ANGLE", "STEP", "GAP", "DROPPED", "CLEARANCE", "CONVERGE", "FILL_GAP", "OVERLAP",
         "SUBTRACE", "OPEN_MESH")


def prof():
    return ProcessProfile.from_nozzle(300)


@pytest.mark.parametrize("code", CODES)
def test_every_code_has_one_plain_sentence(code):
    for sev in ("fail", "warn"):
        s = P.code_sentence(code, sev)
        assert s and code not in s                         # no code names in the plain sentence
        assert not re.search(r"\d", s)                     # no numbers either
        assert P.word_count(s) <= 16
    assert P.code_sentence("NO_SUCH_CODE")                 # unknown codes still get a neutral line


def test_the_brief_examples_read_as_given():
    assert P.range_sentence(["SUPPORT"], [(9, 60)]) == "Layers 9–60: part of the shape sticks out with nothing under it."
    assert P.range_sentence(["OVERHANG"], [(9, 60)]) == "Layers 9–60: part of the shape sticks out with nothing under it."
    assert P.range_sentence(["ANGLE"], [(3, 3)]).endswith("leans further than the ink can stack.")
    assert P.range_sentence(["ANGLE"], [(3, 3)]).startswith("Layer 3: ")
    assert P.range_sentence(["GAP"], [(0, 4)]).endswith("The pattern is finer than one printed line at this size."[1:])
    assert P.range_sentence(["DROPPED"], [(0, 4)], "warn").endswith("finer than one printed line at this size.")
    for code in ("STEP", "CLEARANCE", "CONVERGE", "FILL_GAP"):
        assert P.range_sentence([code], [(1, 2)]).startswith("Layers 1–2: ")
    assert "no height" in P.zero_height_sentence()
    assert P.nothing_sentence().startswith("Nothing to print")
    assert "finer than one printed line" in P.pattern_sentence(3, 0)


def test_runs_label():
    assert P.runs_label([(5, 5)]) == "Layer 5"
    assert P.runs_label([(5, 9)]) == "Layers 5–9"
    assert P.runs_label([(5, 9), (12, 12)]) == "Layers 5–9 and 12"
    assert P.runs_label([(5, 9), (12, 12), (20, 30), (40, 41)]) == "Layers 5–9, 12 and 2 more ranges"
    assert P.runs_label([(1000, 1200)]) == "Layers 1,000–1,200"


def test_primary_code_prefers_the_cause_and_ignores_information():
    assert P.primary_code(["OVERHANG", "ANGLE"]) == "ANGLE"
    assert P.primary_code(["CLEARANCE", "SUPPORT"]) == "SUPPORT"
    assert P.primary_code(["LAYER", "CLASSIFY"]) is None


def test_word_count_excludes_numbers_and_units():
    assert P.word_count("199 of 200 layers fail.") == 3
    assert P.word_count("z = 1.0 µm") == 0
    assert P.word_count("812.8 × 60.0 × 400.0 µm · 14.54% below 40°") == 1
    assert P.word_count("Layers 0–199: a column leans") == 4
    assert P.word_count("199 of 200", numbers=True) == 3


def test_split_para_keeps_every_word_and_caps_the_length():
    # 2026-12-13 (1.9): mirrors the pipeline's OVERHANG line, which no longer ends the mesh-check clause with a number
    long = ("Layer 0 sits on the substrate. It is WARN because of OVERHANG: 1.8% of this layer's mesh surface faces "
            "down at less than 40° from the substrate (whole model 14.54%; the mesh check FAILs above 1%; per "
            "layer it marks amber at ≥ 1% of the layer's own surface — whether the layer fails is judged on its "
            "cross-section [ASSUMED]).")
    parts = P.split_para(long)
    assert len(parts) > 1
    assert all(P.word_count(p, numbers=True) <= P.MAX_PARA_WORDS for p in parts)
    assert " ".join(parts).split() == long.split()
    assert P.split_para("short line") == ["short line"]
    assert P.split_para("") == []
    blob = " ".join(["word"] * 130)
    assert all(P.word_count(p) <= P.MAX_PARA_WORDS for p in P.split_para(blob))


def _flags():
    return [Flag(Severity.FAIL, "ANGLE", "P000: 30.0° < critical 40° at k=5 (lean from the 2 um layer-height estimate "
                                         "[ASSUMED]; lean (ours))", k=5, feature_id="P000"),
            Flag(Severity.FAIL, "ANGLE", "P000: 31.5° < critical 40° at k=6 (lean (ours))", k=6, feature_id="P000"),
            Flag(Severity.FAIL, "SUPPORT", "S1 on k=20: an angled build below the critical angle — the cross-section "
                                           "reaches ≈4.20 µm beyond layer 19's (implied slope ≈ 25.5° < critical 40°), "
                                           "along 300 µm of its outline; allowed 2.38 µm per 2 µm [ASSUMED] layer",
                 k=20, feature_id="S1"),
            Flag(Severity.WARN, "CLEARANCE", "A–B: edge gap 41 µm < 60 µm at k=30 (overspray fuse risk)", k=30,
                 feature_id="A"),
            Flag(Severity.INFO, "LAYER", "k=5: info", k=5)]


def test_range_rationale_is_laid_out_for_reading():
    r = P.range_rationale(["ANGLE"], [(5, 6)], "fail", profile=prof(), flags=_flags()[:2], z_um=(11.0, 13.0),
                          code_meaning=MEANING)
    assert r.heading == "Why layers 5–6 fail"
    keys = [k for k, _ in r.rows]
    assert keys[:4] == ["Where", "Height", "Layers", "Checks"]
    rows = dict(r.rows)
    assert rows["Leans"] == "30.0° from the substrate"            # the worst lean, from the flags' own numbers
    assert rows["Limit"].startswith("40° from the substrate = 2.38 µm per 2 µm layer")
    assert rows["Features"] == "P000"
    assert any("Optimize for AJ" in b for b in r.bullets)
    assert r.basis and any("[ASSUMED]" in b for b in r.basis)       # the assumptions last, in the Basis
    assert all(P.word_count(p, numbers=True) <= P.MAX_PARA_WORDS for p in r.paragraphs())


def test_range_rationale_numbers_per_code():
    fl = _flags()
    r = P.range_rationale(["SUPPORT"], [(20, 20)], "fail", profile=prof(), flags=[fl[2]], code_meaning=MEANING)
    assert r.heading == "Why layer 20 fails"
    assert dict(r.rows)["Sticks out"] == "4.20 µm past the layer below"
    r = P.range_rationale(["CLEARANCE"], [(30, 30)], "warn", profile=prof(), flags=[fl[3]], code_meaning=MEANING)
    assert r.heading == "Why layer 30 is flagged"
    assert dict(r.rows)["Closest gap"] == "41 µm edge to edge"
    assert dict(r.rows)["Limit"].endswith("µm clearance")


def test_group_ranges_tells_each_reason_once_fail_first():
    fl = _flags()
    rng = [FailureRange(5, 6, 0.011, 0.013, "fail", ("ANGLE", "OVERHANG"), 2),
           FailureRange(20, 20, 0.041, 0.041, "fail", ("SUPPORT",), 1),
           FailureRange(30, 30, 0.061, 0.061, "warn", ("CLEARANCE",), 1),
           FailureRange(40, 41, 0.081, 0.083, "fail", ("ANGLE",), 2)]
    fl.append(Flag(Severity.FAIL, "ANGLE", "P001: 20.0° < critical 40° at k=40", k=40, feature_id="P001"))
    gs = P.group_ranges(rng, fl, max_groups=0)
    assert [(g.severity, g.code) for g in gs] == [("fail", "ANGLE"), ("fail", "SUPPORT"), ("warn", "CLEARANCE")]
    assert gs[0].runs == [(5, 6), (40, 41)] and gs[0].n_layers == 4
    assert gs[0].sentence() == "Layers 5–6 and 40–41: a column leans further than the ink can stack."


def test_layer_rationale_and_the_optimizer_reason():
    r = P.layer_rationale(12, severity="fail", codes=("SUPPORT", "LAYER"), z_um=25.0, allowed_um=2.38, dz_um=2.0,
                          n_spots=2, edge_fraction=0.031, source="SliceResult.explain_layer(k)", code_meaning=MEANING)
    rows = dict(r.rows)
    assert rows["Checks"] == "SUPPORT" and rows["Spots"].startswith("2 along")
    assert r.heading == "Why layer 12 fails"
    for code in ("SUPPORT", "ANGLE", "GAP"):
        assert P.word_count(P.optimize_reason(code)) <= 10
        assert P.optimize_action(code).startswith("The optimizer")
    assert P.optimize_reason(None, pattern=True) == P.OPT_REASON["PATTERN"]
    assert P.optimize_reason(None) == P.OPT_REASON_DEFAULT


def test_coverage_sentence():
    assert P.coverage_sentence(None, None) == "Coverage not available in this build."
    assert P.coverage_sentence(1.0, 0.0) == "Covers 100.0% — no gaps."
    assert "41 µm" in P.coverage_sentence(0.95, 41.0)


# --------------------------------------------------------------------------- #
# v1.0 fix round (blind, p5, M5)
# --------------------------------------------------------------------------- #
def test_a_fail_sentence_names_fail_layers_only():
    """A FAIL range whose first layer is WARN (SliceResult.failure_ranges) → the FAIL sentence starts at the
    first FAIL layer; the WARN layer gets its own WARN sentence from its own codes."""
    fl = [Flag(Severity.WARN, "OVERHANG", "k=0 overhang", k=0)]
    fl += [Flag(Severity.FAIL, "ANGLE", f"P001 leans at k={k}", k=k, feature_id="P001") for k in range(1, 5)]
    st = [SimpleNamespace(k=0, severity="warn", z_mm=0.002, codes=("OVERHANG",))]
    st += [SimpleNamespace(k=k, severity="fail", z_mm=0.002 * (k + 1), codes=("ANGLE",)) for k in range(1, 5)]
    rng = [FailureRange(0, 4, 0.002, 0.010, "fail", ("ANGLE", "OVERHANG"), 5)]
    gs = P.group_ranges(rng, fl, max_groups=0, statuses=st)
    assert [(g.severity, g.code, g.runs) for g in gs] == [("fail", "ANGLE", [(1, 4)]), ("warn", "OVERHANG", [(0, 0)])]
    assert gs[0].sentence().startswith("Layers 1–4: ")
    assert gs[1].sentence().startswith("Layer 0: ")
    assert P.group_ranges(rng, fl, max_groups=0)[0].runs == [(0, 4)]          # without statuses: as given


def test_one_layer_is_layer_not_layers():
    assert P.fix_layers("Layers 167: a gap closes.") == "Layer 167: a gap closes."
    assert P.fix_layers("(Layers 0) x") == "(Layer 0) x"
    assert P.fix_layers("Layers 0–3: a gap closes.") == "Layers 0–3: a gap closes."
    assert P.runs_label([(167, 167)]) == "Layer 167"


def test_detail_sentence_and_rationale_hold_the_numbers():
    d = {"plain": "At this size the scalloped edge (24 scallops, 66 µm apart) is finer than one printed line, so it "
                  "prints as a smooth outline. Optimizing keeps 6 larger scallops; all 24 need the part ≈ 1.9 mm tall.",
         "N": 24, "period_um": 65.6, "depth_um": 47.68, "p_min_um": 245.6, "printable_count": 6, "count_min": 6,
         "height_for_min_mm": 0.468, "height_for_all_mm": 1.873, "height_mm": 0.5}
    s = P.detail_sentence(d)
    assert "scalloped edge" in s and "smooth outline" in s and P.word_count(s) <= 20
    r = P.detail_rationale(d, 0, 249)
    rows = dict(r.rows)
    assert rows["Where"] == "k 0–249" and rows["Scallops"] == "24" and rows["Apart"].startswith("65.6 µm")
    assert rows["Keep all 24"] == "≈ 1,873 µm tall" and rows["At"] == "500 µm tall"
    assert any("6 larger scallops would print" in b for b in r.bullets)
    assert any("1.9 mm tall" in b for b in r.basis)
    none = P.detail_rationale(dict(d, printable_count=0), 0, 249)
    assert any(b.startswith("At this size no scallop prints; keeping 6 needs ≈ 468 µm tall") for b in none.bullets)
    assert P.optimize_reason("DETAIL") == P.OPT_REASON["DETAIL"]
