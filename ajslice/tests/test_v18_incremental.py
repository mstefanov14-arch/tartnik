"""A layer's results reused inside one optimizer call or repair loop are the results computed
from scratch — byte for byte (`ajslice.slicer.reuse`, `docs/v1.8/INCREMENTAL_SLICE.md`).

The fast part: the store's own rules on toy functions (tier0), one small model and one small repair at both presets.
The long part (`slow`): 20 synthetic models at presets 300 and 300-LFP — one layer's section changed slightly, sliced
incrementally (after the unchanged stack, in one store) and from scratch, compared field by field (`slicepair.differences`),
in exact form with which objects are shared (`reuse._canon`), and as the written `.lsp` bytes.
Every model here is synthetic (`SYNTH_`, fixtures/); no third-party model is read.
"""
from __future__ import annotations

from collections import namedtuple
from pathlib import Path

import pytest
import shapely
from shapely.geometry import Polygon

from ajslice.slicer import reuse

FIX = Path(__file__).resolve().parents[2] / "fixtures"


@pytest.fixture(autouse=True)
def _proof_mode(monkeypatch):
    """Every store these tests open runs in proof mode (`reuse.VERIFY`): kept only when replayed exactly, every reuse
    checked against the stage computed afresh."""
    monkeypatch.setattr(reuse, "VERIFY", True)


def _mismatches() -> int:
    return sum(v["mismatches"] for v in reuse.stats.values())
PRESETS = ("300", "300-LFP")


# --------------------------------------------------------------------------------------------- the store (tier0)
class _Box:
    def __init__(self, v):
        self.v = v
        self.tag = None


def _counting(fn):
    calls = []

    def f(*a):
        calls.append(a)
        return fn(*a)
    return f, calls


@pytest.mark.tier0
def test_same_inputs_reuse_and_changed_inputs_compute():
    f, calls = _counting(lambda p, k: (p.buffer(k).area, [k, "x"]))
    sq = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    with reuse.scope(verify=False) as st:  # (the normal path: a reuse is not recomputed)
        a = st.call("t", f, sq, 0.5)
        b = st.call("t", f, Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]), 0.5)   # equal, another object
        c = st.call("t", f, sq, 0.25)
        d = st.call("t", f, Polygon([(0, 0), (1, 0), (1, 1), (0, 1.0000000000000002)]), 0.5)   # one ulp
    assert a == b and a is not b and len(calls) == 3
    assert c != a and d[0] == pytest.approx(a[0])


@pytest.mark.tier0
def test_float_bits_and_shared_objects_are_part_of_the_key():
    f, calls = _counting(lambda x: [x])
    shared = [1.0]
    with reuse.scope(verify=False) as st:  # (the normal path: a reuse is not recomputed)
        st.call("t", f, 0.0)
        st.call("t", f, -0.0)                    # equal as numbers, not as bytes: computed again
        st.call("t", f, (shared, shared))
        st.call("t", f, ([1.0], [1.0]))          # equal values, not the same object twice: computed again
    assert len(calls) == 4


@pytest.mark.tier0
def test_strings_count_by_value():
    f, calls = _counting(lambda s: s.upper())
    with reuse.scope(verify=False) as st:  # (the normal path: a reuse is not recomputed)
        st.call("t", f, "wall" + str(1))
        st.call("t", f, "".join(["wa", "ll1"]))  # equal string, another object
    assert len(calls) == 1


@pytest.mark.tier0
def test_attribute_changes_are_replayed_and_argument_objects_given_back():
    def f(box, other):
        box.tag = ("set", box.v)
        return [box, other, box.tag]
    with reuse.scope(verify=False) as st:  # (the normal path: a reuse is not recomputed)
        b1, o1 = _Box(3), _Box(4)
        r1 = st.call("t", f, b1, o1)
        b2, o2 = _Box(3), _Box(4)
        r2 = st.call("t", f, b2, o2)             # kept: no call, the same effects
    assert reuse.stats["t"]["hits"] >= 1
    assert r2[0] is b2 and r2[1] is o2 and b2.tag == ("set", 3) and r2[2] is b2.tag
    assert r1[0] is b1 and b1.tag is r1[2]


@pytest.mark.tier0
def test_unseen_in_place_mutation_is_a_mismatch_in_proof_mode():
    def f(box):
        box.v.append(1)                          # not an attribute change: the replay check refuses it
        return len(box.v)
    m0 = reuse.stats["t2"]["mismatches"]
    with reuse.scope() as st:
        x, y = _Box([]), _Box([])
        assert st.call("t2", f, x) == 1 and st.call("t2", f, y) == 1
    assert x.v == [1] and y.v == [1] and reuse.stats["t2"]["mismatches"] == m0 + 2


@pytest.mark.tier0
def test_proof_mode_checks_every_reuse_and_returns_the_computed_result():
    f, calls = _counting(lambda b: [b.v, b])
    with reuse.scope(verify=True) as st:
        r1 = st.call("t4", f, _Box(2.0))
        b = _Box(2.0)
        r2 = st.call("t4", f, b)
    assert len(calls) == 2 and r2[1] is b and r1[0] == r2[0]
    assert reuse.stats["t4"]["replayed"] >= 1 and reuse.stats["t4"]["mismatches"] == 0
    f2, calls2 = _counting(lambda x: x * 2)
    with reuse.scope(verify=False) as st:
        st.call("t5", f2, 3)
        st.call("t5", f2, 3)
    assert len(calls2) == 1                      # normal runs: reused, not recomputed


@pytest.mark.tier0
def test_no_store_and_off_compute_directly():
    f, calls = _counting(lambda x: x + 1)
    assert reuse.active() is None and reuse.call("t", f, 1) == 2
    with reuse.scope(enabled=False):
        with reuse.scope() as inner:             # a scope inside "off" opens nothing
            assert inner is None
            reuse.call("t", f, 1)
            reuse.call("t", f, 1)
    assert len(calls) == 3


@pytest.mark.tier0
def test_a_full_store_drops_old_entries_and_still_answers():
    f, calls = _counting(lambda x: [x] * 50)
    with reuse.scope(max_bytes=2000) as st:
        out = [st.call("t", f, i) for i in range(40)] + [st.call("t", f, i) for i in range(40)]
        assert st.nbytes <= 2000
    assert out[:40] == out[40:] and len(calls) > 40


@pytest.mark.tier0
def test_inline_numbers_write_the_generic_bytes():
    import struct
    head = reuse._canon([])[0][:-8]                   # a list's header without its length
    for v in (0.25, -0.0, (1.0, 2.0)):
        assert reuse._canon([v])[0] == head + struct.pack("<Q", 1) + reuse._canon(v)[0]
    pair = (1.0, 2.0)
    a, b = reuse._canon([pair, pair])[0], reuse._canon([pair, tuple([1.0, 2.0])])[0]   # (a literal would be folded)
    assert a != b                                      # a shared vertex tuple is not an equal copy


class _Slotted:
    __slots__ = ("u", "v")


_P = namedtuple("_P", "a b")          # (module level: a result is kept only when pickle can find its class)


@pytest.mark.tier0
def test_named_tuples_are_kept_and_unset_slots_count():
    f, calls = _counting(lambda p: p.a + p.b)
    with reuse.scope(verify=False) as st:  # (the normal path: a reuse is not recomputed)
        st.call("t3", f, _P(1.0, 2.0))
        st.call("t3", f, _P(1.0, 2.0))
    assert len(calls) == 1
    a, b = _Slotted(), _Slotted()
    a.u = b.u = 1.0
    b.v = None
    assert reuse._canon(a)[0] != reuse._canon(b)[0]


@pytest.mark.tier0
def test_bound_is_registered():
    from ajslice import assumptions
    names = {(a.module, a.name) for a in assumptions.all_assumptions()}
    assert ("ajslice.slicer.reuse", "REUSE_STORE_MAX_BYTES") in names


# --------------------------------------------------------------------------------------------- slices
def _stack(rel: str, preset: str, h_mm: float):
    from ajslice.baseline import _profile
    from ajslice.io.stl import load_mesh
    from ajslice.optimize.stack import stack_from_mesh
    prof = _profile(preset)
    return stack_from_mesh(load_mesh(FIX / rel), prof, target_height_mm=h_mm, max_width_mm=8.0), prof


def _changed(stack, k: int):
    """`stack` with layer k's section moved 0.5 µm in x (a slight change of one layer)."""
    from ajslice.optimize.stack import derive
    secs = list(stack.sections)
    g = secs[k]
    assert g is not None and not g.is_empty
    secs[k] = shapely.affinity.translate(g, 0.0005, 0.0)
    return derive(stack, sections=secs)


def _same(a, b, tmp: Path) -> None:
    """Field by field, in exact form (values and shared objects), and as the written .lsp bytes."""
    from ajslice.lisp.emit import emit_lisp
    from ajslice.slicepair import _strip, differences
    assert differences(a, b) == []
    ca, cb = _strip(a), _strip(b)
    for r in (ca, cb):
        r.work = None                            # (work counts: compared by `differences` above)
    assert reuse._canon(ca.plan)[0] == reuse._canon(cb.plan)[0]
    files = []
    for i, r in enumerate((a, b)):
        d = tmp / f"lsp{i}"
        emit_lisp(r.plan, d, name="Part")
        files.append(sorted((p.name, p.read_bytes()) for p in d.rglob("*.lsp")))
    assert files[0] == files[1] and files[0]


def _incremental_equals_scratch(rel: str, preset: str, h_mm: float, tmp: Path) -> dict:
    from ajslice.pipeline import slice_sections
    st, prof = _stack(rel, preset, h_mm)
    k = next(k for k in range(st.n_layers // 2, st.n_layers) if st.sections[k] is not None
             and not st.sections[k].is_empty)
    st2 = _changed(st, k)
    with reuse.scope(enabled=False):
        scratch = slice_sections(st2, prof)
        plain = slice_sections(st, prof)
    h0 = {s: dict(v) for s, v in reuse.stats.items()}
    m0 = _mismatches()
    with reuse.scope(verify=True):                       # proof mode: every reuse checked against a fresh computation
        first = slice_sections(st, prof)
        inc = slice_sections(st2, prof)
    with reuse.scope(verify=False):                      # the normal runs' path: the reuse itself is returned
        slice_sections(st, prof)
        fast = slice_sections(st2, prof)
    _same(plain, first, tmp / "a")
    _same(scratch, inc, tmp / "b")
    _same(scratch, fast, tmp / "c")
    assert _mismatches() == m0
    return {s: {q: v[q] - h0.get(s, {}).get(q, 0) for q in v} for s, v in reuse.stats.items()}


@pytest.mark.parametrize("preset", PRESETS)
def test_small_model_incremental_equals_scratch(preset, tmp_path):
    d = _incremental_equals_scratch("synthetic_mm/SYNTH_mm_bar_posts.stl", preset, 0.04, tmp_path)
    assert d["classify: layer pass"]["hits"] > 0          # the unchanged layers were reused


@pytest.mark.parametrize("preset", PRESETS)
def test_repair_with_reuse_equals_repair_without(preset, tmp_path):
    from ajslice.optimize.repair import fail_layers, repair_until_printable
    from ajslice.pipeline import slice_sections
    st, prof = _stack("synthetic_v160/SYNTH_v160_table.stl", preset, 0.06)
    res = slice_sections(st, prof)
    assert fail_layers(res)                              # (the model fails: the repair has rounds to run)
    out = []
    m0 = _mismatches()
    for on, verify in ((False, False), (True, False), (True, True)):    # off, the normal path, proof mode
        with reuse.scope(enabled=on, verify=verify):
            s2, reps, r2 = repair_until_printable(st, prof, res, max_rounds=3)
        out.append((s2, reps, r2))
    sa, ra, xa = out[0]
    for i, (sb, rb, xb) in enumerate(out[1:]):
        assert [shapely.to_wkb(g) if g is not None else None for g in sa.sections] == \
            [shapely.to_wkb(g) if g is not None else None for g in sb.sections]
        assert [(r.summary, r.details, r.params) for r in ra] == [(r.summary, r.details, r.params) for r in rb]
        _same(xa, xb, tmp_path / str(i))
    assert _mismatches() == m0


SLOW_MODELS = (
    "synthetic/SYNTH_bowl30_w50_h100.stl", "synthetic/SYNTH_cyl_tilt30_d60_h400.stl",
    "synthetic/SYNTH_strut_drop_lean45_h100.stl", "synthetic/SYNTH_wall_w100_l1000_h100.stl",
    "synthetic/SYNTH_minscale_two_prisms.stl", "synthetic/SYNTH_strut_tilt20_d40_h200.stl",
    "synthetic_mm/SYNTH_mm_hooks.stl", "synthetic_mm/SYNTH_mm_stack.stl",
    "synthetic_qa4/SYNTH_qa4_eye_pin.stl", "synthetic_qa4/SYNTH_qa4_pattern.stl",
    "synthetic_qa4/SYNTH_qa4_rings_round.stl", "synthetic_v160/SYNTH_v160_arch.stl",
    "synthetic_v160/SYNTH_v160_gear.stl", "synthetic_v160/SYNTH_v160_mug.stl", "synthetic_v160/SYNTH_v160_table.stl",
    "synthetic_v160/SYNTH_v160_frustum_out41.stl", "synthetic_v160/SYNTH_v160_plate_holes.stl",
    "synthetic_v170/SYNTH_v170_hooked.stl", "synthetic_v170/SYNTH_v170_kr_base.stl",
    "synthetic_v170/SYNTH_v170_tilted_bore.stl",
)


@pytest.mark.slow
@pytest.mark.nightly
@pytest.mark.parametrize("preset", PRESETS)
@pytest.mark.parametrize("rel", SLOW_MODELS)
def test_twenty_models_one_layer_changed(rel, preset, tmp_path):
    _incremental_equals_scratch(rel, preset, 0.1, tmp_path)
