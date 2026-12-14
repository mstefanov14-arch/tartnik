"""The deposit check's cost (package E8 of the 1.8 line): a layer that repeats an earlier layer exactly is not built or
judged again, and the check's report is the same in every field as when every layer is built (``reuse=False``, the
check as package D5 wrote it).

Every stack here is SYNTHETIC (shapes built in the test, mm); every test runs at presets 300 (the values) and
300-LFP."""
# 2026-12-13 (1.9): the arc diameter's profile field is arc_diameter_um (the earlier name is still read): renamed here
from __future__ import annotations

import random

import pytest
import shapely
from shapely.geometry import box

from ajslice.model import ProcessProfile
from ajslice.slicer import deposit_support as D

PRESETS = ("300", "300-LFP")


def profile(preset: str) -> ProcessProfile:
    if preset == "300":
        return ProcessProfile.from_nozzle(300, arc_diameter_um=30.0, layer_height_um=2.0, critical_angle_deg=40.0)
    return ProcessProfile.from_nozzle(preset)


def _z(n: int, h: float) -> list:
    return [(k + 0.5) * h for k in range(n)]


def _report(rep: D.DepositSupportReport) -> dict:
    return dict(n_layers=rep.n_layers, n_pieces=rep.n_pieces, shares=list(rep.shares), threshold=rep.threshold,
                findings=[(f.k, f.kind, f.area_mm2, f.share, f.xy_mm, f.step_mm, f.message()) for f in rep.findings])


def _count_builds(monkeypatch) -> list:
    """Count the deposits the check builds (`review.deposit`, which it imports when called)."""
    import ajslice.review as R
    calls = []
    real = R.deposit

    def counted(plan, k):
        calls.append(int(k))
        return real(plan, k)
    monkeypatch.setattr(R, "deposit", counted)
    return calls


def _lattice(cells: int = 4, pitch: float = 0.15, wall: float = 0.06):
    """SYNTHETIC: a square lattice plate, `cells` × `cells` square holes."""
    outer = box(0.0, 0.0, cells * pitch + wall, cells * pitch + wall)
    holes = [box(wall + i * pitch, wall + j * pitch, (i + 1) * pitch, (j + 1) * pitch)
             for i in range(cells) for j in range(cells)]
    return outer.difference(shapely.union_all(holes))


@pytest.mark.parametrize("preset", PRESETS)
def test_a_lattice_gives_the_same_flags_and_report_with_and_without_reuse(preset, monkeypatch):
    from ajslice.optimize.contracts import SectionStack
    from ajslice.pipeline import slice_sections
    P = profile(preset)
    h = P.layer_height_mm
    lat = _lattice()
    pad = box(1.2, 0.0, 1.35, 0.15)                     # starts in mid-air on layer 8, then stands on itself
    w = 0.15
    half = box(0.75 + 0.8 * w, 0.0, 0.75 + 1.8 * w, w)   # on layer 14: most of it past the edge of the ledge below
    ledge = box(0.75 - w, 0.0, 0.75 + w, w)              # the lattice's own edge is at x = 0.66
    secs = ([lat] * 8 + [shapely.union_all([lat, pad])] * 4 + [shapely.union_all([lat, ledge])] * 2
            + [shapely.union_all([lat, half])] + [lat] * 55)
    st = SectionStack(secs, _z(len(secs), h), h, "SYNTH_e8_lattice")
    plan = slice_sections(st, P).plan
    keys = set(plan.__dict__)
    calls = _count_builds(monkeypatch)
    fast = D.check_deposit_support(plan)
    n_fast = len(calls)
    exact = D.check_deposit_support(plan, reuse=False)
    assert _report(fast) == _report(exact)
    kinds = {(f.k, f.kind) for f in fast.findings}
    assert (8, "nothing") in kinds                     # the pad in mid-air (as printed)
    assert any(k == 14 and kind == "mostly" for k, kind in kinds)
    # the repeated lattice layers were not built again (at 300-LFP the bead widens layer by layer up to its tallest
    # measured stack, 50 layers, so the layers below that differ in width and are all built)
    assert len(calls) - n_fast == plan.n_layers and n_fast < plan.n_layers - 10
    assert set(plan.__dict__) == keys                   # no cache of the check left on the plan


def _random_stack(rng: random.Random, P: ProcessProfile):
    """SYNTHETIC: 56 layers drawn from 4 random sections (unions of 1–3 boxes and discs), so that some layers repeat an
    earlier one, and now and then a layer that prints nothing (56: at 300-LFP the bead widens up to layer 50, so only
    the layers above it can repeat)."""
    from shapely.geometry import Point

    def shape():
        parts = []
        for _ in range(rng.randint(1, 3)):
            x, y = rng.uniform(0.0, 0.5), rng.uniform(0.0, 0.5)
            if rng.random() < 0.5:
                parts.append(box(x, y, x + rng.uniform(0.06, 0.25), y + rng.uniform(0.06, 0.25)))
            else:
                parts.append(Point(x, y).buffer(rng.uniform(0.03, 0.12), quad_segs=8))
        return shapely.union_all(parts)
    pool = [shape() for _ in range(4)]
    secs = []
    for i in range(56):
        if i and rng.random() < 0.1:
            secs.append(shapely.Polygon())
        elif secs and rng.random() < 0.5 and not secs[-1].is_empty:
            secs.append(secs[-1])
        else:
            secs.append(rng.choice(pool))
    return secs


@pytest.mark.slow
@pytest.mark.parametrize("preset", PRESETS)
def test_the_reusing_path_and_the_exact_path_agree_on_random_stacks(preset, monkeypatch):
    from ajslice.optimize.contracts import SectionStack
    from ajslice.pipeline import slice_sections
    P = profile(preset)
    h = P.layer_height_mm
    calls = _count_builds(monkeypatch)
    built = layers = 0
    for seed in range(3):                                # seeded: the same stacks every run
        rng = random.Random(1800 + seed)
        secs = _random_stack(rng, P)
        plan = slice_sections(SectionStack(secs, _z(len(secs), h), h, f"SYNTH_e8_random_{seed}"), P).plan
        for share in (None, 0.2):
            n0 = len(calls)
            fast = _report(D.check_deposit_support(plan, share=share))
            built += len(calls) - n0
            layers += plan.n_layers
            assert fast == _report(D.check_deposit_support(plan, share=share, reuse=False)), (seed, share)
    assert built < layers                                # the reusing path was taken
