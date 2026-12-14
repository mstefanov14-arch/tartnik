"""v1.3: hsa.battery_grade never returns a negative tier density (Builder E: the defaults' ρ̄ 0.016 gave one)."""
import pytest
from ajslice import hsa


@pytest.mark.parametrize("rho", [0.005, 0.016, 0.03, 0.068, 0.2, 0.4])
def test_grade_densities_non_negative_and_mean_kept(rho):
    grade, notes = hsa.battery_grade(rho)
    ds = [d for _, d in grade]
    assert all(d >= 0.0 for d in ds)
    if len(ds) > 1:
        assert all(d >= hsa.TOP_DENSITY_MIN - 1e-9 for d in ds)
        assert abs(sum(ds) / len(ds) - rho) < 0.01                 # the mean kept (equal tiers)
        assert ds == sorted(ds, reverse=True)                      # denser at the collector


def test_grade_unchanged_at_a_normal_mean():
    grade, notes = hsa.battery_grade(0.3)
    assert len(grade) == 3 and not any("top tier" in n for n in notes)
