"""The DR4 validation's arithmetic: on-board mission time to a Julian date, the intervals of the gaps, and the matching of observed to forecast transits, on made values."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation" / "dr4"))
import check_scans  # noqa: E402
import fetch_regions  # noqa: E402


def test_the_reference_revolution_of_mission_time_is_j2015():
    assert abs(float(check_scans.obmt_to_jd(1717.6256 * 21600e9)) - 2457023.75) < 1e-6
    assert abs(float(check_scans.obmt_to_jd((1717.6256 + 4) * 21600e9)) - (2457023.75 + 4 * 365.25 / 1461)) < 1e-6


def test_a_forecast_transit_inside_a_gap_is_not_counted_as_missed():
    forecast = {"1": [(10.0, 0.0, 0.1), (11.0, 0.0, 0.1), (12.0, 0.0, 0.1)]}
    seen = {"1": [(10.0, 0.0, 0.1, 9), (12.5, 0.0, 0.1, 9)]}
    result = check_scans.compare(seen, forecast, gaps=[(10.9, 11.1)])
    assert (result["observed_matched"], result["predicted_in_gaps"], result["observed_share_of_predicted_outside_gaps"]) == (1, 1, 0.5)


def test_a_region_code_is_a_healpix_cell_one_level_a_digit():
    assert fetch_regions.cell_of("0") == (0, 0)
    assert fetch_regions.cell_of("B3") == (1, 47)
    assert fetch_regions.cell_of("32132") == (4, 3 * 256 + int("2132", 4))


def test_a_cell_with_too_few_fitting_sources_gives_no_value():
    import ruwe_scale

    key = np.array([7, 7, 7, 7, 7, 9, 9])
    table = ruwe_scale.medians(key, np.array([1.0, 5.0, 2.0, 4.0, 3.0, 8.0, 9.0]))
    found = ruwe_scale.look(table, np.array([7, 9, 8, 11]))
    assert found[0] == 3.0 and np.isnan(found[1:]).all()


def test_the_documented_ruwe_is_recovered_from_sources_made_with_it():
    import ruwe_scale

    generator = np.random.default_rng(5)
    nu_eff = generator.uniform(1.3, 1.5, 6000)
    uwe = np.exp(generator.uniform(0.0, 3.0, 6000))
    nu = generator.integers(300, 900, 6000).astype(float)
    ruwe = ruwe_scale.ruwe_from_uwe(uwe, nu, 1.1 + 0.4 * (nu_eff - 1.4), 2.2)
    z0 = ruwe_scale.fit_z0(uwe, ruwe, nu, nu_eff)
    assert abs(z0 / 2.2 - 1) < 0.02
    assert abs(np.median(ruwe_scale.implied_u0(uwe, ruwe, nu, 2.2)) - 1.1) < 0.01
    assert ruwe_scale.ruwe_from_uwe(np.array([50.0]), np.array([500.0]), 1.0, 2.2)[0] < 50.0 / 2.2


def test_the_offset_width_of_transits_is_recovered_and_is_zero_without_one():
    import noise

    generator = np.random.default_rng(9)
    variance = np.full(4000, 0.0016)
    mean = generator.normal(0.0, np.sqrt(variance + 0.03**2))
    assert abs(noise.offset_width(mean, variance, 4000) - 0.03) < 0.002
    assert noise.offset_width(generator.normal(0.0, 0.01, 4000), np.full(4000, 0.0016), 4000) == 0.0


@pytest.mark.torch_cpu
def test_a_face_on_circular_orbit_moves_north_then_east_along_the_scan():
    pytest.importorskip("torch")
    import orbits

    row = {"period": 100.0, "t_periastron": 0.0, "eccentricity": 0.0, "semi_major_axis": 2.0, "pos_ascending_node": 0.0, "arg_periastron": 0.0, "inclination": 0.0}
    jd = orbits.REFERENCE_JD + np.array([0.0, 25.0])
    assert orbits.signal(row, jd, np.zeros(2)) == pytest.approx([2.0, 0.0], abs=1e-12)  # along north
    assert orbits.signal(row, jd, np.full(2, np.pi / 2)) == pytest.approx([0.0, 2.0], abs=1e-12)  # along east


@pytest.mark.torch_cpu
def test_the_excess_noise_is_rescaled_by_u0_and_is_zero_below_it():
    pytest.importorskip("torch")
    import orbits

    epsilon = 0.1 * np.sqrt(3)  # equation 4.21's value for equal errors of 0.1 and a unit weight error of 2
    assert orbits.rescaled(epsilon, 2.0, 1.0) == pytest.approx(epsilon)
    assert orbits.rescaled(epsilon, 2.0, 2.0) == 0.0 and orbits.rescaled(0.0, 0.9, 0.5) == 0.0


def scans(count, seed):
    """A five-parameter design of `count` measurements at random angles and times, and its generator."""
    generator = np.random.default_rng(seed)
    psi, t = generator.uniform(0, 2 * np.pi, count), generator.uniform(-2.75, 2.75, count)
    plx = np.sin(2 * np.pi * t + psi)
    return np.column_stack([np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), plx]), generator


@pytest.mark.torch_cpu
def test_a_scatter_that_gives_equation_421_an_excess_gives_none_under_agis_downweighting():
    pytest.importorskip("torch")
    import orbits

    x, generator = scans(900, 3)
    error = np.full(900, 0.2)
    observed = generator.normal(0.0, 0.2, 900)  # noise of the errors; this draw's chi-square is above n, so equation 4.21 with every weight 1 gives an excess
    assert np.sum((orbits.weighted_residuals(x, observed, error**2, np.ones(900)) / error) ** 2) > 900 - 6
    assert orbits.downweighted_excess(x, observed, error) == 0.0


@pytest.mark.torch_cpu
def test_gross_outliers_do_not_make_excess_noise():
    pytest.importorskip("torch")
    import orbits

    x, generator = scans(900, 4)
    error = np.full(900, 0.2)
    observed = generator.normal(0.0, 0.2, 900)
    observed[::50] += 2.0  # 2 percent of the measurements, 10 errors away
    assert orbits.downweighted_excess(x, observed, error) < 0.04


@pytest.mark.torch_cpu
def test_a_large_excess_is_found_a_little_low_as_the_downweights_cut_its_wings():
    pytest.importorskip("torch")
    import orbits

    x, generator = scans(4000, 5)
    error = np.full(4000, 0.2)
    observed = generator.normal(0.0, np.hypot(0.2, 0.4), 4000)
    assert 0.34 < orbits.downweighted_excess(x, observed, error) < 0.40


@pytest.mark.torch_cpu
def test_a_bin_of_the_score_holds_the_held_stars_of_its_edges_and_a_thin_one_is_left_out():
    pytest.importorskip("torch")
    import orbits

    size = np.concatenate([np.full(30, 1.2), np.full(25, 4.0), np.full(19, 20.0)])
    held = np.ones(size.size, bool)
    held[:5] = False
    x = np.where(size < 2, 0.1, -0.2)
    table = orbits.binned(orbits.SIZE_EDGES, size, held, x, np.full(size.size, 0.1), np.full(size.size, np.nan), np.full(size.size, 3.0))
    assert [(row["bin"], row["ln_ruwe"]["n"]) for row in table] == [([0, 1.5], 25), ([3, 8], 25)]
    assert table[0]["ln_ruwe_with_factor"]["median"] == pytest.approx(0.0) and table[0]["ln_excess_noise"] is None
