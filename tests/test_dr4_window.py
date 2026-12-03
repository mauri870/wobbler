"""The DR4 window of wobbler.simulate_fit: its epochs, the noise it shares with the other windows, DR4's per-CCD error and ruwe. Test functions: the oracle for the ruwe is a plain numpy least squares of one case."""
import numpy as np
import pytest

from wobbler import gaiafit, orbit, ruwe, scan

pytestmark = pytest.mark.torch_cpu

ORBIT = orbit.Orbit(period_days=325.0, ecc=0.2, t_peri_days=-110.0, omega=1.1)
G, NU = 14.0, 1.5


def make_scan(low, high, n=80, seed=0):
    rng = np.random.default_rng(seed)
    return scan.Scan(jd=np.sort(rng.uniform(low, high, n)), psi=rng.uniform(0, np.pi, n), plx_factor=rng.uniform(-0.9, 0.9, n))


def run(s, a1=0.0, cases=200, **kwargs):
    arguments = {"a1_au": a1, "parallax_mas": np.array([2.0]), "G": G, "n_orient": cases, "seed": 7, "nu_eff": NU, "uwe_factor": 1.0, "device": "cpu", **kwargs}
    found = gaiafit.simulate_fit(s, ORBIT, **arguments)
    return {name: {key: np.asarray(value) for key, value in window.items()} for name, window in found.windows.items()}


def sigma4():
    return float(gaiafit.dr4_ccd_error(G)) / 9**0.5


def u0_dr4():
    return float(ruwe._dr4(*(__import__("torch").tensor([v], dtype=__import__("torch").float64) for v in (G, NU)), "cpu")[1][0])


def test_the_default_windows_stay_dr3_and_dr2():
    assert set(run(make_scan(2456892.0, 2457900.0), cases=5)) == {"DR3", "DR2"}


def test_dr4_ccd_errors_are_the_table_and_nan_outside_it():
    assert float(gaiafit.dr4_ccd_error(9.125)) == pytest.approx(0.099229) and float(gaiafit.dr4_ccd_error(15.875)) == pytest.approx(0.320034)
    assert np.isnan(float(gaiafit.dr4_ccd_error(8.9))) and np.isnan(float(gaiafit.dr4_ccd_error(16.1)))


def test_on_epochs_both_windows_hold_dr4_draws_the_same_noise_as_dr3():
    found = run(make_scan(2456892.0, 2457900.0), windows={name: gaiafit.WINDOWS[name] for name in ("DR3", "DR4")})
    assert np.array_equal(found["DR3"]["n_epochs"], found["DR4"]["n_epochs"])
    scaled3 = (found["DR3"]["parallax_mas"] - 2.0) / float(gaiafit.epoch_error(G))
    scaled4 = (found["DR4"]["parallax_mas"] - 2.0) / (sigma4() * u0_dr4())
    assert scaled4 == pytest.approx(scaled3, abs=1e-8), "the same standard normals, each window with its own error"


def test_dr4_holds_the_epochs_before_dr3_began_and_after_it_ended():
    found = run(make_scan(2456864.0, 2458869.0), cases=5, windows={name: gaiafit.WINDOWS[name] for name in ("DR3", "DR4")})
    assert (found["DR4"]["n_epochs"] > found["DR3"]["n_epochs"]).all()


def test_the_dr4_ruwe_is_dr4s_of_the_unbinned_unit_weight_error():
    s = make_scan(2456864.0, 2458869.0, n=40, seed=3)
    rng = np.random.default_rng(5)
    noise = {"keep": np.ones((1, 40), bool), "z_err": rng.normal(size=(1, 40)), "z_extra": np.zeros((1, 40)), "extra": np.zeros(1)}
    found = run(s, cases=1, noise=noise, windows={"DR4": gaiafit.WINDOWS["DR4"]})["DR4"]
    t, psi, plx = (s.jd.numpy() - gaiafit.DR4_REFERENCE_JD) / 365.25, s.psi.numpy(), s.plx_factor.numpy()
    observed = 2.0 * plx + noise["z_err"][0] * sigma4() * u0_dr4()
    design = np.column_stack([np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), plx])
    residual = observed - design @ np.linalg.lstsq(design, observed, rcond=None)[0]
    chi2 = float(np.sum((residual / sigma4()) ** 2))
    uwe = np.sqrt((40 * 8 * u0_dr4() ** 2 + chi2) / (40 * 9 - 6))
    assert found["uwe"].item() == pytest.approx(uwe, rel=1e-9)
    assert found["ruwe"].item() == pytest.approx(float(ruwe.ruwe_dr4(uwe, 40 * 9 - 6, G, NU, device="cpu")), rel=1e-9)
    assert np.isnan(found["excess_noise"].item()), "DR4's excess noise is not simulated"


def test_a_single_star_has_a_dr4_ruwe_near_one_and_an_orbit_raises_it():
    s = make_scan(2456864.0, 2458869.0)
    single = run(s, cases=2000, windows={"DR4": gaiafit.WINDOWS["DR4"]})["DR4"]
    orbiting = run(s, a1=0.5, cases=200, windows={"DR4": gaiafit.WINDOWS["DR4"]})["DR4"]
    assert np.median(single["ruwe"]) == pytest.approx(1.0, abs=0.05), np.median(single["ruwe"])
    assert np.median(orbiting["ruwe"]) > 3.0, np.median(orbiting["ruwe"])
    assert abs(np.mean(single["parallax_mas"]) - 2.0) < 4 * np.std(single["parallax_mas"]) / np.sqrt(2000)


@pytest.mark.parametrize("change,word", (({"nu_eff": None}, "nu_eff"), ({"binned": False, "position": (10.0, 10.0)}, "binned")))
def test_the_dr4_window_refuses_what_it_cannot_scale(change, word):
    with pytest.raises(ValueError, match=word):
        run(make_scan(2456892.0, 2457900.0), cases=2, windows={"DR4": gaiafit.WINDOWS["DR4"]}, **change)


def test_a_gost_export_is_cut_to_dr4s_window(tmp_path):
    path = tmp_path / "gost.csv"
    path.write_text(",".join(scan.COLUMNS) + "\n" + "".join(f"{jd},0.1,0.5\n" for jd in (2456860.0, 2456870.0, 2457000.0, 2458900.0)))
    assert scan.Scan.from_gost(path, window="DR4", device="cpu").jd.tolist() == [2456870.0, 2457000.0]


def test_the_scanning_law_of_gaiamock_does_not_give_dr4():
    with pytest.raises(ValueError, match="DR4"):
        scan.Scan.from_position(10.0, 10.0, window="DR4")


def test_a_colour_that_dr4s_unit_weight_scale_does_not_cover_is_not_ok_in_dr4_alone():
    """Gaia DR3 4317613116704348928, G 11.11 and nu_eff 1.709, gave NaN in the DR4 window with ok True."""
    s = make_scan(2456864.0, 2458869.0)
    found = run(s, cases=5, G=11.11, nu_eff=1.709, windows={name: gaiafit.WINDOWS[name] for name in ("DR3", "DR4")}, parameters=True)
    assert not found["DR4"]["ok"].any(), found["DR4"]
    assert found["DR3"]["ok"].all() and np.isfinite(found["DR3"]["pmra_mas_yr"]).all()
    covered = run(s, cases=5, G=11.11, nu_eff=1.5, windows={"DR4": gaiafit.WINDOWS["DR4"]}, parameters=True)["DR4"]
    assert covered["ok"].all() and np.isfinite(covered["pmra_mas_yr"]).all()
