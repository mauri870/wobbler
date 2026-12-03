# woββler

[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)

wobbler models orbital motion and its impact on Gaia astrometric solutions. It predicts the RUWE, the excess noise, the parallax and the proper motion for thousands of orbits in parallel with PyTorch. The fit follows [gaiamock](https://github.com/kareemelbadry/gaiamock), with the RUWE calibrated to Gaia DR3.

If you use wobbler, please cite gaiamock (El-Badry et al. 2024).

<p>
<img src="docs/orbit-bh1.gif" alt="Gaia BH1's orbit, animated" width="25%">
<img src="docs/fig-bh1.png" alt="Gaia BH1 seen by wobbler" width="72%">
</p>

> Gaia BH1: the companion pulls the star off its parallax loop (left), the single-star fit misses Gaia's observations by about 1 mas (middle), and the RUWE for each tilt of the orbit (right). At the published orbit wobbler predicts a RUWE of 7.0 against Gaia's 7.64. The animation beside the figure shows the same orbit over Gaia DR3's 34 months, with the parallax removed: the star and the dark companion circle the barycentre (cross) on opposite sides as it moves across the sky.

<p>
<img src="docs/orbit-bh3.gif" alt="Gaia BH3's orbit, animated" width="27%">
<img src="docs/fig-bh3.png" alt="Gaia BH3 seen by wobbler" width="70%">
</p>

> Gaia BH3: Gaia DR3 saw 34 months of a 4,253-day orbit. wobbler predicts a RUWE of 4.03 against Gaia's 3.41, and the shift of the proper motion in right ascension, +6.24 against +6.08 mas/yr. In declination it predicts -0.56 against -0.06 mas/yr. The animation beside the figure shows one full orbit, with the parallax removed. The date turns red inside Gaia DR3's window, and the inset enlarges the dark companion, which moves less than 1 mas.

## Why

A companion pulls its star around the centre of mass of the pair. Gaia's astrometric solution fits the measured positions with the path of a single star, so part of the orbit goes into the fitted parallax and proper motion and the rest stays in the residuals, which the RUWE measures. Asking which companions a star's RUWE allows means simulating Gaia's scan and fit for many orbits and orientations. gaiamock fits one case at a time. wobbler fits them as a batch:

- **`simulate_fit`**: the calibrated RUWE, the excess noise and the fitted parallax of many orbits in the DR3 or DR2 window. With `device=None` it runs on the GPU from 700 cases a call and on the CPU below.
- **`fit_five_parameter`**: Gaia's five-parameter fit of given along-scan positions, with the proper motion, for many cases at once.
- **`Scan`**: Gaia's scan times and angles, from a GOST file, from the scanning law at a position (`Scan.from_position`, with the `gaiamock` extra) or from a Gaia source id.
- **`wobbler.light`**: orbit and mass functions in NumPy, without PyTorch.
- **`wobbler.joker`** and **`wobbler.epoch_astrometry`**: orbits from radial velocities, and a search for an astrometric orbit in along-scan positions.

For 14,400 cases of a 191-epoch scan, wobbler takes 0.034 s on 16 CPU threads and 0.008 s on the GPU in one batch, against 2.84 s for gaiamock (`benchmarks/bench.py`; the machine and versions are on the first line of each file in `benchmarks/results/`).

## Install

```text
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # rocm7.2 for AMD, cu128 for NVIDIA
uv pip install "wobbler[torch] @ git+https://github.com/mauri870/wobbler@v0.2.0"
```

Add the `gaiamock` extra for `Scan.from_position` (Gaia's scanning law at a sky position). Its unbinned mode, `simulate_fit(..., binned=False, position=(ra, dec))` with `Scan.from_position(..., binned=False)`, also needs `individual_ccds.zip` and `healpix_16_med_ruwe.npz` from the link in gaiamock's README, installed with `gaiamock-download`.

## Example

```python
import numpy as np
from wobbler import Orbit, Scan, simulate_fit

rng = np.random.default_rng(3)
scan = Scan(jd=np.sort(rng.uniform(2456891.5, 2457902.0, 70)), psi=rng.uniform(0, np.pi, 70), plx_factor=rng.uniform(-1, 1, 70))  # a synthetic scan
orbit = Orbit(period_days=185.59, ecc=0.45, t_peri_days=-1.1, omega=0.22)  # t_peri_days: days from JD 2457389.0
fit = simulate_fit(scan, orbit, a1_au=1.0, parallax_mas=np.array([2.0]), G=13.8, n_orient=300, seed=1, nu_eff=1.481)
print(np.median(fit.ruwe.numpy()))
```

For Gaia DR2, run with `uwe_factor=1` and calibrate the window's unit weight error:

```python
from wobbler.ruwe import u0_dr2
from wobbler.uwe_factor import calibrated_uwe_dr2

fit = simulate_fit(scan, orbit, a1_au=1.0, parallax_mas=np.array([2.0]), G=13.8, n_orient=300, seed=1, uwe_factor=1)
ruwe_dr2 = calibrated_uwe_dr2(13.8, fit.windows["DR2"]["uwe"]) / u0_dr2(13.8, 1.0)  # u0_dr2(G, bp_rp)
print(np.median(ruwe_dr2[fit.windows["DR2"]["ok"]].numpy()))
```

Gaia DR4 redefines the RUWE. `wobbler.ruwe.ruwe_dr4(uwe, degrees_of_freedom, G, nu_eff)` turns a unit weight error on DR4's scale into DR4's `ruwe`. The same `ruwe` is a different `uwe / u0` at each magnitude: at nu_eff 1.43, a DR4 `ruwe` of 1.4 is 1.72 at G 10, 2.4 at G 11.25 and 1.46 at G 16.

A DR4 window is fitted beside the others when it is named, on a scan read from a GOST export (`Scan.from_gost`):

```python
from wobbler import DR4_REFERENCE_JD, WINDOWS, Scan, simulate_fit

scan = Scan.from_gost("gost.csv")
fit = simulate_fit(scan, orbit, a1_au=1.0, parallax_mas=np.array([2.0]), G=13.8, nu_eff=1.481, windows={name: WINDOWS[name] for name in ("DR2", "DR3", "DR4")}, reference_jd=DR4_REFERENCE_JD, parameters=True)
```

`t_peri_days` counts from `reference_jd`. DR4's window takes the CCD error DR4 measured and gives DR4's `ruwe`; it does not simulate DR4's excess noise.

More in `examples/`.

## Licence

MIT. The formulas and constants in `gaiafit.py`, `uwe_factor.py`, `scan.py` and `orbit.py` follow gaiamock's source, which is MIT-licensed (`THIRD_PARTY/gaiamock-LICENSE`). The PyPI release of gaiamock declares GPL-3.0-or-later; wobbler imports it only through the optional `gaiamock` extra, and the `test` dependency group installs it.

This work uses data from the European Space Agency mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC).
