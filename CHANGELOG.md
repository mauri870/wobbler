# Changelog

## Unreleased

- A call on `device="cpu"` no longer opens the GPU device. `torch.compile` of a GPU build of torch asks for the GPU while it compiles for the CPU, so with such a build a CPU call runs eagerly until the process has used the GPU. The CPU build of torch compiles as before. Outside the compiler, the Kepler iteration of CPU tensors now works on blocks of 131,072 elements into buffers that it uses again. On a ROCm build, a repeated `epoch_astrometry.grid_search` of 400 epochs (periods of 10 to 10,000 days) takes 2.13 s on one thread, against 1.99 s compiled and 3.15 s for the plain eager iteration, and 0.83 s on 16 threads, against 0.90 s and 1.42 s.
- `simulate_fit` fits a DR4 window (`wobbler.WINDOWS["DR4"]`, given by name in `windows`) beside DR3's and DR2's, with the same standard normals on every window, DR4's per-CCD error by G (`wobbler.dr4_ccd_error`, `tables/dr4_ccd_error.json`) times u0(G, nu_eff), and DR4's `ruwe`. Its excess noise is not simulated (NaN). The default windows are still DR3 and DR2.
- `Scan.from_gost(path, window="DR4")` cuts a GOST export to DR4's data; `Scan.from_position` refuses DR4, since gaiamock's scanning law there is DR3's.

## 0.2.0 - 2026-12-03

- `wobbler.ruwe.ruwe_dr4`: Gaia DR4's `ruwe` of a unit weight error on DR4's scale, by the definition of section 4.1.7.1 of the DR4 documentation, with z0(G) and u0(G, nu_eff) fitted to DR4's published columns (`tables/ruwe_dr4.json`). The simulation still predicts the DR3 and DR2 windows only.
- `validation/dr4/`: scripts that fetch DR4's bulk files, compare GOST's forecast with DR4's observed transits and fit the tables above.
- `validation/dr4/orbits.py`: the RUWE and excess noise of stars with a published DR4 astrometric orbit, predicted from the orbit and the scan and compared with `all_source_astrometry`. On 2,932 held stars the median of ln(archive / predicted RUWE) is -0.001 and its half width 0.026.
- `validation/dr4/orbits.py`: the predicted excess noise is solved with AGIS's downweights (Lindegren et al. 2012, section 5.1.2 and equation 66). With every measurement at weight 1 it ran 5 percent above `all_source_astrometry`'s in the median.

## 0.1.0 - 2026-11-24

First release.

- `simulate_fit`, `observe` and `fit_five_parameter`: the batched forward model of Gaia's five-parameter fit for stars with a companion, on a CPU or a GPU. It gives the RUWE, the excess noise and the fitted parallax of many orbits at once, in the DR3 and DR2 windows.
- The unit weight error is calibrated to Gaia DR3 by default: sqrt(f(G)^2 + B(G)^2 (w^2 - 1)) for a raw value w, with `wobbler.uwe_factor` (f, from DR3 single stars), `wobbler.orbit_factor` (B, from 60,940 DR3 orbit stars) and `wobbler.calibrated_uwe`. `uwe_factor=1` gives the raw simulation.
- `simulate_fit` with `device=None` runs on the GPU from 700 cases a call when PyTorch sees one, and on the CPU below.
- `Scan.from_gost`, `Scan.from_position`, `wobbler.sources.scan_from_source_id` and `wobbler.sources.scan_from_epoch_astrometry` (provisional, for the draft DR4 data model).
- A companion that gives light: `flux_ratio` and `primary_mass`.
- `wobbler.light`: orbit and mass functions in NumPy, with no PyTorch.
- `wobbler.joker`: rejection sampling of orbits from radial velocities.
- `wobbler.epoch_astrometry.grid_search`: a search for an astrometric orbit in along-scan positions.
- `wobbler.results.to_table`: the results as a table.
- `simulate_fit(..., parameters=True)` adds the fitted proper motion (`pmra_mas_yr`, `pmdec_mas_yr`) and the formal errors of the parallax and the proper motion (`parallax_error_mas`, `pmra_error_mas_yr`, `pmdec_error_mas_yr`) to the result of each window. The default result is unchanged.
- gaiamock's unbinned mode, off by default: `simulate_fit(..., binned=False, position=(ra, dec))`, `fit_five_parameter(..., binned=False)`, `Scan.from_position(..., binned=False)` and `wobbler.unbinned` (one measurement per CCD, the epoch errors rescaled by the median RUWE of the sky position). The map `healpix_16_med_ruwe.npz` is not shipped; `wobbler.unbinned` says how to fetch it. With `binned=False` the default `uwe_factor` is `wobbler.unbinned_factor(G)`, the median ratio of Gaia DR3's RUWE to the unbinned mode's in bands of G from 9 to 16, fitted on 19,600 DR3 single stars; `uwe_factor=1` gives the raw simulation. The mode is for single stars and weak orbits.
