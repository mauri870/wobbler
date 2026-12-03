"""Gaia DR4's ruwe and excess noise of stars with a published astrometric orbit, predicted from the orbit and the scan, against all_source_astrometry's.

usage: python validation/dr4/orbits.py fetch OUTDIR REGIONDIR                    the orbits, their stars' rows and positions.csv
       python validation/gost_fetch.py OUTDIR/positions.csv GOSTDIR --from 2014-07-25T10:32:00 --to 2020-01-20T22:00:00
       python validation/dr4/orbits.py predict OUTDIR GOSTDIR NOISE GAPS         predictions.npz, with no archive value of ruwe or excess noise read into it
       python validation/dr4/orbits.py score OUTDIR REGIONDIR [--json PATH]

The sample: the Orbital and AstroSpectroSB1 solutions of nss_two_body_orbit of significance 10 or more in the eight regions of fetch_regions.py, of G 9 to 16 with a nu_eff, and Gaia BH1, BH2 and BH3.
The single-star solution that is predicted is AGIS's of all_source_astrometry, which DR4 keeps also where gaia_source holds the orbit's astrometry.
A prediction: the transits of GOST, less those inside the ASTRO intervals of GaiaGap and a random OBSERVED_LOSS of the rest; CCDS_PER_TRANSIT measurements a transit; the photocentre's orbit of the published elements; Gaussian noise of the median CCD error of quiet stars of that G (NOISE, the files of noise.py) times DR4's u0(G, nu_eff), fitted with
position, proper motion and parallax by least squares weighted with the error without u0. The unit weight error sqrt(chi2 / (n - 6)) goes through wobbler.ruwe.ruwe_dr4. The excess noise is equation 4.21 of the documentation's section 4.1.7 solved with AGIS's downweights (downweighted_excess; equation 4.21 with every measurement kept at weight 1 is higher than gaia_source's, 5 percent in the median on the sample), then rescaled by equation 4.23. The value is the median of DRAWS draws.
score: x = ln(ruwe of the archive / predicted), its median and half width (P84 - P16) / 2 by G, by period over the 5.5 years of the window, by eccentricity and by the predicted ruwe (the size of the wobble); the same of ln of the excess noise where both are over 0. The stars are split by the halves of ruwe_scale.py: the median of x per bin of G of the fitting half is reported as a factor and x on the held half is given without and with it.
Needs pyarrow, healpy and astropy beside numpy and torch."""
import argparse
import json
from pathlib import Path

import numpy as np

import check_scans
import noise as noise_module
from fetch_regions import ASTROMETRY, BASE, SOURCE, checked, drawn_regions, listing, read, region_of

ORBITS = "Non-single_stars/NssTwoBodyOrbit/"
ORBIT_COLUMNS = ("source_id", "solution_type", "period", "eccentricity", "t_periastron", "semi_major_axis", "inclination", "arg_periastron", "pos_ascending_node", "significance")
STAR_COLUMNS = ("source_id", "ra", "dec", "ruwe", "astrometric_excess_noise", "phot_g_mean_mag", "nu_eff_used_in_astrometry", "astrometric_n_good_obs_al")
KINDS, MINIMUM_SIGNIFICANCE, G_RANGE = ("Orbital", "AstroSpectroSB1"), 10.0, (9.0, 16.0)
# Gaia DR3's source ids and positions (degrees) of the three black holes, used to find their DR4 rows; a row farther than 5 arcsec from the position is refused
BLACK_HOLES = {"BH1": (4373465352415301632, 262.171208, -0.581092), "BH2": (5870569352746779008, 207.569718, -59.239010), "BH3": (4318465066420528000, 294.82785, 14.93092)}
CCDS_PER_TRANSIT, OBSERVED_LOSS, DRAWS, SEED = 9, 0.055, 20, 1856
PARAMETERS, ITERATIONS, OUTLIER_WEIGHT = 6, 6, 0.2  # the parameters of DR4's solution, the iterations of the downweights and the weight under which a measurement counts as an outlier
REFERENCE_JD, WINDOW_DAYS = 2457936.875, 2006.0
SIZE_EDGES = [(0, 1.5), (1.5, 3), (3, 8), (8, 999)]  # bins of the predicted ruwe, the size of the wobble as DR4 would read it


def region_code(source):
    """The level-12 HEALPix code of a source id, as the bulk files name their regions."""
    pixel = source // 2**35
    return f"{pixel // 4**12:X}" + "".join(str((pixel % 4**12 >> (2 * level)) & 3) for level in range(11, -1, -1))


def table_of(directory, files, code, columns):
    """The rows of every file of the folder whose region holds the code."""
    import pyarrow as pa

    names = sorted(n for n in files if code.startswith(region_of(n)) or region_of(n).startswith(code))
    parts = [read(checked(BASE + directory + n, files[n]), columns)[0] for n in names]
    return pa.concat_tables(parts, promote_options="permissive") if parts else None


def fetch(out, regions):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    astrometry, source, orbits = listing(ASTROMETRY), listing(SOURCE), listing(ORBITS)
    rows = []
    for code, _ in drawn_regions(list(astrometry)):
        table = table_of(ORBITS, orbits, code, ORBIT_COLUMNS)
        stars = pq.read_table(Path(regions) / f"{code}.parquet", columns=[c for c in STAR_COLUMNS])
        held = {r["source_id"]: r for r in stars.to_pylist()}
        found = 0
        for orbit in table.to_pylist():
            star = held.get(orbit["source_id"])
            if (star is None or orbit["solution_type"] not in KINDS or (orbit["significance"] or 0) < MINIMUM_SIGNIFICANCE or star["ruwe"] is None or star["nu_eff_used_in_astrometry"] is None
                    or star["phot_g_mean_mag"] is None or not G_RANGE[0] <= star["phot_g_mean_mag"] < G_RANGE[1] or orbit["semi_major_axis"] is None):
                continue
            rows.append(orbit | star | {"region": code, "name": ""})
            found += 1
        print(f"{code}: {table.num_rows} orbits, {found} in the sample", flush=True)
    for name, (identifier, ra, dec) in BLACK_HOLES.items():
        code = region_code(identifier)
        orbit = table_of(ORBITS, orbits, code, ORBIT_COLUMNS)
        orbit = orbit.filter(pc.equal(orbit["source_id"], pa.scalar(identifier, pa.int64()))).to_pylist()
        names = sorted(n for n in astrometry if code.startswith(region_of(n)))
        star = None
        for n in names:
            table = read(checked(BASE + ASTROMETRY + n, astrometry[n]), STAR_COLUMNS)[0]
            match = table.filter(pc.equal(table["source_id"], pa.scalar(identifier, pa.int64()))).to_pylist()
            if match:
                star = match[0]
                break
        for n in sorted(n for n in source if code.startswith(region_of(n))):
            if star is None:
                break
            table = read(checked(BASE + SOURCE + n, source[n]), ("source_id", "phot_g_mean_mag"))[0]
            match = table.filter(pc.equal(table["source_id"], pa.scalar(identifier, pa.int64()))).to_pylist()
            if match:
                star["phot_g_mean_mag"] = match[0]["phot_g_mean_mag"]
                break
        if not orbit or star is None or np.hypot((star["ra"] - ra) * np.cos(np.radians(dec)), star["dec"] - dec) * 3600 > 5:
            print(f"{name}: no row of {identifier} in nss_two_body_orbit and all_source_astrometry at its position; orbit rows {len(orbit)}", flush=True)
            continue
        chosen = next((o for o in orbit if o["semi_major_axis"] is not None), None)
        if chosen is None:
            print(f"{name}: its orbit rows ({[o['solution_type'] for o in orbit]}) give no semi-major axis", flush=True)
            continue
        rows.append(chosen | star | {"region": code, "name": name})
        print(f"{name}: {chosen['solution_type']}, period {chosen['period']:.1f} d", flush=True)
    pq.write_table(pa.Table.from_pylist(rows), out / "orbits.parquet")
    (out / "positions.csv").write_text("".join(f"s{r['source_id']},{r['ra']},{r['dec']}\n" for r in rows))
    print(f"{len(rows)} stars", flush=True)


def ccd_errors(noise_prefix):
    """(centres of G, median CCD error in mas) from the quiet stars that noise.py fitted."""
    parts = [np.load(p) for p in sorted(Path(noise_prefix).parent.glob(Path(noise_prefix).name + ".*.npz"))]
    g, error = (np.concatenate([p[k] for p in parts]) for k in ("g", "error"))
    edges = np.arange(G_RANGE[0], G_RANGE[1] + 0.25, 0.25)
    kept = [(0.5 * (a + b), float(np.median(error[(g >= a) & (g < b)]))) for a, b in zip(edges[:-1], edges[1:]) if ((g >= a) & (g < b)).sum() >= 10]
    return tuple(np.array(v) for v in zip(*kept))


def downweights(z):
    """AGIS's weight of a measurement at z normalized residuals: equation 66 of Lindegren et al. (2012, https://arxiv.org/abs/1112.4139)."""
    z = np.abs(z)
    t = z - 2
    return np.where(z <= 2, 1.0, np.where(z < 3, 1 - 1.773735 * t**2 + 1.141615 * t**3, np.exp(-z / 3)))


def weighted_residuals(x, y, variance, weight):
    """The residuals y - x b of the least squares with weights weight / variance, by the normal equations."""
    w = weight / variance
    weighted = x * w[:, None]
    return y - x @ np.linalg.solve(weighted.T @ x, weighted.T @ y)


def downweighted_excess(x, y, error):
    """AGIS's source excess noise (mas) of measurements y of errors `error` fitted with the design x: the inner iteration of Lindegren et al. (2012), section 5.1.2, which section 4.4.3 of DR4's documentation names for the secondary solution.
    For fixed downweights the excess is the smallest that brings the weighted sum of squares to nu = n - n_out - PARAMETERS, n_out the measurements of weight under OUTLIER_WEIGHT; the weights then follow from the residuals normalized by sqrt(error^2 + excess^2), ITERATIONS times, from initial
    weights of half the intersextile range of the normalized residuals of the unweighted fit."""
    standard = weighted_residuals(x, y, error**2, np.ones_like(y)) / error
    low, high = np.percentile(standard, [100 / 6, 500 / 6])
    weight = downweights(standard / ((high - low) / 2))
    epsilon = 0.0
    for _ in range(ITERATIONS):
        degrees = y.size - np.count_nonzero(weight < OUTLIER_WEIGHT) - PARAMETERS

        def squares(extra, weight=weight):
            variance = error**2 + extra * extra
            residual = weighted_residuals(x, y, variance, np.maximum(weight, 1e-12))
            return float(np.sum(weight * residual**2 / variance))

        epsilon = 0.0
        if squares(0.0) > degrees:
            below, above = 0.0, float(np.median(error))
            while squares(above) > degrees:
                above *= 2.0
            while above - below > 1e-4 * above:
                middle = 0.5 * (below + above)
                below, above = (middle, above) if squares(middle) > degrees else (below, middle)
            epsilon = 0.5 * (below + above)
        variance = error**2 + epsilon * epsilon
        weight = downweights(weighted_residuals(x, y, variance, np.maximum(weight, 1e-12)) / np.sqrt(variance))
    return epsilon


def rescaled(epsilon, uwe, u0):
    """Equation 4.23 of DR4's documentation, section 4.1.7.2: the excess noise that gaia_source gives."""
    if uwe <= 1.0 or uwe <= u0:
        return 0.0
    return float(epsilon * np.sqrt((uwe**2 - u0**2) / (uwe**2 - 1.0)))


def signal(row, jd, psi):
    """The along-scan offset in mas of the photocentre of the orbit of a row at the times jd."""
    from wobbler.orbit import kepler, thiele_innes

    anomaly = 2 * np.pi / row["period"] * ((jd - REFERENCE_JD) - row["t_periastron"])
    e = row["eccentricity"]
    eccentric = kepler(anomaly, e, device="cpu").numpy()
    x, y = np.cos(eccentric) - e, np.sqrt(1 - e**2) * np.sin(eccentric)
    a, b, f, g = (float(v) for v in thiele_innes(row["semi_major_axis"], np.radians(row["pos_ascending_node"]), np.radians(row["arg_periastron"]), np.radians(row["inclination"])))
    dec, ra = a * x + f * y, b * x + g * y
    return ra * np.sin(psi) + dec * np.cos(psi)


def predict(out, gost, noise_prefix, gaps):
    import pyarrow.parquet as pq

    from wobbler.ruwe import _dr4, ruwe_dr4
    import torch

    out = Path(out)
    rows = pq.read_table(out / "orbits.parquet", columns=[*ORBIT_COLUMNS, "ra", "dec", "phot_g_mean_mag", "nu_eff_used_in_astrometry", "name"]).to_pylist()
    scans = check_scans.predicted(gost)
    intervals = check_scans.astrometric_gaps(gaps)
    centres, errors = ccd_errors(noise_prefix)
    generator = np.random.default_rng(SEED)
    result = {k: [] for k in ("source_id", "uwe", "ruwe", "excess_noise", "transits")}
    for row in rows:
        scan = np.array(scans[str(row["source_id"])])
        scan = scan[~check_scans.in_gaps(scan[:, 0], intervals)]
        g, nu_eff = row["phot_g_mean_mag"], row["nu_eff_used_in_astrometry"]
        z0, u0 = (float(v[0]) for v in _dr4(torch.tensor([g], dtype=torch.float64), torch.tensor([nu_eff], dtype=torch.float64), "cpu"))
        sigma = float(np.interp(g, centres, errors))
        uwes, excess, degrees, transits = [], [], [], []
        for _ in range(DRAWS):
            kept = scan[generator.random(len(scan)) >= OBSERVED_LOSS]
            jd, psi, plx = (np.repeat(kept[:, k], CCDS_PER_TRANSIT) for k in range(3))
            t = (jd - REFERENCE_JD) / 365.25
            observed = signal(row, jd, psi) + generator.standard_normal(jd.size) * sigma * (u0 if np.isfinite(u0) else 1.0)
            x = np.column_stack([np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), plx])
            residual = noise_module.solve(x, observed, np.full(jd.size, sigma))
            nu = jd.size - PARAMETERS
            uwes.append(np.sqrt(np.sum((residual / sigma) ** 2) / nu))
            excess.append(rescaled(downweighted_excess(x, observed, np.full(jd.size, sigma)), uwes[-1], u0) if np.isfinite(u0) else np.nan)
            degrees.append(nu)
            transits.append(len(kept))
        ruwe = ruwe_dr4(np.array(uwes), np.array(degrees, dtype=float), g, nu_eff, device="cpu").numpy()
        for key, value in (("source_id", row["source_id"]), ("uwe", np.median(uwes)), ("ruwe", np.median(ruwe)), ("excess_noise", np.median(excess)), ("transits", np.median(transits))):
            result[key].append(value)
    np.savez(out / "predictions.npz", **{k: np.array(v) for k, v in result.items()})
    print(f"{len(rows)} predictions", flush=True)


def spread(x):
    low, middle, high = np.percentile(x, [16, 50, 84])
    return {"n": int(x.size), "median": float(middle), "half_width": float((high - low) / 2)}


def binned(edges, values, held, x, factor, y, ruwe_archive):
    """The score's rows of the held stars with low <= values < high for each (low, high) of edges; a bin of under 20 stars is left out."""
    table = []
    for low, high in edges:
        inside = held & (values >= low) & (values < high)
        if inside.sum() < 20:
            continue
        both = inside & np.isfinite(y)
        table.append({"bin": [low, high], "ln_ruwe": spread(x[inside]), "ln_ruwe_with_factor": spread((x - factor)[inside]), "ln_excess_noise": spread(y[both]) if both.sum() >= 20 else None,
                      "median_ruwe_archive": float(np.median(ruwe_archive[inside]))})
    return table


def score(out, regions, json_path=None):
    import pyarrow.parquet as pq

    out = Path(out)
    rows = pq.read_table(out / "orbits.parquet").to_pylist()
    pred = np.load(out / "predictions.npz")
    assert [r["source_id"] for r in rows] == pred["source_id"].tolist()
    column = {k: np.array([r[k] if r[k] is not None else np.nan for r in rows], dtype=float) for k in ("ruwe", "astrometric_excess_noise", "phot_g_mean_mag", "period", "eccentricity")}
    split = noise_module.halves_of_regions(regions)
    fitting = np.array([bool(split.get(r["region"], {}).get(r["source_id"], False)) for r in rows])
    sample = np.array([r["name"] == "" for r in rows])
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(column["ruwe"] / pred["ruwe"])
        y = np.log(column["astrometric_excess_noise"] / pred["excess_noise"])
    g, held = column["phot_g_mean_mag"], sample & ~fitting & np.isfinite(x)
    bins = {"all": [(0, 99)], "g": [(9, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16)], "period_over_window": [(0, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 1.0), (1.0, 99)], "eccentricity": [(0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)], "predicted_ruwe": SIZE_EDGES}
    values = {"all": g, "g": g, "period_over_window": column["period"] / WINDOW_DAYS, "eccentricity": column["eccentricity"], "predicted_ruwe": pred["ruwe"]}
    factor = np.zeros(len(rows))
    factors = []
    for low, high in bins["g"]:
        inside = (g >= low) & (g < high)
        training = inside & sample & fitting & np.isfinite(x)
        value = float(np.median(x[training])) if training.sum() >= 20 else 0.0
        factor[inside] = value
        factors.append({"g": [low, high], "fitting_sources": int(training.sum()), "ln_factor": value})
    result = {"sample": int(sample.sum()), "held": int(held.sum()), "factor_from_the_fitting_half": factors}
    for key, edges in bins.items():
        result[key] = binned(edges, values[key], held, x, factor, y, column["ruwe"])
    result["black_holes"] = [{"name": r["name"], "ruwe_predicted": float(pred["ruwe"][i]), "ruwe_archive": r["ruwe"], "excess_noise_predicted": float(pred["excess_noise"][i]), "excess_noise_archive": r["astrometric_excess_noise"], "g": r["phot_g_mean_mag"], "period": r["period"]}
                             for i, r in enumerate(rows) if r["name"]]
    text = json.dumps(result, indent=1)
    print(text)
    if json_path:
        Path(json_path).write_text(text + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("fetch", "predict", "score"))
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--json")
    arguments = parser.parse_args(argv)
    if arguments.command == "fetch":
        fetch(*arguments.paths)
    elif arguments.command == "predict":
        predict(*arguments.paths)
    else:
        score(*arguments.paths, json_path=arguments.json)


if __name__ == "__main__":
    main()
