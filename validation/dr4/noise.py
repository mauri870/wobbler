"""The noise of Gaia DR4's along-scan epoch astrometry beyond independent CCDs, from the golden sample, and whether a common offset per transit is needed to simulate a single star.

usage: python validation/dr4/noise.py EPOCHDIR REGIONDIR OUT.npz            fit every quiet source (a part file a region)
       python validation/dr4/noise.py --report OUT.npz [--json PATH]         the tables and the test
EPOCHDIR holds the files of fetch_epochs.py, REGIONDIR those of fetch_regions.py. Quiet sources: in gaia_source with astrometry not taken from another table, ipd_frac_multi_peak 0, not flagged variable, with a ruwe, a magnitude and nu_eff_used_in_astrometry.
Each is fitted with six parameters (position, parallax, proper motion and the colour term, colour_factor_al) by weighted least squares to the CCD values that AGIS used, with centroid_pos_error_al as the errors; the sum of squares reproduces astrometric_chi2_al.
Per source: the chi-square per degree of freedom within transits (about the transit's weighted mean), and the width sigma_t of a Gaussian offset common to a transit's CCDs for which the transit mean residuals have their expected sum of squares,
sum of mean^2 / (variance of the mean + sigma_t^2) = transits - 6.
The halves are those of ruwe_scale.py (default_rng(1852) over each region's sources sorted by id). sigma_t(G) is the median over the fitting half in bins of G.
The test, on the held half, by G: sources are simulated at their own times, angles and errors, with independent CCD noise (a) and with sigma_t(G) added per transit (b), fitted the same way, and turned into a ruwe by wobbler.ruwe.ruwe_dr4.
The percentiles 50, 84 and 99 of the simulated ruwe are set against the catalogue's of the same sources.
Needs pyarrow and torch beside numpy."""
import argparse
import json
from pathlib import Path

import numpy as np

SPLIT_SEED, SIMULATION_SEED, PARAMETERS = 1852, 1855, 6
G_EDGES = (6, 9, 11, 12, 13, 14, 15, 16)
BAR = 0.10


def halves(path):
    """{source_id: True in the fitting half} of a region file, by the draw of ruwe_scale.py."""
    import pyarrow.parquet as pq

    ids = pq.read_table(path, columns=["source_id"])["source_id"].to_numpy()
    return ids, np.random.default_rng(SPLIT_SEED).random(ids.size) < 0.5


def halves_of_regions(directory):
    """{region: {source_id: True in the fitting half}}; one generator over the files in order, as ruwe_scale.load draws them."""
    import pyarrow.parquet as pq

    generator = np.random.default_rng(SPLIT_SEED)
    out = {}
    for path in sorted(Path(directory).glob("*.parquet")):
        ids = np.sort(pq.read_table(path, columns=["source_id"])["source_id"].to_numpy())
        out[path.stem] = dict(zip(ids.tolist(), (generator.random(ids.size) < 0.5).tolist()))
    return out


def design(t, sin, cos, parallax_factor, colour_factor):
    return np.column_stack([sin, t * sin, cos, t * cos, parallax_factor, colour_factor])


def solve(x, y, error):
    """The weighted least squares residuals y - x b."""
    q, _ = np.linalg.qr(x / error[:, None])
    w = y / error
    return (w - q @ (q.T @ w)) * error


def transit_terms(residual, error, transit):
    """(chi-square within transits, its degrees of freedom, the weighted mean of each transit, the variance of that mean)"""
    weight = 1.0 / error**2
    count = transit.max() + 1
    total = np.bincount(transit, weight, count)
    mean = np.bincount(transit, weight * residual, count) / total
    within = float(np.sum(weight * (residual - mean[transit]) ** 2))
    return within, residual.size - count, mean, 1.0 / total


def offset_width(mean, variance, expected):
    """sigma_t with sum mean^2 / (variance + sigma_t^2) = expected (0 where the sum at 0 is already at or below it)."""
    def excess(s):
        return np.sum(mean**2 / (variance + s * s)) - expected

    if expected <= 0 or excess(0.0) <= 0:
        return 0.0
    low, high = 0.0, 1.0
    while excess(high) > 0:
        high *= 2.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if excess(middle) > 0 else (low, middle)
    return 0.5 * (low + high)


def sources(epoch_path, region_path):
    """The quiet sources of one golden file with their epochs: yields (source_id, g, nu_eff, ruwe, chi2, n_good, arrays)."""
    import pyarrow.parquet as pq

    columns = ["source_id", "phot_g_mean_mag", "nu_eff_used_in_astrometry", "ruwe", "astrometric_chi2_al", "astrometric_n_good_obs_al", "ipd_frac_multi_peak", "phot_variable_flag", "astrometry_origin"]
    region = pq.read_table(region_path, columns=columns).to_pylist()
    quiet = {r["source_id"]: r for r in region
             if r["ruwe"] and r["phot_g_mean_mag"] and r["nu_eff_used_in_astrometry"] and r["ipd_frac_multi_peak"] == 0 and r["phot_variable_flag"] != "VARIABLE" and r["astrometry_origin"] in (None, "all_source_astrometry", "gaia_source")}
    wanted = ["source_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle", "parallax_factor_al", "colour_factor_al", "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al"]
    table = pq.read_table(epoch_path, columns=wanted)
    ids = table["source_id"].to_numpy()
    order = np.argsort(ids, kind="stable")
    unique, start = np.unique(ids[order], return_index=True)
    for index, source in enumerate(unique.tolist()):
        if source not in quiet:
            continue
        end = start[index + 1] if index + 1 < unique.size else ids.size
        rows = table.take(order[start[index]:end]).to_pylist()
        values = {key: [] for key in ("t", "sin", "cos", "plx", "colour", "y", "error", "transit")}
        number = 0
        for row in rows:
            if row["obs_time_bary_corr"] is None or row["parallax_factor_al"] is None:
                continue
            some = False
            for i, used in enumerate(row["used_by_agis_al"] or []):
                parts = (row["obs_time_tcb"][i], row["scan_pos_angle"][i], row["colour_factor_al"][i], row["centroid_pos_al"][i], row["centroid_pos_error_al"][i])
                if not used or any(p is None for p in parts):
                    continue
                time, angle, colour, position, error = parts
                values["t"].append((2455197.5 + (time + row["obs_time_bary_corr"]) * 1e-9 / 86400.0 - 2457936.875) / 365.25)
                values["sin"].append(np.sin(np.radians(angle)))
                values["cos"].append(np.cos(np.radians(angle)))
                values["plx"].append(row["parallax_factor_al"])
                values["colour"].append(colour)
                values["y"].append(position)
                values["error"].append(error)
                values["transit"].append(number)
                some = True
            number += some
        if number <= PARAMETERS + 4:
            continue
        r = quiet[source]
        arrays = {k: np.asarray(v, dtype=np.int64 if k == "transit" else float) for k, v in values.items()}
        yield source, r["phot_g_mean_mag"], r["nu_eff_used_in_astrometry"], r["ruwe"], r["astrometric_chi2_al"], r["astrometric_n_good_obs_al"], arrays


def fit(epoch_directory, region_directory, out):
    split = halves_of_regions(region_directory)
    for path in sorted(Path(epoch_directory).glob("*.parquet")):
        code = path.name.split("_")[0]
        part = Path(f"{out}.{code}.npz")
        if part.exists():
            continue
        records, epochs = [], []
        for source, g, nu_eff, ruwe, chi2, n_good, a in sources(path, Path(region_directory) / f"{code}.parquet"):
            x = design(a["t"], a["sin"], a["cos"], a["plx"], a["colour"])
            residual = solve(x, a["y"], a["error"])
            within, dof, mean, variance = transit_terms(residual, a["error"], a["transit"])
            records.append((source, g, nu_eff, ruwe, chi2, n_good, split[code][source], float(np.sum((residual / a["error"]) ** 2)), residual.size, within / dof, offset_width(mean, variance, mean.size - PARAMETERS), float(np.median(a["error"])), mean.size))
            epochs.append({k: a[k].astype(np.float32 if k != "t" else float) for k in ("t", "sin", "cos", "plx", "colour", "error")} | {"transit": a["transit"].astype(np.int16)})
        names = ("source_id", "g", "nu_eff", "ruwe", "chi2", "n_good", "fit_half", "chi2_here", "n", "within", "sigma_t", "error", "transits")
        columns = {name: np.array([r[i] for r in records]) for i, name in enumerate(names)}
        lengths = np.array([e["t"].size for e in epochs])
        for key in ("t", "sin", "cos", "plx", "colour", "error", "transit"):
            columns["epoch_" + key] = np.concatenate([e[key] for e in epochs])
        columns["epoch_length"] = lengths
        np.savez(part, **columns)
        print(f"{code}: {len(records)} quiet sources", flush=True)


def report(out, json_path=None):
    from wobbler.ruwe import ruwe_dr4

    parts = [np.load(p) for p in sorted(Path(out).parent.glob(Path(out).name + ".*.npz"))]
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    start = np.concatenate([[0], np.cumsum(data["epoch_length"])])
    ratio = data["chi2_here"] / data["chi2"]
    print(f"{data['g'].size} quiet sources; chi-square here over the catalogue's: median {np.median(ratio):.5f}, 99th percentile of |difference| {np.percentile(np.abs(ratio - 1), 99):.4f}; share with the catalogue's count of CCDs {np.mean(data['n'] == data['n_good']):.4f}")
    fitting = data["fit_half"].astype(bool)
    table, sigma = [], np.full(data["g"].size, np.nan)
    for low, high in zip(G_EDGES[:-1], G_EDGES[1:]):
        inside = (data["g"] >= low) & (data["g"] < high)
        if (inside & fitting).sum() < 30:
            continue
        width = float(np.median(data["sigma_t"][inside & fitting]))
        sigma[inside] = width
        table.append({"g": [low, high], "sources": int(inside.sum()), "ccd_error_mas": float(np.median(data["error"][inside])), "within_transit_chi2_per_dof": float(np.median(data["within"][inside])),
                      "sigma_t_mas_p16_p50_p84": [float(v) for v in np.percentile(data["sigma_t"][inside], [16, 50, 84])], "sigma_t_fitted": width})
        print(table[-1])
    generator = np.random.default_rng(SIMULATION_SEED)
    held = np.flatnonzero(~fitting & np.isfinite(sigma))
    simulated = {name: np.full(data["g"].size, np.nan) for name in ("independent", "with_offset")}
    for index in held:
        low, high = start[index], start[index + 1]
        error = data["epoch_error"][low:high].astype(float)
        transit = data["epoch_transit"][low:high].astype(np.int64)
        x = design(data["epoch_t"][low:high], *(data["epoch_" + k][low:high].astype(float) for k in ("sin", "cos", "plx", "colour")))
        noise = generator.standard_normal(error.size) * error
        offset = generator.standard_normal(transit.max() + 1)[transit] * sigma[index]
        for name, y in (("independent", noise), ("with_offset", noise + offset)):
            residual = solve(x, y, error)
            simulated[name][index] = np.sqrt(np.sum((residual / error) ** 2) / (error.size - PARAMETERS))
    nu = data["n"][held] - PARAMETERS
    ruwe = {name: ruwe_dr4(values[held], nu, data["g"][held], data["nu_eff"][held], device="cpu").numpy() for name, values in simulated.items()}
    test = []
    for low, high in zip(G_EDGES[:-1], G_EDGES[1:]):
        inside = (data["g"][held] >= low) & (data["g"][held] < high) & np.isfinite(ruwe["independent"]) & np.isfinite(ruwe["with_offset"])
        if inside.sum() < 100:
            continue
        row = {"g": [low, high], "held": int(inside.sum()), "catalogue_p50_p84_p99": [float(v) for v in np.percentile(data["ruwe"][held][inside], [50, 84, 99])]}
        for name in simulated:
            row[name + "_p50_p84_p99"] = [float(v) for v in np.percentile(ruwe[name][inside], [50, 84, 99])]
        gaps = {name: row[name + "_p50_p84_p99"][2] / row["catalogue_p50_p84_p99"][2] - 1 for name in simulated}
        row["p99_difference"] = gaps
        row["adopt_by_the_rule"] = bool(abs(gaps["independent"]) > BAR and abs(gaps["with_offset"]) <= BAR)
        test.append(row)
        print({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in row.items()})
    if json_path:
        Path(json_path).write_text(json.dumps({"sources": int(data["g"].size), "noise": table, "test": test}, indent=1) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--report")
    parser.add_argument("--json")
    arguments = parser.parse_args(argv)
    if arguments.report:
        report(arguments.report, arguments.json)
    else:
        fit(*arguments.paths)


if __name__ == "__main__":
    main()
