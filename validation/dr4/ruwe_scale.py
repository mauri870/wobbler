"""Gaia DR4's RUWE from the unit weight error of the release's own columns, by the definition of section 4.1.7.1 of the DR4 documentation (equations 4.13 to 4.20,
https://gea.esac.esa.int/archive/documentation/GDR4/Data_processing/chap_cu3ast/sec_cu3ast_intro/ssec_cu3ast_errormodel.html):

    nu = astrometric_n_good_obs_al - 6,  u = sqrt(astrometric_chi2_al / nu)
    u_S = u / u0(G, nu_eff)
    ruwe = G^-1( G(u_S; nu) / z0(G); nu ),  with G(u; nu) = sqrt(9 nu / 2) (u^(2/3) - 1 + 2 / (9 nu))

The documentation draws z0(G) (its figure 4.4) and defines u0 as a percentile, and tabulates neither; both are fitted here from the published columns.

usage: python validation/dr4/ruwe_scale.py REGIONDIR [--json PATH] [--package DIR] [--check G NU_EFF CHI2 N_GOOD RUWE]
REGIONDIR holds the files of fetch_regions.py. The sources of each file, sorted by source id, are split by one draw of numpy.random.default_rng(1852) into a fitting half and a held half.
In each bin of G, z0 is the value at which the u0 implied by the fitting half's ruwe scatters least (median absolute ln) about its median in cells of nu_eff_used_in_astrometry; u0 is that median. A cell with fewer than MINIMUM_CELL sources takes the median of the wider cell; a bin of G with fewer than MINIMUM_BIN fitting sources has no value.
Reported on the held half by G: the share covered and the percentiles of ln(ruwe / predicted); z0 and u0 per bin; and with --check the prediction for one source.
--package writes the tables that wobbler.ruwe reads for DR4 (ruwe_dr4_z0.csv.gz, ruwe_dr4_u0.csv.gz and ruwe_dr4.json with their provenance and the accuracy on the held half) into DIR.
Needs pyarrow beside numpy."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

SEED, MINIMUM_CELL, MINIMUM_BIN, SEARCH_SOURCES = 1852, 5, 100, 20000
G_EDGES = np.concatenate([np.arange(7.0, 11.0, 0.25), np.arange(11.0, 13.99, 0.1), np.arange(14.0, 21.01, 0.25)])
WIDTHS = (0.02, 0.1)  # the width of a nu_eff cell (per micron), and of the wider cell
REPORT_G = (7, 9, 11, 12, 13, 14, 16, 18, 21)


def gaussianised(u, nu):
    """Equation 4.16."""
    return np.sqrt(9.0 * nu / 2.0) * (u ** (2.0 / 3.0) - 1.0 + 2.0 / (9.0 * nu))


def inverse(z, nu):
    """The unit weight error whose gaussianised value is z (NaN where there is none)."""
    base = 1.0 - 2.0 / (9.0 * nu) + z * np.sqrt(2.0 / (9.0 * nu))
    return np.where(base > 0, base, np.nan) ** 1.5


def ruwe_from_uwe(uwe, nu, u0, z0):
    return inverse(gaussianised(uwe / u0, nu) / z0, nu)


def implied_u0(uwe, ruwe, nu, z0):
    with np.errstate(invalid="ignore", divide="ignore"):
        return uwe / inverse(z0 * gaussianised(ruwe, nu), nu)


def load(directory):
    """{"g", "nu_eff", "uwe", "ruwe", "nu", "fit"} of the sources of every region that have a RUWE, a magnitude, an effective wavenumber and more than 6 good observations."""
    import pyarrow.parquet as pq

    generator = np.random.default_rng(SEED)
    parts = {key: [] for key in ("g", "nu_eff", "uwe", "ruwe", "nu", "fit")}
    for path in sorted(Path(directory).glob("*.parquet")):
        table = pq.read_table(path, columns=["source_id", "phot_g_mean_mag", "nu_eff_used_in_astrometry", "ruwe", "astrometric_chi2_al", "astrometric_n_good_obs_al"])
        column = {name: table[name].to_numpy(zero_copy_only=False) for name in table.schema.names}
        order = np.argsort(column["source_id"], kind="stable")
        fit = generator.random(order.size) < 0.5
        chi2, good, ruwe, g, nu_eff = (np.asarray(column[name], dtype=float)[order] for name in ("astrometric_chi2_al", "astrometric_n_good_obs_al", "ruwe", "phot_g_mean_mag", "nu_eff_used_in_astrometry"))
        nu = good - 6
        with np.errstate(divide="ignore", invalid="ignore"):
            uwe = np.sqrt(chi2 / nu)
        keep = np.isfinite(uwe) & (uwe > 0) & (nu > 0) & np.isfinite(ruwe) & (ruwe > 0) & np.isfinite(g) & np.isfinite(nu_eff)
        for key, values in (("g", g), ("nu_eff", nu_eff), ("uwe", uwe), ("ruwe", ruwe), ("nu", nu), ("fit", fit)):
            parts[key].append(values[keep])
    return {key: np.concatenate(values) for key, values in parts.items()}


def medians(key, values):
    """(sorted cell keys, the median of each, its count)"""
    order = np.lexsort((values, key))
    key, values = key[order], values[order]
    unique, start, count = np.unique(key, return_index=True, return_counts=True)
    middle = 0.5 * (values[start + (count - 1) // 2] + values[start + count // 2])
    return unique, middle, count


def look(table, key):
    unique, middle, count = table
    index = np.clip(np.searchsorted(unique, key), 0, len(unique) - 1)
    found = (unique[index] == key) & (count[index] >= MINIMUM_CELL)
    return np.where(found, middle[index], np.nan)


def scatter(z0, uwe, ruwe, nu, cell):
    with np.errstate(invalid="ignore", divide="ignore"):
        value = np.log(implied_u0(uwe, ruwe, nu, z0))
    ok = np.isfinite(value)
    if not ok.any():
        return np.inf
    residual = value[ok] - look(medians(cell[ok], value[ok]), cell[ok])
    residual = residual[np.isfinite(residual)]
    return float(np.median(np.abs(residual))) if residual.size else np.inf


def fit_z0(uwe, ruwe, nu, nu_eff, low=0.7, high=8.0):
    cell = np.floor(nu_eff / WIDTHS[0]).astype(np.int64)
    for points in (50, 40):
        grid = np.exp(np.linspace(np.log(low), np.log(high), points))
        best = int(np.argmin([scatter(z, uwe, ruwe, nu, cell) for z in grid]))
        low, high = grid[max(best - 1, 0)], grid[min(best + 1, points - 1)]
    return float(grid[best])


def fit_scale(data):
    """(z0 per bin of G, NaN where a bin has too few sources; [(table of the narrow cells, table of the wide cells) or None per bin]) from the fitting half."""
    generator = np.random.default_rng(SEED)
    bins = np.clip(np.searchsorted(G_EDGES, data["g"], side="right") - 1, -1, len(G_EDGES) - 2)
    bins = np.where((data["g"] >= G_EDGES[0]) & (data["g"] < G_EDGES[-1]), bins, -1)
    z0, tables = np.full(len(G_EDGES) - 1, np.nan), [None] * (len(G_EDGES) - 1)
    for index in range(len(G_EDGES) - 1):
        rows = np.flatnonzero(data["fit"] & (bins == index))
        if rows.size < MINIMUM_BIN:
            continue
        some = generator.choice(rows, min(SEARCH_SOURCES, rows.size), replace=False)
        z0[index] = fit_z0(data["uwe"][some], data["ruwe"][some], data["nu"][some], data["nu_eff"][some])
        u0 = implied_u0(data["uwe"][rows], data["ruwe"][rows], data["nu"][rows], z0[index])
        ok = np.isfinite(u0)
        tables[index] = tuple(medians(np.floor(data["nu_eff"][rows][ok] / width).astype(np.int64), u0[ok]) for width in WIDTHS)
    return z0, tables, bins


def predict(data, z0, tables, bins):
    out = np.full(data["g"].size, np.nan)
    for index, table in enumerate(tables):
        if table is None:
            continue
        rows = np.flatnonzero(bins == index)
        narrow, wide = (look(t, np.floor(data["nu_eff"][rows] / width).astype(np.int64)) for t, width in zip(table, WIDTHS))
        u0 = np.where(np.isfinite(narrow), narrow, wide)
        with np.errstate(invalid="ignore"):
            out[rows] = ruwe_from_uwe(data["uwe"][rows], data["nu"][rows], u0, z0[index])
    return out


def package(directory, z0, tables, held_rows, regions):
    """Write the tables of wobbler.ruwe and their provenance."""
    directory = Path(directory)
    scale = ["g_low,g_high,z0"] + [f"{G_EDGES[i]:.2f},{G_EDGES[i + 1]:.2f},{z0[i]:.5f}" for i in range(len(z0)) if tables[i] is not None]
    cells = ["width,g_low,cell,u0"]
    for i, table in enumerate(tables):
        if table is None:
            continue
        for width, (cell, median, count) in zip(WIDTHS, table):
            cells += [f"{width},{G_EDGES[i]:.2f},{c},{m:.5f}" for c, m, n in zip(cell, median, count) if n >= MINIMUM_CELL]
    digests = {}
    for name, lines in (("ruwe_dr4_z0.csv.gz", scale), ("ruwe_dr4_u0.csv.gz", cells)):
        content = ("\n".join(lines) + "\n").encode()
        (directory / name).write_bytes(gzip.compress(content, mtime=0))
        digests[name] = hashlib.sha256(content).hexdigest()
    record = {"definition": "Gaia DR4 documentation, section 4.1.7.1, equations 4.13 to 4.20: https://gea.esac.esa.int/archive/documentation/GDR4/Data_processing/chap_cu3ast/sec_cu3ast_intro/ssec_cu3ast_errormodel.html",
              "fitted_by": "validation/dr4/ruwe_scale.py (z0 per bin of G, u0 per cell of G and nu_eff_used_in_astrometry, on a half of the sources drawn with seed 1852)",
              "data": "all_source_astrometry and gaia_source of the regions " + ", ".join(regions) + " from https://cdn.gea.esac.esa.int/Gaia/gdr4/ (validation/dr4/fetch_regions.py)",
              "sha256_of_the_uncompressed_files": digests, "lookup": "the bin of G; u0 of the nu_eff cell of width 0.02 per micron, else of 0.1; no value outside the fitted cells",
              "held_half": held_rows}
    (directory / "ruwe_dr4.json").write_text(json.dumps(record, indent=1) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("regions")
    parser.add_argument("--json")
    parser.add_argument("--package")
    parser.add_argument("--check", nargs=5, type=float, metavar=("G", "NU_EFF", "CHI2", "N_GOOD", "RUWE"))
    arguments = parser.parse_args(argv)
    data = load(arguments.regions)
    print(f"{data['g'].size} sources, {int(data['fit'].sum())} in the fitting half", flush=True)
    z0, tables, bins = fit_scale(data)
    predicted = predict(data, z0, tables, bins)
    with np.errstate(invalid="ignore"):
        residual = np.log(data["ruwe"] / predicted)
    held = ~data["fit"]
    rows = []
    for low, high in zip(REPORT_G[:-1], REPORT_G[1:]):
        for name, within in (("all", np.ones_like(held)), ("uwe over 1.5", data["uwe"] > 1.5)):
            mask = held & (data["g"] >= low) & (data["g"] < high) & within
            covered = mask & np.isfinite(residual)
            if covered.sum() < 20:
                continue
            r = residual[covered]
            rows.append({"g": [low, high], "sources": name, "held": int(mask.sum()), "covered": float(covered.sum() / mask.sum()), "ln_residual_p16_p50_p84": [float(v) for v in np.percentile(r, [16, 50, 84])],
                         "median_absolute": float(np.median(np.abs(r))), "p99_absolute": float(np.percentile(np.abs(r), 99))})
            print(f"G {low}-{high} {name}: held {mask.sum()}, covered {rows[-1]['covered']:.3f}, ln residual p16/50/84 {np.round(rows[-1]['ln_residual_p16_p50_p84'], 4)}, median abs {rows[-1]['median_absolute']:.4f}, p99 abs {rows[-1]['p99_absolute']:.4f}")
    scale = [{"g": [float(round(G_EDGES[i], 2)), float(round(G_EDGES[i + 1], 2))], "z0": float(z0[i]), "u0_median": float(np.median(tables[i][1][1]))} for i in range(len(z0)) if tables[i] is not None]
    for entry in scale:
        print(f"  G {entry['g']}: z0 {entry['z0']:.3f}, u0 (median of the wide cells) {entry['u0_median']:.3f}")
    result = {"sources": int(data["g"].size), "held": rows, "scale": scale}
    if arguments.check:
        g, nu_eff, chi2, good, ruwe = arguments.check
        one = {"g": np.array([g]), "nu_eff": np.array([nu_eff]), "nu": np.array([good - 6]), "uwe": np.array([np.sqrt(chi2 / (good - 6))])}
        which = np.clip(np.searchsorted(G_EDGES, one["g"], side="right") - 1, 0, len(G_EDGES) - 2)
        value = float(predict(one, z0, tables, which)[0])
        result["check"] = {"g": g, "uwe": float(one["uwe"][0]), "z0": float(z0[which[0]]), "predicted": value, "catalogue": ruwe}
        print("check:", result["check"])
    if arguments.package:
        package(arguments.package, z0, tables, rows, sorted(path.stem for path in Path(arguments.regions).glob("*.parquet")))
    if arguments.json:
        Path(arguments.json).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
