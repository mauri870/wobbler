"""The scale of Gaia DR4's RUWE against the unit weight error of the release's own columns, uwe = sqrt(astrometric_chi2_al / (astrometric_n_good_obs_al - 6)).

usage: python validation/dr4/ruwe_scale.py REGIONDIR [--json PATH] [--table PATH.npz]
REGIONDIR holds the files of fetch_regions.py. The sources of each file, sorted by source id, are split by one draw of numpy.random.default_rng(1852) into a fitting half and a held half.
The table is the median of ln(ruwe / uwe) of the fitting half in cells of G, BP-RP and log10 uwe; where a cell holds fewer than MINIMUM sources it is that of its cell of G and log10 uwe, over all colours, and where that holds too few the source is not covered.
Reported on the held half, by G: the share of sources covered, and the 16th, 50th and 84th percentiles and the 99th percentile of the absolute value of ln(ruwe / (uwe x table)). For comparison, the same with the table in G and BP-RP alone (a factor that does not depend on uwe).
Needs pyarrow beside numpy."""
import argparse
import json
from pathlib import Path

import numpy as np

SEED, MINIMUM = 1852, 5
G_EDGES = np.concatenate([np.arange(3.0, 14.0, 0.1), np.arange(14.0, 21.01, 0.25)])
COLOUR_EDGES = np.arange(-0.5, 4.01, 0.25)
UWE_EDGES = np.arange(-0.3, 2.51, 0.05)  # log10 of the unit weight error
REPORT_G = (3, 9, 11, 12, 13, 14, 16, 18, 21)


def load(directory):
    """{"g", "colour", "uwe", "ruwe", "fit"} of the sources of every region that have a RUWE, a magnitude and more than 6 good observations."""
    import pyarrow.parquet as pq

    generator = np.random.default_rng(SEED)
    parts = {key: [] for key in ("g", "colour", "uwe", "ruwe", "fit")}
    for path in sorted(Path(directory).glob("*.parquet")):
        table = pq.read_table(path, columns=["source_id", "phot_g_mean_mag", "bp_rp", "ruwe", "astrometric_chi2_al", "astrometric_n_good_obs_al"])
        column = {name: table[name].to_numpy(zero_copy_only=False) for name in table.schema.names}
        order = np.argsort(column["source_id"], kind="stable")
        fit = generator.random(order.size) < 0.5
        chi2, good, ruwe, g, colour = (np.asarray(column[name], dtype=float)[order] for name in ("astrometric_chi2_al", "astrometric_n_good_obs_al", "ruwe", "phot_g_mean_mag", "bp_rp"))
        with np.errstate(divide="ignore", invalid="ignore"):
            uwe = np.sqrt(chi2 / (good - 6))
        keep = np.isfinite(uwe) & (uwe > 0) & (good > 6) & np.isfinite(ruwe) & (ruwe > 0) & np.isfinite(g)
        for key, values in (("g", g), ("colour", np.where(np.isfinite(colour), colour, -99.0)), ("uwe", uwe), ("ruwe", ruwe), ("fit", fit)):
            parts[key].append(values[keep])
    return {key: np.concatenate(values) for key, values in parts.items()}


def cells(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def keys(data, use_colour, use_uwe):
    g = cells(data["g"], G_EDGES)
    colour = np.where(data["colour"] < -90, len(COLOUR_EDGES), cells(data["colour"], COLOUR_EDGES)) if use_colour else np.zeros_like(g)
    uwe = cells(np.log10(data["uwe"]), UWE_EDGES) if use_uwe else np.zeros_like(g)
    return (g * 100 + colour) * 1000 + uwe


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
    found = (unique[index] == key) & (count[index] >= MINIMUM)
    return np.where(found, middle[index], np.nan)


def predict(data, use_uwe):
    """ln(ruwe / uwe) of the table made on the fitting half, for every source (NaN where not covered), and the table of the cells with colour."""
    fit = data["fit"]
    value = np.log(data["ruwe"] / data["uwe"])
    out = None
    first = None
    for use_colour in (True, False):
        key = keys(data, use_colour, use_uwe)
        table = medians(key[fit], value[fit])
        found = look(table, key)
        out = found if out is None else np.where(np.isfinite(out), out, found)
        first = table if first is None else first
    return out, first


def report(data, use_uwe):
    predicted, table = predict(data, use_uwe)
    residual = np.log(data["ruwe"] / data["uwe"]) - predicted
    held = ~data["fit"]
    rows = []
    for low, high in zip(REPORT_G[:-1], REPORT_G[1:]):
        for name, within in (("all", np.ones_like(held)), ("uwe over 1.5", data["uwe"] > 1.5)):
            mask = held & (data["g"] >= low) & (data["g"] < high) & within
            covered = mask & np.isfinite(residual)
            if covered.sum() < 20:
                continue
            r = residual[covered]
            rows.append({"g": [low, high], "sources": name, "held": int(mask.sum()), "covered": float(covered.sum() / mask.sum()),
                         "ln_residual_p16_p50_p84": [float(v) for v in np.percentile(r, [16, 50, 84])], "ln_residual_p99_absolute": float(np.percentile(np.abs(r), 99))})
    return rows, table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("regions")
    parser.add_argument("--json")
    parser.add_argument("--table")
    arguments = parser.parse_args(argv)
    data = load(arguments.regions)
    print(f"{data['g'].size} sources, {int(data['fit'].sum())} in the fitting half", flush=True)
    result = {"sources": int(data["g"].size)}
    for name, use_uwe in (("with_uwe", True), ("factor_of_g_and_colour_alone", False)):
        rows, table = report(data, use_uwe)
        result[name] = rows
        print(name)
        for row in rows:
            print(f"  G {row['g']} {row['sources']}: held {row['held']}, covered {row['covered']:.3f}, ln residual p16/50/84 {np.round(row['ln_residual_p16_p50_p84'], 4)}, p99 abs {row['ln_residual_p99_absolute']:.4f}")
        if use_uwe and arguments.table:
            np.savez_compressed(arguments.table, key=table[0], median=table[1], count=table[2], g_edges=G_EDGES, colour_edges=COLOUR_EDGES, uwe_edges=UWE_EDGES)
    if arguments.json:
        Path(arguments.json).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
