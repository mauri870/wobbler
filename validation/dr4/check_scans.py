"""GOST's predicted scans of DR4's window against the transits that Gaia DR4 publishes epoch astrometry of, for the sources of bright_source_epoch_astrometry.

usage: python validation/dr4/check_scans.py OUTDIR [GOSTDIR] [--golden EPOCHDIR] [--gaps GAIAGAP.parquet] [--json PATH]
OUTDIR gets the bulk file (fetched once, MD5 checked) and positions.csv (name,ra,dec) of its sources. GOSTDIR holds the exports that validation/gost_fetch.py wrote for positions.csv with --from 2014-07-25T10:32:00 --to 2020-01-20T22:00:00; without it only positions.csv is written.
Each observed transit (its first CCD's time at Gaia, brought to the barycentre by obs_time_bary_corr: nanoseconds after JD 2455197.5 TCB, data model of chapter 25 of https://gea.esac.esa.int/archive/documentation/GDR4/) is matched to the predicted transit nearest in time, within MATCH_MINUTES.
The bright-source stars are the brightest of the sky, whose windows and gates are not those of a typical star: with --golden EPOCHDIR (the files of fetch_epochs.py) the sources are instead 50 of each file, drawn with numpy.random.default_rng(1854).
--gaps takes Auxiliary/GaiaGap: its intervals of processing_module ASTRO, in on-board mission time (nanoseconds; TCB is about J2015.0 + (OBMT - 1717.6256 rev) / 1461 rev a year, a revolution of 6 h: Gaia Collaboration, Prusti et al. 2016, A&A 595, A1, equation 3), are set against the predicted times. Needs pyarrow beside numpy."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fetch_regions import BASE, checked, listing

TABLES = {"epoch": "Bright_stars/BrightSourceEpochAstrometry/", "astrometry": "Bright_stars/BrightSourceAstrometry/"}
JD_OF_ZERO = 2455197.5  # J2010.0 (TCB), the zero of obs_time_tcb
NOMINAL_START = 2456891.5  # JD; the scans that gaiamock tabulates start here, DR4's data on 2014-07-25 (JD 2456863.94)
MATCH_MINUTES = 60.0
PER_FILE, SEED = 50, 1854
REVOLUTION_NS = 21600e9


def bulk(out, key):
    directory = TABLES[key]
    (name, digest), = listing(directory).items()
    path = out / name.rsplit("/", 1)[-1]
    if not path.exists():
        path.write_bytes(checked(BASE + directory + name, digest))
    return path


def obmt_to_jd(nanoseconds):
    """The Julian date (TCB) of an on-board mission time in nanoseconds, by the approximate relation of Prusti et al. 2016, equation 3."""
    return 2457023.75 + (np.asarray(nanoseconds, dtype=float) / REVOLUTION_NS - 1717.6256) / 1461.0 * 365.25


def astrometric_gaps(path):
    """[(start, end)] in Julian date of the intervals of processing_module ASTRO of the GaiaGap table."""
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["start_time", "end_time", "processing_module"]).to_pylist()
    return [(float(obmt_to_jd(r["start_time"])), float(obmt_to_jd(r["end_time"]))) for r in rows if r["processing_module"] == "ASTRO"]


def in_gaps(times, gaps):
    times = np.asarray(times, dtype=float)
    inside = np.zeros(times.shape, bool)
    for start, end in gaps:
        inside |= (times >= start) & (times <= end)
    return inside


def golden_sample(directory):
    """{path: sorted source ids drawn from it} of the files of fetch_epochs.py."""
    import pyarrow.parquet as pq

    generator = np.random.default_rng(SEED)
    out = {}
    for path in sorted(Path(directory).glob("*.parquet")):
        ids = np.unique(pq.read_table(path, columns=["source_id"])["source_id"].to_numpy())
        out[path] = np.sort(generator.choice(ids, min(PER_FILE, ids.size), replace=False))
    return out


def observed(path, sources=None):
    """{source_id: [(barycentric JD TCB, scan angle in degrees, along-scan parallax factor, CCDs that AGIS used)]}"""
    import pyarrow.parquet as pq

    columns = ["source_id", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle", "parallax_factor_al", "used_by_agis_al"]
    out, skipped = {}, [0]
    filters = None if sources is None else [("source_id", "in", [int(s) for s in sources])]
    for row in pq.read_table(path, columns=columns, filters=filters).to_pylist():
        used = [bool(u) for u in row["used_by_agis_al"] or []]
        index = next((i for i, t in enumerate(row["obs_time_tcb"] or []) if t is not None and t > 0 and row["scan_pos_angle"][i] is not None), None)
        if index is None or row["obs_time_bary_corr"] is None or row["parallax_factor_al"] is None:
            skipped[0] += 1
            continue
        jd = JD_OF_ZERO + (row["obs_time_tcb"][index] + row["obs_time_bary_corr"]) * 1e-9 / 86400.0
        out.setdefault(str(row["source_id"]), []).append((jd, float(row["scan_pos_angle"][index]), float(row["parallax_factor_al"]), sum(used)))
    print(f"{skipped[0]} observed transits without a time, a barycentric correction, a scan angle or a parallax factor are left out")
    return {source: sorted(rows) for source, rows in out.items()}


def predicted(directory):
    """{source_id: [(barycentric JD TCB, scan angle in radians, along-scan parallax factor)]} of the GOST exports."""
    out = {}
    for path in sorted(Path(directory).glob("batch_*.csv")):
        with open(path, newline="") as handle:
            for row in csv.DictReader(handle, skipinitialspace=True):
                out.setdefault(row["Target"].lstrip("s"), []).append((float(row["ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]"]), float(row["scanAngle[rad]"]), float(row["parallaxFactorAlongScan"])))
    return {source: sorted(rows) for source, rows in out.items()}


def wrapped(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def compare(seen, forecast, gaps=()):
    minutes, angles, flipped, factors = [], [], [], []
    totals = {"sources": 0, "observed": 0, "predicted": 0, "observed_matched": 0, "predicted_matched": 0, "observed_before_nominal_start": 0, "observed_used_by_agis": 0, "used_matched": 0, "predicted_in_gaps": 0, "observed_in_gaps": 0, "predicted_outside_gaps_matched": 0}
    for source, rows in seen.items():
        if source not in forecast:
            continue
        times = np.array([r[0] for r in forecast[source]])
        removed = in_gaps(times, gaps)
        totals["predicted_in_gaps"] += int(removed.sum())
        totals["observed_in_gaps"] += int(in_gaps([r[0] for r in rows], gaps).sum())
        taken = set()
        totals["sources"] += 1
        totals["observed"] += len(rows)
        totals["predicted"] += len(times)
        for jd, angle, factor, used in rows:
            totals["observed_before_nominal_start"] += jd < NOMINAL_START
            totals["observed_used_by_agis"] += used > 0
            index = int(np.argmin(np.abs(times - jd)))
            gap = (times[index] - jd) * 1440.0
            if abs(gap) > MATCH_MINUTES:
                continue
            taken.add(index)
            totals["observed_matched"] += 1
            totals["used_matched"] += used > 0
            minutes.append(gap)
            theirs = np.degrees(forecast[source][index][1])
            angles.append(wrapped(theirs - angle))
            flipped.append(wrapped(theirs + angle))
            factors.append(forecast[source][index][2] - factor)
        totals["predicted_matched"] += len(taken)
        totals["predicted_outside_gaps_matched"] += sum(not removed[i] for i in taken)
    def spread(values):
        values = np.array(values)
        return {"median": float(np.median(values)), "p95_of_absolute": float(np.percentile(np.abs(values), 95)), "max_of_absolute": float(np.max(np.abs(values)))}
    totals["observed_share_of_predicted_outside_gaps"] = totals["predicted_outside_gaps_matched"] / max(totals["predicted"] - totals["predicted_in_gaps"], 1)
    return totals | {"minutes_predicted_less_observed": spread(minutes), "scan_angle_difference_deg": spread(angles), "scan_angle_sum_deg": spread(flipped), "parallax_factor_difference": spread(factors)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("gost", nargs="?")
    parser.add_argument("--golden")
    parser.add_argument("--gaps")
    parser.add_argument("--json")
    arguments = parser.parse_args(argv)
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as pq

    if arguments.golden:
        seen, stars = {}, []
        for path, ids in golden_sample(arguments.golden).items():
            seen.update(observed(path, ids))
            rows = pq.read_table(path, columns=["source_id", "ra0", "dec0"], filters=[("source_id", "in", [int(i) for i in ids])]).to_pylist()
            stars += list({r["source_id"]: {"source_id": r["source_id"], "ra": r["ra0"], "dec": r["dec0"]} for r in rows}.values())
    else:
        stars = pq.read_table(bulk(out, "astrometry"), columns=["source_id", "ra", "dec"]).to_pylist()
        seen = observed(bulk(out, "epoch"))
    (out / "positions.csv").write_text("".join(f"s{r['source_id']},{r['ra']},{r['dec']}\n" for r in stars))
    print(f"{len(stars)} sources, {len(seen)} with epoch astrometry")
    if not arguments.gost:
        return
    result = compare(seen, predicted(arguments.gost), astrometric_gaps(arguments.gaps) if arguments.gaps else ())
    text = json.dumps(result, indent=1)
    print(text)
    if arguments.json:
        Path(arguments.json).write_text(text + "\n")


if __name__ == "__main__":
    main()
