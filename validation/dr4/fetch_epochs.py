"""Epoch astrometry of Gaia DR4's golden sample (every source with G under 16) for four of the eight regions of fetch_regions.py, from ESA's bulk files, kept as the columns the DR4 validation reads.

usage: python validation/dr4/fetch_epochs.py OUTDIR
OUTDIR gets REGION_PART.parquet for the first file of each of four of the eight regions, drawn with numpy.random.default_rng(1853); one row a source and transit, the CCD values as lists. The raw files are not kept.
Files and MD5 list: https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/EpochAstrometryGoldenSample/. Needs pyarrow, healpy and astropy beside numpy."""
import sys
import time
from pathlib import Path

import numpy as np

from fetch_regions import ASTROMETRY, BASE, checked, drawn_regions, listing, read, region_of

GOLDEN = "Golden_sample/EpochAstrometryGoldenSample/"
FILES, SEED = 4, 1853
COLUMNS = ("source_id", "transit_id", "ra0", "dec0", "agis_source_excess_noise", "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle", "zeta", "parallax_factor_al", "colour_factor_al", "centroid_pos_al", "centroid_pos_error_al",
           "used_by_agis_al", "ccd_proc_flags", "transit_proc_flags", "multipeak", "blended", "g_mag", "g_class", "gates")


def main(directory):
    import pyarrow.parquet as pq

    began = time.time()
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    regions = [code for code, _ in drawn_regions(list(listing(ASTROMETRY)))]
    chosen = [regions[i] for i in sorted(np.random.default_rng(SEED).choice(len(regions), FILES, replace=False))]
    golden = listing(GOLDEN)
    for code in chosen:
        name = sorted(n for n in golden if region_of(n) == code)[0]
        target = out / f"{code}_{name.rsplit('_', 1)[-1]}"
        if target.exists():
            continue
        table, missing = read(checked(BASE + GOLDEN + name, golden[name]), COLUMNS)
        pq.write_table(table, target.with_suffix(".part"))
        target.with_suffix(".part").rename(target)
        print(f"{name.rsplit('/', 1)[-1]}: {table.num_rows} transits, {len(set(table['source_id'].to_pylist()))} sources, absent columns {missing}, {time.time() - began:.0f} s", flush=True)
    print(f"done in {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
