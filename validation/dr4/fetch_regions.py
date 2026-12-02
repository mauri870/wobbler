"""The astrometry of eight sky regions of Gaia DR4, from ESA's bulk files, kept as the columns the DR4 validation reads.

usage: python validation/dr4/fetch_regions.py OUTDIR [--list]
OUTDIR gets REGION.parquet for each region, one row a source: all_source_astrometry's astrometry and quality columns beside gaia_source's magnitude, colour and image flags (source_id is the join; a source that is not in gaia_source keeps empty values). The raw files are not kept.
--list prints the regions without fetching them.

The regions: of the AllSourceAstrometry files that are the only file of their region, sorted by the absolute galactic latitude of the centre of the region's HEALPix cell and cut into 8 groups of equal count, one a group, drawn with numpy.random.default_rng(1851).
The files and their MD5 lists: https://cdn.gea.esac.esa.int/Gaia/gdr4/ (All-source/AllSourceAstrometry, GaiaSource). Data model: https://gea.esac.esa.int/archive/documentation/GDR4/ chapter 25. Gaia data credit: https://www.cosmos.esa.int/web/gaia-users/credits
Needs pyarrow, healpy and astropy beside numpy."""
import argparse
import hashlib
import io
import time
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://cdn.gea.esac.esa.int/Gaia/gdr4/"
ASTROMETRY, SOURCE = "All-source/AllSourceAstrometry/", "GaiaSource/"
GROUPS, SEED = 8, 1851
ASTROMETRY_COLUMNS = ("source_id", "ra", "dec", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error", "ruwe", "astrometric_chi2_al", "astrometric_n_good_obs_al", "astrometric_n_obs_al", "astrometric_excess_noise", "astrometric_gof_al",
                      "astrometric_params", "astro_pipeline", "nu_eff_used_in_astrometry", "pseudocolour", "visibility_periods_used", "matched_transits", "astrometric_matched_transits")
SOURCE_COLUMNS = ("source_id", "phot_g_mean_mag", "bp_rp", "ipd_frac_multi_peak", "ipd_gof_harmonic_amplitude", "astrometry_origin", "phot_variable_flag", "non_single_star")


def get(url, tries=4):
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=300) as reply:
                return reply.read()
        except OSError:
            if attempt == tries:
                raise
            time.sleep(10 * attempt)


def listing(directory):
    """{file name: MD5} of a folder, from its _MD5SUM.txt."""
    lines = get(BASE + directory + "_MD5SUM.txt").decode().splitlines()
    return {line.split()[1].removeprefix("./"): line.split()[0] for line in lines if line.strip().endswith(".parquet")}


def checked(url, digest):
    content = get(url)
    if hashlib.md5(content).hexdigest() != digest:  # noqa: S324 - the server's own checksum list
        raise RuntimeError(f"{url}: the MD5 differs from the server's list")
    return content


def region_of(name):
    """The region code of a file name Table_REGION_SECTOR_PART.parquet."""
    return name.rsplit("/", 1)[-1].split("_")[1]


def cell_of(code):
    """(level, nested HEALPix pixel in ICRS) of a region code: a hexadecimal base pixel and one base-4 digit a level, as a source id divided by 2^35 gives at level 12."""
    pixel = int(code[0], 16)
    for digit in code[1:]:
        pixel = 4 * pixel + int(digit, 4)
    return len(code) - 1, pixel


def absolute_latitude(codes):
    import healpy
    from astropy.coordinates import SkyCoord

    cells = [cell_of(code) for code in codes]
    centres = np.array([healpy.pix2ang(2**level, pixel, nest=True, lonlat=True) for level, pixel in cells])
    return np.abs(SkyCoord(centres[:, 0], centres[:, 1], unit="deg").galactic.b.deg)


def drawn_regions(names):
    """[(region, |b| in degrees)] of the eight drawn regions of the file names of AllSourceAstrometry."""
    count = {}
    for name in names:
        count[region_of(name)] = count.get(region_of(name), 0) + 1
    codes = sorted(code for code, files in count.items() if files == 1)
    latitude = absolute_latitude(codes)
    order = np.argsort(latitude, kind="stable")
    generator = np.random.default_rng(SEED)
    chosen = [int(group[generator.integers(len(group))]) for group in np.array_split(order, GROUPS)]
    return [(codes[index], float(latitude[index])) for index in chosen]


def read(content, columns):
    import pyarrow.parquet as pq

    handle = pq.ParquetFile(io.BytesIO(content))
    present = [name for name in columns if name in handle.schema_arrow.names]
    return handle.read(columns=present, use_threads=False), [name for name in columns if name not in present]


def main(argv=None):
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("--list", action="store_true")
    arguments = parser.parse_args(argv)
    began = time.time()
    astrometry, source = listing(ASTROMETRY), listing(SOURCE)
    regions = drawn_regions(list(astrometry))
    for code, latitude in regions:
        print(f"region {code}, |b| {latitude:.1f} deg", flush=True)
    if arguments.list:
        return
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    for code, _ in regions:
        target = out / f"{code}.parquet"
        if target.exists():
            continue
        name = next(n for n in astrometry if region_of(n) == code)
        table, missing = read(checked(BASE + ASTROMETRY + name, astrometry[name]), ASTROMETRY_COLUMNS)
        parts = []
        for other in sorted(n for n in source if region_of(n) == code):
            part, absent = read(checked(BASE + SOURCE + other, source[other]), SOURCE_COLUMNS)
            parts.append(part)
        if not parts:
            raise RuntimeError(f"no GaiaSource file of region {code}")
        import pyarrow as pa

        joined = table.join(pa.concat_tables(parts), keys="source_id", join_type="left outer", use_threads=False)
        pq.write_table(joined, target.with_suffix(".part"))
        target.with_suffix(".part").rename(target)
        print(f"{code}: {joined.num_rows} sources, absent columns {missing + absent}, {time.time() - began:.0f} s", flush=True)
    print(f"done in {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
