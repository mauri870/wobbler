"""The per-CCD along-scan error of Gaia DR4 by G, for the DR4 window of wobbler.simulate_fit: the median over quiet sources of the golden sample of each source's median error, in bins of 0.25 mag of G from 9 to 16 (the sources and cuts of noise.py).

usage: python validation/dr4/ccd_error_table.py NOISEPREFIX [--out src/wobbler/tables/dr4_ccd_error.json]
NOISEPREFIX is the OUT.npz prefix that noise.py wrote (orbits.ccd_errors reads it)."""
import argparse
import json
from pathlib import Path

from orbits import ccd_errors

SOURCE = "Gaia DR4 Golden_sample/EpochAstrometryGoldenSample (https://cdn.gea.esac.esa.int/Gaia/gdr4/), quiet sources of validation/dr4/noise.py"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("noise_prefix")
    parser.add_argument("--out", default="src/wobbler/tables/dr4_ccd_error.json")
    args = parser.parse_args(argv)
    centres, errors = ccd_errors(args.noise_prefix)
    table = {"source": SOURCE, "bins": "the median of each source's per-CCD error in mas, over the sources of each 0.25 mag bin of G with 10 or more", "g": [round(float(v), 3) for v in centres], "ccd_error_mas": [round(float(v), 6) for v in errors]}
    Path(args.out).write_text(json.dumps(table, indent=1) + "\n")
    print(len(centres), "bins", centres[0], centres[-1])


if __name__ == "__main__":
    main()
