"""Gaia DR4's ruwe from the unit weight error (wobbler.ruwe.ruwe_dr4): the tables, their hashes, the definition against the fitting script's own arithmetic, Gaia BH3 and the edges of the fitted range.
Function tests: the checks are on tables and on arrays of values, not on a light curve."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from wobbler import ruwe as ruwe_module

pytestmark = pytest.mark.torch_cpu
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "wobbler" / "tables"
sys.path.insert(0, str(ROOT / "validation" / "dr4"))
import ruwe_scale  # noqa: E402


def one(uwe, nu, g, nu_eff):
    return float(ruwe_module.ruwe_dr4(uwe, nu, g, nu_eff, device="cpu"))


def test_the_tables_are_the_ones_their_record_hashes():
    record = json.loads((DATA / "ruwe_dr4.json").read_text())
    for name, digest in record["sha256_of_the_uncompressed_files"].items():
        assert hashlib.sha256(gzip.decompress((DATA / name).read_bytes())).hexdigest() == digest


def test_ruwe_dr4_is_the_fitting_scripts_definition_with_the_u0_and_z0_it_looks_up():
    z0, u0 = (v.numpy() for v in ruwe_module._dr4(*(ruwe_module.torch.tensor([x], dtype=ruwe_module.torch.float64) for x in (13.05, 1.43)), "cpu"))
    uwe = np.array([1.0, 3.0, 40.0])
    expected = ruwe_scale.ruwe_from_uwe(uwe, np.full(3, 600.0), u0, z0)
    found = ruwe_module.ruwe_dr4(uwe, 600.0, 13.05, 1.43, device="cpu").numpy()
    assert found == pytest.approx(expected, rel=1e-12)


def test_gaia_bh3_is_reproduced_to_5_percent_from_its_chi_square():
    # all_source_astrometry of Gaia DR4 4318465066420528000: astrometric_chi2_al 3748403.5, astrometric_n_good_obs_al 558, ruwe 12.4210844; G 11.2495, nu_eff 1.47794. z0 changes steeply with G at its magnitude.
    assert one(np.sqrt(3748403.5 / 552), 552, 11.2495, 1.47794) == pytest.approx(12.4210844, rel=0.05)


def test_there_is_no_value_outside_the_fitted_magnitudes_and_wavenumbers():
    assert np.isnan(one(2.0, 600, 5.0, 1.43))
    assert np.isnan(one(2.0, 600, 21.5, 1.43))
    assert np.isnan(one(2.0, 600, 13.05, 3.5))
    assert np.isfinite(one(2.0, 600, 13.05, 1.43))
