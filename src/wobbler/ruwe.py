"""The normalisation of the unit weight error that makes Gaia's RUWE: RUWE = UWE / u0(G, nu_eff), with u0 the table of Gaia DR3 (Lindegren 2023, RUWE_DR3.zip of the Gaia (E)DR3 auxiliary data, table_u0_g_c_p5.txt, for five-parameter solutions), a function of the G magnitude and of the effective wavenumber nu_eff_used_in_astrometry. The table is package data (tables/u0_dr3_p5.csv.gz, with its source and SHA-256 in tables/u0_dr3_p5.json); u0 interpolates it linearly inside its grid (G 4 to 21, nu_eff 1.0 to 2.0 per micron) and takes the nearest tabulated value outside it, as the ReadMe of the archive says."""
import gzip
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from ._tensor import as_tensor, pick_device

DATA = Path(__file__).parent / "tables"


def _load(name):
    with gzip.open(DATA / name, "rt") as handle:
        rows = np.loadtxt(handle, delimiter=",", skiprows=1)
    g, c = np.unique(rows[:, 0]), np.unique(rows[:, 1])
    return g, c, rows[:, 2].reshape(len(g), len(c))


@lru_cache(maxsize=1)
def _table():
    return _load("u0_dr3_p5.csv.gz")


@lru_cache(maxsize=1)
def _table_dr2():
    return _load("u0_dr2_p5.csv.gz")


_ON_DEVICE = {}


def _table_on(device, table=_table):
    key = (str(device), table.__name__)
    if key not in _ON_DEVICE:
        _ON_DEVICE[key] = tuple(torch.as_tensor(x, device=device) for x in table())
    return _ON_DEVICE[key]


def u0(G, nu_eff, device=None):
    """u0(G, nu_eff) of Gaia DR3 for five-parameter solutions: G and nu_eff are numbers, NumPy arrays or tensors (broadcast against each other); the result is a float64 tensor of the broadcast shape."""
    return _interpolate(_table, G, nu_eff, device)


def u0_dr2(G, bp_rp, device=None):
    """u0(G, C) of Gaia DR2 (DR2_RUWE_V1.zip, table_u0_g_col.txt; tables/u0_dr2.json has its source and hash), C the BP-RP colour: RUWE = UWE / u0_dr2. Bilinear inside the grid (G 3.60 to 21.00, C -1.0 to 10.0) and the nearest value outside it, as u0 does for DR3. G and bp_rp are numbers, NumPy arrays or tensors, broadcast against each other; the result is a float64 tensor."""
    return _interpolate(_table_dr2, G, bp_rp, device)


def _interpolate(table, G, nu_eff, device):
    device = pick_device(G, nu_eff, device=device)
    g, c, grid = _table_on(device, table)
    G, nu = torch.broadcast_tensors(as_tensor(G, device), as_tensor(nu_eff, device))
    G, nu = torch.clamp(G, g[0], g[-1]), torch.clamp(nu, c[0], c[-1])
    i = torch.clamp(torch.searchsorted(g, G.contiguous(), right=True) - 1, 0, len(g) - 2)
    j = torch.clamp(torch.searchsorted(c, nu.contiguous(), right=True) - 1, 0, len(c) - 2)
    fg, fc = (G - g[i]) / (g[i + 1] - g[i]), (nu - c[j]) / (c[j + 1] - c[j])
    return (1 - fg) * (1 - fc) * grid[i, j] + fg * (1 - fc) * grid[i + 1, j] + (1 - fg) * fc * grid[i, j + 1] + fg * fc * grid[i + 1, j + 1]


_DR4_WIDTHS, _DR4_CELLS = (0.02, 0.1), 160  # per micron, the widths of a nu_eff cell of tables/ruwe_dr4_u0.csv.gz; cells 0 to _DR4_CELLS - 1


@lru_cache(maxsize=1)
def _table_dr4():
    """(bin edges of G (low, high), z0 per bin, [u0 per bin and cell for each width], NaN where nothing was fitted)"""
    with gzip.open(DATA / "ruwe_dr4_z0.csv.gz", "rt") as handle:
        scale = np.loadtxt(handle, delimiter=",", skiprows=1)
    with gzip.open(DATA / "ruwe_dr4_u0.csv.gz", "rt") as handle:
        cells = np.loadtxt(handle, delimiter=",", skiprows=1)
    u0 = []
    for width in _DR4_WIDTHS:
        grid = np.full((len(scale), _DR4_CELLS), np.nan)
        rows = cells[cells[:, 0] == width]
        grid[np.searchsorted(scale[:, 0], rows[:, 1]), rows[:, 2].astype(int)] = rows[:, 3]
        u0.append(grid)
    return scale[:, :2], scale[:, 2], u0


def _dr4(G, nu_eff, device):
    """(z0, u0) at G and nu_eff, NaN outside the fitted bins and cells."""
    edges, z0, grids = (_table_dr4()[0], _table_dr4()[1], _table_dr4()[2])
    edges, z0 = torch.tensor(edges, device=device), torch.tensor(z0, device=device)
    index = torch.clamp(torch.searchsorted(edges[:, 0].contiguous(), G.contiguous(), right=True) - 1, 0, len(z0) - 1)
    inside = (G >= edges[index, 0]) & (G < edges[index, 1])
    nan = torch.full_like(G, float("nan"))
    u0 = nan
    for width, grid in zip(reversed(_DR4_WIDTHS), reversed(grids)):  # the wide cell first, then the narrow one where it holds a value
        cell = torch.floor(nu_eff / width).to(torch.int64)
        held = (cell >= 0) & (cell < _DR4_CELLS)
        value = torch.where(held, torch.tensor(grid, device=device)[index, torch.clamp(cell, 0, _DR4_CELLS - 1)], nan)
        u0 = torch.where(torch.isnan(value), u0, value)
    return torch.where(inside, z0[index], nan), torch.where(inside, u0, nan)


def ruwe_dr4(uwe, degrees_of_freedom, G, nu_eff, device=None):
    """Gaia DR4's ruwe of a unit weight error on DR4's own scale, uwe = sqrt(astrometric_chi2_al / degrees_of_freedom) with degrees_of_freedom = astrometric_n_good_obs_al - 6, by the definition of section 4.1.7.1 of the DR4
    documentation: uwe over u0(G, nu_eff), turned into its Wilson-Hilferty standard score, divided by z0(G) and turned back. z0 and u0 are fitted to DR4's published columns (tables/ruwe_dr4.json has the provenance and the accuracy
    by G). The arguments are numbers, NumPy arrays or tensors, broadcast against each other; the result is a float64 tensor, NaN outside the fitted range of G and nu_eff. It does not turn wobbler's simulated unit weight error, which is on
    gaiamock's scale, into DR4's."""
    device = pick_device(uwe, G, nu_eff, device=device)
    uwe, nu, G, nu_eff = torch.broadcast_tensors(as_tensor(uwe, device), as_tensor(degrees_of_freedom, device), as_tensor(G, device), as_tensor(nu_eff, device))
    z0, u0 = _dr4(G, nu_eff, device)
    shift = 2.0 / (9.0 * nu)
    score = torch.sqrt(9.0 * nu / 2.0) * ((uwe / u0) ** (2.0 / 3.0) - 1.0 + shift)
    return (1.0 - shift + score / z0 * torch.sqrt(shift)) ** 1.5
