"""Exact sinc-band masses per primary for the experimental precision guard."""

import os

import numpy as np

from ...._backend import _to_cpu, array_namespace
from .._ordered_bincount import ordered_bincount
from ._band_mass import _device_kernel
from ._bin_quadrature import sincsq_tail


def line_band_masses(a, energy, weight, lo, hi):
    """Per-line FP64 integral, with the same tail complement as _band_mass."""
    module = array_namespace(a, energy, weight)
    if getattr(module, "__name__", "") == "cupy":
        values = _device_kernel(module)(energy, weight, a, float(lo), float(hi))
        return module.maximum(values, 0.0)
    a, energy, weight = (np.asarray(_to_cpu(x), dtype=np.float64) for x in (a, energy, weight))
    valid = np.isfinite(a) & (a > 0) & np.isfinite(weight) & (weight > 0)
    safe = np.where(valid, a, 1.0)
    whole = np.where(valid, weight * (np.pi / safe), 0.0)
    left = safe * (lo - energy) / np.pi
    right = safe * (hi - energy) / np.pi
    frac = sincsq_tail(right) - sincsq_tail(left) + ((left < 0) & (right >= 0))
    return module.asarray(np.maximum(whole * frac, 0.0))


def accumulate_spectral_mass(audit, energy, width, weight, electron):
    """Replace (not mutate) the bands-by-primary array for OOM rollback."""
    bands = audit.get("spectral_bands_eV")
    if bands is None:
        return
    if electron is None:
        raise ValueError("spectral precision requires primary line IDs")
    count = int(audit["n_electrons"])
    module = array_namespace(energy, weight)
    if (
        getattr(module, "__name__", "") == "cupy"
        and os.environ.get("PYRITE_HISTORY_MANY_BANDS") == "1"
    ):
        from ._spectral_many import ordered_many_band

        part = ordered_many_band(module, energy, width, weight, electron, bands, count)
        audit["electron_spectral_mass"] = audit.get("electron_spectral_mass", 0.0) + part
        return
    rows = []
    for lo, hi in bands:
        mass = line_band_masses(width, energy, weight, lo, hi)
        row = ordered_bincount(electron, mass, minlength=count)
        if row.size != count:
            raise ValueError("spectral precision primary ID outside population")
        rows.append(row)
    part = module.stack(rows)
    audit["electron_spectral_mass"] = audit.get("electron_spectral_mass", 0.0) + part
