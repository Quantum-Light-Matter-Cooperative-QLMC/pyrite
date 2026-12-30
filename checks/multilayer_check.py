"""Multilayer first-slice validation: mc_cxr_spectrum / mc_brem_spectrum with a
film-on-substrate absorber stack (docs/physics/materials/multilayer-materials.md).

Check that a single film reproduces the single-slab line spectrum within
1e-9 relative error at matched attenuation. Report the production slab's
interpolation difference separately. The substrate must attenuate line and bremsstrahlung
emission toward the back face while leaving front-exit yields unchanged.
The final transport comparison checks backscatter and yield enhancement.

Run with the CPU backend on the lab host.
    PYRITE_MC_BACKEND=cpu pixi run --locked python checks/multilayer_check.py
"""

import sys
from unittest.mock import patch

import numpy as np

from pyrite.campaign.geometry import DEFAULT_FOOTPRINT, Slab, Stack
from pyrite.campaign.sweep import (
    BeamSpec,
    Sweep,
    build_cases,
    crystal_params,
    film_on_substrate_layers,
)
from pyrite.detectors import EnergyBins
from pyrite.materials.attenuation import _mu_total_inv_ang
from pyrite.montecarlo import mc_brem_spectrum, mc_cxr_spectrum, run_case, tilted_geometry
from pyrite.montecarlo.spectrum.cxr import _batched, _per_hkl
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories

cp = crystal_params("mose2")
COMP = cp["composition"]
T_FILM = 500.0  # 50 nm film
T_SUB = 5e6  # 0.5 mm substrate
E0 = 30.0
THETA = np.deg2rad(90.0)
E_LINE = np.arange(350.0, 1750.0, 3.0)
E_BREM = np.arange(350.0, 30000.0, 50.0)


def _segments(tilt_deg):
    beam, n_hat = tilted_geometry(THETA, np.deg2rad(tilt_deg))
    segs = simulate_trajectories(
        E0,
        400,
        T_FILM,
        composition=COMP,
        E_cut_keV=5.0,
        seed=1,
        beam_dir=beam,
        radiative_model="uncoupled",
    )
    segs_b = simulate_trajectories(
        E0,
        200,
        T_FILM,
        composition=COMP,
        E_cut_keV=1.0,
        seed=2,
        beam_dir=beam,
        radiative_model="uncoupled",
    )
    return n_hat, segs, segs_b


def _line(segs, n_hat, layers):
    return mc_cxr_spectrum(
        segs,
        E_LINE,
        crystal="mose2",
        hkl_list=cp["hkl_list"],
        n_hat=n_hat,
        B_ang2=cp["B_ang2"],
        composition=COMP,
        beam_uvw=cp["beam_uvw"],
        surface_hkl=cp["surface_hkl"],
        layers=layers,
    )


def _brem(segs_b, n_hat, layers):
    return mc_brem_spectrum(segs_b, E_BREM, composition=COMP, n_hat=n_hat, layers=layers)


def _exact_slab(segs, n_hat):
    """Isolate geometry by using exact pointwise EPDL attenuation on both paths.

    Validation: segment-escape-average
    The ordinary slab interpolates elemental log(mu). The stack uses native
    piecewise-linear mu. Keep the slab geometry and evaluate only its mu
    through the independent host reference for this one CPU call.
    """
    used = False

    def tables(request, composition):
        if (
            request.layers is not None
            or request.groove is not None
            or tuple(composition) != tuple(COMP)
        ):
            raise ValueError("expected an isolated MoSe2 slab")

        def mu(energy):
            nonlocal used
            values = _mu_total_inv_ang(composition, energy)
            used |= bool(np.any(np.isfinite(values) & (values > 0)))
            return values

        return (mu,)

    with (
        patch.object(_batched, "escape_mu_tables", tables),
        patch.object(_per_hkl, "escape_mu_tables", tables),
    ):
        line = _line(segs, n_hat, None)
    if not used:
        raise RuntimeError("the slab did not evaluate the reference attenuation")
    return line


def _yield(spectrum):
    total = float(np.sum(spectrum))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("expected a finite positive flux")
    return total


def main():
    stack = film_on_substrate_layers(COMP, T_FILM, "sio2", T_SUB)
    one = [(0.0, T_FILM, COMP)]
    ok = True
    for tilt, label in [
        (-30.0, "front exit (neg tilt, high-flux)"),
        (+30.0, "back exit (pos tilt)"),
    ]:
        n_hat, segs, segs_b = _segments(tilt)
        production = _line(segs, n_hat, None)
        slab, one_l, st = (
            _exact_slab(segs, n_hat),
            _line(segs, n_hat, one),
            _line(segs, n_hat, stack),
        )
        b_slab, b_st = _brem(segs_b, n_hat, None), _brem(segs_b, n_hat, stack)

        _yield(production)
        _yield(slab)
        rel = np.max(np.abs(slab - one_l) / np.maximum(np.abs(slab), 1e-300))
        interpolation = np.max(np.abs(production - one_l) / np.maximum(np.abs(production), 1e-300))
        single_layer = rel < 1e-9
        l_ratio = _yield(st) / _yield(one_l)
        b_ratio = _yield(b_st) / _yield(b_slab)
        front = n_hat[2] < 0

        print(f"\n{label}:  n_z = {n_hat[2]:+.3f}")
        print(
            f"  single-layer agreement: {'PASS' if single_layer else 'FAIL'}  (max rel {rel:.1e})"
        )
        print(f"  production slab vs explicit film (max rel {interpolation:.3e})")
        print(
            f"  line flux  film={one_l.sum():.4e}  stack={st.sum():.4e}  stack/film={l_ratio:.4f}"
        )
        print(
            f"  brem flux  slab={b_slab.sum():.4e}  stack={b_st.sum():.4e}  stack/slab={b_ratio:.4f}"
        )

        ok &= single_layer
        if front:
            trans = abs(l_ratio - 1.0) < 1e-9 and abs(b_ratio - 1.0) < 1e-9
            print(f"  substrate transparent to film segments: {'PASS' if trans else 'FAIL'}")
            ok &= trans
        else:
            absb = (l_ratio < 0.9999) and (b_ratio < 0.9999)
            print(f"  substrate attenuates back-exit emission: {'PASS' if absb else 'FAIL'}")
            ok &= absb

    ok &= check_backscatter()

    print("\nALL CHECKS:", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


def _backscatter_case(substrate):
    """Compare the same film, reflection families and uniform detector grids."""
    target = (
        Slab("mose2", T_FILM, tilt_deg=-30.0, footprint=DEFAULT_FOOTPRINT)
        if substrate is None
        else Stack.on_substrate(
            "mose2", T_FILM, substrate, T_SUB, tilt_deg=-30.0, footprint=DEFAULT_FOOTPRINT
        )
    )
    sw = Sweep(
        material="mose2",
        beam=BeamSpec(energy_keV=E0),
        target=target,
        energy_bins=EnergyBins(cxr=E_LINE, brem=E_BREM),
        n_families=4,
    )
    # Amorphous silica has no crystal for shell-resolved stopping.
    return build_cases(
        sw,
        n_electrons=200,
        n_electrons_brem=80,
        inelastic_model="continuous",
        straggling=False,
        radiative_model="uncoupled",
    )[0]


def check_backscatter():
    """Full-pipeline slice-2 check (run_case): a substrate behind a thin film
    BACKSCATTERS electrons into the film (boosting the coherent line yield) and
    adds its own bremsstrahlung, at the high-flux negative-tilt geometry where
    cross-stack ABSORPTION of the film lines is negligible (front exit -- same
    sign as main()'s front-exit case above; +30 deg is the back-exit geometry,
    where the 0.5 mm substrate self-absorbs the film lines almost completely)."""

    free, sub = run_case(_backscatter_case(None)), run_case(_backscatter_case("sio2"))
    l_ratio = _yield(sub["spec"]) / _yield(free["spec"])
    b_ratio = _yield(sub["brem_wide"]) / _yield(free["brem_wide"])
    print("\ntransport backscatter (50 nm MoSe2, neg tilt, full run_case):")
    print(f"  eta (backscatter):  free={free['eta']:.4f}  on sio2={sub['eta']:.4f}")
    print(f"  film line yield  sub/free = {l_ratio:.3f}  (>1: substrate backscatter boost)")
    print(f"  brem yield       sub/free = {b_ratio:.3f}  (>1: substrate bremsstrahlung)")
    boost = (sub["eta"] > free["eta"]) and (l_ratio > 1.0) and (b_ratio > 1.0)
    print(f"  substrate backscatter + brem: {'PASS' if boost else 'FAIL'}")
    return boost


if __name__ == "__main__":
    main()
