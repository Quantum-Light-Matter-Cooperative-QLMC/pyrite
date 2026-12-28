"""Compare Ferrite's analytic SR/Mott electron batches with compiled Numba.

Runs the coupled per-electron host pass (SBETHE shell, BremsLib, secondaries)
for screened-Rutherford and Mott elastic scattering on silicon and a C+Si
compound, once through Numba and once through ``transport_electron_batch``.
Reports whether every row field is bitwise equal and the paired wall time of
the second run of each arm (the first run warms caches and JIT).

Mott angles use the synthetic SRD 64-format fixture from the test suite; set
``PYRITE_MOTT_TABLES_DIR`` to use real tables instead.

    PYTHONPATH=<ferrite-site> pixi run python .github/qualification/ferrite_electron_elastic.py
"""

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "PYRITE_MOTT_TABLES_DIR", str(_ROOT / "tests" / "data" / "mott_srd64_synthetic")
)
os.environ["PYRITE_MATH"] = "reproducible"
os.environ["PYRITE_MC_TRANSPORT_CORE"] = "per-electron"
sys.path.insert(0, str(_ROOT))

from pyrite.materials import CATALOG  # noqa: E402
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table  # noqa: E402
from pyrite.montecarlo.transport import PerElectronTransportConfig  # noqa: E402
from pyrite.montecarlo.transport import _simulate_trajectories as simulate  # noqa: E402
from pyrite.xsgen.sbethe.catalog import resolve_catalog_table  # noqa: E402
from tests.helpers.bremslib import synthetic_bremslib_arrays  # noqa: E402

INTEGER_FIELDS = ("track_id", "generation", "event_kind", "hard_channel", "hard_radiative_Z")
FLOAT_FIELDS = ("r_mid", "v_hat", "L_ang", "E_start_keV", "E_end_keV", "hard_W_keV")


def _bremslib_tables():
    tables = {}
    for z, symbol in ((14, "Si"), (6, "C")):
        table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=z)
        energies = np.r_[1.0, table.incident_energy_keV[1:-1], 200.0]
        tables[symbol] = replace(table, incident_energy_keV=energies)
    return tables


def _case(model, compound, histories, moments):
    composition = (
        [("C", 0.1136), ("Si", 0.075)] if compound else CATALOG.crystal("silicon").composition
    )
    return dict(
        E0_keV=30.0,
        E_cut_keV=5.0,
        thickness_ang=40_000.0,
        Ne=histories,
        seed=11,
        max_steps=20_000,
        transport_core="per-electron",
        energy_model="midpoint",
        elastic_model=model,
        composition=composition,
        stopping_tables=[resolve_catalog_table("silicon").arrays()],
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
        inelastic_materials=["silicon"],
        secondary_threshold_eV=1_000.0,
        radiative_model="bremslib-soft-hard",
        radiative_moments=moments,
        radiative_cutoff_eV=1_000.0,
        bremslib_tables=_bremslib_tables(),
        per_electron_config=PerElectronTransportConfig(seg_capacity=512),
    )


def _run(kwargs, native):
    if native:
        os.environ["PYRITE_FERRITE_TRANSPORT"] = "1"
    else:
        os.environ.pop("PYRITE_FERRITE_TRANSPORT", None)
    start = time.perf_counter()
    result = simulate(**kwargs)
    return time.perf_counter() - start, result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--histories", type=int, default=400)
    parser.add_argument("--moments", choices=("table", "exact"), default="table")
    args = parser.parse_args()
    print(
        f"load {os.getloadavg()[0]:.2f}, {args.histories} histories at 30 keV, seed 11, "
        f"{args.moments} moments"
    )
    for model in ("sr", "mott"):
        for compound in (False, True):
            kwargs = _case(model, compound, args.histories, args.moments)
            timings = {}
            for native in (False, True, False, True):  # interleaved; keep the warm run
                timings[native] = _run(kwargs, native)
            (numba_s, expected), (ferrite_s, actual) = timings[False], timings[True]
            equal = all(
                np.array_equal(actual[field], expected[field])
                for field in INTEGER_FIELDS + FLOAT_FIELDS
            )
            name = "C+Si" if compound else "Si"
            print(
                f"{model:4s} {name:4s} rows={expected['track_id'].size:7d} bitwise={equal} "
                f"numba={numba_s:.2f}s ferrite={ferrite_s:.2f}s "
                f"speedup={numba_s / ferrite_s:.2f}x"
            )


if __name__ == "__main__":
    main()
