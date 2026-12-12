"""Compare Ferrite's detector-cone split electron batches with compiled Numba.

Runs the coupled per-electron host pass (SBETHE shell, BremsLib) with ELSEPA
detector-cone splitting on silicon and a C+Si compound, through Numba and
through ``transport_electron_batch`` with copied and owned columns. Reports the
copy and kill counts, whether every primary row field, copy record field and
row of the copies' own transport is bitwise equal, and each arm's median wall
time over interleaved rounds, after one round that warms caches and the JIT.

    PYTHONPATH=<ferrite-site> pixi run python .github/qualification/ferrite_electron_cone.py
"""

import argparse
import math
import os
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
os.environ["PYRITE_MATH"] = "reproducible"
os.environ["PYRITE_MC_TRANSPORT_CORE"] = "per-electron"
sys.path.insert(0, str(_ROOT))

from pyrite.materials import CATALOG  # noqa: E402
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table  # noqa: E402
from pyrite.montecarlo.transport import PerElectronTransportConfig  # noqa: E402
from pyrite.montecarlo.transport import _simulate_trajectories as simulate  # noqa: E402
from pyrite.montecarlo.transport.cone_split import ConeSplit  # noqa: E402
from pyrite.xsgen.sbethe.catalog import resolve_catalog_table  # noqa: E402
from tests.helpers.bremslib import synthetic_bremslib_arrays  # noqa: E402

ROW_FIELDS = (
    "electron_id",
    "flight_id",
    "substep_id",
    "event_kind",
    "hard_channel",
    "hard_radiative_Z",
    "r_mid",
    "v_hat",
    "L_ang",
    "E_start_keV",
    "E_end_keV",
    "hard_W_keV",
)
COPY_FIELDS = ("parent", "flight", "r_ang", "v_hat", "E_keV", "t_ang", "weight", "stream_keys")
ARMS = {
    "numba": {},
    "copied": {"PYRITE_FERRITE_TRANSPORT": "1"},
    "owned": {"PYRITE_FERRITE_TRANSPORT": "1", "PYRITE_FERRITE_TRANSPORT_OWNED": "1"},
}


def _bremslib_tables():
    tables = {}
    for z, symbol in ((14, "Si"), (6, "C")):
        table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=z)
        energies = np.r_[1.0, table.incident_energy_keV[1:-1], 200.0]
        tables[symbol] = replace(table, incident_energy_keV=energies)
    return tables


def _case(compound, angle_scale, histories, moments="table"):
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
        elastic_model="elsepa",
        composition=composition,
        stopping_tables=[resolve_catalog_table("silicon").arrays()],
        inelastic_model="shell-soft-hard",
        inelastic_cutoff_eV=50.0,
        inelastic_materials=["silicon"],
        radiative_model="bremslib-soft-hard",
        radiative_moments=moments,
        radiative_cutoff_eV=1_000.0,
        bremslib_tables=_bremslib_tables(),
        per_electron_config=PerElectronTransportConfig(seg_capacity=512),
        _cone_split=ConeSplit(
            (1.0, 0.0, 0.0), 0.4, 0.05, max_copies_per_electron=4096, angle_scale=angle_scale
        ),
    )


def _run(kwargs, arm):
    for key in ("PYRITE_FERRITE_TRANSPORT", "PYRITE_FERRITE_TRANSPORT_OWNED"):
        os.environ.pop(key, None)
    os.environ.update(ARMS[arm])
    start = time.perf_counter()
    result = simulate(**kwargs)
    return time.perf_counter() - start, result


def _equal(actual, expected, fields):
    return all(np.array_equal(actual[field], expected[field]) for field in fields)


def _copies_equal(record, want):
    if not _equal(record, want, (*COPY_FIELDS, "killed")):
        return False
    return want["copies"] is None or _equal(record["copies"], want["copies"], ROW_FIELDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--histories", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--moments", choices=("table", "exact"), default="table")
    args = parser.parse_args()
    print(
        f"load {os.getloadavg()[0]:.2f}, {args.histories} histories at 30 keV, seed 11, "
        f"{args.moments} moments, median of {args.repeats} rounds",
        flush=True,
    )
    for angle_scale in (math.inf, 1.0):
        for compound in (False, True):
            kwargs = _case(compound, angle_scale, args.histories, args.moments)
            seconds, results = {arm: [] for arm in ARMS}, {}
            for _ in range(args.repeats + 1):
                for arm in ARMS:
                    elapsed, results[arm] = _run(kwargs, arm)
                    seconds[arm].append(elapsed)
            expected = results["numba"]
            want = expected["cone_split"]
            name = ("C+Si" if compound else "Si") + ("" if math.isinf(angle_scale) else " u_ref")
            print(
                f"{name:10s} rows={expected['electron_id'].size:7d} "
                f"copies={want['parent'].size:6d} killed={int(want['killed'].sum()):4d}",
                flush=True,
            )
            numba_s = statistics.median(seconds["numba"][1:])
            for arm in ARMS:
                arm_s = statistics.median(seconds[arm][1:])
                print(
                    f"  {arm:7s} {arm_s:7.3f}s {numba_s / arm_s:5.2f}x "
                    f"primaries_bitwise={_equal(results[arm], expected, ROW_FIELDS)} "
                    f"copies_bitwise={_copies_equal(results[arm]['cone_split'], want)}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
