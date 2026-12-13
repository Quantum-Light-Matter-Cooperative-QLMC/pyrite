"""Experimental electron elastic panels above 100 MeV, outside the released catalog.

ELSEPA 2020, elsepa2020.f HEBORN and DCSHB (DOI 10.17632/w4hm5vymym.1).
Use the same neutral atom, screening and finite nucleus as IHEF=2, MNUCL=3.
The printed angular mesh misses the forward peak at GeV energies. Query the
vendor integrand itself on extra nodes, without changing the vendor sources.

Validation: high-energy-elastic
"""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .._run import run_program
from ..sources import ProgramSpec, ResolvedSource, resolve_source
from ..store import resolve, store
from ..toolchain import build, find_toolchain
from .deck import ElsepaDeck
from .generate import GenerationResult, element_request
from .parse import _BORN_ABOVE_EV, parse_dcs

# HEBORN leaves MOM=2 in CDCSHE after its quadratures. MOM=0 returns the
# differential cross section (cm²/sr), with no powers of mu attached.
_DRIVER = """\
      INCLUDE 'radial.f'
      INCLUDE 'elsepa2020.f'
      PROGRAM FORWARD
      IMPLICIT NONE
      INTEGER IZ,NQS,MOM
      DOUBLE PRECISION EV,X,DCSHB,Q2T(650),FQ(650),U1,U2
      COMMON/CDCSHE/Q2T,FQ,U1,U2,NQS,MOM
      READ(*,*) IZ,EV
      OPEN(8,FILE='native.dat')
      CALL HEBORN(-1,IZ,3,EV,8)
      CLOSE(8)
      MOM=0
      OPEN(9,FILE='extra.dat')
   10 READ(*,*,END=20) X
      WRITE(9,*) DCSHB(X)
      GOTO 10
   20 CLOSE(9)
      END
"""


_REFINEMENT = (1e-17, 1e-2, 601)


def _build_driver(source: ResolvedSource) -> Path:
    """Cache the driver by its own bytes and the two vendor includes."""
    program = ProgramSpec(executable="forward", sources=("forward.f",))
    includes = ("radial.f", "elsepa2020.f")
    spec = replace(
        source.spec, programs={"forward": program}, digest_sources=(*includes, "forward.f")
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in includes:
            (root / name).write_bytes((source.root / name).read_bytes())
        (root / "forward.f").write_text(_DRIVER, encoding="ascii")
        return build(replace(source, root=root, spec=spec), "forward")


def _check_moments(mu, dcs, total, transport, energy):
    """Check total and sampled first transport cross sections in cm².

    With dOmega = 4 pi dmu and 1-cos(theta) = 2 mu, the sampler gives
    sigma_1 = 2 sigma_el integral(mu D) / integral(D). Simpson's rule is
    exact per cell for mu times the linear interpolant D. Isotropy gives
    sigma_1 = sigma_el. Reserve 1% of the 5% track budget for each check.

    Validation: high-energy-elastic
    """
    area = np.trapezoid(dcs, mu)
    weighted = mu * dcs
    middle = (mu[:-1] + mu[1:]) * (dcs[:-1] + dcs[1:]) / 4
    moment = np.sum(np.diff(mu) * (weighted[:-1] + 4 * middle + weighted[1:])) / 6
    if not np.isclose(4 * np.pi * area, total, atol=0, rtol=0.01) or not np.isclose(
        2 * total * moment / area, transport, atol=0, rtol=0.01
    ):
        raise ValueError(f"ELSEPA angular grid fails 1% moment closure at {energy:g} eV")


def high_energy_panels(z: int, energies_ev, *, source_path=None) -> dict[str, np.ndarray]:
    """Generate sampler fields for free atoms at 100 MeV < T <= 10 GeV.

    For validation only. Each energy runs in an isolated process. Preserve
    native nodes, including exact forward scattering, and refine in mu
    down to 1e-17 (well below the first native node at 7.6e-13).

    Validation: high-energy-elastic
    """
    deck = ElsepaDeck.free_atom(z, energies_ev)
    if not all(_BORN_ABOVE_EV < e <= 1e10 for e in deck.energies_ev):
        raise ValueError("expected electron energies above 100 MeV through 10 GeV")
    source = resolve_source("elsepa", source_path)
    binary = _build_driver(source)
    extra = np.geomspace(*_REFINEMENT)
    grid = "".join(f"{x:.17e}\n" for x in extra)
    panels = []
    mu = np.empty(0)
    rows = []
    for energy in deck.energies_ev:
        run = run_program(
            binary,
            data_dirs=source.data_dirs,
            stdin_text=f"{deck.z} {energy:.17e}\n{grid}",
            outputs=("native.dat", "extra.dat"),
        )
        panel = parse_dcs(run.outputs["native.dat"])
        values = np.array(run.text("extra.dat").split(), dtype=float)
        if values.shape != extra.shape or not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError("invalid ELSEPA forward panel")
        if panels and not np.array_equal(panel.mu, panels[0].mu):
            raise ValueError("ELSEPA panels use different angular grids")
        mu, indices = np.unique(np.concatenate((panel.mu, extra)), return_index=True)
        row = np.concatenate((panel.dcs_cm2_sr, values))[indices]
        _check_moments(mu, row, panel.total_elastic_cm2, panel.transport1_cm2, energy)
        panels.append(panel)
        rows.append(row)
    return {
        "mu": mu,
        "energy_eV": np.array(deck.energies_ev),
        "total_elastic_cm2": np.array([p.total_elastic_cm2 for p in panels]),
        "transport1_cm2": np.array([p.transport1_cm2 for p in panels]),
        "dcs_cm2_sr": np.stack(rows),
    }


def high_energy_request(z: int, energies_ev, *, source_path=None):
    """Key refined panels separately from native-grid free-atom tables."""
    request, _ = element_request(z, energies_ev, source_path=source_path)
    return replace(
        request,
        quantity="elastic_dcs_heborn_refined",
        model={
            **request.model,
            "driver_sha256": sha256(_DRIVER.encode("ascii")).hexdigest(),
            "extra_mu_geomspace": list(_REFINEMENT),
        },
    )


def generate_high_energy_element(z: int, energies_ev, *, source_path=None) -> GenerationResult:
    """Resolve or generate a refined electron table under its own candidate key."""
    energies_ev = tuple(energies_ev)
    request = high_energy_request(z, energies_ev, source_path=source_path)
    existing = resolve(request.key)
    if existing is not None:
        return GenerationResult(existing, generated=False)

    source = resolve_source("elsepa", source_path)
    arrays = high_energy_panels(z, energies_ev, source_path=source.root)
    table = store(
        request,
        arrays,
        compiler=find_toolchain().version,
        source_origin=source.origin,
        upstream=source.spec.upstream,
    )
    return GenerationResult(table, generated=True)
