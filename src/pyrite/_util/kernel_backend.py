"""Private kernel-backend switch shared by every package with Rust twins.

``PYRITE_KERNEL_BACKEND`` chooses between the reference Python/Numba kernels
(``"numba"``, the default) and their bit-identical Rust ports in
:mod:`pyrite._native` (``"rust"``). The switch lives in this leaf so that
packages the import contracts keep apart from :mod:`pyrite.montecarlo`
(materials, detectors, energy grid and the top-level grid helpers) can consult
it. The backend stays outside physical identity (ADR-0025).
"""

from .env import env_value

#: Allowed ``PYRITE_KERNEL_BACKEND`` values.
KERNEL_BACKENDS = ("numba", "rust")


def kernel_backend():
    """The kernel backend: ``"numba"`` (default) or ``"rust"``.

    Read from ``PYRITE_KERNEL_BACKEND`` at call time, case-insensitive and
    stripped; a blank value means the default. Any other value raises
    ``ValueError`` naming the allowed values.
    """
    raw = env_value("PYRITE_KERNEL_BACKEND", "numba")
    backend = raw.strip().lower() or "numba"
    if backend not in KERNEL_BACKENDS:
        raise ValueError(
            f"PYRITE_KERNEL_BACKEND must be one of {', '.join(KERNEL_BACKENDS)}; got {raw!r}"
        )
    return backend


def native_rounding_verified(*sites):
    """Whether the Rust twins can reproduce the reference rounding at ``sites``.

    Some compiled references round differently per build: NumPy's random
    wedge, complex multiply, ``np.interp`` and signed-zero ``minimum``/
    ``maximum``, OpenBLAS ``ddot``/``dgemv``/``dgemm``, SciPy's Cephes, Brent
    and ``NI_Correlate1D``, and Numba's fast-math contraction. Under ``rust``,
    :func:`.native_reference.calibrate` probes each site the first time a call
    asks for it (once per process), installs the matching rounding in
    :mod:`pyrite._native`, and records whether it can reproduce the site. Call sites route a twin only when
    every site it reaches is reproducible, so an unverified platform falls
    back to the reference instead of differing. No names means every site.
    Always ``False`` under ``numba``, which never imports the probes.
    """
    if kernel_backend() != "rust":
        return False

    from .native_reference import SITE_PROBES, calibrate

    return calibrate(*sites).issuperset(sites or SITE_PROBES)
