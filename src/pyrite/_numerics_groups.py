"""Typed ``Numerics`` sections and local kernel controls (#680, #1947).

These are *values*, not schedulers. ``pyrite.execution.Executor`` and
``ResourceRequest`` (#681) orchestrate case dispatch independently.
:class:`pyrite.Numerics` is a composition of these sections only; each setting
has one owning section and lowers to the same case fields as before.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Literal

from ._absorption_pruning import AbsorptionPruning
from ._cone_splitting import ConeSplitting
from ._cxr_reflections import CxrReflections
from ._energy_bins import EnergyBins
from ._entry_sampling import EntrySampling
from ._line_resolution import validate_line_resolution
from ._line_roulette import LineRoulette


@dataclass(frozen=True)
class TransportNumerics:
    """Electron transport integration scheme, distinct from interaction physics.

    ``max_dE_frac=0`` disables fractional-loss substepping. These values
    affect the scientific approximation and remain part of case identity.
    """

    energy_model: Literal["frozen", "midpoint"] = "midpoint"
    max_dE_frac: float = 0.0

    def __post_init__(self) -> None:
        if self.energy_model not in ("frozen", "midpoint"):
            raise ValueError("energy_model must be 'frozen' or 'midpoint'")
        value = self.max_dE_frac
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("max_dE_frac must be finite and non-negative")
        if value and self.energy_model != "midpoint":
            raise ValueError("max_dE_frac > 0 requires energy_model='midpoint'")


@dataclass(frozen=True)
class RadiationNumerics:
    """Radiation spectral-grid, CXR quadrature and radiation-output choices.

    Photon grids and truncation choices may affect scientific results; they
    must not be treated as execution-only options. ``energy_bins`` holds
    sampled true-photon energies (:class:`EnergyBins`; ``None`` uses catalog
    defaults). ``cxr_reflections`` controls reflection truncation and mosaic
    quadrature. ``line_resolution`` selects ``"sinc-oversampled"`` (default,
    sinc-Nyquist step / 8; converges peak/FWHM) or ``"sinc-nyquist"`` (8x fewer
    nodes, area only; over-budget opt-out); ``None`` adds no identity key,
    explicit values do, and cannot be combined with an explicit
    ``energy_bins.cxr`` grid. ``temporal_profile`` opts into the temporal CXR
    output diagnostic; ``False`` adds no case-identity key.
    ``cxr_stokes`` opts into intrinsic Stokes densities for a scalar observation
    direction with a fixed reflection set.
    """

    cxr_reflections: CxrReflections = field(default_factory=CxrReflections)
    energy_bins: EnergyBins | None = None
    line_resolution: Literal["sinc-oversampled", "sinc-nyquist"] | None = None
    temporal_profile: bool = False
    cxr_stokes: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.cxr_reflections, CxrReflections):
            raise TypeError("cxr_reflections must be a CxrReflections")
        if self.energy_bins is not None and not isinstance(self.energy_bins, EnergyBins):
            raise TypeError("energy_bins must be an EnergyBins or None")
        if type(self.temporal_profile) is not bool:
            raise TypeError("temporal_profile must be a bool")
        if type(self.cxr_stokes) is not bool:
            raise TypeError("cxr_stokes must be a bool")
        validate_line_resolution(self.line_resolution, self.energy_bins)

    def __setstate__(self, state: dict[str, object]) -> None:
        # Pickles from before #1947 carry no line-resolution or temporal entry.
        state.setdefault("line_resolution", None)
        state.setdefault("temporal_profile", False)
        state.setdefault("cxr_stokes", False)
        self.__dict__.update(state)


@dataclass(frozen=True)
class VarianceReduction:
    """Opt-in Monte Carlo estimators and approximations (experimental, #1947).

    ``line_roulette`` opts an incoherent scalar-detector run into
    inverse-probability scoring of its CXR lines. ``cone_split`` (#379) opts
    transport into detector-cone splitting toward the case's detector
    direction. ``absorption_pruning`` (#1568) drops final BremsLib continuum
    escape pieces whose transmission is at most its threshold, on the admitted
    FP64 GPU workload only. ``entry_sampling`` (#1898) draws the analytic
    beam entrance from scrambled Sobol point sets on fixed-budget runs. Each
    ``None`` is analog and adds nothing to case identity.
    """

    line_roulette: LineRoulette | None = None
    cone_split: ConeSplitting | None = None
    absorption_pruning: AbsorptionPruning | None = None
    entry_sampling: EntrySampling | None = None

    def __post_init__(self) -> None:
        for name, kind in (
            ("line_roulette", LineRoulette),
            ("cone_split", ConeSplitting),
            ("absorption_pruning", AbsorptionPruning),
            ("entry_sampling", EntrySampling),
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, kind):
                raise TypeError(f"{name} must be a {kind.__name__} or None")


TRANSPORT_SCHEDULES = ("full-history", "continuation", "auto")
#: CUDA transport threads per block (mirrors ``TransportKernelConfig``).
KERNEL_THREADS = (32, 64, 128, 256, 512, 1024)
#: CXR reduction kernel variants (``cxr_jit_kernel._kernel_<k>e``).
CXR_ENERGIES_PER_BLOCK = (1, 2, 3, 4)


@dataclass(frozen=True)
class TransportKernelTuning:
    """Per-electron/CUDA transport batching and schedule controls (experimental, #776).

    ``schedule`` is ``"full-history"``, ``"continuation"`` or ``"auto"``
    (#799) and takes precedence over ``PYRITE_MC_TRANSPORT_SCHEDULE``;
    ``None`` defers to that variable, then ``"auto"`` (the #799 default).
    ``continuation_rows`` is the continuation row quantum: the trajectory rows
    each active history may emit per launch. ``None`` sizes it per pass
    (#1396): the first round runs 256 rows, later rounds a power of two in
    16-256 covering the 95th percentile of that round's rows per history. It
    counts emitted rows, not wall-clock time, and no launch ends early when its
    first history finishes; it requires ``"continuation"`` or ``"auto"``.
    ``electron_batch`` caps the electrons (or concurrent continuation
    histories) per transport launch and takes precedence over
    ``PYRITE_MC_ELECTRON_BATCH_MAX`` (``None``: that variable, then 65536 for
    full-history batches and only the scratch budget for continuation lanes).
    ``scratch_mib`` is the device scratch budget, in MiB, that full-history
    batches and continuation lanes are sized from (``None``: 512); it, not
    ``electron_batch``, usually sets how many histories share one launch.
    ``kernel_threads`` is the CUDA transport launch's threads per block, one of
    32, 64, 128, 256, 512 or 1024 (``None``: 32, #875). Both are per scene and GPU
    tuning knobs (#825). These fields leave transport bitwise-identical.
    ``precision`` is the exact CUDA kernel's arithmetic (#838): ``"mixed"``
    (FP32 table lookups and sampling, FP64 accumulation), ``"fp64"``, or
    ``None`` for ``PYRITE_MC_TRANSPORT_PRECISION``, then the default
    (``montecarlo.transport.precision.DEFAULT_TRANSPORT_PRECISION``); other
    cores always run FP64. It changes trajectories at rounding scale and moves
    observables by less than one third of the #510 statistical budget, so,
    like the backend, it is recorded in run provenance rather than case
    identity. No field enters case identity. Batch executors reject
    non-default values and use the variables.
    """

    schedule: Literal["full-history", "continuation", "auto"] | None = None
    continuation_rows: int | None = None
    electron_batch: int | None = None
    scratch_mib: int | None = None
    kernel_threads: int | None = None
    precision: Literal["fp64", "mixed"] | None = None

    def __post_init__(self) -> None:
        if self.precision is not None and self.precision not in ("fp64", "mixed"):
            raise ValueError("precision must be 'fp64', 'mixed' or None")
        if self.schedule is not None and self.schedule not in TRANSPORT_SCHEDULES:
            raise ValueError(f"schedule must be one of {TRANSPORT_SCHEDULES} or None")
        threads = self.kernel_threads
        if threads is not None and (type(threads) is not int or threads not in KERNEL_THREADS):
            raise ValueError(f"kernel_threads must be one of {KERNEL_THREADS} or None")
        for name in ("continuation_rows", "electron_batch", "scratch_mib"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        rows = self.continuation_rows
        if rows is not None and self.schedule not in TRANSPORT_SCHEDULES[1:]:
            raise ValueError("continuation_rows requires schedule='continuation' or 'auto'")


@dataclass(frozen=True)
class KernelTuning:
    """Local transport-kernel selection and spectrum batch sizes.

    This is **not** a ``pyrite.execution.Executor`` and does not choose a
    SLURM/local scheduler, process-pool size or resource request. The latter
    are owned by #681's execution orchestration API; in-process CPU workers,
    thread caps and host-memory limits are :class:`pyrite.execution.HostResources`
    (#1956). These controls still
    lower through existing case fields; their effect on cache identity is
    **not** changed or presumed invariant in this compatibility slice.
    ``transport`` holds the experimental CUDA transport schedule
    (:class:`TransportKernelTuning`), which never enters case identity.
    ``characteristic_chunk`` (segments per characteristic-line reduction;
    ``None``: automatic, #1455) is independent of ``brem_chunk``. The automatic
    device size follows characteristic's own per-segment intermediates, not
    the line-energy grid; the CPU keeps its grid-sized default. It changes
    only FP64 summation order (#1313) and never enters case identity.
    ``cxr_threads`` (32-1024, ``None``: 512) and ``cxr_energies_per_block``
    (1-4, ``None``: 3) set the CUDA CXR line-reduction launch on the
    node-quadrature route: threads per block and how many energy nodes one
    block reduces (#825). They change summation grouping only (float
    rounding), never case identity, and their best values depend on the scene
    and GPU.
    ``stream_block_electrons`` (experimental, #865; ``None``: off) opts
    :func:`pyrite.simulate` into live streamed scoring: transport runs in
    whole-electron blocks of this many electrons, each block is scored and
    released, and peak memory follows the block size times the segments per
    electron instead of the electron count. Spectra equal the default path up
    to floating-point summation order; transport counts are exact; it never
    enters case identity. Only scalar-detector, in-process runs of additive
    spectra are supported; other cases and entry points raise ``ValueError``
    before transport. Small blocks can increase runtime.
    ``stream_block_segments`` (experimental, default None) accepts a positive
    scoring batch size in rows or ``"auto"`` to learn it from timed batches.
    Timing can change summation order between runs. Use fixed counts
    with either transport limit. Whole histories stay together even when one
    exceeds the target. This leaves transport block sizes unchanged.
    ``stream_memory_mib`` (experimental, #868; ``None``: off; MiB) opts into
    the same streaming by device-memory target instead of an electron count:
    it caps the CuPy pool at the target for the run, sizes blocks from rows per
    electron measured on a small first block, and scales any unset
    ``scratch_mib`` and ``electron_batch`` with the block. It excludes
    ``stream_block_electrons`` and never enters case identity.
    ``stream_spill_dir`` (experimental, #1283, defaults to
    ``pyrite-line-grid-spill/`` under :func:`tempfile.gettempdir`) and
    ``stream_spill_mib`` (experimental;
    ``None``: a quarter of host headroom, at least 2048 MiB, #1453; ``0``:
    always) choose where, and above how many MiB of
    held or projected evidence, the streamed automatic line-grid pass spills
    to disk. They require ``stream_block_electrons`` or ``stream_memory_mib``,
    leave the grid bitwise unchanged and never enter case identity. A path is
    stored as ``str``; ``pyrite.simulate`` creates it and refuses an
    unwritable one before transport.
    ``math`` (#1468) is the floating-point math mode: ``"reproducible"``
    (bitwise parity where pinned; no fast-math), ``"fast"`` (adopted kernels
    may use fast-math flags, approximate transcendentals and FMA contraction;
    not bit-for-bit across hosts, devices or versions), or ``None`` for
    ``PYRITE_MATH``, then the ``numerics.math`` config key, then the built-in
    ``"reproducible"``. Unlike the other fields it **enters case identity**
    when it resolves to ``"fast"``: checkpoints never mix modes and switching
    recomputes. See ``docs/repo-design/compute/math-mode.md``.
    """

    transport_core: str = "auto"
    cxr_chunk: int | None = None
    brem_chunk: int | None = None
    transport: TransportKernelTuning = field(default_factory=TransportKernelTuning)
    cxr_threads: int | None = None
    cxr_energies_per_block: int | None = None
    stream_block_electrons: int | None = None
    stream_memory_mib: int | None = None
    stream_spill_dir: str | None = None
    stream_spill_mib: int | None = None
    characteristic_chunk: int | None = None
    math: Literal["fast", "reproducible"] | None = None
    stream_block_segments: int | Literal["auto"] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.transport_core, str) or not self.transport_core:
            raise ValueError("transport_core must be a nonempty string")
        if self.math is not None:
            from ._math_mode import validate_math_mode

            validate_math_mode(self.math)
        for name in (
            "cxr_chunk",
            "brem_chunk",
            "characteristic_chunk",
            "stream_block_electrons",
            "stream_memory_mib",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.stream_block_electrons is not None and self.stream_memory_mib is not None:
            raise ValueError("stream_block_electrons and stream_memory_mib are exclusive")
        self._check_spill()
        if not isinstance(self.transport, TransportKernelTuning):
            raise TypeError("transport must be a TransportKernelTuning")
        for name, allowed in (
            ("cxr_threads", KERNEL_THREADS),
            ("cxr_energies_per_block", CXR_ENERGIES_PER_BLOCK),
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value not in allowed):
                raise ValueError(f"{name} must be one of {allowed} or None")

    def _check_spill(self) -> None:
        directory, mib = self.stream_spill_dir, self.stream_spill_mib
        if mib is not None and (type(mib) is not int or mib < 0):
            raise ValueError("stream_spill_mib must be a non-negative integer or None")
        if directory is not None:
            if not isinstance(directory, (str, os.PathLike)) or not os.fspath(directory):
                raise ValueError("stream_spill_dir must be a nonempty path or None")
            object.__setattr__(self, "stream_spill_dir", os.fspath(directory))
        streaming = self.stream_block_electrons is not None or self.stream_memory_mib is not None
        target = self.stream_block_segments
        if target is not None and target != "auto" and (type(target) is not int or target <= 0):
            raise ValueError("stream_block_segments must be a positive integer, auto or None")
        if self.stream_block_segments is not None and not streaming:
            raise ValueError(
                "stream_block_segments requires stream_block_electrons or stream_memory_mib"
            )
        if (directory is not None or mib is not None) and not streaming:
            raise ValueError(
                "stream_spill_dir and stream_spill_mib require stream_block_electrons "
                "or stream_memory_mib"
            )

    def spectrum_launch_default(self) -> bool:
        """True when both CXR launch controls keep the built-in default."""
        return self.cxr_threads is None and self.cxr_energies_per_block is None

    def __setstate__(self, state: dict[str, object]) -> None:
        # Pickles from before #776 carry no ``transport`` entry, before #825 no
        # CXR launch controls, before #865/#868 no streaming controls, before
        # #1283 no spill controls, before #1455 no characteristic chunk, before
        # #1468 no math mode.
        state.setdefault("transport", TransportKernelTuning())
        state.setdefault("cxr_threads", None)
        state.setdefault("cxr_energies_per_block", None)
        state.setdefault("stream_block_electrons", None)
        state.setdefault("stream_block_segments", None)
        state.setdefault("stream_memory_mib", None)
        state.setdefault("stream_spill_dir", None)
        state.setdefault("stream_spill_mib", None)
        state.setdefault("characteristic_chunk", None)
        state.setdefault("math", None)
        self.__dict__.update(state)


# Pickles from before #1947 name this class ``ExecutionConfig``; keep that module
# attribute so they load. The public ``pyrite.config.ExecutionConfig`` alias is
# deprecated (#1947); the canonical name is ``KernelTuning``.
ExecutionConfig = KernelTuning
