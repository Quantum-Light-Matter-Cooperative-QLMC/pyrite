"""Public entry points for the CXR CXR spectrum and the route dispatch.

:func:`mc_cxr_spectrum` builds a :class:`~._setup.SpectrumRequest`;
:func:`_mc_spectrum` prepares it, picks the per-hkl or batched accumulation
route, and finalizes. :func:`mc_cxr_spectrum_solid_angle` integrates the result
over a detector solid angle.
"""

from dataclasses import replace

import numpy as np

from ...._backend import REAL, _to_cpu, xp
from .._deferred_mass import settle_electron_mass
from ..coherent_population import require_resolved_power
from . import _policy
from ._batched import _accumulate_batched
from ._coverage import (
    line_data_coverage,
    line_data_coverage_enabled,
    publish_line_data_coverage,
)
from ._kernels import _audit_skips_reduction
from ._per_hkl import _accumulate_per_hkl
from ._setup import SpectrumRequest, _prepare_spectrum
from ._stokes import lab_basis


def mc_cxr_spectrum(
    segments,
    E_grid_eV,
    crystal,
    hkl_list,
    theta_obs_rad=np.deg2rad(119.0),
    B_ang2=None,
    use_henke=True,
    absorber_element="C",
    chunk=40000,
    n_hat=None,
    composition=None,
    beam_uvw=None,
    azimuth_rad=0.0,
    recip_miscut_rad: tuple[float, float] | None = None,
    sinc_cutoff=None,
    components=False,
    node_support_cutoff="auto",
    layers=None,
    mosaic_fwhm_rad=None,
    mosaic_nodes=1,
    mosaic_sampling="quadrature",
    mosaic_seed=None,
    surface_hkl: tuple[int, int, int] | None = None,
    groove=None,
    coherent=False,
    electron_limit=None,
    E_cut_keV=None,
    _table_cache=None,
    longitudinal_rms_fs=None,
    line_quadrature="node",
    truncation_audit=None,
    temporal=None,
    coefficient_capture=None,
    physical_electrons=None,
    coherent_flat_omission_limit=0.0,
    phase_retention=None,
    _fiber_history_rolls=None,
    *,
    stokes=False,
):
    """
    Per-electron CXR spectrum d2N/dE dOmega [photons / eV / sr / electron] on
    E_grid_eV, summed over the trajectory segments and the listed reflections.
    Per segment and reflection (Zhai SI Eqs. 5-7, nonrelativistic)::

      omega_res = beta*v_hat.g / (1 - beta*v_hat.n)
      d2N/dE/dOmega = alpha*omega/(4*pi^2*hbar*c) * abs(A)^2 * t_L^2
                      * sinc^2[(1-beta*v.n)*(omega-omega_res)*t_L/2] * T_abs

    with A = A_PXR + A_CBS per polarization (Feranchuk Eqs. 13/14 at omega_res),
    t_L = L_seg/beta, and T_abs the Beer-Lambert escape factor's mean along the
    segment (exact integrated yield). The finite-time sinc^2 is the centered
    integral of ``exp(i 2 P t)`` over ``t_L`` (normalized-sinc convention) under
    a constant segment velocity and amplitude; at zero detuning it is
    ``t_L**2``. The phased-field reductions (coherent, flight-grouped) instead
    take ``t_L F`` per linear escape piece -- the exact formation integral with
    the amplitude damped by ``exp(-tau/2)`` and phased by the in-medium escape
    leg along the piece, centred on the escape-path root -- whose square
    integrates to the same mean.

    Validation: finite-time-lineshape

    Physical model, documented once under ``docs/physics/``:

    - escape and self-absorption (segment mean or per-piece formation integral,
      above; Validation: segment-escape-average, coherent-formation-absorption),
      and the in-medium
      dispersion ``k = n(omega) omega`` that both the kinematics and the
      coherent propagation phase run on -- real part only, bulk response, so
      grazing geometry is out of scope: radiation-physics/photon-escape-and-dispersion.md
    - crystal orientation (``beam_uvw`` a direct-lattice axis along +z,
      ``surface_hkl`` a reciprocal plane normal, ``recip_miscut_rad`` tilting
      only g) and the mosaic average: geometry/transport-geometry.md,
      materials/crystal-mosaicity.md
    - coherent field summation, its two coherence scales, and the bounded cross-g
      terms dropped by keeping reflections and orientations incoherent:
      radiation-physics/coherent-emission.md

    Mutually exclusive: ``coherent`` with ``components``, ``beam_uvw`` with
    ``surface_hkl``, the Monte-Carlo mosaic with analytic ``mosaic_fwhm_eV``;

    Validation: line-absorption-tabulation, self-absorption,
    finite-transverse-crystal, blazed-groove-geometry, xray-in-medium-resonance,
    xray-in-medium-propagation-phase, surface-hkl-orientation, mosaic-mc,
    cross-reflection-coherence

    Parameters
    ----------
    segments
        Transport output mapping from :func:`simulate_trajectories`.
    E_grid_eV
        One-dimensional line photon-energy grid in eV.
    crystal, hkl_list
        Catalog crystal key and reciprocal reflections to sum.
    theta_obs_rad, n_hat
        Polar observation angle [rad], or a sample-frame direction overriding it.
    B_ang2, use_henke
        Required Debye--Waller ``B`` factor in square angstroms (scalar, or
        a Friedel-even callable mapping integer hkl tuples to projected B), and
        whether to include anomalous energy-dependent atomic form factors.
    absorber_element, composition
        Elemental or compound self-absorption description.
    chunk
        Maximum transport segments processed per spectrum chunk.
    beam_uvw, surface_hkl, azimuth_rad, recip_miscut_rad
        Crystal-orientation controls.
    sinc_cutoff
        Optional dimensionless finite-time tail cutoff; ``None`` is exact.
    node_support_cutoff
        Optional ``x_c`` of the support-windowed incoherent node reduction
        (per-row and flight-grouped routes): each line or flight is evaluated
        exactly within ``|v| <= x_c`` of its pole and by its cycle-averaged
        far-field expansion elsewhere, so cost scales with support while the
        tail mass is retained (isolated resolved-line signed yield error is
        ``O(1/x_c^2)``, mass-L1 is ``O(1/x_c)``; grouped accuracy is qualified
        on saved scenes). ``None`` is the full-node reference. NumPy or float32 CuPy on
        uniform grids only; other configurations, and the flight-grouped route
        through ``layers``, run the full-node reduction.
        Explicit numeric cutoffs are refused with ``coherent``, ``sinc_cutoff``
        and bin-mean quadrature. The default ``"auto"`` selects 100 on
        supported routes and retains exact full-node evaluation for lines
        whose beat is unresolved (fewer than four samples per fastest phase
        cycle); unsupported routes retain their reference reduction, and on
        CuPy only the flight-grouped route windows (the dense per-row reducer
        is faster there).
        Validation: node-support-window-tail
    components
        Return separate PXR and CBS diagonal contributions with the total.
    stokes
        ``True`` returns the intrinsic PXR + CBS Stokes density on the supplied
        energy grid, with columns I, Q, U, V. I is bitwise equal to the scalar
        result. Use ``"pxr"`` or ``"cbs"`` for the corresponding diagonal
        channel alone, without PXR/CBS interference.
        Q references sample +x projected onto the sky plane (sample +y
        near the x axis). V is positive for the Jones vector (1, +i) in a
        right-handed transverse frame. With components=True only the total
        is replaced by its Stokes density. Validation: cxr-stokes-output
    mosaic_fwhm_rad, mosaic_nodes
        Mosaic rocking-curve FWHM and quadrature nodes per tilt axis.
    mosaic_sampling, mosaic_seed
        ``"quadrature"`` (default) evaluates every row at the
        ``mosaic_nodes**2`` Gauss-Hermite tilts. ``"history"`` draws
        ``mosaic_nodes`` crystallite tilts per electron history from the run
        ``mosaic_seed``, shared by all its rows and reflections, each weighted
        ``1/mosaic_nodes``; incoherent only. Validation: mosaic-mc-sampled
    layers, groove
        Optional film-first absorber stack, and optional blazed-groove escape
        geometry for the beam-entrance face.
        On CPU, layers also accepts prepared boxes, Boolean box solids and
        strictly convex triangular-facet STL shells with one
        emitting crystal occurrence per call. Supply occurrence indices in
        segment layer and crystal orientation in the assembly frame.
        Cylinder side paths with varying normals use bounded secant panels.
        These panels and paths with different material gradients use a
        per-reflection CPU root. For transverse offsets supply physical_electrons and sampled
        per-row t0_ang (zero by default), without longitudinal_rms_fs.
    coherent
        Sum segment fields coherently instead of segment intensities.
    electron_limit, E_cut_keV
        Optional leading macro-electron count used for normalization, and
        optional post-transport electron-energy cutoff in keV.
    longitudinal_rms_fs
        Resolved Gaussian RMS bunch duration for analytic coherent averaging.
    line_quadrature
        ``"node"`` (default) samples ``sinc^2`` at each grid node. ``"bin-mean"``
        writes each node's bin mean of the closed-form integrated profile, so
        ``sum(spec * bin_width)`` is the in-window line yield at any spacing;
        bins follow ``characteristic._energy_bin_edges_and_widths``. A
        yield-only quadrature: it smooths peak height and width. Incoherent
        only; refused with ``coherent``, ``sinc_cutoff``, or numerical
        substeps. Validation: sinc-bin-integration
    truncation_audit
        Optional mutable mapping holding the axis ``start_eV``/``stop_eV``;
        incoherent routes add each line's whole and out-of-axis mass bound
        (``line_mass``, ``mass_above``, ``mass_below``, un-normalised device
        scalars). Validation: line-grid-resonance-bandwidth
    temporal
        Optional :class:`~._temporal.TemporalProfile` (opt-in). This call adds
        its per-electron ``I(t)`` for ``n_hat`` into the profile, from the
        same lines and emission policy as the spectrum. Forces the per-hkl
        route. Validation: temporal-intensity-profile
    physical_electrons
        Physical bunch population N (zero or >=1). With M incident samples,
        returns [G + (N-1) F (P-G)/(M-1)]/M; requires M>=2 for N>1.
        Finite negative estimates warn and remain signed. Nonfinite
        estimates raise an error. None retains the historical sampled-bunch
        blend for direct low-level callers.
        Validation: coherent-physical-bunch-population
    coefficient_capture
        Optional callable (coherent route only). Called once per
        ``(reflection, orientation)`` row with ``(st, idx, coefs, good,
        lines)``: the row's segment indices, per-polarization complex
        coefficients, formation-valid mask and formation constants, exactly
        as the reducer uses them. Read-only diagnostic hook for coherent
        line-grid windows; forces the per-hkl route and leaves the spectrum
        unchanged. The setup exposes ``capture_phase_rad``,
        ``capture_mosaic_weight`` and ``capture_transverse_envelope`` for the
        current row's midpoint phase, production intensity weight and
        nonincreasing transverse form-factor bound (or ``None``). Validation: coherent-line-grid-windowed-resolution
    coherent_flat_omission_limit
        Nonnegative share of a row's per-electron floor ``sum_e |S_e|^2`` that
        the inter-electron estimator may omit. Where ``F (N - 1)`` is at most
        this value the all-electron ``|sum_e S_e|^2`` term is not evaluated and
        the row keeps its floor. N is physical_electrons when supplied, else
        the sampled electron count. Physical slabs use F=1; finite footprints
        use the certified Gaussian F_z. ``0`` (default) evaluates the full
        estimator bit-identically. Validation: coherent-flat-term-omission

    phase_retention
        Optional ``PhaseRetentionPolicy`` cost/observable gate for the existing
        certified flat omission. Unknown cost or unsupported scope retains full
        phase. ``enabled=False`` disables omission. The existing omission limit
        supplies the accuracy share; no additional budget is allocated. With
        ``None``, the historical explicit omission control is unchanged.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray
        Per-electron density in photons per eV per sr. With ``components=True``,
        total, PXR-diagonal and CBS-diagonal arrays; the latter two exclude
        their interference term.

    Raises
    ------
    ValueError
        If required physical inputs or mutually exclusive controls are invalid.
    NotImplementedError
        For coherent emission from secondary transport.

    Validation: coherent-emission, coherent-line-spectrum,
    coherent-segment-midpoint-time, finite-footprint-longitudinal-decoherence,
    transverse-bunch-form-factor

    Validation: coherent-inter-electron-decoherence
    Validation: coherent-line-hkl-batch
    Validation: line-hkl-batch
    Validation: substep-radiation-invariance
    """
    request = SpectrumRequest(
        segments=segments,
        E_grid_eV=E_grid_eV,
        crystal=crystal,
        hkl_list=hkl_list,
        theta_obs_rad=theta_obs_rad,
        B_ang2=B_ang2,
        use_henke=use_henke,
        absorber_element=absorber_element,
        chunk=chunk,
        n_hat=n_hat,
        composition=composition,
        beam_uvw=beam_uvw,
        azimuth_rad=azimuth_rad,
        recip_miscut_rad=recip_miscut_rad,
        sinc_cutoff=sinc_cutoff,
        node_support_cutoff=node_support_cutoff,
        components=components,
        layers=layers,
        mosaic_fwhm_rad=mosaic_fwhm_rad,
        mosaic_nodes=mosaic_nodes,
        mosaic_sampling=mosaic_sampling,
        mosaic_seed=mosaic_seed,
        surface_hkl=surface_hkl,
        groove=groove,
        coherent=coherent,
        electron_limit=electron_limit,
        E_cut_keV=E_cut_keV,
        _table_cache=_table_cache,
        longitudinal_rms_fs=longitudinal_rms_fs,
        line_quadrature=line_quadrature,
        truncation_audit=truncation_audit,
        temporal=temporal,
        coefficient_capture=coefficient_capture,
        physical_electrons=physical_electrons,
        coherent_flat_omission_limit=coherent_flat_omission_limit,
        phase_retention=phase_retention,
        _fiber_history_rolls=_fiber_history_rolls,
    )
    if stokes and _fiber_history_rolls is not None:
        raise ValueError("Stokes output requires the reflection and crystallite orientation route")
    if stokes in ("pxr", "cbs"):
        if components or any(
            x is not None for x in (temporal, coefficient_capture, truncation_audit)
        ):
            raise ValueError("single-channel Stokes requests return only the selected spectrum")
        return _stokes_spectrum(request, stokes)
    if stokes is not True and stokes is not False:
        raise ValueError("stokes must be False, True, 'pxr', or 'cbs'")
    if stokes and _audit_skips_reduction(truncation_audit):
        raise ValueError("Stokes output requires a spectrum reduction")
    result = _mc_spectrum(request)
    if not stokes:
        return result
    if components:
        total, pxr, cbs = result
        return _stokes_spectrum(request, "total", total), pxr, cbs
    return _stokes_spectrum(request, "total", result)


def _stokes_spectrum(request, channel, intensity=None):
    """Reduce signed Stokes densities while preserving the production trace."""
    audit = request.truncation_audit
    if audit is not None and "ceiling_eV" in audit:
        # Preserve the production line window without writing the caller's audit.
        audit = {"ceiling_eV": audit["ceiling_eV"]}
    else:
        audit = None
    st = _prepare_spectrum(
        replace(
            request,
            _stokes=channel,
            components=False,
            temporal=None,
            coefficient_capture=None,
            truncation_audit=audit,
        )
    )
    n_targets = 4 if intensity is None else 3
    st.stokes = tuple(xp.zeros(st.E_grid.size, dtype=xp.float64) for _ in range(n_targets))
    st.stokes_basis = tuple(xp.asarray(axis, dtype=REAL) for axis in lab_basis(st.n_hat))
    _accumulate_per_hkl(st)
    if st.node_tail is not None:
        st.node_tail.apply(st.stokes)
    reduced = _to_cpu(xp.stack(st.stokes, axis=1) / st.Ne)
    if intensity is not None:
        return np.column_stack((intensity, reduced))
    if request.coherent and request.physical_electrons is not None:
        require_resolved_power(
            reduced[:, 0],
            energy_eV=st.E_grid_host,
            incident_samples=st.Ne,
            physical_electrons=request.physical_electrons,
            quantity=f"{channel}_spectral_power",
        )
    return reduced


def _finalize_spectrum(st):
    """Phase 3: normalise the accumulated buffers to per-electron units.

    ``spec`` carries the sum over segments of every reflection and
    orientation; dividing by the electron count gives the documented
    ``d2N/dE dOmega`` per incident electron. With ``components`` the PXR and
    CBS buffers are normalised alongside it.
    """
    components = st.request.components
    Ne = st.Ne
    spec = st.spec
    spec_pxr = st.spec_pxr
    spec_cbs = st.spec_cbs
    if st.request.coherent and st.request.physical_electrons is not None:
        require_resolved_power(
            spec,
            energy_eV=st.E_grid,
            incident_samples=Ne,
            physical_electrons=st.request.physical_electrons,
            quantity="spectral_power",
        )
        if st.temporal_buf is not None:
            require_resolved_power(
                st.temporal_buf,
                incident_samples=Ne,
                physical_electrons=st.request.physical_electrons,
                quantity="temporal_power",
            )
    if st.temporal_buf is not None:
        st.request.temporal.commit(st.temporal_buf, 1.0 / Ne)

    if components:
        return _to_cpu(spec / Ne), _to_cpu(spec_pxr / Ne), _to_cpu(spec_cbs / Ne)
    return _to_cpu(spec / Ne)


def _needs_per_hkl_route(st):
    """Whether this configuration must take the per-hkl compatibility loop.

    The batched ``(n_seg, N_g)`` path covers the single-slab absorber, with or
    without a finite crystal footprint -- the escape DISTANCE is g-independent
    either way, so it hoists -- for both coherent and incoherent emission.
    Incoherent layered and grooved absorbers take it too: their escape pieces
    are g-independent as well, and only the per-layer mu(E_res) varies per
    row (``_escape_mu``). Layered runs also batch for coherent emission.
    Coherent grooves use the per-hkl loop, as does any layered or grooved
    run with ``_policy._BATCH_LAYERED_ESCAPE`` off. Coherent
    sinc-windowed runs use it except when the CUDA-fp32 streaming kernel can
    apply the same cutoff without materializing dense field matrices.

    The flight-grouped reduction lives there too: its segmented complex sum
    has no batched or device counterpart yet, and correctness of the default
    incoherent yield outranks the batched path's launch-count win on the
    substepped configuration.

    An opt-in temporal profile also takes this route: its hooks sit on the
    per-row line data every policy computes here. So does the per-history
    sampled mosaic, whose reciprocal vector varies per segment row.
    """
    req = st.request
    stream_handles_cutoff = (
        _policy._USE_JIT_COHERENT_STREAM
        and getattr(xp, "__name__", "") == "cupy"
        and np.dtype(REAL) == np.dtype(np.float32)
    )
    return bool(
        (req.coherent and req.sinc_cutoff is not None and not stream_handles_cutoff)
        or (req.coherent and req.groove is not None)
        or (
            (req.groove is not None or req.layers is not None) and not _policy._BATCH_LAYERED_ESCAPE
        )
        or st.grouped
        or req.temporal is not None
        or req.coefficient_capture is not None
        or st.mosaic_sampled is not None
        or req._fiber_history_rolls is not None
    )


def _mc_spectrum(request):
    """Run the three spectrum phases for a bound request.

    Validation: line-scoring-roulette
    """
    if request._fiber_history_rolls is not None:
        from ._fiber_history import validate_history_roll_request

        validate_history_roll_request(request)
    st = _prepare_spectrum(request)
    if st.grouped and request.truncation_audit is not None:
        # The grouped reduction sums substep fields per flight and fills no
        # row audit: collected lines, line masses and edge fractions would all
        # read as empty. Treating substeps as independent sinc lines would drop
        # their interference cross terms. Validation: line-grid-resonance-bandwidth
        raise ValueError(
            "a truncation audit (measured bandwidth, line-mass or adaptive pass) "
            "does not support flight-grouped substeps: their summed fields carry "
            "no audited sinc-line mass. Use the automatic bandwidth policy, or "
            "transport without max_dE_frac."
        )
    coverage = line_data_coverage(st) if line_data_coverage_enabled() else None
    try:
        if st.escape_gradient.ndim == 3 or _needs_per_hkl_route(st):
            _accumulate_per_hkl(st)
        else:
            _accumulate_batched(st)
    except BaseException:
        settle_electron_mass(request.truncation_audit, failed=True)
        raise
    # Deferred per-electron line mass (#1481) lands before the call returns.
    settle_electron_mass(request.truncation_audit)
    if st.node_tail is not None:
        # Far tails of every windowed line, one convolution per call.
        # Validation: node-support-window-tail
        st.node_tail.apply([st.spec, st.spec_pxr, st.spec_cbs][: 3 if request.components else 1])
    result = _finalize_spectrum(st)
    if coverage is not None:
        publish_line_data_coverage(coverage)
    return result


def mc_cxr_spectrum_solid_angle(
    segments,
    E_grid_eV,
    crystal,
    hkl_list,
    *,
    n_hats,
    weights,
    groove=None,
    **kwargs,
):
    """
    Solid-angle-INTEGRATED per-electron CXR spectrum dN/dE [photons / eV /
    electron], already x Omega: ``sum_i weights_i * mc_cxr_spectrum(n_hat=n_hats_i)``.

    The finite detector face is tiled by detector_directions() into directions
    ``n_hats`` (sample frame) carrying solid-angle ``weights``. Because the
    resonance energy AND the amplitudes depend on n_hat, summing per-direction
    spectra yields the true, generally ASYMMETRIC integrated lineshape and the
    across-face intensity gradient -- the first-principles replacement for the
    flat-Omega + analytic aperture_fwhm_eV pair (docs/physics/detectors/detector-solid-angle.md). It
    reuses the validated single-angle mc_cxr_spectrum, so a 1-direction grid
    reproduces ``spec * Omega`` exactly (the regression anchor).

    Units: the result ALREADY includes the solid angle (the weights carry
    dOmega). When consuming it do NOT multiply by domega_sr again, and drop the
    aperture_fwhm_eV term from the detector convolution (keep the EDS-resolution
    term). This is an opt-in tool; it does not change the checkpoint pipeline's
    single-n_hat unit convention. ``**kwargs`` forward to mc_cxr_spectrum (B_ang2,
    use_henke, layers, composition, beam_uvw, azimuth_rad, mosaic_*, ...).

    groove: forwarded to mc_cxr_spectrum's blazed-groove escape model, but ONLY
    when ``n_hats`` carries a single direction (the ``n_side=1`` case of
    detector_directions() -- N == n_side**2, so N > 1 means n_side > 1).
    Tiling the detector face into multiple directions breaks the relief-facet
    parallelism the groove geometry assumes (each tile would need its own
    working-facet family), so a multi-direction grid with groove set raises
    ValueError rather than silently mixing per-tile escape paths.

    Parameters
    ----------
    segments, E_grid_eV, crystal, hkl_list
        Inputs forwarded to :func:`mc_cxr_spectrum`.
    n_hats
        Observation directions with shape ``(n_direction, 3)``.
    weights
        Matching solid-angle quadrature weights in sr.
    groove
        Optional blazed-groove geometry; supported only for one direction.
    **kwargs
        Additional keyword arguments forwarded to :func:`mc_cxr_spectrum`.

    Returns
    -------
    numpy.ndarray
        Solid-angle-integrated CXR spectrum in photons per incident electron
        per eV.

    Raises
    ------
    ValueError
        If direction/weight shapes differ or grooves are combined with tiling.

    Validation: blazed-groove-geometry
    """
    n_hats = np.asarray(n_hats, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if n_hats.ndim != 2 or n_hats.shape[1] != 3:
        raise ValueError("n_hats must be (N, 3)")
    if weights.shape != (n_hats.shape[0],):
        raise ValueError("weights must be (N,) matching n_hats")
    if kwargs.get("stokes") and n_hats.shape[0] > 1:
        raise ValueError("Stokes output needs a single observation direction")
    if groove is not None and n_hats.shape[0] > 1:
        raise ValueError(
            "groove escape supports n_side=1 only -- detector tiles break "
            "the relief-facet parallelism"
        )
    total = None
    for n_i, w_i in zip(n_hats, weights, strict=True):
        spec_i = np.asarray(
            mc_cxr_spectrum(
                segments, E_grid_eV, crystal, hkl_list, n_hat=n_i, groove=groove, **kwargs
            )
        )
        contrib = float(w_i) * spec_i
        total = contrib if total is None else total + contrib
    return total


# Historical public/pickle owner; also valid for direct-first imports.
mc_cxr_spectrum.__module__ = "pyrite.montecarlo.spectrum"
mc_cxr_spectrum_solid_angle.__module__ = "pyrite.montecarlo.spectrum"
