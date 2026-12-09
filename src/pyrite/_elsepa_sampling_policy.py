"""Versioned identity of the ELSEPA angular quantile interpolation (#1426).

The ELSEPA elastic sampler inverts one uniform on the two tabulated angular
laws that bracket the electron's energy and mixes the two node quantiles in
``ln E`` (``montecarlo/transport/scattering._sample_cos_theta_elsepa``, its
CUDA twin and Ferrite port). The mix was linear until #1426, which overshot
the first transport cross section by +3 to +4 % at 0.1-1 MeV between the
native grid's nodes; it is now geometric, ``mu0**(1 - f) * mu1**f``, which
matches a 6x denser reference grid in transport within statistics. Mixed
elastic soft moments and detector-cone splitting follow the same law.
ELSEPA cases' dataset identity, content key and provenance carry
:data:`ELSEPA_SAMPLING_MODEL`. Other elastic models never carry it, so their
digests are unchanged.
"""

ELSEPA_SAMPLING_MODEL = "geometric-quantile-v1"


def elsepa_sampling_markers(elastic_model) -> dict[str, str]:
    """``{"elsepa_sampling_model": ...}`` for an ELSEPA case, else empty."""
    if elastic_model != "elsepa":
        return {}
    return {"elsepa_sampling_model": ELSEPA_SAMPLING_MODEL}
