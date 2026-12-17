"""Characteristic line escape for affine pieces and complete assembly flights."""

from ..transport._photon_geometry import PhotonGeometry
from . import _characteristic_fused
from .segment_escape import mean_transmission


def prepare_escape(segments, index, length, energy, n_hat, layers, groove, paths, xp):
    """Keep assembly flights intact for energy-dependent quadrature.

    Legacy paths distribute each source length across its affine pieces.
    Validation: characteristic-radiation, segment-escape-average
    """
    if isinstance(layers, PhotonGeometry):
        from ._assembly_escape import characteristic_transmission

        transmission = characteristic_transmission(layers, segments, index, n_hat)
        return index, length, energy, None, None, {"assembly_transmission": transmission}
    owner, fraction, start, end = paths(segments, index, n_hat, layers=layers, groove=groove, xp=xp)
    return index[owner], length[owner] * fraction, energy[owner], start, end, {}


def weighted_lines(start, end, mu, path_cm, sigma, xp):
    """Apply the linear-piece Beer average, using the fused kernel when available."""
    tau_start, tau_end = start @ mu, end @ mu
    weighted = _characteristic_fused.weighted_transmission(tau_start, tau_end, path_cm, sigma)
    if weighted is not None:
        return weighted
    return path_cm[:, None] * sigma * mean_transmission(tau_start, tau_end, xp=xp)
