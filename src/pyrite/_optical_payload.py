"""Shared content identity for optical scores, independent of case identity."""

import hashlib

from ._util.hashing import canonical_json_bytes

OPTICAL_UNITS = "photons/(incident primary eV)"
JOINT_DOMAIN = "downstream hemisphere, infinite-film estimate"
OPTICAL_SPECTRA = ("cherenkov_internal", "optical_joint", "collected")
_ARRAYS = ("energy_eV", *OPTICAL_SPECTRA)


def optical_content_sha256(score: dict) -> str:
    """Bind detector metadata and the exact bytes of each host spectrum."""
    metadata = {k: v for k, v in score.items() if k != "content_sha256" and k not in _ARRAYS}
    digest = hashlib.sha256(canonical_json_bytes(metadata))
    for name in _ARRAYS:
        array = score[name]
        digest.update(canonical_json_bytes((name, array.dtype.str, array.shape)))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()
