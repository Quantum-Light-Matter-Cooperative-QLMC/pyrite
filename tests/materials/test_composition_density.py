"""Mass density stays identical to the historical authoring calculation."""

import math

import pytest
from scipy.constants import Avogadro

from pyrite.materials import authoring
from pyrite.materials._composition_density import _density
from pyrite.materials._transport_data import TRANSPORT_ELEMENTS


def test_density_preserves_authoring_identity_and_formula():
    composition = (("C", 0.025), ("O", 0.0125))
    expected = math.fsum(n * TRANSPORT_ELEMENTS[e]["A"] for e, n in composition) / (
        Avogadro * 1e-24
    )
    assert authoring._density is _density
    assert _density(composition) == expected


def test_density_rejects_unsupported_elements():
    with pytest.raises(ValueError, match="unsupported transport elements: Xe"):
        _density((("Xe", 0.01),))
