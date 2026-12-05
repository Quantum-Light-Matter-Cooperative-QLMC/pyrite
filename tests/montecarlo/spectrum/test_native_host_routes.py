"""The tilted transverse spot uses the selected relativistic beta kernel."""

import numpy as np

from pyrite.montecarlo.spectrum import coherent_transverse
from tests.helpers.native_parity import assert_same_bits
from tests.montecarlo.coherent.test_coherent_transverse_tilt import _record
from tests.montecarlo.transport.test_native_host_routes import _run_both


def test_transverse_spot(monkeypatch):
    record = _record(120.0, 43.0)
    record["bunch_front_gradient"] = [0.12, -0.2]
    native, reference = _run_both(
        monkeypatch,
        lambda: coherent_transverse.transverse_spot(record),
        [(coherent_transverse, "beta_from_keV_scalar")],
        ["kinematics_beta_from_kev_scalar"],
    )
    for name in ("face_covariance", "beam_xy_over_beta"):
        got, want = getattr(native, name), getattr(reference, name)
        assert got.dtype == want.dtype == np.float64
        assert_same_bits(got, want)
