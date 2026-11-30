"""Band row cap is context-local and leaves the default unchanged."""

import pytest

from pyrite.montecarlo.spectrum._brem_band_batch import (
    band_batch_override,
    band_batch_rows,
    record_band_launch,
    record_band_preparation,
)


def test_default_and_nested_scope():
    assert band_batch_rows() == 65536
    with band_batch_override(32768) as outer:
        assert band_batch_rows() == 32768
        record_band_preparation(200, None)
        record_band_launch(None)
        with band_batch_override(131072) as inner:
            assert band_batch_rows() == 131072
            record_band_preparation(60000, object())
            record_band_launch(object())
        assert band_batch_rows() == 32768
        record_band_preparation(32768, object())
        record_band_preparation(17, object())
        record_band_launch(object())
    assert band_batch_rows() == 65536
    assert outer == {"preparations": 2, "rows": 32785, "max_rows": 32768, "launches": 1}
    assert inner == {"preparations": 1, "rows": 60000, "max_rows": 60000, "launches": 1}


@pytest.mark.parametrize("rows", [0, -1, True, 1.5])
def test_invalid_rows(rows):
    with pytest.raises(ValueError, match="positive integer"), band_batch_override(rows):
        pass
