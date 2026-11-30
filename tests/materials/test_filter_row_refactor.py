"""Filter row parsing preserves accumulated diagnostics and normalized geometry."""

from types import MappingProxyType

from pyrite.materials._beam_detector_parse import _parse_filter_rows
from pyrite.materials._catalog_decode import _Errors


def test_filter_rows_accumulate_errors_and_keep_valid_later_rows():
    errors = _Errors()
    valid = {
        "material": "silicon",
        "thickness_mm": 0.1,
        "distance_mm": 50.0,
        "size_mm": [20.0, 10.0],
        "offset_mm": [-1.0, 2.0],
    }
    rows = _parse_filter_rows(
        [
            {
                **valid,
                "material": "",
                "name": " ",
                "thickness_mm": -1.0,
                "distance_mm": 0.0,
                "size_mm": [1.0, -1.0],
                "polar_deg": 181.0,
                "offset_mm": [1.0],
                "unknown": True,
            },
            valid,
        ],
        "filters",
        errors,
    )

    assert [item.split(":", 1)[0] for item in errors.items] == [
        f"filters[0].{field}"
        for field in (
            "unknown",
            "material",
            "name",
            "thickness_mm",
            "distance_mm",
            "size_mm",
            "polar_deg",
            "offset_mm",
        )
    ]
    assert rows is not None and len(rows) == 2
    assert isinstance(rows[1], MappingProxyType)
    assert rows[1] == {
        **valid,
        "size_mm": (20.0, 10.0),
        "offset_mm": (-1.0, 2.0),
        "polar_deg": 90.0,
        "azimuth_deg": 0.0,
        "roll_deg": 0.0,
    }
