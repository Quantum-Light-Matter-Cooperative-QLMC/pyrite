"""Regression coverage for the review layer over Pixi's JSON diff."""

import pytest

from scripts.pixi_lock_diff import review_summary


def test_review_summary_preserves_platform_and_source_changes():
    diff = {
        "version": 1,
        "environment": {
            "runtime-nvidia": {
                "linux-64-cuda": [
                    {
                        "name": "cupy",
                        "before": {"pypi": "https://example.org/cupy.whl"},
                        "after": {"conda": "https://example.org/conda-forge/linux-64/cupy.conda"},
                    },
                ],
            },
            "svml": {
                "linux-64": [
                    {
                        "name": "numpy",
                        "before": {"conda": "https://example.org/conda-forge/linux-64/numpy.conda"},
                        "after": {
                            "conda": "https://repo.anaconda.com/pkgs/main/linux-64/numpy.conda"
                        },
                    },
                ],
            },
            "default": {"osx-arm64": []},
        },
    }
    result = review_summary(diff)
    assert "runtime-nvidia/linux-64-cuda" in result
    assert "svml/linux-64" in result
    assert "default/osx-arm64" not in result
    assert "`cupy`, `numpy`" in result
    assert "`PyPI` → `conda: https://example.org/conda-forge`" in result
    assert "`conda: https://repo.anaconda.com/pkgs/main`" in result


def test_review_summary_empty_and_unknown_schema():
    assert "No package changes reported." in review_summary({"version": 1, "environment": {}})
    with pytest.raises(ValueError, match="Unsupported Pixi JSON diff schema"):
        review_summary({"version": 2, "environment": {}})
