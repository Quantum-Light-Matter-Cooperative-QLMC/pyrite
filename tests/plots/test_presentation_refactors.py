"""Behavior at the trace/slider and facet/grid ownership seams (#1531)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pyrite.campaign.config import default_settings
from pyrite.plots.mpl.interactive import browse_plotly
from pyrite.plots.mpl.sweeps import facet_metric
from pyrite.results import Settings
from tests.plots.test_faceting import _results
from tests.plots.test_interactive import _store


def test_browser_without_brem_keeps_tilt_masks_and_legend_groups():
    fig = browse_plotly(_store(), default_settings(), include_brem=False, collapse_azimuth=False)
    assert len(fig.data) == 8
    assert all(trace.legendgroup == trace.name for trace in fig.data)
    assert all(not trace.name.endswith(" brem") for trace in fig.data)
    assert [trace.visible for trace in fig.data] == [True] * 4 + [False] * 4
    assert list(fig.layout.sliders[0].steps[1].args[0]["visible"]) == [False] * 4 + [True] * 4


def test_facet_truncation_preserves_column_order_and_first_panel_legend(capsys):
    fig = facet_metric(_results(), Settings(), row="crystal", col="tilt_deg", max_facets=2)
    try:
        assert [ax.get_title() for ax in fig.axes] == [
            "crystal=hopg | tilt_deg=0.0",
            "crystal=hopg | tilt_deg=30.0",
        ]
        assert fig.axes[0].get_legend().get_title().get_text() == "E0_keV"
        assert fig.axes[1].get_legend() is None
        assert "truncating" in capsys.readouterr().out
    finally:
        plt.close(fig)
