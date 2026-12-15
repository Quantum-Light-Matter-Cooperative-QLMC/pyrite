"""Assembly inspection shares path colors across image and probe spans."""

import matplotlib.pyplot as plt
import numpy as np

from pyrite.detectors import PlanarPose
from pyrite.geometry import Assembly, Box, Placement, SubstanceRef
from pyrite.plots import plot_assembly_section


def test_plot_distinguishes_overlap_from_material_and_vacuum():
    block = Box((2, 2, 2))
    mount = Assembly(
        tuple(
            Placement(
                key,
                block,
                PlanarPose((x, 0, 0)),
                substance=SubstanceRef("medium", "dummy"),
                role="transport",
            )
            for key, x in (("left", -0.5), ("right", 0.5))
        )
    )
    figure = plot_assembly_section(mount, PlanarPose((0, 0, 0)), size_mm=(5, 3), pixels=(5, 3))
    try:
        image, bar = figure.axes
        np.testing.assert_array_equal(image.images[0].get_array()[1], [-1, 0, -2, 1, -1])
        assert len(bar.patches) == 3
        assert bar.get_xlim() == (-2.5, 2.5)
        assert "/left" in image.get_legend().get_texts()[0].get_text()
        figure.canvas.draw()
        np.testing.assert_allclose(image.get_position().intervalx, bar.get_position().intervalx)
    finally:
        plt.close(figure)
