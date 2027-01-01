# -*- coding: utf-8 -*-
# vim: tabstop=4 shiftwidth=4 softtabstop=4
#
# Copyright (C) 2014-2025 GEM Foundation and G. Weatherill
#
# OpenQuake is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# OpenQuake is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with OpenQuake. If not, see <http://www.gnu.org/licenses/>.
"""
Test suite for the `residual_plotter` module responsible for
plotting the plot data defined in `residual_plotter_utils`.
"""
import os
import shutil
import tempfile
import unittest
from unittest import mock
import numpy as np
import matplotlib.pyplot as plt

from openquake.smt.residuals.parsers.esm_url_flatfile_parser import ESMFlatfileParserURL
import openquake.smt.residuals.gmpe_residuals as res
from openquake.smt.utils import COLORS
from openquake.smt.residuals.sm_database_visualiser import DISTANCES
from openquake.smt.residuals.residual_plotter_utils import residuals_with_distance
from openquake.smt.residuals.residual_plotter import (ResidualPlot,
                                                      ResidualWithMagnitude,
                                                      ResidualWithDepth,
                                                      ResidualWithVs30,
                                                      ResidualWithDistance)


BASE = os.path.join(os.path.dirname(__file__), "data")


class ResidualsTestCase(unittest.TestCase):
    """
    Core test case for the residuals objects.
    """
    @classmethod
    def setUpClass(cls):
        """
        Setup constructs the database from the ESM test data.
        """
        cls.tmp = tempfile.mkdtemp()
        cls.fname = os.path.join(cls.tmp, "plot.png")
        database = ESMFlatfileParserURL.autobuild(
            "000", "ESM ALL", os.path.join(cls.tmp, "db"),
            os.path.join(BASE, "residual_tests_data.csv")).database
        # The last GMPE only provides the total sigma
        cls.gsims = ["AkkarEtAlRjb2014", "ChiouYoungs2014", "AmbraseysEtAl1996"]
        cls.residuals = res.Residuals(cls.gsims, ["PGA", "SA(1.0)"])
        cls.residuals.compute_residuals(database, component="Geometric")

    def test_panels(self):
        """
        Check each plot has a panel per type of residual which shows all of
        the residuals (some of the records do not have a value for SA(1.0)).
        """
        plots = [(ResidualPlot, {"bin_width": 0.1}), (ResidualWithMagnitude, {}),
                 (ResidualWithDepth, {}), (ResidualWithVs30, {})]
        plots += [(ResidualWithDistance, {"distance_type": dist}) for dist in DISTANCES]
        for gsim in self.gsims:
            values = self.residuals.residuals[gsim]["SA(1.0)"]
            self.assertEqual(len(values), 1 if gsim == "AmbraseysEtAl1996" else 3)
            for plot, kwargs in plots:
                with mock.patch.object(plt, "close"):
                    plot(self.residuals, gsim, "SA(1.0)", self.fname, **kwargs)
                axs = plt.gcf().axes
                plt.close()
                # Inter-event residuals are not plotted against these
                per_record = plot in (ResidualWithVs30, ResidualWithDistance)
                expected = [vals for res_type, vals in values.items()
                            if not (per_record and res_type == "Inter event")]
                self.assertEqual(len(axs), len(expected))
                if plot is not ResidualPlot:
                    for ax, vals in zip(axs, expected):
                        np.testing.assert_array_equal(ax.lines[0].get_ydata(), vals)

    def test_log_distance_of_zero(self):
        """
        Check records with a distance of zero are shown using a log axis.
        """
        data = residuals_with_distance(self.residuals, self.gsims[0], "PGA", "rjb")
        data["Total"]["x"][0] = 0.0
        plot = ResidualWithDistance(self.residuals, self.gsims[0], "PGA",
                                    self.fname, plot_type="log", distance_type="rjb")
        _, ax = plt.subplots()
        plot.draw(ax, data["Total"], "Total")
        xdata = ax.lines[0].get_xdata()
        plt.close()
        self.assertEqual(xdata[0], 0.1)
        np.testing.assert_array_equal(xdata[1:], data["Total"]["x"][1:])

    def test_negative_distances(self):
        """
        Check the records with a negative rx are within the x axis limits, and
        that rx cannot be plotted using a log axis.
        """
        plot = ResidualWithDistance(
            self.residuals, self.gsims[0], "PGA", self.fname, distance_type="rx")
        data = plot.get_plot_data()["Total"]
        self.assertLess(data["x"].min(), 0)
        self.assertEqual(plot.get_axis_xlim(data, "Total"),
                         (data["x"].min(), data["x"].max()))
        for dist in ["rx", "rcdpp"]:
            with self.assertRaisesRegex(ValueError, "log axis"):
                ResidualWithDistance(self.residuals, self.gsims[0], "PGA",
                                     self.fname, plot_type="log", distance_type=dist)

    def test_colors(self):
        """
        Check each GMPE has a different colour (for up to 38 GMPEs).
        """
        self.assertEqual(len(set(COLORS)), 38)

    def test_keyword_arguments(self):
        """
        Check the figure size is used and unknown arguments raise an error.
        """
        args = (self.residuals, self.gsims[0], "PGA", self.fname)
        for plot in [ResidualPlot, ResidualWithMagnitude, ResidualWithDepth,
                     ResidualWithVs30, ResidualWithDistance]:
            self.assertEqual(plot(*args, figure_size=(5, 4)).figure_size, (5, 4))
            with self.assertRaises(TypeError):
                plot(*args, filetype="jpg")

    @classmethod
    def tearDownClass(cls):
        """
        Deletes the database and the plots.
        """
        shutil.rmtree(cls.tmp)
