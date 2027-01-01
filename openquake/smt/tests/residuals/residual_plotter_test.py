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
Test suite for the `residual_plotter_utils` module responsible for
calculating the data used for plotting, and for the `residual_plotter`
module responsible for plotting these.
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
from openquake.smt.residuals.residual_plotter_utils import (
                                                    _get_residuals_density_distribution,
                                                    get_bin_edges,
                                                    get_scatter_data)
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
        cls.imts = ["PGA", "SA(1.0)"]
        cls.residuals = res.Residuals(cls.gsims, cls.imts)
        cls.residuals.compute_residuals(database, component="Geometric")

    def test_histogram_data(self):
        """
        Check the bins have the given width and include all of the residuals,
        and that the area of the histogram is one.
        """
        for gsim in self.gsims:
            for imt in self.imts:
                for width in [0.1, 0.2]:
                    data = _get_residuals_density_distribution(
                        self.residuals, gsim, imt, bin_width=width)
                    self.assertEqual(list(data), self.residuals.types[gsim][imt])
                    for res_type, vals in data.items():
                        pts = self.residuals.residuals[gsim][imt][res_type]
                        self.assertEqual((vals["xlabel"], vals["ylabel"]),
                                         (f"Z ({imt})", "Probability Density"))
                        np.testing.assert_allclose(np.diff(vals["x"]), width)
                        self.assertLessEqual(vals["x"][0], pts.min())
                        self.assertGreaterEqual(vals["x"][-1] + width, pts.max())
                        self.assertAlmostEqual(vals["y"].sum() * width, 1)
                        self.assertAlmostEqual(vals["mean"], pts.mean())
                        self.assertAlmostEqual(vals["stddev"], pts.std())

    def test_scatter_data(self):
        """
        Check the residuals, labels and means per bin for each variable. The
        means must be those of the points which are plotted (i.e. for the same
        variable, and with one inter-event residual per event).
        """
        cases = [("magnitude", {}, "Magnitude (Mw)", 0.25),
                 ("depth", {}, "Hypocentral Depth (km)", 5),
                 ("vs30", {}, "Vs30 (m/s)", 100),
                 ("distance", {}, "rrup (km)", 10)] # Rrup is the default distance
        cases += [("distance", {"distance_type": dist}, f"{dist} (km)", 10)
                  for dist in DISTANCES]
        for gsim in self.gsims:
            for imt in self.imts:
                for var, kwargs, xlabel, width in cases:
                    data = get_scatter_data(self.residuals, gsim, imt, var, **kwargs)
                    # Inter-event residuals are not plotted against these
                    self.assertEqual(list(data), [
                        res_type for res_type in self.residuals.types[gsim][imt]
                        if not (var in ["vs30", "distance"] and res_type == "Inter event")])
                    for res_type, vals in data.items():
                        x, y = vals["x"], vals["y"]
                        self.assertEqual(len(x), len(y))
                        self.assertEqual(
                            (vals["xlabel"], vals["ylabel"]), (xlabel, f"Z ({imt})"))
                        np.testing.assert_array_equal(
                            y, self.residuals.residuals[gsim][imt][res_type])
                        edges = get_bin_edges(x, width)
                        means = []
                        for low, upp in zip(edges[:-1], edges[1:]):
                            in_bin = (x >= low) & (
                                x <= upp if upp == x.max() else x < upp)
                            means.append(y[in_bin].mean() if in_bin.any() else np.nan)
                        np.testing.assert_allclose(vals["mean_res"], means)
                        np.testing.assert_allclose(
                            vals["bin_midpoints"], (edges[:-1] + edges[1:]) / 2)

    def test_bin_edges(self):
        """
        Check the bins include all of the values, including if they are all the
        same or if their range is narrower than a bin.
        """
        for vals, exp in [([1, 2, 4.5], [1, 2, 3, 4.5]), ([1, 1.5], [1, 1.5]),
                          ([3, 3], [2.5, 3.5])]:
            np.testing.assert_allclose(get_bin_edges(vals, 1), exp)

    def test_panels(self):
        """
        Check each plot has a panel per type of residual which shows all of
        the residuals (some of the records do not have a value for SA(1.0)).
        """
        plots = [ResidualPlot, ResidualWithMagnitude, ResidualWithDepth,
                 ResidualWithVs30, ResidualWithDistance]
        for gsim in self.gsims:
            values = self.residuals.residuals[gsim]["SA(1.0)"]
            self.assertEqual(len(values), 1 if gsim == "AmbraseysEtAl1996" else 3)
            for plot in plots:
                with mock.patch.object(plt, "close"):
                    plot(self.residuals, gsim, "SA(1.0)", self.fname)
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
        data = get_scatter_data(
            self.residuals, self.gsims[0], "PGA", "distance", "rjb")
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
