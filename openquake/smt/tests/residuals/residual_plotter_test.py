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
import numpy as np
import matplotlib.pyplot as plt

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
from openquake.smt.tests.helpers import build_database, get_axes


PLOTS = [ResidualPlot, ResidualWithMagnitude, ResidualWithDepth,
         ResidualWithVs30, ResidualWithDistance]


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
        database = build_database(os.path.join(cls.tmp, "db"))
        # The last GMPE only provides the total sigma
        cls.gsims = ["AkkarEtAlRjb2014", "ChiouYoungs2014", "AmbraseysEtAl1996"]
        cls.imts = ["PGA", "SA(1.0)"]
        cls.residuals = res.Residuals(cls.gsims, cls.imts)
        cls.residuals.compute_residuals(database, component="Geometric")

    def test_histograms(self):
        """
        Check the bins have the given width, that each bar is centred on the bin of
        the residuals which it represents, and that all of the residuals are within
        the bins and the limits of the axis.
        """
        for gsim in self.gsims:
            for imt, width in zip(self.imts, [0.1, 0.5]):
                data = _get_residuals_density_distribution(
                    self.residuals, gsim, imt, bin_width=width)
                self.assertEqual(list(data), self.residuals.types[gsim][imt])
                axs = get_axes(ResidualPlot, self.residuals, gsim, imt, self.fname,
                               bin_width=width)
                for ax, (res_type, vals) in zip(axs, data.items()):
                    pts = self.residuals.residuals[gsim][imt][res_type]
                    self.assertEqual((vals["xlabel"], vals["ylabel"]),
                                     (f"Z ({imt})", "Probability Density"))
                    np.testing.assert_allclose(np.diff(vals["x"]), width)
                    self.assertAlmostEqual(vals["mean"], pts.mean())
                    self.assertAlmostEqual(vals["stddev"], pts.std())
                    self.assertEqual(len(ax.patches), len(vals["x"]))
                    for bar in ax.patches:
                        mid = bar.get_x() + bar.get_width() / 2
                        in_bin = (pts >= mid - width / 2) & (pts < mid + width / 2)
                        self.assertAlmostEqual(bar.get_height(), in_bin.mean() / width)
                    self.assertAlmostEqual(
                        sum(bar.get_height() for bar in ax.patches) * width, 1)
                    self.assertLessEqual(ax.get_xlim()[0], pts.min())
                    self.assertGreaterEqual(ax.get_xlim()[1], pts.max())

    def test_scatter_data(self):
        """
        Check the residuals, labels and means per bin for each variable. The
        means must be those of the points which are plotted (i.e. for the same
        variable, and with one inter-event residual per event). The bins must
        include all of the values, including if they are all the same or if their
        range is narrower than a bin.
        """
        for vals, exp in [([1, 2, 4.5], [1, 2, 3, 4.5]), ([1, 1.5], [1, 1.5]),
                          ([3, 3], [2.5, 3.5])]:
            np.testing.assert_allclose(get_bin_edges(vals, 1), exp)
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

    def test_panels(self):
        """
        Check each plot has a panel per type of residual which shows all of
        the residuals (some of the records do not have a value for SA(1.0)).
        """
        for gsim in self.gsims:
            values = self.residuals.residuals[gsim]["SA(1.0)"]
            self.assertEqual(len(values), 1 if gsim == "AmbraseysEtAl1996" else 3)
            for plot in PLOTS:
                axs = get_axes(plot, self.residuals, gsim, "SA(1.0)", self.fname)
                # Inter-event residuals are not plotted against these
                per_record = plot in (ResidualWithVs30, ResidualWithDistance)
                expected = [vals for res_type, vals in values.items()
                            if not (per_record and res_type == "Inter event")]
                self.assertEqual(len(axs), len(expected))
                if plot is not ResidualPlot:
                    for ax, vals in zip(axs, expected):
                        np.testing.assert_array_equal(ax.lines[0].get_ydata(), vals)

    def test_distance_axes(self):
        """
        Check the records with a distance of zero are shown using a log axis, and
        that those with a negative rx are within the limits of a linear axis (rx
        cannot be plotted using a log axis).
        """
        args = (self.residuals, self.gsims[0], "PGA", self.fname)
        plot = ResidualWithDistance(*args, plot_type="log", distance_type="rjb")
        data = plot.get_plot_data()["Total"]
        data["x"][0] = 0.0
        _, ax = plt.subplots()
        plot.draw(ax, data, "Total")
        xdata = ax.lines[0].get_xdata()
        plt.close()
        self.assertEqual(xdata[0], 0.1)
        np.testing.assert_array_equal(xdata[1:], data["x"][1:])

        plot = ResidualWithDistance(*args, distance_type="rx")
        data = plot.get_plot_data()["Total"]
        self.assertLess(data["x"].min(), 0)
        self.assertEqual(plot.get_axis_xlim(data, "Total"),
                         (data["x"].min(), data["x"].max()))
        for dist in ["rx", "rcdpp"]:
            with self.assertRaisesRegex(ValueError, "log axis"):
                ResidualWithDistance(*args, plot_type="log", distance_type=dist)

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
        for plot in PLOTS:
            self.assertEqual(plot(*args, figure_size=(5, 4)).figure_size, (5, 4))
            with self.assertRaises(TypeError):
                plot(*args, filetype="jpg")

    @classmethod
    def tearDownClass(cls):
        """
        Deletes the database and the plots.
        """
        shutil.rmtree(cls.tmp)
