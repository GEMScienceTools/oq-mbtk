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
calculating the data used for plotting (see `residual_plotter`).
"""
import os
import shutil
import tempfile
import unittest
import numpy as np

from openquake.smt.residuals.parsers.esm_url_flatfile_parser import ESMFlatfileParserURL
import openquake.smt.residuals.gmpe_residuals as res
from openquake.smt.residuals.sm_database_visualiser import DISTANCES
from openquake.smt.residuals.residual_plotter_utils import (
                                                    _get_residuals_density_distribution,
                                                    residuals_with_depth,
                                                    residuals_with_magnitude,
                                                    residuals_with_vs30,
                                                    residuals_with_distance,
                                                    get_binning_params)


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
        database = ESMFlatfileParserURL.autobuild(
            "000", "ESM ALL", os.path.join(cls.tmp, "db"),
            os.path.join(BASE, "residual_tests_data.csv")).database
        cls.gsims = ["AkkarEtAlRjb2014",  "ChiouYoungs2014"]
        cls.imts = ["PGA", "SA(1.0)"]
        cls.residuals = res.Residuals(cls.gsims, cls.imts)
        cls.residuals.compute_residuals(database, component="Geometric")

    def _plot_data_check(self, plot_data, res_types, expected_xlabel, expected_ylabel):
        self.assertEqual(list(plot_data), res_types)
        for res_data in plot_data.values():
            self.assertEqual(len(res_data['x']), len(res_data['y']))
            self.assertEqual(res_data['xlabel'], expected_xlabel)
            self.assertEqual(res_data['ylabel'], expected_ylabel)

    def _hist_data_check(self, gsim, imt, plot_data, bin_width):
        """
        Check the bins have the given width and include all of the residuals,
        and that the area of the histogram is one.
        """
        for res_type, res_data in plot_data.items():
            pts = self.residuals.residuals[gsim][imt][res_type]
            np.testing.assert_allclose(np.diff(res_data['x']), bin_width)
            self.assertLessEqual(res_data['x'][0], pts.min())
            self.assertGreaterEqual(res_data['x'][-1] + bin_width, pts.max())
            self.assertAlmostEqual(res_data['y'].sum() * bin_width, 1)
            self.assertAlmostEqual(res_data['mean'], pts.mean())
            self.assertAlmostEqual(res_data['stddev'], pts.std())

    def _scatter_data_check(self, gsim, imt, plot_data):
        for res_type, res_data in plot_data.items():
            np.testing.assert_array_equal(
                res_data['y'], self.residuals.residuals[gsim][imt][res_type])

    def _binned_means_check(self, plot_data, var="distance"):
        """
        Check that the binned means are those of the points which are plotted
        (i.e. for the same variable, and one inter-event residual per event).
        """
        for res_data in plot_data.values():
            x, y = res_data['x'], np.asarray(res_data['y'])
            bounds, midpoints = get_binning_params(var, x)
            expected = []
            for idx, (lower, upper) in bounds.items():
                in_bin = (x >= lower) & (
                    x <= upper if idx == max(bounds) else x < upper)
                expected.append(y[in_bin].mean() if in_bin.any() else np.nan)
            np.testing.assert_allclose(
                res_data['bin_midpoints'], list(midpoints.values()))
            np.testing.assert_allclose(res_data['mean_res'], expected)

    def test_residual_density_distribution(self):
        """
        Tests the histograms of the residuals for different bin widths.
        """
        for gsim in self.gsims:
            for imt in self.imts:
                for bin_width in [0.1, 0.2]:
                    data = _get_residuals_density_distribution(
                        self.residuals, gsim, imt, bin_width=bin_width)
                    self._plot_data_check(data, self.residuals.types[gsim][imt],
                                          "Z (%s)" % imt, "Probability Density")
                    self._hist_data_check(gsim, imt, data, bin_width)

    def test_residuals_vs_mag_depth_vs30(self):
        """
        Tests the residuals vs (magnitude, depth, vs30) plot data,
        including the values of the binned means.
        """
        values = [
                  (residuals_with_depth, "Hypocentral Depth (km)", "depth"),
                  (residuals_with_magnitude, "Magnitude (Mw)", "magnitude"),
                  (residuals_with_vs30, "Vs30 (m/s)", "vs30")
                  ]

        for gsim in self.gsims:
            for imt in self.imts:
                for func, expected_xlabel, var in values:

                    # Inter-event residuals are not plotted against vs30
                    res_types = [res_type for res_type in self.residuals.types[gsim][imt]
                                 if not (var == "vs30" and res_type == "Inter event")]
                    data1 = func(self.residuals, gsim, imt)
                    self._plot_data_check(
                        data1, res_types, expected_xlabel, "Z (%s)" % imt)

                    # Assert scatter data is ok
                    self._scatter_data_check(gsim, imt, data1)

                    # Assert binned means are ok
                    self._binned_means_check(data1, var)

    def test_residuals_vs_distance(self):
        """
        Tests the residuals vs distances plot data, and that
        the residuals are binned with respect to the distance
        type which is plotted.
        """
        res_types = ["Total", "Intra event"]
        for gsim in self.gsims:
            for imt in self.imts:
                for dist in DISTANCES.keys():
                    data1 = residuals_with_distance(self.residuals, gsim, imt, dist)
                    self._plot_data_check(
                        data1, res_types, "%s (km)" % dist, "Z (%s)" % imt)

                    # Assert scatter data is ok
                    self._scatter_data_check(gsim, imt, data1)

                    # Assert binned means are ok
                    self._binned_means_check(data1)

                # Rrup is used if no distance type is given
                default = residuals_with_distance(self.residuals, gsim, imt)
                self._plot_data_check(
                    default, res_types, "rrup (km)", "Z (%s)" % imt)

    @classmethod
    def tearDownClass(cls):
        """
        Deletes the database.
        """
        shutil.rmtree(cls.tmp)
