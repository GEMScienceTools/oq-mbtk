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
Tests of the selection and plotting of the records in a database, and of the
functions used to check the values within the flatfiles.
"""
import os
import shutil
import tempfile
import unittest
import h5py
import numpy as np

from openquake.smt import utils
from openquake.smt.residuals import sm_database_visualiser as vis
from openquake.smt.residuals.parsers.esm_url_flatfile_parser import (
    ESMFlatfileParserURL)
from openquake.smt.residuals.sm_database_selector import SMRecordSelector


BASE = os.path.join(os.path.dirname(__file__), "data")


class DatabaseTestCase(unittest.TestCase):
    """
    Test case for the selection and plotting of the records.
    """
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.database = ESMFlatfileParserURL.autobuild(
            "000", "ESM_test_subset", os.path.join(self.tmp, "db"),
            os.path.join(BASE, "residual_tests_data.csv")).database

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_select_distance_of_zero(self):
        # Records above the rupture have an Rjb of zero
        self.database.records[0].distance.rjb = 0.0
        for rec in self.database.records[1:]:
            rec.distance.rjb = 50.0
        selected = SMRecordSelector(self.database).select_within_distance_range(
            "rjb", 0.0, 10.0)
        self.assertEqual([rec.id for rec in selected],
                         [self.database.records[0].id])

    def test_scalar_from_components(self):
        # Without the horizontal values the X and Y components are combined
        with h5py.File(os.path.join(self.tmp, "rec.hdf5"), "w") as fle:
            fle["IMS/X/Scalar/PGA"] = np.array([4.0])
            fle["IMS/Y/Scalar/PGA"] = np.array([9.0])
            self.assertAlmostEqual(self.database.get_scalar(fle, "PGA"), 6.0)

    def test_site_selection(self):
        # The stated site class is used first and then the vs30
        for rec in self.database.records:
            rec.site.nehrp, rec.site.vs30 = None, None
        self.database.records[0].site.nehrp = "C"
        self.database.records[0].site.vs30 = 300.0
        self.database.records[1].site.vs30 = 300.0
        self.assertEqual(vis._site_selection(self.database, "C", "NEHRP"), [0])
        self.assertEqual(vis._site_selection(self.database, "D", "NEHRP"), [1])

    def test_plots(self):
        # Include a record above the rupture and one without a site class
        self.database.records[0].distance.rjb = 0.0
        site = self.database.records[1].site
        site.nehrp, site.ec8, site.vs30 = None, None, None
        for rec in self.database.records:
            rec.event.tectonic_region = "active_crustal"
        fname = os.path.join(self.tmp, "plot.png")
        for dist_type in vis.DISTANCES:
            vis.db_mag_dist_vs30(self.database, dist_type, fname)
            vis.db_mag_dist_vs30_by_trt(self.database, dist_type, fname)
            for classification in ["NEHRP", "EC8"]:
                vis.db_mag_dist_vs30_by_site(
                    self.database, dist_type, fname, classification)
        mags, dists, vs30s = vis.get_mags_dists_vs30s(self.database, "rjb")
        self.assertEqual(len(mags), len(self.database))
        self.assertEqual(dists[0], 0.1)
        self.assertTrue(np.isnan(vs30s[1]))


class FlatfileValuesTestCase(unittest.TestCase):
    """
    Test case for the checks of the values within the flatfiles.
    """
    def test_zero_values(self):
        # Zero is a valid value
        for func in [utils.longitude, utils.latitude, utils.strike, utils.rake]:
            self.assertEqual(func("0.0"), 0.0)

    def test_invalid_coordinates(self):
        for func, value in [(utils.longitude, "200.0"), (utils.latitude, "-91.0")]:
            with self.assertRaises(ValueError):
                func(value)


if __name__ == "__main__":
    unittest.main()
