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
import warnings
from unittest import mock
import h5py
import numpy as np

from openquake.hazardlib.geo import geodetic
from openquake.smt import utils
import openquake.smt.residuals.gmpe_residuals as res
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

    def test_missing_site_params(self):
        # The defaults are used only for the records without a value
        records = self.database.records[:4]
        for rec, region, backarc in zip(
                records, [None, 4, None, 2], [None, True, False, None]):
            rec.site.region, rec.site.backarc = region, backarc
        del records[2].site.region # Column is optional in the GEM flatfile
        ctx = self.database.create_context("event")["Ctx"]
        self.database._update_sites_context(ctx, records)
        np.testing.assert_array_equal(ctx.region, [0, 4, 0, 2])
        np.testing.assert_array_equal(ctx.backarc, [False, True, False, False])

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

    def test_site_coordinates_and_slope(self):
        """
        Check the GMMs which need the site coordinates or the slope are given
        these, with the slope in m/m (it is in degrees in the database).
        """
        records = self.database.records
        for gmpe, pars in [("KothaEtAl2020regional", ["lon", "lat"]),
                           ("KothaEtAl2020Slope", ["slope"])]:
            residuals = res.Residuals([gmpe], ["PGA"])
            self.assertEqual(
                {"lon", "lat", "slope"} & residuals.gmpe_list[gmpe].REQUIRES_SITES_PARAMETERS,
                set(pars))
            residuals.compute_residuals(self.database)
            total = residuals.residuals[gmpe]["PGA"]["Total"]
            self.assertEqual(len(total), len(records))
            self.assertTrue(np.isfinite(total).all())
        for ctx in residuals.contexts:
            recs = [rec for rec in records if rec.event.id == ctx["EventID"]]
            np.testing.assert_allclose(ctx["Ctx"].lon, [rec.site.longitude for rec in recs])
            np.testing.assert_allclose(ctx["Ctx"].lat, [rec.site.latitude for rec in recs])
            np.testing.assert_allclose(
                np.degrees(np.arctan(ctx["Ctx"].slope)), [rec.site.slope for rec in recs])

    def test_missing_parameters(self):
        """
        Check an error is raised if a missing parameter gives nans, and that a
        warning is given if the GMM does not use the missing parameter.
        """
        self.database.records[0].site.slope = None
        residuals = res.Residuals(["KothaEtAl2020Slope"], ["PGA"])
        with self.assertRaisesRegex(ValueError, "missing parameters: slope"):
            residuals.compute_residuals(self.database)
        residuals = res.Residuals(["ESHM20SInterMidStressMidAtten"], ["PGA"])
        with self.assertWarnsRegex(UserWarning, "xvf"):
            residuals.compute_residuals(self.database)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res.Residuals(["AbrahamsonEtAl2014"], ["PGA"]).compute_residuals(self.database)

    def test_azimuth(self):
        """
        Check the azimuths are clockwise from the strike of the rupture, and not
        from north as in the database.
        """
        residuals = res.Residuals(["YuEtAl2013Ms"], ["PGA"])
        residuals.compute_residuals(self.database)
        for ctx in residuals.contexts:
            ctx = ctx["Ctx"]
            middle = self.database.get_rup(ctx).surface.get_middle_point()
            azimuth = geodetic.azimuth(middle.longitude, middle.latitude, ctx.lons, ctx.lats)
            diff = (ctx.azimuth + ctx.strike - azimuth + 180) % 360 - 180
            np.testing.assert_allclose(diff, 0, atol=0.1)

    def test_nodal_plane_index(self):
        """
        Check the nodal planes used for each index.
        """
        event = self.database.records[0].event
        planes = event.mechanism.nodal_planes
        planes.nodal_plane_1 = {"strike": 10., "dip": 20., "rake": 30.}
        event.mechanism.mechanism_type = "TF"
        get_plane = self.database._get_nodal_plane
        self.assertEqual(get_plane(event, 1), planes.nodal_plane_1)
        self.assertEqual(get_plane(event, 0), {"strike": 0., "dip": 35., "rake": 90.})
        with self.assertRaisesRegex(ValueError, "Nodal plane 2 is not available"):
            self.database.get_contexts(nodal_plane_index=2)
        with self.assertRaisesRegex(ValueError, "must be 0, 1 or 2"):
            self.database.get_contexts(nodal_plane_index=3)
        planes.nodal_plane_2 = {"strike": 40., "dip": 50., "rake": 60.}
        self.assertEqual(get_plane(event, 2), planes.nodal_plane_2)
        ctx = self.database.get_contexts(nodal_plane_index=0)[0]["Ctx"]
        self.assertEqual((ctx.strike, ctx.dip, ctx.rake), (0., 35., 90.))

    def test_rx_plot(self):
        """
        Check the missing rx are computed from the finite rupture, and that
        the negative values are shown.
        """
        self.database.records[0].distance.r_x = 12.
        _, rx, _ = vis.get_mags_dists_vs30s(self.database, "rx")
        self.assertEqual(rx[0], 12)
        ctx_rx = np.concatenate(
            [ctx["Ctx"].rx for ctx in self.database.get_contexts()])
        np.testing.assert_allclose(np.sort(rx), np.sort(ctx_rx))
        self.assertLess(rx.min(), 0)
        fname = os.path.join(self.tmp, "plot.png")
        with mock.patch.object(vis.plt, "close"):
            vis.db_mag_dist_vs30(self.database, "rx", fname)
        ax = vis.plt.gcf().axes[0]
        vis.plt.close()
        self.assertEqual(ax.get_xscale(), "linear")
        self.assertLess(ax.get_xlim()[0], rx.min())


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
