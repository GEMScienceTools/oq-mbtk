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
contexts created from these.
"""
import copy
import os
import shutil
import tempfile
import unittest
import warnings
from datetime import datetime
from unittest import mock
import numpy as np

from openquake.hazardlib.geo import (
    geodetic, Line, Point, Polygon, SimpleFaultSurface)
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
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.original = ESMFlatfileParserURL.autobuild(
            "000", "ESM_test_subset", os.path.join(cls.tmp, "db"),
            os.path.join(BASE, "residual_tests_data.csv")).database

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def setUp(self):
        self.database = copy.deepcopy(self.original) # Modified by the tests

    def test_select_distance_of_zero(self):
        # Records above the rupture have an Rjb of zero
        self.database.records[0].distance.rjb = 0.0
        for rec in self.database.records[1:]:
            rec.distance.rjb = 50.0
        selected = SMRecordSelector(self.database).select_within_distance_range(
            "rjb", 0.0, 10.0)
        self.assertEqual([rec.id for rec in selected],
                         [self.database.records[0].id])

    def test_select_rx(self):
        # Negative on the footwall
        for rec, r_x in zip(self.database.records, [-5.0, 5.0, -15.0]):
            rec.distance.r_x = r_x
        for rec in self.database.records[3:]:
            rec.distance.r_x = None
        selected = SMRecordSelector(self.database).select_within_distance_range(
            "rx", -10.0, 10.0)
        self.assertEqual(selected, self.database.records[:2])

    def test_selections(self):
        """
        Check the records returned by each of the other selection methods, using
        four records with sites and events which are spaced by 1 degree.
        """
        self.database.records = self.database.records[:4]
        for i, rec in enumerate(self.database.records):
            rec.id, rec.event.id, rec.site.id = f"rec{i}", f"ev{i}", f"st{i}"
            for loc in (rec.event, rec.site):
                loc.longitude, loc.latitude = float(i), 0.0
            rec.event.depth = 10.0 * (i + 1)
            rec.event.magnitude.value = 4.0 + i
            rec.event.datetime = datetime(2000 + i, 1, 1)
            rec.event.mechanism.mechanism_type = "TF" if i == 0 else "SS"
            rec.site.vs30 = 200.0 * (i + 1)
            rec.site.backarc = i == 3
        region = Polygon([Point(*loc) for loc in [(.5, -1), (2.5, -1), (2.5, 1), (.5, 1)]])
        fault = SimpleFaultSurface.from_fault_data(
            Line([Point(-0.2, 0), Point(0.2, 0)]), 0, 30, 45, 2)

        selector = SMRecordSelector(self.database)
        for method, args, expected in [
            ("select_from_record_ids", [["rec0", "rec2", "other"]], [0, 2]),
            ("select_from_site_ids", [["st1", "other"]], [1]),
            ("select_from_event_id", ["ev3"], [3]),
            ("select_from_event_ids", [["ev0", "ev3", "other"]], [0, 3]),
            ("select_by_site_attribute", ["vs30", 400], [1]),
            ("exclude_site_attribute", ["vs30", 400], [0, 2, 3]),
            ("select_within_vs30_range", [400, 600], [1, 2]),
            ("select_stations_within_distance", [Point(0, 0), 150], [0, 1]),
            ("exclude_stations_within_distance", [Point(0, 0), 150], [2, 3]),
            ("select_stations_within_region", [region], [1, 2]),
            ("select_within_time", [datetime(2001, 1, 1), datetime(2002, 1, 1)], [1, 2]),
            ("select_within_depths", [20, 30], [1, 2]),
            ("select_within_magnitude", [5], [1, 2, 3]),
            ("select_mechanism_type", ["TF"], [0]),
            ("select_epicentre_within_distance_from_point", [Point(3, 0), 150], [2, 3]),
            ("select_epicentre_within_region", [region], [1, 2]),
            ("select_backarc_forearc", [False], [3]),
            ("select_event_within_fault_distance", [[fault], 50], [0]),
            ("select_within_interface_distances", [[fault], 50, 50, 20], [0]),
        ]:
            with self.subTest(method=method):
                selected = getattr(selector, method)(*args, as_db=True)
                self.assertEqual([rec.id for rec in selected], [f"rec{i}" for i in expected])
        self.assertIs(selector.select_from_record_id("rec1"), self.database.records[1])
        self.assertIsNone(selector.select_within_magnitude(8, as_db=True))

    def test_site_selection(self):
        # The lower vs30 of each site class is within the class
        for rec in self.database.records:
            rec.site.vs30 = 900.0
        self.database.records[0].site.vs30 = 360.0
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
        # Include a record above the rupture
        self.database.records[0].distance.rjb = 0.0
        for rec in self.database.records:
            rec.event.tectonic_region = "active_crustal"
        fname = os.path.join(self.tmp, "plot.png")
        for dist_type in vis.DISTANCES:
            vis.db_mag_dist_vs30(self.database, dist_type, fname)
            vis.db_mag_dist_vs30_by_trt(self.database, dist_type, fname)
            for classification in ["NEHRP", "EC8"]:
                vis.db_mag_dist_vs30_by_site(
                    self.database, dist_type, fname, classification)
        mags, dists, _ = vis.get_mags_dists_vs30s(self.database, "rjb")
        self.assertEqual(len(mags), len(self.database))
        self.assertEqual(dists[0], 0.1)

        # The events without a tectonic region are within the legend
        self.database.records[0].event.tectonic_region = None
        with mock.patch.object(vis.plt, "close"):
            vis.db_mag_dist_vs30_by_trt(self.database, "repi", fname)
        legend = vis.plt.gca().get_legend()
        vis.plt.close()
        self.assertEqual([text.get_text() for text in legend.get_texts()],
                         ["Unknown", "active_crustal"])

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

    def test_missing_distances(self):
        """
        Check the missing distances are computed from the finite rupture, and
        that the negative rx values are shown.
        """
        for rec in self.database.records:
            dist = rec.distance
            dist.rjb, dist.rrup, dist.r_x = None, None, None
        dist = self.database.records[0].distance
        dist.rjb, dist.rrup, dist.r_x = 12., 12., 12.
        contexts = self.database.get_contexts()
        for dist_type in ("rjb", "rrup", "rx"):
            _, dists, _ = vis.get_mags_dists_vs30s(self.database, dist_type)
            self.assertEqual(dists[0], 12)
            exp = np.concatenate([getattr(ctx["Ctx"], dist_type) for ctx in contexts])
            if dist_type != "rx":
                exp = np.maximum(exp, 0.1)
            np.testing.assert_allclose(np.sort(dists), np.sort(exp))
        rx = dists
        self.assertLess(rx.min(), 0)
        fname = os.path.join(self.tmp, "plot.png")
        with mock.patch.object(vis.plt, "close"):
            vis.db_mag_dist_vs30(self.database, "rx", fname)
        ax = vis.plt.gcf().axes[0]
        vis.plt.close()
        self.assertEqual(ax.get_xscale(), "linear")
        self.assertLess(ax.get_xlim()[0], rx.min())


if __name__ == "__main__":
    unittest.main()
