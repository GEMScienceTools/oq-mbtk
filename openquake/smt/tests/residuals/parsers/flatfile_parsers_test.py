#!/usr/bin/env python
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
Tests of the flatfile parsers, and of the parsing of the rows with missing or
invalid values (including the changes in the format of some flatfiles).
"""
import contextlib
import io
import os
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd

from openquake.hazardlib.geo.mesh import Mesh
from openquake.smt.residuals import gmpe_residuals as res
from openquake.smt.residuals.parsers.esm_flatfile_parser import ESMFlatfileParser
from openquake.smt.residuals.parsers.esm_url_flatfile_parser import (
    ESMFlatfileParserURL)
from openquake.smt.residuals.parsers.gem_flatfile_parser import GEMFlatfileParser
from openquake.smt.residuals.parsers.ngawest2_flatfile_parser import (
    NGAWest2FlatfileParser, _get_event_time)
from openquake.smt.residuals.sm_database_selector import SMRecordSelector
from openquake.smt.tests.helpers import build_database


BASE = os.path.join(os.path.dirname(__file__), "data")

# Parser, flatfiles, and the GMMs and component used for a residual analysis
PARSERS = {
    "ESM18": (ESMFlatfileParser, ["esm18_test_file.csv"],
              ["AkkarEtAlRjb2014", "ZhaoEtAl2016Asc"], "Geometric"), # Z16 needs rvolc
    "ESM URL": (ESMFlatfileParserURL, ["esm_url_test_file.csv"],
                ["BooreEtAl2014", "ChiouYoungs2014"], "Geometric"),
    # ASK14 contains an aftershock term requiring is_aftershock and crjb in the
    # rupture context. K20's ESHM20 requires the region parameter which can be
    # added to the GEM flatfile with column named "k20_eshm20_region"
    "GEM": (GEMFlatfileParser, ["gem_flatfile_test_file.csv"],
            ["AbrahamsonEtAl2014", "KothaEtAl2020ESHM20"], "rotD50"),
    "NGAWest2": (NGAWest2FlatfileParser,
                 ["ngawest2_horz_test_file.csv", "ngawest2_vert_test_file.csv"],
                 ["ZhaoEtAl2006Asc", "CampbellBozorgnia2014"], "rotD50"),
}

# Record IDs for the target data sets
TARGET_IDS = {
    "ESM URL": ["EMSC_20110702_0000061_GE_IMMV_",
                "EMSC_20110728_0000038_GE_KARP_",
                "EMSC_20110801_0000064_GE_KTHA_",
                "EMSC_20110910_0000003_HI_CH01_",
                "EMSC_20110910_0000021_HI_KSS1_",
                "EMSC_20110915_0000035_HI_MYT1_",
                "EMSC_20111025_0000141_HI_NAX1_",
                "EMSC_20111105_0000125_HI_RDI1_",
                "EMSC_20111221_0000032_HI_RGE1_"],
    "GEM": ["EQ_EMSC_20161026_0000077_3A_MZ01_ESM",
            "EQ_HelenaMontana_01_USGS_CarrollCollege_NGAWest2",
            "EQ_32_MARN_0_NGASUB",
            "EQ_198000000000_TK_2001_Turkiye_SMD",
            "EQ_2017_12_31_071100_kiknet_OITH11_kiknet"],
    "NGAWest2": [
        f"Earthquake_{event}_NetworkCode_USGS_StationName_{station}"
        for event, station in [("HelenaMontana_01", "CarrollCollege"),
                               ("HelenaMontana_02", "HelenaFedBldg"),
                               ("HumboltBay", "FerndaleCityHall"),
                               ("ImperialValley_01", "ElCentroArray#9"),
                               ("NorthwestCalif_01", "FerndaleCityHall"),
                               ("ImperialValley_02", "ElCentroArray#9"),
                               ("NorthwestCalif_02", "FerndaleCityHall"),
                               ("NorthernCalif_01", "FerndaleCityHall"),
                               ("Borrego", "ElCentroArray#9"),
                               ("ImperialValley_03", "ElCentroArray#9")]],
}


class FlatfileParsersTestCase(unittest.TestCase):
    """
    Test case for the databases built from each of the test flatfiles.
    """
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.databases = {}
        for name, (parser, flatfiles, _, _) in PARSERS.items():
            cls.databases[name] = build_database(
                os.path.join(cls.tmp, name), parser,
                [os.path.join(BASE, flatfile) for flatfile in flatfiles])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_record_ids(self):
        flatfile = pd.read_csv(os.path.join(BASE, "esm18_test_file.csv"), dtype=str)
        columns = ["event_id", "network_code", "station_code", "location_code"]
        target_ids = {"ESM18": ["_".join(vals).replace("-", "_")
                                for vals in flatfile[columns].values], **TARGET_IDS}
        for name, database in self.databases.items():
            self.assertEqual([rec.id for rec in database], target_ids[name])

    def test_residuals(self):
        """
        Check an arbitrary residual analysis can be run using each database.
        """
        for name, (_, _, gmpes, component) in PARSERS.items():
            residuals = res.Residuals(gmpes, ["PGA", "SA(1.0)"])
            residuals.compute_residuals(self.databases[name], component=component)
            for gmpe in residuals.gmpe_list:
                for imt in residuals.imts:
                    total = residuals.residuals[gmpe][imt]["Total"]
                    self.assertTrue(len(total) > 0 and np.isfinite(total).all())

    def test_esm18_distances(self):
        """
        Only the epicentral distances are provided in the flatfile, so the
        others must be from the finite rupture (and not point source values).
        """
        database = self.databases["ESM18"]
        for rec in database:
            self.assertIsNotNone(rec.distance.repi)
            for dist in ["rjb", "rrup", "r_x", "ry0"]:
                self.assertIsNone(getattr(rec.distance, dist))
        for context in database.get_contexts():
            ctx = context["Ctx"]
            surface = database.get_rup(ctx).surface
            mesh = Mesh(ctx.lons, ctx.lats, ctx.depths)
            np.testing.assert_allclose(
                ctx.rjb, surface.get_joyner_boore_distance(mesh), atol=1e-3)
            np.testing.assert_allclose(
                ctx.rrup, surface.get_min_distance(mesh), atol=1e-3)

    def test_gem_aftershock(self):
        """
        Check the aftershock flag and the crjb are those of the single record
        labelled as an aftershock in the flatfile.
        """
        events = [rec.event for rec in self.databases["GEM"]]
        self.assertEqual([event.is_aftershock for event in events],
                         [False, True, False, False, False])
        self.assertAlmostEqual(events[1].crjb, 3.0)

    def test_ngawest2_event_time(self):
        # Times are given as integers so do not have leading zeros
        for hrmn, exp in [(1838, "18:38"), (312, "03:12"), (37, "00:37"),
                          (5, "00:05"), (0, "00:00"), (-999, "00:00")]:
            rec = pd.Series({"YEAR": 1989, "MODY": 118, "HRMN": hrmn})
            self.assertEqual(_get_event_time(rec), f"1989-01-18 {exp}:00")
        rec = pd.Series({"YEAR": -999, "MODY": -999, "HRMN": -999})
        self.assertIsNone(_get_event_time(rec))


class FlatfileRowsTestCase(unittest.TestCase):
    """
    Test case for the parsing of modified versions of the test flatfiles.
    """
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.num_dbs = 0

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _read(self, name):
        """
        Return a list of the test flatfiles of the given parser (as dataframes).
        """
        return [pd.read_csv(os.path.join(BASE, fname), dtype=str, keep_default_na=False)
                for fname in PARSERS[name][1]]

    def _build(self, name, *flatfiles, **kwargs):
        """
        Write the flatfiles (as dataframes) and return the database made from
        these by the given parser.
        """
        self.num_dbs += 1
        paths = []
        for i, flatfile in enumerate(flatfiles):
            paths.append(os.path.join(self.tmp, f"{self.num_dbs}_{i}.csv"))
            flatfile.to_csv(paths[-1], index=False, **kwargs)
        out = os.path.join(self.tmp, f"db_{self.num_dbs}")
        return build_database(out, PARSERS[name][0], paths)

    def test_invalid_rows(self):
        """
        Check the invalid rows are skipped with a warning, and that an error is
        raised if all of the rows are invalid.
        """
        for name, vs30_cols, pga_col in [
            ("GEM", ["vs30_m_sec"], "rotD50_pga"),
            ("ESM URL", ["vs30_m_s", "vs30_m_s_wa"], "u_pga"),
            ("ESM18", ["vs30_m_sec", "vs30_m_sec_WA"], "U_pga"),
        ]:
            original, = self._read(name)
            expected = [rec.id for rec in self._build(name, original)]
            for cols, value in [(vs30_cols, ""), (vs30_cols, "-999"), (pga_col, "n/a")]:
                flatfile = original.copy()
                flatfile.loc[1, cols] = value
                with self.assertWarnsRegex(UserWarning, f"1 of the {len(flatfile)} rows"):
                    database = self._build(name, flatfile)
                self.assertEqual(
                    [rec.id for rec in database], expected[:1] + expected[2:])
            flatfile[vs30_cols] = ""
            with self.assertRaisesRegex(ValueError, "vs30 value"):
                self._build(name, flatfile)

    def test_duplicates(self):
        """
        Check all of the parsers raise an error if a record is repeated (e.g. once
        for each fault segment in ESM), but not if the location codes differ.
        """
        for name in PARSERS:
            flatfiles = [pd.concat([flatfile] * 2) for flatfile in self._read(name)]
            with self.assertRaisesRegex(ValueError, "Duplicate record in flatfile"):
                self._build(name, *flatfiles)
        flatfile = self._read("ESM18")[0].iloc[[0, 0]]
        flatfile["location_code"] = ["00", "10"]
        self.assertEqual(len(self._build("ESM18", flatfile)), 2)

    def test_encodings(self):
        """
        Check the flatfiles can start with a byte-order mark, and that the IDs can
        have any character, including if the printed output is in an encoding which
        does not have it (e.g. a log file on Windows).
        """
        for name in PARSERS:
            flatfiles = self._read(name)
            database, expected = [self._build(name, *flatfiles, encoding=encoding)
                                  for encoding in ("utf-8-sig", "utf-8")]
            self.assertEqual([rec.id for rec in database], [rec.id for rec in expected])
        flatfile, = self._read("GEM")
        flatfile.loc[0, "event_id"] = "Mu\u015f"
        out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        with contextlib.redirect_stdout(out):
            database = self._build("GEM", flatfile)
        self.assertEqual(database.records[0].event.id, "Mu\u015f")

    def test_gem_invalid_values(self):
        """
        Check the rows without a magnitude or with an invalid backarc flag are
        skipped in the GEM flatfile, and that the reasons are given.
        """
        flatfile, = self._read("GEM")
        flatfile.loc[0, ["Mw", "Ms", "ML"]] = ["-999", "", ""]
        flatfile.loc[1, "st_backarc"] = ""
        flatfile.loc[2, "st_backarc"] = "1.0"
        flatfile.loc[3, "st_backarc"] = "2"
        flatfile.loc[4, "st_backarc"] = "0"
        with self.assertWarns(UserWarning) as warning:
            database = self._build("GEM", flatfile)
        self.assertEqual([rec.site.backarc for rec in database], [True, False])
        for text in ["3 of the 5 rows", "Magnitude missing", "backarc"]:
            self.assertIn(text, str(warning.warning))

    def test_gem_notes(self):
        """
        Check the notes which follow some of the values are not read.
        """
        flatfile, = self._read("GEM")
        expected = flatfile.copy()
        for column, value in [("es_length", "10.455"), ("es_width", "8.1"),
                              ("st_backarc", "1"), ("rotD50_pgv", "0.0009"),
                              ("rotD50_T1_000", "2.5"), ("k20_eshm20_region", "4")]:
            expected[column] = value
            flatfile[column] = f"{value} (note on the value)"
        expected["vs30_meas_type"] = ["measured", "measured", "inferred", "", "inferred"]
        flatfile["vs30_meas_type"] = [
            "measured", "measured (MASW)", "inferred", "", "inferred (not measured)"]
        db, exp_db = [self._build("GEM", f) for f in (flatfile, expected)]
        for rec, exp in zip(db, exp_db):
            self.assertEqual((rec.event.rupture.length, rec.event.rupture.width,
                              rec.site.backarc), (10.455, 8.1, True))
            self.assertEqual(vars(rec.site), vars(exp.site))
        self.assertEqual([rec.site.vs30_measured for rec in db], [1, 1, 0, 0, 0])
        for imt, value in [("PGV", 0.0009), ("SA(1.0)", 2.5)]:
            np.testing.assert_allclose(
                db.get_observations([imt], db.records, "rotD50")[imt], value)
        with self.assertRaisesRegex(ValueError, "CAVdp component is not available"):
            db.get_observations(["PGA"], db.records, "CAVdp")

    def test_gem_nodal_planes(self):
        """
        Check only the missing values of a nodal plane are based on the style of
        faulting, that the angles are converted to the ranges used in OQ, and that
        the notes which follow the values are not read.
        """
        flatfile, = self._read("GEM")
        flatfile["fm_type_code"] = "R"
        planes = [(("-999", "45", "80"), (0., 45., 80.)),
                  (("314", "14", ""), (314., 14., 90.)),
                  (("", "", ""), (0., 35., 90.)),
                  (("-30", "60", "270"), (330., 60., -90.)),
                  (("10 (note)", "45", "-180"), (10., 45., -180.))]
        flatfile[["es_strike", "es_dip", "es_rake"]] = [given for given, _ in planes]
        database = self._build("GEM", flatfile)
        for rec, (_, expected) in zip(database, planes):
            self.assertEqual(
                tuple(rec.event.mechanism.nodal_planes.nodal_plane_1.values()), expected)

    def test_gem_signed_values(self):
        """
        Check the negative depths, rx (on the footwall) and ry0 values are used, and
        that the values which are blank, nan or -999 (or 9999 for the elevation) are
        missing. The missing rx values are taken from the finite rupture.
        """
        flatfile, = self._read("GEM")
        flatfile["Rx_dist"] = ["-5.0", "0.0", "12.0", "", "nan"]
        flatfile.loc[0, ["ev_depth_km", "Ry0_dist"]] = ["-0.3", "-12.5"]
        flatfile.loc[1, ["st_elevation", "Ry0_dist", "rotD50_pga"]] = [
            "9999", "-999", "-999"]
        flatfile.loc[2, "st_elevation"] = "-2000"
        database = self._build("GEM", flatfile)
        rx_values = [-5.0, 0.0, 12.0, None, None]
        self.assertEqual([rec.distance.r_x for rec in database], rx_values)
        self.assertEqual(database.records[0].event.depth, -0.3)
        self.assertEqual(
            [rec.distance.ry0 for rec in database.records[:2]], [12.5, None])
        self.assertEqual(
            [rec.site.altitude for rec in database.records[1:3]], [None, -2000.])
        contexts = database.get_contexts(imts=["PGA"], component="rotD50")
        self.assertEqual(
            [len(ctx["Retained"]["PGA"]) for ctx in contexts], [1, 0, 1, 1, 1])
        for context, r_x in zip(contexts, rx_values): # One record each
            ctx = context["Ctx"]
            if r_x is None:
                r_x = database.get_rup(ctx).surface.get_rx_distance(
                    Mesh(ctx.lons, ctx.lats, ctx.depths))
            np.testing.assert_allclose(ctx.rx, r_x, atol=1e-3)
        selected = SMRecordSelector(database).select_within_distance_range(
            "rx", furthest=10.0)
        self.assertEqual(selected, database.records[:2])

    def test_esm_url_new_format(self):
        """
        Check the newer version of the ESM flatfile gives the same database, and
        that the codes are not modified when reading either of them.
        """
        flatfile, = self._read("ESM URL")
        flatfile["hounsing"] = "Building"
        flatfile.loc[0, ["network_code", "location_code"]] = ["NA", "00"]
        expected = self._build("ESM URL", flatfile)
        flatfile = flatfile.rename(columns={"hounsing": "housing"})
        database = self._build(
            "ESM URL", flatfile.drop(columns="emec_mw_type"), sep=";")
        self.assertEqual(len(database), len(expected))
        self.assertEqual(database.records[0].id, "EMSC_20110702_0000061_NA_IMMV_00")
        self.assertEqual(database.records[0].site.network_code, "NA")
        for rec, exp in zip(database, expected):
            self.assertEqual(rec.id, exp.id)
            self.assertEqual(rec.event.magnitude.value, exp.event.magnitude.value)
            self.assertEqual(vars(rec.site), vars(exp.site))
            self.assertEqual(vars(rec.distance), vars(exp.distance))
        for component in ["Geometric", "rotD50"]:
            np.testing.assert_array_equal(
                *[db.get_observations(["SA(1.0)"], db.records, component)["SA(1.0)"]
                  for db in (database, expected)])

    def test_longest_usable_periods(self):
        """
        Check the longest usable periods (inf if not available), and the selection
        using these. The one of the horizontals is used for the vertical component
        if it is missing.
        """
        ngawest2_cols = [f"Lowest Usable Freq - {comp} (Hz)" for comp in ("Ave. Component", "V")]
        hp_values = [["0.1", ""], ["", ""], ["0.1", "0.2"]]
        for name, horz_cols, values, vert_col, missing in [
            ("ESM URL", ["u_hp", "v_hp"], hp_values, "w_hp", ""),
            ("ESM18", ["U_hp", "V_hp"], hp_values, "W_hp", ""),
            ("GEM", ["longest_usable_period"], [["10"], [""], ["5"]], "W_hp", ""),
            ("NGAWest2", ngawest2_cols[:1], [["0.1"], ["-999"], ["0.2"]],
             ngawest2_cols[1], "-999"),
        ]:
            flatfiles = self._read(name)
            horz, vert = flatfiles[0], flatfiles[-1] # Only differ for NGA-West2
            horz[horz_cols], vert[vert_col] = values[2], "0.5"
            horz.loc[0, horz_cols], horz.loc[1, horz_cols] = values[:2]
            vert.loc[[0, 1], vert_col] = missing
            database = self._build(name, *flatfiles)
            for comp, others in [("Geometric", 5.0), ("W", 2.0)]:
                self.assertEqual([rec.get_longest_period(comp) for rec in database],
                                 [10.0, np.inf] + [others] * (len(database) - 2))
            selector = SMRecordSelector(database)
            for period, num in [(5.0, len(database) - 1), (6.0, 1)]:
                self.assertEqual(len(selector.select_longest_usable_period(period)), num)

    def test_ngawest2_vs30_measured(self):
        """
        Check the Vs30 is only measured for class 0, including if the classes
        are read as text, and that rrup is the closest distance to the rupture.
        """
        horz, vert = self._read("NGAWest2")
        column = "Measured/Inferred Class"
        for inferred in ["1", "2a_4b"]:
            horz[column] = inferred
            horz.loc[::2, column] = "0"
            expected = dict(zip(horz["ClstD (km)"].astype(float), horz[column] == "0"))
            database = self._build("NGAWest2", horz, vert)
            measured = [rec.site.vs30_measured for rec in database]
            self.assertEqual(measured, [expected[rec.distance.rrup] for rec in database])
            self.assertEqual(set(measured), {0, 1})

    def test_ngawest2_missing_values(self):
        """
        Check the missing intensity measures (-999) are not used, and that a
        record with a rake above 180 degrees is used.
        """
        horz, vert = self._read("NGAWest2")
        num_records = len(self._build("NGAWest2", horz, vert))
        horz["Rake Angle (deg)"] = "355"
        horz.loc[horz.index[horz["PGA (g)"].astype(float) > 0][0],
                 ["PGV (cm/sec)", "T1.000S"]] = "-999"
        database = self._build("NGAWest2", horz, vert)
        self.assertEqual(
            [rec.event.mechanism.nodal_planes.nodal_plane_1["rake"] for rec in database],
            [-5.0] * num_records)
        values = database.get_observations(
            ["PGA", "PGV", "SA(1.0)"], database.records, "rotD50")
        for imt, num_missing in [("PGA", 0), ("PGV", 1), ("SA(1.0)", 1)]:
            self.assertEqual(np.isnan(values[imt]).sum(), num_missing)
            self.assertEqual(np.isnan(values[imt][0]), num_missing == 1)

    def test_ngawest2_duplicates(self):
        """
        Check a record is used if its duplicate has missing values, and that the
        number of removed records is given.
        """
        horz, vert = self._read("NGAWest2")
        expected = [rec.id for rec in self._build("NGAWest2", horz, vert)]
        last_valid = horz.index[horz["PGA (g)"].astype(float) > 0][-1]
        duplicate = horz.loc[[last_valid]].copy()
        duplicate["PGA (g)"] = "-999"
        horz = pd.concat([horz, duplicate], ignore_index=True)
        vert = pd.concat([vert, vert.loc[[last_valid]]], ignore_index=True)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            database = self._build("NGAWest2", horz, vert)
        self.assertEqual([rec.id for rec in database], expected)
        self.assertRegex(out.getvalue(), "^1 records removed")

    def test_ngawest2_codes(self):
        """
        Check the events (and stations) with several names (or owners) have one ID,
        which is the most common one, unless their number is missing.
        """
        horz, vert = self._read("NGAWest2")
        horz = horz.loc[[0] * 8].reset_index(drop=True)
        horz["EQID"] = ["1", "1", "1", "2", "2", "-999", "-999", "-999"]
        horz["Earthquake Name"] = ["A, B", "A-B", "A B", "C", "C", "D", "D", "E"]
        horz["Station Sequence Number"] = ["1", "2", "-999", "1", "-999", "1", "3", "-999"]
        horz["Station Name"] = ["S1", "S2", "S4", "S1", "S5", "S1", "S3", "S6"]
        horz["Owner"] = ["-999", "-999", "CI", "USGS", "-999", "-999", "NP", "CI"]
        database = self._build("NGAWest2", horz, vert.loc[[0] * 8].reset_index(drop=True))
        self.assertEqual(
            [rec.event.id for rec in database],
            [f"Earthquake-{name}" for name in ["AB", "AB", "AB", "C", "C", "D", "D", "E"]])
        self.assertEqual(
            [(rec.site.network_code, rec.site.code) for rec in database],
            [(f"NetworkCode-{owner}", f"StationName-{station}") for owner, station in [
                ("USGS", "S1"), ("NoNetworkCode", "S2"), ("CI", "S4"), ("USGS", "S1"),
                ("NoNetworkCode", "S5"), ("USGS", "S1"), ("NP", "S3"), ("CI", "S6")]])
