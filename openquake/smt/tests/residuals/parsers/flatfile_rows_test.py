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
Tests of the parsing of the rows within the flatfiles (including those with
missing or invalid values, and the changes in the format of some flatfiles).
"""
import os
import shutil
import tempfile
import unittest
import warnings
import numpy as np
import pandas as pd

from openquake.smt.residuals.parsers.esm_flatfile_parser import ESMFlatfileParser
from openquake.smt.residuals.parsers.esm_url_flatfile_parser import (
    ESMFlatfileParserURL)
from openquake.smt.residuals.parsers.gem_flatfile_parser import GEMFlatfileParser
from openquake.smt.residuals.parsers.ngawest2_flatfile_parser import (
    NGAWest2FlatfileParser)
from openquake.smt.residuals.sm_database_selector import SMRecordSelector


BASE = os.path.join(os.path.dirname(__file__), "data")


class FlatfileRowsTestCase(unittest.TestCase):
    """
    Test case for the parsing of modified versions of the test flatfiles.
    """
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.num_dbs = 0

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _read(self, fname):
        return pd.read_csv(os.path.join(BASE, fname), dtype=str, keep_default_na=False)

    def _build(self, parser, *flatfiles, sep=","):
        """
        Write the flatfiles (as dataframes) and return the database.
        """
        self.num_dbs += 1
        paths = []
        for i, flatfile in enumerate(flatfiles):
            paths.append(os.path.join(self.tmp, f"{self.num_dbs}_{i}.csv"))
            flatfile.to_csv(paths[-1], index=False, sep=sep)
        out = os.path.join(self.tmp, f"db_{self.num_dbs}")
        return parser.autobuild("0", "test", out, *paths).database

    def _read_ngawest2(self):
        return (self._read("ngawest2_horz_test_file.csv"),
                self._read("ngawest2_vert_test_file.csv"))

    def test_invalid_rows(self):
        """
        Check the invalid rows are skipped with a warning, and that an error is
        raised if all of the rows are invalid.
        """
        for parser, fname, vs30_cols in [
            (GEMFlatfileParser, "gem_flatfile_test_file.csv", ["vs30_m_sec"]),
            (ESMFlatfileParserURL, "esm_url_test_file.csv", ["vs30_m_s", "vs30_m_s_wa"]),
            (ESMFlatfileParser, "esm18_test_file.csv", ["vs30_m_sec", "vs30_m_sec_WA"]),
        ]:
            flatfile = self._read(fname)
            expected = [rec.id for rec in self._build(parser, flatfile)]
            flatfile.loc[1, vs30_cols] = ""
            with self.assertWarnsRegex(UserWarning, f"1 of the {len(flatfile)} rows"):
                database = self._build(parser, flatfile)
            self.assertEqual(
                [rec.id for rec in database], expected[:1] + expected[2:])
            flatfile[vs30_cols] = ""
            with self.assertRaisesRegex(ValueError, "vs30 value"):
                self._build(parser, flatfile)

    def test_gem_invalid_values(self):
        """
        Check the rows without a magnitude or with an invalid backarc flag are
        skipped in the GEM flatfile, and that the reasons are given.
        """
        flatfile = self._read("gem_flatfile_test_file.csv")
        flatfile.loc[0, ["Mw", "Ms", "ML"]] = ""
        flatfile.loc[1, "st_backarc"] = ""
        flatfile.loc[2, "st_backarc"] = "1.0"
        flatfile.loc[3, "st_backarc"] = "2"
        flatfile.loc[4, "st_backarc"] = "0"
        with self.assertWarns(UserWarning) as warning:
            database = self._build(GEMFlatfileParser, flatfile)
        self.assertEqual([rec.site.backarc for rec in database], [True, False])
        for text in ["3 of the 5 rows", "Magnitude missing", "backarc"]:
            self.assertIn(text, str(warning.warning))

    def test_gem_vs30_measured(self):
        """
        Check the method used to measure Vs30 can be given after the flag.
        """
        flatfile = self._read("gem_flatfile_test_file.csv")
        flatfile["vs30_meas_type"] = [
            "measured", "measured (MASW)", "inferred", "", "inferred (not measured)"]
        database = self._build(GEMFlatfileParser, flatfile)
        self.assertEqual(
            [rec.site.vs30_measured for rec in database], [1, 1, 0, 0, 0])

    def test_esm_url_new_format(self):
        """
        Check the newer version of the ESM flatfile gives the same database.
        """
        flatfile = self._read("esm_url_test_file.csv")
        flatfile["hounsing"] = "Building"
        expected = self._build(ESMFlatfileParserURL, flatfile)
        flatfile = flatfile.rename(columns={"hounsing": "housing"})
        database = self._build(
            ESMFlatfileParserURL, flatfile.drop(columns="emec_mw_type"), sep=";")
        self.assertEqual(len(database), len(expected))
        for rec, exp in zip(database, expected):
            self.assertEqual(rec.id, exp.id)
            self.assertEqual(rec.event.magnitude.value, exp.event.magnitude.value)
            self.assertEqual(vars(rec.site), vars(exp.site))
            self.assertEqual(vars(rec.distance), vars(exp.distance))
        for component in ["Geometric", "rotD50"]:
            np.testing.assert_array_equal(
                database.get_observations("SA(1.0)", database.records, component),
                expected.get_observations("SA(1.0)", expected.records, component))

    def test_longest_usable_period(self):
        """
        Check the longest usable periods, and the selection using these.
        """
        horz, vert = self._read_ngawest2()
        horz["Lowest Usable Freq - Ave. Component (Hz)"] = "0.5"
        horz.loc[0, "Lowest Usable Freq - Ave. Component (Hz)"] = "-999"
        database = self._build(NGAWest2FlatfileParser, horz, vert)
        self.assertEqual([rec.average_lup for rec in database],
                         [None] + [2.0] * (len(database) - 1))

        for parser, fname, hp_cols in [
            (ESMFlatfileParserURL, "esm_url_test_file.csv", ["u_hp", "v_hp"]),
            (ESMFlatfileParser, "esm18_test_file.csv", ["U_hp", "V_hp"]),
        ]:
            flatfile = self._read(fname)
            flatfile[hp_cols] = ["0.1", "0.2"]
            flatfile.loc[0, hp_cols] = ["0.1", ""]
            flatfile.loc[1, hp_cols] = ""
            database = self._build(parser, flatfile)
            self.assertEqual([rec.average_lup for rec in database],
                             [10.0, None] + [5.0] * (len(database) - 2))
            selector = SMRecordSelector(database)
            self.assertEqual(len(selector.select_longest_usable_period(5.0)),
                             len(database) - 1)
            self.assertEqual(len(selector.select_longest_usable_period(6.0)), 1)

    def test_ngawest2_vs30_measured(self):
        """
        Check the Vs30 is only measured for class 0, including if the classes
        are read as text.
        """
        horz, vert = self._read_ngawest2()
        column = "Measured/Inferred Class"
        for classes, exp in [(["0", "1"], [1, 0]), (["0", "2a_4b"], [1, 0])]:
            horz[column] = [classes[i % 2] for i in range(len(horz))]
            database = self._build(NGAWest2FlatfileParser, horz, vert)
            by_station = {
                (rec.event.id, rec.site.code): rec.site.vs30_measured for rec in database}
            self.assertEqual(set(by_station.values()), {0, 1})
            for i, rec in enumerate(database):
                row = np.flatnonzero(
                    horz["ClstD (km)"].astype(float) == rec.distance.rrup)[0]
                self.assertEqual(rec.site.vs30_measured, exp[row % 2])

    def test_ngawest2_duplicates(self):
        """
        Check a valid record is kept if its duplicate has missing values.
        """
        horz, vert = self._read_ngawest2()
        expected = [rec.id for rec in self._build(NGAWest2FlatfileParser, horz, vert)]
        last_valid = horz.index[horz["PGA (g)"].astype(float) > 0][-1]
        duplicate = horz.loc[[last_valid]].copy()
        duplicate["PGA (g)"] = "-999"
        horz = pd.concat([horz, duplicate], ignore_index=True)
        vert = pd.concat([vert, vert.loc[[last_valid]]], ignore_index=True)
        database = self._build(NGAWest2FlatfileParser, horz, vert)
        self.assertEqual([rec.id for rec in database], expected)

        # Last one is used if both are valid
        horz.loc[len(horz) - 1, ["PGA (g)", "Vs30 (m/s) selected for analysis"]] = [
            "0.1", "432"]
        database = self._build(NGAWest2FlatfileParser, horz, vert)
        self.assertEqual(len(database), len(expected))
        self.assertIn(432, [rec.site.vs30 for rec in database])

    def test_ngawest2_event_names(self):
        """
        Check a duplicate is found if the event names are both integers and text
        (pandas reads large files in parts with a different type for each).
        """
        horz, vert = self._read_ngawest2()
        first = horz.index[horz["PGA (g)"].astype(float) > 0][0]
        idx = [first] * 5000
        horz, vert = horz.loc[idx].reset_index(drop=True), vert.loc[idx]
        horz["Earthquake Name"] = ["1234"] * 2500 + ["Name"] * 2499 + ["1234"]
        horz.loc[1:4998, "PGA (g)"] = "-999"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", pd.errors.DtypeWarning)
            database = self._build(NGAWest2FlatfileParser, horz, vert)
        self.assertEqual([rec.event.id for rec in database], ["Earthquake-1234"])
