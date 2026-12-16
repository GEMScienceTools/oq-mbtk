# -*- coding: utf-8 -*-
# vim: tabstop=4 shiftwidth=4 softtabstop=4
#
# Copyright (C) 2014-2026 GEM Foundation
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

import os
import tempfile
import unittest

import h3
import pandas as pd

from openquake.man.tools.h3_adaptive_grid import (
    H3AdaptiveGrid,
    _validate_ladder,
    assign_adaptive_h3_cells,
    build_h3_grid,
    summarize_cells,
)


class TestValidateLadder(unittest.TestCase):

    def test_empty_resolutions_raises(self):
        # An empty resolutions tuple is not a valid ladder
        with self.assertRaises(ValueError):
            _validate_ladder((), ())

    def test_threshold_length_mismatch_raises(self):
        # thresholds must have exactly one fewer entry than resolutions
        with self.assertRaises(ValueError):
            _validate_ladder((2, 3, 4), (5,))

    def test_non_increasing_resolutions_raises(self):
        # Resolutions must step from coarsest to finest, not the other way
        with self.assertRaises(ValueError):
            _validate_ladder((4, 3), (5,))

    def test_single_resolution_no_thresholds_ok(self):
        # One resolution and no thresholds is a valid single-level ladder
        _validate_ladder((2,), ())


class TestAssignAdaptiveH3Cells(unittest.TestCase):

    def test_missing_column_raises(self):
        # The named lat/lon columns must actually exist in the input frame
        df = pd.DataFrame({"lat": [0.0], "x": [0.0]})
        with self.assertRaises(ValueError):
            assign_adaptive_h3_cells(df, "lat", "lon", (2,), ())

    def test_non_finite_coord_raises(self):
        # NaN or infinite coordinates are rejected before H3 lookup
        df = pd.DataFrame({"lat": [0.0, float("nan")], "lon": [0.0, 0.0]})
        with self.assertRaises(ValueError):
            assign_adaptive_h3_cells(df, "lat", "lon", (2,), ())

    def test_dense_cluster_densifies_to_deepest(self):
        # Ten coincident points clear every threshold and land in the
        # smallest cell at resolution 4
        df = pd.DataFrame({"lat": [0.0] * 10, "lon": [0.0] * 10})
        out = assign_adaptive_h3_cells(
            df, "lat", "lon", (2, 3, 4), (5, 5))
        resolutions = out["h3_cell"].apply(h3.get_resolution)
        self.assertTrue((resolutions == 4).all())

    def test_isolated_point_stays_at_coarsest(self):
        # A point far from any cluster never meets a threshold and stays
        # at the coarsest resolution
        df = pd.DataFrame({"lat": [0.0] * 10 + [45.0],
                           "lon": [0.0] * 10 + [45.0]})
        out = assign_adaptive_h3_cells(
            df, "lat", "lon", (2, 3, 4), (5, 5))
        isolated = out.iloc[-1]["h3_cell"]
        self.assertEqual(h3.get_resolution(isolated), 2)


class TestSummarizeCells(unittest.TestCase):

    def test_requires_h3_cell_column(self):
        # summarize_cells only runs on a frame that already has h3_cell
        with self.assertRaises(ValueError):
            summarize_cells(pd.DataFrame({"lat": [0.0]}))

    def test_counts_and_columns(self):
        # Five points in the same cell produce one summary row with the
        # expected columns, count and resolution
        df = pd.DataFrame({"lat": [0.0] * 5, "lon": [0.0] * 5})
        points = assign_adaptive_h3_cells(df, "lat", "lon", (4,), ())
        cells = summarize_cells(points)
        self.assertEqual(
            list(cells.columns),
            ["cell_id", "cell_lat", "cell_lon", "resolution", "n_points"])
        self.assertEqual(len(cells), 1)
        self.assertEqual(int(cells.iloc[0]["n_points"]), 5)
        self.assertEqual(int(cells.iloc[0]["resolution"]), 4)

    def test_value_column_max_agg(self):
        # aggfunc='max' on a value column returns the largest value in
        # that cell
        df = pd.DataFrame({"lat": [0.0] * 3, "lon": [0.0] * 3,
                           "mag": [4.0, 6.5, 5.0]})
        points = assign_adaptive_h3_cells(df, "lat", "lon", (4,), ())
        cells = summarize_cells(points, value_col="mag", aggfunc="max")
        self.assertEqual(float(cells.iloc[0]["value"]), 6.5)


class TestBuildH3Grid(unittest.TestCase):

    def _mixed_df(self):
        return pd.DataFrame({"lat": [0.0] * 10 + [45.0],
                             "lon": [0.0] * 10 + [45.0],
                             "mag": list(range(10)) + [9.0]})

    def test_from_dataframe_returns_grid(self):
        # Building from a DataFrame returns an H3AdaptiveGrid whose cells
        # cover every input point and mix the coarsest and finest resolutions
        grid = build_h3_grid(
            self._mixed_df(), lat_col="lat", lon_col="lon",
            resolutions=(2, 3, 4), thresholds=(5, 5))
        self.assertIsInstance(grid, H3AdaptiveGrid)
        self.assertEqual(int(grid.cells["n_points"].sum()), 11)
        self.assertEqual(sorted(grid.cells["resolution"].unique()), [2, 4])

    def test_from_csv_matches_dataframe(self):
        # Reading the same data from a CSV path gives the same point total
        # and the expected max of the value column
        df = self._mixed_df()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "events.csv")
            df.to_csv(path, index=False)
            grid = build_h3_grid(
                path, lat_col="lat", lon_col="lon",
                resolutions=(2, 3, 4), thresholds=(5, 5),
                value_col="mag", agg="max")
        self.assertEqual(int(grid.cells["n_points"].sum()), 11)
        self.assertEqual(float(grid.cells["value"].max()), 9.0)
