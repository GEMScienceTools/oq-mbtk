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
Tests of the functions used for the observed ground motions (unit conversion
and interpolation of the response spectra) and for the flatfile values.
"""
import unittest
import numpy as np
from scipy.constants import g

from openquake.smt import utils
from openquake.smt.utils import convert_accel_units, get_interpolated_period


class UtilsTestCase(unittest.TestCase):
    """
    Test case for the unit conversion, interpolation and the flatfile values.
    """
    def test_accel_units(self):
        """
        Test conversion between each pair of units for scalars and arrays.
        """
        units = {"g": g, "m/s/s": 1., "m/s^2": 1., "m/s**2": 1.,
                 "cm/s/s": 0.01, "cm/s^2": 0.01, "cm/s**2": 0.01}
        for acc in [np.nan, 0, -5.5, np.array([np.nan, 0, 100, g*6.5])]:
            for from_, from_factor in units.items():
                for to_, to_factor in units.items():
                    np.testing.assert_allclose(
                        convert_accel_units(acc, from_, to_),
                        acc * from_factor / to_factor, rtol=1e-12)
                np.testing.assert_array_equal(
                    convert_accel_units(acc, from_),
                    convert_accel_units(acc, from_, "cm/s/s"))
        for from_, to_ in [("a", "g"), ("g", "a")]:
            with self.assertRaises(ValueError):
                convert_accel_units(1., from_, to_)

    def test_interpolated_period(self):
        """
        Test the log-log interpolation, and the error outside of the periods.
        """
        periods, values = np.array([0.1, 1., 10.]), np.array([4., 1., 0.01])
        for period, expected in [(0.1, 4.), (10. ** -0.5, 2.), (1., 1.),
                                 (10. ** 0.5, 0.1), (10., 0.01)]:
            self.assertAlmostEqual(
                get_interpolated_period(period, periods, values), expected)
        for period in [0.05, 11.]:
            with self.assertRaisesRegex(ValueError, "not within"):
                get_interpolated_period(period, periods, values)

    def test_flatfile_values(self):
        """
        Test zero is a valid value, the error for invalid coordinates, and that
        the notes and the missing values are managed for the integers.
        """
        for func in [utils.longitude, utils.latitude, utils.strike, utils.rake]:
            self.assertEqual(func("0.0"), 0.0)
        for func, value in [(utils.longitude, "200.0"), (utils.latitude, "-91.0")]:
            with self.assertRaises(ValueError):
                func(value)
        for value, expected in [("4", 4), ("4.0", 4), ("4 (note)", 4), ("0", 0),
                                ("", None), ("-999", None), ("-999.0", None)]:
            self.assertEqual(utils.vint(value, "key"), expected)


if __name__ == "__main__":
    unittest.main()
