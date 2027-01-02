#!/usr/bin/env python
# -*- coding: utf-8 -*-
# vim: tabstop=4 shiftwidth=4 softtabstop=4
#
# Copyright (C) 2014-2025 GEM Foundation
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
Tests for execution and expected values from ModifiableGMPEs
(including conditional GMPEs) specified in an SMT Comparison toml.
"""
import os
import pandas as pd
import shutil
import tempfile
import unittest

from openquake.smt.comparison import compare_gmpes as comp
from openquake.smt.comparison.utils_compare_gmpes import compute_matrix_gmpes


# Base path
BASE = os.path.join(os.path.dirname(__file__), "data")


class ModifyGroundMotionsTestCase(unittest.TestCase):
    """
    Test cases for use of ModifiableGMPEs in the SMT's
    Comparison module.
    """
    @classmethod 
    def setUpClass(self):
        self.output_directory = tempfile.mkdtemp()

    def check_toml(self, name):
        """
        Check the GMPEs specified within the given toml are executed
        correctly and that the expected values are returned.
        """
        input_file = os.path.join(BASE, "inputs", f"{name}_test.toml")
        exp_file = os.path.join(BASE, "expected", f"exp_{name}.csv")
        config = comp.Configurations(input_file)
        
        # Get matrices of predicted ground-motions per GMM
        obs_matrix = compute_matrix_gmpes(config, ['median'])['median']
        self.assertTrue(all(len(obs_matrix[imt]) == len(config.gmpes_list)
                            for imt in config.imt_list))
        obs_df = pd.DataFrame(
            {imt: obs_matrix[imt].flatten() for imt in config.imt_list})

        # Load the matrices of expected ground-motions per GMM         
        if not os.path.exists(exp_file):
            # Write if doesn't exist
            obs_df.to_csv(exp_file)
        exp_df = pd.read_csv(exp_file, index_col=0)

        # Now check matrix dfs
        pd.testing.assert_frame_equal(obs_df, exp_df, atol=1e-06)

        # Also, check the baseline ratio with mgmpe plotting works
        comp.plot_ratios(input_file, self.output_directory)

    def test_mgmpe_from_toml(self):
        """
        Check ModifiableGMPEs specified within an SMT Comparison toml.
        """
        self.check_toml("mgmpe")

        # The percentiles can't be computed without a sigma model
        config = comp.Configurations(os.path.join(BASE, "inputs", "mgmpe_test.toml"))
        with self.assertRaisesRegex(ValueError, "lacks a sigma model"):
            compute_matrix_gmpes(config)

    def test_cgmpe_from_toml(self):
        """
        Check conditional GMPEs specified within an SMT Comparison
        toml using ModifiableGMPE.
        """
        self.check_toml("cgmpe")

    @classmethod
    def tearDownClass(self):
        """
        Remove the test outputs.
        """
        shutil.rmtree(self.output_directory)
