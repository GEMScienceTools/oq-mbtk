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
Functions shared by the tests.
"""
import os
import pickle
from unittest import mock
from matplotlib import pyplot

from openquake.smt.residuals.parsers.esm_url_flatfile_parser import (
    ESMFlatfileParserURL)


ESM_FLATFILE = os.path.join(
    os.path.dirname(__file__), "residuals", "data", "residual_tests_data.csv")


def build_database(folder, parser=ESMFlatfileParserURL, flatfiles=(ESM_FLATFILE,)):
    """
    Build the database of the given flatfiles (by default the ESM test data)
    within the given folder, and return it as loaded from the pickle file.
    """
    parser.autobuild("000", "test", folder, *flatfiles)
    with open(os.path.join(folder, "metadatafile.pkl"), "rb") as f:
        return pickle.load(f)


def get_axes(plot, *args, **kwargs):
    """
    Return the axes of the figure made by the given plotting function.
    """
    with mock.patch.object(pyplot, "close"):
        plot(*args, **kwargs)
    axs = pyplot.gcf().axes
    pyplot.close()
    return axs
