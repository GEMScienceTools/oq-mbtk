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
Utilities used throughout the SMT (both Comparison and Residuals Module)
"""
import os
import re
import numpy as np
from scipy.constants import g
from shapely.geometry import MultiPolygon

from openquake.hazardlib.geo import PlanarSurface, Point
from openquake.hazardlib.source.rupture import BaseRupture
from openquake.hazardlib.gsim import get_available_gsims
from openquake.hazardlib.gsim.gmpe_table import GMPETable
from openquake.hazardlib.gsim.base import GMPE
from openquake.hazardlib import valid
from openquake.commonlib.readinput import read_geometries
from openquake.hazardlib.geo.utils import PolygonPatch
from openquake.qa_tests_data import global_risk


# Path to geoboundaries in engine
GEOPACKAGE = os.path.join(os.path.dirname(global_risk.__file__), 'geoBoundariesCGAZ_ADM0.gpkg')

# Get a list of the available GSIMs
AVAILABLE_GSIMS = get_available_gsims()

# Regular expression to get a GMPETable from string:
_GMPETABLE_REGEX = re.compile(r'^GMPETable\(([^)]+?)\)$')

# GEM Global Flatfile Mappings
CMS2_TO_G = 1/980.665
CMS_TO_GSEC = 1/980.665
GEM_FF_MAPPINGS = {
    # Dist types: dist cols
    "repi": "epi_dist",
    "rjb": "JB_dist",
    "rrup": "rup_dist",
    "rhypo": "rhypo_dist",
    # IMT strings: {col, units in flatfile, conversion to OQ gsim units --> found in oq-engine.openquake.hazardlib.imt}
    "CAV": {"col": "rotD50_CAV", "unit": "cm/s", "conv_factor": CMS_TO_GSEC},
    "IA": {"col": "rotD50_ia", "unit": "m/s", "conv_factor": 1},
    "PGD": {"col": "rotD50_pgd", "unit": "cm", "conv_factor": 1},
    "PGV": {"col": "rotD50_pgv", "unit": "cm/s", "conv_factor": 1},
    "PGA": {"col": "rotD50_pga", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.01)": {"col": "rotD50_T0_010", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.025)": {"col": "rotD50_T0_025", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.04)": {"col": "rotD50_T0_040", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.05)": {"col": "rotD50_T0_050", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.07)": {"col": "rotD50_T0_070", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.1)": {"col": "rotD50_T0_100", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.15)": {"col": "rotD50_T0_150", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.2)": {"col": "rotD50_T0_200", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.25)": {"col": "rotD50_T0_250", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.3)": {"col": "rotD50_T0_300", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.35)": {"col": "rotD50_T0_350", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.4)": {"col": "rotD50_T0_400", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.45)": {"col": "rotD50_T0_450", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.5)": {"col": "rotD50_T0_500", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.6)": {"col": "rotD50_T0_600", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.7)": {"col": "rotD50_T0_700", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.75)": {"col": "rotD50_T0_750", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.8)": {"col": "rotD50_T0_800", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(0.9)": {"col": "rotD50_T0_900", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(1.0)": {"col": "rotD50_T1_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(1.2)": {"col": "rotD50_T1_200", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(1.4)": {"col": "rotD50_T1_400", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(1.6)": {"col": "rotD50_T1_600", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(1.8)": {"col": "rotD50_T1_800", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(2.0)": {"col": "rotD50_T2_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(2.5)": {"col": "rotD50_T2_500", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(3.0)": {"col": "rotD50_T3_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(3.5)": {"col": "rotD50_T3_500", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(4.0)": {"col": "rotD50_T4_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(4.5)": {"col": "rotD50_T4_500", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(5.0)": {"col": "rotD50_T5_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(6.0)": {"col": "rotD50_T6_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(7.0)": {"col": "rotD50_T7_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(8.0)": {"col": "rotD50_T8_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(9.0)": {"col": "rotD50_T9_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G},
    "SA(10.0)": {"col": "rotD50_T10_000", "unit": "cm/s^2", "conv_factor": CMS2_TO_G}
    }


COLORS = [
        '#0000FF',  # blue
        '#008000',  # green
        '#FF0000',  # red
        '#00FFFF',  # cyan
        '#FF00FF',  # magenta
        '#FFFF00',  # yellow
        '#DAA520',  # goldenrod
        '#708090',  # slategray
        '#A0522D',  # sienna
        '#4B0082',  # indigo
        '#32CD32',  # lime green
        '#FF8C00',  # dark orange
        '#9400D3',  # dark violet
        '#20B2AA',  # light sea green
        '#F0E68C',  # khaki
        '#FF69B4',  # hot pink
        '#BA55D3',  # medium orchid
        '#7CFC00',  # lawn green
        '#CD853F',  # peru
        '#9ACD32',  # yellow green
        '#3CB371',  # medium sea green
        '#4B7082',  # dark grey
        '#808000',  # olive
        '#1E90FF',  # dodger blue
        '#FFB6C1',  # light pink
        '#4682B4',  # steel blue
        '#8FBC8F',  # dark sea green
        '#B22222',  # firebrick
        '#00CED1',  # dark turquoise
        '#FFD700',  # gold
        '#6A5ACD',  # slate blue
        '#D2691E',  # chocolate
        '#00BFFF',  # deep sky blue
        '#FF6347',  # tomato
        '#40E0D0',  # turquoise
        '#C71585',  # medium violet red
        '#E9967A',  # dark salmon
        '#A9A9A9',  # dark gray
        ]


MARKERS = [
        'o', 's', '^', 'v', '<', '>', 'D', 'd', 'p', 'h',
        'H', '8', 'P', 'X', '*',
        '+', 'x', '1', '2', '3', '4', '|', '_', '.',
        (7, 0, 0),    # heptagon
        (9, 0, 0),    # nonagon
        (10, 0, 0),   # decagon
        (5, 1, 0),    # 5-point star (open-arm)
        (6, 1, 0),    # 6-point star
        (7, 1, 0),    # 7-point star
        (8, 1, 0),    # 8-point star
        (4, 2, 0),    # 4-arm asterisk
        (5, 2, 0),    # 5-arm asterisk
        (6, 2, 0),    # 6-arm asterisk
        (7, 2, 0),    # 7-arm asterisk
        (4, 0, 45),   # square rotated 45 deg
        (5, 0, 36),   # pentagon rotated 36 deg
        (6, 0, 30),   # hexagon rotated 30 deg
        ]


### Plotting utils
def add_borders(ax):
    """
    Plot the borders of the countries.
    """
    polys = read_geometries(GEOPACKAGE, 'shapeGroup')['geom']
    for poly in polys:
        if isinstance(poly, MultiPolygon):
            for onepoly in poly.geoms:
                ax.add_patch(PolygonPatch(onepoly, fc="tab:grey", alpha=0.2))
        else:
            ax.add_patch(PolygonPatch(poly, fc="tab:grey", alpha=0.2))


### Utils for value validation ###
def positive_float(value, key, verbose=False):
    """
    Returns the float value if it is positive or zero, None otherwise.
    """
    value = value.strip()
    if value and float(value) >= 0.0:
        return float(value)
    if verbose:
        print("Positive float value (or 0.0) is needed for %s - %s is given"
              % (key, str(value)))
    return None


def vfloat(value, key):
    """
    Returns value or None if not possible to calculate
    """
    value = value.strip()
    if value:
        try:
            return float(value)
        except:
            print("Invalid float value %s for %s" % (value, key))
    return None


def vint(value, key):
    """
    Returns value or None if not possible to calculate
    """
    value = value.strip()
    if "." in value:
        value = value.split(".")[0]
    if value:
        try:
            return int(value)
        except:
            print("Invalid int value %s for %s" % (value, key))
    return None


def longitude(value):
    """
    Returns the longitude as a float if valid, raises an error otherwise
    """
    lon = float(value.strip())
    if (lon >= -180.0) and (lon <= 180.0):
        return lon
    raise ValueError("Longitude %s is outside of range -180 <= lon <= 180" % lon)


def latitude(value):
    """
    Returns the latitude as a float if valid, raises an error otherwise
    """
    lat = float(value.strip())
    if (lat >= -90.0) and (lat <= 90.0):
        return lat
    raise ValueError("Latitude %s is outside of range -90 <= lat <= 90" % lat)


def strike(value):
    """
    Returns a float value in range 0 - 360.0
    """
    strike = value.strip()
    if not strike:
        return None
    strike = float(strike)
    if (strike >= 0.0) and (strike <= 360.0):
        return strike
    print("Strike %s is not in range 0 - 360" % value)
    return None


def dip(value):
    """
    Returns a float value in range 0 - 90.
    """
    dip = value.strip()
    if not dip:
        return None
    dip = float(dip)
    if (dip > 0.0) and (dip <= 90.0):
        return dip
    print("Dip %s is not in range 0 - 90" % value)
    return None


def rake(value):
    """
    Returns a float value in range -180 - 180
    """
    rake = value.strip()
    if not rake:
        return None
    rake = float(rake)
    if (rake >= -180.0) and (rake <= 180.0):
        return rake
    print("Rake %s is not in range -180 - 180" % value)
    return None


### General utils for ctx management ###
def make_rup(lon,
             lat,
             dep,
             msr,
             mag,
             aratio,
             strike,
             dip,
             rake,
             trt,
             ztor=None):
    """
    Creates an OQ planar rupture given the hypocenter position. If ztor is
    not provided and the rupture would extend above the surface, the top of
    the rupture is placed at the surface (the hypocenter is not modified).
    """
    hypoc = Point(lon, lat, dep)
    if ztor is None:
        # Width as computed within PlanarSurface.from_hypocenter
        width = (msr.get_median_area(mag, rake) / aratio) ** 0.5
        if dep < width * np.sin(np.radians(dip)) / 2:
            ztor = 0.
    srf = PlanarSurface.from_hypocenter(hypoc,
                                        msr,
                                        mag,
                                        aratio,
                                        strike,
                                        dip,
                                        rake,
                                        ztor)
    rup = BaseRupture(mag, rake, trt, hypoc, srf)
    rup.hypocenter.depth = dep
    return rup


def full_dtype_gmm():
    """
    Instantiate a DummyGMPE with all distance types. This is useful
    for returning all distance metrics from a ctx (otherwise only
    the distance types used by the given GMM are returned).
    """
    core_r_types = [
        'repi', 'rrup', 'rjb', 'rhypo', 'rx', "ry0", "rvolc", "azimuth"]
    gmpe = valid.gsim("DummyGMPE")
    orig_r_types = list(gmpe.REQUIRES_DISTANCES)
    for core in core_r_types:
        if core not in orig_r_types:
            orig_r_types.append(core)
    gmpe.REQUIRES_DISTANCES = frozenset(orig_r_types)
    return gmpe


### Utils for the observed ground motions ###
def convert_accel_units(acceleration, from_, to_='cm/s/s'):  # noqa
    """
    Converts acceleration from/to different units

    :param acceleration: the acceleration (numeric or numpy array)
    :param from_: unit of `acceleration`: string in "g", "m/s/s", "m/s**2",
        "m/s^2", "cm/s/s", "cm/s**2" or "cm/s^2"
    :param to_: new unit of `acceleration`: string in "g", "m/s/s", "m/s**2",
        "m/s^2", "cm/s/s", "cm/s**2" or "cm/s^2". When missing, it defaults
        to "cm/s/s"

    :return: acceleration converted to the given units (by default, 'cm/s/s')
    """
    m_sec_square = ("m/s/s", "m/s**2", "m/s^2")
    cm_sec_square = ("cm/s/s", "cm/s**2", "cm/s^2")
    acceleration = np.asarray(acceleration)
    if from_ == 'g':
        if to_ == 'g':
            return acceleration
        if to_ in m_sec_square:
            return acceleration * g
        if to_ in cm_sec_square:
            return acceleration * (100 * g)
    elif from_ in m_sec_square:
        if to_ == 'g':
            return acceleration / g
        if to_ in m_sec_square:
            return acceleration
        if to_ in cm_sec_square:
            return acceleration * 100
    elif from_ in cm_sec_square:
        if to_ == 'g':
            return acceleration / (100 * g)
        if to_ in m_sec_square:
            return acceleration / 100
        if to_ in cm_sec_square:
            return acceleration

    raise ValueError("Unrecognised acceleration units. "
                     "Should take either ''g'', ''m/s/s'' or ''cm/s/s''")


def get_interpolated_period(target_period, periods, values):
    """
    Returns the spectra interpolated in loglog space

    :param float target_period: Period required for interpolation
    :param np.ndarray periods: Spectral Periods
    :param np.ndarray values: Ground motion values
    """
    if (target_period < np.min(periods)) or (target_period > np.max(periods)):
        raise ValueError("Period not within calculated range: %s" %
                         str(target_period))
    lval = np.where(periods <= target_period)[0][-1]
    uval = np.where(periods >= target_period)[0][0]

    if (uval - lval) == 0:
        return values[lval]

    d_y = np.log10(values[uval]) - np.log10(values[lval])
    d_x = np.log10(periods[uval]) - np.log10(periods[lval])
    return 10.0 ** (
        np.log10(values[lval]) +
        (np.log10(target_period) - np.log10(periods[lval])) * d_y / d_x)


### Utils for managing GMMs in the Residuals Module ###
def check_gsim_list(gsim_list):
    """
    Check the GSIM models or strings in `gsim_list`, and return a dict of
    gsim names (str) mapped to their :class:`openquake.hazardlib.Gsim`.
    Raises error if any Gsim in the list is not supported in OpenQuake.

    If a Gsim is passed as instance, its string representation is inferred
    from the class name and optional arguments. If a Gsim is passed as string,
    the associated class name is fetched from the OpenQuake available Gsims.

    :param gsim_list: list of GSIM names (str) or OpenQuake Gsims
    :return: a dict of GSIM names (str) mapped to the associated GSIM
    """
    output_gsims = {}
    for gs in gsim_list:
        if isinstance(gs, GMPE):
            # str(gs) is the toml block '[Name]\nkw = \"v\"' which already
            # carries the kwargs that distinguish GSIMs sharing a base class
            output_gsims[str(gs)] = gs
        elif gs in AVAILABLE_GSIMS:
            output_gsims[gs] = AVAILABLE_GSIMS[gs]()
        else:
            match = _GMPETABLE_REGEX.match(gs) # GMPETable ?
            if match:
                filepath = match.group(1).split("=")[1] # Get table filename
                output_gsims[gs] = GMPETable(gmpe_table=filepath)
            else:
                raise ValueError('%s Not supported by OpenQuake' % gs)

    return output_gsims


def clean_gmm_label(gmpe, drop_weight_info=False):
    """
    Return a string of GMM which contains no slashes or new line
    syntax for use in plots (generally this occurs from the use of
    ModifiableGMPE with a GMM containing additional input arguments).

    Also can remove LT weight information if required.
    """
    # Clean the gmpe
    gmm_label = re.sub(r'\\+n', ' ', gmpe)
    gmm_label = re.sub(r'\\', '', gmm_label)

    lines = gmm_label.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith('gmpe = '):
            prefix, value = line.split('=', 1)
            parts = value.strip().split()
            value_clean = ', '.join(parts)
            lines[i] = f"{prefix.strip()} = {value_clean}"
    gmm_label = '\n'.join(lines)

    # Might not want to retain the GMC LT weight info
    if drop_weight_info is True:
        parts = [part.strip() for part in gmm_label.split(
            '\n') if "lt_weight_gmc" not in part]
        gmm_label = ', '.join(parts)

    return gmm_label
