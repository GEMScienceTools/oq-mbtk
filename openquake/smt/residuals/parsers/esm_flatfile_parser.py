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
Parse the ESM18 flatfile into SMT metadata.
"""
from openquake.smt.residuals.parsers.base_database_parser import (
    SMDatabaseReader, get_default_nodal_plane, get_longest_usable_period,
    get_nodal_plane)
from openquake.smt import utils


HEADERS = ["event_id",
           "event_time",
           "ev_latitude",
           "ev_longitude",
           "ev_depth_km",
           "fm_type_code",
           "ML",
           "ML_ref",
           "Mw",
           "Mw_ref",
           "Ms",
           "Ms_ref",
           "EMEC_Mw",
           "EMEC_Mw_type",
           "EMEC_Mw_ref",
           "event_source_id",
           "es_strike",
           "es_dip",
           "es_rake",
           "es_z_top",
           "es_length",
           "es_width",
           "network_code",
           "station_code",
           "location_code",
           "instrument_code",
           "sensor_depth_m",
           "housing_code",
           "st_latitude",
           "st_longitude",
           "st_elevation",
           "vs30_m_sec",
           "slope_deg",
           "vs30_m_sec_WA",
           "epi_dist",
           "epi_az",
           "JB_dist",
           "rup_dist",
           "Rx_dist",
           "Ry0_dist",
           "late_triggered_flag_01",
           "U_azimuth_deg",
           "V_azimuth_deg",
           "U_hp",
           "V_hp",
           "W_hp",
           "U_lp",
           "V_lp",
           "W_lp"]


HOUSING = {
    "ACQ": "Acqueducti",
    "BOX": "Box",
    "BRI": "Bridge",
    "BUB": "Building basement",
    "BUI": "Building",
    "CAB": "ENEL Box",
    "CAV": "Cave",
    "DAM": "Dam",
    "EMB": "Embankment",
    "ERR": "Unknown",
    "FIB": "Fiberglass box",
    "GAL": "Tunnel",
    "HIS": "Historical building",
    "HOU": "Small mansory building",
    "POW": "Power plant",
    "QUA": "Quarry",
    "VAU": "Vault",
    "WEL": "Borehole"
}


class ESMFlatfileParser(SMDatabaseReader):
    """
    Parses the data from the flatfile to a set of metadata objects
    """
    headers = HEADERS
    id_columns = ["event_id", "network_code", "station_code", "location_code"]
    mag_columns = ["EMEC_Mw", "Mw", "Ms", "ML"]
    ia_factor = 0.01 # Arias intensity is in cm/s in the ESM flatfiles

    def _get_nodal_planes(self, metadata, sof):
        """
        Returns the two nodal planes (the second one is None if not available).
        """
        if metadata["event_source_id"].strip():
            # If there is an "event_source_id" in ESM18 flatfile, there is also
            # full finite rupture info
            plane = {"strike": utils.strike(metadata["es_strike"]),
                     "dip": utils.dip(metadata["es_dip"]),
                     "rake": utils.rake(metadata["es_rake"])}
            if None in plane.values():
                default = get_default_nodal_plane(sof)
                plane = {key: default[key] if val is None else val
                         for key, val in plane.items()}
            return plane, None

        # No rupture model available so see if focal mechanism exists
        plane_1, plane_2 = [
            get_nodal_plane(metadata, [f"strike_{i}", f"dip_{i}", f"rake_{i}"])
            for i in (1, 2)]

        # If only have the second nodal plane use it as the first, and if there
        # is absolutely no information base on style-of-faulting
        return plane_1 or plane_2 or get_default_nodal_plane(sof), plane_2

    def _get_vs30(self, metadata):
        """
        Returns the measured vs30, or the one from the topographic slope if
        there is no measured value.
        """
        vs30 = utils.positive_float(metadata["vs30_m_sec"], "vs30_m_sec")
        if vs30 is not None:
            return vs30, True

        return utils.positive_float(metadata["vs30_m_sec_WA"], "vs30_m_sec_WA"), False

    def _get_usable_periods(self, metadata, xcomp, ycomp):
        """
        Returns the shortest (not available) and longest usable periods.
        """
        return None, get_longest_usable_period(xcomp, ycomp)

    def _parse_site_data(self, metadata):
        """
        Parses the site information.
        """
        site = super()._parse_site_data(metadata)
        site.slope = utils.vfloat(metadata["slope_deg"], "slope_deg")
        site.sensor_depth = utils.vfloat(
            metadata["sensor_depth_m"], "sensor_depth_m")
        site.instrument_type = metadata["instrument_code"].strip()
        site.building_structure = HOUSING.get(metadata["housing_code"].strip())

        return site
