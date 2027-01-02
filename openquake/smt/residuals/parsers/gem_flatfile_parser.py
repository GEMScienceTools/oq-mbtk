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
Parse the GEM globally homogenised flatfile into SMT metadata.
"""
from openquake.smt.residuals.parsers.base_database_parser import (
    SMDatabaseReader, get_default_nodal_plane, get_nodal_plane)
from openquake.smt import utils


HEADERS = ["event_id",
           "event_time",
           "event_trt_from_classifier",
           "ev_latitude",
           "ev_longitude",
           "ev_depth_km",
           "fm_type_code",
           "ML",
           "Mw",
           "Ms",
           "es_strike",
           "es_dip",
           "es_rake",
           "es_z_top",
           "es_length",
           "es_width",
           "network_code",
           "station_code",
           "st_latitude",
           "st_longitude",
           "st_elevation",
           "st_backarc",
           "vs30_m_sec",
           "vs30_meas_type",
           "z1pt0 (m)",
           "z2pt5 (km)",
           "epi_dist",
           "JB_dist",
           "rup_dist",
           "Rx_dist",
           "Ry0_dist",
           "U_hp",
           "V_hp",
           "W_hp",
           "U_lp",
           "V_lp",
           "W_lp",
           "shortest_usable_period",
           "longest_usable_period",
           "mainshock_aftershock_flag_from_db",
           "CJB_dist"] # Aftershock distance metric in ASK14


# Options for the station backarc flag
BACKARC_FLAGS = {"no info provided": False, "0": False, "0.0": False,
                 "1": True, "1.0": True}


class GEMFlatfileParser(SMDatabaseReader):
    """
    Parses the data from the flatfile to a set of metadata objects.
    """
    headers = HEADERS

    def _parse_event_data(self, metadata):
        """
        Parses the event metadata.
        """
        eqk = super()._parse_event_data(metadata)
        eqk.tectonic_region = metadata["event_trt_from_classifier"]
        eqk.is_aftershock = (
            metadata["mainshock_aftershock_flag_from_db"] == "aftershock")

        # crjb (aftershock distance metric used in ASK14)
        eqk.crjb = utils.vfloat(metadata["CJB_dist"], "CJB_dist")

        return eqk

    def _get_nodal_planes(self, metadata, sof):
        """
        Returns the preferred nodal plane (the only one provided), which is based
        on the style of faulting if absolutely no information.
        """
        plane = get_nodal_plane(metadata, ["es_strike", "es_dip", "es_rake"])

        return plane or get_default_nodal_plane(sof), None

    def _get_vs30(self, metadata):
        """
        Returns the vs30 and if it is measured (1) or inferred (0).
        """
        # The method can be given after the flag e.g. "measured (MASW)"
        measured = metadata["vs30_meas_type"].strip().lower().startswith("measured")

        return utils.positive_float(metadata["vs30_m_sec"], "vs30_m_sec"), int(measured)

    def _get_usable_periods(self, metadata, xcomp, ycomp):
        """
        Returns the shortest and longest usable periods.
        """
        return [utils.vfloat(metadata[key], key)
                for key in ("shortest_usable_period", "longest_usable_period")]

    def _parse_site_data(self, metadata):
        """
        Parses the site information.
        """
        site = super()._parse_site_data(metadata)

        # Get station backarc flag
        ba = utils.remove_note(metadata["st_backarc"])
        if ba not in BACKARC_FLAGS:
            raise ValueError(
                f"Invalid option for station backarc in GEM Flatfile ({ba!r} is "
                f"given, but must be 0, 1 or 'no info provided').")
        site.backarc = BACKARC_FLAGS[ba]

        # Add basin params
        site.z1pt0 = utils.vfloat(metadata["z1pt0 (m)"], "z1pt0 (m)")
        site.z2pt5 = utils.vfloat(metadata["z2pt5 (km)"], "z2pt5 (km)")

        # Add eshm20_region site param if present (optional column)
        if "k20_eshm20_region" in metadata:
            # Used in KothaEtAl2020ESHM20 GSIM
            site.region = utils.vint(
                metadata["k20_eshm20_region"], "k20_eshm20_region")

        return site
