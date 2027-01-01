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
Parser for a flatfile downloaded from the esm custom url database.
--> (https://esm-db.eu/esmws/flatfile/1/)

This parser assumes you have selected all available headers in your URL search
when downloading the flatfile.

Last updated 6th May 2026 (some changes were needed for column reformatting
and how they now report the nodal plane solutions).
"""
import os
import re
import tempfile
import pandas as pd

from openquake.smt.residuals.parsers.esm_flatfile_parser import ESMFlatfileParser


# Columns of the metadata within the esm18 flatfile and the esm url flatfile
METADATA_COLUMNS = {
    "event_id": "esm_event_id",
    "event_time": "event_time",
    "ev_latitude": "ev_latitude",
    "ev_longitude": "ev_longitude",
    "ev_depth_km": "ev_depth_km",
    "fm_type_code": "fm_type_code",
    "ML": "ml",
    "ML_ref": "ml_ref",
    "Mw": "mw",
    "Mw_ref": "mw_ref",
    "Ms": "ms",
    "Ms_ref": "ms_ref",
    "EMEC_Mw": "emec_mw",
    "EMEC_Mw_type": "emec_mw_type",
    "EMEC_Mw_ref": "emec_mw_ref",
    "es_strike": "es_strike",
    "es_dip": "es_dip",
    "es_rake": "es_rake",
    "es_z_top": "es_z_top",
    "es_length": "es_length",
    "es_width": "es_width",
    "network_code": "network_code",
    "station_code": "station_code",
    "location_code": "location_code",
    "instrument_code": "instrument_type_code",
    "sensor_depth_m": "sensor_depth_m",
    "housing_code": "housing",
    "st_latitude": "st_latitude",
    "st_longitude": "st_longitude",
    "st_elevation": "st_elevation",
    "vs30_m_sec": "vs30_m_s",
    "slope_deg": "slope_deg",
    "vs30_m_sec_WA": "vs30_m_s_wa",
    "epi_dist": "epi_dist",
    "epi_az": "epi_az",
    "JB_dist": "jb_dist",
    "rup_dist": "rup_dist",
    "Rx_dist": "rx_dist",
    "Ry0_dist": "ry0_dist",
    "late_triggered_flag_01": "late_triggered_event_01",
    "U_azimuth_deg": "u_azimuth_deg",
    "V_azimuth_deg": "v_azimuth_deg",
    "U_hp": "u_hp",
    "V_hp": "v_hp",
    "W_hp": "w_hp",
    "U_lp": "u_lp",
    "V_lp": "v_lp",
    "W_lp": "w_lp",
}

# Intensity measures e.g. "rotd50_t0_010" (the Arias intensity is "ai" in some
# of the older versions, and "rot_d00_t90" is a typo in the current version)
IM_COLUMN = re.compile(
    r"(u|v|w|rot_?d00|rotd50|rotd100)_(pga|pgv|pgd|t90|housner|cav|ia|ai|t\d+_\d+)")

ESM18_IMTS = {"cav": "CAV", "ai": "ia"}

NULL_VALUES = ["", "NULL", "null", "NaN", "nan", "None"]


def convert_bracketed_value(val):
    """
    Clean up the nodal plane solutions and if multiple are
    provided take the first one.
    """
    # If null or list of null...
    if "NULL" in val:
        return ""

    # Remove brackets and quotes, and if comma separated take first
    return val.strip("[] ").split(",")[0].strip("'\" ")


def parse_esm_url(esm):
    """
    Convert from esm URL format flatfile to esm18 format flatfile.
    """
    # The typo in the housing header is corrected in newer versions, which also
    # do not have the magnitude type of the EMEC magnitudes
    esm = esm.rename(columns={"hounsing": "housing"})
    if "emec_mw_type" not in esm.columns:
        esm["emec_mw_type"] = ""

    # Get the metadata
    data = {esm18: esm[url] for esm18, url in METADATA_COLUMNS.items()}
    for col in ["es_strike", "es_dip", "es_rake", "es_length", "es_width", "es_z_top"]:
        data[col] = data[col].apply(convert_bracketed_value)

    # NOTE: The URL format flatfile does not necessarily provide complete finite
    # rupture information if there is an "event_source_id", so its nodal plane is
    # used as that of an event without one in the esm18 flatfile
    data["event_source_id"] = ""
    for col in ["strike", "dip", "rake"]:
        data[f"{col}_1"] = data[f"es_{col}"]

    # Get the intensity measures
    for col in esm.columns:
        match = IM_COLUMN.fullmatch(col)
        if match:
            comp, imt = match.groups()
            comp = comp.replace("_", "").replace("rotd", "rotD")
            comp = comp if comp.startswith("rot") else comp.upper()
            if imt.startswith("t"):
                imt = imt.upper()
            data[f"{comp}_{ESM18_IMTS.get(imt, imt)}"] = esm[col]

    return pd.DataFrame(data)


class ESMFlatfileParserURL(ESMFlatfileParser):
    """
    Parses the data from the flatfile to a set of metadata objects.
    """
    @classmethod
    def autobuild(cls, dbid, dbname, output_location, flatfile_location):
        """
        Build the database from a flatfile in the esm URL format. See the
        superclass docstring for details.
        """
        # Import esm url format strong-motion flatfile (the delimiter is either
        # a comma or a semicolon depending on the version)
        with open(flatfile_location, "r", encoding="utf-8") as f:
            header = f.readline()
        sep = ";" if header.count(";") > header.count(",") else ","
        # NOTE: Read as text so that the codes are not modified (e.g. "00")
        esm = pd.read_csv(flatfile_location, sep=sep, dtype=str, na_filter=False)
        esm = esm.replace(NULL_VALUES, "")

        with tempfile.TemporaryDirectory() as tmp:
            reformatted = os.path.join(tmp, "tmp.csv")
            parse_esm_url(esm).to_csv(reformatted, index=False)
            return super().autobuild(dbid, dbname, output_location, reformatted)
