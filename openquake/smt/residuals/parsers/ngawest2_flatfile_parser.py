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
Parser for the NGAWest2 flatfile.
"""
import os
import tempfile
import numpy as np
import pandas as pd

from openquake.smt.residuals.parsers.gem_flatfile_parser import GEMFlatfileParser
from openquake.smt.utils import MISSING, SA_PERIODS, vfloat


CONV_TO_CMS2 = 980.665

# Columns of the metadata within the GEM flatfile and the NGAWest2 flatfile
METADATA_COLUMNS = {
    "ev_latitude": "Hypocenter Latitude (deg)",
    "ev_longitude": "Hypocenter Longitude (deg)",
    "ev_depth_km": "Hypocenter Depth (km)",
    "Mw": "Earthquake Magnitude",
    "es_strike": "Strike (deg)",
    "es_dip": "Dip (deg)",
    "es_rake": "Rake Angle (deg)",
    "es_z_top": "Depth to Top Of Fault Rupture Model",
    "es_length": "Fault Rupture Length for Calculation of Ry (km)",
    "es_width": "Fault Rupture Width (km)",
    "st_latitude": "Station Latitude",
    "st_longitude": "Station Longitude",
    "vs30_m_sec": "Vs30 (m/s) selected for analysis",
    # No preference is given between the H11 and S4 CVM models but the H11 model
    # covers more of the Southern California stations
    "z1pt0 (m)": "Northern CA/Southern CA - H11 Z1 (m)",
    "epi_dist": "EpiD (km)",
    "JB_dist": "Joyner-Boore Dist. (km)",
    "rup_dist": "ClstD (km)",
    "Rx_dist": "Rx",
    "CJB_dist": "CRjb",
    "U_azimuth_deg": "H1 azimth (degrees)",
    "V_azimuth_deg": "H2 azimith (degrees)",
    "U_hp": "HP-H1 (Hz)",
    "V_hp": "HP-H2 (Hz)",
    "U_lp": "LP-H1 (Hz)",
    "V_lp": "LP-H2 (Hz)",
}

# Columns which must be available for a record to be used
REQUIRED_COLUMNS = ["Hypocenter Latitude (deg)",
                    "Hypocenter Longitude (deg)",
                    "Hypocenter Depth (km)",
                    "PGA (g)",
                    "Mo (dyne.cm)",
                    "Station Name",
                    "Strike (deg)", "Dip (deg)", "Rake Angle (deg)",
                    "EpiD (km)",
                    "Station Latitude", "Station Longitude"]

# ESM18 style of faulting for each "Mechanism Based on Rake Angle"
STYLES_OF_FAULTING = {0: "SS", -999: "SS", 1: "NF", 4: "NF", 2: "TF", 3: "TF"}


def _get_event_time(rec):
    """
    Get the event time from the YEAR, MODY and HRMN values (e.g. 312 is the
    12th of March or 03:12). Returns None if the date is missing, and assumes
    midnight if only the time is missing.
    """
    if rec.YEAR == MISSING or rec.MODY == MISSING:
        return None
    month, day = divmod(int(rec.MODY), 100)
    hour, minute = divmod(int(rec.HRMN), 100) if rec.HRMN != MISSING else (0, 0)
    return (f"{int(rec.YEAR):04d}-{month:02d}-{day:02d} "
            f"{hour:02d}:{minute:02d}:00")


def _get_common_codes(codes, numbers):
    """
    Get the most common code of each event (or station), because some of these
    have several names (or owners) in the flatfile. The codes are not modified
    if the number of the event (or station) is missing.
    """
    common = codes.groupby(numbers[numbers != MISSING]).agg(
        lambda vals: vals.mode().get(0)) # None if all of the codes are missing

    return numbers.map(common).fillna(codes)


def _get_intensity_measures(ngawest2, comp):
    """
    Get the intensity measures of a flatfile with the headers and the units of
    the GEM flatfile for the given component.
    """
    # Interpolate between SA(T=4.4s) and SA(T=4.6s) for SA(T=4.5)
    ngawest2["T4.500S"] = (ngawest2["T4.400S"] + ngawest2["T4.600S"]) / 2

    ims = {f"{comp}_pga": ngawest2["PGA (g)"] * CONV_TO_CMS2,
           f"{comp}_pgv": ngawest2["PGV (cm/sec)"],
           f"{comp}_pgd": ngawest2["PGD (cm)"]}
    for period in SA_PERIODS:
        header = f"{period:.3f}".replace(".", "_")
        ims[f"{comp}_T{header}"] = ngawest2[f"T{period:.3f}S"] * CONV_TO_CMS2

    return ims


def _parse_ngawest2(ngawest2, ngawest2_vert):
    """
    Convert NGAWest2 flatfiles (RotD50 and vertical) into a GEM format flatfile
    which can be readily parsed into an SMT database.
    """
    # Drop records with missing metadata or a non-valid rake (some of the valid
    # ones are in the range of 180 to 360 degrees)
    valid = ((ngawest2[REQUIRED_COLUMNS] != MISSING).all(axis=1)
             & ngawest2["Rake Angle (deg)"].between(-180.0, 360.0))

    # Inform user of number of discarded records (insufficient for SMT residual analysis)
    print((~valid).sum(),
          "records removed from imported NGA-West-2 flatfile during data quality checks.")

    ngawest2 = ngawest2[valid].reset_index(drop=True)
    ngawest2_vert = ngawest2_vert[valid].reset_index(drop=True)

    # Get the codes before the missing values are removed
    event_times = [_get_event_time(rec)
                   for rec in ngawest2[["YEAR", "MODY", "HRMN"]].itertuples()]
    sof = ngawest2["Mechanism Based on Rake Angle"].map(STYLES_OF_FAULTING)
    events, stations = [
        ngawest2[col].astype(str).str.replace("[, /.:;]", "", regex=True)
        for col in ("Earthquake Name", "Station Name")]
    events = _get_common_codes(events, ngawest2["EQID"])
    owners = _get_common_codes(ngawest2["Owner"].replace("-999", np.nan),
                               ngawest2["Station Sequence Number"])

    # Vs30 meas flag (Appendix C, pp. 116 of NGAWest2 report)
    # NOTE: The class is text because some of the inferred classes are e.g. "2a_4b"
    measured = ngawest2["Measured/Inferred Class"].astype(str).str.strip().isin(
        ["0", "0.0"])

    # Wooddell & Abrahamson (2014) class (C1 is a mainshock, C1f is a foreshock
    # and C2 is an aftershock)
    aftershock = ngawest2["TYPE(CRjb = 0)"].astype(str).str.strip().str.startswith("C2")

    ngawest2 = ngawest2.replace(MISSING, np.nan)
    ngawest2_vert = ngawest2_vert.replace(MISSING, np.nan)

    # Construct dataframe with GEM format columns
    # NOTE: The azimuth in the flatfile is relative to the fault strike, so
    # it is not the epicentre to station azimuth of RecordDistance
    return pd.DataFrame({
        "event_id": "Earthquake-" + events,
        "event_time": event_times,
        "event_trt_from_classifier": "active_crustal",
        "fm_type_code": sof,
        "mainshock_aftershock_flag_from_db": np.where(aftershock, "aftershock", ""),
        "network_code": "NetworkCode-" + owners.fillna("NoNetworkCode"),
        "station_code": "StationName-" + stations,
        "vs30_meas_type": np.where(measured, "measured", "inferred"),
        **{gem: ngawest2[nga] for gem, nga in METADATA_COLUMNS.items()},
        "z2pt5 (km)": ngawest2["Northern CA/Southern CA - H11 Z2.5 (m)"] / 1000, # Provided in metres
        "W_hp": ngawest2_vert["HP-V (Hz)"],
        "W_lp": ngawest2_vert["LP-V (Hz)"],
        "longest_usable_period": 1 / ngawest2["Lowest Usable Freq - Ave. Component (Hz)"],
        "W_longest_usable_period": 1 / ngawest2_vert["Lowest Usable Freq - V (Hz)"],
        # Not provided
        **dict.fromkeys(["ML", "Ms", "st_elevation", "Ry0_dist", "shortest_usable_period"]),
        "st_backarc": "no info provided",
        # NOTE: H1 and H2 not used (RotD50 in ngawest2)
        **_get_intensity_measures(ngawest2, "rotD50"),
        **_get_intensity_measures(ngawest2_vert, "W")})


class NGAWest2FlatfileParser(GEMFlatfileParser):
    """
    Parses the records of the NGAWest2 flatfiles into a database.
    """
    @classmethod
    def autobuild(cls, dbid, dbname, output_location, ngaw2_horz, ngaw2_vert):
        """
        Build the database from the NGAWest2 flatfiles of the RotD50 and the
        vertical component. See the superclass docstring for details.
        """
        # Import ngawest2 format strong-motion flatfiles (low_memory=False prevents
        # the event names being read as a mix of integers and strings)
        ngawest2 = pd.read_csv(ngaw2_horz, low_memory=False)
        ngawest2_vert = pd.read_csv(ngaw2_vert, low_memory=False)

        # Check RotD50 and vert records match
        assert all(ngawest2["Record Sequence Number"] == ngawest2_vert["Record Sequence Number"])

        with tempfile.TemporaryDirectory() as tmp:
            reformatted = os.path.join(tmp, "tmp.csv")
            _parse_ngawest2(ngawest2, ngawest2_vert).to_csv(reformatted, index=False)
            return super().autobuild(dbid, dbname, output_location, reformatted)

    def _get_vertical_usable_period(self, metadata, vertical):
        """
        Returns the longest usable period of the vertical component, which is
        provided in the flatfile.
        """
        key = "W_longest_usable_period"

        return vfloat(metadata[key], key)
