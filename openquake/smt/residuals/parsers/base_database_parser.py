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
Abstract base class for the flatfile parsers.
"""
import abc
import csv
import functools
import os
import pickle
import warnings
from math import sqrt
import numpy as np
import pandas as pd

from openquake.hazardlib.geo.geodetic import EARTH_ELEVATION
from openquake.smt import utils
from openquake.smt.residuals.sm_database import (GroundMotionDatabase,
                                                 GroundMotionRecord,
                                                 Earthquake,
                                                 Magnitude,
                                                 Rupture,
                                                 FocalMechanism,
                                                 MECHANISM_TYPE,
                                                 DIP_TYPE,
                                                 GCMTNodalPlanes,
                                                 Component,
                                                 RecordSite,
                                                 RecordDistance)


# Components of the as-recorded values in the flatfiles (W is the vertical)
COMPONENTS = ["U", "V", "W"]

# Horizontal component definitions in the flatfiles
HDEFS = ["rotD00", "rotD50", "rotD100"]

SCALAR_IMTS = ["pga", "pgv", "pgd", "ia", "CAV"]


@functools.lru_cache(maxsize=None)
def get_event_time(text):
    """
    Returns the time of an event from the text in the flatfile (only parsed once
    per event because this is slow).
    """
    return pd.to_datetime(text)


def get_longest_usable_period(*comps):
    """
    Returns the longest usable period (s) of the given components, taken as 1 /
    the highest of their high-pass filter frequencies (as done for the GEM
    flatfile). Returns None if the filter frequencies are not available.
    """
    freqs = [comp.filter["Low-Cut"] for comp in comps if comp.filter.get("Low-Cut")]

    return 1.0 / max(freqs) if freqs else None


def get_nodal_plane(metadata, keys, sof=None):
    """
    Returns the nodal plane from the columns of the strike, dip and rake. If any
    of these are missing or out of range they are the values assumed for the given
    style of faulting, or None is returned if this is not given.
    """
    vals = [func(metadata.get(key, "")) for func, key in zip(
        (utils.strike, utils.dip, utils.rake), keys)]
    if None in vals:
        if sof is None:
            return None
        defaults = (0.0, DIP_TYPE[sof], MECHANISM_TYPE[sof])
        vals = [default if val is None else val for val, default in zip(vals, defaults)]

    return dict(zip(("strike", "dip", "rake"), vals))


def get_im_columns(headers):
    """
    Returns the columns of the scalar intensity measures, the periods and the
    columns of the spectral accelerations for each component in the flatfile
    (the columns of the significant duration and Housner intensity are not used).
    """
    im_columns = {}
    for comp in [*COMPONENTS, *HDEFS]:
        scalars = {imt.upper(): f"{comp}_{imt}" for imt in SCALAR_IMTS
                   if f"{comp}_{imt}" in headers}
        prefix = f"{comp}_T"
        spectra = sorted(
            (float(header.replace(prefix, "").replace("_", ".")), header)
            for header in headers
            if header.startswith(prefix) and header != f"{prefix}90") # Skip T90
        if spectra:
            periods, columns = zip(*spectra)
            im_columns[comp] = scalars, np.array(periods), columns

    return im_columns


def get_intensity_measures(row, im_columns, ia_factor=1.0):
    """
    Returns the scalar intensity measures, and the periods and the spectral
    accelerations, of each component for a row of the flatfile (NaN if missing).

    :param dict im_columns: columns returned by get_im_columns
    :param float ia_factor: factor to convert the Arias intensity to m/s
    """
    def get_value(column):
        # NOTE: The peak values of the as-recorded components are signed in ESM
        value = float(utils.remove_note(row[column]) or np.nan)
        return np.nan if value == utils.MISSING else abs(value)

    scalars, spectra = {}, {}
    for comp, (scalar_columns, periods, columns) in im_columns.items():
        scalars[comp] = {
            imt: get_value(column) for imt, column in scalar_columns.items()}
        spectra[comp] = periods, np.array([get_value(column) for column in columns])

    # Add on the as-recorded geometric mean
    if "U" in spectra and "V" in spectra:
        scalars["Geometric"] = {
            imt: sqrt(value * scalars["V"][imt]) or np.nan # Missing if zero
            for imt, value in scalars["U"].items()}
        spectra["Geometric"] = (
            spectra["U"][0], np.sqrt(spectra["U"][1] * spectra["V"][1]))

    for values in scalars.values():
        if "IA" in values:
            values["IA"] *= ia_factor

    return scalars, spectra


class SMDatabaseReader(metaclass=abc.ABCMeta):
    """
    Abstract base class for a flatfile parser. The subclasses provide the
    columns which must be in the flatfile (headers), the columns of the record
    ID (id_columns), those of the magnitudes in order of preference (mag_columns)
    and the factor to convert the Arias intensity to m/s (ia_factor).
    """
    headers = []
    id_columns = ["event_id", "network_code", "station_code"]
    mag_columns = ["Mw", "Ms", "ML"]
    ia_factor = 1.0

    def __init__(self, db_id, db_name, flatfile):
        """
        :param str db_id: database identifier
        :param str db_name: database name
        :param str flatfile: path to the flatfile
        """
        self.id = db_id
        self.name = db_name
        self.database = None
        self.flatfile = flatfile

    @classmethod
    def autobuild(cls, dbid, dbname, output_location, flatfile_location):
        """
        Build the database, and store it (i.e. the metadata and the intensity
        measures of each record) in a new directory as database.pkl.

        :param str dbid: database identifier
        :param str dbname: database name
        :param str output_location: path to the directory to create
        :param str flatfile_location: path to the flatfile
        """
        if os.path.exists(output_location):
            raise IOError("Target database directory %s already exists!"
                          % output_location)
        os.mkdir(output_location)

        # Create an instance of the parser class
        parser = cls(dbid, dbname, flatfile_location)

        # Parse the records
        print("Parsing Records ...")
        parser.parse()

        # Save the database to file
        database_file = os.path.join(output_location, "database.pkl")
        print("Storing database to file %s" % database_file)
        with open(database_file, "wb") as f:
            pickle.dump(parser.database, f)

        return parser

    def parse(self):
        """
        Parse the flatfile.
        """
        # The byte-order mark added by some programs (e.g. Excel) is not read
        with open(self.flatfile, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for hdr in self.headers:
                if hdr not in reader.fieldnames:
                    raise ValueError("Required header %s is missing in file" % hdr)
            self.database = GroundMotionDatabase(self.id, self.name)
            self._parse_rows(reader, get_im_columns(reader.fieldnames))

    def _parse_rows(self, rows, im_columns):
        """
        Adds the record within each row of a flatfile to the database. The rows
        with missing or invalid metadata, or with intensity measures which are not
        numbers, are skipped. The number of these is given in a warning with the
        reasons for the first five.

        :param rows: iterable of the rows of the flatfile (as dictionaries)
        :param dict im_columns: columns returned by get_im_columns
        """
        skipped = []
        record_ids = set()
        num_rows = 0
        for row in rows:
            num_rows += 1
            try:
                record = self._parse_record(row, im_columns)
            except (KeyError, ValueError) as err:
                skipped.append(f"{row['event_id']}, {row['station_code']}: "
                               f"{type(err).__name__} {err}")
                continue
            if record.id in record_ids:
                raise ValueError(
                    f"Duplicate record in flatfile: event_id={row['event_id']!r}, "
                    f"network_code={row['network_code']!r}, "
                    f"station_code={row['station_code']!r} "
                    f"(record.id={record.id!r})")
            record_ids.add(record.id)
            self.database.records.append(record)
            if ((num_rows - 1) % 100) == 0:
                # ASCII because the output can be written to a file in cp1252 (Windows)
                print(f"Processed record {num_rows - 1} - {record.id!a}")

        if skipped:
            msg = (f"{len(skipped)} of the {num_rows} rows in the flatfile were "
                   f"skipped because of missing or invalid values:\n"
                   + "\n".join(skipped[:5]))
            if len(skipped) == num_rows:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=2)

    def _parse_record(self, row, im_columns):
        """
        Parse the metadata and the intensity measures of a record.
        """
        # Record ID not provided in file so concatenate Event and Station ID
        record_id = "_".join(row[column] for column in self.id_columns)
        record_id = record_id.replace("-", "_").replace("__", "_").strip()

        event = self._parse_event_data(row)
        distances = self._parse_distances(row, event.depth)
        site = self._parse_site_data(row)
        xcomp, ycomp, vertical = [
            self._parse_component(row, comp) for comp in COMPONENTS]
        shortest, longest = self._get_usable_periods(row, xcomp, ycomp)
        scalars, spectra = get_intensity_measures(row, im_columns, self.ia_factor)

        return GroundMotionRecord(record_id,
                                  event, distances, site,
                                  xcomp, ycomp, vertical,
                                  scalars, spectra,
                                  longest_period=longest,
                                  shortest_period=shortest,
                                  vertical_longest_period=(
                                      self._get_vertical_usable_period(row, vertical)))

    def _parse_event_data(self, metadata):
        """
        Parses the event metadata.
        """
        # ID and Name (name not in file so use ID again)
        eq_id = metadata["event_id"]

        # Depth (negative if above sea level e.g. within a volcano)
        eq_depth = utils.vfloat(metadata["ev_depth_km"], "ev_depth_km")
        if eq_depth is None or eq_depth <= EARTH_ELEVATION:
            raise ValueError(f"Depth missing for {eq_id} in admitted flatfile")

        # Magnitudes (the preferred one is first)
        magnitude_list = self._parse_magnitudes(metadata)
        rupture, mechanism = self._parse_rupture_mechanism(
            metadata, eq_id, magnitude_list[0])

        eqk = Earthquake(eq_id,
                         eq_id,
                         get_event_time(metadata["event_time"]),
                         utils.longitude(metadata["ev_longitude"]),
                         utils.latitude(metadata["ev_latitude"]),
                         eq_depth,
                         magnitude_list[0],
                         rupture=rupture,
                         focal_mechanism=mechanism)
        eqk.magnitude_list = magnitude_list

        return eqk

    def _parse_magnitudes(self, metadata):
        """
        Returns the available magnitudes in order of preference.
        """
        mags = []
        for key in self.mag_columns:
            mvalue = utils.vfloat(metadata[key], key)
            if mvalue is not None:
                mtype, source = key, metadata.get(f"{key}_ref", "").strip()
                if key == "EMEC_Mw":
                    mtype = "Mw"
                    source = "EMEC({:s}|{:s})".format(
                        metadata["EMEC_Mw_type"], metadata["EMEC_Mw_ref"])
                mags.append(Magnitude(mvalue, mtype, source=source))

        if not mags:
            raise ValueError(
                f"Magnitude missing for {metadata['event_id']} in admitted flatfile")

        return mags

    def _parse_rupture_mechanism(self, metadata, eq_id, mag):
        """
        Parse the rupture geometry and the focal mechanism.
        """
        # Get the SoF
        sof = metadata["fm_type_code"].strip() or "U"

        # Rupture geometry (each None if not provided)
        length = utils.positive_float(metadata["es_length"])
        width = utils.positive_float(metadata["es_width"])
        ztor = utils.positive_float(metadata["es_z_top"])
        rupture = Rupture(eq_id, eq_id, mag, length, width, ztor)

        # Mechanism
        nodal_planes = GCMTNodalPlanes(*self._get_nodal_planes(metadata, sof))
        mechanism = FocalMechanism(
            eq_id, eq_id, nodal_planes, mechanism_type=sof)

        return rupture, mechanism

    def _parse_distances(self, metadata, hypo_depth):
        """
        Parse the distances provided in the flatfile. If not provided
        then we can calculate by constructing a finite rupture within
        the OpenQuake Engine.
        """
        repi = utils.positive_float(metadata["epi_dist"])
        rhypo = sqrt(repi ** 2. + hypo_depth ** 2.) if repi is not None else None
        rjb = utils.positive_float(metadata["JB_dist"])
        rrup = utils.positive_float(metadata["rup_dist"])
        r_x = utils.vfloat(metadata["Rx_dist"], "Rx_dist")
        ry0 = utils.vfloat(metadata["Ry0_dist"], "Ry0_dist")
        if ry0 is not None:
            ry0 = abs(ry0)  # Negative at one end of the rupture in NGA-Sub
        azimuth = utils.positive_float(metadata.get("epi_az", ""))

        return RecordDistance(repi, rhypo, rjb, rrup, r_x, ry0, azimuth=azimuth)

    def _parse_site_data(self, metadata):
        """
        Parses the site information.
        """
        network_code = metadata["network_code"].strip()
        station_code = metadata["station_code"].strip()
        site_id = f"{network_code}_{station_code}" if network_code else station_code
        vs30, vs30_measured = self._get_vs30(metadata)
        if not vs30:
            # Need a station vs30 value for residuals (not really, given
            # some GMMs lack site terms, but good way to prevent confusing
            # nans in the expected values which appear when computing stats)
            raise ValueError(f"A vs30 value is missing for {site_id}")
        altitude = utils.vfloat(metadata["st_elevation"], "st_elevation")
        if altitude is not None and altitude >= -1000 * EARTH_ELEVATION:
            altitude = None # Missing values are given as 9999 in ESM

        return RecordSite(site_id,
                          station_code,
                          station_code,
                          utils.longitude(metadata["st_longitude"]),
                          utils.latitude(metadata["st_latitude"]),
                          altitude,
                          vs30,
                          vs30_measured,
                          network_code=network_code)

    def _parse_component(self, metadata, comp):
        """
        Parse the metadata of the given as-recorded component.
        """
        def get_value(key):
            return utils.vfloat(metadata.get(key, ""), key)

        return Component(get_value(f"{comp}_azimuth_deg"),
                         {"Low-Cut": get_value(f"{comp}_hp"),
                          "High-Cut": get_value(f"{comp}_lp")},
                         late_trigger=utils.vint(
                             metadata.get("late_triggered_flag_01", ""),
                             "late_triggered_flag_01"))

    @abc.abstractmethod
    def _get_nodal_planes(self, metadata, sof):
        """
        Returns the two nodal planes (the second one is None if not available).
        """

    @abc.abstractmethod
    def _get_vs30(self, metadata):
        """
        Returns the vs30 (None if missing) and if this is a measured value.
        """

    @abc.abstractmethod
    def _get_usable_periods(self, metadata, xcomp, ycomp):
        """
        Returns the shortest and longest usable periods of the horizontal
        components (each None if missing).
        """

    def _get_vertical_usable_period(self, metadata, vertical):
        """
        Returns the longest usable period of the vertical component (None if
        missing).
        """
        return get_longest_usable_period(vertical)
