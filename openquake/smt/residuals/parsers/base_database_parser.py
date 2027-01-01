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
Abstract base class for a strong motion database reader.
"""
import os
import abc
import warnings


def get_longest_usable_period(xcomp, ycomp):
    """
    Returns the longest usable period (s) of the horizontal components, taken
    as 1 / the highest of their high-pass filter frequencies (as done for the
    GEM flatfile). Returns None if the filter frequencies are not available.
    """
    freqs = [comp.filter["Low-Cut"] for comp in (xcomp, ycomp)
             if comp.filter.get("Low-Cut")]

    return 1.0 / max(freqs) if freqs else None


class SMDatabaseReader(metaclass=abc.ABCMeta):
    """
    Abstract base class for strong motion database parser.
    """

    def __init__(self, db_id, db_name, input_files):
        """
        Instantiate and conduct folder checks
        """
        self.id = db_id
        self.name = db_name
        self.database = None
        self.input_files = input_files # Can be a single file, or a directory
                                       # depending on the parser (examine the
                                       # one you wish to use to contextually
                                       # understand this input argument more)

    @abc.abstractmethod
    def parse(self):
        """
        Parses the database
        """

    def parse_rows(self, rows, parse_ground_motion):
        """
        Adds the record within each row of a flatfile to the database. The rows
        with missing or invalid metadata are skipped, and the number of these is
        given in a warning with the reasons for the first five.

        :param rows: iterable of the rows of the flatfile (as dictionaries)
        :param parse_ground_motion: function which takes a row and its record
            and returns the record with the file of its intensity measures
        """
        skipped = []
        num_rows = 0
        for row in rows:
            num_rows += 1
            try:
                record = self._parse_record(row)
            except (KeyError, ValueError) as err:
                skipped.append(f"{row['event_id']}, {row['station_code']}: "
                               f"{type(err).__name__} {err}")
                continue
            self.database.records.append(parse_ground_motion(row, record))
            if ((num_rows - 1) % 100) == 0:
                print(f"Processed record {num_rows - 1} - {record.id}")

        if skipped:
            msg = (f"{len(skipped)} of the {num_rows} rows in the flatfile were "
                   f"skipped because of missing or invalid metadata:\n"
                   + "\n".join(skipped[:5]))
            if len(skipped) == num_rows:
                raise ValueError(msg)
            warnings.warn(msg, stacklevel=2)


class SMTimeSeriesReader(metaclass=abc.ABCMeta):
    """
    Abstract base class for a reader of a ground motion time series. Returns
    a dictionary containing basic time-history information for each component.
    """
    def __init__(self, input_files, units="cm/s/s"):
        """
        Instantiate and conduct folder checks.
        """
        # Missing files are None so that the order of the components is kept
        self.input_files = [
            fname if fname and os.path.exists(fname) else None
            for fname in input_files]
        self.time_step = None
        self.number_steps = None
        self.units = units
        self.metadata = None

    @abc.abstractmethod
    def parse_record(self):
        """
        Parse the strong motion record
        """


class SMSpectraReader(metaclass=abc.ABCMeta):
    """
    Abstract Base Class for a reader of a ground motion spectra record
    """
    def __init__(self, input_files):
        """
        Intantiate with basic file checks.
        """
        # Missing files are None so that the order of the components is kept
        self.input_files = [
            fname if fname and os.path.exists(fname) else None
            for fname in input_files]

    @abc.abstractmethod
    def parse_spectra(self):
        """
        Parses the spectra.
        """
