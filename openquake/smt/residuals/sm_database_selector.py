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
Strong motion record selection tools.
"""
import numpy as np
from datetime import datetime

from openquake.hazardlib.geo.mesh import Mesh
from openquake.hazardlib.geo.point import Point
from openquake.hazardlib.geo.polygon import Polygon
from openquake.smt.residuals.sm_database import GroundMotionDatabase


class SMRecordSelector(object):
    """
    General class to hold methods for selecting and querying a strong
    motion database.
    """
    def __init__(self, database):
        self.database = database
        self.record_ids = [record.id for record in self.database.records]
        self.event_ids = self.database._get_event_id_list()
        self.site_ids = [record.site.id for record in self.database.records]

    def _select(self, condition, as_db):
        """
        Selects the records for which the given function returns True.
        """
        return self.select_records([iloc for iloc, record in enumerate(
            self.database.records) if condition(record)], as_db)

    def _get_mesh(self, attribute, depths=False):
        """
        Returns a mesh of the location of the site or event of each record.
        """
        locs = [getattr(record, attribute) for record in self.database.records]

        return Mesh(np.array([loc.longitude for loc in locs]),
                    np.array([loc.latitude for loc in locs]),
                    np.array([loc.depth for loc in locs]) if depths else None)

    def select_records(self, idx, as_db=False):
        """
        Selects records from a list of pointers.
        :param list idx:
            List of pointers to selected records
        :param bool as_db:
            Returns the selection as an instance of :class:
            GroundMotionDatabase (True) or as a list of selected records
            (False)
        """
        selected_records = [self.database.records[iloc] for iloc in idx]
        if as_db:
            # Returns the selection as a new instance of the database class
            if len(selected_records) == 0:
                return None
            else:
                return GroundMotionDatabase(self.database.id,
                                            self.database.name,
                                            self.database.directory,
                                            selected_records)
        else:
            return selected_records 

    def select_from_record_id(self, record_id):
        """
        Selects a record according to its waveform id.
        """
        if record_id in self.record_ids:
            return self.database.records[self.record_ids.index(record_id)]
        else:
            raise ValueError(
                "Record {:s} is not in database".format(record_id))

    def select_from_record_ids(self, record_ids, as_db=False):
        """
        Selects records from a list of IDs.
        """
        for record_id in record_ids:
            if record_id not in self.record_ids:
                print("Record {:s} is not in database".format(record_id))
        return self._select(lambda record: record.id in record_ids, as_db)

    # Station based selections 
    def select_from_site_id(self, site_id, as_db=False):
        """
        Select records corresponding to a particular site ID.
        """
        return self._select(lambda record: record.site.id == site_id, as_db)

    def select_from_site_ids(self, site_ids, as_db=False):
        """
        Selects records corresponding to a set of site IDs.
        """
        for site_id in site_ids:
            if not site_id in self.site_ids:
                print("Site {:s} is not in database".format(site_id))
        return self._select(lambda record: record.site.id in site_ids, as_db)

    def select_by_site_attribute(self, attribute, value, as_db=False):
        """
        Select records corresponding to a particular site attribute.
        :param str attribute:
            Attribute name
        :param value:
            Value of the specific attribute
        """
        return self._select(
            lambda record: getattr(record.site, attribute) == value, as_db)

    def exclude_site_attribute(self, attribute, value, as_db=False):
        """
        Remove records that correspond to a particular site attribute.
        An example would be excluding sites with non-measured Vs30.
        :param str attribute:
            Attribute name
        :param value:
            Value of the specific attribute
        """
        return self._select(
            lambda record: getattr(record.site, attribute) != value, as_db)

    def select_within_vs30_range(self, lower_vs30=None, upper_vs30=None, as_db=False):
        """
        Select records within a given Vs30 range.
        :param float lower_vs30:
            Lowest Vs30 (m/s)
        :param float uper_vs30:
            Upper Vs30 (m/s)
        """
        if lower_vs30 is None:
            lower_vs30 = -np.inf
        if upper_vs30 is None:
            upper_vs30 = np.inf
        return self._select(
            lambda record: lower_vs30 <= record.site.vs30 <= upper_vs30, as_db)

    def select_stations_within_distance(self, location, distance, as_db=False):
        """
        Selects stations within a distance of a specified location.
        :param location:
            Location as instance of :class: openquake.hazardlib.geo.point.Point
        :param float distance:
            Distance (km)
        """
        assert isinstance(location, Point)
        is_close = location.closer_than(self._get_mesh("site"), distance)
        return self.select_records(np.flatnonzero(is_close), as_db)

    def exclude_stations_within_distance(self, location, distance, as_db=False):
        """
        Excludes stations within a distance of a specified location. For
        example stations in a basin that may be subject to site effects.
        :param location:
            Location as instance of :class: openquake.hazardlib.geo.point.Point
        :param float distance:
            Distance (km)
        """
        assert isinstance(location, Point)
        is_close = location.closer_than(self._get_mesh("site"), distance)
        return self.select_records(np.flatnonzero(~is_close), as_db)

    def select_stations_within_region(self, region, as_db=False):
        """
        Selects station inside of a specified region.
        :param region:
             Region as instance of :class:
             openquake.hazardlib.geo.polygon.Polygon
        """
        assert isinstance(region, Polygon)
        is_inside = region.intersects(self._get_mesh("site"))
        return self.select_records(np.flatnonzero(is_inside), as_db)

    def select_longest_usable_period(self, lup, as_db=False):
        """
        Selects records with a longest usable period >= lup.
        """
        return self._select(
            lambda record: record.average_lup and record.average_lup >= lup, as_db)

    def select_within_distance_range(self,
                                     distance_type,
                                     shortest=None,
                                     furthest=None,
                                     alternative=False,
                                     as_db=False):
        """
        Select records based on a distance range.
        :param str distance_type:
            Distance type (repi, rhypo, rjb, rrup, rx or ry0)
        :param float shortest:
            Shortest distance limit (default to -inf if None because rx is
            negative on the footwall)
        :param float furthest:
            Furthest distance limit (default to inf if None)
        :param tuple alternative:
            If no value is found for a given distance metric it is possible
            to specify an alternative distance metric and corresponding limits
            as a tuple of (distance_type, shortest, furthest)
        """
        def get_distance(record, dist_type):
            return getattr(
                record.distance, "r_x" if dist_type == "rx" else dist_type)

        idx = []
        if shortest is None:
            shortest = -np.inf
        if furthest is None:
            furthest = np.inf

        for iloc, record in enumerate(self.database.records):
            value = get_distance(record, distance_type)
            if value is not None:
                if (value >= shortest) and (value <= furthest):
                    idx.append(iloc)
                else:
                    continue
            elif alternative and isinstance(alternative, tuple):
                alt_value = get_distance(record, alternative[0])
                if (alt_value is not None and alt_value >= alternative[1]
                    and alt_value <= alternative[2]):
                    idx.append(iloc)
            else:
                print("Record {:s} is missing selected distance metric".format(
                      record.id))
        return self.select_records(idx, as_db)

    # Event-based selection
    def select_from_event_id(self, event_id, as_db=False):
        """
        Returns a set of records from a common event.
        """
        if not event_id in self.event_ids:
            raise ValueError("Event %s not found in database" % event_id)
        return self._select(lambda record: record.event.id == event_id, as_db)

    def select_from_event_ids(self, event_ids, as_db=False):
        """
        Returns records from events whose IDs are found in the list.
        """
        for event_id in event_ids:
            if not event_id in self.event_ids:
                print("Event {:s} not found in database".format(event_id))
        return self._select(lambda record: record.event.id in event_ids, as_db)

    def select_within_time(self, start_time=None, end_time=None, as_db=False):
        """
        Selects records within a specific time.
        :param start_time:
            Earliest time as instance of :class: datetime.datetime
        :param end_time:
            Latest time as instance of :class: datetime.datetime
        """
        if start_time:
            assert isinstance(start_time, datetime)
        else:
            start_time = datetime.min

        if end_time:
            assert isinstance(end_time, datetime)
        else:
            end_time = datetime.now()
        return self._select(
            lambda record: start_time <= record.event.datetime <= end_time, as_db)

    def select_within_depths(self, upper_depth=None, lower_depth=None, as_db=False):
        """
        Selects records corresponding to events within a specific depth range.
        :param float upper_depth:
            Upper event depth (km, default to -inf if None because the depth
            is negative above sea level)
        :param float lower_depth:
            Lower event depth (km)
        """
        if upper_depth is None:
            upper_depth = -np.inf
        if lower_depth is None:
            lower_depth = np.inf
        assert (lower_depth >= upper_depth)
        return self._select(
            lambda record: upper_depth <= record.event.depth <= lower_depth, as_db)

    def select_within_magnitude(self, lower=None, upper=None, as_db=False):
        """
        Select records corresponding to events within a magnitude range.
        :param float lower:
            Lower bound magnitude
        :param float upper:
            Upper bound magnitude
        """
        if lower is None:
            lower = -np.inf
        if upper is None:
            upper = np.inf
        assert (upper >= lower)
        return self._select(
            lambda record: lower <= record.event.magnitude.value <= upper, as_db)

    def select_mechanism_type(self, mechanism_type, as_db=False):
        """
        Select records based on event mechanism type.
        :param str mechanism_type:
            Mechanism type
        """
        return self._select(
            lambda record: record.event.mechanism.mechanism_type == mechanism_type, as_db)

    def select_trt_type(self, trt_type, as_db=False):
        """
        Select records based on tectonic region type.
        :param str trt_type:
            Tectonic Region
        """
        return self._select(lambda record: record.event.tectonic_region == trt_type, as_db)
    
    def select_epicentre_within_distance_from_point(self, location, distance, as_db=False):
        """
        Selects the records whose epicentres are a given distance from
        a point location.

        :param location:
            Location as instance of :class: openquake.hazardlib.geo.point.Point
        """
        assert isinstance(location, Point)
        is_close = location.closer_than(self._get_mesh("event"), distance)
        return self.select_records(np.flatnonzero(is_close), as_db)

    def select_epicentre_within_region(self, region, as_db=False):
        """
        Selects records from event inside the specified region.
        """
        assert isinstance(region, Polygon)
        is_inside = region.intersects(self._get_mesh("event"))
        return self.select_records(np.flatnonzero(is_inside), as_db)
    
    def select_backarc_forearc(self, forearc=True, as_db=False):
        """
        Select sites depending on whether they are backarc or forearc.
        """
        selected = self._select(
            lambda record: bool(record.site.backarc) != forearc, as_db)
        if not selected:
            print("No %s sites found in database" % ("forearc" if forearc else "backarc"))
            return None
        return selected

    def select_event_within_fault_distance(self, faults, distance, as_db=True):
        """
        Selects records whose hypocentres lie within a given distance of a
        fault or set of faults.

        :param list faults:
            Faults as a list of instances of 
            :class:`openquake.hazardlib.geo.SimpleFaultSurface`

        :param float distance:
            Distance (nearest distance to fault) (km) for selection
        """
        # Render record event locations to openquake.hazardlib.geo.Mesh
        db_mesh = self._get_mesh("event", depths=True)
        # Initially no event is allocated to any faults
        idx = np.zeros(len(self.database), dtype=int)
        for fault in faults:
            rrup = fault.get_min_distance(db_mesh)
            within_dist = rrup < distance
            # If within fault distance add 1 - no record of which fault is kept
            idx[within_dist] += 1
        # Find the events within the selected distance of any fault
        idx = idx > 0
        if np.any(idx):
            idx = np.where(idx)[0]
            return self.select_records(idx, as_db)
        else:
            return None

    def select_within_interface_distances(self,
                                          surfaces,
                                          sp_distance,
                                          sf_distance,
                                          crustal_thickness,
                                          as_db=True):
        """
        Selects records whose events are within a distance of a set of
        interfaces. A two-stage selection process is applied here. First
        the records within a distance of the surface projection of the
        interface are selected. From those then events within the proposed
        crustal thickness are discarded. In the second step those within
        the specified distance of the interface of are selected providing they
        are within the crust.

        :param list surfaces:
            Subduction interfaces as list of instances of SimpleFaultSurface
            or ComplexFautSurface
        :param float sp_distance:
            Distance from surface projection (km) for selection
        :param float sf_distance:
            Distance from interface (km) for selection
        :param float crustal_thickness:
            Thickness of crust
        """
        db_mesh = self._get_mesh("event", depths=True)
        idx = np.zeros(len(self.database), dtype=int)
        for surface in surfaces:
            # Get events within a distance of the surf proj but below crust
            rjb = surface.get_joyner_boore_distance(db_mesh)
            surf_idx = np.logical_and(rjb <= sp_distance,
                                      db_mesh.depths >= crustal_thickness)
            idx[surf_idx] += 1
            # Now find those events in the crust within a sf_distance of the fault
            rrup = surface.get_min_distance(db_mesh)
            sub_idx = np.logical_and(db_mesh.depths <= crustal_thickness,
                                     rrup <= sf_distance)
            idx[sub_idx] += 1
        idx = idx > 0
        if np.any(idx):
            idx = np.where(idx)[0]
            return self.select_records(idx, as_db)
        else:
            return None