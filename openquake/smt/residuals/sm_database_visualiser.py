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
Tool for creating visualisation of database information.
"""
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from shapely.geometry import Point

from openquake.smt.utils import add_borders
from openquake.smt.residuals.sm_database import (EC8_VS30_BOUNDARIES,
                                                 NEHRP_VS30_BOUNDARIES)
from openquake.smt.residuals.sm_database_selector import SMRecordSelector


DISTANCES = {
    "repi": lambda rec: rec.distance.repi,
    "rhypo": lambda rec: rec.distance.rhypo,
    "rjb": lambda rec: rec.distance.rjb,
    "rrup": lambda rec: rec.distance.rrup,
    "rx": lambda rec: rec.distance.r_x
}

DISTANCE_LABEL = {
    "repi": "Epicentral Distance (km)",
    "rhypo": "Hypocentral Distance (km)",
    "rjb": "Joyner-Boore Distance (km)",
    "rrup": "Rupture Distance (km)",
    "rx": "R-x Distance (km)"
}

# Vs30 boundaries of the site classes in each classification
SITE_BOUNDS = {"NEHRP": NEHRP_VS30_BOUNDARIES, "EC8": EC8_VS30_BOUNDARIES}


def get_eq_and_st_coordinates(db1):
    """
    From the strong motion database, returns arrays of the longitudes and
    latitudes of the events and stations (without the duplicates).
    """
    eqs = dict.fromkeys((rec.event.longitude, rec.event.latitude) for rec in db1.records)
    sts = dict.fromkeys((rec.site.longitude, rec.site.latitude) for rec in db1.records)

    return *np.transpose(list(eqs)), *np.transpose(list(sts))


def get_distances(db1, dist_type):
    """
    From the strong motion database, returns an array of the distance of each
    record. A missing rjb, rrup or rx is computed from the finite rupture of the
    event, as done when computing the residuals (a missing repi or rhypo is nan).
    """
    dists = [DISTANCES[dist_type](record) for record in db1.records]
    if None in dists and dist_type in ("rjb", "rrup", "rx"):
        by_record = {}
        for context, (_, records) in zip(
                db1.get_contexts(), db1.get_event_and_records()):
            by_record.update(
                zip(map(id, records), getattr(context["Ctx"], dist_type)))
        dists = [by_record[id(record)] for record in db1.records]

    return np.array(dists, dtype=float) # Converts Nones to nans


def set_mag_dist_axes(dist_type):
    """
    Set the scale and label of the distance axis, the label of the magnitude
    axis and the grid. A linear scale is used for rx because it is negative on
    the footwall.
    """
    plt.xscale('linear' if dist_type == "rx" else 'log')
    plt.xlabel(DISTANCE_LABEL[dist_type], fontsize=14)
    plt.ylabel("Magnitude", fontsize=14)
    plt.grid()


def get_mags_dists_vs30s(db1, dist_type):
    """
    From the strong motion database, returns arrays of the magnitude,
    distance (see get_distances) and Vs30 of each record. The rjb and rrup
    values are at least 0.1 km as they are plotted on a log axis.
    """
    mags = np.array([record.event.magnitude.value for record in db1.records])
    vs30s = np.array([record.site.vs30 for record in db1.records])
    dists = get_distances(db1, dist_type)
    if dist_type in ("rjb", "rrup"):
        dists = np.maximum(dists, 0.1)

    return mags, dists, vs30s


def db_mag_dist_vs30(db1, dist_type, filename):
    """
    Creates a plot of magnitude versus distance for a strong
    motion database. The records are coloured by their Vs30.
    """
    mags, dists, vs30s = get_mags_dists_vs30s(db1, dist_type)
    norm_vs30 = mcolors.Normalize(np.min(vs30s), np.max(vs30s))
    cmap_vs30 = plt.get_cmap('plasma')
    plt.figure()
    sc = plt.scatter(dists, mags, c=vs30s, cmap=cmap_vs30, norm=norm_vs30,
                     edgecolors='k', linewidths=0.5)
    set_mag_dist_axes(dist_type)
    plt.colorbar(sc).set_label('Vs30 (m/s)', fontsize=14)
    plt.savefig(filename)
    plt.close()


def db_geographical_coverage(db1, filename):
    """
    Creates a map of the event epicenters and the station locations
    for a strong motion database.
    """
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)
    eq_lons, eq_lats, st_lons, st_lats = get_eq_and_st_coordinates(db1)
    stations = gpd.GeoDataFrame(
        geometry=[Point(xy) for xy in zip(st_lons, st_lats)], crs="EPSG:4326")
    events = gpd.GeoDataFrame(
        geometry=[Point(xy) for xy in zip(eq_lons, eq_lats)], crs="EPSG:4326")
    stations.plot(ax=ax, marker='^', color='g', label='Station locations')
    events.plot(ax=ax, marker='*', color='r', label='Event epicenters')
    lons = np.concatenate([eq_lons, st_lons])
    lats = np.concatenate([eq_lats, st_lats])
    ax.set_xlim(np.floor(np.min(lons)-0.25), np.ceil(np.max(lons))+0.25)
    ax.set_ylim(np.floor(np.min(lats)-0.25), np.ceil(np.max(lats))+0.25)
    add_borders(ax)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.legend()
    plt.savefig(filename)
    plt.close()


def _site_selection(db1, site_class, classifier):
    """
    Select records within the Vs30 range of a particular site class.
    """
    lower, upper = SITE_BOUNDS[classifier][site_class]

    return [iloc for iloc, rec in enumerate(db1.records)
            if lower <= rec.site.vs30 < upper]


def _plot_mag_dist_by_group(groups, dist_type, title, filename, ncol=1):
    """
    Plot magnitude versus distance with a different colour for each of the
    given groups (pairs of the label and the database of each one).
    """
    plt.figure()
    for label, group in groups:
        mags, dists, _ = get_mags_dists_vs30s(group, dist_type)
        plt.plot(dists, mags, "o", mec='k', mew=0.5, label=label)
    set_mag_dist_axes(dist_type)
    plt.legend(ncol=ncol, loc="lower right", numpoints=1)
    plt.title(title, fontsize=18)
    plt.savefig(filename)
    plt.close()


def db_mag_dist_vs30_by_site(db1,
                             dist_type,
                             filename,
                             classification="NEHRP"):
    """
    Plot magnitude-distance comparison by NEHRP or Eurocode 8 (EC8)
    site class.
    """
    if classification not in SITE_BOUNDS:
        raise ValueError("Unrecognised Site Classifier!")
    selector = SMRecordSelector(db1)
    groups = []
    for site_class in SITE_BOUNDS[classification]:
        site_idx = _site_selection(db1, site_class, classification)
        if site_idx:
            groups.append(("Site Class %s" % site_class,
                           selector.select_records(site_idx, as_db=True)))
    _plot_mag_dist_by_group(
        groups, dist_type, "Magnitude vs Distance (by %s Site Class)" % classification,
        filename, ncol=2)


def db_mag_dist_vs30_by_trt(db1, dist_type, filename):
    """
    Plot magnitude-distance comparison by tectonic region.
    """
    selector = SMRecordSelector(db1)
    groups = [(trt or "Unknown", selector.select_trt_type(trt, as_db=True))
              for trt in dict.fromkeys(rec.event.tectonic_region for rec in db1.records)]
    _plot_mag_dist_by_group(
        groups, dist_type, "Magnitude vs Distance by TRT", filename)
