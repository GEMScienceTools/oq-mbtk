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
    From the strong motion database, returns lists of latitudes and
    longitudes of the events and stations.
    """
    eq_coos, st_coos = [], []
    for record in db1.records:
        eq_coo = (record.event.longitude, record.event.latitude)
        st_coo = (record.site.longitude, record.site.latitude)
        if eq_coo not in eq_coos:
            eq_coos.append(eq_coo)
        if st_coo not in st_coos:
            st_coos.append(st_coo)
    e_lon, e_lat = [], []
    for eq in eq_coos:
        e_lon.append(eq[0])
        e_lat.append(eq[1])
    s_lon, s_lat = [], []
    for st in st_coos:
        s_lon.append(st[0])
        s_lat.append(st[1])

    return np.array(e_lon), np.array(e_lat), np.array(s_lon), np.array(s_lat)


def get_rx(db1):
    """
    From the strong motion database, returns a list of the rx of each record.
    A missing rx is computed from the finite rupture of the event, as done
    when computing the residuals.
    """
    rx = [DISTANCES["rx"](record) for record in db1.records]
    if None in rx:
        rx_by_record = {}
        for context, (_, records) in zip(
                db1.get_contexts(), db1.get_event_and_records()):
            rx_by_record.update(zip(map(id, records), context["Ctx"].rx))
        rx = [rx_by_record[id(record)] for record in db1.records]

    return rx


def set_distance_axis(dist_type):
    """
    Set the scale and label of the distance axis. A linear scale is used for
    rx because it is negative on the footwall.
    """
    plt.xscale('linear' if dist_type == "rx" else 'log')
    plt.xlabel(DISTANCE_LABEL[dist_type], fontsize=14)


def get_mags_dists_vs30s(db1, dist_type):
    """
    From the strong motion database, returns arrays of the magnitude,
    distance and Vs30 (nan if missing) of each record. The rjb and rrup
    values are at least 0.1 km as they are plotted on a log axis.
    """
    mags, dists, vs30s = [], [], []
    if dist_type == "rx":
        dists = get_rx(db1)
    for record in db1.records:
        mags.append(record.event.magnitude.value)
        vs30s.append(record.site.vs30)
        if dist_type == "rjb":
            rjb = DISTANCES[dist_type](record)
            if rjb is not None:
                dists.append(max(rjb, 0.1))
            else:
                dists.append(DISTANCES["repi"](record))
        elif dist_type == "rrup":
            rrup = DISTANCES[dist_type](record)
            if rrup is not None:
                dists.append(max(rrup, 0.1))
            else:
                dists.append(DISTANCES["rhypo"](record))
        elif dist_type != "rx":
            dists.append(DISTANCES[dist_type](record))

    # dtype=float converts Nones to nans
    return (np.array(mags, dtype=float),
            np.array(dists, dtype=float),
            np.array(vs30s, dtype=float))


def db_mag_dist_vs30(db1, dist_type, filename):
    """
    Creates a plot of magnitude verses distance for a strong
    motion database.

    Each record's Vs30 is colormapped.
    """
    mags, dists, vs30s = get_mags_dists_vs30s(db1, dist_type)
    norm_vs30 = mcolors.Normalize(np.nanmin(vs30s), np.nanmax(vs30s))
    cmap_vs30 = plt.get_cmap('plasma')
    plt.figure()
    sc = plt.scatter(dists, mags, c=vs30s, cmap=cmap_vs30, norm=norm_vs30,
                     edgecolors='k', linewidths=0.5)
    set_distance_axis(dist_type)
    plt.ylabel("Magnitude", fontsize=14)
    plt.colorbar(sc).set_label('Vs30 (m/s)', fontsize=14)
    plt.grid()
    plt.savefig(filename)
    plt.close()


def db_geographical_coverage(db1, filename):
    """
    Creates a plot of the locations of event hypocenters and station
    locations for a strong motion database.
    """
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)
    eq_lons, eq_lats, st_lons, st_lats = get_eq_and_st_coordinates(db1)
    stations = gpd.GeoDataFrame(
        geometry=[Point(xy) for xy in zip(st_lons, st_lats)], crs="EPSG:4326")
    events = gpd.GeoDataFrame(
        geometry=[Point(xy) for xy in zip(eq_lons, eq_lats)], crs="EPSG:4326")
    stations.plot(ax=ax, marker='^', color='g', label='Station locations')
    events.plot(ax=ax, marker='*', color='r', label='Event hypocenters')
    add_borders(ax)
    lons = np.concatenate([eq_lons, st_lons])
    lats = np.concatenate([eq_lats, st_lats])
    ax.set_xlim(np.floor(np.min(lons)-0.25), np.ceil(np.max(lons))+0.25)
    ax.set_ylim(np.floor(np.min(lats)-0.25), np.ceil(np.max(lats))+0.25)
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.legend()
    plt.savefig(filename)
    plt.close()


def _site_selection(db1, site_class, classifier):
    """
    Select records within a particular site class. The Vs30 is used for the
    records without a site class.
    """
    lower, upper = SITE_BOUNDS[classifier][site_class]
    idx = []
    for iloc, rec in enumerate(db1.records):
        rec_class = getattr(rec.site, classifier.lower())
        if rec_class:
            if rec_class == site_class:
                idx.append(iloc)
        elif rec.site.vs30 is not None and lower <= rec.site.vs30 < upper:
            idx.append(iloc)

    return idx


def db_mag_dist_vs30_by_site(db1,
                             dist_type,
                             filename,
                             classification="NEHRP"):
    """
    Plot magnitude-distance comparison by site NEHRP or Eurocode 8
    Site class.
    """ 
    if classification not in SITE_BOUNDS:
        raise ValueError("Unrecognised Site Classifier!")
    selector = SMRecordSelector(db1)
    plt.figure()
    total_idx = []
    for site_class in SITE_BOUNDS[classification]:
        site_idx = _site_selection(db1, site_class, classification)
        if site_idx:
            site_db = selector.select_records(site_idx, as_db=True)
            mags, dists, _ = get_mags_dists_vs30s(site_db, dist_type)
            plt.plot(dists, mags, "o", mec='k',
                     mew=0.5, label="Site Class %s" % site_class)
            total_idx.extend(site_idx)
    unclassified = sorted(set(range(len(db1))) - set(total_idx))
    if unclassified:
        site_db = selector.select_records(unclassified, as_db=True)
        mags, dists, _ = get_mags_dists_vs30s(site_db, dist_type)
        plt.plot(dists, mags, "o", mfc="None", mec='k',
                 mew=0.5, label="Unclassified", zorder=0)
    set_distance_axis(dist_type)
    plt.ylabel("Magnitude", fontsize=14)
    plt.grid()
    plt.legend(ncol=2,loc="lower right", numpoints=1)
    plt.title("Magnitude vs Distance (by %s Site Class)" % classification,
              fontsize=18)
    plt.savefig(filename)
    plt.close()


def db_mag_dist_vs30_by_trt(db1, dist_type, filename):
    """
    Plot magnitude-distance comparison by tectonic region.
    """
    trts=[]
    for i in db1.records:
        trts.append(i.event.tectonic_region)
    trt_types=list(set(trts))
    selector = SMRecordSelector(db1)
    plt.figure()
    for trt in trt_types:
        subdb = selector.select_trt_type(trt, as_db=True)
        mags, dists, _ = get_mags_dists_vs30s(subdb, dist_type)
        plt.plot(dists, mags, "o", mec='k', mew=0.5, label=trt)
    set_distance_axis(dist_type)
    plt.ylabel("Magnitude", fontsize=14)
    plt.title("Magnitude vs Distance by TRT", fontsize=18)
    plt.legend(loc='lower right', numpoints=1)
    plt.grid()
    plt.savefig(filename)
    plt.close()
