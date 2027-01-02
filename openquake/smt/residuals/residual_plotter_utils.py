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
Module managing residual plotting data.
"""
import numpy as np
import pandas as pd

from openquake.smt.residuals.gmpe_residuals import get_residual_units


# Parameter of the context, label of the x-axis and width of the bins of the
# mean residuals for each variable (the distance type is set by the user)
SCATTER_VARIABLES = {
    'magnitude': ("mag", "Magnitude (Mw)", 0.25),
    'depth': ("hypo_depth", "Hypocentral Depth (km)", 5),
    'vs30': ("vs30", "Vs30 (m/s)", 100),
    'distance': (None, "{} (km)", 10)
    }


def _get_residual_label(residuals, imt):
    """
    Return the axis label of the residuals (Z if normalised by the GMPE's sigma).
    """
    if residuals.normalise:
        return "Z (%s)" % imt
    return "Residual (%s, %s)" % (imt, get_residual_units(residuals.normalise))


def _get_residuals_density_distribution(residuals, gmpe, imt, bin_width=0.5):
    """
    Returns the density distribution of the given gmpe and imt.

    :param residuals: instance of :class:
        openquake.smt.residuals.gmpe_residuals.Residuals
    :param gmpe: (string) the gmpe/gsim
    :param imt: (string) the intensity measure type

    :return: a dict mapping each residual type (string, e.g. 'Intra event') to
        a dict with the keys 'x' (lower edge of each bin), 'y', 'xlabel' and
        'ylabel' representing the plot data, and the keys 'mean' and 'stddev'
        representing the mean and standard deviation of the residuals
    """
    statistics = residuals.get_residual_statistics_for(gmpe, imt)
    plot_data = {}
    data = residuals.residuals[gmpe][imt]

    for res_type in data:
        vals, bins = _get_histogram_data(data[res_type], bin_width=bin_width)
        plot_data[res_type] = {'x': bins[:-1],
                               'y': vals,
                               'mean': statistics[res_type]["Mean"],
                               'stddev': statistics[res_type]["Std Dev"],
                               'xlabel': _get_residual_label(residuals, imt),
                               'ylabel': "Probability Density"}

    return plot_data


def _get_histogram_data(data, bin_width=0.5):
    """
    Returns the histogram (density of each bin) and the edges of the bins.
    """
    # Ignore nans otherwise max and min can raise
    bins = np.arange(
        np.floor(np.nanmin(data)),
        np.ceil(np.nanmax(data)) + bin_width,
        bin_width
        )
    
    vals = np.histogram(data[np.isfinite(data)], bins, density=True)[0]

    return vals, bins


def _get_ctx_vals(ctx, imt, param):
    """
    Return the value of the given parameter for each of the records of an event
    which are retained for the given imt (event parameters e.g. magnitude are
    the same for each record).
    """
    vals = np.broadcast_to(getattr(ctx["Ctx"], param), len(ctx["Ctx"].repi))

    return vals[ctx["Retained"][imt]]


def _get_scatter_vals(residuals, imt, res_type, param):
    """
    Return the value of the given parameter for each of the residuals (one
    per event for the inter-event residuals, and otherwise one per record).
    """
    if res_type == "Inter event":
        return np.array([getattr(ctx["Ctx"], param) for ctx in residuals.contexts])

    return np.concatenate([_get_ctx_vals(ctx, imt, param) for ctx in residuals.contexts])


def get_scatter_data(residuals, gmpe, imt, var, distance_type="rrup"):
    """
    Returns the residuals of the given gmpe and imt (y-axis) vs. the given
    explanatory variable (x-axis).

    :param residuals: instance of :class:
        openquake.smt.residuals.gmpe_residuals.Residuals
    :param gmpe: (string) the gmpe/gsim
    :param imt: (string) the intensity measure type
    :param var: (string) the variable: magnitude, depth, vs30 or distance
    :param distance_type: (string) the distance type (only used if the
        variable is the distance)

    :return: a dict mapping each residual type (e.g. 'Intra event') to a dict
        with the keys 'x', 'y', 'xlabel' and 'ylabel' representing the plot
        data, and the keys 'bin_midpoints' and 'mean_res' representing the
        mean residual within bins of the x values
    """
    param, xlabel, bin_width = SCATTER_VARIABLES[var]
    if var == "distance":
        param, xlabel = distance_type, xlabel.format(distance_type)
    binned = bin_res_wrt_var(residuals, gmpe, imt, param, bin_width)

    plot_data = {}
    for res_type, res in residuals.residuals[gmpe][imt].items():

        # Inter-event residual (tau) is a per-event quantity, so it has no
        # dependence on per-record explanatory variables (distance, vs30).
        if var in ("distance", "vs30") and res_type == "Inter event":
            continue

        plot_data[res_type] = {'x': _get_scatter_vals(residuals, imt, res_type, param),
                               'y': res,
                               'xlabel': xlabel,
                               'ylabel': _get_residual_label(residuals, imt),
                               'bin_midpoints': binned.x_data,
                               'mean_res': binned[res_type]}

    return plot_data


def _get_residual_means_and_stds(residuals, imts, missing=np.nan):
    """
    Get a dataframe per residual type with the mean and sigma of the
    distributions of residuals for each gmpe and each of the given imts.

    :param missing: Value assigned to the inter-event and intra-event if the
        gmpe only has total sigma
    """
    # Get all residuals for all GMPEs at the IMTs in a dict
    stats = {(gmpe, imt): residuals.get_residual_statistics_for(gmpe, imt)
             for gmpe in residuals.gmpe_list for imt in imts}

    # Now get into dataframes
    dummy_values = {'Mean': missing, 'Std Dev': missing}
    return {res_type: pd.DataFrame({key: vals.get(res_type, dummy_values)
                                    for key, vals in stats.items()})
            for res_type in ['Total', 'Inter event', 'Intra event']}


def get_bin_edges(vals, bin_width):
    """
    Get the edges of the bins of the given values. The last bin is extended to
    the maximum value, so it can be up to twice as wide as the other bins.
    """
    vmin, vmax = np.min(vals), np.max(vals)
    if vmin == vmax:
        # Single unique value e.g. single-event dataset binned by magnitude
        return np.array([vmin - bin_width / 2, vmax + bin_width / 2])
    edges = np.arange(vmin, vmax, bin_width)
    if len(edges) < 2: # Range narrower than one bin width
        return np.array([vmin, vmax])
    edges[-1] = vmax

    return edges


def get_res_df(residuals, gmpe, imt, param):
    """
    Return a dataframe with the total, inter-event and intra-event
    residuals w.r.t. the parameter of interest for plotting. There is
    one row per record, but the inter-event residual of each event is
    only given once (NaN for the other records of the event).
    """
    df = pd.DataFrame({
        "vals": _get_scatter_vals(residuals, imt, "Total", param),
        **{res_type: np.concatenate([ctx["Residual"][gmpe][imt][res_type]
                                     for ctx in residuals.contexts])
           for res_type in residuals.types[gmpe][imt]}})
    if "Inter event" in df:
        is_first = np.concatenate([np.arange(len(ctx["Retained"][imt])) == 0
                                   for ctx in residuals.contexts])
        df.loc[~is_first, "Inter event"] = np.nan

    return df


def bin_res_wrt_var(residuals, gmpe, imt, param, bin_width):
    """
    Compute mean total, inter-event and intra-event residual within bins
    for a given explanatory variable. These binned residuals are plotted
    within the scatter plots of residuals (y-axis) w.r.t. the given
    explanatory var (x-axis). They are nan for a bin without residuals.

    :param param: Parameter of the contexts which residuals are plotted against
    :param bin_width: Width of each bin
    """
    # Get residuals and the variable (per record) in a dataframe
    df = get_res_df(residuals, gmpe, imt, param)

    # Get the bin of each record. Half-open intervals [lower, upper)
    # prevent boundary values from being double-counted; the last bin
    # uses [lower, upper] so that the maximum value is still included
    edges = get_bin_edges(df.vals, bin_width)
    num_bins = len(edges) - 1
    bins = np.minimum(np.searchsorted(edges, df.vals, side='right'), num_bins) - 1

    # Get the mean per res assoc with each bin of the given var (NaNs are
    # ignored, so each event counts once for the inter-event)
    means = df.drop(columns="vals").groupby(bins).mean().reindex(range(num_bins))
    means.insert(0, "x_data", edges[:-1] + 0.5 * np.diff(edges))

    return means
