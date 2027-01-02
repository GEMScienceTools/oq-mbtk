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
Module with utility functions for generating trellis plots, response spectra,
hierarchical clustering plots, Sammon maps and Euclidean distance matrix plots.
"""
import os
import re
import numpy as np
import pandas as pd
from matplotlib import pyplot
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist, squareform

from openquake.hazardlib.imt import PGA, SA
from openquake.smt.comparison.sammons import sammon
from openquake.smt.utils import (clean_gmm_label,
                                 remove_note,
                                 COLORS,
                                 GEM_FF_MAPPINGS,
                                 MISSING)
from openquake.smt.comparison.utils_gmpes import (DIST_TYPES,
                                                  att_curves,
                                                  get_imtl_unit,
                                                  get_rup_pars,
                                                  gmpe_check,
                                                  is_ln_imt,
                                                  to_linear)


# Periods used in spectra plotting (truncated based on max_period in config)
PERIODS = [PGA(), SA(0.025), SA(0.04), SA(0.05), SA(0.07), SA(0.1), SA(0.15),
           SA(0.2), SA(0.25), SA(0.3), SA(0.35), SA(0.4), SA(0.45), SA(0.5),
           SA(0.6), SA(0.7), SA(0.8), SA(0.9), SA(1.0), SA(1.1), SA(1.2), SA(1.3),
           SA(1.4), SA(1.5), SA(1.6), SA(1.7), SA(1.8), SA(1.9), SA(2.0), SA(2.2),
           SA(2.4), SA(2.6), SA(2.8), SA(3.0), SA(3.2), SA(3.4), SA(3.6), SA(3.8),
           SA(4.0), SA(4.5), SA(5.0), SA(5.5), SA(6.0), SA(6.5), SA(7.0), SA(7.5),
           SA(8.0), SA(8.5), SA(9.0), SA(9.5), SA(10.0)]

# Max R for attenuation curves interpolated to get spectra - this
# ensures we are always within interp range up to about requested
# distance of 2000 km
SPECTRA_RMAX = 2000

# Title and number of sigmas from the median of each percentile of the
# predictions used in the Sammon maps, clusters and distance matrices
PERCENTILES = {'median': ('median', 0),
               '84th_perc': ('84th percentile', 1),
               '16th_perc': ('16th percentile', -1)}

# Filtering params for plotting observations against GMPEs
MAG_LIM = 0.25 # Mw
DEP_LIM = 15 # km
VS30_LIM = 150 # m/s
DIST_LIM_LOW = 5 # km (near-source distance window)
DIST_LIM_MID = 10 # km (intermediate distance window)
DIST_LIM_MAX = 20 # km (far-source distance window)


### Main Plotting Functions ###
def plot_trellis_util(config, output_directory, obs_data_fname):
    """
    Generate trellis plots for given run configuration.
    """
    # Load observed data if provided
    data = None if obs_data_fname is None else load_flatfile(obs_data_fname)
    any_obs = False

    # Get lt weights and the colours
    lt_weights = get_lt_weights(config)
    colors = get_colors(config.custom_color_flag, config.custom_color_list)

    # Get attenuation curves of each GMM for each scenario (for all IMTs at once)
    gmms = [config.get_gsim(gmpe) for gmpe in config.gmpes_list]
    scenarios = get_scenarios(config)
    curves = [[get_curves(config, gmm, scenario, config.imt_list, config.maxR)
               for gmm in gmms] for scenario in scenarios]
    check_imts(config.imt_list, [res for per_gmm in curves for res in per_gmm],
               "None of the GMPEs specified for the trellis plots support")

    # Plot attenuation curves
    store_per_imt, store_per_lt = {}, {} # For exporting gmm att curves
    fig = pyplot.figure(figsize=(len(config.mag_list)*5, len(config.imt_list)*4))
    max_pred, min_pred, axs = [], [], []
    for i, imt in enumerate(config.imt_list):
        unit = get_imtl_unit(imt)
        store_per_imt[imt] = {}
        for m, scenario in enumerate(scenarios):
            scenario_key = get_scenario_key(config, scenario)

            # Add the axis
            ax = fig.add_subplot(len(config.imt_list), len(config.mag_list), m+1+i*len(config.mag_list))
            if is_ln_imt(imt): # Macroseismic intensities have their own ylims
                axs.append(ax)

            # Per GMPE get attenuation curves
            lt_vals = {lt: [] for lt in lt_weights}
            store_per_gmpe = {}
            for g, gmpe in enumerate(config.gmpes_list):

                # Get the mean and the mean plus/minus sigma
                r_vals, preds = curves[m][g]
                mean, std = preds[imt]
                branches = {'median': mean}
                if config.nstd > 0:
                    branches['median plus sigma'] = mean + config.nstd*std
                    branches['median minus sigma'] = mean - config.nstd*std

                # For managing ylim
                if is_ln_imt(imt):
                    max_pred.append(np.exp(np.max(list(branches.values()))))
                    min_pred.append(np.exp(np.min(list(branches.values()))))

                # Plot predictions and store them
                linear = {f'{branch} ({unit})': to_linear(vals, imt)
                          for branch, vals in branches.items()}
                store_per_gmpe[gmpe] = {**linear, 'sigma (ln)': std}
                if is_plotted(gmpe):
                    plot_branches(ax, r_vals, list(linear.values()), linestyle='-',
                                  color=colors[g % len(colors)], label=clean_gmm_label(gmpe))

                # Get the lt weighted predictions (in the units provided by the GMPE)
                for lt, weights in lt_weights.items():
                    wt = get_lt_weight(weights, gmpe, imt)
                    if wt > 0: # A GMM without weight might not support the IMT
                        lt_vals[lt].append({branch: vals*wt for branch, vals in branches.items()})

            # Update plots
            format_axes(ax, config, i, m, r_vals, f'{imt} ({unit})', 16, 16)
            if is_ln_imt(imt):
                ax.loglog()
            else: # Macroseismic intensities are plotted on a linear axis
                ax.semilogx()

            # Plot logic trees if specified and also store
            for lt, per_gmm in lt_vals.items():
                if not per_gmm:
                    continue
                linear = {f'{branch} ({unit})': to_linear(sum(vals[branch] for vals in per_gmm), imt)
                          for branch in branches}
                plot_branches(ax, r_vals, list(linear.values()), linestyle='--',
                              color=config.lt_mapping[lt]['col'],
                              label=config.lt_mapping[lt]['label'], zorder=100)
                for branch, vals in linear.items():
                    store_per_lt.setdefault(lt, {}).setdefault(
                        branch, {})[f'IMT = {imt}, {scenario_key}'] = vals

            # Add the distance values to each scenario
            store_per_gmpe[f'{config.dist_type} (km)'] = np.where(
                r_vals < 1E-09, 0, r_vals) # Precision issue for repi and rhypo
            store_per_imt[imt][scenario_key] = store_per_gmpe

            # Add grid
            ax.grid(axis='both', which='both', alpha=0.5)

            # Plot the appropriate data too if required/any retrieved
            if data is not None:
                subset = filter_flatfile_trellis(
                    data, imt, *scenario[:2], config.vs30, config.dist_type)
                if len(subset):
                    any_obs = True
                    ax.scatter(x=subset[GEM_FF_MAPPINGS[config.dist_type]],
                               y=subset[GEM_FF_MAPPINGS[imt]["col"]],
                               color="k", marker="x", zorder=0)

    # Finalise plots
    if np.any(np.isfinite(max_pred)):
        maxy = np.nanmax(max_pred) # nan if a GMM does not support an IMT
        miny = np.nanmin(min_pred)
        for log_ax in axs: log_ax.set_ylim(miny, 2*maxy) # Small buffer in log-space
    if any_obs:
        # If any suitable data plotted add to legend
        ax.scatter([], [], color='k', marker='x', label='Flatfile Data')
    save_curves(ax, os.path.join(output_directory, 'TrellisPlots.png'))

    # Store all the curves
    return {f'vs30 = {config.vs30} m/s, GMM sigma epsilon = {config.nstd}': {
        'gmm att curves per imt-mag': store_per_imt,
        'gmc logic tree curves per imt-mag': store_per_lt}}


def plot_spectra_util(config, output_directory, obs_spectra_fname, obs_data_fname):
    """
    Plot response spectra for given run configuration. Can also plot an
    observed spectrum and the corresponding predictions by the specified
    GMPEs.
    """
    # Check distances have been provided in the input TOML
    if len(config.dist_list) < 1:
        raise ValueError("Response spectra have been requested but no distance "
                         "intervals have been specified in the input toml.")

    # If obs spectra csv provided load the data
    max_period = config.max_period
    obs_spectra, eq_id, st_id = None, None, None
    if obs_spectra_fname is not None:
        obs_spectra, obs_max_period, eq_id, st_id = load_obs_spectra(obs_spectra_fname)
        max_period = min(max_period, obs_max_period)

    # Load observed data if provided
    data = None if obs_data_fname is None else load_flatfile(obs_data_fname)
    any_obs = False

    # Truncate periods to max_period (or to that of the obs spectra if shorter)
    imt_list = [imt for imt in PERIODS if imt.period <= max_period]
    periods = np.array([imt.period for imt in imt_list])

    # Get gmc lt weights
    gmc_weights = get_lt_weights(config)

    # Get the spectra of each GMM for each scenario (for all distances at once)
    gmms = [config.get_gsim(gmpe) for gmpe in config.gmpes_list]
    scenarios = get_scenarios(config)
    spectra = [[get_spectra(config, gmm, scenario, imt_list) for gmm in gmms]
               for scenario in scenarios]

    # Get colours and make the figure
    colors = get_colors(config.custom_color_flag, config.custom_color_list)
    fig = pyplot.figure(figsize=(len(config.mag_list)*5, len(config.dist_list)*4))

    # Set dicts to store values
    lt_vals = {
        # Keys for weighted GMM branches to compute LTs with
        **{key: {lt: {gmm: {} for gmm in gmc_weights[lt] or {}} for lt in gmc_weights}
           for key in ['med_wei', 'add_wei', 'min_wei']},
        # Keys for aggregated gmm LTs
        **{lt: {} for lt in gmc_weights},
        # Keys for non-weighted individual gmms
        **{key: {gmm: {} for gmm in config.gmpes_list} for key in ['med', 'add', 'min']},
        # Useful info when exporting
        'periods': periods,
        'nstd': config.nstd
        }

    # Plot the data
    for d, dist in enumerate(config.dist_list):
        for m, (mag, depth_g, ztor_g) in enumerate(scenarios):

            ax = fig.add_subplot(
                len(config.dist_list), len(config.mag_list), m+1+d*len(config.mag_list))

            # Scenario key
            sk = f"{config.dist_type}={dist}km, Mw={mag}, depth={depth_g}km, vs30={config.vs30}m/s"
            if ztor_g is not None:
                sk += f", ztor={ztor_g}km"

            # Iterate over the GMMs
            for g, gmpe in enumerate(config.gmpes_list):

                # Get the median spectrum and median plus/minus sigma
                col = colors[g % len(colors)]
                mean, std = spectra[m][g][0][d], spectra[m][g][1][d]
                rs_50p = np.exp(mean)
                rs_ps = np.exp(mean + config.nstd*std)
                rs_ms = np.exp(mean - config.nstd*std)

                # Plot individual GMPEs. Drop periods where the GMM did not
                # return a value (NaN placeholder from att_curves when the IMT
                # is outside the GMM's coefficient table) so the line connects
                # across the gap instead of leaving isolated points invisible.
                if is_plotted(gmpe):
                    valid = ~np.isnan(rs_50p)
                    ax.plot(periods[valid],
                            rs_50p[valid],
                            color=col,
                            linewidth=2,
                            linestyle='-',
                            label=clean_gmm_label(gmpe),
                            zorder=1)
                    if config.nstd > 0:
                        ax.plot(periods[valid], rs_ps[valid],
                                color=col, linewidth=0.75, linestyle='-.')
                        ax.plot(periods[valid], rs_ms[valid],
                                color=col, linewidth=0.75, linestyle='-.')

                # Weight the predictions using logic tree weights
                gmc_vals = spectra_data(gmpe,
                                        config.nstd,
                                        gmc_weights,
                                        rs_50p,
                                        rs_ps,
                                        rs_ms,
                                        imt_list,
                                        lt_vals,
                                        sk)

                # Plot obs spectra if required
                plot_obs_spectra(ax,
                                 obs_spectra,
                                 g,
                                 config.gmpes_list,
                                 config.mag_list,
                                 config.depth_list,
                                 config.dist_list,
                                 config.dist_type,
                                 config.vs30,
                                 eq_id,
                                 st_id)

            # Update plots
            update_spectra_plots(
                ax, mag, depth_g, dist, config.vs30, d, m, config.dist_list, config.dist_type)

            # Plot logic trees if required
            for key_gmc in gmc_weights:
                if gmc_weights[key_gmc] is not None:
                    lt_vals[key_gmc][sk] = spectra_logic_trees(config,
                                                               ax,
                                                               config.nstd,
                                                               periods,
                                                               key_gmc,
                                                               gmc_vals[key_gmc],
                                                               sk)

            # Plot the appropriate data too if required/any retrieved
            if data is not None:
                for obs_periods, obs_vals in filter_flatfile_spectra(
                        data, imt_list, mag, depth_g, config.vs30, dist, config.dist_type):
                    any_obs = True
                    ax.plot(obs_periods, obs_vals, color='k', linewidth=1.5)

            # Add grid and set xlims
            ax.set_xlim(min(periods), max(periods))
            ax.grid(True)
            if config.nstd > 0 or data is not None:
                ax.semilogy()

    # Finalise the plots and save fig
    if len(config.mag_list) * len(config.dist_list) == 1:
        bbox_coo = (1.1, 0.5)
        fs = '10'
    else:
        bbox_coo = (1.1, 1.05)
        fs = '16'
    if any_obs:
        # If any suitable data plotted add to legend
        ax.plot([], [], color='k', linewidth=1.5, label='Flatfile Spectra')
    out = os.path.join(output_directory, 'ResponseSpectra.png')
    ax.legend(loc="center left", bbox_to_anchor=bbox_coo, fontsize=fs)
    fig.align_ylabels()
    fig.savefig(out, bbox_inches='tight', dpi=200, pad_inches=0.2)
    pyplot.close()

    return lt_vals


def plot_ratios_util(config, output_directory):
    """
    Generate ratio (GMPE median attenuation/baseline GMPE
    median attenuation) plots for given run configuration.

    NOTE: The ratios of any specified GMC logic trees against
    the baseline GMM are not computed/plotted. GMMs for which only
    the logic tree is to be plotted are therefore left out.
    """
    # Get the GMMs, except if only the logic tree of a GMM is to be plotted
    gmms = {g: config.get_gsim(gmpe) for g, gmpe in enumerate(config.gmpes_list)
            if is_plotted(gmpe)}
    if not gmms:
        raise ValueError("There are no GMPEs to plot the ratios of because "
                         "only the plotting of logic trees is requested.")

    # Get attenuation curves for each scenario (for all IMTs at once)
    scenarios = get_scenarios(config)
    baseline = gmpe_check(config.baseline_gmm)
    b_curves = [get_curves(config, baseline, scenario, config.imt_list, config.maxR)
                for scenario in scenarios]
    check_imts(config.imt_list, b_curves,
               "The baseline GMPE specified for the ratio plots does not support")
    curves = [{g: get_curves(config, gmm, scenario, config.imt_list, config.maxR)
               for g, gmm in gmms.items()} for scenario in scenarios]
    check_imts(config.imt_list, [res for per_gmm in curves for res in per_gmm.values()],
               "None of the GMPEs specified for the ratio plots support")

    # Compute ratio curves
    colors = get_colors(config.custom_color_flag, config.custom_color_list)
    fig = pyplot.figure(figsize=(len(config.mag_list)*5, len(config.imt_list)*4))
    ratio_store, axs = [], []
    for i, imt in enumerate(config.imt_list):
        for m in range(len(scenarios)):
            ax = fig.add_subplot(len(config.imt_list), len(config.mag_list), m+1+i*len(config.mag_list))
            axs.append(ax)

            # Plot GMM/baseline for each GMM
            b_mean = b_curves[m][1][imt][0]
            for g, (r_vals, preds) in curves[m].items():
                ratio = to_linear(preds[imt][0], imt)/to_linear(b_mean, imt)
                ratio_store.append(ratio)
                ax.semilogy(r_vals,
                            ratio,
                            color=colors[g % len(colors)],
                            linewidth=2,
                            linestyle='-',
                            label=clean_gmm_label(config.gmpes_list[g]))

            # Update plots
            format_axes(ax, config, i, m, r_vals, f'GMM/baseline for {imt}', 12, 14)
            ax.grid(axis='both', which='both', alpha=0.5)

    # Finalise plots
    for ax in axs: ax.set_ylim(1/2*np.nanmin(ratio_store), 2*np.nanmax(ratio_store)) # Small buffer in log-space
    save_curves(ax, os.path.join(output_directory, 'RatioPlots.png'))


def compute_matrix_gmpes(config, percentiles=tuple(PERCENTILES)):
    """
    Compute matrices of ground-motion predictions (in natural log) for each gmpe
    for the given run configuration for use within the Sammon maps and
    hierarchical clustering dendrograms and Euclidean distance matrix plots.

    If any gmpe logic trees are specified in the .toml, then these weights are
    used to compute the associated gmpe logic tree (i.e. we can compare not
    only gmpes, but which gmpes are most similar to the weighted logic tree
    of them too). The logic tree is the weighted mean of the natural log of
    the predictions, and is nan if any of its gmpes do not support the imt.

    :param percentiles:
        The percentiles of the predicted ground-motion to compute the matrices
        for. They can be 'median', '84th_perc' and '16th_perc'
    :return:
        A dictionary with the matrices for each percentile
    """
    # Get lt weights
    lts = get_lt_weights(config)

    # NOTE: ztor is not considered here
    scenarios = [(mag, depth, None)
                 for mag, depth in zip(config.mags_eucl, config.depths_eucl)]

    # Get predictions (in natural log, or in the units of the IMT for MMI and
    # JMA) of each GMM for all mags per percentile and IMT
    preds = {perc: {imt: [] for imt in config.imt_list} for perc in percentiles}
    for g, gmpe in enumerate(config.gmpes_list):
        gmm = config.get_gsim(gmpe)
        curves = [get_curves(config, gmm, scenario, config.imt_list, config.maxR)
                  for scenario in scenarios]
        if all(r_vals.max() < config.minR for r_vals, _ in curves):
            raise ValueError(f"None of the sites are further than minR "
                             f"({config.dist_type} = {config.minR} km).")
        for imt in config.imt_list:

            # Get means further than minR
            mean, std = np.hstack([np.array(vals[imt])[:, r_vals >= config.minR]
                                   for r_vals, vals in curves])

            for perc in percentiles:
                nstd = PERCENTILES[perc][1] # Median +/- 1std = ~84th/16th percentile

                # If plotting percentiles check GMM has sigma model
                if nstd != 0 and np.all(std == 0):
                    raise ValueError(f"Cannot perform Euclidean analysis for a "
                                     f"GMPE which lacks a sigma model (GMPE {g+1})")

                preds[perc][imt].append(mean if nstd == 0 else mean + nstd*std)

    mtxs = {}
    for perc in percentiles:
        mtxs[perc] = {}
        for imt in config.imt_list:

            # Store predictions for given imt
            mtxs[perc][imt] = np.array(preds[perc][imt])

            # Sum the weighted predictions (preds*wt) to get the weighted means, for all mags, for each LT
            # NOTE: The LT is nan if the IMT is not supported by all of its GMMs
            for lt, weights in lts.items():
                if weights is None:
                    continue
                wts = [get_lt_weight(weights, gmpe, imt) for gmpe in config.gmpes_list]
                mtxs[perc][f"{imt}_{lt}"] = sum(
                    vals*wt for vals, wt in zip(preds[perc][imt], wts)
                    if wt > 0) # A GMM without weight might not support the IMT (i.e. nan)

        # Store gmpes_list too
        mtxs[perc]['gmpe_list'] = config.gmpes_list.copy()

    return mtxs


def get_euclidean_data(imt, gmpe_list, mtxs, lt_labels={}):
    """
    Get the predictions to plot for the given IMT in the Sammon maps, clusters
    and Euclidean distance matrices. GMMs and logic trees without predictions
    for the IMT (i.e. nan) are dropped.
    :param imt:
        IMT to get the predictions for
    :param gmpe_list:
        Labels of the GMMs e.g. ['BooreEtAl2014', 'CauzziEtAl2014']
    :param mtxs:
        Matrix of predicted ground-motion (in natural log) for each gmpe per imt
    :param lt_labels:
        Custom labels of the logic trees e.g. {'lt_gmc_1': 'Updated LT'}
    :return:
        The predictions, their labels, the index of the color of each one
        (the same GMM or logic tree has the same index for each IMT) and if
        each one is a logic tree
    """
    # Add the weighted LTs if any too
    lts = [key for key in mtxs if key.startswith(f"{imt}_lt_gmc")]
    data = np.vstack([mtxs[imt], *[mtxs[key] for key in lts]])
    lts = [key.split(f"{imt}_")[1] for key in lts]
    labels = gmpe_list + [lt_labels.get(lt, lt) for lt in lts]
    is_lt = np.arange(len(data)) >= len(gmpe_list)

    # If only need gmm LT drop the gmms included in it
    keep = [is_plotted(gmm) for gmm in mtxs['gmpe_list']] + [True]*len(lts)
    data, labels, is_lt = data[keep], np.array(labels)[keep].tolist(), is_lt[keep]

    # Drop the GMMs and LTs which do not support the IMT
    col_idxs = np.flatnonzero(~np.isnan(data).any(axis=1))
    if len(col_idxs) < 2:
        raise ValueError(f"At least two GMMs or logic trees which support "
                         f"{imt} are required for the Sammon maps, clusters "
                         f"and Euclidean distance matrix plots.")

    return data[col_idxs], [labels[idx] for idx in col_idxs], col_idxs, is_lt[col_idxs]


def get_euclidean_axes(imt_list):
    """
    Get the axes of each IMT for the Sammon maps, clusters and Euclidean
    distance matrices (two per row).
    """
    nrows = int(np.ceil(len(imt_list) / 2))
    _, axs = pyplot.subplots(nrows, 2, figsize=(12, 6*nrows), squeeze=False)
    for ax in axs.flat[len(imt_list):]: # Hide final plot if not required
        ax.set_visible(False)

    return axs.flat[:len(imt_list)]


def plot_sammons_util(imt_list,
                      gmpe_list,
                      mtxs,
                      namefig,
                      custom_color_flag,
                      custom_color_list,
                      mtxs_type,
                      lt_labels={}):
    """
    Plot Sammon maps for given run configuration. The weighted
    mean of the natural log of the GMPE predictions is plotted
    if GMM logic tree weights are specified.
    :param imt_list:
        A list e.g. ['PGA', 'SA(0.1)', 'SA(1.0)']
    :param gmpe_list:
        A list e.g. ['BooreEtAl2014', 'CauzziEtAl2014']
    :param mtxs:
        Matrix of predicted ground-motion (in natural log) for each gmpe per imt
    :param namefig:
        filename for outputted figure
    :param mtxs_type:
        type of predicted ground-motion matrix being computed in
        compute_matrix_gmpes (either median or 84th or 16th percentile)
    :param lt_labels:
        Custom labels of the logic trees e.g. {'lt_gmc_1': 'Updated LT'}
    :return:
        The coordinates of each GMM and logic tree in the map of each IMT
    """
    colors = get_colors(custom_color_flag, custom_color_list)
    coo_per_imt = {}
    for imt, ax in zip(imt_list, get_euclidean_axes(imt_list)):

        # Get the data matrix, labels and color indices
        data, labels, col_idxs, is_lt = get_euclidean_data(imt, gmpe_list, mtxs, lt_labels)

        # Sammon mapping
        coo, _ = sammon(data, display=1) # NOTE: coo has the x and y coordinates of each gmm
        coo_per_imt[imt] = coo
        for (x, y), label, col_idx, lt in zip(coo, labels, col_idxs, is_lt):
            col = colors[col_idx % len(colors)]
            ax.plot(x, y, 'x' if lt else 'o', markersize=9, color=col, label=label)
            ax.text(x + np.abs(x)*0.02, y + np.abs(y)*0.02, label, ha='left', color=col)

        # Format plot
        ax.set_title(f'{imt} ({PERCENTILES[mtxs_type][0]})', fontsize='14')
        ax.grid(axis='both', which='both', alpha=0.5)

    # Tidy and save
    pyplot.savefig(namefig, bbox_inches='tight', dpi=200, pad_inches=0.2)
    pyplot.close()

    return coo_per_imt


def plot_cluster_util(imt_list, gmpe_list, mtxs, namefig, mtxs_type, lt_labels={}):
    """
    Plot hierarchical clusters for given run configuration. The weighted
    mean of the natural log of the GMPE predictions is plotted if GMM logic
    tree weights are specified.
    :param imt_list:
        A list e.g. ['PGA', 'SA(0.1)', 'SA(1.0)']
    :param gmpe_list:
        A list e.g. ['BooreEtAl2014', 'CauzziEtAl2014']
    :param mtxs:
        Matrix of predicted ground-motion (in natural log) for each gmpe per imt
    :param namefig:
        filename for outputted figure
    :param mtxs_type:
        type of predicted ground-motion matrix being computed in
        compute_matrix_gmpes (either median or 84th or 16th percentile)
    :param lt_labels:
        Custom labels of the logic trees e.g. {'lt_gmc_1': 'Updated LT'}
    :return:
        The linkage matrix of each IMT
    """
    matrix_z = {}
    for imt, ax in zip(imt_list, get_euclidean_axes(imt_list)):

        # Get the data matrix and labels
        data, labels, _, _ = get_euclidean_data(imt, gmpe_list, mtxs, lt_labels)

        # Agglomerative clustering
        matrix_z[imt] = hierarchy.linkage(
            data, method='ward', metric='euclidean', optimal_ordering=True)

        # Plot dendrogram
        hierarchy.dendrogram(matrix_z[imt], ax=ax, orientation='right', labels=labels)
        unit = 'ln' if is_ln_imt(imt) else get_imtl_unit(imt)
        ax.set_xlabel(f'Euclidean Distance ({unit} units)', fontsize='12')
        ax.set_title(f'{imt} ({PERCENTILES[mtxs_type][0]})', fontsize='12')

    # Save
    pyplot.savefig(namefig, bbox_inches='tight', dpi=200, pad_inches=0.5)
    pyplot.close()

    return matrix_z


def plot_matrix_util(imt_list, gmpe_list, mtxs, namefig, mtxs_type, lt_labels={}):
    """
    Plot Euclidean distance matrices for given run configuration.
    :param imt_list:
        A list e.g. ['PGA', 'SA(0.1)', 'SA(1.0)']
    :param gmpe_list:
        A list e.g. ['BooreEtAl2014', 'CauzziEtAl2014']
    :param mtxs:
        Matrix of predicted ground-motion (in natural log) for each gmpe per imt
    :param namefig:
        filename for outputted figure.
    :param mtxs_type:
        type of predicted ground-motion matrix being computed in
        compute_matrix_gmpes (either median or 84th or 16th percentile)
    :param lt_labels:
        Custom labels of the logic trees e.g. {'lt_gmc_1': 'Updated LT'}
    :return:
        The matrix of Euclidean distances of each IMT
    """
    matrix_dist = {}
    for imt, ax in zip(imt_list, get_euclidean_axes(imt_list)):

        # Get the data matrix and labels
        data, labels, _, _ = get_euclidean_data(imt, gmpe_list, mtxs, lt_labels)

        # Get the distance between each pair of GMMs (or logic trees)
        matrix_dist[imt] = squareform(pdist(data, 'euclidean'))
        ax.imshow(matrix_dist[imt], cmap='gray')

        # Add title
        ax.set_title(f'{imt} ({PERCENTILES[mtxs_type][0]})', fontsize='14')

        # Add axis ticks
        ax.set_xticks(range(len(labels)), labels, rotation=40)
        ax.set_yticks(range(len(labels)), labels)

    # Save
    pyplot.savefig(namefig, bbox_inches='tight', dpi=200, pad_inches=0.2)
    pyplot.close()

    return matrix_dist


### Utils for plots
def get_scenarios(config):
    """
    Get the magnitude, depth and ztor (None if not specified) of each scenario.
    """
    ztor = config.ztor if config.ztor != -999 else [None]*len(config.mag_list)
    return list(zip(config.mag_list, config.depth_list, ztor))


def get_curves(config, gmm, scenario, imts, maxR):
    """
    Get the attenuation curves of a GMM for the given scenario.

    :param gmm:
        A GSIM instance
    :param scenario:
        The magnitude, depth and ztor (see get_scenarios)
    :param imts:
        A list e.g. ['PGA', 'SA(0.1)', 'SA(1.0)']
    :return:
        The distances, and a dictionary with the mean and the total sigma (as
        provided by the GMM) of each IMT. They are nan for an unsupported IMT
    """
    mag, depth, ztor = scenario
    imts = list(dict.fromkeys(imts)) # Each IMT is only needed once

    # Get rupture params
    strike, dip, aratio = get_rup_pars(
        config.strike, config.dip, config.rake, config.aratio, config.trt)

    # Get attenuation curves
    mean, std, r_vals, _, _ = att_curves(gmm,
                                         mag,
                                         config.lon,
                                         config.lat,
                                         depth,
                                         ztor,
                                         aratio,
                                         strike,
                                         dip,
                                         config.rake,
                                         config.trt,
                                         config.rup,
                                         config.vs30,
                                         config.z1pt0,
                                         config.z2pt5,
                                         config.z1pt4,
                                         maxR,
                                         1, # Step of 1 km for site spacing
                                         imts,
                                         config.dist_type,
                                         config.up_or_down_dip,
                                         config.volc_back_arc,
                                         config.eshm20_region,
                                         config.site_params)

    return r_vals, {imt: (mean[0][i], std[0][i]) for i, imt in enumerate(imts)}


def check_imts(imt_list, curves, msg):
    """
    Raise an error (starting with the given message) if an IMT is not supported
    by any of the GMMs (see get_curves).
    """
    for imt in imt_list:
        if all(np.isnan(preds[imt][0]).all() for _, preds in curves):
            raise ValueError(f"{msg} {imt}.")


def get_colors(custom_color_flag, custom_color_list):
    """
    Get list of colors for plots.
    """
    if custom_color_flag is True:
        return custom_color_list
    else:
        return COLORS


def get_scenario_key(config, scenario):
    """
    Get string describing the scenario (ztor is only included if specified).
    """
    mag, depth, ztor = scenario
    _, dip, _ = get_rup_pars(
        config.strike, config.dip, config.rake, config.aratio, config.trt)
    key = f'Mw = {mag}, depth = {depth} km, dip = {dip} deg, rake = {config.rake} deg'
    if ztor is not None:
        key += f', ztor = {ztor} km'

    return key


def get_lt_weights(config):
    """
    Get the weight of each GMM within each logic tree (None if not specified).
    """
    return {lt: getattr(config, info['wei']) for lt, info in config.lt_mapping.items()}


def get_lt_weight(weights, gmpe, imt):
    """
    Get the weight of a GMM within a logic tree for the given IMT (the weights
    within a GMC XML can be IMT-dependent). It is zero if not in the logic tree.
    """
    if weights is None or gmpe not in weights:
        return 0
    weight = weights[gmpe]
    return weight if np.isscalar(weight) else weight[str(imt)]


def is_plotted(gmpe):
    """
    Return False if only the logic tree is to be plotted for all of the logic
    trees which the GMM is within.
    """
    weights = re.findall(r'lt_weight_gmc\w+', gmpe)
    return not weights or any('plot_lt_only' not in wt for wt in weights)


def plot_branches(ax, r_vals, branches, color, linestyle, label, **kwargs):
    """
    Plot the median curve of a GMM or logic tree, and if provided its median
    plus sigma and median minus sigma curves.
    """
    ax.plot(r_vals, branches[0], color=color, linewidth=2, linestyle=linestyle,
            label=label, **kwargs)
    for vals in branches[1:]:
        ax.plot(r_vals, vals, color=color, linewidth=0.75, linestyle='-.', **kwargs)


def format_axes(ax, config, i, m, r_vals, ylabel, x_size, y_size):
    """
    Add titles, axis labels and distance limits to the trellis and ratio plots.
    """
    mag, depth = config.mag_list[m], config.depth_list[m]

    # Bottom row only
    if i == len(config.imt_list)-1:
        ax.set_xlabel(f'{config.dist_type.capitalize()} (km)', fontsize=x_size)

    # Top row only
    if i == 0:
        ax.set_title(f'Mw={mag}, depth={depth}km, vs30={config.vs30}m/s', fontsize='12')

    # Left column only
    if m == 0:
        ax.set_ylabel(ylabel, fontsize=y_size)

    # xlims (manage because if rrup or rjb will be dependent on finiteness of rupture)
    r_min = max(np.min(r_vals[r_vals >= 1], initial=np.inf), config.minR)
    if np.isinf(r_min): # All of the sites are above the rupture
        r_min = max(1, config.minR)
    if r_min >= config.maxR:
        raise ValueError(f"maxR ({config.maxR} km) must be larger than minR and the "
                         f"smallest {config.dist_type} of the sites ({r_vals.min():.1f} "
                         f"km) for Mw = {mag} and depth = {depth} km.")
    ax.set_xlim(r_min, config.maxR)


def save_curves(ax, fname):
    """
    Add the legend to the trellis or ratio plots and save them.
    """
    ax.legend(loc="center left", bbox_to_anchor=(1.1, 1.05), fontsize='16')
    ax.figure.align_ylabels()
    pyplot.savefig(fname, bbox_inches='tight', dpi=200, pad_inches=0.2)
    pyplot.close()


### Flatfile Utils ###
def load_flatfile(fname):
    """
    Load a GEM format flatfile to plot the observations within it.
    """
    data = pd.read_csv(fname, low_memory=False)

    # Ensure numbers because some values are followed by a note in brackets
    cols = ['Mw', 'ev_depth_km', 'vs30_m_sec'] + [
        col if isinstance(col, str) else col["col"] for col in GEM_FF_MAPPINGS.values()]
    for col in set(cols) & set(data.columns):
        if not pd.api.types.is_numeric_dtype(data[col]):
            data[col] = pd.to_numeric(
                data[col].astype(str).map(remove_note), errors='coerce')
        data[col] = data[col].replace(MISSING, np.nan)

    # Add rhypo dist
    data[GEM_FF_MAPPINGS["rhypo"]] = np.sqrt(
        data[GEM_FF_MAPPINGS["repi"]]**2 + data["ev_depth_km"]**2)

    return data


def filter_flatfile(data, mag, depth, vs30):
    """
    Filter by mag, depth and vs30.

    NOTE: Used for filtering of a provided GEM format flatfile for
    both trellis and spectra plotting.
    """
    return data.loc[
        (data.Mw.between(mag - MAG_LIM, mag + MAG_LIM)) &
        (data.ev_depth_km.between(depth - DEP_LIM, depth + DEP_LIM)) &
        (data.vs30_m_sec.between(vs30 - VS30_LIM, vs30 + VS30_LIM))]


def filter_flatfile_trellis(data, imt, mag, depth, vs30, dist_type):
    """
    Filter the dataframe of the provided flatfile for the given imt,
    magnitude, focal depth and vs30 for use in trellis plotting. The
    records without a value for the imt or the distance type are dropped.

    NOTE: We return RotD50 values which have consistency with OQ units.
    """
    # Check there are values for the given IMT
    if imt in DIST_TYPES or imt not in GEM_FF_MAPPINGS:
        # Might not be a column with RotD50 values for this IMT
        raise ValueError(f'"{imt}" is not an IMT supported in the GEM Global Flatfile.')
    imt_col = GEM_FF_MAPPINGS[imt]["col"]
    subset = filter_flatfile(data, mag, depth, vs30).dropna(
        subset=[imt_col, GEM_FF_MAPPINGS[dist_type]])

    # Convert from flatfile units to those of GMPEs in OQ for given IMT
    return subset.assign(**{
        imt_col: subset[imt_col] * GEM_FF_MAPPINGS[imt]["conv_factor"]})


def filter_flatfile_spectra(data, imts, mag, depth, vs30, dist, dist_type):
    """
    Filter the dataframe of the provided flatfile for the given imts,
    magnitude, focal depth, vs30 AND distance type for use in spectra
    plotting.

    NOTE: We return the periods and the RotD50 values (in g) of the
    spectrum of each record.
    """
    # Filter by distance (smaller window when closer to source)
    if dist <= 50:
        dlim = DIST_LIM_LOW
    elif dist <= 100:
        dlim = DIST_LIM_MID
    else:
        dlim = DIST_LIM_MAX
    subset = filter_flatfile(data, mag, depth, vs30)
    subset = subset.loc[
        subset[GEM_FF_MAPPINGS[dist_type]].between(dist - dlim, dist + dlim)]

    # Get the spectrum of each record for the periods within the flatfile
    imts = [imt for imt in imts if imt.string in GEM_FF_MAPPINGS]
    periods = np.array([imt.period for imt in imts])
    vals = subset[[GEM_FF_MAPPINGS[imt.string]["col"] for imt in imts]].to_numpy(
        ) * GEM_FF_MAPPINGS["PGA"]["conv_factor"]

    return [(periods[~np.isnan(rec)], rec[~np.isnan(rec)])
            for rec in vals if not np.isnan(rec).all()]


### Spectra Utils ###
def get_spectra(config, gmm, scenario, imts):
    """
    Get the spectra of a GMM for the given scenario by interpolating its
    attenuation curves to each of the distances within the config.

    :param gmm:
        A GSIM instance
    :param scenario:
        The magnitude, depth and ztor (see get_scenarios)
    :param imts:
        A list of the IMTs (PGA and SA) of the spectra
    :return:
        The mean and the total sigma (in natural log) as two arrays of shape
        (num. distances, num. periods)
    """
    # Ensure r_vals covers requested dists (rup extent shrinks rrup)
    maxR = max(SPECTRA_RMAX, max(config.dist_list) + 50)
    r_vals, preds = get_curves(config, gmm, scenario, [imt.string for imt in imts], maxR)

    # Check the distances are within the attenuation curves (permit half of the
    # site spacing because the closest site can be slightly further away)
    for dist in config.dist_list:
        if dist < r_vals.min() - 0.5 or dist > r_vals.max():
            raise ValueError(f"Requested spectra distance ({config.dist_type} = {dist} km) "
                             f"is outside of {config.dist_type} value range for this "
                             f"ground-shaking scenario (min = {r_vals.min():.1f} km, "
                             f"max = {r_vals.max():.1f} km)")

    # Interpolate for distances
    order = np.argsort(r_vals, kind='stable')
    mean, std = [np.transpose([np.interp(config.dist_list, r_vals[order], vals[i][order])
                               for vals in preds.values()]) for i in range(2)]

    return mean, std


def spectra_data(gmpe,
                 nstd,
                 gmc_weights,
                 rs_50p,
                 rs_add_sigma,
                 rs_min_sigma,
                 imts,
                 lt_vals,
                 sk):
    """
    Store the spectra for given GMM and if required handle the gmpe
    logic trees. The logic tree weights are applied to the natural log
    of the spectra.
    """
    # Store the non-weighted spectra values for given gmm
    lt_vals['med'][gmpe][sk] = rs_50p
    if nstd > 0:
        lt_vals['add'][gmpe][sk] = rs_add_sigma
        lt_vals['min'][gmpe][sk] = rs_min_sigma

    # Handle the LTs
    for gmc, weights in gmc_weights.items():
        if weights is not None and gmpe in weights:
            wts = np.array([get_lt_weight(weights, gmpe, imt) for imt in imts])

            # Store the weighted median for the gmm
            lt_vals['med_wei'][gmc][gmpe][sk] = weight_spectrum(rs_50p, wts)

            # And if nstd > 0 store these weighted branches too
            if nstd > 0:
                lt_vals['add_wei'][gmc][gmpe][sk] = weight_spectrum(rs_add_sigma, wts)
                lt_vals['min_wei'][gmc][gmpe][sk] = weight_spectrum(rs_min_sigma, wts)

    return {gmc: [lt_vals[key][gmc] for key in ['med_wei', 'add_wei', 'min_wei']]
            for gmc in gmc_weights}


def weight_spectrum(spectrum, weights):
    """
    Apply the logic tree weight for each period to the natural log of the
    spectrum. A GMM without weight might not support the period (i.e. nan).
    """
    return np.where(weights > 0, np.log(spectrum)*weights, 0.)


def spectra_logic_trees(config,
                        ax,
                        nstd,
                        period,
                        key_gmc,
                        ltv,
                        sk):
    """
    Manages plotting and handling of the spectra for each logic tree. Each
    spectrum is the exponential of the weighted mean of the natural log of
    the spectra of the GMPEs.
    """
    # Get the median, and plus/minus sigmas too if required
    # NOTE: The LT is nan for periods not supported by all of its GMMs
    lt_median, lt_add_sig, lt_min_sig = [
        dict(zip(period, np.exp(sum(vals[sk] for vals in per_gmpe.values()))))
        if nstd > 0 or per_gmpe is ltv[0] else {} for per_gmpe in ltv]

    # Plot median logic tree, and plus sigma and minus sigma if required
    for vals, lwidth, lstyle, label in [
            (lt_median, 2, '--', config.lt_mapping[key_gmc]['label']),
            (lt_add_sig, 0.75, '-.', None),
            (lt_min_sig, 0.75, '-.', None)]:
        vals = pd.Series(vals, dtype=float).dropna()
        if len(vals):
            ax.plot(vals.index,
                    vals.values,
                    linewidth=lwidth,
                    color=config.lt_mapping[key_gmc]["col"],
                    linestyle=lstyle,
                    label=label,
                    zorder=100)

    return [lt_median, lt_add_sig, lt_min_sig]


def load_obs_spectra(obs_spectra_fname):
    """
    If an obs spectra file has been specified get values from the csv
    for comparison of observed spectra and spectra computed using GMPE
    predictions.

    Returns the spectra as a dataframe, the max period of the spectra,
    the earthquake ID and the station ID.
    """
    # Load the obs spectra
    obs_spectra = pd.read_csv(obs_spectra_fname)

    # Get values from obs_spectra dataframe...
    eq_id = str(obs_spectra['EQ ID'].iloc[0])
    st_id = str(obs_spectra['Station Code'].iloc[0])

    max_period = obs_spectra['Period (s)'].max()

    return obs_spectra, max_period, eq_id, st_id


def plot_obs_spectra(ax,
                     obs_spectra,
                     g,
                     gmpe_list,
                     mag_list,
                     dep_list,
                     dist_list,
                     dist_type,
                     vs30,
                     eq_id,
                     st_id):
    """
    Check if an observed spectra must be plotted, and if so plot.
    """
    # Plot an observed spectra if inputted...
    if obs_spectra is not None and g == len(gmpe_list)-1:

        # Get rup params
        mw = np.asarray(mag_list, float)[0]
        dist = np.asarray(dist_list, float)[0]
        depth = np.asarray(dep_list, float)[0]

        # Get label for spectra plot
        obs_string = (
            f"{eq_id}\nrecorded at {st_id} ({dist_type}={dist}km, "
            f"\nMw={mw}, depth={depth}km, vs30={vs30}m/s)"
            )

        # Plot the observed spectra
        ax.plot(obs_spectra['Period (s)'],
                obs_spectra['SA (g)'],
                color='k',
                linewidth=3,
                linestyle='-',
                label=obs_string)


def update_spectra_plots(ax, mag, depth_g, dist, vs30, d, m, dist_list, dist_type):
    """
    Add titles and axis labels to spectra.
    """
    # Title
    pyplot.title(
        f'Mw={mag}, depth={depth_g}km, {dist_type}={dist}km, vs30={vs30}m/s', fontsize=9.5)

     # Bottom row only
    if d == len(dist_list)-1:
        ax.set_xlabel('Period (s)', fontsize=16)

    # Left column only
    if m == 0:
        ax.set_ylabel('SA (g)', fontsize=16)
