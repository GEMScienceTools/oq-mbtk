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
import numpy as np
import pandas as pd
from matplotlib import pyplot
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist, squareform

from openquake.hazardlib.imt import PGA, SA
from openquake.smt.comparison.sammons import sammon
from openquake.smt.utils import clean_gmm_label, COLORS, GEM_FF_MAPPINGS
from openquake.smt.comparison.utils_gmpes import (get_imtl_unit, 
                                                  att_curves,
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

# Fltering params for plotting observations against GMPEs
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
    no_obs = True
    if obs_data_fname is not None:
        data = pd.read_csv(obs_data_fname, low_memory=False)
    else:
        data = None

    # Get lt weights
    lt_weights = {gmc: getattr(config, config.lt_mapping[gmc]['wei']) for gmc in config.lt_mapping}
    
    # Get config key
    cfg_key = f'vs30 = {config.vs30} m/s, GMM sigma epsilon = {config.nstd}'
    
    # Get colours
    colors = get_colors(config.custom_color_flag, config.custom_color_list) 

    # Get attenuation curves of each GMM for each scenario (for all IMTs at once)
    gmms = [gmpe_check(gmpe) for gmpe in config.gmpes_list]
    scenarios = get_scenarios(config)
    curves = [[get_curves(config, gmm, scenario, config.imt_list, config.maxR)
               for gmm in gmms] for scenario in scenarios]

    # Check each IMT is supported by at least one of the GMMs
    for imt in config.imt_list:
        if all(np.isnan(preds[imt][0]).all() for per_gmm in curves for _, preds in per_gmm):
            raise ValueError(f"None of the GMPEs specified for the trellis "
                             f"plots support {imt}.")

    # Get the dip (used to describe each scenario)
    _, dip_g, _ = get_rup_pars(
        config.strike, config.dip, config.rake, config.aratio, config.trt)

    # Plot attenuation curves
    store_gmm_curves, store_per_imt = {}, {} # For exporting gmm att curves
    store_gmm_curves[cfg_key] = {}
    store_gmm_curves[cfg_key]['gmm att curves per imt-mag'] = {}
    store_gmm_curves[cfg_key]['gmc logic tree curves per imt-mag'] = {}
    fig = pyplot.figure(figsize=(len(config.mag_list)*5, len(config.imt_list)*4))
    max_pred, min_pred, axs = [], [], []
    for i, imt in enumerate(config.imt_list):
        unit = get_imtl_unit(imt)
        store_per_mag = {}
        for m, (mag, depth_g, ztor_g) in enumerate(scenarios):

            # Add the axis
            ax = fig.add_subplot(len(config.imt_list), len(config.mag_list), m+1+i*len(config.mag_list))
            if is_ln_imt(imt): # Macroseismic intensities have their own ylims
                axs.append(ax)

            # If plotting data get the appropriate subset
            if data is not None:
                subset = filter_flatfile_trellis(
                    data, imt, mag, depth_g, config.vs30, config.dist_type)
            else:
                subset = None

            # Per GMPE get attenuation curves
            lt_vals_gmc = {lt: {} for lt in lt_weights}
            store_per_gmpe = {}
            
            for g, gmpe in enumerate(config.gmpes_list): 
                
                # Sub dicts for median, gmm sigma, median +/- nstd * gmm sigma
                store_per_gmpe[gmpe] = {}
                col = colors[g % len(colors)]
                
                # Get mean, sigma components, mean plus/minus sigma
                r_vals, preds = curves[m][g]
                mean, std = preds[imt]
                add_sigma = mean+config.nstd*std
                min_sigma = mean-config.nstd*std

                # For managing ylim
                if is_ln_imt(imt):
                    max_pred.append(np.exp(np.max([mean, add_sigma])))
                    min_pred.append(np.exp(np.min([mean, min_sigma])))

                # Plot predictions and get lt weighted predictions
                lt_vals_gmc = trellis_data(gmpe,
                                           r_vals,
                                           mean,
                                           add_sigma,
                                           min_sigma,
                                           col,
                                           config.nstd,
                                           imt,
                                           lt_vals_gmc,
                                           lt_weights)
                
                # Store per gmpe
                store_per_gmpe[gmpe]['median (%s)' % unit] = to_linear(mean, imt)
                store_per_gmpe[gmpe]['sigma (ln)'] = std
                if config.nstd != 0:
                    store_per_gmpe[gmpe]['median plus sigma (%s)' % unit] = to_linear(add_sigma, imt)
                    store_per_gmpe[gmpe]['median minus sigma (%s)' % unit] = to_linear(min_sigma, imt)
                   
            # Update plots
            update_trellis_plots(mag,
                                 imt,
                                 m,
                                 i,
                                 depth_g,
                                 config.vs30,
                                 config.minR,
                                 config.maxR,
                                 r_vals,
                                 config.imt_list,
                                 config.dist_type)

            # Plot logic trees if specified and also store
            for key_gmc in lt_weights:
                store_gmm_curves = trellis_logic_trees(config,
                                                       key_gmc,
                                                       lt_weights[key_gmc],
                                                       lt_vals_gmc[key_gmc],
                                                       store_gmm_curves,
                                                       r_vals,
                                                       config.nstd,
                                                       imt,
                                                       mag,
                                                       depth_g,
                                                       ztor_g,
                                                       dip_g,
                                                       config.rake,
                                                       cfg_key,
                                                       unit)
                    
            # Create key of magnitude and other scenario info
            mag_key = get_scenario_key(mag, depth_g, ztor_g, dip_g, config.rake)
            
            # Add the distance values to each GMM (avoid's overwrite)
            store_per_gmpe['%s (km)' % config.dist_type] = np.where(
                r_vals < 1E-09, 0, r_vals) # Precision issue for repi and rhypo

            # Store the GMM's info
            store_per_mag[mag_key] = store_per_gmpe

            # Add grid
            pyplot.grid(axis='both', which='both', alpha=0.5)
            
            # Plot data too if required/any retrieved
            if subset is not None:
                # Set no_obs to False to ensure legend entry added at end of loops
                no_obs = False
                # NOTE: Units are converted to OQ GSIM units in helper functions
                pyplot.scatter(x=subset[GEM_FF_MAPPINGS[config.dist_type]],
                               y=subset[GEM_FF_MAPPINGS[imt]["col"]], 
                               color="k", marker="x", zorder=0)

        # Store per imt
        store_per_imt[str(imt)] = store_per_mag
    
    # Store all the curves
    store_gmm_curves[cfg_key]['gmm att curves per imt-mag'] = store_per_imt
    
    # Finalise plots
    if np.any(np.isfinite(max_pred)):
        maxy = np.nanmax(max_pred) # nan if a GMM does not support an IMT
        miny = np.nanmin(min_pred)
        for log_ax in axs: log_ax.set_ylim(miny, 2*maxy) # Small buffer in log-space
    output = os.path.join(output_directory, 'TrellisPlots.png')
    if no_obs is False:
        # If any suitable data plotted add to legend
        ax.scatter([], [], color='k', marker='x', label='Flatfile Data')
    pyplot.legend(loc="center left", bbox_to_anchor=(1.1, 1.05), fontsize='16')
    pyplot.savefig(output, bbox_inches='tight', dpi=200, pad_inches=0.2)
    pyplot.close()

    return store_gmm_curves
    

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
    if obs_spectra_fname is not None:
        obs_spectra, max_period, eq_id, st_id = load_obs_spectra(obs_spectra_fname)
    else:
        max_period = np.inf
        obs_spectra, eq_id, st_id = None, None, None

    # Load observed data if provided
    no_obs = True
    if obs_data_fname is not None:
        data = pd.read_csv(obs_data_fname, low_memory=False)
    else:
        data = None

    # Truncate periods to max_period (or to that of the obs spectra if shorter)
    max_period = min(max_period, config.max_period)
    imt_list = [imt for imt in PERIODS if imt.period <= max_period]
    periods = np.array([imt.period for imt in PERIODS if imt.period <= max_period])
    
    # Get gmc lt weights
    gmc_weights = {gmc: getattr(config, config.lt_mapping[gmc]['wei']) for gmc in config.lt_mapping.keys()}
    
    # Get the spectra of each GMM for each scenario (for all distances at once)
    gmms = [gmpe_check(gmpe) for gmpe in config.gmpes_list]
    scenarios = get_scenarios(config)
    spectra = [[get_spectra(config, gmm, scenario, imt_list) for gmm in gmms]
               for scenario in scenarios]

    # Get colours and make the figure
    colors = get_colors(config.custom_color_flag, config.custom_color_list)     
    fig = pyplot.figure(figsize=(len(config.mag_list)*5, len(config.dist_list)*4))
    
    # Set dicts to store values
    lt_vals = {
        # Keys for weighted GMM branches to compute LTs with
        'med_wei': {ltw: {gmm: {} for gmm in gmc_weights[ltw].keys()}
                    if gmc_weights[ltw] is not None else {} for ltw in gmc_weights},
        'add_wei': {ltw: {gmm: {} for gmm in config.gmpes_list} for ltw in gmc_weights}, # Set for even those without GMMs as
        'min_wei': {ltw: {gmm: {} for gmm in config.gmpes_list} for ltw in gmc_weights}, # makes assigning vals more straightfoward
        # Keys for aggregated gmm LTs
        **{ltw: {} for ltw in gmc_weights},
        # Keys for non-weighted individual gmms
        "med": {gmm: {} for gmm in config.gmpes_list},
        'add': {gmm: {} for gmm in config.gmpes_list},
        'min': {gmm: {} for gmm in config.gmpes_list},
        # Useful info when exporting
        'periods': periods,
        'nstd': config.nstd
        }

    # Plot the data
    for d, dist in enumerate(config.dist_list):
        for m, (mag, depth_g, ztor_g) in enumerate(scenarios):
            
            ax = fig.add_subplot(
                len(config.dist_list), len(config.mag_list), m+1+d*len(config.mag_list))

            # If plotting data get the appropriate subset
            if data is not None:
                subset = filter_flatfile_spectra(
                    data, imt_list, mag, depth_g, config.vs30, dist, config.dist_type)
            else:
                subset = None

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
                if 'plot_lt_only' not in str(gmpe):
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
                if obs_spectra is not None:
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
                if gmc_vals[key_gmc][0] != {}: # If none empty LT
                    lt_vals[key_gmc][sk] = spectra_logic_trees(config,
                                                               ax,
                                                               config.nstd,
                                                               periods,
                                                               key_gmc,
                                                               gmc_vals[key_gmc],
                                                               sk)

            # Plot data too if required/any retrieved
            if subset is not None:
                # Set no_obs to False to ensure legend entry added at end of loops
                no_obs = False
                # NOTE: Units are converted to OQ GSIM units in helper functions
                for idx_rec, rec in subset.iterrows():
                    ax.plot(rec["spectra_periods"], rec["spectra_rotD50"],
                            color='k', linewidth=1.5)

            # Add grid and set xlims
            ax.set_xlim(min(periods), max(periods))
            ax.grid(True)
            if config.nstd > 0 or obs_data_fname is not None:
                ax.semilogy()

    # Finalise the plots and save fig
    if len(config.mag_list) * len(config.dist_list) == 1:
        bbox_coo = (1.1, 0.5)
        fs = '10'
    else:
        bbox_coo = (1.1, 1.05)
        fs = '16'
    if no_obs is False:
        # If any suitable data plotted add to legend
        ax.plot([], [], color='k', linewidth=1.5, label='Flatfile Spectra')
    out = os.path.join(output_directory, 'ResponseSpectra.png')
    ax.legend(loc="center left", bbox_to_anchor=bbox_coo, fontsize=fs)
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
    if all('plot_lt_only' in str(gmpe) for gmpe in config.gmpes_list):
        raise ValueError("There are no GMPEs to plot the ratios of because "
                         "only the plotting of logic trees is requested.")

    # Get colours
    colors = get_colors(config.custom_color_flag, config.custom_color_list) 
    
    # Get baseline GMM attenuation curves for each scenario (for all IMTs at once)
    scenarios = get_scenarios(config)
    baseline = gmpe_check(config.baseline_gmm)
    b_curves = [get_curves(config, baseline, scenario, config.imt_list, config.maxR)
                for scenario in scenarios]
    for imt in config.imt_list:
        if all(np.isnan(preds[imt][0]).all() for _, preds in b_curves):
            raise ValueError(f"The baseline GMPE specified for the "
                             f"ratio plots does not support {imt}.")

    # Get attenuation curves of each GMM, except if only its logic tree is to be plotted
    gmms = {g: gmpe_check(gmpe) for g, gmpe in enumerate(config.gmpes_list)
            if 'plot_lt_only' not in str(gmpe)}
    curves = [{g: get_curves(config, gmm, scenario, config.imt_list, config.maxR)
               for g, gmm in gmms.items()} for scenario in scenarios]

    # Compute ratio curves
    fig = pyplot.figure(figsize=(len(config.mag_list)*5, len(config.imt_list)*4))
    ratio_store, axs = [], []
    for i, imt in enumerate(config.imt_list):
        for m, (mag, depth_g, _) in enumerate(scenarios):
            ax = fig.add_subplot(len(config.imt_list), len(config.mag_list), m+1+i*len(config.mag_list))
            axs.append(ax)

            # Get baseline mean
            b_mean = b_curves[m][1][imt][0]

            # Now compute ratios for each GMM
            for g, (r_vals, preds) in curves[m].items():
                col = colors[g % len(colors)]
                mean = preds[imt][0]

                # Compute GMM/baseline
                ratio = to_linear(mean, imt)/to_linear(b_mean, imt)
                ratio_store.append(ratio)

                # Plot ratios
                pyplot.semilogy(r_vals,
                                ratio,
                                color=col,
                                linewidth=2, 
                                linestyle='-',
                                label=clean_gmm_label(config.gmpes_list[g]))

            # Update plots
            update_ratio_plots(mag,
                               imt,
                               m,
                               i,
                               depth_g,
                               config.vs30,
                               config.minR,
                               config.maxR,
                               r_vals,
                               config.imt_list,
                               config.dist_type)

            # Add grid
            pyplot.grid(axis='both', which='both', alpha=0.5)

    # Finalise plots
    for ax in axs: ax.set_ylim(1/2*np.nanmin(ratio_store), 2*np.nanmax(ratio_store)) # Small buffer in log-space
    out = os.path.join(output_directory, 'RatioPlots.png')
    pyplot.legend(loc="center left", bbox_to_anchor=(1.1, 1.05), fontsize='16')
    pyplot.savefig(out, bbox_inches='tight', dpi=200, pad_inches=0.2)
    pyplot.close()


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
    lts = {gmc: getattr(config, config.lt_mapping[gmc]['wei'])
           for gmc in config.lt_mapping.keys()}

    # NOTE: No hypo depth constraint used here (i.e. ztor is None)
    scenarios = [(mag, config.depths_eucl[m], None)
                 for m, mag in enumerate(config.mags_eucl)]

    # Get predictions (in natural log, or in the units of the IMT for MMI and
    # JMA) of each GMM for all mags per percentile and IMT
    preds = {perc: {imt: [] for imt in config.imt_list} for perc in percentiles}
    for g, gmpe in enumerate(config.gmpes_list):
        gmm = gmpe_check(gmpe)
        curves = [get_curves(config, gmm, scenario, config.imt_list, config.maxR)
                  for scenario in scenarios]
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
                lt_preds = np.zeros(mtxs[perc][imt].shape[1])
                for gmpe, gmm_preds in zip(config.gmpes_list, preds[perc][imt]):
                    wt = get_lt_weight(weights[gmpe], imt) if gmpe in weights else 0
                    if wt > 0: # A GMM without weight might not support the IMT (i.e. nan)
                        lt_preds += gmm_preds*wt
                mtxs[perc][f"{imt}_{lt}"] = lt_preds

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
    data = mtxs[imt]
    labels = gmpe_list.copy()
    gmm_configs = mtxs['gmpe_list'].copy()

    # Add the weighted LTs if any too
    for key in mtxs.keys():
        check = f"{imt}_lt_gmc"
        if key.startswith(check):
            data = np.vstack((data, mtxs[key]))
            lt = key.split(f"{imt}_")[1]
            labels.append(lt_labels.get(lt, lt)) # Add label for the gmc
            gmm_configs.append(check)

    # If only need gmm LT drop the gmms included in it
    keep = np.array(['plot_lt_only' not in gmm for gmm in gmm_configs])
    data = data[keep]
    labels = [gmm for k, gmm in zip(keep, labels) if k]
    is_lt = np.array(['_lt_gmc' in gmm for gmm in gmm_configs])[keep]

    # Drop the GMMs and LTs which do not support the IMT
    col_idxs = np.flatnonzero(~np.isnan(data).any(axis=1))
    if len(col_idxs) < 2:
        raise ValueError(f"At least two GMMs or logic trees which support "
                         f"{imt} are required for the Sammon maps, clusters "
                         f"and Euclidean distance matrix plots.")

    return data[col_idxs], [labels[idx] for idx in col_idxs], col_idxs, is_lt[col_idxs]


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
    """
    # Setup
    colors = get_colors(custom_color_flag, custom_color_list)
    if len(imt_list) < 3:
        nrows = 1
    else:
        nrows = int(np.ceil(len(imt_list)/2)) 
    fig = pyplot.figure()
    fig.set_size_inches(12, 6*nrows)
    
    coo_per_imt = {}
    for i, imt in enumerate(imt_list):

        # Get the data matrix, labels and color indices
        data, labels, col_idxs, is_lt = get_euclidean_data(imt, gmpe_list, mtxs, lt_labels)

        # Sammon mapping
        coo, cost = sammon(data, display=1) # NOTE: coo has the x and y coordinates of each gmm
        coo_per_imt[imt] = coo
        fig.add_subplot(nrows, 2, i+1)
        for g, gmpe in enumerate(labels):

            # Get colors and marker
            if is_lt[g]:
                marker = 'x'
            else:
                marker = 'o'
            col = colors[col_idxs[g] % len(colors)]
            
            # Plot data
            pyplot.plot(coo[g, 0], coo[g, 1], marker, markersize=9, color=col, label=gmpe)
            pyplot.text(coo[g, 0]+np.abs(coo[g, 0])*0.02,
                        coo[g, 1]+np.abs(coo[g, 1])*0.02,
                        labels[g],
                        ha='left',
                        color=col)
            
        # Format plot
        pyplot.title(f'{imt} ({PERCENTILES[mtxs_type][0]})', fontsize='14')
        pyplot.grid(axis='both', which='both', alpha=0.5)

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
    """
    # Setup
    ncols = 2    
    if len(imt_list) < 3:
        nrows = 1
    else:
        nrows = int(np.ceil(len(imt_list) / 2)) 
    matrix_z = {}
    labels_per_imt = {}

    # Loop over IMTs
    for i, imt in enumerate(imt_list):

        # Get the data matrix and labels
        data, labels_per_imt[imt], _, _ = get_euclidean_data(imt, gmpe_list, mtxs, lt_labels)

        # Agglomerative clustering
        Z = hierarchy.linkage(
            data, method='ward', metric='euclidean', optimal_ordering=True)
        matrix_z[imt] = Z

    # Create the figure
    fig, axs = pyplot.subplots(nrows, ncols)
    fig.set_size_inches(12, 6*nrows)

    for i, imt in enumerate(imt_list):
        if len(imt_list) < 3:
            ax = axs[i]
        else:
            ax = axs[np.unravel_index(i, (nrows, ncols))]       
        
        # Plot dendrogram
        hierarchy.dendrogram(
            matrix_z[imt], ax=ax, orientation='right', labels=labels_per_imt[imt])
        unit = 'ln' if is_ln_imt(imt) else get_imtl_unit(imt)
        ax.set_xlabel(f'Euclidean Distance ({unit} units)', fontsize='12')
        ax.set_title(f'{imt} ({PERCENTILES[mtxs_type][0]})', fontsize='12')
            
    # Remove final plot if not required
    if len(imt_list) >= 3 and len(imt_list)/2 != int(len(imt_list)/2):
        ax = axs[np.unravel_index(i+1, (nrows, ncols))]
        ax.set_visible(False)
    if len(imt_list) == 1:
        axs[1].set_visible(False)
    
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
    """
    # Euclidean
    matrix_dist = {}
    labels_per_imt = {}

    # Loop over IMTs
    for i, imt in enumerate(imt_list):

        # Get the data matrix and labels
        data, labels_per_imt[imt], _, _ = get_euclidean_data(imt, gmpe_list, mtxs, lt_labels)

        # Agglomerative clustering
        dist = squareform(pdist(data, 'euclidean'))
        matrix_dist[imt] = dist

    # Create the figure
    ncols = 2
    
    if len(imt_list) < 3:
        nrows = 1
    else:
        nrows = int(np.ceil(len(imt_list) / 2)) 
    
    fig, axs = pyplot.subplots(nrows, ncols)
    fig.set_size_inches(12, 6*nrows)

    for i, imt in enumerate(imt_list):                
        if len(imt_list) < 3:
            ax = axs[i]
        else:
            ax = axs[np.unravel_index(i, (nrows, ncols))]           
        ax.imshow(matrix_dist[imt], cmap='gray') 
        
        # Add title
        ax.set_title(f'{imt} ({PERCENTILES[mtxs_type][0]})', fontsize='14')

        # Add axis ticks
        labels = labels_per_imt[imt]
        ax.xaxis.set_ticks([n for n in range(len(labels))])
        ax.xaxis.set_ticklabels(labels, rotation=40)
        ax.yaxis.set_ticks([n for n in range(len(labels))])
        ax.yaxis.set_ticklabels(labels)

    # Remove final plot if not required
    if len(imt_list) >= 3 and len(imt_list)/2 != int(len(imt_list)/2):
        ax = axs[np.unravel_index(i+1, (nrows, ncols))]
        ax.set_visible(False)
    if len(imt_list) == 1:
        axs[1].set_visible(False)

    # Save
    pyplot.savefig(namefig, bbox_inches='tight', dpi=200, pad_inches=0.2)
    pyplot.close()
    
    return matrix_dist


### Utils for plots
def get_scenarios(config):
    """
    Get the magnitude, depth and ztor (None if not specified) of each scenario.
    """
    return [(mag,
             config.depth_list[m],
             config.ztor[m] if config.ztor != -999 else None)
            for m, mag in enumerate(config.mag_list)]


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
                                         config.eshm20_region)

    return r_vals, {imt: (mean[0][i], std[0][i]) for i, imt in enumerate(imts)}


def get_colors(custom_color_flag, custom_color_list):
    """
    Get list of colors for plots.
    """
    if custom_color_flag is True:
        return custom_color_list
    else:
        return COLORS


def get_scenario_key(mag, depth, ztor, dip, rake):
    """
    Get string describing the scenario (ztor is only included if specified).
    """
    key = f'Mw = {mag}, depth = {depth} km, dip = {dip} deg, rake = {rake} deg'
    if ztor is not None:
        key += f', ztor = {ztor} km'

    return key


def get_lt_weight(weight, imt):
    """
    Get the logic tree weight of a GMM for the given IMT (the weights within
    a GMC XML can be IMT-dependent).
    """
    return weight if np.isscalar(weight) else weight[str(imt)]


### Trellis Utils ###
def trellis_data(gmpe,
                 r_vals,
                 mean,
                 add_sigma,
                 min_sigma,
                 col,
                 nstd,
                 imt,
                 lt_vals_gmc,
                 lt_weights):
    """
    Plot predictions of a single GMPE (if required) and compute weighted
    predictions from logic tree(s) (again if required). The predictions
    are in the units provided by the GMPE, and therefore the weights are
    applied to the natural log of the predictions (except for MMI and JMA).
    """
    # If plotting not only the logic trees, plot each GMPE
    if 'plot_lt_only' not in str(gmpe): 
        pyplot.plot(
            r_vals, to_linear(mean, imt), color = col, linewidth=2, linestyle='-', label=clean_gmm_label(gmpe))
        
        # Plot mean with plus/minus sigma too if required
        if nstd > 0:
            pyplot.plot(r_vals, to_linear(add_sigma, imt), linewidth=0.75, color=col, linestyle='-.')
            pyplot.plot(r_vals, to_linear(min_sigma, imt), linewidth=0.75, color=col, linestyle='-.')
    
    # Now compute the weighted logic trees
    for gmc in lt_vals_gmc.keys():
        if lt_weights[gmc] is None:
            pass
        elif gmpe in lt_weights[gmc]:
            wt = get_lt_weight(lt_weights[gmc][gmpe], imt)
            if wt > 0: # A GMM without weight might not support the IMT
                lt_vals_gmc[gmc][gmpe] = {'median': mean*wt}
                if nstd > 0:
                    lt_vals_gmc[gmc][gmpe]['add_sigma'] = add_sigma*wt
                    lt_vals_gmc[gmc][gmpe]['min_sigma'] = min_sigma*wt
                    
    return lt_vals_gmc


def trellis_logic_trees(config,
                        key_gmc,
                        gmc,
                        lt_vals_gmc,
                        store_gmm_curves,
                        r_vals,
                        nstd,
                        i,
                        m,
                        dep,
                        ztor,
                        dip,
                        rake,
                        cfg_key,
                        unit):
    """
    Manages plotting of the logic tree attenuation curves and
    adds them to the store of exported attenuation curves.
    """
    # If logic tree provided plot and add to attenuation curve store
    if gmc is not None:
        # Curves are stored per unit because IMTs can have different units
        lt_store = store_gmm_curves[cfg_key][
            'gmc logic tree curves per imt-mag'].setdefault(key_gmc, {})
        median = lt_store.setdefault('median (%s)' % unit, {})
        plus_sig, minus_sig = {}, {}
        if nstd > 0:
            plus_sig = lt_store.setdefault('median plus sigma (%s)' % unit, {})
            minus_sig = lt_store.setdefault('median minus sigma (%s)' % unit, {})

        lt_trellis_plot(config,
                        r_vals,
                        nstd,
                        i,
                        m,
                        dep,
                        ztor,
                        dip,
                        rake,
                        key_gmc,
                        lt_vals_gmc,
                        median,
                        plus_sig,
                        minus_sig)

    return store_gmm_curves


def lt_trellis_plot(config,
                    r_vals,
                    nstd,
                    i,
                    m,
                    dep,
                    ztor,
                    dip,
                    rake,
                    key_gmc,
                    lt_vals_gmc,
                    median_gmc,
                    plus_sig_gmc,
                    minus_sig_gmc):
    """
    Plot trellis from the given GMPE logic tree and add the curves to the
    given dicts of median, plus sigma and minus sigma curves. Each curve is
    the exponential of the weighted mean of the natural log of the curves of
    the GMPEs (or the weighted mean of the curves for MMI and JMA).
    """
    # Get key describing mag-imt combo and some other event info  
    mk = f'IMT = {i}, {get_scenario_key(m, dep, ztor, dip, rake)}'

    # Get logic tree 
    lt_df_gmc = pd.DataFrame(lt_vals_gmc, index=['median', 'add_sigma', 'min_sigma'])
    
    lt_median = to_linear(lt_df_gmc.loc['median'].sum(), i)
    median_gmc[mk] = lt_median
    pyplot.plot(r_vals,
                lt_median,
                linewidth=2,
                color=config.lt_mapping[key_gmc]["col"],
                linestyle='--',
                label=config.lt_mapping[key_gmc]['label'],
                zorder=100)

    if nstd > 0:
        lt_add = to_linear(lt_df_gmc.loc['add_sigma'].sum(), i)
        lt_min = to_linear(lt_df_gmc.loc['min_sigma'].sum(), i)

        plus_sig_gmc[mk] = lt_add
        minus_sig_gmc[mk] = lt_min

         # Plot both plus and minus sigma curves
        for sigma_val in [lt_add, lt_min]:
            pyplot.plot(r_vals,
                        sigma_val,
                        linewidth=0.75,
                        color=config.lt_mapping[key_gmc]["col"],
                        linestyle='-.',
                        zorder=100)


def update_trellis_plots(mag, imt, m, i, dep, vs30, minR, maxR, r_vals, imt_list, dist_type):
    """
    Add titles, axis labels and axis limits to trellis plots.
    """
    # Get distance type label
    dt_label = get_dist_label(dist_type)
    
    # Bottom row only
    if i == len(imt_list)-1: 
        pyplot.xlabel(dt_label, fontsize='16')

    # Top row only
    if i == 0:
        pyplot.title(f'Mw={mag}, depth={dep}km, vs30={vs30}m/s', fontsize='12')
    
    # Left row only
    if m == 0:
        pyplot.ylabel(f'{imt} ({get_imtl_unit(imt)})', fontsize='16')
    
    # xlims (manage because if rrup or rjb will be dependent on finiteness of rupture)
    min_r_val = min(r_vals[r_vals>=1])
    pyplot.xlim(np.max([min_r_val, minR]), maxR)

    # And make loglog (macroseismic intensities are plotted on a linear axis)
    if is_ln_imt(imt):
        pyplot.loglog()
    else:
        pyplot.semilogx()


def filter_flatfile_trellis(data, imt, mag, depth, vs30, dist_type):
    """
    Filter the dataframe of the provided flatfile for the given imt,
    magnitude, focal depth and vs30 for use in trellis plotting.

    NOTE: We return RotD50 values which have consistency with OQ units.
    """
    # Filter first by magnitude, depth and vs30 first
    subset = filter_flatfile(data, mag, depth, vs30, dist_type)

    # Check there are values for the given IMT
    if imt not in GEM_FF_MAPPINGS.keys():
        # Might not be a column with RotD50 values for this IMT
        raise ValueError(f'"{imt}" is not an IMT supported in the GEM Global Flatfile.')
    imt_col = GEM_FF_MAPPINGS[imt]["col"]
    subset = subset.loc[subset[imt_col].notnull()].reset_index(drop=True)

    # Convert from flatfile units to those of GMPEs in OQ for given IMT
    subset[imt_col] = subset[imt_col] * GEM_FF_MAPPINGS[imt]["conv_factor"]

    # End of flatfile filtering
    if len(subset) > 0:
        return subset
    else:
        return None
    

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

    # Check the distances are within the attenuation curves
    for dist in config.dist_list:
        if dist < r_vals.min() or dist > r_vals.max():
            raise_spectra_dist_error(dist, config.dist_type, r_vals)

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
    for gmc in gmc_weights:
        if gmc_weights[gmc] is None:
            continue
        elif gmpe in gmc_weights[gmc]:
            wts = np.array([get_lt_weight(gmc_weights[gmc][gmpe], imt) for imt in imts])

            # Store the weighted median for the gmm
            lt_vals['med_wei'][gmc][gmpe][sk] = weight_spectrum(rs_50p, wts)

            # And if nstd > 0 store these weighted branches too
            if nstd > 0:
                lt_vals['add_wei'][gmc][gmpe][sk] = weight_spectrum(rs_add_sigma, wts)
                lt_vals['min_wei'][gmc][gmpe][sk] = weight_spectrum(rs_min_sigma, wts)

    return {gmc: [lt_vals['med_wei'][gmc],
                  lt_vals['add_wei'][gmc],
                  lt_vals['min_wei'][gmc]] for gmc in gmc_weights}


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
    # Store medians (only the GMMs within the given LT have a dict in here)
    wt_per_gmpe_gmc = {gmpe: ltv[0][gmpe][sk] for gmpe in ltv[0]}
    # NOTE: The LT is nan for periods not supported by all of its GMMs
    lt_median = np.exp(pd.DataFrame(
        wt_per_gmpe_gmc, index=period).sum(axis=1, skipna=False)).to_dict()

    # And plus/minus sigmas too if required
    if nstd > 0:
        wt_add_sig = {gmpe: ltv[1][gmpe][sk] for gmpe in ltv[0]}
        wt_min_sig = {gmpe: ltv[2][gmpe][sk] for gmpe in ltv[0]}
        lt_add_sig = np.exp(pd.DataFrame(
            wt_add_sig, index=period).sum(axis=1, skipna=False)).to_dict()
        lt_min_sig = np.exp(pd.DataFrame(
            wt_min_sig, index=period).sum(axis=1, skipna=False)).to_dict()
    else:
        lt_add_sig = {}
        lt_min_sig = {}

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


def raise_spectra_dist_error(dist, dist_type, r_vals):
    """
    If there is an interpolation issue when computing the spectra
    from the attenuation curves (mean for given distance value, for
    given distance metric), then notify the user by raising an error.
    """
    rtype = dist_type
    assert rtype not in ["repi"] # Should not be interp issues for repi
    r_min = int(r_vals.min())
    r_max = int(r_vals.max())
    raise ValueError(f"Requested spectra distance ({rtype} = {dist} km) is "
                     f"outside of {rtype} value range for this ground-"
                     f"shaking scenario (min = {r_min} km, max = {r_max} km)")


def filter_flatfile_spectra(data, imts, mag, depth, vs30, dist, dist_type):
    """
    Filter the dataframe of the provided flatfile for the given imt,
    magnitude, focal depth, vs30 AND distance type for use in spectra
    plotting.

    NOTE: We return RotD50 values which have consistency with OQ units.
    """
    # Filter first by magnitude, depth and vs30 first
    subset = filter_flatfile(data, mag, depth, vs30, dist_type)

    # Filter by distance (smaller window when closer to source)
    if dist <= 50:
        dlim = DIST_LIM_LOW
    elif dist > 50 and dist <= 100:
        dlim = DIST_LIM_MID
    else:
        dlim = DIST_LIM_MAX
    dcol = GEM_FF_MAPPINGS[dist_type]
    subset = subset.loc[
        subset[dcol].between(dist - dlim, dist + dlim)].reset_index(drop=True)
    
    # Get the column in flatfile corresponding to each period
    imt_cols = [GEM_FF_MAPPINGS[imt.string]["col"] for imt in imts
                if imt.string in GEM_FF_MAPPINGS]

    # Make an array of each record's spectra
    subset["spectra_rotD50"] = pd.Series()
    subset["spectra_periods"] = pd.Series()
    for idx_rec, rec in subset.iterrows():
        # Get spectra in correct units
        spectra = np.array([rec[col] for col in imt_cols]
                            ) * GEM_FF_MAPPINGS["PGA"]["conv_factor"]
        # Get periods for IMTs in flatfile
        periods = np.array([imt.period for imt in imts if
                             imt.string in GEM_FF_MAPPINGS])
        # For each record build spectra with conversion to units of g
        mask = ~np.isnan(spectra) 
        subset.at[idx_rec, "spectra_rotD50"] = spectra[mask]
        subset.at[idx_rec, "spectra_periods"] = periods[mask]

    # End of flatfile filtering
    if len(subset) > 0:
        return subset
    else:
        return None


### Utils for Other Plots ###
def get_dist_label(dist_type):
    """
    Return string representing required distance type.
    """
    if dist_type == 'repi':
        return 'Repi (km)'
    elif dist_type == 'rrup':
        return 'Rrup (km)'
    elif dist_type == 'rjb':
        return 'Rjb (km)'
    else:
        assert dist_type == 'rhypo'
        return 'Rhypo (km)'


def update_ratio_plots(mag, imt, m, i, dep, vs30, minR, maxR, r_vals, imt_list, dist_type):
    """
    Add titles and axis labels to ratio plots.
    """
    # Get distance type label
    dt_label = get_dist_label(dist_type)    

    # Bottom row only
    if i == len(imt_list)-1:
        pyplot.xlabel(dt_label, fontsize='12')

    # Top row only
    if i == 0:
        pyplot.title(f'Mw={mag}, depth={dep}km, vs30={vs30}m/s', fontsize='12')

    # Left row only
    if m == 0:
        pyplot.ylabel('GMM/baseline for %s' %str(imt), fontsize='14')

    # Set xlims
    min_r_val = min(r_vals[r_vals>=1])
    pyplot.xlim(np.max([min_r_val, minR]), maxR)
    

def filter_flatfile(data, mag, depth, vs30, dist_type):
    """
    Filter by mag, depth, vs30 and distance type.

    NOTE: Used for filtering of a provided GEM format flatfile for
    both trellis and spectra plotting.
    """
    # Add rhypo dist
    if dist_type == "rhypo":
        data["rhypo_dist"] = np.sqrt(
            data["epi_dist"]**2 + data["ev_depth_km"]**2)

    # Filter by magnitude, depth and vs30
    subset = data.loc[
        (data.Mw.between(mag - MAG_LIM, mag + MAG_LIM)) &
        (data.ev_depth_km.between(depth - DEP_LIM, depth + DEP_LIM)) & 
        (data.vs30_m_sec.between(vs30 - VS30_LIM, vs30 + VS30_LIM))
        ].reset_index(drop=True)
    
    return subset