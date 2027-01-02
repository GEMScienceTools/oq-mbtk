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
Module to manage GMPE residual plotting functions.
"""
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from scipy.stats import norm

from openquake.hazardlib.imt import from_string
from openquake.smt.utils import COLORS, MARKERS
from openquake.smt.residuals.gmpe_residuals import (Residuals,
                                                    SingleStationAnalysis,
                                                    get_residual_units)
from openquake.smt.residuals.residual_plotter_utils import (
                                                    _get_residual_label,
                                                    _get_residuals_density_distribution,
                                                    get_scatter_data,
                                                    _get_residual_means_and_stds)


# Distance types which can be negative
SIGNED_DISTANCES = ("rx", "rcdpp")


### General Utils
def manage_imts(residuals):
    """
    Get a dataframe of the PGA and SA IMTs of the residuals object sorted by
    period (the other IMTs cannot be plotted versus period).
    """
    x_with_imt = pd.DataFrame(
        [(from_string(imt).period, imt) for imt in residuals.imts
         if imt == 'PGA' or imt.startswith('SA(')],
        columns=['imt_float', 'imt_str'])

    # Check enough IMTs to plot w.r.t. period
    if len(x_with_imt) < 2:
        raise ValueError('Cannot plot w.r.t. period (less than 2 PGA/SA IMTs).')

    return x_with_imt.sort_values('imt_float', ignore_index=True)


def get_sigma_label(res_type):
    """
    Return the label for the plots required for the
    given component of the residual.
    """
    if res_type == 'Total':
        return 'Total Res.'
    elif res_type == 'Inter event':
        return 'Between-Event Res.'
    else:
        assert res_type == 'Intra event'
        return 'Within-Event Res.'


def get_gmpe_label(gmpe):
    """
    Distinguishing legend label for a GMPE that also encodes any toml
    kwargs (e.g. region, saturation_region), so that aliases sharing the
    same base class (e.g. AbrahamsonGulerce2020SInterSouthAmerica vs
    AbrahamsonGulerce2020SInter) do not collapse to identical entries.
    """
    toml_content = str(gmpe)
    match = re.search(r'\[([^\]]+)\]', toml_content)
    if match is None:
        return toml_content
    class_name = match.group(1)

    tail = toml_content[toml_content.find(']', match.start()) + 1:]
    kwargs = []
    for line in tail.splitlines():
        line = line.strip()
        if not line:
            continue
        k, v = line.split('=', 1)
        kwargs.append(f"{k.strip()}={v.strip().strip(chr(34))}")

    if kwargs:
        return f"{class_name} ({', '.join(kwargs)})"
    return class_name


class BaseResidualPlot(object):
    """
    Abstract-like class to create a Residual plot of strong ground motion
    residuals
    """
    # Class attributes passed to matplotlib xlabel, ylabel and title methods
    xlabel_styling_kwargs = dict(fontsize=12)
    ylabel_styling_kwargs = dict(fontsize=12)
    title_styling_kwargs = dict(fontsize=12)

    # Width and height (inches) if the GMPE has each of the residual types
    default_figure_size = (8, 8)

    def __init__(self,
                 residuals,
                 gmpe,
                 imt,
                 filename,
                 figure_size=None):
        """
        Initializes a BaseResidualPlot

        :param residuals:
            Residuals as instance of :class:
            openquake.smt.residuals.gmpe_residuals.Residuals
        :param str gmpe: Choice of GMPE
        :param str imt: Choice of IMT
        :param filename: Path (or file object) the plot is saved to. The file
            format is taken from the extension of the path
        :param tuple figure_size: Width and height of the figure in inches. The
            default depends on the residual types of the GMPE
        """
        self._assertion_check(residuals)
        self.residuals = residuals
        if gmpe not in residuals.gmpe_list:
            raise ValueError("No residual data found for GMPE %s" % gmpe)
        if imt not in residuals.imts:
            raise ValueError("No residual data found for IMT %s" % imt)
        self.gmpe = gmpe
        self.imt = imt
        self.filename = filename

        # Adjust plot aspect ratio if only total residual for GMPE
        if len(residuals.types[gmpe][imt]) == 1:
            self.figure_size = figure_size or (8, 6)
        else:
            self.figure_size = figure_size or self.default_figure_size

        self.create_plot()

    def _assertion_check(self, residuals):
        """
        Checks that residuals is an instance of the residuals class.
        """
        assert isinstance(residuals, Residuals)

    def create_plot(self):
        """
        Creates a residual plot.
        """
        data = self.get_plot_data()
        fig = plt.figure(figsize=self.figure_size)
        fig.set_layout_engine('tight')
        for tloc, res_type in enumerate(data, 1): # One row per residual type
            self._residual_plot(fig.add_subplot(len(data), 1, tloc), data[res_type], res_type)
        self._save_figure(fig)

    def _save_figure(self, fig):
        """
        Align the y-axis labels of the plots and save the figure.
        """
        fig.align_ylabels()
        for ax in fig.axes:
            ax.spines[:].set_in_layout(False) # Slow and within the axes anyway
        for _ in range(2): # The first layout can change the ticks
            fig.get_layout_engine().execute(fig)
        fig.set_layout_engine('none') # Otherwise repeated when saving
        plt.savefig(self.filename)
        plt.close()

    def _residual_plot(self, ax, res_data, res_type):
        """
        Plots the residual data on the given axis.
        """
        self.draw(ax, res_data, res_type)
        ax.grid()
        ax.set_xlim(*self.get_axis_xlim(res_data, res_type))
        ax.set_ylim(*self.get_axis_ylim(res_data, res_type))
        ax.set_xlabel(res_data['xlabel'], **self.xlabel_styling_kwargs)
        ax.set_ylabel(res_data['ylabel'], **self.ylabel_styling_kwargs)
        title_string = self.get_axis_title(res_data, res_type)
        if title_string:
            ax.set_title(title_string, **self.title_styling_kwargs)

    def get_axis_xlim(self, res_data, res_type):
        """
        Sets the x-axis limit for each `Axes` object (sub-plot).
        This method can be overridden by subclasses, by default it returns
        None, None (i.e., automatic axis limit).

        :param res_data: the residual data to be plotted. It's one of
            the values of the dict returned by `self.get_plot_data`
            (`res_type` is the corresponding key): it is a dict with
            at least the mandatory keys 'x', 'y' (both numeric arrays),
            'xlabel' and 'ylabel' (both strings). Other keys, if present,
            should be handled by sub-classes implementation, if needed
        :param res_type: string denoting the residual type such as, e.g.
            "Inter event". It's one of the keys of the dict returned by
            `self.get_plot_data` (`res_data` is the corresponding value)

        :return: a numeric tuple denoting the axis minimum and maximum.
            None's are allowed and delegate matplotlib for calculating the
            limits
        """
        return None, None

    def get_axis_ylim(self, res_data, res_type):
        """
        Sets the y-axis limit for each plot.
        This method can be overridden by subclasses, by default it returns
        None, None (i.e., automatic axis limit). See `get_axis_xlim` for the
        arguments and the returned limits.
        """
        return None, None

    def get_axis_title(self, res_data, res_type):
        """
        Sets the title for each plot.
        This method can be overridden by subclasses, by default it returns
        "" (i.e., no title). See `get_axis_xlim` for the arguments.
        """
        return ""

    def get_gmm_label(self):
        """
        Return the class name of the GMPE for the titles of the plots.
        """
        return f"[{self.residuals.gmpe_list[self.gmpe].__class__.__name__}]"


class ResidualHistogramPlot(BaseResidualPlot):
    """
    Abstract-like class to create histograms of strong ground motion residuals
    """
    def __init__(self,
                 residuals,
                 gmpe,
                 imt,
                 filename,
                 bin_width=0.5,
                 **kwargs):
        """
        Initializes a ResidualHistogramPlot object. Sub-classes need to
        implement (at least) the method `get_plot_data`.

        All arguments not listed below are described in
        `BaseResidualPlot.__init__`.

        :param bin_width: float denoting the bin width of the histogram.
            defaults to 0.5
        """
        self.bin_width = bin_width
        super(ResidualHistogramPlot, self).__init__(residuals,
                                                    gmpe,
                                                    imt,
                                                    filename=filename,
                                                    **kwargs)

    def draw(self, ax, res_data, res_type):
        bin_width = self.bin_width
        x, y = res_data['x'], res_data['y']
        # x is the lower edge of each bin
        ax.bar(x + bin_width / 2, y, width=0.95 * bin_width, color="LightSteelBlue",
               edgecolor="k")


class ResidualPlot(ResidualHistogramPlot):
    """
    Class to create a simple histrogram of strong ground motion residuals.
    """
    def get_plot_data(self):
        return _get_residuals_density_distribution(
            self.residuals, self.gmpe, self.imt, self.bin_width)

    def draw(self, ax, res_data, res_type):
        # Draw histogram
        super(ResidualPlot, self).draw(ax, res_data, res_type)
        # Draw normal distributions
        mean = res_data["mean"]
        stddev = res_data["stddev"]
        x = res_data['x']
        xdata = np.arange(x[0], x[-1] + self.bin_width + 0.01, 0.01)
        ax.plot(xdata,
                norm.pdf(xdata, mean, stddev),
                linestyle='-',
                color="LightSlateGrey",
                linewidth=2.0,
                label='Empirical')
        # Distribution expected for a perfect GMPE (only for normalised residuals)
        if self.residuals.normalise:
            exp_std = self.residuals.get_expected_stds(self.gmpe, self.imt)[res_type]
            xdata_norm_pdf = np.arange(-3,3,0.01)
            ax.plot(xdata_norm_pdf,
                    norm.pdf(xdata_norm_pdf, 0.0, exp_std),
                    linestyle='-',
                    color='k',
                    linewidth=2.0,
                    label=f'Expected (Std Dev = {exp_std:.2f})')
        ax.legend(loc='best', fontsize='xx-small')
        x_limit = max(abs(x[0]), abs(x[-1] + self.bin_width))
        ax.set_xlim(x_limit*-1,x_limit)

    def get_axis_title(self, res_data, res_type):
        return "%s - %s\n Mean = %7.3f, Std Dev = %7.3f" % (
            self.get_gmm_label(), get_sigma_label(res_type), res_data["mean"],
            res_data["stddev"])


class ResidualScatterPlot(BaseResidualPlot):
    """
    Abstract-like class to create scatter plots of strong ground motion
    residuals.
    """
    def __init__(self,
                 residuals,
                 gmpe,
                 imt,
                 filename,
                 plot_type='',
                 **kwargs):
        """
        Initializes a ResidualScatterPlot object. Sub-classes need to
        implement (at least) the method `get_plot_data`.

        All arguments not listed below are described in
        `BaseResidualPlot.__init__`.

        :param plot_type: string denoting if the plot x axis should be
            logarithmic (provide 'log' in case). Default: '' (no log x axis)
        """
        self.plot_type = plot_type
        super(ResidualScatterPlot, self).__init__(
            residuals, gmpe, imt, filename=filename, **kwargs)
        
    def get_axis_xlim(self, res_data, res_type):
        return np.floor(np.min(res_data['x'])), np.ceil(np.max(res_data['x']))

    def get_axis_ylim(self, res_data, res_type):
        ylim = np.ceil(np.nanmax(np.fabs(res_data['y']))) + 1.0
        return -ylim, ylim
    
    def get_axis_title(self, res_data, res_type):
        return "%s - %s" % (self.get_gmm_label(), get_sigma_label(res_type))

    def draw(self, ax, res_data, res_type):
        plot = ax.semilogx if self.plot_type == "log" else ax.plot
        plot(res_data['x'], res_data['y'], 'o', markeredgecolor='Gray',
             markerfacecolor='LightSteelBlue', label='residual')

        ax.scatter(res_data['bin_midpoints'], res_data['mean_res'],
                   marker='s', color='b', label='mean', zorder=4)

        ax.axhline(0, color='k', linestyle='--', linewidth=1.25, zorder=100)

        ax.legend(loc='upper right', fontsize='xx-small')


class ResidualWithDistance(ResidualScatterPlot):
    """
    Class to create a simple scatter plot of strong ground motion
    residuals (y-axis) versus distance (x-axis).
    """
    def __init__(self,
                 residuals,
                 gmpe, 
                 imt,
                 filename,
                 plot_type='linear',
                 distance_type="rrup",
                 **kwargs):
        """
        Initializes a ResidualWithDistance object.

        All arguments not listed below are described in
        `ResidualScatterPlot.__init__`. Note that `plot_type` is 'linear' by
        default.

        :param distance_type: string denoting the distance type to be
            used - it defaults to 'rrup'. The distance types which can be
            negative ('rx' and 'rcdpp') cannot be used with a log x axis
        """
        if plot_type == "log" and distance_type in SIGNED_DISTANCES:
            raise ValueError(f"{distance_type} can be negative so it cannot be "
                             f"plotted using a log axis")
        self.distance_type = distance_type
        super(ResidualWithDistance, self).__init__(residuals, gmpe, imt,
                                                   filename=filename,
                                                   plot_type=plot_type,
                                                   **kwargs)

    def get_plot_data(self):
        return get_scatter_data(
            self.residuals, self.gmpe, self.imt, "distance", self.distance_type)

    def draw(self, ax, res_data, res_type):
        x = res_data['x']
        if self.plot_type == "log":
            # Plot distances of 0 to 0.1 km at the lower limit of the axis
            x = np.where((x >= 0) & (x < 0.1), 0.1, x)
        super().draw(ax, {**res_data, 'x': x}, res_type)

    def get_axis_xlim(self, res_data, res_type):
        x = res_data['x']
        if self.plot_type == "log":
            return 0.1, 10.0 ** (np.ceil(np.log10(np.nanmax(x))))
        else:
            if self.distance_type in SIGNED_DISTANCES:
                return np.nanmin(x), np.nanmax(x)
            else:
                return 0, np.nanmax(x)


class ResidualWithMagnitude(ResidualScatterPlot):
    """
    Class to create a simple scatter plot of strong ground motion
    residuals (y-axis) versus magnitude (x-axis).
    """
    def get_plot_data(self):
        return get_scatter_data(self.residuals, self.gmpe, self.imt, "magnitude")


class ResidualWithDepth(ResidualScatterPlot):
    """
    Class to create a simple scatter plot of strong ground motion
    residuals (y-axis) versus depth (x-axis).
    """
    def get_plot_data(self):
        return get_scatter_data(self.residuals, self.gmpe, self.imt, "depth")


class ResidualWithVs30(ResidualScatterPlot):
    """
    Class to create a simple scatter plot of strong ground motion
    residuals (y-axis) versus Vs30 (x-axis).
    """
    def get_plot_data(self):
        return get_scatter_data(self.residuals, self.gmpe, self.imt, "vs30")

    def get_axis_xlim(self, res_data, res_type):
        x = res_data['x']
        return np.min(x)-20, np.max(x)+20


### Utils for ranking metrics
def _check_computed(residuals, attribute, metric):
    """
    Raise an error if the values of the given ranking metric have not been
    computed.
    """
    if not hasattr(residuals, attribute):
        raise ValueError(f"The user must first compute {metric}.")


def _plot_metric_with_period(residuals, values, ylabel, filename):
    """
    Plot the values of a ranking metric for each GMPE (y-axis) versus
    period (x-axis).

    :param values: The value of the metric per GMPE and IMT
    """
    x_with_imt = manage_imts(residuals)
    _, ax = plt.subplots(figsize=(10, 8))
    for i, gmpe in enumerate(residuals.gmpe_list):
        color = COLORS[i % len(COLORS)]
        y_vals = [values[gmpe][imt] for imt in x_with_imt.imt_str]
        ax.scatter(x_with_imt.imt_float, y_vals, color=color)
        ax.plot(x_with_imt.imt_float, y_vals, color=color,
                label=get_gmpe_label(residuals.gmpe_list[gmpe]))
    ax.margins(x=0)
    ax.set_xlabel('Period (s)', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
              ncol=1, fontsize=12, borderaxespad=0.)
    ax.grid()
    plt.savefig(filename, bbox_inches='tight')
    plt.close()


def _get_weights(residuals, scores, metric, filename):
    """
    Get the weight of each GMPE per IMT and averaged over the IMTs. They are
    added to the residuals object and exported to a table if required.

    :param scores: Dataframe with a column of scores per GMPE and a row per
        IMT. The weights are the scores normalised to sum to one for each IMT
    :param metric: Abbreviation of the ranking metric (LLH, EDR or STO)
    """
    # Get weight per GMM per IMT
    weights = scores.div(scores.sum(axis=1), axis=0)

    # Get weight per GMM averaged over the IMTs ("all" is all IMTs pooled together)
    weights.loc['Avg over imts'] = weights.drop('all', errors='ignore').mean(axis=0)
    weights.columns = weights.columns + f' {metric}-based weight'
    assert np.abs(weights.loc['Avg over imts'].sum() - 1.0) < 1E-09

    # Export table if required (might just want the weights)
    if filename is not None:
        weights.to_csv(filename, sep=',')

    # Add weights to residuals obj
    setattr(residuals, f"{metric.lower()}_weights", weights)


### Plotting of ranking metrics vs period
def plot_llh_with_period(residuals, filename):
    """
    Create a simple plot of loglikelihood values of Scherbaum et al. 2009
    (y-axis) versus period (x-axis).
    """
    _check_computed(residuals, "llh", "LLH")
    _plot_metric_with_period(residuals, residuals.llh, 'LLH', filename)


def plot_edr_with_period(residuals, filename):
    """
    Create plots of EDR, the median pred. correction factor and normalised MDE
    computed using Kale and Akkar (2013) (y-axis) versus period (x-axis).
    """
    _check_computed(residuals, "edr_values_wrt_imt", "EDR")
    base, ext = os.path.splitext(filename)
    for metric, ylabel, suffix in [("EDR", 'EDR', "_value"),
                                   ("sqrt Kappa", 'sqrt(k)', "_kappa"),
                                   ("MDE Norm", 'MDE Norm', "_MDE")]:
        values = {gmpe: residuals.edr_values_wrt_imt[gmpe][metric]
                  for gmpe in residuals.gmpe_list}
        _plot_metric_with_period(residuals, values, ylabel, base + suffix + ext)


def plot_sto_with_period(residuals, filename):
    """
    Definition to create plot of the stochastic area metric
    computed using Sunny et al. (2021) versus period (x-axis).
    """
    _check_computed(residuals, "stoch_areas_wrt_imt", "Stochastic Area")
    _plot_metric_with_period(
        residuals, residuals.stoch_areas_wrt_imt, 'Stochastic Area', filename)


### Functions for exporting tables of ranking metrics
def llh_table(residuals, filename):
    """
    Create a table of loglikelihood values per gmpe per
    imt (Scherbaum et al. 2009).
    """
    _check_computed(residuals, "llh", "LLH")
    llh_metrics = pd.DataFrame(residuals.llh)
    llh_metrics.columns = "LLH " + llh_metrics.columns
    llh_metrics.to_csv(filename, sep=',')


def llh_weights(residuals, filename=None):
    """
    Create a table of model weights per gmpe per imt based on sample
    loglikelihood (Scherbaum et al. 2009).
    """
    _check_computed(residuals, "llh", "LLH")
    _get_weights(residuals, 2.0 ** -pd.DataFrame(residuals.llh), "LLH", filename)


def edr_table(residuals, filename):
    """
    Create a table of MDE Norm, sqrt(kappa) and EDR gmpe per
    imt (Kale and Akkar, 2013).
    """
    _check_computed(residuals, "edr_values_wrt_imt", "EDR")

    # Get Kale and Akkar (2013) ranking metrics
    edr_dfs = []
    for gmpe in residuals.gmpe_list:
        edr = pd.DataFrame(residuals.edr_values_wrt_imt[gmpe])
        edr.loc['Avg over imts'] = edr.mean()
        edr.columns = edr.columns + ' ' + gmpe
        edr_dfs.append(edr)

    # Into final df
    edr_df = pd.concat(edr_dfs, axis=1)
    edr_df.to_csv(filename, sep=',')


def edr_weights(residuals, filename=None):
    """
    Create a table of model weights per imt based on Euclidean
    distance based ranking (Kale and Akkar, 2013).
    """
    _check_computed(residuals, "edr_values_wrt_imt", "EDR")
    edr_per_gmpe = pd.DataFrame({
        gmpe: residuals.edr_values_wrt_imt[gmpe]['EDR'] for gmpe in residuals.gmpe_list})
    _get_weights(residuals, edr_per_gmpe ** -1, "EDR", filename)


def sto_table(residuals, filename):
    """
    Create a table of stochastic area ranking metric per GMPE
    per imt (Sunny et al. 2021).
    """
    _check_computed(residuals, "stoch_areas_wrt_imt", "Stochastic Area")
    sto_metrics = pd.DataFrame(residuals.stoch_areas_wrt_imt)
    sto_metrics.loc['Avg over imts'] = sto_metrics.mean()
    sto_metrics.columns = "STO " + sto_metrics.columns
    sto_metrics.to_csv(filename, sep=',')


def sto_weights(residuals, filename=None):
    """
    Create a table of model weights per imt based on sample
    stochastic area (Sunny et al. 2021).
    """
    _check_computed(residuals, "stoch_areas_wrt_imt", "Stochastic Area")
    _get_weights(
        residuals, pd.DataFrame(residuals.stoch_areas_wrt_imt) ** -1, "STO", filename)


### Functions for plotting mean and sigma of residual dists vs period
def _set_residuals_means_and_stds_plots(
        residuals, res_dists, exp_stds, imts_to_plot):
    """
    Set the plots for the means and std devs of each residual component
    per gmpe vs period. The expected std devs are only used to set the
    y-axis limits.
    """
    # Create figure
    fig, ax = plt.subplots(nrows=3, ncols=2, figsize=(14, 14))

    # Plot mean of zero and (if normalised residuals) total sigma of 1
    for ax_idx in range(0, 3):
        ax[ax_idx, 0].plot(imts_to_plot.imt_float, np.zeros(len(imts_to_plot)),
                          color = 'k', linestyle = '--')
    if residuals.normalise:
        ax[0, 1].plot(imts_to_plot.imt_float, np.ones(len(imts_to_plot)),
                      color = 'k', linestyle = '--')

    # Compute some ylims and set some axis labels
    all_means = np.concatenate([df.loc['Mean'].values for df in res_dists.values()])
    all_sigmas = np.concatenate([df.loc['Std Dev'].values for df in res_dists.values()] +
                                [df.values.ravel() for df in exp_stds.values()])
    mean_bound = np.max([np.abs(np.nanmin(all_means)), np.abs(np.nanmax(all_means))])
    if residuals.normalise:
        sig_dev = np.nanmax(np.abs(all_sigmas - 1))
        sig_lims = (max(1 - sig_dev - 0.1, 0), 1 + sig_dev + 0.1) # Centre on 1
    else:
        sig_lims = (0, np.nanmax(all_sigmas) + 0.1)
    for ax_index in range(0, 3):
        ax[ax_index, 0].set_ylim(-mean_bound - 0.5, mean_bound + 0.5)
        ax[ax_index, 1].set_ylim(*sig_lims)
        ax[ax_index, 0].set_xlabel('Period (s)', fontsize=12)
        ax[ax_index, 1].set_xlabel('Period (s)', fontsize=12)
    for ax_index in range(0, 2):
        ax[2, ax_index].set_ylabel('Within-Event', fontsize=12)
        ax[1, ax_index].set_ylabel('Between-Event', fontsize=12)
        ax[0, ax_index].set_ylabel('Total', fontsize=12)
    units = get_residual_units(residuals.normalise)
    ax[0, 0].set_title(f'Mean of GMPE Residuals ({units})', fontsize=12)
    ax[0, 1].set_title(f'Std Dev of GMPE Residuals ({units})', fontsize=12)

    return fig, ax


def plot_residual_means_and_stds(
        ax,
        res_dists,
        mean_or_std,
        gmpe,
        imts_to_plot,
        marker_inp,
        color_inp):
    """
    Plot means and standard deviation of residual distributions
    for given GMPE.
    """
    # Get column of the axes
    col = ['Mean', 'Std Dev'].index(mean_or_std)

    # Plot each residual type (only total sigma for some GMMs)
    for row, res_type in enumerate(['Total', 'Inter event', 'Intra event']):
        values = res_dists[res_type][gmpe].loc[mean_or_std]
        if not values.isna().all():
            ax[row, col].scatter(imts_to_plot.imt_float,
                                 values,
                                 label=get_gmpe_label(gmpe),
                                 color=color_inp,
                                 marker=marker_inp)

    return ax


def plot_expected_stds(ax, exp_stds, imts_to_plot, color_inp):
    """
    Plot the inter-event and intra-event standard deviations expected for
    the normalised residuals of a GMPE which exactly represents the data.
    """
    for row, res_type in ((1, "Inter event"), (2, "Intra event")):
        if res_type in exp_stds: # Only total sigma for some GMMs
            ax[row, 1].plot(imts_to_plot.imt_float,
                            exp_stds[res_type],
                            color=color_inp,
                            linestyle='--')

    return ax


def plot_residual_means_and_stds_with_period(residuals, filename):
    """
    Create a simple plot of means and standard deviations of each
    GMPE (y-axis) versus period (x-axis). The titles state if the
    residuals are normalised by the GMPE sigma or in ln units. For
    normalised residuals the dashed lines show the standard deviations
    expected for a GMPE which exactly represents the data.
    """
    # Manage IMTs
    imts_to_plot = manage_imts(residuals)
            
    # Get distributions of residuals per gmm and imt 
    res_dists = _get_residual_means_and_stds(residuals, imts_to_plot.imt_str)

    # Get std devs expected for a perfect gmm (only for normalised residuals)
    exp_stds = {}
    if residuals.normalise:
        exp_stds = {gmpe: pd.DataFrame([residuals.get_expected_stds(gmpe, imt)
                                        for imt in imts_to_plot.imt_str])
                    for gmpe in residuals.gmpe_list}

    # Set plots
    fig, ax = _set_residuals_means_and_stds_plots(
        residuals, res_dists, exp_stds, imts_to_plot)

    # Define colours and markers for GMPEs
    gmpe_colors = {gmpe: COLORS[i % len(COLORS)] for i, gmpe in enumerate(residuals.gmpe_list)}
    gmpe_markers = {gmpe: MARKERS[i % len(MARKERS)] for i, gmpe in enumerate(residuals.gmpe_list)}

    # Plot data
    for gmpe in residuals.gmpe_list.keys():

        # Assign colour and marker to each gmpe
        color_inp = gmpe_colors[gmpe]
        marker_inp = gmpe_markers[gmpe]
                
        # Plot means
        ax = plot_residual_means_and_stds(
            ax, res_dists, "Mean", gmpe, imts_to_plot, marker_inp, color_inp)
       
        # Plot sigma
        ax = plot_residual_means_and_stds(
            ax, res_dists, "Std Dev", gmpe, imts_to_plot, marker_inp, color_inp)

        # Plot expected sigma
        if residuals.normalise:
            ax = plot_expected_stds(ax, exp_stds[gmpe], imts_to_plot, color_inp)

    # Add grid to each axis
    for i in range(ax.shape[0]):
        for j in range(ax.shape[1]):
            ax[i, j].grid()

    # Add legend outside the figure, vertically centred against the grid
    handles, labels = ax[0, 0].get_legend_handles_labels()
    ax[1, 1].legend(handles, labels, loc='center left',
                    bbox_to_anchor=(1.02, 0.5),
                    ncol=1, fontsize=8, borderaxespad=0.)

    plt.savefig(filename, bbox_inches='tight')
    plt.close()


def residual_means_and_stds_table(residuals, filename):
    """
    Create a table of mean and standard deviation for total,
    inter-event and intra-event residual distributions (the
    first cell states the units of the residuals).
    """
    # Retrieve mean and stddev for each
    res_dists = _get_residual_means_and_stds(
        residuals, residuals.imts, missing='Total sigma only')

    combined_df = pd.concat(res_dists.values())
    combined_df.index = ['Total Mean', 'Total Std Dev',
                         'Inter-Event Mean', 'Inter-Event Std Dev',
                         'Intra-Event Mean', 'Intra-Event Std Dev']
    units = get_residual_units(residuals.normalise)
    combined_df.columns.names = [f'Residuals ({units})', None]
    
    combined_df.to_csv(filename, sep=',')


### Plotting of single station residual analysis results
class SingleStationPlot(BaseResidualPlot):
    """
    Abstract-like class to create plots of single-station residuals
    """
    default_figure_size = (9, 9)

    def _assertion_check(self, residuals):
        """
        Checks that residuals is an instance of the single-station class.
        """
        assert isinstance(residuals, SingleStationAnalysis)

    def get_site_vals(self, vals_per_site):
        """
        Stack the values of each site, and get the x-axis value for each one of
        them (the sites are plotted at 0.5, 1.5, 2.5 etc).
        """
        if not any(map(len, vals_per_site)):
            raise ValueError(
                f"None of the stations have observed values for {self.imt}")
        xvals = [np.full(len(vals), i + 0.5) for i, vals in enumerate(vals_per_site)]

        return np.concatenate(xvals), np.concatenate(vals_per_site)

    def set_site_axis(self, ax, vals, ylabel, title):
        """
        Set the limits, labels and title of an axis with the sites on the
        x-axis and the given values on the y-axis.
        """
        site_ids = self.residuals.site_ids
        ax.set_xlim(0, len(site_ids))
        ax.set_xticks(np.arange(len(site_ids)) + 0.5)
        ax.set_xticklabels(site_ids, rotation="vertical")
        ylim = np.ceil(np.nanmax(np.fabs(vals))) + 1.0
        ax.set_ylim(-ylim, ylim)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=11)
        ax.grid()


class ResidualWithSite(SingleStationPlot):
    """
    Plot total, inter-event and intra-event single-station residuals
    for the selected sites, GMPE and intensity measure.
    """
    def get_plot_data(self):
        """
        Get single station analysis residual data.
        """
        data = {}
        for res_type in self.residuals.types[self.gmpe][self.imt]:
            vals_per_site = [site.residuals[self.gmpe][self.imt][res_type]
                             for site in self.residuals.site_residuals]
            # The inter-event is nan for events without obs values for the IMT
            data[res_type] = self.get_site_vals(
                [vals[pd.notnull(vals)] for vals in vals_per_site])

        return data

    def _residual_plot(self, ax, res_data, res_type):
        """
        Plot residuals per site.
        """
        xvals, yvals = res_data
        ax.scatter(xvals,
                   yvals,
                   marker='o',
                   edgecolor='Gray',
                   facecolor='LightSteelBlue',
                   zorder=-32)
        self.set_site_axis(
            ax, yvals, _get_residual_label(self.residuals, self.imt),
            f"{self.get_gmm_label()} - {self.imt} - {get_sigma_label(res_type)}")


class IntraEventResidualWithSite(SingleStationPlot):
    """
    Create plots of intra-event residual components for the
    site selection, GMPEs and intensity measures considered.
    The components are always plotted in natural-log units.
    """
    def create_plot(self):
        """
        Creates three plots:
        1) Plot of the intra-event residual per record at each station.
        2) Plot of the site term (average intra-event per site).
        3) Plot of the remainder-residual (intra per rec minus avg intra per site).
        """
        if 'Intra event' not in self.residuals.types[self.gmpe][self.imt]:
            warnings.warn('This implementation of %s GMPE does not have a mixed'
                          ' effects sigma model - plotting skipped' % self.gmpe,
                          stacklevel=3)
            return

        # Compute the components if not already done
        if not hasattr(self.residuals, "phi_ss"):
            self.residuals.station_residual_statistics()

        fig = plt.figure(figsize=self.figure_size)
        fig.set_layout_engine('tight')
        self._plot_deltaW_es(fig.add_subplot(311))
        self._plot_deltaS2S_s(fig.add_subplot(312))
        self._plot_deltaWS_es(fig.add_subplot(313))
        self._save_figure(fig)

    def _get_component(self, component):
        """
        Get the values of the given component for each site.
        """
        return [site.site_analysis[self.gmpe][self.imt][component]
                for site in self.residuals.site_residuals]

    def _get_label(self, symbol, separator=" "):
        """
        Get the y-axis label for the given component.
        """
        return f"{symbol}{separator}({self.imt}, {get_residual_units(normalise=False)})"

    def _get_title(self, sigma):
        """
        Get the title, which includes the given standard deviation.
        """
        gmm_label = get_gmpe_label(self.residuals.gmpe_list[self.gmpe])
        return f"[{gmm_label}] - {self.imt} ({sigma})"

    def _add_legend(self, ax):
        """
        Add the legend to the right of the axis so that it does not cover any
        of the sites.
        """
        ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=12)

    def _plot_deltaW_es(self, ax):
        """
        Plot the intra-event residuals. The mean at each site is deltaS2S_s and
        the standard deviation is phi_ss,s.
        """
        xvals, deltaW_es = self.get_site_vals(self._get_component("deltaW_es"))
        ax.plot(xvals, deltaW_es,
                'x', markeredgecolor='k', markerfacecolor='k', markersize=8,
                zorder=-32, label=r'$\delta W_{es}$')
        ax.errorbar(np.arange(len(self.residuals.site_ids)) + 0.5,
                    self._get_component("deltaS2S_s"),
                    yerr=self._get_component("phi_ss,s"),
                    ecolor="r",
                    elinewidth=3.0,
                    barsabove=True,
                    fmt="s",
                    mfc="r",
                    mec="k",
                    ms=6,
                    label='Error bar')

        # Not strictly phi because here not computing on per-eq basis
        phi = np.std(deltaW_es, ddof=1)
        ax.plot(xvals, np.full(len(xvals), phi), 'k--', linewidth=2.)
        ax.plot(xvals, np.full(len(xvals), -phi), 'k--', linewidth=2, label=r'+/- $\phi$')
        self.set_site_axis(ax, deltaW_es, self._get_label(r'$\delta W_{es}$'),
                           self._get_title("Std Dev = %8.5f" % phi))
        self._add_legend(ax)

    def _plot_deltaS2S_s(self, ax):
        """
        Plot the site terms (i.e. the average intra-event residual per site).
        """
        mean_deltaS2S = self.residuals.mean_deltaS2S[self.gmpe][self.imt]
        phi_S2S = self.residuals.phi_S2S[self.gmpe][self.imt]
        deltaS2S_s = self._get_component("deltaS2S_s")
        xmean = np.arange(len(deltaS2S_s)) + 0.5
        nxm = np.ones(len(xmean))
        ax.plot(xmean, deltaS2S_s,
                's', markeredgecolor='k', markerfacecolor='LightSteelBlue', markersize=8,
                zorder=-32, label=r'$\delta S2S_S$')
        ax.plot(xmean, (mean_deltaS2S - phi_S2S) * nxm, "k--", linewidth=1.5)
        ax.plot(xmean, (mean_deltaS2S + phi_S2S) * nxm,
                "k--", linewidth=1.5, label=r'+/- $\phi_{S2S}$')
        ax.plot(xmean, mean_deltaS2S * nxm,
                "k-", linewidth=2, label=r'Mean $\delta S2S_S$')
        self.set_site_axis(ax, deltaS2S_s, self._get_label(r'$\delta S2S_S$'),
                           self._get_title(r'$\phi_{S2S}$ = %8.5f' % phi_S2S))
        self._add_legend(ax)

    def _plot_deltaWS_es(self, ax):
        """
        Plot the within-site residuals.
        """
        phi_ss = self.residuals.phi_ss[self.gmpe][self.imt]
        xvals, deltaWS_es = self.get_site_vals(self._get_component("deltaWS_es"))
        xmean = np.arange(len(self.residuals.site_ids)) + 0.5
        ax.plot(xvals, deltaWS_es, 'x', markeredgecolor='k', markerfacecolor='k',
                markersize=8, zorder=-32, label=r'$\delta WS_{es}$')
        ax.plot(xmean, np.full(len(xmean), -phi_ss), "k--", linewidth=1.5)
        ax.plot(xmean, np.full(len(xmean), phi_ss), "k--", linewidth=1.5,
                label=r'+/- $\phi_{SS}$')
        self.set_site_axis(
            ax, deltaWS_es,
            self._get_label(r'$\delta WS_{es} = \delta W_{es} - \delta S2S_S$', "\n"),
            self._get_title(r'$\phi_{SS}$ = %8.5f' % phi_ss))
        self._add_legend(ax)
