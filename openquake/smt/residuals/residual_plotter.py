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
from copy import deepcopy
from scipy.stats import norm

from openquake.hazardlib.imt import from_string
from openquake.smt.utils import COLORS, MARKERS
from openquake.smt.residuals.gmpe_residuals import (Residuals,
                                                    SingleStationAnalysis,
                                                    get_residual_units)
from openquake.smt.residuals.residual_plotter_utils import (
                                                    _get_residual_label,
                                                    _get_residuals_density_distribution,
                                                    residuals_with_magnitude,
                                                    residuals_with_vs30,
                                                    residuals_with_distance,
                                                    residuals_with_depth,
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

    def __init__(self,
                 residuals,
                 gmpe,
                 imt,
                 filename,
                 figure_size=None):
        """
        Initializes a BaseResidualPlot

        :param residuals:
            Residuals as instance of :class: openquake.smt.gmpe_residuals.Residuals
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
        self.num_plots = len(residuals.types[gmpe][imt])

        # Adjust plot aspect ratio if only total residual for GMPE
        if hasattr(residuals, 'residuals'):
            res_dict = residuals.residuals[gmpe][imt]
            if 'Inter event' not in res_dict and 'Intra event' not in res_dict:
                self.figure_size = figure_size or (8, 6)
            else:
                self.figure_size = figure_size or (8, 8)
        elif hasattr(residuals, 'site_residuals'):
            res_dict = residuals.site_residuals[0].residuals[gmpe][imt]
            if 'Inter event' not in res_dict and 'Intra event' not in res_dict:
                self.figure_size = figure_size or (8, 6)
            else:
                self.figure_size = figure_size or (9, 9)
            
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
        nrow, ncol = self.get_subplots_rowcols()
        for tloc, res_type in enumerate(data.keys(), 1):
            self._residual_plot(plt.subplot(nrow, ncol, tloc), data[res_type], res_type)
        plt.savefig(self.filename)
        plt.close()

    def _residual_plot(self, ax, res_data, res_type):
        """
        Plots the residual data on the given axis. This method should in
        principle not be overridden by sub-classes.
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

    def get_axis_title(self, res_data, res_type):
        """
        Sets the title for each plot.
        This method can be overridden by subclasses, by default it returns
        "" (i.e., no title).

        :param res_data: the residual data to be plotted. It's one of
            the values of the dict returned by `self.get_plot_data`
            (`res_type` is the corresponding key): it is a dict with
            at least the mandatory keys 'x', 'y' (both numeric arrays),
            'xlabel' and 'ylabel' (both strings). Other keys, if present,
            should be handled by sub-classes implementation, if needed
        :param res_type: string denoting the residual type such as, e.g.
            "Inter event". It's one of the keys of the dict returned by
            `self.get_plot_data` (`res_data` is the corresponding value)

        :return: a string denoting the axis title
        """
        return ""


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

    def get_subplots_rowcols(self):
        if self.num_plots > 1:
            nrow = 3
            ncol = 1
        else:
            nrow = 1
            ncol = 1
        return nrow, ncol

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
        sigma_label = get_sigma_label(res_type)
        gmm_label = f"[{self.residuals.gmpe_list[self.gmpe].__class__.__name__}]"
        return "%s - %s\n Mean = %7.3f, Std Dev = %7.3f" % (
            gmm_label, sigma_label, res_data["mean"], res_data["stddev"])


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
        
    def get_subplots_rowcols(self):
        if self.num_plots > 1:
            nrow = 3
            ncol = 1
        else:
            nrow = 1
            ncol = 1
        return nrow, ncol

    def get_axis_xlim(self, res_data, res_type):
        return np.floor(np.min(res_data['x'])), np.ceil(np.max(res_data['x']))

    def get_axis_ylim(self, res_data, res_type):
        ylim = np.ceil(np.nanmax(np.fabs(res_data['y']))) + 1.0
        return -ylim, ylim
    
    def get_axis_title(self, res_data, res_type):
        sigma_label = get_sigma_label(res_type)
        gmm_label = f"[{self.residuals.gmpe_list[self.gmpe].__class__.__name__}]"
        return "%s - %s" %(gmm_label, sigma_label)

    def draw(self, ax, res_data, res_type):
        x, y = res_data['x'], res_data['y']
        pts_styling_kwargs = dict(
            markeredgecolor='Gray', markerfacecolor='LightSteelBlue', label='residual')
        
        if self.plot_type == "log":
            ax.semilogx(x, y, 'o', **pts_styling_kwargs)
            
            ax.scatter(res_data['bin_midpoints'],res_data['mean_res'],
                       marker='s', color='b', label='mean', zorder=4)
            
        else:
            ax.plot(x, y, 'o', **pts_styling_kwargs)
            
            ax.scatter(res_data['bin_midpoints'],res_data['mean_res'],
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
        return residuals_with_distance(self.residuals,
                                       self.gmpe,
                                       self.imt,
                                       self.distance_type)

    def draw(self, ax, res_data, res_type):
        x = res_data['x']
        if self.plot_type == "log":
            # Plot distances of 0 to 0.1 km at the lower limit of the axis
            x = np.where((x >= 0) & (x < 0.1), 0.1, x)
        super().draw(ax, {**res_data, 'x': x}, res_type)

    def get_subplots_rowcols(self):
        # Inter-event residual is not plotted against distance, so drop the
        # third panel when the GMPE has inter/intra decomposition
        if self.num_plots > 1:
            return 2, 1
        return 1, 1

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
        return residuals_with_magnitude(self.residuals, self.gmpe, self.imt)


class ResidualWithDepth(ResidualScatterPlot):
    """
    Class to create a simple scatter plot of strong ground motion
    residuals (y-axis) versus depth (x-axis).
    """
    def get_plot_data(self):
        return residuals_with_depth(self.residuals, self.gmpe, self.imt)


class ResidualWithVs30(ResidualScatterPlot):
    """
        Class to create a simple scatter plot of strong ground motion
        residuals (y-axis) versus Vs30 (x-axis).
    """
    def get_plot_data(self):
        return residuals_with_vs30(self.residuals, self.gmpe, self.imt)

    def get_subplots_rowcols(self):
        # Inter-event residual is not plotted against vs30, so drop the third
        # panel when the GMPE has inter/intra decomposition
        if self.num_plots > 1:
            return 2, 1
        return 1, 1

    def get_axis_xlim(self, res_data, res_type):
        x = res_data['x']
        return np.min(x)-20, np.max(x)+20


### Plotting of ranking metrics vs period
def plot_llh_with_period(residuals, filename):
    """
    Create a simple plot of loglikelihood values of Scherbaum et al. 2009
    (y-axis) versus period (x-axis).
    """
    # Check have computed LLH
    if not hasattr(residuals, "llh"):
        raise ValueError("The user must first compute LLH.")

    # Manage IMTs
    x_llh = manage_imts(residuals)

    # Plot LLH values w.r.t. period
    llh_with_imt = pd.DataFrame(residuals.llh).loc[x_llh.imt_str]
    fig_llh, ax_llh = plt.subplots(figsize=(10, 8))
    for i, gmpe in enumerate(residuals.gmpe_list):
        color = COLORS[i % len(COLORS)]
        y_llh = np.array(llh_with_imt[gmpe])
        ax_llh.scatter(x_llh.imt_float, y_llh, color=color)
        tmp = get_gmpe_label(residuals.gmpe_list[gmpe])
        ax_llh.plot(x_llh.imt_float, y_llh, color=color, label=tmp)
    ax_llh.margins(x=0)
    ax_llh.set_xlabel('Period (s)', fontsize='12')
    ax_llh.set_ylabel('LLH', fontsize='12')
    ax_llh.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  ncol=1, fontsize='12', borderaxespad=0.)
    ax_llh.grid()
    plt.savefig(filename, bbox_inches='tight')
    plt.close()
    

def plot_edr_with_period(residuals, filename):
    """
    Create plots of EDR, the median pred. correction factor and normalised MDE
    computed using Kale and Akkar (2013) (y-axis) versus period (x-axis).
    """
    # Check have computed EDR
    if not hasattr(residuals, "edr_values_wrt_imt"):
        raise ValueError("The user must first compute EDR.")

    # Manage IMTs
    x_with_imt = manage_imts(residuals)

    # Plot EDR w.r.t. period
    fig_EDR, ax_EDR = plt.subplots(figsize=(10, 8))
    for i, gmpe in enumerate(residuals.gmpe_list):
        color = COLORS[i % len(COLORS)]
        EDR_with_imt = pd.DataFrame(residuals.edr_values_wrt_imt[gmpe])
        y_EDR = EDR_with_imt.EDR.loc[x_with_imt.imt_str]
        tmp = get_gmpe_label(residuals.gmpe_list[gmpe])
        ax_EDR.scatter(x_with_imt.imt_float, y_EDR, color=color)
        ax_EDR.plot(x_with_imt.imt_float, y_EDR, color=color, label=tmp)
    ax_EDR.margins(x=0)
    ax_EDR.set_xlabel('Period (s)', fontsize='12')
    ax_EDR.set_ylabel('EDR', fontsize='12')
    ax_EDR.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  ncol=1, fontsize=12, borderaxespad=0.)
    ax_EDR.grid()
    base, ext = os.path.splitext(filename)
    plt.savefig(base + "_value" + ext, bbox_inches='tight')
    plt.close()

    # Plot median pred. correction factor w.r.t. period
    fig_kappa, ax_kappa = plt.subplots(figsize=(10, 8))
    for i, gmpe in enumerate(residuals.gmpe_list):
        color = COLORS[i % len(COLORS)]
        kappa_with_imt = pd.DataFrame(residuals.edr_values_wrt_imt[gmpe])
        y_kappa = kappa_with_imt["sqrt Kappa"].loc[x_with_imt.imt_str]
        tmp = get_gmpe_label(residuals.gmpe_list[gmpe])
        ax_kappa.scatter(x_with_imt.imt_float, y_kappa, color=color)
        ax_kappa.plot(x_with_imt.imt_float, y_kappa, color=color, label=tmp)
    ax_kappa.margins(x=0)
    ax_kappa.set_xlabel('Period (s)', fontsize='12')
    ax_kappa.set_ylabel('sqrt(k)', fontsize='12')
    ax_kappa.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                    ncol=1, fontsize=12, borderaxespad=0.)
    ax_kappa.grid()
    plt.savefig(base + "_kappa" + ext, bbox_inches='tight')
    plt.close()

    # Plot MDE w.r.t. period
    fig_MDE, ax_MDE = plt.subplots(figsize=(10, 8))
    for i, gmpe in enumerate(residuals.gmpe_list):
        color = COLORS[i % len(COLORS)]
        MDE_with_imt = pd.DataFrame(residuals.edr_values_wrt_imt[gmpe])
        y_MDE = MDE_with_imt["MDE Norm"].loc[x_with_imt.imt_str]
        tmp = get_gmpe_label(residuals.gmpe_list[gmpe])
        ax_MDE.scatter(x_with_imt.imt_float, y_MDE, color=color)
        ax_MDE.plot(x_with_imt.imt_float, y_MDE, color=color, label=tmp)
    ax_MDE.margins(x=0)
    ax_MDE.set_xlabel('Period (s)', fontsize='12')
    ax_MDE.set_ylabel('MDE Norm', fontsize='12')
    ax_MDE.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  ncol=1, fontsize=12, borderaxespad=0.)
    ax_MDE.grid()
    plt.savefig(base + "_MDE" + ext, bbox_inches='tight')
    plt.close()


def plot_sto_with_period(residuals, filename):
    """
    Definition to create plot of the stochastic area metric
    computed using Sunny et al. (2021) versus period (x-axis).
    """
    # Check have computed Stochastic Area
    if not hasattr(residuals, "stoch_areas_wrt_imt"):
        raise ValueError("The user must first compute Stochastic Area.")

    # Manage IMTs
    x_with_imt = manage_imts(residuals)
    
    # Plot stochastic area w.r.t. period
    fig_sto, ax_sto = plt.subplots(figsize=(10, 8))
    for i, gmpe in enumerate(residuals.gmpe_list):
        color = COLORS[i % len(COLORS)]
        sto_with_imt = pd.Series(residuals.stoch_areas_wrt_imt[gmpe])
        y_sto = sto_with_imt.loc[x_with_imt.imt_str]
        tmp = get_gmpe_label(residuals.gmpe_list[gmpe])
        ax_sto.scatter(x_with_imt.imt_float, y_sto, color=color)
        ax_sto.plot(x_with_imt.imt_float, y_sto, color=color, label=tmp)
    ax_sto.margins(x=0)
    ax_sto.set_xlabel('Period (s)', fontsize='12')
    ax_sto.set_ylabel('Stochastic Area', fontsize='12')
    ax_sto.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  ncol=1, fontsize=12, borderaxespad=0.)
    ax_sto.grid()
    plt.savefig(os.path.join(filename), bbox_inches='tight')
    plt.close()


### Functions for exporting tables of ranking metrics
def llh_table(residuals, filename):
    """
    Create a table of loglikelihood values per gmpe per
    imt (Scherbaum et al. 2009).
    """
    # Check have computed LLH
    if not hasattr(residuals, "llh"):
        raise ValueError("The user must first compute LLH.")
    
    # Get LLH per GMM per IMT
    llh_metrics = pd.DataFrame()
    for gmpe in residuals.gmpe_list:
        llh_metrics["LLH " + gmpe] = residuals.llh[gmpe]

    # Export table
    llh_metrics.to_csv(filename, sep=',')


def llh_weights(residuals, filename=None):
    """
    Create a table of model weights per gmpe per imt based on sample
    loglikelihood (Scherbaum et al. 2009).
    """       
    # Check have computed LLH
    if not hasattr(residuals, "llh"):
        raise ValueError("The user must first compute LLH.")

    # Get LLH weight per GMM per IMT
    llh_df = pd.DataFrame(residuals.llh)[list(residuals.gmpe_list)]
    weights = 2.0 ** -llh_df
    weights = weights.div(weights.sum(axis=1), axis=0)
    residuals.llh_weights = weights.to_dict(orient='index')
    llh_weights = pd.DataFrame(residuals.llh_weights)
    llh_weights = llh_weights.T  # GMMs as cols, IMTs as index

    # Get weight per GMM averaged over the IMTs ("all" is all IMTs pooled together)
    llh_weights.loc['Avg over imts'] = llh_weights.drop('all').mean(axis=0)
    llh_weights.columns = llh_weights.columns + ' LLH-based weight'
    assert np.abs(llh_weights.loc['Avg over imts'].sum() - 1.0) < 1E-09

    # Export table if required (might just want the weights)
    if filename is not None:
        llh_weights.to_csv(filename, sep=',')

    # Add llh weights to residuals obj
    setattr(residuals, "llh_weights", llh_weights)
    

def edr_table(residuals, filename):
    """
    Create a table of MDE Norm, sqrt(kappa) and EDR gmpe per
    imt (Kale and Akkar, 2013).
    """
    # Check have computed EDR
    if not hasattr(residuals, "edr_values_wrt_imt"):
        raise ValueError("The user must first compute EDR.")

    # Get Kale and Akkar (2013) ranking metrics
    edr_dfs = []
    for gmpe in residuals.gmpe_list:
        edr = pd.DataFrame(residuals.edr_values_wrt_imt[gmpe])
        means = []
        for metric in edr.columns: # Get average values over IMTs
            mean = edr[metric].mean()
            means.append(mean)
        edr.loc['Avg over imts'] = means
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
    # Check have computed EDR
    if not hasattr(residuals, "edr_values_wrt_imt"):
        raise ValueError("The user must first compute EDR.")

    # Get the EDR values from the residuals object
    edr_for_weights = residuals.edr_values_wrt_imt

    # Compute EDR based model weights
    edr_per_gmpe = pd.DataFrame({
        gmpe: edr_for_weights[gmpe]['EDR'] for gmpe in edr_for_weights})

    # Get weight per GMM per IMT
    edr_inv = edr_per_gmpe ** -1
    edr_weight = edr_inv.div(edr_inv.sum(axis=1), axis=0)
    
    # Get weight per GMM averaged over the IMTs
    avg_edr_weight = edr_weight.mean().to_frame().T
    avg_edr_weight.index = ['Avg over imts']
    
    # Into final df    
    edr_weights = pd.concat([edr_weight, avg_edr_weight])
    edr_weights.columns = edr_weights.columns + ' EDR-based weight'
    assert np.abs(edr_weights.loc['Avg over imts'].sum() - 1.0) < 1E-09

    # Export table if required (might just want the weights)
    if filename is not None:
        edr_weights.to_csv(filename, sep=',')

    # Add edr weights to residuals obj
    setattr(residuals, "edr_weights", edr_weights)


def sto_table(residuals, filename):
    """
    Create a table of stochastic area ranking metric per GMPE
    per imt (Sunny et al. 2021).
    """
    # Check have computed Stochastic Area
    if not hasattr(residuals, "stoch_areas_wrt_imt"):
        raise ValueError("The user must first compute Stochastic Area.")

    # Get stochastic area value per GMM per IMT
    sto_metrics = pd.DataFrame(residuals.stoch_areas_wrt_imt)
    sto_metrics.loc['Avg over imts'] = sto_metrics.mean()
    sto_metrics.columns = "STO " + sto_metrics.columns

    # Export table
    sto_metrics.to_csv(filename, sep=',')


def sto_weights(residuals, filename=None):
    """
    Create a table of model weights per imt based on sample
    stochastic area (Sunny et al. 2021).
    """       
    # Check have computed Stochastic Area
    if not hasattr(residuals, "stoch_areas_wrt_imt"):
        raise ValueError("The user must first compute Stochastic Area.")

    # Get required values
    sto_per_gmpe = pd.DataFrame(residuals.stoch_areas_wrt_imt)
    
    # Get weight per GMM per IMT
    sto_inv = sto_per_gmpe ** -1
    sto_weight = sto_inv.div(sto_inv.sum(axis=1), axis=0)

    # Get weight per GMM averaged over the IMTs
    avg_sto_weight_per_gmpe = {gmpe: np.mean(
        sto_weight[gmpe]) for gmpe in residuals.gmpe_list}

    # Into final df
    avg_sto_weights = pd.DataFrame(
        avg_sto_weight_per_gmpe, index=['Avg over imts']
        )
    sto_weights = pd.concat([sto_weight, avg_sto_weights])
    sto_weights.columns = sto_weights.columns + " STO-based weight"
    assert np.abs(sto_weights.loc['Avg over imts'].sum() - 1.0) < 1E-09

    # Export if required (might just want the weights)
    if filename is not None:
        sto_weights.to_csv(filename, sep=',')

    # Add stochastic area weights to residuals obj
    setattr(residuals, "sto_weights", sto_weights)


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
    all_means = np.concatenate([res_dists[0].loc['Mean'].values,
                                res_dists[1].loc['Mean'].values,
                                res_dists[2].loc['Mean'].values])
    all_sigmas = np.concatenate([res_dists[0].loc['Std Dev'].values,
                                 res_dists[1].loc['Std Dev'].values,
                                 res_dists[2].loc['Std Dev'].values,
                                 *[df.values.ravel() for df in exp_stds.values()]])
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
    # Get axes index
    if mean_or_std == 'Mean':
        i = 0
    elif mean_or_std == 'Std Dev':
        i = 1

    # Get gmpe label
    gmpe_label = get_gmpe_label(gmpe)

    # Plot intra/inter if data exists (only total sigma for some GMMs)
    has_inter_intra = not res_dists[1][gmpe].loc[mean_or_std].isna().all()
    if has_inter_intra:
        # Plot intra-event
        ax[2, i].scatter(imts_to_plot.imt_float,
                         res_dists[0][gmpe].loc[mean_or_std],
                         color=color_inp,
                         marker=marker_inp)
        # Plot inter-event
        ax[1, i].scatter(imts_to_plot.imt_float,
                         res_dists[1][gmpe].loc[mean_or_std],
                         color=color_inp,
                         marker=marker_inp)

    # Plot total
    ax[0, i].scatter(imts_to_plot.imt_float,
                     res_dists[2][gmpe].loc[mean_or_std],
                     label=gmpe_label,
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
    stats = {}
    for gmpe in residuals.gmpe_list:
        for imt in residuals.imts:
            stats[gmpe, imt] = residuals.get_residual_statistics_for(gmpe, imt)
    
    mean_sigma_intra, mean_sigma_inter, mean_sigma_total = {}, {}, {}
    dummy_values = {'Mean': 'Total sigma only', 'Std Dev': 'Total sigma only'}
    for gmpe in residuals.gmpe_list:
        for imt in residuals.imts:
            mean_sigma_total[gmpe, imt] = stats[gmpe, imt]['Total']
            if ('Intra event' in residuals.residuals[gmpe][imt] and
                'Inter event' in residuals.residuals[gmpe][imt]):
                mean_sigma_intra[gmpe, imt] = stats[gmpe, imt]['Intra event']
                mean_sigma_inter[gmpe, imt] = stats[gmpe, imt]['Inter event']
            else:
                mean_sigma_intra[gmpe, imt] = dummy_values
                mean_sigma_inter[gmpe, imt] = dummy_values

    mean_sigma_intra_df = pd.DataFrame(mean_sigma_intra)
    mean_sigma_inter_df = pd.DataFrame(mean_sigma_inter)
    mean_sigma_total_df = pd.DataFrame(mean_sigma_total)
    
    combined_df = pd.concat(
        [mean_sigma_total_df, mean_sigma_inter_df, mean_sigma_intra_df])
    combined_df.index = ['Total Mean', 'Total Std Dev',
                         'Inter-Event Mean', 'Inter-Event Std Dev',
                         'Intra-Event Mean', 'Intra-Event Std Dev']
    units = get_residual_units(residuals.normalise)
    combined_df.columns.names = [f'Residuals ({units})', None]
    
    combined_df.to_csv(filename, sep=',')


### Plotting of single station residual analysis results
class ResidualWithSite(ResidualPlot):
    """
    Plot total, inter-event and intra-event single-station residuals
    for the selected sites, GMPE and intensity measure.
    """
    def _assertion_check(self, residuals):
        """
        Checks that residuals is an instance of the residuals class.
        """
        assert isinstance(residuals, SingleStationAnalysis)
    
    def create_plot(self):
        """
        Create residuals with site plot.
        """
        data = self._get_site_data()
        fig = plt.figure(figsize=self.figure_size)
        fig.set_layout_engine('tight')
        if self.num_plots > 1:
            nrow = 3
            ncol = 1
        else:
            nrow = 1
            ncol = 1
        tloc = 1
        for res_type in self.residuals.types[self.gmpe][self.imt]:
            self._residual_plot(
                fig.add_subplot(nrow, ncol, tloc),
                data,
                res_type)
            tloc += 1
        plt.savefig(self.filename)
        plt.close()

    def _residual_plot(self, ax, data, res_type):
        """
        Plot residuals per site.
        """
        xmean = np.arange(len(self.residuals.site_ids)) + 0.5

        yvals = np.array([])
        xvals = np.array([])
        for site_id in self.residuals.site_ids:
            xvals = np.hstack([xvals, data[site_id]["x-val"]])
            yvals = np.hstack([yvals, data[site_id][res_type]])
        ax.scatter(xvals,
                   yvals,
                   marker='o',
                   edgecolor='Gray',
                   facecolor='LightSteelBlue',
                   zorder=-32)
        ax.set_xlim(0, len(self.residuals.site_ids))
        ax.set_xticks(xmean)
        xtick_label = self.residuals.site_ids
        ax.set_xticklabels(xtick_label, rotation="vertical")
        
        sigma_label = get_sigma_label(res_type)
        gmm_label = f"[{self.residuals.gmpe_list[self.gmpe].__class__.__name__}]"
        title_string = "%s - %s - %s" % (gmm_label, self.imt, sigma_label)
        ax.set_title(title_string, fontsize=11)

        ylim = np.ceil(np.max(np.fabs(yvals))) + 1.0
        ax.set_ylim(-ylim, ylim)
        ax.set_ylabel(_get_residual_label(self.residuals, self.imt), fontsize=12)
        ax.grid()

    def _get_site_data(self):
        """
        Get single station analysis residual data.
        """
        data = {site_id: {} for site_id in self.residuals.site_ids}
        for iloc, site_resid in enumerate(self.residuals.site_residuals):

            resid = deepcopy(site_resid)
            site_id = list(self.residuals.site_ids)[iloc]
            n_events = resid.site_analysis[self.gmpe][self.imt]["events"]
            
            total_res = resid.site_analysis[self.gmpe][self.imt]["Total"]
            data[site_id]["Total"] = np.array(total_res)
            
            if "Intra event" in resid.site_analysis[self.gmpe][self.imt].keys():
                
                inter_res = resid.site_analysis[self.gmpe][self.imt]["Inter event"] 
                intra_res = resid.site_analysis[self.gmpe][self.imt]["Intra event"] 

                keep = pd.notnull(inter_res) # Dropping NaN idxs will realign with total
                data[site_id]["Inter event"] = np.array(inter_res)[keep]
                data[site_id]["Intra event"] = np.array(intra_res)
            
            data[site_id]["ID"] = list(self.residuals.site_ids)[iloc]
            data[site_id]["N"] = n_events
            data[site_id]["x-val"] = (float(iloc) + 0.5) * np.ones_like(data[site_id]["Total"])

        return data


class IntraEventResidualWithSite(ResidualPlot):
    """
    Create plots of intra-event residual components for the
    site selection, GMPEs and intensity measures considered.
    The components are always plotted in natural-log units.
    """     
    def _assertion_check(self, residuals):
        """
        Checks that residuals is an instance of the residuals class.
        """
        assert isinstance(residuals, SingleStationAnalysis)
    
    def create_plot(self):
        """
        Creates the plot.
        """
        if 'Intra event' in self.residuals.site_residuals[0].residuals[self.gmpe][
                self.imt]:
            # Get data
            self.residuals.station_residual_statistics()
            mean_deltaS2S = self.residuals.mean_deltaS2S
            phi_ss = self.residuals.phi_ss
            phi_S2S = self.residuals.phi_S2S
            data = self._get_site_data()

            # Make plot
            fig = plt.figure(figsize=self.figure_size)
            fig.set_layout_engine('tight')
            self._residual_plot(fig,
                                data,
                                mean_deltaS2S[self.gmpe][self.imt],
                                phi_ss[self.gmpe][self.imt],
                                phi_S2S[self.gmpe][self.imt]
                                )
            plt.savefig(self.filename)
            plt.close()
        else:
            warnings.warn('This implementation of %s GMPE does not have a mixed'
                          ' effects sigma model - plotting skipped' % self.gmpe,
                          stacklevel=10)

    def _residual_plot(self, fig, data, mean_deltaS2S, phi_ss, phi_S2S):
        """
        Creates three plots:
        1) Plot of the intra-event residual per record at each station.
        2) Plot of the site term (average intra-event per site).
        3) Plot of the remainder-residual (intra per rec minus avg intra per site).
        """
        deltaW_es, deltaS2S_s, deltaWS_es = np.array([]), np.array([]), np.array([])
        xvals = np.array([])
        for site_id in self.residuals.site_ids:
            xvals = np.hstack([xvals, data[site_id]["x-val"]])
            deltaW_es = np.hstack([deltaW_es, data[site_id]["deltaW_es"]])
            deltaS2S_s = np.hstack([deltaS2S_s, data[site_id]["deltaS2S_s"]])
            deltaWS_es = np.hstack([deltaWS_es, data[site_id]["deltaWS_es"]])
        ax = fig.add_subplot(311)
        
        # Plot intra-event residuals for given site
        # NOTE: the mean is deltaS2S_s and the std is phi_ss,s
        stddevs = np.array(
            [data[site_id]["phi_ss,s"] for site_id in self.residuals.site_ids])
        xmean = np.arange(len(self.residuals.site_ids)) + 0.5

        ax.plot(xvals, deltaW_es,
                'x', markeredgecolor='k', markerfacecolor='k', markersize=8,
                zorder=-32, label=r'$\delta W_{es}$')
        
        ax.errorbar(xmean,
                    deltaS2S_s,
                    yerr=stddevs,
                    ecolor="r",
                    elinewidth=3.0,
                    barsabove=True,
                    fmt="s",
                    mfc="r",
                    mec="k",
                    ms=6,
                    label='Error bar')
        
        ax.set_xlim(0, len(self.residuals.site_ids))
        ax.set_xticks(xmean)
        xtick_label = self.residuals.site_ids
        ax.set_xticklabels(xtick_label, rotation="vertical")
        
        ylim = np.ceil(np.max(np.fabs(deltaW_es))) + 1.0
        ax.set_ylim(-ylim, ylim)
        ax.grid()
        units = get_residual_units(normalise=False)
        ax.set_ylabel(r'$\delta W_{es}$ (%s, %s)' % (self.imt, units), fontsize=12)

        phi = np.std(deltaW_es, ddof=1)
        nxv = np.ones(len(xvals))
        ax.plot(xvals, phi * nxv, 'k--', linewidth=2.)
        ax.plot(xvals, -phi * nxv, 'k--', linewidth=2, label=r'+/- $\phi$') # Not strictly phi because here
                                                                            # not computing on per-eq basis

        gmm_label = f"[{self.residuals.gmpe_list[self.gmpe].__class__.__name__}]"
        title_string = "%s - %s (Std Dev = %8.5f)" % (gmm_label, self.imt, phi)
        ax.set_title(title_string, fontsize=11)
        ax.legend(loc='upper right', fontsize=12)
        
        # Plot delta s2ss (avg intra-event per site)
        ax = fig.add_subplot(312)
        nxm = np.ones(len(xmean))
        
        ax.plot(xmean, deltaS2S_s,
                's', markeredgecolor='k', markerfacecolor='LightSteelBlue', markersize=8,        
                zorder=-32, label=r'$\delta S2S_S$')
        
        ax.plot(
            xmean, (mean_deltaS2S - phi_S2S) * nxm, "k--", linewidth=1.5
            )
        
        ax.plot(
            xmean, (mean_deltaS2S + phi_S2S) * nxm,
            "k--", linewidth=1.5, label=r'+/- $\phi_{S2S}$'
            )
        
        ax.plot(
            xmean, mean_deltaS2S * nxm,
            "k-", linewidth=2, label=r'Mean $\delta S2S_S$'
            )
        
        ax.set_xlim(0, len(self.residuals.site_ids))
        ax.set_xticks(xmean)
        ax.set_xticklabels(xtick_label, rotation="vertical")
        
        ylim = np.ceil(np.nanmax(np.fabs(deltaS2S_s))) + 1.0
        ax.set_ylim(-ylim, ylim)
        ax.grid()
        ax.set_ylabel(r'$\delta S2S_S$ (%s, %s)' % (self.imt, units), fontsize=12)
        
        title_string = r'%s - %s ($\phi_{S2S}$ = %8.5f)' % (str(
            self.residuals.gmpe_list[self.gmpe]).split('(')[0].replace(
                ']\n', '] - '), self.imt, phi_S2S)
        ax.set_title(title_string, fontsize=11)
        ax.legend(loc='upper right', fontsize=12)
        
        # Plot deltaWS_es (within-site residual)
        ax = fig.add_subplot(313)
        
        ax.plot(xvals, deltaWS_es, 'x', markeredgecolor='k', markerfacecolor='k',
                markersize=8, zorder=-32, label=r'$\delta WS_{es}$')
        ax.plot(xmean, -phi_ss * nxm, "k--", linewidth=1.5)
        ax.plot(xmean, phi_ss * nxm, "k--", linewidth=1.5, label=r'+/- $\phi_{SS}$')
        
        ax.set_xlim(0, len(self.residuals.site_ids))
        ax.set_xticks(xmean)
        ax.set_xticklabels(xtick_label, rotation="vertical")
        
        ylim = np.ceil(np.max(np.fabs(deltaWS_es))) + 1.0
        ax.set_ylim(-ylim, ylim)
        ax.grid()
        ax.set_ylabel(r'$\delta WS_{es} = \delta W_{es} - \delta S2S_S$' +
                      '\n(%s, %s)' % (self.imt, units), fontsize=12)
        
        title_string = r'%s - %s ($\phi_{SS}$ = %8.5f)' % (str(
            self.residuals.gmpe_list[self.gmpe]).split('(')[0].replace(
                ']\n', '] - '), self.imt, phi_ss)
        ax.set_title(title_string, fontsize=11)
        ax.legend(loc='upper right', fontsize=12)
        
    def _get_site_data(self):
        """
        Get site-specific intra-event residual components for each
        site for the GMPEs and intensity measures considered.
        """
        data = {site_id: {} for site_id in self.residuals.site_ids}
        for iloc, site_resid in enumerate(self.residuals.site_residuals):
            resid = deepcopy(site_resid)
            site_id = list(self.residuals.site_ids)[iloc]
            n_events = resid.site_analysis[self.gmpe][self.imt]["events"]
            data[site_id] = resid.site_analysis[self.gmpe][self.imt]
            data[site_id]["ID"] = list(self.residuals.site_ids)[iloc]
            data[site_id]["N"] = n_events
            data[site_id]["deltaW_es"] =\
                resid.site_analysis[self.gmpe][self.imt]["deltaW_es"]
            data[site_id]["deltaS2S_s"] =\
                resid.site_analysis[self.gmpe][self.imt]["deltaS2S_s"]
            data[site_id]["deltaWS_es"] =\
                resid.site_analysis[self.gmpe][self.imt]["deltaWS_es"]
            data[site_id]["x-val"] =(float(iloc) + 0.5) *\
                np.ones_like(data[site_id]["deltaW_es"])
                
        return data
