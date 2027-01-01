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
Module to compare GMPEs using trellis plots, hierarchical
clustering, Sammon maps and Euclidean distance matrix plots.
"""
import os
import re
import ast
import toml
import numpy as np

from openquake.commonlib.readinput import get_rupture
from openquake.commonlib.oqvalidation import OqParam
from openquake.hazardlib.source.rupture import get_ruptures
from openquake.hazardlib.gsim_lt import GsimLogicTree
from openquake.hazardlib.site import site_param_dt

from openquake.smt.comparison.utils_gmpes import gmpe_check
from openquake.smt.comparison.utils_compare_gmpes import (
    plot_trellis_util,
    plot_spectra_util,
    plot_ratios_util,
    plot_cluster_util,
    plot_sammons_util,
    plot_matrix_util,
    compute_matrix_gmpes
    )


# Colors of the logic trees (repeated if there are more logic trees)
LT_COLORS = ['r', 'b', 'g', 'k', 'm', 'c', 'orange', 'purple', 'brown', 'lime',
             'navy', 'grey']

# If the following site params are missing, the following proxies are used
SITE_OPTIONAL = {
    "z1pt0": -999, # Compute param using each GMM's vs30 to z1pt0
    "z2pt5": -999, # Compute param using each GMM's vs30 to z2pt5
    "z1pt4": -999, # Compute param using each GMM's vs30 to z1pt4
    "up_or_down_dip": 1, # Assume site is down-dip (hanging wall)
    "volc_back_arc": False, # Assume site is not in back-arc
    "eshm20_region": 0} # Assume default region for ESHM version of K20 GMM


class Configurations(object):
    """
    Class to derive configuration for input into GMPE comparison plots.
    """
    def __init__(self, filename):
        """
        :param  filename:
            toml file providing configuration for use within comparative
            plotting methods
        """
        # Import parameters for comparative plots from .toml file
        config_file = toml.load(filename)

        # Get general params
        self.get_general_params(config_file['general'])

        # Get site params
        self.get_site_params(config_file['site_properties'])

        # Get source params
        if 'rup_file' not in config_file:
            self.rup_params_from_source_key(config_file['source_properties'])
        else:
            self.rup_params_from_file(config_file['rup_file'])

        # Get GMMs and LT weights from either TOML or XML
        self.xml_gsims = {}
        if 'gmc_xml' in config_file:
            # Overrides any GMMs specified in "models" key
            self.get_gmms_xml(config_file['gmc_xml'])
        else:
            # Get GMMs
            models = config_file['models']
            self.gmpes_list = [self.get_gmm(key, models) for key in models]

            # Get lt weights
            self.get_lt_weights()

        # Get the baseline GMM for the ratio plots
        self.get_baseline_gmm(config_file.get('ratios_baseline_gmm', {}))

        # Add custom LT labels if required
        plotting = config_file['custom_plotting']
        self.lt_labels = ast.literal_eval(plotting.get('custom_lt_labels', '{}'))
        for lt in self.lt_labels:
            if lt not in self.lt_mapping:
                raise ValueError("custom_lt_labels must be a dict with keys such as 'lt_gmc_1' "
                                 "(i.e. the number of each logic tree) with the value for each "
                                 "key being a string representing the corresponding logic tree in "
                                 "the outputted plots.")
            self.lt_mapping[lt]["label"] = self.lt_labels[lt]

        # Raise an error if no GMMs specified
        if len(self.gmpes_list) < 1:
            raise ValueError("User has not specified any GMPEs in the config file.")

        # Get params for Euclidean analysis if required
        if "euclidean_analysis" in config_file:
            self.get_eucl_params(config_file['euclidean_analysis'])

        # Get plotting options
        self.custom_color_flag = plotting['custom_colors_flag']
        self.custom_color_list = plotting['custom_colors_list']

    def get_general_params(self, general):
        """
        Get the general-use configuration parameters from the general key
        of the toml.
        """
        # Write the periods as within OQ (e.g. SA(1) as SA(1.0))
        self.imt_list = [
            re.sub(r'\(([\d.]+)\)', lambda period: f'({float(period[1])})', imt)
            for imt in general['imt_list']]
        self.minR = general['minR']
        self.maxR = general['maxR']
        self.dist_type = general['dist_type']
        self.dist_list = general['dist_list']
        self.nstd = general['Nstd']
        self.max_period = general['max_period']

    def get_site_params(self, site):
        """
        Get the site parameters from the site_properties key of the toml.
        """
        self.vs30 = site['vs30'] # Must be provided
        for par in SITE_OPTIONAL:
            setattr(self, par, site.get(par, SITE_OPTIONAL[par]))

        # Get any other OQ site params required by the GMMs (e.g. siteclass)
        self.site_params = {par: site[par] for par in site
                            if par != 'vs30' and par not in SITE_OPTIONAL}
        unknown = sorted(set(self.site_params) - set(site_param_dt))
        if unknown:
            raise ValueError(f"The following site properties are not supported in "
                             f"OQ: {', '.join(unknown)}")

    def rup_params_from_source_key(self, source):
        """
        Get the parameters used to describe the rupture from
        the source_properties key of the toml.
        """
        self.lon = source.get('lon', 0) # Lon/lat are optional
        self.lat = source.get('lat', 0)
        self.strike = source['strike']
        self.dip = source['dip']
        self.rake = source['rake']
        self.mag_list = np.array(source['mags'])
        self.depth_list = np.array(source['depths'])
        if len(self.mag_list) != len(self.depth_list):
            raise ValueError("An equal number of magnitudes and depths must be "
                             "specified.")
        self.ztor = source['ztor']
        if self.ztor != -999 and len(self.ztor) != len(self.mag_list):
            raise ValueError("ztor must be specified as a list equal in "
                             "length to number of magnitudes and depths "
                             "specified (or set to -999 to not consider).")
        self.aratio = source['aratio']
        self.trt = source['trt']
        self.rup = None

    def rup_params_from_file(self, rup_data):
        """
        Load a rupture from either an XML or a CSV file instead of
        constructing one using the information provided in the toml.
        """
        # Load into an OQ rupture object
        ftype = rup_data['fname'].split('.')[-1]
        if ftype == "xml":
            # Load XML
            oqp = OqParam(calculation_mode='scenario',
                          inputs={'job_ini': '<in-memory>'})
            oqp.inputs['rupture_model'] = rup_data['fname']
            rup = get_rupture(oqp)
        elif ftype == "csv":
            # Load CSV
            rup = get_ruptures(rup_data['fname'])[0]
        else:
            raise ValueError("Only ruptures in XML or CSV (OQ) format "
                             "can be used in the Comparison module.")

        # Set other params (not used for rup reconstruction but still req)
        self.lon = rup.hypocenter.longitude
        self.lat = rup.hypocenter.latitude
        self.strike = rup.surface.get_strike()
        self.dip = rup.surface.get_dip()
        self.rake = rup.rake
        self.mag_list = [rup.mag]
        self.depth_list = [rup.hypocenter.depth]
        self.ztor = [rup.surface.mesh.depths.min()]
        self.aratio = -999 # Not needed as already have rup surface
        self.trt = rup.tectonic_region_type
        self.rup = rup

    def get_baseline_gmm(self, models):
        """
        Get the baseline GMPE used to compute ratios of GMPEs with (None if it
        is not specified within the toml file).
        """
        if len(models) > 1:
            raise ValueError('Only one baseline GMPE should be specified.')
        self.baseline_gmm = None
        for key in models:
            self.baseline_gmm = self.get_gmm(key, models)

    def get_gmm(self, key, models):
        """
        Get the model from the toml in the string format required to create an
        OpenQuake gsim object from within gmpe_check (in utils_gmpes.py)
        """
        # If the key starts with a number we take the second part
        value = f"[{re.sub(r'^[0-9]+-', '', key)}] "
        if len(models[key]):
            value += '\n' + toml.dumps(models[key])
        return value.strip()

    def get_gsim(self, gmpe):
        """
        Get the OpenQuake gsim object of a GMPE. The GMPEs within a GMC XML are
        used as loaded from it because their strings do not include everything
        (e.g. the paths of the GMPE tables are relative to the XML).
        """
        if gmpe in self.xml_gsims:
            return self.xml_gsims[gmpe]
        return gmpe_check(gmpe)

    def set_lt_mapping(self, num_lts):
        """
        Set the default mapping of LT info (always includes at least 4 LTs).
        """
        self.lt_mapping = {
            f"lt_gmc_{lt}": {"col": LT_COLORS[(lt - 1) % len(LT_COLORS)],
                             "wei": f"lt_weight_gmc{lt}",
                             "label": f"Logic Tree {lt}"}
            for lt in range(1, max(4, num_lts) + 1)}

        # The weight of each GMM within each LT (None if not specified)
        for lt in self.lt_mapping.values():
            setattr(self, lt["wei"], None)

    def get_lt_weights(self):
        """
        Manage the logic tree weight assigned for each GMPE in the toml (if any).
        """
        # Get the weights within each LT, and if only the LT is to be plotted
        pattern = re.compile(r"^\s*lt_weight_gmc(\d+)(\w*)\s*=\s*(.+)$", re.MULTILINE)
        weights, lt_only = {}, {}
        for gmpe in self.gmpes_list:
            for lt, option, wei in pattern.findall(gmpe):
                weights.setdefault(int(lt), {})[gmpe] = float(wei)
                lt_only.setdefault(int(lt), set()).add('plot_lt_only' in option)
        if 0 in weights:
            raise ValueError("The GMC logic trees must be numbered from 1")
        self.set_lt_mapping(max(weights, default=0))

        for lt in weights:
            # Check weights in each logic tree sum to 1
            if abs(sum(weights[lt].values()) - 1.0) > 1e-10:
                raise ValueError(f"Sum of GMC logic tree weights must be 1.0 "
                                 f"(check logic tree lt_gmc{lt})")

            # Also check that "plot_lt_only" if specified is uniformly applied
            if len(lt_only[lt]) > 1:
                raise ValueError(f"Plotting of only the logic tree must be "
                                 f"consistently specified across all GMMs in the "
                                 f"given logic tree (check logic tree lt_gmc{lt})")

            # Add to config object
            setattr(self, f"lt_weight_gmc{lt}", weights[lt])

    def get_gmms_xml(self, xml_dic):
        """
        Load a ground-motion characterisation defined within an XML
        file. The individual GMMs and the combined logic tree are
        constructed just as when specified within the "models" key
        instead.

        NOTE: If the "gmc_xml" key is in the TOML, then it overrides
        the GMMs and/or LTs defined within the "models" key.

        NOTE: LT weights are checked when instantiating the GMC logic
        tree, so there is no need to perform this check here too.
        """
        # Load the LT
        gsim_lt = GsimLogicTree(xml_dic['fname'])

        # Get the TRT
        if xml_dic['trt'] == "all":
            trts = list(gsim_lt.values)
        else:
            trts = [xml_dic['trt']]
            if trts[0] not in gsim_lt.values:
                raise ValueError(f"No branchset in the provided GMC XML "
                                 f"has an applyToTectonicRegionType for "
                                 f"a TRT of {trts[0]}")

        # Check if plotting only LT (default is to plot branches too)
        plot_lt_only = xml_dic.get('plot_lt_only', False)
        if plot_lt_only not in [True, False]:
            raise ValueError("Plotting of individual GMMs from GMC "
                             "XML can only be set to true or false")
        add = "_plot_lt_only" if plot_lt_only else ""

        # Construct LTs
        self.set_lt_mapping(len(trts))
        for lt, trt in enumerate(trts, 1):
            weights = {}
            for gmm in gsim_lt.branches:
                if gmm.trt != trt:
                    continue
                wei = gmm.weight['weight']
                gmpe = f"{gmm.gsim._toml} \nlt_weight_gmc{lt}{add} = {wei}"
                self.xml_gsims[gmpe] = gmm.gsim
                # Keep the weight per IMT if they are IMT-dependent
                weights[gmpe] = gmm.weight if len(gmm.weight.dic) > 1 else wei

            # Store GMC's weights and override the default label to match the TRT
            setattr(self, f'lt_weight_gmc{lt}', weights)
            self.lt_mapping[f'lt_gmc_{lt}']['label'] = f"Logic Tree {lt} ({trt})"

        # Add any other GMMs specified in the xml dict
        # NOTE: GMMs must use OQ GSIM from string syntax - please see example in
        # 'test_xml_gmc' unit test which is within
        # oq-mbtk.openquake.smt.tests.comparison.comparison_test.py
        self.gmpes_list = list(self.xml_gsims) + list(xml_dic.get("other_gmpes", []))

    def get_eucl_params(self, eucl_params):
        """
        For each magnitude considered within the Sammons Maps, Euclidean
        distance matrix plots and agglomerative clustering dendrograms get
        the magnitudes and assign a depth for each. If using a rupture from a
        file only the magnitude and depth of this rupture are considered.

        Also get the label to use for each GMM.
        """
        if self.rup is not None:
            # Only one scenario if the rupture is from a file
            self.mags_eucl, self.depths_eucl = self.mag_list, self.depth_list
        else:
            # Make array of magnitudes (always includes the largest one)
            mags, depths = np.array(eucl_params['mags_depths'], dtype=float).T
            self.mags_eucl = np.append(np.arange(
                mags.min(), mags.max() - 1e-6, eucl_params['mag_spacing']), mags.max())

            # Assign to each mag the depth of the closest mag in mags_depths
            self.depths_eucl = [
                depths[np.abs(mags - mag).argmin()] for mag in self.mags_eucl]

        # Add GMM labels
        self.gmpe_labels = eucl_params['gmpe_labels']


def plot_trellis(filename, output_directory, obs_data_fname=None):
    """
    Plot trellis for given run configuration.
    :param  filename:
        toml file providing configuration for use within comparative
        plotting methods
    :param  obs_data_fname:
        GEM-flatfile format CSV file - the (appropriate) data from this
        flatfile will be plotted on the attenuation curves. The data is
        selected if it falls within the following HARDCODED boundaries:
        --> Within Mw +/- 0.25 of given magnitude
        --> Within +/- 15 km of given focal depth
        --> Within +/- 150 m/s of specified Vs30
        --> NOTE: The user must provide a geographically and tectonic
            region filtered flatfile (this filtering is not done here).
    :return:
        The attenuation curves, which can be exported to a CSV using
        reformat_att_curves (in utils_gmpes.py)
    """
    return plot_trellis_util(
        Configurations(filename), output_directory, obs_data_fname)


def plot_spectra(filename, output_directory, obs_spectra_fname=None, obs_data_fname=None):
    """
    Plot response spectra and GMPE predictions for given run configuration.
    :param  filename:
        toml file providing configuration for use within comparative
        plotting methods
    :param  obs_spectra_fname:
        CSV of an observed spectra to plot (contains intensity value per
        period, EQ ID and station ID). An example of this file can be
        found in oq-mbtk.openquake.smt.tests.comparison.data.inputs for the
        1999 Chamoli earthquake.
    :param  obs_data_fname:
        GEM-flatfile format CSV file - the (appropriate) data from this
        flatfile will be plotted on the spectra plots. The data is selected
        if it falls within the following HARDCODED boundaries:
        --> Within Mw +/- 0.25 of given magnitude
        --> Within +/- 15 km of given focal depth
        --> Within +/- 150 m/s of specified Vs30
        --> Within +/- a distance-dependent threshold (km) of the given
            distance type specified in the toml file.
        --> NOTE: The user must provide a geographically and tectonic
            region filtered flatfile (this filtering is not done here).
    :return:
        The spectra, which can be exported to a CSV using reformat_spectra
        (in utils_gmpes.py)
    """
    config = Configurations(filename)

    if obs_spectra_fname is not None and not (
            len(config.mag_list) == len(config.depth_list) == len(config.dist_list) == 1):
        raise ValueError("If plotting an observed spectra you must only "
                         "specify 1 magnitude and depth combination and "
                         "1 distance for response spectra plotting in "
                         "the toml file.")

    return plot_spectra_util(
        config, output_directory, obs_spectra_fname, obs_data_fname)


def plot_ratios(filename, output_directory):
    """
    Plot ratio (GMPE median attenuation/baseline GMPE median attenuation) for
    given run configuration.
    :param  filename:
        toml file providing configuration for use within comparative
        plotting methods
    """
    config = Configurations(filename)

    if config.baseline_gmm is None:
        raise ValueError(
            'User must specify a baseline GMPE to generate ratio plots')

    plot_ratios_util(config, output_directory)


def get_eucl_config(filename):
    """
    Get the configuration for the Sammon Maps, clusters or Euclidean distance
    matrices, and check it has what is required for them.
    """
    config = Configurations(filename)

    if not hasattr(config, "mags_eucl"):
        raise ValueError("The euclidean_analysis key must be specified for the "
                         "Sammon Maps, clusters and Euclidean distance matrices.")

    if len(config.gmpes_list) != len(config.gmpe_labels):
        raise ValueError("Number of labels must match number of GMPEs.")

    if len(config.gmpes_list) < 2:
        raise ValueError("The Sammon Maps, clusters and Euclidean distance "
                         "matrices can't be plotted for a single GMPE.")

    return config


def plot_cluster(filename, output_directory):
    """
    Plot hierarchical clusters of (1) median, (2) 84th percentile and (3) 16th
    percentile of predicted ground-motion by each GMPE for given configurations
    :param  filename:
        toml file providing configuration for use within comparative
        plotting methods
    """
    config = get_eucl_config(filename)

    # Cluster each percentile of the predicted ground-motion
    for perc, mtxs in compute_matrix_gmpes(config).items():
        plot_cluster_util(config.imt_list, config.gmpe_labels, mtxs,
                          os.path.join(output_directory, f'{perc.capitalize()}_Clustering.png'),
                          mtxs_type=perc,
                          lt_labels=config.lt_labels)


def plot_sammons(filename, output_directory):
    """
    Plot Sammon Maps of (1) median, (2) 84th percentile and (3) 16th percentile
    of predicted ground-motion by each GMPE for given configurations.
    :param  filename:
        toml file providing configuration for use within comparative
        plotting methods
    """
    config = get_eucl_config(filename)

    for perc, mtxs in compute_matrix_gmpes(config).items():
        plot_sammons_util(config.imt_list, config.gmpe_labels, mtxs,
                          os.path.join(output_directory, f'{perc.capitalize()}_SammonMaps.png'),
                          config.custom_color_flag, config.custom_color_list,
                          mtxs_type=perc,
                          lt_labels=config.lt_labels)


def plot_matrix(filename, output_directory):
    """
    Plot Euclidean distance matrix of (1) median, (2) 84th percentile and (3)
    16th percentile of predicted ground-motion by each GMPE for given
    configurations.
    :param  filename:
        toml file providing configuration for use within comparative
        plotting methods
    """
    config = get_eucl_config(filename)

    for perc, mtxs in compute_matrix_gmpes(config).items():
        plot_matrix_util(config.imt_list, config.gmpe_labels, mtxs,
                         os.path.join(output_directory, f'{perc.capitalize()}_Euclidean.png'),
                         mtxs_type=perc,
                         lt_labels=config.lt_labels)
