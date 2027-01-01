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
import copy
import toml
import numpy as np
import pandas as pd
import re
import ast

from openquake.commonlib.readinput import get_rupture
from openquake.commonlib.oqvalidation import OqParam
from openquake.hazardlib.source.rupture import get_ruptures
from openquake.hazardlib.gsim_lt import GsimLogicTree
from openquake.hazardlib.geo.mesh import RectangularMesh

from openquake.smt.comparison.utils_compare_gmpes import (
    plot_trellis_util,
    plot_spectra_util,
    plot_ratios_util,
    plot_cluster_util,
    plot_sammons_util,
    plot_matrix_util,
    compute_matrix_gmpes
    )


F32 = np.float32

# Colors of the logic trees (repeated if there are more logic trees)
LT_COLORS = ['r', 'b', 'g', 'k', 'm', 'c', 'orange', 'purple', 'brown', 'lime',
             'navy', 'grey']

# Start of the filenames of the Euclidean analysis plots for each percentile
FILE_LABELS = {'median': 'Median',
               '84th_perc': '84th_perc',
               '16th_perc': '16th_perc'}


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
        self.get_general_params(config_file)
        
        # Get site params
        self.get_site_params(config_file)

        # Get source params
        if 'rup_file' not in config_file:
            self.rup_params_from_source_key(config_file)
        else:
            self.rup_params_from_file(config_file['rup_file'])

        # Get imts
        self.imt_list = config_file['general']['imt_list']

        # Get GMMs and LT weights from either TOML or XML
        if 'gmc_xml' in config_file:
            # Overrides any GMMs specified in "models" key
            self.get_gmms_xml(config_file['gmc_xml'])
        
        else:
            # Get GMMs
            self.get_gmpes(config_file)
            
            # Get lt weights
            self.get_lt_weights(self.gmpes_list)

        # Get the baseline GMM for the ratio plots
        self.get_baseline_gmm(config_file)

        # Add custom LT labels if required
        self.lt_labels = {}
        if "custom_lt_labels" in config_file["custom_plotting"]:
            self.lt_labels = ast.literal_eval(config_file["custom_plotting"]["custom_lt_labels"])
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
            self.get_eucl_params(config_file)

        # Get plotting options
        self.custom_color_flag = config_file['custom_plotting']['custom_colors_flag']
        self.custom_color_list = config_file['custom_plotting']['custom_colors_list']    
        
    def get_general_params(self, config_file):
        """
        Get the general-use configuration parameters from the toml.
        """
        self.minR = config_file['general']['minR']
        self.maxR = config_file['general']['maxR']
        self.dist_type = config_file['general']['dist_type']
        self.dist_list = config_file['general']['dist_list']
        self.nstd = config_file['general']['Nstd']
        self.max_period = config_file['general']['max_period']

    def get_site_params(self, config_file):
        """
        Get the site parameters from the site_properties key
        of the toml.
        """
        # If the following site params are missing, the following proxies are used
        SITE_OPTIONAL = {
        "z1pt0": -999, # Compute param using each GMM's vs30 to z1pt0
        "z2pt5": -999, # Compute param using each GMM's vs30 to z2pt5
        "z1pt4": -999, # Compute param using each GMM's vs30 to z1pt4
        "up_or_down_dip": 1, # Assume site is down-dip (hanging wall)
        "volc_back_arc": False, # Asssume site is not in back-arc
        "eshm20_region": 0} # Assume default region for ESHM version of K20 GMM

        # Get site params
        self.vs30 = config_file['site_properties']['vs30'] # Must be provided
        for par in SITE_OPTIONAL:
            if par not in config_file['site_properties']:
                setattr(
                    self, par, SITE_OPTIONAL[par]) # Assign default if not provided
            else:
                setattr(self, par, config_file['site_properties'][par])

    def rup_params_from_source_key(self, config_file):
        """
        Get the parameters used to describe the rupture from
        the source_properties key of the toml.
        """
        for coo in ["lon", "lat"]: # Lon/lat are optional
            if coo not in config_file['source_properties']:
                setattr(self, coo, 0)
            else:
                setattr(self, coo,config_file['source_properties'][coo])
                
        self.strike = config_file['source_properties']['strike']
        self.dip = config_file['source_properties']['dip']
        self.rake = config_file['source_properties']['rake']
        self.mag_list = np.array(config_file['source_properties']['mags'])
        self.depth_list = np.array(config_file['source_properties']['depths'])
        if len(self.mag_list) != len(self.depth_list):
            raise ValueError("An equal number of magnitudes and depths must be "
                             "specified.")
        self.ztor = config_file['source_properties']['ztor']
        self.aratio = config_file['source_properties']['aratio']
        for par in ["ztor"]: # Iterate in case add more params in the future
            param = getattr(self, par)
            if param != -999 and len(param) != len(self.mag_list):
                raise ValueError(f"{par} must be specified as a list equal in "
                                 f"length to number of magnitudes and depths "
                                 f"specified (or set to -999 to not consider).")
        self.trt = config_file['source_properties']['trt']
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
        else:
            # Otherwise must be CSV
            if ftype != "csv":
                raise ValueError("Only ruptures in XML or CSV (OQ) format "
                                 "can be used in the Comparison module.")
            # Load CSV
            rup = get_ruptures(rup_data['fname'])[0]
            # Force dtype of surf mesh to F32 to permit strike and dip retrieval
            rup.surface.mesh = RectangularMesh(rup.surface.mesh.lons.astype(F32),
                                               rup.surface.mesh.lats.astype(F32),
                                               rup.surface.mesh.depths.astype(F32)
                                               )
            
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

    def get_gmpes(self, config_file):
        """
        Get TOML-string representations of the GMMs specified in the
        toml and store them in the config object.
        """
        # Get the GMPEs
        gmpe_list = []
        config = copy.deepcopy(config_file)
        for key in config['models']:
            value = self.get_gmm(key, config['models'])
            gmpe_list.append(value)

        # Add to config object
        setattr(self, 'gmpes_list', gmpe_list)

    def get_baseline_gmm(self, config_file):
        """
        Get the baseline GMPE used to compute ratios of GMPEs with if it is
        specified within the toml file.
        """
        if 'ratios_baseline_gmm' in config_file.keys():
            if len(config_file['ratios_baseline_gmm']) > 1:
                raise ValueError('Only one baseline GMPE should be specified.')
            for key in config_file['ratios_baseline_gmm']:
                baseline_gmm = self.get_gmm(key, config_file['ratios_baseline_gmm'])
        else:
            baseline_gmm = None

        # Add to config object
        setattr(self, 'baseline_gmm', baseline_gmm)

    def get_gmm(self, key, models):
        """
        Get the model from the toml in the string format required to create an
        OpenQuake gsim object from within mgmpe_check (in utils_gmpes.py)
        """
        # If the key contains a number we take the second part
        if re.search("^\\d+\\-", key):
            tmp = re.sub("^\\d+\\-", "", key)
            value = f"[{tmp}] "
        else:
            value = f"[{key}] "
        if len(models[key]):
            value += '\n' + str(toml.dumps(models[key]))
        return value.strip()

    def set_lt_mapping(self, num_lts):
        """
        Set the default mapping of LT info (always includes at least 4 LTs).
        """
        self.lt_mapping = {
            f"lt_gmc_{lt}": {"col": LT_COLORS[(lt - 1) % len(LT_COLORS)],
                             "wei": f"lt_weight_gmc{lt}",
                             "label": f"Logic Tree {lt}"}
            for lt in range(1, max(4, num_lts) + 1)}

    def get_lt_weights(self, gmpe_list):
        """
        Manage the logic tree weight assigned for each GMPE in the toml (if any).
        """
        # Get the number of LTs
        pattern = re.compile(r"^\s*lt_weight_gmc(\d+)\w*\s*=\s*(.+)$", re.MULTILINE)
        lts = [int(lt) for gmpe in gmpe_list for lt, _ in pattern.findall(gmpe)]
        if 0 in lts:
            raise ValueError("The GMC logic trees must be numbered from 1")
        self.set_lt_mapping(max(lts, default=0))

        weights = {lt["wei"]: {} for lt in self.lt_mapping.values()}
        msg = "Sum of GMC logic tree weights must be 1.0"

        # Get weight for each GMM if provided
        for gmpe in gmpe_list:
            for lt, wei in pattern.findall(gmpe):
                weights[f"lt_weight_gmc{int(lt)}"][gmpe] = float(wei)

        # Check weights in each logic tree sum to 1
        lt_weights = {}
        for wt in weights:
            wei = weights[wt]
            if wei:
                assert abs(np.sum(pd.Series(wei)) - 1.0) < 1e-10, msg
                lt_weights[wt] = wei
                # Also check that "plot_lt_only" if specified is uniformly applied
                if (not all("plot_lt_only" in gmm for gmm in list(wei.keys()))
                    and
                    any("plot_lt_only" in gmm for gmm in list(wei.keys()))):
                    gmc_label = wt.replace("_weight", "")
                    raise ValueError(f"Plotting of only the logic tree must be "
                                     f"consistently specified across all GMMs in the "
                                     f"given logic tree (check logic tree {gmc_label})")
            else:
                lt_weights[wt] = None

        # Add to config object
        for lt in lt_weights:
            setattr(self, lt, lt_weights[lt])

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
            trts = gsim_lt.values.keys()
        else:
            trts = [xml_dic['trt']]
            if trts[0] not in gsim_lt.values.keys():
                raise ValueError(f"No branchset in the provided GMC XML "
                                 f"has an applyToTectonicRegionType for "
                                 f"a TRT of {trts[0]}")

        # Check if plotting only LT (default is to plot branches too)
        add = ""
        if "plot_lt_only" in xml_dic:
            plot_lt_only = xml_dic['plot_lt_only']
            if plot_lt_only not in [True, False]:
                raise ValueError("Plotting of individual GMMs from GMC "
                                 "XML can only be set to true or false")
            if plot_lt_only is True:
                add = "_plot_lt_only"

        # Construct LTs
        gmpe_list = []
        self.set_lt_mapping(len(trts))
        lt_weight = [None] * len(self.lt_mapping)
        for idx_trt, trt in enumerate(trts):
            lt_gmc = {}
            for gmm in gsim_lt.branches:
                if gmm.trt != trt:
                    continue
                wei = gmm.weight['weight']
                gmpe_toml = f"{gmm.gsim._toml} \nlt_weight_gmc{idx_trt+1}{add} = {wei}"
                gmpe_list.append(gmpe_toml)
                # Keep the weight per IMT if they are IMT-dependent
                lt_gmc[gmpe_toml] = gmm.weight if len(gmm.weight.dic) > 1 else wei
                # Override the default labels to match the TRTs
                self.lt_mapping[f'lt_gmc_{idx_trt+1}']['label'] = f"Logic Tree {idx_trt+1} ({trt})"

            # Store GMC's weights
            lt_weight[idx_trt] = lt_gmc

        # Add any other GMMs specified in the xml dict
        if "other_gmpes" in xml_dic:
            for gmm in xml_dic["other_gmpes"]: # NOTE: GMMs must use OQ GSIM from string syntax - please
                gmpe_list.append(gmm)          # see example in 'test_xml_gmc' unit test which is within
                                               # oq-mbtk.openquake.smt.test.comparison.comparison_test.py
        # Add GMMs
        setattr(self, 'gmpes_list', gmpe_list)
        
        # Add GMC LT weights
        for idx_lt, lt in enumerate(lt_weight):
            setattr(self, f'lt_weight_gmc{idx_lt+1}', lt)

    def get_eucl_params(self, config_file):
        """
        For each magnitude considered within the Sammons Maps, Euclidean
        distance matrix plots and agglomerative clustering dendrograms get
        the magnitudes and assign a depth for each. If using a rupture from a
        file only the magnitude and depth of this rupture are considered.

        Also get the label to use for each GMM.
        """
        # Get eucl params
        eucl_params = config_file['euclidean_analysis']

        # Make array of magnitudes (always includes the largest one)
        mags = np.array([m[0] for m in eucl_params['mags_depths']])
        mags_eucl = np.append(np.arange(
            mags.min(), mags.max() - 1e-6, eucl_params['mag_spacing']), mags.max())

        # Get depths per mag value
        depth_per_mag = pd.DataFrame(eucl_params['mags_depths'], columns=['mag','depth'])
        
        # Assign a depth to each mag in mags_eucl based on closest mag in depth_per_mag
        depths_eucl = np.zeros(len(mags_eucl)) 
        for idx_mag, mag in enumerate(mags_eucl):
            closest = (np.abs(depth_per_mag['mag'] - mag)).idxmin()
            depths_eucl[idx_mag] = depth_per_mag.loc[closest, 'depth']
       
        # Only one scenario if the rupture is from a file
        if self.rup is not None:
            mags_eucl, depths_eucl = np.array(self.mag_list), self.depth_list

        # Add to config object
        setattr(self, 'mags_eucl', mags_eucl)
        setattr(self, 'depths_eucl', pd.Series(depths_eucl))

        # Add GMM labels
        self.gmpe_labels = config_file['euclidean_analysis']['gmpe_labels']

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
    """ 
    config = Configurations(filename)
    
    store_gmm_curves = plot_trellis_util(config, output_directory, obs_data_fname)
    
    return store_gmm_curves
                
def plot_spectra(filename, output_directory, obs_spectra_fname=None, obs_data_fname=None):
    """
    Plot response spectra and GMPE predictions for given run configuration.
    :param  filename:
        toml file providing configuration for use within comparative
        plotting methods
    :param  obs_spectra:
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
    """
    config = Configurations(filename)

    if obs_spectra_fname is not None:
        try:
            assert len(config.mag_list) == 1 and len(config.depth_list) == 1
            assert len(config.dist_list) == 1
        except:
            raise ValueError("If plotting an observed spectra you must only " \
                             "specify 1 magnitude and depth combination and " \
                             "1 distance for response spectra plotting in " \
                             "the toml file.")

    store_gmc_lts = plot_spectra_util(
        config, output_directory, obs_spectra_fname, obs_data_fname)

    return store_gmc_lts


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


def plot_cluster(filename, output_directory):
    """
    Plot hierarchical clusters of (1) median, (2) 84th percentile and (3) 16th
    percentile of predicted ground-motion by each GMPE for given configurations
    :param  filename:
        toml file providing configuration for use within comparative
        plotting methods
    """ 
    config = Configurations(filename)

    if not hasattr(config, "mags_eucl") or not hasattr(config, "depths_eucl"):
        raise ValueError(
            "Euclidean analysis params must be specified for cluster plots.")
    
    if len(config.gmpes_list) != len(config.gmpe_labels):
        raise ValueError("Number of labels must match number of GMPEs.")

    if len(config.gmpes_list) < 2:
        raise ValueError("Cannot perform clustering for a single GMPE.")   

    # Cluster each percentile of the predicted ground-motion
    for perc, mtxs in compute_matrix_gmpes(config).items():
        plot_cluster_util(config.imt_list, config.gmpe_labels, mtxs,
                          os.path.join(output_directory, f'{FILE_LABELS[perc]}_Clustering.png'),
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
    config = Configurations(filename)

    if not hasattr(config, "mags_eucl") or not hasattr(config, "depths_eucl"):
        raise ValueError(
            "Euclidean analysis params must be specified for Sammon Maps.")

    if len(config.gmpes_list) != len(config.gmpe_labels):
        raise ValueError("Number of labels must match number of GMPEs.")
    
    if len(config.gmpes_list) < 2:
        raise ValueError("Cannot perform Sammon Mapping for a single GMPE.")

    for perc, mtxs in compute_matrix_gmpes(config).items():
        plot_sammons_util(config.imt_list, config.gmpe_labels, mtxs,
                          os.path.join(output_directory, f'{FILE_LABELS[perc]}_SammonMaps.png'),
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
    config = Configurations(filename)
    
    if not hasattr(config, "mags_eucl") or not hasattr(config, "depths_eucl"):
        raise ValueError(
            "Euclidean analysis params must be specified for Euclidean dist. matrix plots.")

    if len(config.gmpes_list) != len(config.gmpe_labels):
        raise ValueError("Number of labels must match number of GMPEs.")
    
    if len(config.gmpes_list) < 2:
        raise ValueError(
            "Cannot perform Euclidean dist matrix plotting for a single GMPE.")
        
    for perc, mtxs in compute_matrix_gmpes(config).items():
        plot_matrix_util(config.imt_list, config.gmpe_labels, mtxs,
                         os.path.join(output_directory, f'{FILE_LABELS[perc]}_Euclidean.png'),
                         mtxs_type=perc,
                         lt_labels=config.lt_labels)
