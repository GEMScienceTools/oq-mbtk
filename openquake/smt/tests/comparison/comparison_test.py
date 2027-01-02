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
Core tests for the SMT's Comparison module.
"""
import os
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd
import toml

from matplotlib import pyplot

from openquake.hazardlib import gsim
from openquake.qa_tests_data.scenario import case_31, case_32
from openquake.smt.comparison import compare_gmpes as comp
from openquake.smt.comparison.sammons import sammon
from openquake.smt.comparison.utils_gmpes import (reformat_att_curves,
                                                  reformat_spectra)
from openquake.smt.comparison.utils_compare_gmpes import (compute_matrix_gmpes,
                                                          get_euclidean_data,
                                                          load_flatfile,
                                                          plot_cluster_util,
                                                          plot_sammons_util,
                                                          plot_matrix_util)
from openquake.smt.tests.helpers import get_axes


# Base path
BASE = os.path.join(os.path.dirname(__file__), "data")

# Defines the target values of the configuration in the inputted .toml file
TARGET_CONFIG = {
    'trt': 'active_crustal',
    'ztor': -999,
    'vs30': 800,
    'minR': 0,
    'maxR': 300,
    'nstd': 2,
    'imt_list': ['PGA', 'SA(0.1)', 'SA(0.5)', 'SA(1.0)'],
    'gmpes_list': ['[ChiouYoungs2014] \nlt_weight_gmc1 = 0.5',
                   '[CampbellBozorgnia2014] \nlt_weight_gmc1 = 0.5',
                   '[BooreEtAl2014] \nlt_weight_gmc2_plot_lt_only = 0.5',
                   '[KothaEtAl2020] \nlt_weight_gmc2_plot_lt_only = 0.5'],
    'baseline_gmm': '[BooreEtAl2014]'}
TARGET_ARRAYS = {
    'depth_list': [20, 25, 30],
    'mag_list': [5.0, 6.0, 7.0],
    'mags_eucl': np.linspace(5, 7, 21)}
TARGET_EUCL = 4 # 2 GMMs (CY14, CB14), the lt made of them (gmc1) and
                # the second lt (gmc2 - no individual GMMs considered)
TARGET_ZMATRIX = { # Expected linkage distances (ln units) and cluster sizes per percentile per IMT
    '16th_perc': {
        'PGA':     np.array([[16.795713, 2.],
                             [38.788038, 3.],
                             [77.001463, 4.]]),
        'SA(0.1)': np.array([[18.544980, 2.],
                             [42.827797, 3.],
                             [74.434029, 4.]]),
        'SA(0.5)': np.array([[4.528838, 2.],
                             [10.458903, 3.],
                             [42.971153, 4.]]),
        'SA(1.0)': np.array([[6.463172, 2.],
                             [14.926055, 3.],
                             [40.886566, 4.]]),
    },
    'median': {
        'PGA':     np.array([[15.012214, 2.],
                             [34.669224, 3.],
                             [64.125392, 4.]]),
        'SA(0.1)': np.array([[17.148227, 2.],
                             [39.602134, 3.],
                             [60.916950, 4.]]),
        'SA(0.5)': np.array([[4.918047, 2.],
                             [11.357743, 3.],
                             [36.298232, 4.]]),
        'SA(1.0)': np.array([[6.607824, 2.],
                             [15.260116, 3.],
                             [35.247192, 4.]]),
    },
    '84th_perc': {
        'PGA':     np.array([[13.281607, 2.],
                             [30.672557, 3.],
                             [52.032842, 4.]]),
        'SA(0.1)': np.array([[15.784500, 2.],
                             [36.452742, 3.],
                             [48.332906, 4.]]),
        'SA(0.5)': np.array([[6.563131, 2.],
                             [15.156901, 3.],
                             [30.495342, 4.]]),
        'SA(1.0)': np.array([[7.001389, 2.],
                             [16.169016, 3.],
                             [30.683865, 4.]]),
    },
}


class ComparisonTestCase(unittest.TestCase):
    """
    Core test case for the comparison module.
    """
    @classmethod
    def setUpClass(self):
        self.config_file = os.path.join(BASE, "inputs", "comparison_test.toml")
        self.plot_obs_spectra = os.path.join(
            BASE, "inputs", 'Chamoli_1999_03_28_EQ.toml')
        self.obs_spectra_csv = os.path.join(
            BASE, "inputs", 'Chamoli_1999_03_28_EQ_UKHI_rec.csv')
        self.flatfile = os.path.join(BASE, "inputs", "gem_flatfile_sample.csv")
        self.outdir = tempfile.mkdtemp()
        self.rup_xml = os.path.join(BASE, "inputs", 'rup.xml')
        self.rup_csv = os.path.join(BASE, "inputs", 'rup.csv')
        self.gmc_xml = os.path.join(BASE, "inputs", 'gmm_lt.xml')

    def write_toml(self, config):
        """
        Write the given configuration to a toml and return the path to it.
        """
        pth = os.path.join(tempfile.mkdtemp(dir=self.outdir), 'config.toml')
        with open(pth, 'w', encoding='utf-8') as f:
            toml.dump(config, f)
        return pth

    def get_config(self, models, general={}, source={}, site={}, eucl=None, **keys):
        """
        Write a toml with the given GMMs and only one small scenario by default,
        based on that used in the other tests, and return the path to it.
        """
        tmp = toml.load(self.config_file)
        tmp['models'] = models
        tmp['general'].update({'imt_list': ['PGA'], 'maxR': 50, 'dist_list': [10],
                               'max_period': 0.05, 'Nstd': 1, **general})
        tmp['source_properties'].update({'mags': [6], 'depths': [20], **source})
        tmp['site_properties'].update(site)
        tmp['euclidean_analysis'] = {
            'mags_depths': [[6, 20], [7, 20]], 'mag_spacing': 1,
            'gmpe_labels': eucl or [f'G{i}' for i in range(len(models))]}
        tmp['ratios_baseline_gmm'] = {'BooreEtAl2014': {}}
        del tmp['custom_plotting']['custom_lt_labels']
        for key in keys:
            tmp[key] = keys[key]
        return self.write_toml(tmp)

    def get_curves(self, pth, **kwargs):
        """
        Get a dataframe of the attenuation curves for the given toml.
        """
        return reformat_att_curves(comp.plot_trellis(pth, self.outdir, **kwargs))

    def get_spectra(self, pth, **kwargs):
        """
        Get a dataframe of the response spectra for the given toml.
        """
        return reformat_spectra(comp.plot_spectra(pth, self.outdir, **kwargs))

    def get_medians(self, df, *labels):
        """
        Get the median curves (or spectra) with the given labels in their column.
        """
        return df[[col for col in df if 'Median' in col and 'Sigma' not in col
                   and all(label in col for label in labels)]].astype(float)

    def get_median(self, df, *labels):
        """
        Get the only median curve (or spectrum) with the given labels.
        """
        medians = self.get_medians(df, *labels)
        self.assertEqual(len(medians.columns), 1)
        return medians.iloc[:, 0]

    def get_euclidean(self, config, mtxs, perc):
        """
        Get the Sammon maps, the linkage matrices and the distance matrices.
        """
        args = [config.imt_list, config.gmpe_labels, mtxs,
                os.path.join(self.outdir, 'Euclidean.png')]
        return [plot_sammons_util(*args, config.custom_color_flag,
                                  config.custom_color_list, mtxs_type=perc),
                plot_cluster_util(*args, mtxs_type=perc),
                plot_matrix_util(*args, mtxs_type=perc)]

    def check_expected(self, df, fname):
        """
        Check the curves or spectra are those within the given file.
        """
        pth = os.path.join(BASE, "expected", fname)
        is_spectra = df.index.name is not None # Index is the period
        if not os.path.exists(pth):
            # Write the expected results if missing
            df.to_csv(pth, index=is_spectra)
        exp = pd.read_csv(pth, index_col=0 if is_spectra else None)
        pd.testing.assert_frame_equal(df, exp, atol=1e-06)

    def get_gmc_xml(self, trts):
        """
        Write a GMC XML with the given branches (pairs of GMM and weights
        per IMT) per TRT and return the path to it.
        """
        lines = ['<?xml version="1.0" encoding="utf-8"?>',
                 '<nrml xmlns="http://openquake.org/xmlns/nrml/0.5">',
                 '<logicTree logicTreeID="lt1">']
        for i, trt in enumerate(trts):
            lines.append(f'<logicTreeBranchSet uncertaintyType="gmpeModel" '
                         f'branchSetID="bs{i}" applyToTectonicRegionType="{trt}">')
            for j, (gmm, wts) in enumerate(trts[trt]):
                lines.append(f'<logicTreeBranch branchID="b{i}{j}">'
                             f'<uncertaintyModel>{gmm}</uncertaintyModel>')
                for imt in wts:
                    att = f' imt="{imt}"' if imt != 'weight' else ''
                    lines.append(f'<uncertaintyWeight{att}>{wts[imt]}</uncertaintyWeight>')
                lines.append('</logicTreeBranch>')
            lines.append('</logicTreeBranchSet>')
        lines.append('</logicTree></nrml>')
        pth = os.path.join(tempfile.mkdtemp(dir=self.outdir), 'gmc.xml')
        with open(pth, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        return pth

    def test_configuration_object_check(self):
        """
        Check for match between the parameters read in from the .toml and
        the Configuration object, which stores the inputted parameters for
        each run.
        """
        config = comp.Configurations(self.config_file)
        for par, exp in TARGET_CONFIG.items():
            self.assertEqual(getattr(config, par), exp)
        for par, exp in TARGET_ARRAYS.items():
            np.testing.assert_allclose(getattr(config, par), exp)

        # Check the periods are written as within OQ
        config = comp.Configurations(self.get_config(
            {'AristeidouEtAl2023': {}},
            {'imt_list': ['SA(1)', 'SA(0.10)', 'PGA', 'SDi(1.0,2.0)']}))
        self.assertEqual(config.imt_list, ['SA(1.0)', 'SA(0.1)', 'PGA', 'SDi(1.0,2.0)'])

    def test_trellis_and_spectra_functions(self):
        """
        Check execution of trellis and response spectra plotting functions
        and correctness of values.
        
        The plotting of appropriate data extracted automatically from the
        GEM flatfile against the GMPE attenuation curves is also tested here.
        """
        # Trellis plots
        curves = self.get_curves(self.config_file, obs_data_fname=self.flatfile)
        self.check_expected(curves, 'exp_curves.csv')

        # Spectra plots
        spectra = self.get_spectra(self.config_file, obs_data_fname=self.flatfile)
        self.check_expected(spectra, 'exp_spectra.csv')

        # Check target file created and outputted in expected location
        for fname in ['TrellisPlots.png', 'ResponseSpectra.png']:
            self.assertTrue(os.path.exists(os.path.join(self.outdir, fname)))

    def test_scenario_axes(self):
        """
        Check the predictions are plotted on the axis of the corresponding IMT
        (or distance) and scenario, and that the attenuation curves have the
        same limits.
        """
        pth = self.get_config({'ChiouYoungs2014': {}},
                              {'imt_list': ['PGA', 'SA(1.0)'], 'dist_list': [10, 40]},
                              source={'mags': [6, 7], 'depths': [20, 20]})
        axs = get_axes(comp.plot_trellis, pth, self.outdir)
        curves = self.get_medians(self.get_curves(pth))
        spectra, = comp.plot_spectra(pth, self.outdir)['med'].values()
        for axes, expected in [(axs, [curves[col] for col in curves]),
                               (get_axes(comp.plot_spectra, pth, self.outdir), spectra.values())]:
            self.assertEqual((len(axes), len(expected)), (4, 4))
            for ax, vals in zip(axes, expected):
                np.testing.assert_allclose(ax.lines[0].get_ydata(), vals)
        self.assertEqual(len({ax.get_ylim() for ax in axs}), 1)

    def test_plot_ratios(self):
        """
        Check the plotted ratios are those of the median of each GMPE to the
        median of the baseline GMPE, and that a GMPE for which only the logic
        tree is to be plotted is left out.
        """
        pth = self.get_config({'ChiouYoungs2014': {},
                               'KothaEtAl2020': {'lt_weight_gmc1_plot_lt_only': 1.0},
                               'BooreEtAl2014': {}},
                              {'imt_list': ['PGA', 'SA(1.0)']})
        curves = self.get_curves(pth)
        axs = get_axes(comp.plot_ratios, pth, self.outdir)
        self.assertEqual(len(axs), 2)
        for ax, imt in zip(axs, ['PGA', 'SA(1.0)']):
            cy14, bssa14 = [self.get_median(curves, imt, gmm)
                            for gmm in ['ChiouYoungs2014', 'BooreEtAl2014']]
            self.assertEqual(len(ax.lines), 2)
            np.testing.assert_allclose(ax.lines[0].get_ydata(), cy14 / bssa14)
            np.testing.assert_allclose(ax.lines[1].get_ydata(), 1)

    def test_errors(self):
        """
        Check the errors raised if the plots requested can't be made.
        """
        cy14, b14 = {'ChiouYoungs2014': {}}, {'ChiouYoungs2014': {}, 'BooreEtAl2014': {}}
        mmi = {'AllenEtAl2012': {}}
        weights = {lab: {gmm: {f'lt_weight_gmc1{lab}': 0.5} for gmm in b14}
                   for lab in ['', '_plot_lt_only']}
        mixed = {'ChiouYoungs2014': weights['']['ChiouYoungs2014'],
                 'BooreEtAl2014': weights['_plot_lt_only']['BooreEtAl2014']}
        euclidean = [comp.plot_cluster, comp.plot_sammons, comp.plot_matrix]
        for plots, models, kwargs, msg in [
                # IMTs which are not supported
                ([comp.plot_trellis], mmi, {}, 'None of the GMPEs .* support PGA'),
                ([comp.plot_trellis], mmi, {'general': {'imt_list': ['MMI', 'PGA']}},
                 'None of the GMPEs .* support PGA'),
                ([comp.plot_ratios], mmi, {}, 'None of the GMPEs .* support PGA'),
                ([comp.plot_ratios], cy14, {'ratios_baseline_gmm': mmi},
                 'baseline GMPE .* does not support PGA'),
                # Nothing to plot except for the logic tree
                (euclidean, weights['_plot_lt_only'], {}, 'At least two GMMs or logic trees'),
                ([comp.plot_ratios], weights['_plot_lt_only'], {}, 'no GMPEs to plot the ratios'),
                # Logic tree weights
                ([comp.plot_trellis], {'ChiouYoungs2014': {'lt_weight_gmc1': 0.5}}, {},
                 'weights must be 1.0'),
                ([comp.plot_trellis], mixed, {}, 'must be consistently specified'),
                # Distances
                ([comp.plot_trellis], cy14, {'general': {'dist_type': 'rrup'},
                                             'source': {'depths': [100]}}, 'maxR .* must be larger'),
                (euclidean, b14, {'general': {'minR': 200}}, 'None of the sites are further'),
                ([comp.plot_spectra], cy14, {'general': {'dist_type': 'rrup'}},
                 'outside of rrup value range'),
                # Euclidean analysis and site properties
                (euclidean, cy14, {}, 'for a single GMPE'),
                (euclidean, b14, {'eucl': ['G1']}, 'Number of labels'),
                ([comp.plot_trellis], cy14, {'site': {'site_class': 'C'}}, 'not supported in OQ')]:
            pth = self.get_config(models, **kwargs)
            for plot in plots:
                with self.assertRaisesRegex(ValueError, msg):
                    plot(pth, self.outdir)
            pyplot.close('all')

    def test_site_params(self):
        """
        Check the attenuation region is used by the ESHM20 version of the Kotha
        et al. (2020) GMM, and that a warning is raised if a site parameter
        which is required by a GMM is not provided.
        """
        def get_last(gmm, site):
            pth = self.get_config({gmm: {}}, {'maxR': 200}, site=site)
            return self.get_median(self.get_curves(pth), gmm).iloc[-1]

        self.assertEqual(len({get_last('KothaEtAl2020ESHM20', {'eshm20_region': region})
                              for region in [0, 1, 5]}), 3)
        with self.assertWarnsRegex(UserWarning, 'site parameters .*: soiltype'):
            missing = get_last('IdiniEtAl2017SInter', {})
        self.assertNotEqual(get_last('IdiniEtAl2017SInter', {'soiltype': 3}), missing)

    def test_vs30measured(self):
        """
        Check that the vs30 is inferred if this is not specified in the toml, and
        that it can be set as measured (which modifies both the median and the
        sigma of the ESHM20 version of the Kotha et al. (2020) GMM).
        """
        def get_results(site):
            pth = self.get_config({'KothaEtAl2020ESHM20': {}}, site=site)
            return [self.get_curves(pth), self.get_spectra(pth)]

        for default, inferred, measured in zip(get_results({}),
                                               get_results({'vs30measured': False}),
                                               get_results({'vs30measured': True})):
            pd.testing.assert_frame_equal(default, inferred)
            ratios = [self.get_median(df) / df.filter(like='Minus').iloc[:, 0].astype(float)
                      for df in (inferred, measured)] # exp(sigma)
            self.assertTrue(np.all(ratios[1] < ratios[0]))
            self.assertFalse(np.any(np.isclose(self.get_median(measured),
                                               self.get_median(inferred), rtol=0.01)))

    def test_rup_file(self):
        """
        Check that the provision of an OQ rupture in XML or CSV format is
        usable within the Comparison module (including those with one or
        several planar surfaces), and that it is only considered once in
        the Euclidean analysis.
        """
        for file in [self.rup_xml, self.rup_csv] + [
                os.path.join(os.path.dirname(case.__file__), 'rupture.csv')
                for case in [case_31, case_32]]:

            # Add the "rup_file" key to the config to override source params key
            pth = self.get_config({'ChiouYoungs2014': {}, 'BooreEtAl2014': {}},
                                  rup_file={'fname': file.replace('\\', '/')})

            # Check the rup read from file works correctly
            self.assertTrue(np.all(np.isfinite(self.get_curves(pth))))
            config = comp.Configurations(pth)
            self.assertEqual(list(config.mags_eucl), [config.rup.mag])
            self.assertEqual(
                compute_matrix_gmpes(config)['median']['PGA'].shape, (2, 50))

    def test_xml_gmc(self):
        """
        Check that a set of GMCs can be reconstructed correctly from an
        XML for use within the Comparison module.
        """
        # Test for only ASCR when plotting only LTs, and then all LTs and GMMs
        # NOTE: Three of the GMMs of the XML are repeated within another LT
        for trt, lt_only, num_lts, num_curves in [
                ("Active Shallow Crust", True, 1, 5), ("all", False, 3, 9)]:

            # Add the "gmc_xml" key to the config to override the "models" key
            pth = self.get_config({}, gmc_xml={
                'fname': self.gmc_xml, 'trt': trt, 'plot_lt_only': lt_only,
                'other_gmpes': ["[ChiouYoungs2014]\nregion='JPN'", "KothaEtAl2020ESHM20"]})

            # Check each of the GMMs and LTs has a curve
            config = comp.Configurations(pth)
            lts = [lt for lt in config.lt_mapping
                   if getattr(config, config.lt_mapping[lt]['wei'])]
            self.assertEqual(len(lts), num_lts)
            self.assertEqual(sum('plot_lt_only' in gmm for gmm in config.gmpes_list),
                             2 if lt_only else 0)
            medians = self.get_medians(self.get_curves(pth))
            self.assertEqual(len(medians.columns), num_curves)
            self.assertTrue(np.all(np.isfinite(medians)))

    def test_xml_gsims(self):
        """
        Check the GMMs within a GMC XML which can't be created again from their
        strings are those loaded from the XML.
        """
        table = '[GMPETable]\ngmpe_table="ENA_low_clC.hdf5"' # Relative to the XML
        avg = ('[AvgGMPE]\nb1.BooreEtAl2014.weight=0.2\n'
               'b2.CampbellBozorgnia2014.weight=0.8')
        xml = self.get_gmc_xml({'TRT': [(table, {'weight': 0.5}), (avg, {'weight': 0.5})]})
        shutil.copy(os.path.join(os.path.dirname(gsim.__file__), 'can15', 'nbcc2015_tables',
                                 'ENA_low_clC.hdf5'), os.path.dirname(xml))
        pth = self.get_config({}, gmc_xml={
            'fname': xml, 'trt': 'all',
            'other_gmpes': ['BooreEtAl2014', 'CampbellBozorgnia2014']})
        df = self.get_curves(pth)
        self.assertTrue(np.all(self.get_median(df, 'GMPETable') > 0))
        b14, cb14 = [np.log(self.get_median(df, f'| {gmm}'))
                     for gmm in ['BooreEtAl2014', 'CampbellBozorgnia2014']]
        np.testing.assert_allclose(
            np.log(self.get_median(df, 'AvgGMPE')), 0.2*b14 + 0.8*cb14)

    def test_euclidean_analysis(self):
        """
        Check the Sammon maps, clusters and Euclidean distance matrices when
        considering the median, 16th percentile and 84th percentiles of the
        distributions of predicted ground-motion from the considered GMPEs.
        """
        # Use unequal weights because an LT which is equidistant from its 2 GMMs
        # is a tie, so rounding would decide which one it is merged with first
        tmp = toml.load(self.config_file)
        tmp['models']['ChiouYoungs2014']['lt_weight_gmc1'] = 0.6
        tmp['models']['CampbellBozorgnia2014']['lt_weight_gmc1'] = 0.4
        config = comp.Configurations(self.write_toml(tmp))

        # Get the matrices of predictions for the GMPEs
        mtxs_per_perc = compute_matrix_gmpes(config)
        self.assertEqual(set(mtxs_per_perc), set(TARGET_ZMATRIX))
        for perc, mtxs in mtxs_per_perc.items():

            # Get the results for each IMT
            results = self.get_euclidean(config, mtxs, perc)
            coo_per_imt, z_matrix, matrix_dist = results
            for res in results:
                self.assertEqual(list(res), TARGET_CONFIG['imt_list'])

            for imt in TARGET_CONFIG['imt_list']:
                # Check the map is that of the GMPEs and LTs to plot
                data = np.vstack([mtxs[imt][:2], # Only the LT is plotted for gmc2
                                  mtxs[f"{imt}_lt_gmc_1"],
                                  mtxs[f"{imt}_lt_gmc_2"]])
                np.testing.assert_allclose(
                    coo_per_imt[imt], sammon(data, display=0)[0])

                # Check merge distances and cluster sizes match expected
                np.testing.assert_allclose(z_matrix[imt][:, 2:],
                                           TARGET_ZMATRIX[perc][imt],
                                           atol=1e-06)

                # Check the closest GMPEs or LTs are those merged first
                dist = matrix_dist[imt]
                self.assertEqual(dist.shape, (TARGET_EUCL, TARGET_EUCL))
                np.testing.assert_allclose(dist[np.triu_indices(TARGET_EUCL, 1)].min(),
                                           TARGET_ZMATRIX[perc][imt][0, 0],
                                           atol=1e-06)

    def test_euclidean_outputs(self):
        """
        Check a plot of each percentile is made for each Euclidean analysis.
        """
        pth = self.get_config({'ChiouYoungs2014': {}, 'BooreEtAl2014': {}})
        outdir = tempfile.mkdtemp(dir=self.outdir)
        for plot in [comp.plot_sammons, comp.plot_cluster, comp.plot_matrix]:
            plot(pth, outdir)
        self.assertEqual(set(os.listdir(outdir)), {
            f'{perc}_{name}.png' for perc in ['Median', '84th_perc', '16th_perc']
            for name in ['SammonMaps', 'Clustering', 'Euclidean']})

    def test_logic_tree_spectra_missing_periods(self):
        """
        Check the logic tree spectrum is the weighted mean (in natural log) of
        the GMMs where all of them cover the period, and is not given at the
        other periods.
        """
        models = {gmm: {'lt_weight_gmc1': 0.5} # The second one only goes up to 3 s
                  for gmm in ['AtkinsonBoore2006', 'BindiEtAl2014Rjb']}
        spectra = comp.plot_spectra(
            self.get_config(models, {'max_period': 5}), self.outdir)
        key, = spectra['lt_gmc_1']
        lt_mean = np.array(list(spectra['lt_gmc_1'][key][0].values()))
        gmms = np.array([spectra['med'][gmm][key] for gmm in spectra['med']])
        periods = spectra['periods']
        self.assertTrue(np.all(np.isnan(lt_mean[periods > 3])))
        self.assertFalse(np.any(np.isnan(lt_mean[periods <= 3])))
        np.testing.assert_allclose(lt_mean, np.exp(np.log(gmms).mean(axis=0)))

    def test_logic_tree_curves_and_spectra(self):
        """
        Check the logic tree attenuation curves, spectra and matrices of
        predictions are the weighted means (in natural log) of the GMMs when
        using unequal weights and a GMM which is in two logic trees.
        """
        weights = {'ChiouYoungs2014': {1: 0.7, 2: 0.2},
                   'CampbellBozorgnia2014': {1: 0.3},
                   'BooreEtAl2014': {2: 0.8}}
        pth = self.get_config(
            {gmm: {f'lt_weight_gmc{lt}': wt for lt, wt in weights[gmm].items()}
             for gmm in weights}, {'imt_list': ['PGA', 'SA(1.0)'], 'max_period': 0.2})

        def get_mean(vals, lt):
            # Get the weighted mean from a dict of ln values per GMM
            return sum(weights[gmm][lt] * vals[gmm]
                       for gmm in weights if lt in weights[gmm])

        # Attenuation curves and spectra
        for df, groups in [(self.get_curves(pth), ['PGA', 'SA(1.0)']),
                           (self.get_spectra(pth), [''])]:
            for group in groups:
                for branch in ['Median |', 'Median (g)', 'Plus Sigma', 'Minus Sigma']:
                    cols = [col for col in df if branch in col and group in col]
                    for lt in [1, 2] if cols else []:
                        lt_col, = [col for col in cols if f'lt_gmc_{lt}' in col]
                        vals = {gmm: np.log(df[col].astype(float))
                                for gmm in weights for col in cols if gmm in col}
                        self.assertEqual(len(vals), len(weights))
                        np.testing.assert_allclose(
                            df[lt_col].astype(float), np.exp(get_mean(vals, lt)))

        # Matrices of predictions
        mtxs_per_perc = compute_matrix_gmpes(comp.Configurations(pth))
        for imt in ['PGA', 'SA(1.0)']:
            for mtxs in mtxs_per_perc.values():
                vals = dict(zip(weights, mtxs[imt]))
                for lt in [1, 2]:
                    np.testing.assert_allclose(
                        mtxs[f"{imt}_lt_gmc_{lt}"], get_mean(vals, lt))

            # The median is only midway between the percentiles in natural log
            med, p84, p16 = [
                mtxs_per_perc[perc][imt] for perc in ['median', '84th_perc', '16th_perc']]
            np.testing.assert_allclose(med, (p16 + p84) / 2)
            self.assertTrue(np.all(p84 > p16))

    def test_logic_tree_unsupported_imt(self):
        """
        Check the matrices of predictions do not provide a logic tree for an
        IMT which is not supported by all of its GMMs.
        """
        config = comp.Configurations(self.get_config(
            {'BooreEtAl2014': {'lt_weight_gmc1': 0.5},
             'BindiEtAl2014Rjb': {'lt_weight_gmc1': 0.5}, # Only goes up to 3 s
             'ChiouYoungs2014': {}, 'CampbellBozorgnia2014': {}},
            {'imt_list': ['SA(1.0)', 'SA(4.0)']}, eucl=['B14', 'Bi14', 'CY14', 'CB14']))
        mtxs = compute_matrix_gmpes(config)['median']
        self.assertTrue(np.all(np.isfinite(mtxs['SA(1.0)_lt_gmc_1'])))
        self.assertTrue(np.all(np.isnan(mtxs['SA(4.0)_lt_gmc_1'])))

        # The GMM and logic tree without SA(4.0) are left out of its plots
        exp = {'SA(1.0)': ['B14', 'Bi14', 'CY14', 'CB14', 'lt_gmc_1'],
               'SA(4.0)': ['B14', 'CY14', 'CB14']}
        for imt in exp:
            labels = get_euclidean_data(imt, config.gmpe_labels, mtxs)[1]
            self.assertEqual(labels, exp[imt])
        coo, mtx_z, mtx_dist = self.get_euclidean(config, mtxs, 'median')
        for imt in exp:
            self.assertEqual(len(mtx_z[imt]), len(exp[imt]) - 1)
            self.assertEqual(len(mtx_dist[imt]), len(exp[imt]))
            self.assertEqual(len(coo[imt]), len(exp[imt]))

    def test_shared_gmm(self):
        """
        Check a GMM is plotted if it is within a logic tree for which the GMMs
        are to be plotted and another one for which they are not.
        """
        lt_1, lt_2 = {'lt_weight_gmc1': 0.5}, {'lt_weight_gmc2_plot_lt_only': 0.5}
        config = comp.Configurations(self.get_config({
            'BooreEtAl2014': lt_1, 'ChiouYoungs2014': {**lt_1, **lt_2},
            'CampbellBozorgnia2014': lt_2}))
        mtxs = compute_matrix_gmpes(config, ['median'])['median']
        data, labels, _, _ = get_euclidean_data('PGA', config.gmpe_labels, mtxs)
        self.assertEqual(labels, ['G0', 'G1', 'lt_gmc_1', 'lt_gmc_2'])
        for row, idxs in [(2, [0, 1]), (3, [1, 2])]:
            np.testing.assert_allclose(data[row], mtxs['PGA'][idxs].mean(axis=0))

    def test_macroseismic_intensity(self):
        """
        Check the MMI values are those provided by the GMMs (i.e. they are not
        in natural log), including within the logic trees and ratio plots.
        """
        models = {'AllenEtAl2012': {'lt_weight_gmc1': 0.3},
                  'AllenEtAl2012Rhypo': {'lt_weight_gmc1': 0.7},
                  'ChiouYoungs2014': {}} # Does not support MMI
        pth = self.get_config(
            models, {'imt_list': ['MMI', 'PGA']},
            ratios_baseline_gmm={'AllenEtAl2012': {}})
        df = self.get_curves(pth)
        mtxs = compute_matrix_gmpes(comp.Configurations(pth))['median']
        for branch, sign in [('Median |', 0), ('Plus', 1), ('Minus', -1)]:
            cols = [col for col in df if branch in col and 'MMI' in col]
            vals = {key: df[next(col for col in cols if f'| {key}' in col)]
                    for key in ['[AllenEtAl2012] ', '[AllenEtAl2012Rhypo] ', 'lt_gmc_1']}
            self.assertTrue(all(val.between(1, 12).all() for val in vals.values()))
            np.testing.assert_allclose(
                vals['lt_gmc_1'],
                0.3*vals['[AllenEtAl2012] '] + 0.7*vals['[AllenEtAl2012Rhypo] '])
        np.testing.assert_allclose(
            mtxs['MMI_lt_gmc_1'], 0.3*mtxs['MMI'][0] + 0.7*mtxs['MMI'][1])

    def test_ztor_scenarios(self):
        """
        Check scenarios with the same magnitude and depth but different ztor
        are all exported.
        """
        pth = self.get_config(
            {'ChiouYoungs2014': {'lt_weight_gmc1': 1.0}},
            source={'mags': [6, 6], 'depths': [20, 20], 'ztor': [1, 10]})
        for df in [self.get_curves(pth), self.get_spectra(pth)]:
            for model in ['ChiouYoungs2014', 'lt_gmc_1']:
                medians = self.get_medians(df, model)
                self.assertEqual(len(medians.columns), 2)
                self.assertTrue(all('ztor' in col for col in medians))
                self.assertFalse(np.allclose(
                    medians.iloc[:, 0], medians.iloc[:, 1], rtol=1e-2))

    def test_spectra_above_rupture(self):
        """
        Check the spectra are provided for the sites with an Rjb of zero.
        """
        for site in [{'up_or_down_dip': 1}, {'up_or_down_dip': 0}]:
            pth = self.get_config({'ChiouYoungs2014': {'lt_weight_gmc1': 1.0}},
                                  {'dist_type': 'rjb', 'dist_list': [0]}, site=site)
            df = self.get_spectra(pth)
            self.assertEqual(len(df.columns), 6)
            self.assertTrue(np.all(np.isfinite(df)))

    def test_flatfile_notes(self):
        """
        Check the values of a flatfile which are followed by a note in brackets
        are read as numbers, and that values of -999 are missing.
        """
        data = pd.read_csv(self.flatfile, dtype=str)
        for col in ['Mw', 'vs30_m_sec', 'epi_dist', 'rotD50_T1_000']:
            data.loc[3, col] += ' (note about the value)'
        pth = os.path.join(tempfile.mkdtemp(dir=self.outdir), 'flatfile.csv')
        data.to_csv(pth, index=False)
        pd.testing.assert_frame_equal(load_flatfile(pth), load_flatfile(self.flatfile))
        cols = ['epi_dist', 'rotD50_T1_000']
        data.loc[3, cols] = '-999'
        data.to_csv(pth, index=False)
        self.assertTrue(load_flatfile(pth).loc[3, cols + ['rhypo_dist']].isna().all())

    def test_observed_spectra(self):
        """
        Check an observed spectra from a csv can be plotted against predictions
        from GMPEs, that max_period is considered, and that only one distance
        is permitted.
        """
        fig = os.path.join(tempfile.mkdtemp(dir=self.outdir), 'ResponseSpectra.png')
        comp.plot_spectra(self.plot_obs_spectra, os.path.dirname(fig),
                          obs_spectra_fname=self.obs_spectra_csv)
        self.assertTrue(os.path.exists(fig))
        models = {'ChiouYoungs2014': {}}
        for max_period, exp in [(0.1, 0.1), (5, 2)]: # Record goes up to 2 s
            spectra = comp.plot_spectra(
                self.get_config(models, {'max_period': max_period}),
                self.outdir, obs_spectra_fname=self.obs_spectra_csv)
            self.assertEqual(spectra['periods'].max(), exp)
        with self.assertRaisesRegex(ValueError, '1 distance'):
            comp.plot_spectra(
                self.get_config(models, {'dist_list': [10, 50]}),
                self.outdir, obs_spectra_fname=self.obs_spectra_csv)

    def test_number_of_logic_trees(self):
        """
        Check there is not a limit on the number of logic trees.
        """
        models = {f'{i}-ChiouYoungs2014': {f'lt_weight_gmc{i}': 1.0}
                  for i in range(1, 12)}
        models['12-ChiouYoungs2014'] = {'region': 'JPN', 'lt_weight_gmc12': 1.0}
        pth = self.get_config(models)
        for df in [self.get_curves(pth), self.get_spectra(pth)]:
            first, same, other = [
                self.get_median(df, f'| lt_gmc_{lt} ') for lt in [1, 11, 12]]
            np.testing.assert_allclose(first, same)
            self.assertFalse(np.allclose(first, other, rtol=1e-3))

    def test_xml_options(self):
        """
        Check the use of a GMC XML with more than 4 TRTs, weights per IMT,
        custom labels and a baseline GMM for the ratio plots.
        """
        # The weight is zero for the IMT which is not supported by the GMM
        wts = [('ChiouYoungs2014', {'weight': 0.5, 'PGA': 0.2, 'SA(4.0)': 1.0}),
               ('BindiEtAl2014Rjb', {'weight': 0.5, 'PGA': 0.8, 'SA(4.0)': 0.0})]
        trts = {f'TRT {i}': [('ChiouYoungs2014', {'weight': 1.0})] for i in range(5)}
        xml = self.get_gmc_xml({'Active Shallow Crust': wts, **trts})
        pth = self.get_config(
            {}, {'imt_list': ['PGA', 'SA(1.0)', 'SA(4.0)']}, eucl=list('ABCDEFG'),
            gmc_xml={'fname': xml, 'trt': 'all'},
            custom_plotting={
                'custom_colors_flag': False, 'custom_colors_list': [],
                'custom_lt_labels': "{'lt_gmc_1': 'Crust', 'lt_gmc_6': 'Last'}"},
            ratios_baseline_gmm={'ChiouYoungs2014': {}})
        config = comp.Configurations(pth)
        self.assertEqual([val['label'] for val in config.lt_mapping.values()],
                         ['Crust'] + [f'Logic Tree {i+2} (TRT {i})'
                                      for i in range(4)] + ['Last'])

        # Check the weights
        gmms = ['ChiouYoungs2014', 'BindiEtAl2014Rjb', 'lt_gmc_1']
        df = self.get_curves(pth)
        mtxs = compute_matrix_gmpes(config)['median']
        for imt, wt in [('PGA', 0.2), ('SA(1.0)', 0.5), ('SA(4.0)', 1.0)]:
            cy14, bi14, lt = [np.log(self.get_median(df, imt, gmm)) for gmm in gmms]
            exp = cy14 if wt == 1 else wt*cy14 + (1 - wt)*bi14
            np.testing.assert_allclose(lt, exp, atol=1e-9)
            exp = mtxs[imt][0] if wt == 1 else wt*mtxs[imt][0] + (1 - wt)*mtxs[imt][1]
            np.testing.assert_allclose(mtxs[f'{imt}_lt_gmc_1'], exp)
        spectra = self.get_spectra(pth)
        cy14, bi14, lt = [
            np.log(self.get_median(spectra, gmm).loc[0.0]) for gmm in gmms]
        np.testing.assert_allclose(lt, 0.2*cy14 + 0.8*bi14)

        # Check the other plots
        comp.plot_ratios(pth, self.outdir)
        labels = get_euclidean_data(
            'PGA', config.gmpe_labels, mtxs, config.lt_labels)[1]
        self.assertEqual(labels, list('ABCDEFG') + ['Crust'] + [
            f'lt_gmc_{i}' for i in range(2, 6)] + ['Last'])

    def test_euclidean_data_imts(self):
        """
        Check the logic trees of another IMT with a similar name are not used.
        """
        mtxs = {'SA(1.0)': np.array([[1., 2.], [2., 3.]]),
                'SA(1.0)_lt_gmc_1': np.array([1.5, 2.5]),
                'AvgSA(1.0)': np.array([[5., 6.], [7., 8.]]),
                'AvgSA(1.0)_lt_gmc_1': np.array([6., 7.]),
                'gmpe_list': ['a', 'b']}
        data, labels, _, is_lt = get_euclidean_data('SA(1.0)', ['A', 'B'], mtxs)
        np.testing.assert_array_equal(data, [[1., 2.], [2., 3.], [1.5, 2.5]])
        self.assertEqual(labels, ['A', 'B', 'lt_gmc_1'])
        self.assertEqual(list(is_lt), [False, False, True])

    def test_matrix_min_rrup(self):
        """
        Check the matrices of predictions can be computed when the distances
        are limited using a minimum Rrup.
        """
        shapes = []
        for min_r in [0, 40]:
            mtxs = compute_matrix_gmpes(comp.Configurations(self.get_config(
                {'ChiouYoungs2014': {}, 'BooreEtAl2014': {}},
                {'dist_type': 'rrup', 'minR': min_r, 'maxR': 60})))['median']
            self.assertTrue(np.all(np.isfinite(mtxs['PGA'])))
            shapes.append(mtxs['PGA'].shape)
        self.assertEqual(shapes[0], (2, 120)) # Two magnitudes
        self.assertTrue(0 < shapes[1][1] < 120)

    def test_reference_depths_real_and_sentinel(self):
        """
        Test Vs30-based inference of z1pt0, z2pt5, z1pt4 is working correctly
        """
        base = toml.load(self.config_file)
        base['models'] = {
            'ChiouYoungs2014': {'lt_weight_gmc1': 0.34}, # z1pt0
            'CampbellBozorgnia2014': {'lt_weight_gmc1': 0.33}, # z2pt5
            'MorikawaFujiwara2013Crustal': {'lt_weight_gmc1': 0.33}} # z1pt4

        cases = [
            ('real', {'z1pt0': 30.0, 'z2pt5': 0.57, 'z1pt4': 100.0}),
            ('sentinel', {'z1pt0': -999, 'z2pt5': -999, 'z1pt4': -999}),
        ]
        for tag, depths in cases: # tag is key, depths is the dict
            # Make the assoc. toml and write it to a tmp
            cfg = dict(base)
            cfg['site_properties'] = {**base['site_properties'], **depths}

            # Check curves match the expected values
            self.check_expected(self.get_curves(self.write_toml(cfg)),
                                f'exp_curves_ref_depths_{tag}.csv')

    @classmethod
    def tearDownClass(self):
        """
        Remove the test outputs.
        """
        shutil.rmtree(self.outdir)
