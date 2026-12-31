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
Core test suite for the database and residuals construction.
"""
import io
import os
import sys
import ast
import pprint
import shutil
import tempfile
import unittest
import pickle
from unittest import mock
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from scipy.stats import norm

from openquake.hazardlib import valid
import openquake.smt.residuals.gmpe_residuals as res
import openquake.smt.residuals.residual_plotter as rspl
from openquake.smt.residuals.parsers.esm_url_flatfile_parser import (
    ESMFlatfileParserURL)


BASE = os.path.join(os.path.dirname(__file__), "data")
TMP_FIG = os.path.join(tempfile.mkdtemp(), 'figure.png')
TMP_TAB = os.path.join(tempfile.mkdtemp(), 'table.csv')
TMP_XML = os.path.join(tempfile.mkdtemp(), 'gmc.xml')


def compare_residuals(observed, expected):
    """
    Compare lists of triple dictionaries gsim -> imt -> key -> values.
    """
    tmpdir = tempfile.mkdtemp()
    Result(tmpdir).save(observed)
    for idx, (obs, exps) in enumerate(zip(observed, expected)):
        for gsim, ddic in exps.items():
            for imt, dic in ddic.items():
                for key, exp in dic.items():
                    got = obs[gsim][imt][key]
                    if not hasattr(exp, '__len__'):
                        exp = [exp]
                        got = [got]
                    for i, x in enumerate(exp):
                        if x is not None:
                            AAC(got[i], exp[i], atol=1e-8,
                                err_msg=f'in {gsim}-{idx}-{imt}-{key}-{i}')
    else:
        shutil.rmtree(tmpdir)


class Result:
    """
    Logic to read and save the residuals as .py data files.
    """
    def __init__(self, dname):
        self.dname = dname

    def save(self, dddics):
        if not os.path.exists(self.dname):
            os.mkdir(self.dname)
        for i, dddic in enumerate(dddics):
            for gsim, ddic in dddic.items():
                with open(self.dname + f'/{gsim}-{i}.py', 'w') as f:
                    for k1, dic in ddic.items():
                        for k2, vals in dic.items():
                            if isinstance(vals, np.ndarray):
                                dic[k2] = [self.fix(x) for x in vals]
                            else:
                                dic[k2] = self.fix(vals)
                    pprint.pprint(ddic, f)
                    print(f'Saved {f.name}', file=sys.stderr)

    def read(self, gsim, idx=0):
        for fname in os.listdir(self.dname):
            if fname.startswith(gsim) and fname.endswith(f'-{idx}.py'):
                with open(os.path.join(self.dname, fname)) as f:
                    js = f.read()
                    return ast.literal_eval(js)
                
    def fix(self, number):
        if np.isnan(number):
            return None
        else:
            return float(number)


AAC = np.testing.assert_allclose
GSIMS = ['KothaEtAl2020', 'LanzanoEtAl2019_RJB_OMO']
CWD = os.path.dirname(__file__)
RES = Result(os.path.join(CWD, 'exp_regular'))
EXP = {gsim: RES.read(gsim) for gsim in GSIMS}
RES_STATIONS = Result(os.path.join(CWD, 'exp_stations'))
EXP_STATIONS = [{gsim: RES_STATIONS.read(
    gsim, idx) for gsim in GSIMS} for idx in range(8)]


class ResidualsTestCase(unittest.TestCase):
    """
    Core test case for the residuals objects.
    """
    @classmethod
    def setUpClass(cls):
        """
        Setup constructs the database from the ESM test data.
        """
        # Make the database
        ifile = os.path.join(BASE, "residual_tests_data.csv")
        cls.out_location = os.path.join(BASE, "residual_tests")
        if os.path.exists(cls.out_location):
            shutil.rmtree(cls.out_location)
        parser = ESMFlatfileParserURL.autobuild(
            "000", "ESM_test_subset", cls.out_location, ifile)
        del parser
        cls.database_file = os.path.join(cls.out_location,
                                         "metadatafile.pkl")
        with open(cls.database_file, "rb") as f:
            cls.database = pickle.load(f)

        # Add the GMPE list and IMTs
        cls.imts = ["PGA", "SA(1.0)"]

        # Compute residuals here to avoid repeating in each test
        cls.residuals = res.Residuals(GSIMS, cls.imts)
        cls.residuals.compute_residuals(cls.database, component="Geometric")
        cls.residuals.get_residual_statistics()

        # Add other params to class
        cls.toml = os.path.join(BASE, 'residuals_test.toml')
        cls.xml = os.path.join(BASE, 'residuals_test.xml')
        cls.exp = EXP
        cls.st_rec_min = 3
        cls.exp_stations = EXP_STATIONS

    def test_residual_values(self):
        """
        Check correctness of values for computed residuals.
        """
        compare_residuals([self.residuals.residuals], [self.exp])

    def test_unnormalised_residual_values(self):
        """
        All residual components use natural-log units when requested.
        """
        residuals = res.Residuals(GSIMS, self.imts)
        residuals.compute_residuals(self.database, component="Geometric",
                                    normalise=False)
        for ctx in residuals.contexts:
            for gmpe in residuals.gmpe_list:
                for imt in self.imts:
                    values = ctx["Residual"][gmpe][imt]
                    expected = ctx["Expected"][gmpe][imt]
                    observed = ctx["Observations"][imt][ctx["Retained"][imt]]
                    assert_allclose(values["Total"],
                                    np.log(observed) - expected["Mean"])
                    assert_allclose(values["Total"],
                                    values["Inter event"] + values["Intra event"],
                                    atol=1e-12)

    def test_residuals_execution_from_toml(self):
        """
        Tests basic execution of residuals when specifying gmpes
        and imts from a toml file - not correctness of values.
        """
        residuals = res.Residuals.from_toml(self.toml)
        residuals.compute_residuals(self.database, component="Geometric")
        residuals.get_residual_statistics()

    def test_residuals_execution_from_xml(self):
        """
        Tests basic execution of residuals when specifying
        gmpes from an OQ GMC XML and the IMTs from a list.
        """
        residuals = res.Residuals.from_xml(self.xml, self.imts)
        residuals.compute_residuals(self.database, component="Geometric")
        residuals.get_residual_statistics()

    def test_extrapolation_check(self):
        """
        Check that a GMM defined for outside it's period range raises
        an error.
        """
        # K20 only has coefficients for up to 8 seconds
        with self.assertRaises(ValueError):
            res.Residuals(["KothaEtAl2020"], ["SA(1.0)", "SA(10.0)" ])

    def test_export_execution(self):
        """
        Tests execution of the residuals exporting function.
        """
        out_loc = os.path.join(self.out_location, "residuals.txt")
        self.residuals.export_residuals(out_loc)

    def test_pickle_execution(self):
        """
        Tests execution of the residuals pickling function.
        """
        out_loc = os.path.join(self.out_location, "residuals.pkl")
        self.residuals.pickle_residuals(out_loc)
        # Also check it can be loaded again as a residuals object
        with open(out_loc, 'rb') as f:
            residuals = pickle.load(f)
            assert isinstance(residuals, res.Residuals)

    def test_llh_execution(self):
        """
        Tests basic execution of loglikelihood score (Scherbaum et al.
        2009) computation- not correctness of values.
        """
        self.residuals.get_llh_values()

    def test_llh_ln_units(self):
        """
        Check the LLH does not depend on if the residuals are normalised.
        """
        residuals = res.Residuals(GSIMS, self.imts)
        residuals.compute_residuals(self.database, normalise=False)
        residuals.get_llh_values()
        self.residuals.get_llh_values()
        for gmpe in GSIMS:
            for key, exp in self.residuals.llh[gmpe].items():
                assert_allclose(residuals.llh[gmpe][key], exp)

    def test_edr_execution(self):
        """
        Tests basic execution of EDR score (Scherbaum et al.
        2004) computation- not correctness of values.
        """
        self.residuals.get_edr_values()
          
    def test_stochastic_area_execution(self):
        """
        Tests basic execution of stochastic area metric scores (Sunny
        et al. 2021) computation - not correctness of values.
        """
        self.residuals.get_sto_wrt_imt()

    def test_plot_execution(self):
        """
        Tests execution of gmpe ranking metric plotting functions and
        the means and stddevs plotting function.
        """
        # First compute the metrics
        self.residuals.get_llh_values()
        self.residuals.get_edr_wrt_imt()
        self.residuals.get_sto_wrt_imt()

        # Make the plots
        rspl.plot_residual_means_and_stds_with_period(self.residuals, TMP_FIG)
        rspl.plot_edr_with_period(self.residuals, TMP_FIG)
        rspl.plot_llh_with_period(self.residuals, TMP_FIG)

    def test_period_plots_other_imts(self):
        """
        Check the IMTs without a period are left out of the plots versus
        period, and that they are not removed from the residuals object.
        """
        imts = ["PGV", "SA(1.0)", "PGA"]
        residuals = res.Residuals(GSIMS, imts)
        residuals.compute_residuals(self.database)
        residuals.get_llh_values()
        residuals.get_edr_wrt_imt()
        residuals.get_sto_wrt_imt()
        gmpe = GSIMS[0]
        for plot, metric in [
            (rspl.plot_llh_with_period, residuals.llh[gmpe]),
            (rspl.plot_edr_with_period, residuals.edr_values_wrt_imt[gmpe]["MDE Norm"]),
            (rspl.plot_sto_with_period, residuals.stoch_areas_wrt_imt[gmpe]),
        ]:
            with mock.patch.object(rspl.plt, "close"):
                plot(residuals, TMP_FIG)
            line = rspl.plt.gcf().axes[0].lines[0]
            rspl.plt.close("all")
            assert_allclose(line.get_xdata(), [0.0, 1.0])
            assert_allclose(line.get_ydata(), [metric["PGA"], metric["SA(1.0)"]])
        rspl.plot_residual_means_and_stds_with_period(residuals, TMP_FIG)
        self.assertEqual(list(residuals.imts), imts)

        # At least two IMTs with a period are required
        residuals = res.Residuals(GSIMS, ["PGV", "PGA"])
        residuals.compute_residuals(self.database)
        with self.assertRaises(ValueError):
            rspl.plot_residual_means_and_stds_with_period(residuals, TMP_FIG)

    def test_recompute_residuals(self):
        """
        Check the residuals can be recomputed using the same object, and that
        the ranking metrics of the previous residuals are not retained.
        """
        residuals = res.Residuals(GSIMS, self.imts)
        residuals.compute_residuals(self.database)
        residuals.get_llh_values()
        residuals.compute_residuals(self.database, normalise=False)
        self.assertFalse(hasattr(residuals, "llh"))
        expected = res.Residuals(GSIMS, self.imts)
        expected.compute_residuals(self.database, normalise=False)
        for gmpe in GSIMS:
            for imt in self.imts:
                for res_type, exp in expected.residuals[gmpe][imt].items():
                    assert_allclose(residuals.residuals[gmpe][imt][res_type], exp)

    def test_export_values(self):
        """
        Check the predicted ground motions, sigmas and station elevations
        within the exported residuals.
        """
        residuals = res.Residuals(GSIMS, ["PGA"])
        residuals.compute_residuals(self.database)
        residuals.export_residuals(TMP_TAB)
        with open(TMP_TAB) as f:
            event = f.read().split("\n\n")[0].split("\n")[1:]
        table = pd.read_csv(io.StringIO("\n".join(event)), sep=r"\s+")
        ctx = residuals.contexts[0]
        keep = ctx["Retained"]["PGA"]
        altitudes = {rec.site.id: rec.site.altitude for rec in self.database.records}
        for code, elevation in zip(table["st_code"], table["st_elevation"]):
            assert_allclose(elevation, altitudes[code], atol=1e-3)
        for gmpe in GSIMS:
            key = f"GMM={gmpe}_IMT=PGA"
            exp = ctx["Expected"][gmpe]["PGA"]
            pred, sigma = table[f"{key}_Median_Predicted"], table[f"{key}_Total_Sigma"]
            assert_allclose(pred, np.exp(exp["Mean"]), rtol=1e-6)
            assert_allclose(sigma, exp["Total"], rtol=1e-6)
            obs = ctx["Observations"]["PGA"][keep]
            assert_allclose(table[f"{key}_Total_Residuals"],
                            (np.log(obs) - exp["Mean"]) / exp["Total"], rtol=1e-6)

    def test_llh_weights_average(self):
        """
        Check the average LLH weights are those of the individual IMTs (i.e.
        without the weights from all of the IMTs pooled together).
        """
        self.residuals.get_llh_values()
        rspl.llh_weights(self.residuals)
        weights = self.residuals.llh_weights
        assert_allclose(weights.loc["Avg over imts"], weights.loc[self.imts].mean())

    def test_cav_and_arias_units(self):
        """
        Check the observed CAV (cm/s in the flatfile) and Arias intensity (cm/s
        in the ESM flatfiles) are converted to the units of the GMMs.
        """
        residuals = res.Residuals(["CampbellBozorgnia2019"], ["CAV", "IA"])
        residuals.compute_residuals(self.database, component="rotD50")
        flatfile = pd.read_csv(os.path.join(BASE, "residual_tests_data.csv"))
        for imt, col, factor in [("CAV", "rotd50_cav", 1 / 980.665),
                                 ("IA", "rotd50_ai", 0.01)]:
            obs = np.concatenate(
                [ctx["Observations"][imt] for ctx in residuals.contexts])
            assert_allclose(np.sort(obs), np.sort(flatfile[col] * factor), rtol=1e-5)

    def test_means_and_stds_plot_labels(self):
        """
        Check the titles of the means and stddevs plot state if the
        residuals are normalised or in ln units.
        """
        for normalise, label in ((True, "normalised"), (False, "ln units")):
            residuals = res.Residuals(GSIMS, self.imts)
            residuals.compute_residuals(self.database, normalise=normalise)
            with mock.patch.object(rspl.plt, "close"):
                rspl.plot_residual_means_and_stds_with_period(residuals, TMP_FIG)
            axs = rspl.plt.gcf().axes
            rspl.plt.close()
            self.assertEqual(axs[0].get_title(), f"Mean of GMPE Residuals ({label})")
            self.assertEqual(axs[1].get_title(), f"Std Dev of GMPE Residuals ({label})")
            # Reference line of one only for the stddevs of normalised residuals
            self.assertEqual(len(axs[1].lines), int(normalise))

    def test_histogram_and_trend_plot_labels(self):
        """
        Check the histogram and trend plots label the residuals as Z if
        normalised, or as in ln units if not.
        """
        gmpe, imt = GSIMS[0], "PGA"
        for normalise, label in ((True, "Z (PGA)"), (False, "Residual (PGA, ln units)")):
            residuals = res.Residuals(GSIMS, self.imts)
            residuals.compute_residuals(self.database, normalise=normalise)
            with mock.patch.object(rspl.plt, "close"):
                rspl.ResidualPlot(residuals, gmpe, imt, TMP_FIG)
            axs = rspl.plt.gcf().axes
            rspl.plt.close()
            for ax in axs:
                self.assertEqual(ax.get_xlabel(), label)
                # Standard normal only plotted for the normalised residuals
                self.assertEqual(len(ax.lines), 1 + int(normalise))
            for plot in (rspl.ResidualWithDistance, rspl.ResidualWithMagnitude,
                         rspl.ResidualWithDepth, rspl.ResidualWithVs30):
                with mock.patch.object(rspl.plt, "close"):
                    plot(residuals, gmpe, imt, TMP_FIG)
                axs = rspl.plt.gcf().axes
                rspl.plt.close()
                for ax in axs:
                    self.assertEqual(ax.get_ylabel(), label)

    def test_histogram_bars(self):
        """
        Check each histogram bar is centred on the bin of the residuals
        which it represents, and that no bars are cut off.
        """
        gmpe, imt, width = GSIMS[0], "PGA", 0.5
        with mock.patch.object(rspl.plt, "close"):
            rspl.ResidualPlot(self.residuals, gmpe, imt, TMP_FIG, bin_width=width)
        axs = rspl.plt.gcf().axes
        rspl.plt.close()
        for ax, res_type in zip(axs, self.residuals.types[gmpe][imt]):
            values = self.residuals.residuals[gmpe][imt][res_type]
            values = values[np.isfinite(values)]
            for bar in ax.patches:
                mid = bar.get_x() + bar.get_width() / 2
                in_bin = (values >= mid - width / 2) & (values < mid + width / 2)
                assert_allclose(bar.get_height(), in_bin.mean() / width, atol=1e-12)
            self.assertLessEqual(ax.get_xlim()[0], values.min())
            self.assertGreaterEqual(ax.get_xlim()[1], values.max())

    def test_table_and_export_units(self):
        """
        Check the means and stddevs table and the exported residuals state
        if the residuals are normalised or in ln units.
        """
        for normalise, units in ((True, "normalised"), (False, "ln units")):
            residuals = res.Residuals(GSIMS, self.imts)
            residuals.compute_residuals(self.database, normalise=normalise)
            rspl.residual_means_and_stds_table(residuals, TMP_TAB)
            table = pd.read_csv(TMP_TAB, header=[0, 1], index_col=0)
            self.assertEqual(table.columns.names[0], f"Residuals ({units})")
            for gmpe in GSIMS:
                for imt in self.imts:
                    stats = residuals.get_residual_statistics_for(gmpe, imt)
                    assert_allclose(table.loc["Total Mean", (gmpe, imt)],
                                    stats["Total"]["Mean"])
            residuals.export_residuals(TMP_TAB)
            with open(TMP_TAB) as f:
                headers = [line for line in f if line.startswith("Event:")]
            self.assertTrue(headers)
            for header in headers:
                self.assertTrue(header.endswith(f"Residuals: {units}\n"))

    def test_tables_and_xml_exporting_execution(self):
        """
        Tests execution of table exporting functions + exporting of
        a GMC XML which uses each ranking metric's normalised scores
        for the weights assigned to each GMM.
        """
        # First compute the metrics
        self.residuals.get_llh_values()
        self.residuals.get_edr_wrt_imt()
        self.residuals.get_sto_wrt_imt()
        
        # Tables of values
        rspl.residual_means_and_stds_table(self.residuals, TMP_TAB)
        rspl.llh_table(self.residuals, TMP_TAB)
        rspl.edr_table(self.residuals, TMP_TAB)
        rspl.sto_table(self.residuals, TMP_TAB)
        
        # Tables of weights
        rspl.llh_weights(self.residuals, TMP_TAB)
        rspl.edr_weights(self.residuals, TMP_TAB)
        rspl.sto_weights(self.residuals, TMP_TAB)

        # Write GMC XML using each set of score-based weights
        for metric in ["LLH", "EDR", "STO", "equal"]:
            self.residuals.export_gmc_xml(metric, TMP_XML)
        
    def test_single_station_execution_and_values(self):
        """
        Test execution of single station residual analysis functions and
        correctness of values. Execution of plots is also tested here.
        """
        # Get sites with at least 3 record each
        top_sites = sorted(
            self.database.rank_sites_by_record_count(self.st_rec_min))
            
        # Create SingleStationAnalysis object
        ssa1 = res.SingleStationAnalysis(top_sites, GSIMS, self.imts)
        
        # Compute total, inter-event and intra-event residuals for each site
        # (repeated to check the residuals are replaced and not added to)
        ssa1.get_site_residuals(self.database)
        ssa1.get_site_residuals(self.database)
        self.assertEqual(len(ssa1.site_residuals), len(top_sites))

        # Get station residual statistics per GMPE and per imt
        ssa_csv_output = os.path.join(self.out_location, 'ssa_test.csv')
        ssa1.station_residual_statistics(ssa_csv_output)

        # Check exp vs obs delta_s2ss, delta_woes, phi_ss,s per station
        compare_residuals(
            [stat.site_analysis for stat in ssa1.site_residuals], EXP_STATIONS)

        # Check num. sites, GMPEs and intensity measures + csv outputted
        self.assertTrue(len(ssa1.site_ids) == len(top_sites))
        self.assertTrue(len(ssa1.gmpe_list) == len(GSIMS))
        self.assertTrue(len(ssa1.imts) == len(self.imts))
        self.assertTrue(ssa_csv_output)
        
        # Check plots executed for each GMPE and intensity measure
        for gmpe in GSIMS:
            for imt in self.imts:                        
                output_all_res_plt = os.path.join(
                    self.out_location, gmpe + imt + 'AllResPerSite.jpg') 
                output_intra_res_comp_plt = os.path.join(
                    self.out_location, gmpe + imt + 'IntraResCompPerSite.jpg') 
                rspl.ResidualWithSite(
                    ssa1, gmpe, imt, output_all_res_plt, filetype='jpg')
                rspl.IntraEventResidualWithSite(ssa1, gmpe, imt,
                                                output_intra_res_comp_plt,
                                                filetype='jpg')
                # Check plots outputted
                self.assertTrue(output_all_res_plt)
                self.assertTrue(output_intra_res_comp_plt)

    def test_single_station_event_terms(self):
        """
        Check the residuals of each site match those of the same records in
        the regular analysis (i.e. the inter-event residuals are computed
        from the records of all of the stations).
        """
        # Get residuals per event and station from the regular analysis
        exp = {}
        for ctx in self.residuals.contexts:
            for gmpe in GSIMS:
                for imt in self.imts:
                    sites = np.array(ctx["Ctx"].custom_site_id)[ctx["Retained"][imt]]
                    for idx, site in enumerate(sites):
                        exp[ctx["EventID"], site, gmpe, imt] = {
                            res_type: vals[idx] for res_type, vals in
                            ctx["Residual"][gmpe][imt].items()}

        # Compare to the residuals per site
        sites = sorted(self.database.rank_sites_by_record_count(self.st_rec_min))
        ssa = res.SingleStationAnalysis(sites, GSIMS, self.imts)
        ssa.get_site_residuals(self.database)
        num = 0
        for site, resid in zip(sites, ssa.site_residuals):
            for ctx in resid.contexts:
                for gmpe in GSIMS:
                    for imt in self.imts:
                        for res_type, vals in ctx["Residual"][gmpe][imt].items():
                            if len(vals) == 0:
                                continue
                            assert_allclose(
                                vals, exp[ctx["EventID"], site, gmpe, imt][res_type])
                            num += 1
        self.assertGreater(num, 0)

    def test_single_station_units(self):
        """
        Check the single station residuals can be computed in ln units, and
        that the plots use the computed residuals and state their units.
        """
        sites = sorted(self.database.rank_sites_by_record_count(self.st_rec_min))
        gmpe, imt = GSIMS[0], "PGA"
        ssa, csv = {}, os.path.join(self.out_location, 'ssa_units.csv')
        for normalise, units, ylabel in (
                (True, "normalised", "Z (PGA)"),
                (False, "ln units", "Residual (PGA, ln units)")):
            ssa[normalise] = res.SingleStationAnalysis(sites, GSIMS, self.imts)
            ssa[normalise].get_site_residuals(self.database, normalise=normalise)
            ssa[normalise].station_residual_statistics(csv)
            with open(csv) as f:
                self.assertEqual(f.readline(), f"Residuals: {units}\n")

            # Total, inter-event and intra-event residuals per site
            with mock.patch.object(rspl.plt, "close"):
                rspl.ResidualWithSite(ssa[normalise], gmpe, imt, TMP_FIG)
            axs = rspl.plt.gcf().axes
            rspl.plt.close()
            for ax, res_type in zip(axs, ssa[normalise].types[gmpe][imt]):
                self.assertEqual(ax.get_ylabel(), ylabel)
                exp = np.concatenate([
                    site.residuals[gmpe][imt][res_type]
                    for site in ssa[normalise].site_residuals])
                assert_allclose(ax.collections[0].get_offsets()[:, 1],
                                exp[np.isfinite(exp)])

            # Components of the intra-event residuals per site
            with mock.patch.object(rspl.plt, "close"):
                rspl.IntraEventResidualWithSite(ssa[normalise], gmpe, imt, TMP_FIG)
            axs = rspl.plt.gcf().axes
            rspl.plt.close()
            for ax in axs:
                self.assertTrue(ax.get_ylabel().endswith(f"(PGA, {units})"))

        # Normalised residuals are the ln unit residuals divided by sigma
        for norm_site, ln_site in zip(ssa[True].site_residuals, ssa[False].site_residuals):
            for res_type, sigma in (("Total", "Expected total"),
                                    ("Intra event", "Expected intra")):
                assert_allclose(
                    norm_site.site_analysis[gmpe][imt][res_type],
                    ln_site.site_analysis[gmpe][imt][res_type] /
                    ln_site.site_analysis[gmpe][imt][sigma])

    def test_single_station_missing_values(self):
        """
        Check a station without values for an IMT does not affect the statistics
        of the other stations, and that the results can be exported for a GMM
        which has arguments.
        """
        gmm, imt = '[AbrahamsonEtAl2014]\nregion = "JPN"', "PGA"
        sites = self.database.rank_sites_by_record_count(self.st_rec_min)
        ssa = res.SingleStationAnalysis(sites, [valid.gsim(gmm)], [imt])
        gmpe = list(ssa.gmpe_list)[0]
        ssa.get_site_residuals(self.database)
        for store in (ssa.site_residuals[0].residuals, ssa.site_residuals[0].modelled):
            for key in store[gmpe][imt]:
                store[gmpe][imt][key] = np.array([])
        ssa.station_residual_statistics(TMP_TAB)
        site_terms = [np.mean(site.residuals[gmpe][imt]["Intra event"])
                      for site in ssa.site_residuals[1:]]
        assert_allclose(ssa.mean_deltaS2S[gmpe][imt], np.mean(site_terms))
        assert_allclose(ssa.phi_S2S[gmpe][imt], np.std(site_terms, ddof=1))
        rspl.ResidualWithSite(ssa, gmpe, imt, TMP_FIG)
        rspl.IntraEventResidualWithSite(ssa, gmpe, imt, TMP_FIG)

    def test_single_station_execution_from_toml(self):
        """
        Test execution of single station residual analysis using GMPEs and
        imts specified within a toml file. Correctness of values is not tested.
        """
        # Get sites with at least 3 record each
        top_sites = self.database.rank_sites_by_record_count(self.st_rec_min)
        
        # Create SingleStationAnalysis object from toml
        ssa1 = res.SingleStationAnalysis.from_toml(list(top_sites.keys()), self.toml)
        
        # Compute total, inter-event and intra-event residuals for each site
        ssa1.get_site_residuals(self.database)
                
    @classmethod
    def tearDownClass(cls):
        """
        Deletes the database.
        """
        shutil.rmtree(cls.out_location)


class StochasticAreaTestCase(unittest.TestCase):
    def _context(self, obs, mean, sigma):
        # Predictions have already been restricted to retained obs
        obs = np.asarray(obs, dtype=float)
        return {
            'Observations': {'PGA': np.exp(obs)},
            'Retained': {'PGA': np.flatnonzero(~np.isnan(obs))},
            'Expected': {'model': {'PGA': {
                'Mean': np.asarray(mean, dtype=float),
                'Total': np.broadcast_to(sigma, np.shape(mean))}}}}

    def _score(self, contexts):
        residuals = object.__new__(res.Residuals)
        residuals.gmpe_list = {'model': None} # Skip making a GMM
        residuals.imts = ['PGA']
        residuals.contexts = contexts
        residuals.get_sto_wrt_imt()
        return residuals.stoch_areas_wrt_imt['model']['PGA']

    def test_disjoint_and_crossing_distributions(self):
        # Zero sigma gives exact empirical distributions, including ties
        cases = [([0, 1, 2], [3, 4, 5], 3.),
                 ([-1, 0, 1], [-2, 0, 2], 2 / 3),
                 ([0, 1, 2], [0, 2, 2], 1 / 3)]
        for obs, mean, expected in cases:
            with self.subTest(obs=obs, mean=mean):
                got = self._score([self._context(obs, mean, 0.)])
                assert_allclose(got, expected, atol=1E-14)

    def test_predictive_sigma(self):
        # W1 between a point and a Gaussian is the folded-normal mean
        for offset, sigma in [(0., 0.1), (1., 0.5), (3., 2.)]:
            with self.subTest(offset=offset, sigma=sigma):
                expected = (2 * sigma * norm.pdf(offset / sigma)
                            + offset * (2 * norm.cdf(offset / sigma) - 1))
                got = self._score([self._context([0.], [offset], sigma)])
                assert_allclose(got, expected, atol=5E-04, rtol=0)

    def test_missing_observations(self):
        together = self._context([0., 1., 3.], [0., 2., 4.], [0.1, 0.5, 2.])
        missing = self._context([0., np.nan, 1., 3.], [0., 2., 4.],
                                [0.1, 0.5, 2.])
        assert_allclose(self._score([missing]), self._score([together]))
