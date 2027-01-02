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
import copy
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
from openquake.hazardlib.gsim_lt import GsimLogicTree
import openquake.smt.residuals.gmpe_residuals as res
import openquake.smt.residuals.residual_plotter as rspl
from openquake.smt.tests.helpers import ESM_FLATFILE, build_database, get_axes


BASE = os.path.join(os.path.dirname(__file__), "data")


def get_record_residuals(residuals):
    """
    Return the residuals of each record as a dictionary with a key of the event
    ID, site ID, GMPE, IMT and type of residual.
    """
    values = {}
    for ctx in residuals.contexts:
        for gmpe in ctx["Residual"]:
            for imt, res_types in ctx["Residual"][gmpe].items():
                sites = np.array(ctx["Ctx"].custom_site_id)[ctx["Retained"][imt]]
                for res_type, vals in res_types.items():
                    assert len(vals) == len(sites)
                    for site, val in zip(sites, vals):
                        values[ctx["EventID"], site, gmpe, imt, res_type] = val
    return values


def compare_residuals(observed, expected):
    """
    Compare lists of triple dictionaries gsim -> imt -> key -> values. The
    observed values are saved to a folder, which is kept if they differ.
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
                            assert_allclose(
                                got[i], exp[i], atol=1e-7,
                                err_msg=f'in {gsim}-{idx}-{imt}-{key}-{i}')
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
                    out = {}
                    for k1, dic in ddic.items():
                        out[k1] = {}
                        for k2, vals in dic.items():
                            if isinstance(vals, np.ndarray):
                                out[k1][k2] = [self.fix(x) for x in vals]
                            else:
                                out[k1][k2] = self.fix(vals)
                    pprint.pprint(out, f)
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
        # Store all of the outputs in a temporary folder
        cls.out_location = tempfile.mkdtemp()
        cls.fig = os.path.join(cls.out_location, "figure.png")
        cls.tab = os.path.join(cls.out_location, "table.csv")

        # Make the database
        cls.database = build_database(os.path.join(cls.out_location, "db"))

        # Add the GMPE list and IMTs
        cls.imts = ["PGA", "SA(1.0)"]

        # Compute residuals here (normalised and in ln units) to avoid repeating
        # in each test, so the tests must not modify these
        cls.residuals = res.Residuals(GSIMS, cls.imts)
        cls.residuals.compute_residuals(cls.database, component="Geometric")
        cls.residuals_ln = res.Residuals(GSIMS, cls.imts)
        cls.residuals_ln.compute_residuals(
            cls.database, component="Geometric", normalise=False)

        # Add other params to class
        cls.toml = os.path.join(BASE, 'residuals_test.toml')
        cls.xml = os.path.join(BASE, 'residuals_test.xml')

        # Sites with at least 3 records each
        cls.sites = sorted(cls.database.rank_sites_by_record_count(3))

    def test_residual_values(self):
        """
        Check correctness of values for computed residuals, including once
        they have been pickled.
        """
        out_loc = os.path.join(self.out_location, "residuals.pkl")
        self.residuals.pickle_residuals(out_loc)
        with open(out_loc, 'rb') as f:
            residuals = pickle.load(f)
        self.assertIsInstance(residuals, res.Residuals)
        for resid in (self.residuals, residuals):
            compare_residuals([resid.residuals], [EXP])

    def test_unnormalised_residual_values(self):
        """
        All residual components use natural-log units when requested.
        """
        for ctx in self.residuals_ln.contexts:
            for gmpe in GSIMS:
                for imt in self.imts:
                    values = ctx["Residual"][gmpe][imt]
                    expected = ctx["Expected"][gmpe][imt]
                    observed = ctx["Observations"][imt][ctx["Retained"][imt]]
                    assert_allclose(values["Total"],
                                    np.log(observed) - expected["Mean"])
                    assert_allclose(values["Total"],
                                    values["Inter event"] + values["Intra event"],
                                    atol=1e-12)

    def test_residuals_from_toml_and_xml(self):
        """
        Check the GMPEs and IMTs specified within a toml file, or the GMPEs
        specified within an OQ GMC XML, are those used for the residuals.
        """
        ask14 = '[AbrahamsonEtAl2014]\nregion = "JPN"'
        for residuals, imts, num_gmpes in [
            (res.Residuals.from_toml(self.toml), ["PGA", "SA(0.2)", "SA(0.5)"], 5),
            (res.Residuals.from_xml(self.xml, self.imts), self.imts, 4)
        ]:
            self.assertEqual(list(residuals.imts), imts)
            self.assertEqual(len(residuals.gmpe_list), num_gmpes)
            residuals.compute_residuals(self.database, component="Geometric")
            for imt in imts:
                num_obs = sum(
                    len(ctx["Retained"][imt]) for ctx in residuals.contexts)
                for gmpe in residuals.gmpe_list:
                    total = residuals.residuals[gmpe][imt]["Total"]
                    self.assertEqual(len(total), num_obs)
                    self.assertTrue(np.isfinite(total).all())

            # Check the argument of the GMPE is used (also if given as a string)
            key, = [gmpe for gmpe in residuals.gmpe_list if "AbrahamsonEtAl2014" in gmpe]
            for gmpe in (valid.gsim(ask14), ask14):
                expected = res.Residuals([gmpe], imts)
                expected.compute_residuals(self.database, component="Geometric")
                exp_key, = expected.gmpe_list
                for imt in imts:
                    assert_allclose(residuals.residuals[key][imt]["Total"],
                                    expected.residuals[exp_key][imt]["Total"])

        # Check an error is raised for a ModifiableGMPE
        mgmpe = "[ModifiableGMPE]\ngmpe.BooreEtAl2014.sigma_mu_epsilon = 0.5"
        pth = os.path.join(self.out_location, "mgmpe.toml")
        with open(pth, "w") as f:
            f.write('[models.1-ModifiableGMPE]\ngmpe = "BooreEtAl2014"\n'
                    '[imts]\nimt_list = ["PGA"]')
        for func, args in [(res.Residuals.from_toml, [pth]),
                           (res.Residuals, [[mgmpe], ["PGA"]]),
                           (res.Residuals, [[valid.gsim(mgmpe)], ["PGA"]]),
                           (res.SingleStationAnalysis, [["A"], [mgmpe], ["PGA"]])]:
            with self.assertRaisesRegex(ValueError, "ModifiableGMPE is not supported"):
                func(*args)

    def test_llh_ln_units(self):
        """
        Check the LLH does not depend on if the residuals are normalised.
        """
        self.residuals_ln.get_llh_values()
        self.residuals.get_llh_values()
        for gmpe in GSIMS:
            for key, exp in self.residuals.llh[gmpe].items():
                assert_allclose(self.residuals_ln.llh[gmpe][key], exp)

    def test_llh_large_residual(self):
        """
        Check the LLH is finite if a residual is very large.
        """
        residuals = res.Residuals(GSIMS[:1], ["PGA"])
        residuals.compute_residuals(self.database)
        total = residuals.residuals[GSIMS[0]]["PGA"]["Total"]
        total[0] = 50.
        residuals.get_llh_values()
        exp = np.mean(total ** 2 / 2 + np.log(2 * np.pi) / 2) / np.log(2)
        for key in ("PGA", "all"):
            assert_allclose(residuals.llh[GSIMS[0]][key], exp)

    def test_observation_of_zero(self):
        """
        Check an observed value of zero is treated as a missing value.
        """
        get_observations = self.database.get_observations
        stats = []
        for value in (0., np.nan):
            def modify(*args, **kwargs):
                values = get_observations(*args, **kwargs)
                values["PGA"][0] = value
                return values
            residuals = res.Residuals(GSIMS, ["PGA"])
            with mock.patch.object(self.database, "get_observations", modify):
                residuals.compute_residuals(self.database)
            rspl.ResidualPlot(residuals, GSIMS[0], "PGA", self.fig)
            stats.append(residuals.get_residual_statistics_for(GSIMS[0], "PGA"))
        for res_type, exp in stats[1].items():
            self.assertTrue(np.isfinite(exp["Mean"]))
            self.assertEqual(stats[0][res_type], exp)

        # An error is raised if all of the values are zero
        residuals = res.Residuals(GSIMS, ["PGA"])
        with mock.patch.object(
                self.database, "get_observations",
                lambda imts, records, component: {"PGA": np.zeros(len(records))}):
            with self.assertRaisesRegex(ValueError, "levels for PGA are empty, zero"):
                residuals.compute_residuals(self.database)

    def test_gmms_without_coeffs_table(self):
        """
        Check the GMMs without a table of coefficients can be used, with a
        warning that the periods are not checked.
        """
        for gmpe in ("ChiouYoungs2014NSHMPMean",
                     "CanadaSHM6_InSlab_ZhaoEtAl2006SSlabCascadia55",
                     "NGAEastAUS23_vs3000"):
            with self.assertWarnsRegex(UserWarning, "period range"):
                residuals = res.Residuals([gmpe], self.imts)
            residuals.compute_residuals(self.database)
            for imt in self.imts:
                total = residuals.residuals[gmpe][imt]["Total"]
                self.assertTrue(np.isfinite(total).all())

        # The periods are still checked if there is a table
        for gmpe, imt in (("ChiouYoungs2014", "SA(20.0)"), ("KothaEtAl2020", "SA(10.0)")):
            with self.assertRaisesRegex(ValueError, "outside period range"):
                res.Residuals([gmpe], ["SA(1.0)", imt])

    def test_edr_values(self):
        """
        Check the EDR metrics (Kale and Akkar, 2013) per IMT, and that those of
        all of the IMTs pooled together are the same if there is only one IMT.
        """
        residuals = res.Residuals(GSIMS, ["PGA"])
        residuals.compute_residuals(self.database)
        residuals.get_edr_values()
        residuals.get_edr_wrt_imt()
        for gmpe in GSIMS:
            for key, value in residuals.edr_values[gmpe].items():
                assert_allclose(residuals.edr_values_wrt_imt[gmpe][key]["PGA"], value)

        # MDE of a record is the mean of a folded normal distribution
        obs, exp = np.array([0., 1., 2., 3.]), np.array([0.5, 1., 2.5, 2.])
        std = np.array([0.5, 0.8, 0.6, 0.7])
        ratio = (obs - exp) / std
        mde = std * (2 * norm.pdf(ratio) + ratio * (2 * norm.cdf(ratio) - 1))
        mde_norm, sqrt_kappa, edr = residuals._compute_edr(obs, exp, std, multiplier=6.)
        assert_allclose(mde_norm, np.sqrt(np.mean(mde ** 2)), rtol=1e-4)

        # Sums of squares are 1.5 about obs and 0.7 about the fit (0.6 + 0.6 * obs)
        assert_allclose(sqrt_kappa ** 2, np.sqrt(1.5 / 0.7)) # Ratio of distances
        assert_allclose(edr, mde_norm * sqrt_kappa)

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
            line = get_axes(plot, residuals, self.fig)[0].lines[0]
            assert_allclose(line.get_xdata(), [0.0, 1.0])
            assert_allclose(line.get_ydata(), [metric["PGA"], metric["SA(1.0)"]])
        rspl.plot_residual_means_and_stds_with_period(residuals, self.fig)
        self.assertEqual(list(residuals.imts), imts)

        # At least two IMTs with a period are required
        residuals = res.Residuals(GSIMS, ["PGV", "PGA"])
        residuals.compute_residuals(self.database)
        with self.assertRaises(ValueError):
            rspl.plot_residual_means_and_stds_with_period(residuals, self.fig)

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
        for gmpe in GSIMS:
            for imt in self.imts:
                for res_type, exp in self.residuals_ln.residuals[gmpe][imt].items():
                    assert_allclose(residuals.residuals[gmpe][imt][res_type], exp)

    def test_export_values(self):
        """
        Check the predicted ground motions, sigmas and station elevations
        within the exported residuals.
        """
        self.residuals.export_residuals(self.tab)
        with open(self.tab, encoding="utf-8") as f:
            event = f.read().split("\n\n")[0].split("\n")[1:]
        table = pd.read_csv(io.StringIO("\n".join(event)), sep=r"\s+")
        ctx = self.residuals.contexts[0]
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

    def test_export_encoding(self):
        """
        Check the exported files keep the characters of the event and site IDs.
        """
        database = copy.deepcopy(self.database)
        event, site = "Mu\u015f_2003", "TK_I\u011fd\u0131r"
        old_site = self.sites[0]
        old_event = next(rec.event.id for rec in database if rec.site.id == old_site)
        for rec in database:
            rec.event.id = event if rec.event.id == old_event else rec.event.id
            rec.site.id = site if rec.site.id == old_site else rec.site.id
        residuals = res.Residuals(GSIMS[:1], ["PGA"])
        residuals.compute_residuals(database)
        ssa = res.SingleStationAnalysis([site], GSIMS[:1], ["PGA"])
        ssa.get_site_residuals(database)
        for export, names in [(residuals.export_residuals, [event, site]),
                              (ssa.station_residual_statistics, [site])]:
            export(self.tab)
            with open(self.tab, encoding="utf-8") as f:
                text = f.read()
            for name in names:
                self.assertIn(name, text)

    def test_repeated_imts(self):
        """
        Check an IMT which is given more than once is only used once.
        """
        gmpe, repeated = GSIMS[0], ["PGA", "SA(1.0)", "PGA"]
        residuals = res.Residuals([gmpe], repeated)
        residuals.compute_residuals(self.database)
        self.assertEqual(residuals.imts, ["PGA", "SA(1.0)"])
        for imt in residuals.imts:
            for res_type, exp in self.residuals.residuals[gmpe][imt].items():
                assert_allclose(residuals.residuals[gmpe][imt][res_type], exp)
        ssa = res.SingleStationAnalysis(self.sites, [gmpe], repeated)
        ssa.get_site_residuals(self.database)
        self.assertEqual(ssa.imts, residuals.imts)
        self.check_site_residuals(ssa, residuals)

    def test_cav_and_arias_units(self):
        """
        Check the observed CAV (cm/s in the flatfile) and Arias intensity (cm/s
        in the ESM flatfiles) are converted to the units of the GMMs.
        """
        residuals = res.Residuals(["CampbellBozorgnia2019"], ["CAV", "IA"])
        residuals.compute_residuals(self.database, component="rotD50")
        flatfile = pd.read_csv(ESM_FLATFILE)
        for imt, col, factor in [("CAV", "rotd50_cav", 1 / 980.665),
                                 ("IA", "rotd50_ai", 0.01)]:
            obs = np.concatenate(
                [ctx["Observations"][imt] for ctx in residuals.contexts])
            assert_allclose(np.sort(obs), np.sort(flatfile[col] * factor), rtol=1e-5)

    def test_units_of_outputs(self):
        """
        Check the plots, the means and stddevs table and the exported residuals
        state if the residuals are normalised (labelled as Z) or in ln units.
        """
        gmpe, imt = GSIMS[0], "PGA"
        for residuals, units, label in (
                (self.residuals, "normalised", "Z (PGA)"),
                (self.residuals_ln, "ln units", "Residual (PGA, ln units)")):

            # Means and stddevs (line of one only for the total of normalised)
            axs = get_axes(
                rspl.plot_residual_means_and_stds_with_period, residuals, self.fig)
            self.assertEqual(axs[0].get_title(), f"Mean of GMPE Residuals ({units})")
            self.assertEqual(axs[1].get_title(), f"Std Dev of GMPE Residuals ({units})")
            self.assertEqual(len(axs[1].lines), int(residuals.normalise))

            # Histograms (expected distribution only for normalised)
            for ax in get_axes(rspl.ResidualPlot, residuals, gmpe, imt, self.fig):
                self.assertEqual(ax.get_xlabel(), label)
                self.assertEqual(len(ax.lines), 1 + int(residuals.normalise))

            # Trends
            for plot in (rspl.ResidualWithDistance, rspl.ResidualWithMagnitude,
                         rspl.ResidualWithDepth, rspl.ResidualWithVs30):
                for ax in get_axes(plot, residuals, gmpe, imt, self.fig):
                    self.assertEqual(ax.get_ylabel(), label)

            # Table
            rspl.residual_means_and_stds_table(residuals, self.tab)
            table = pd.read_csv(self.tab, header=[0, 1], index_col=0)
            self.assertEqual(table.columns.names[0], f"Residuals ({units})")
            for col in table:
                stats = residuals.get_residual_statistics_for(*col)
                assert_allclose(table.loc["Total Mean", col], stats["Total"]["Mean"])
            self.assertEqual(len(table.columns), len(GSIMS) * len(self.imts))

            # Exported residuals
            residuals.export_residuals(self.tab)
            with open(self.tab) as f:
                headers = [line for line in f if line.startswith("Event:")]
            self.assertTrue(headers)
            for header in headers:
                self.assertTrue(header.endswith(f"Residuals: {units}\n"))

    def test_stds_plot_limits(self):
        """
        Check the stddevs axis does not include negative values.
        """
        residuals = copy.copy(self.residuals)
        residuals.residuals = copy.deepcopy(self.residuals.residuals)
        for values in residuals.residuals[GSIMS[0]]["PGA"].values():
            values *= 5
        axs = get_axes(
            rspl.plot_residual_means_and_stds_with_period, residuals, self.fig)
        for ax in axs[1::2]:
            self.assertEqual(ax.get_ylim()[0], 0)

    def test_expected_stds(self):
        """
        Check the expected stddevs of the normalised residuals match those
        of residuals simulated from each GMPE for the events and records in
        the database.
        """
        rng = np.random.default_rng(42)
        for gmpe in GSIMS:
            for imt in self.imts:
                inter, intra = [], []
                for ctx in self.residuals.contexts:
                    exp = ctx["Expected"][gmpe][imt]
                    mean, nvals = exp["Mean"], len(exp["Mean"])
                    if nvals == 0:
                        continue
                    tau, phi = np.mean(exp["Inter event"]), np.mean(exp["Intra event"])
                    for _ in range(200):
                        obs = mean + tau * rng.normal() + phi * rng.normal(size=nvals)
                        vals = self.residuals._get_random_effects_residuals(
                            obs, mean, tau, phi)
                        inter.append(vals[0][0])
                        intra.extend(vals[1])
                stds = self.residuals.get_expected_stds(gmpe, imt)
                self.assertEqual(stds["Total"], 1)
                assert_allclose(stds["Inter event"], np.std(inter), atol=0.02)
                assert_allclose(stds["Intra event"], np.std(intra), atol=0.02)

    def test_expected_stds_record_counts(self):
        """
        Check the expected stddevs for hand-computed cases, including an
        event without observations (which must be ignored).
        """
        gmpe, imt = GSIMS[0], "PGA"
        residuals = res.Residuals([gmpe], [imt])
        for counts, inter, intra in (([1, 0], 0.5547, 0.8321),
                                     ([10], 0.9035, 0.9583),
                                     ([1, 10], 0.7497, 0.9475)):
            residuals.contexts = [
                {"Expected": {gmpe: {imt: {"Mean": np.zeros(n),
                                           "Inter event": np.full(n, 0.4),
                                           "Intra event": np.full(n, 0.6)}}}}
                for n in counts]
            stds = residuals.get_expected_stds(gmpe, imt)
            assert_allclose([stds["Inter event"], stds["Intra event"]],
                            [inter, intra], atol=1e-4)

    def test_expected_stds_plots(self):
        """
        Check the expected stddevs are plotted correctly, including if a
        GMPE only provides the total sigma.
        """
        total_only = "AmbraseysEtAl1996"
        residuals = res.Residuals(GSIMS + [total_only], self.imts)
        residuals.compute_residuals(self.database)
        self.assertEqual(residuals.get_expected_stds(total_only, "PGA"), {"Total": 1})

        # Means and stddevs plot has one line per GMPE with inter and intra
        axs = get_axes(
            rspl.plot_residual_means_and_stds_with_period, residuals, self.fig)
        for ax, res_type in ((axs[3], "Inter event"), (axs[5], "Intra event")):
            self.assertEqual(len(ax.lines), len(GSIMS))
            for line, gmpe in zip(ax.lines, GSIMS):
                exp = [residuals.get_expected_stds(gmpe, imt)[res_type]
                       for imt in self.imts]
                assert_allclose(line.get_ydata(), exp)
                self.assertLess(ax.get_ylim()[0], min(exp))

        # Histograms have a normal distribution with the expected stddev
        for gmpe in (GSIMS[0], total_only):
            axs = get_axes(rspl.ResidualPlot, residuals, gmpe, "PGA", self.fig)
            stds = residuals.get_expected_stds(gmpe, "PGA")
            self.assertEqual(len(axs), len(stds))
            for ax, res_type in zip(axs, residuals.types[gmpe]["PGA"]):
                x, y = ax.lines[1].get_data()
                assert_allclose(y, norm.pdf(x, 0, stds[res_type]))

    def test_histogram_bars(self):
        """
        Check each histogram bar is centred on the bin of the residuals
        which it represents, and that no bars are cut off.
        """
        gmpe, imt, width = GSIMS[0], "PGA", 0.5
        axs = get_axes(
            rspl.ResidualPlot, self.residuals, gmpe, imt, self.fig, bin_width=width)
        for ax, res_type in zip(axs, self.residuals.types[gmpe][imt]):
            values = self.residuals.residuals[gmpe][imt][res_type]
            values = values[np.isfinite(values)]
            for bar in ax.patches:
                mid = bar.get_x() + bar.get_width() / 2
                in_bin = (values >= mid - width / 2) & (values < mid + width / 2)
                assert_allclose(bar.get_height(), in_bin.mean() / width, atol=1e-12)
            self.assertLessEqual(ax.get_xlim()[0], values.min())
            self.assertGreaterEqual(ax.get_xlim()[1], values.max())

    def test_ranking_metric_tables_and_xml(self):
        """
        Check the tables of each ranking metric and of the weights based on
        these, and the GMC XML which uses the weights averaged over the IMTs
        (i.e. without the weights from all of the IMTs pooled together).
        """
        # First compute the metrics
        resid, gmpe = self.residuals, GSIMS[0]
        resid.get_llh_values()
        resid.get_edr_wrt_imt()
        resid.get_sto_wrt_imt()

        out_xml = os.path.join(self.out_location, "gmc.xml")
        for metric, table_func, weights_func, values in [
            ("LLH", rspl.llh_table, rspl.llh_weights, resid.llh[gmpe]),
            ("EDR", rspl.edr_table, rspl.edr_weights,
             resid.edr_values_wrt_imt[gmpe]["EDR"]),
            ("STO", rspl.sto_table, rspl.sto_weights, resid.stoch_areas_wrt_imt[gmpe])
        ]:
            # Table of values
            table_func(resid, self.tab)
            table = pd.read_csv(self.tab, index_col=0)[
                [f"{metric} {gsim}" for gsim in GSIMS]].loc[self.imts]
            assert_allclose(table.iloc[:, 0], [values[imt] for imt in self.imts])

            # Table of weights (a lower value of each metric is a better fit)
            weights_func(resid, self.tab)
            weights = pd.read_csv(self.tab, index_col=0)
            exp = 2. ** -table if metric == "LLH" else 1 / table
            assert_allclose(weights.loc[self.imts], exp.div(exp.sum(axis=1), axis=0))
            average = weights.loc["Avg over imts"]
            assert_allclose(average, weights.loc[self.imts].mean())

            # Write GMC XML using the score-based weights
            resid.export_gmc_xml(metric, out_xml)
            assert_allclose([branch.weight["weight"] for branch in
                             GsimLogicTree(out_xml).branches], average)

        resid.export_gmc_xml("equal", out_xml)
        assert_allclose([branch.weight["weight"] for branch in
                         GsimLogicTree(out_xml).branches], 1 / len(GSIMS))

    def test_single_station_values(self):
        """
        Check correctness of values for the single station residual analysis.
        """
        # Create SingleStationAnalysis object
        ssa1 = res.SingleStationAnalysis(self.sites, GSIMS, self.imts)

        # Compute total, inter-event and intra-event residuals for each site
        # (repeated to check the residuals are replaced and not added to)
        ssa1.get_site_residuals(self.database)
        ssa1.get_site_residuals(self.database)
        self.assertEqual(len(ssa1.site_residuals), len(self.sites))

        # Get station residual statistics per GMPE and per imt
        ssa1.station_residual_statistics()

        # Check exp vs obs delta_s2ss, delta_woes, phi_ss,s per station
        compare_residuals(
            [stat.site_analysis for stat in ssa1.site_residuals], EXP_STATIONS)

    def check_site_residuals(self, ssa, residuals):
        """
        Check the residuals of each site are those of the same records in the
        regular analysis (i.e. the inter-event residuals are computed from the
        records of all of the stations).
        """
        expected = get_record_residuals(residuals)
        for site_id, site in zip(self.sites, ssa.site_residuals):
            values = get_record_residuals(site)
            exp = {key: val for key, val in expected.items() if key[1] == site_id}
            self.assertTrue(exp)
            self.assertEqual(set(values), set(exp))
            assert_allclose([values[key] for key in exp], list(exp.values()))

    def test_single_station_event_terms(self):
        """
        Check the residuals of each site match those of the regular analysis,
        including if the second nodal plane is used.
        """
        ssa = res.SingleStationAnalysis(self.sites, GSIMS, self.imts)
        ssa.get_site_residuals(self.database)
        self.check_site_residuals(ssa, self.residuals)

        # The rupture distances are not in the flatfile so depend on the plane
        database = copy.deepcopy(self.database)
        for rec in database.records:
            rec.event.mechanism.nodal_planes.nodal_plane_2 = {
                "strike": 45., "dip": 40., "rake": 90.}
        residuals = res.Residuals(GSIMS, self.imts)
        residuals.compute_residuals(database, nodal_plane_index=2)
        ssa.get_site_residuals(database, nodal_plane_index=2)
        self.check_site_residuals(ssa, residuals)
        self.assertFalse(np.allclose(*[
            obj.residuals[GSIMS[0]]["PGA"]["Total"] for obj in (residuals, self.residuals)]))

    def test_single_station_units(self):
        """
        Check the single station residuals can be computed in ln units, and
        that the plots use the computed residuals and state their units. The
        site-specific components must always be in ln units.
        """
        gmpe, imt, ssa = GSIMS[0], "PGA", {}
        for normalise, ylabel in ((True, "Z (PGA)"),
                                  (False, "Residual (PGA, ln units)")):
            ssa[normalise] = res.SingleStationAnalysis(self.sites, GSIMS, self.imts)
            ssa[normalise].get_site_residuals(self.database, normalise=normalise)
            ssa[normalise].station_residual_statistics(self.tab)
            with open(self.tab) as f:
                self.assertEqual(f.readline(), "Residuals: ln units\n")

            # Total, inter-event and intra-event residuals per site
            axs = get_axes(rspl.ResidualWithSite, ssa[normalise], gmpe, imt, self.fig)
            for ax, res_type in zip(axs, ssa[normalise].types[gmpe][imt]):
                self.assertEqual(ax.get_ylabel(), ylabel)
                exp = np.concatenate([
                    site.residuals[gmpe][imt][res_type]
                    for site in ssa[normalise].site_residuals])
                assert_allclose(ax.collections[0].get_offsets()[:, 1],
                                exp[np.isfinite(exp)])

            # Components of the intra-event residuals per site
            axs = get_axes(
                rspl.IntraEventResidualWithSite, ssa[normalise], gmpe, imt, self.fig)
            for ax in axs:
                self.assertTrue(ax.get_ylabel().endswith("(PGA, ln units)"))
            assert_allclose(axs[0].lines[0].get_ydata(), np.concatenate([
                site.site_analysis[gmpe][imt]["deltaW_es"]
                for site in ssa[normalise].site_residuals]))

        # Normalised residuals are the ln unit residuals divided by sigma
        for norm_site, ln_site in zip(ssa[True].site_residuals, ssa[False].site_residuals):
            for res_type, sigma in (("Total", "Expected total"),
                                    ("Intra event", "Expected intra")):
                assert_allclose(
                    norm_site.site_analysis[gmpe][imt][res_type],
                    ln_site.site_analysis[gmpe][imt][res_type] /
                    ln_site.site_analysis[gmpe][imt][sigma])

        # Compute site terms from ln units using Rodriguez-Marek et al. (2011)
        deltaW_es = [site.residuals[gmpe][imt]["Intra event"]
                     for site in ssa[False].site_residuals]
        deltaS2S_s = [np.mean(vals) for vals in deltaW_es] # Eq 8
        sq_sums = [np.sum((vals - term) ** 2)
                   for vals, term in zip(deltaW_es, deltaS2S_s)]
        num = [len(vals) for vals in deltaW_es]
        for normalise in (True, False):
            for idx, site in enumerate(ssa[normalise].site_residuals):
                values = site.site_analysis[gmpe][imt]
                assert_allclose(values["deltaW_es"], deltaW_es[idx])
                assert_allclose(values["deltaS2S_s"], deltaS2S_s[idx])
                assert_allclose(values["phi_ss,s"],
                                np.sqrt(sq_sums[idx] / (num[idx] - 1))) # Eq 11
            assert_allclose(ssa[normalise].phi_ss[gmpe][imt],
                            np.sqrt(sum(sq_sums) / (sum(num) - 1))) # Eq 10
            assert_allclose(ssa[normalise].mean_deltaS2S[gmpe][imt],
                            np.mean(deltaS2S_s))
            assert_allclose(ssa[normalise].phi_S2S[gmpe][imt],
                            np.std(deltaS2S_s, ddof=1))

    def test_single_station_missing_values(self):
        """
        Check a station without values for an IMT does not affect the statistics
        of the other stations, and that the results can be exported for a GMM
        which has arguments.
        """
        gmm, imt = '[AbrahamsonEtAl2014]\nregion = "JPN"', "PGA"
        ssa = res.SingleStationAnalysis(self.sites, [valid.gsim(gmm)], [imt])
        gmpe = list(ssa.gmpe_list)[0]
        ssa.get_site_residuals(self.database)
        for store in (ssa.site_residuals[0].residuals, ssa.site_residuals[0].modelled):
            for key in store[gmpe][imt]:
                store[gmpe][imt][key] = np.array([])
        ssa.station_residual_statistics(self.tab)
        site_terms = [np.mean(site.residuals[gmpe][imt]["Intra event"] *
                              site.modelled[gmpe][imt]["Intra event"])
                      for site in ssa.site_residuals[1:]]
        assert_allclose(ssa.mean_deltaS2S[gmpe][imt], np.mean(site_terms))
        assert_allclose(ssa.phi_S2S[gmpe][imt], np.std(site_terms, ddof=1))
        for plot in (rspl.ResidualWithSite, rspl.IntraEventResidualWithSite):
            plot(ssa, gmpe, imt, self.fig)

        # An error is raised if none of the stations have values
        for plot in (rspl.ResidualWithSite, rspl.IntraEventResidualWithSite):
            with mock.patch.object(ssa, "site_residuals", ssa.site_residuals[:1]):
                with self.assertRaisesRegex(ValueError, "observed values for PGA"):
                    plot(ssa, gmpe, imt, self.fig)

    def test_single_station_errors(self):
        """
        Check an error is raised if a station has two records of an event, or
        if it is not within the database.
        """
        site = self.sites[0]
        record = next(rec for rec in self.database if rec.site.id == site)
        database = copy.copy(self.database)
        database.records = self.database.records + [record]
        ssa = res.SingleStationAnalysis([site], GSIMS[:1], ["PGA"])
        with self.assertRaisesRegex(ValueError, f"{record.event.id} at {site}"):
            ssa.get_site_residuals(database)
        ssa = res.SingleStationAnalysis([site, "XX_ABC"], GSIMS[:1], ["PGA"])
        with self.assertRaisesRegex(ValueError, "not within the database: XX_ABC"):
            ssa.get_site_residuals(self.database)

    def test_single_station_missing_parameter(self):
        """
        Check a parameter which is missing for a station that is not selected only
        raises an error if the station recorded an event of the selected one.
        """
        site, gmpe = self.sites[0], "KothaEtAl2020Slope"
        events = {rec.event.id for rec in self.database if rec.site.id == site}
        sharing = {rec.site.id for rec in self.database if rec.event.id in events}
        shared = min(sharing - {site})
        other = min({rec.site.id for rec in self.database} - sharing)
        ssa = res.SingleStationAnalysis([site], [gmpe], ["PGA"])

        def compute(missing):
            database = copy.deepcopy(self.database)
            for rec in database:
                rec.site.slope = None if rec.site.id == missing else 5.0
            ssa.get_site_residuals(database)
            return ssa.site_residuals[0].residuals[gmpe]["PGA"]

        # The event terms require all of the records of the events
        with self.assertRaisesRegex(ValueError, (
                rf"including those of the other stations: .* at .*{shared}.* "
                r"\(missing parameters: slope")):
            compute(missing=shared)

        # The residuals do not depend on the events which are not recorded
        expected = compute(missing=None)
        for res_type, vals in compute(missing=other).items():
            self.assertEqual(len(vals), len(events))
            assert_allclose(vals, expected[res_type])

    def test_single_station_without_values(self):
        """
        Check a station with no usable values of an IMT gives a warning and nans for
        this IMT, and does not change the results of the other IMTs.
        """
        site, gmpe = self.sites[0], GSIMS[0]
        events = {rec.event.id for rec in self.database if rec.site.id == site}
        database = copy.deepcopy(self.database)
        for rec in database:
            rec.average_lup = 0.5 if rec.event.id in events else 5.0
        ssa = res.SingleStationAnalysis([site], [gmpe], self.imts)
        ssa.get_site_residuals(self.database)
        ssa.station_residual_statistics()
        expected = ssa.phi_ss[gmpe]["PGA"]
        with self.assertWarnsRegex(UserWarning, r"usable observed values of SA\(1.0\)$"):
            ssa.get_site_residuals(database)
        ssa.station_residual_statistics()
        assert_allclose(ssa.phi_ss[gmpe]["PGA"], expected)
        for values in (ssa.phi_ss, ssa.phi_S2S, ssa.mean_deltaS2S):
            self.assertTrue(np.isnan(values[gmpe]["SA(1.0)"]))

    def test_usable_periods(self):
        """
        Check the SA values beyond the longest usable period of their record are
        left out by default, and are kept if requested.
        """
        # Limit below, at (with rounding), above and not available for SA(1.0)
        database = copy.copy(self.database)
        database.records = [copy.copy(rec) for rec in self.database.records]
        for idx, rec in enumerate(database.records):
            rec.average_lup = [0.5, 0.9995, 5.0, None][idx % 4]
        gmpe, imts = GSIMS[0], ["PGA", "SA(1.0)"]
        every = res.Residuals([gmpe], imts)
        every.compute_residuals(database, usable_periods_only=False)
        resid = res.Residuals([gmpe], imts)
        with self.assertWarnsRegex(UserWarning, r"left out for: SA\(1.0\) \(\d+\)"):
            resid.compute_residuals(database)
        for ctx, ctx_all in zip(resid.contexts, every.contexts):
            keep = ctx_all["Retained"]["SA(1.0)"]
            assert_allclose(ctx["Retained"]["SA(1.0)"],
                            keep[ctx["Longest Period"][keep] != 0.5])
            assert_allclose(ctx["Retained"]["PGA"], ctx_all["Retained"]["PGA"])
        num = {len(obj.residuals[gmpe]["SA(1.0)"]["Total"]) for obj in (resid, every)}
        self.assertEqual(len(num), 2)

        # Check the single station analysis uses the same values and event terms
        ssa = res.SingleStationAnalysis(self.sites, [gmpe], imts)
        for usable, obj in ((True, resid), (False, every)):
            ssa.get_site_residuals(database, usable_periods_only=usable)
            self.check_site_residuals(ssa, obj)

        # The residuals of the vertical component use its own limit
        for horizontal, vertical, component in [(0.5, 5.0, "W"), (5.0, 0.5, "Geometric")]:
            for rec in database.records:
                rec.average_lup, rec.vertical_lup = horizontal, vertical
            resid.compute_residuals(database, component=component)
            every.compute_residuals(
                database, component=component, usable_periods_only=False)
            assert_allclose(resid.residuals[gmpe]["SA(1.0)"]["Total"],
                            every.residuals[gmpe]["SA(1.0)"]["Total"])
        with self.assertRaisesRegex(ValueError, "beyond the usable periods"):
            resid.compute_residuals(database, component="W")

        # An error is raised if none of the values can be used
        for rec in database.records:
            rec.average_lup = 0.5
        with self.assertRaisesRegex(ValueError, "beyond the usable periods"):
            resid.compute_residuals(database)

    def test_single_station_from_toml(self):
        """
        Check the single station analysis uses the GMPEs and IMTs specified
        within a toml file.
        """
        ssa = res.SingleStationAnalysis.from_toml(self.sites, self.toml)
        expected = res.Residuals.from_toml(self.toml)
        self.assertEqual(list(ssa.gmpe_list), list(expected.gmpe_list))
        self.assertEqual(list(ssa.imts), list(expected.imts))
        ssa.get_site_residuals(self.database)
        for site in ssa.site_residuals:
            for gmpe in ssa.gmpe_list:
                for imt in ssa.imts:
                    total = site.residuals[gmpe][imt]["Total"]
                    self.assertGreaterEqual(len(total), 3)
                    self.assertTrue(np.isfinite(total).all())

    @classmethod
    def tearDownClass(cls):
        """
        Deletes the database and the other outputs.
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
                 ([1, -1, 0], [0, -2, 2], 2 / 3),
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
