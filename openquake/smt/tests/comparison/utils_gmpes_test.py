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
Tests for the computation of the attenuation curves and the construction of
the ruptures and GMMs within the SMT's Comparison module.
"""
import unittest
import numpy as np

from scipy.spatial.distance import pdist

from openquake.hazardlib import valid
from openquake.hazardlib.contexts import ContextMaker
from openquake.hazardlib.geo import Point
from openquake.hazardlib.geo.surface import MultiSurface
from openquake.hazardlib.gsim.mgmpe import modifiable_gmpe
from openquake.hazardlib.imt import from_string
from openquake.smt.comparison.sammons import sammon
from openquake.smt.comparison.utils_gmpes import (_get_first_point,
                                                  att_curves,
                                                  construct_gsim_dict,
                                                  get_imtl_unit,
                                                  get_rup,
                                                  get_sites_from_rupture,
                                                  gmpe_check)


SITE = {'vs30': 800, 'z1pt0': 30.0, 'z2pt5': 0.57, 'z1pt4': 100.0,
        'backarc': False, 'vs30measured': False, 'region': 0}

# This and the skips can be removed once the engine's devel becomes master
ENGINE_MASTER = not hasattr(modifiable_gmpe, '_build_adjustments')


def make_rup(mag=6.5, lon=0, lat=0, depth=15, strike=0, dip=45, trt='active_crustal'):
    """
    Get a reverse rupture for the given scenario.
    """
    return get_rup(mag, lon, lat, depth, None, 2, strike, dip, 90, trt)


def get_curves(gmm, imt='PGA', mag=6.5, depth=15, ztor=None, dip=45,
               trt='active_crustal', rup=None, vs30=800, maxR=100,
               dist_type='rrup'):
    """
    Get the mean, total sigma and distances for the given scenario.
    """
    mean, std, r_vals, _, _ = att_curves(
        gmm, mag, 0, 0, depth, ztor, 2, 0, dip, 90, trt, rup, vs30,
        SITE['z1pt0'], SITE['z2pt5'], SITE['z1pt4'], maxR, 1, imt, dist_type,
        1, False, 0)
    return mean[0][0], std[0][0], r_vals


def get_mgmpe(params):
    """
    Get a ModifiableGMPE from the lines of its toml.
    """
    return gmpe_check('[ModifiableGMPE] \n' + '\n'.join(params))


def get_stress(x, y):
    """
    Get the Sammon stress of the map y of the data x.
    """
    dists = pdist(x)
    return np.sum((dists - pdist(y)) ** 2 / dists) / np.sum(dists)


def get_pca_stress(x):
    """
    Get the Sammon stress of the PCA which the Sammon map of x starts from.
    """
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    return get_stress(x, u[:, :2] * s[:2])


class AttenuationCurvesTestCase(unittest.TestCase):
    """
    Tests of the attenuation curves.
    """
    def test_same_as_gmm(self):
        """
        Check the curves are those provided by the GMM, including if the GMM
        reads the distances it requires when computing the ground-motions.
        """
        for name, imt in [('WesternCan15Mid', 'PGA'),
                          ('AllenEtAl2012', 'MMI'),
                          ('LanzanoEtAl2019_RJB_OMO_RefRock', 'PGA'),
                          ('BooreEtAl2014', 'PGA')]:
            rup = make_rup()
            sites = get_sites_from_rupture(rup, hdist=100, step=1, site_props=SITE)
            ctxm = ContextMaker(rup.tectonic_region_type, [valid.gsim(name)],
                                {'imtls': {imt: []}, 'mags': ['6.50']})
            exp = ctxm.get_mean_stds(list(ctxm.get_ctxs([rup], sites)))
            gmm = valid.gsim(name)
            mean, std, _ = get_curves(gmm, imt)
            np.testing.assert_allclose(mean, exp[0][0][0])
            np.testing.assert_allclose(std, exp[1][0][0])
            self.assertEqual(
                gmm.REQUIRES_DISTANCES, valid.gsim(name).REQUIRES_DISTANCES)

    @unittest.skipIf(ENGINE_MASTER, 'Requires the devel branch of the engine')
    def test_several_imts(self):
        """
        Check the curves are the same if all of the IMTs are computed in one
        call, including if some of them are not supported by the GMM.
        """
        conditional = ['gmpe = "AbrahamsonEtAl2014"',
                       'conditional_gmpe = "{\'IA\': \'MacedoEtAl2019SInter\'}"']
        for gmm, imts, missing in [
                (valid.gsim('ChiouYoungs2014'), ['SA(1.0)', 'PGA', 'PGV'], []),
                (get_mgmpe(conditional), ['IA', 'CAV', 'PGA'], ['CAV']),
                # Each of these GMMs raises a different error
                (valid.gsim('BindiEtAl2014Rjb'), ['PGA', 'SA(4.0)', 'SA(1.0)'], ['SA(4.0)']),
                (valid.gsim('CanadaSHM6_ActiveCrust_ChiouYoungs2014'),
                 ['PGA', 'SA(0.02)', 'SA(1.0)'], ['SA(0.02)']),
                (valid.gsim('NBCC2015_AA13_stablecrust_low'), ['PGA', 'IA'], ['IA']),
                (valid.gsim('AristeidouEtAl2024'), ['PGA', 'SA(0.025)'], ['SA(0.025)'])]:
            mean, std, r_vals, tau, phi = att_curves(
                gmm, 6.5, 0, 0, 15, None, 2, 0, 45, 90, 'active_crustal', None, 800,
                SITE['z1pt0'], SITE['z2pt5'], SITE['z1pt4'], 100, 1, imts, 'rrup',
                1, False, 0)
            for vals in [mean, std, tau, phi]:
                self.assertEqual(vals.shape, (1, len(imts), len(r_vals)))
            for i, imt in enumerate(imts):
                exp_mean, exp_std, exp_r_vals = get_curves(gmm, imt)
                np.testing.assert_array_equal(mean[0][i], exp_mean)
                np.testing.assert_array_equal(std[0][i], exp_std)
                np.testing.assert_array_equal(r_vals, exp_r_vals)
                for vals in [mean, std]:
                    self.assertEqual(np.all(np.isnan(vals[0][i])), imt in missing)

    def test_invalid_argument(self):
        """
        Check the error of a GMM with an unsupported argument is raised, and that
        nans are still given for a period which it does not support.
        """
        gmm = '[YenierAtkinson2015BSSA]\nregion = "{}"'
        with self.assertRaisesRegex(ValueError, 'CA is a region not supported'):
            get_curves(valid.gsim(gmm.format('CA')), ['PGA', 'SA(1.0)'])
        for imt, missing in [('SA(1.0)', False), ('SA(20.0)', True)]:
            mean, _, _ = get_curves(valid.gsim(gmm.format('CENA')), imt)
            self.assertEqual(np.isnan(mean).all(), missing)

    def test_undefined_imt(self):
        """
        Check a warning is raised if a GMM provides values for an IMT which it
        is not defined for.
        """
        with self.assertWarnsRegex(UserWarning, r'Campbell1997.* SA\(1.0\) '):
            get_curves(valid.gsim('Campbell1997'), 'SA(1.0)')

    def test_sites(self):
        """
        Check the locations of the sites in each direction and their parameters.
        """
        rup = make_rup(lon=20, lat=40)
        top = _get_first_point(rup.surface, 'TC')
        for direction, idx in [('positive', 0), ('negative', -1)]:
            sites = get_sites_from_rupture(
                rup, direction=direction, hdist=100, step=1,
                site_props={**SITE, 'region': 3, 'backarc': True})
            self.assertEqual(len(sites), 100)

            # First site has to be exactly on the top edge (i.e. rx = 0)
            self.assertEqual(sites.lons[idx], top.longitude)
            self.assertEqual(sites.lats[idx], top.latitude)
            self.assertTrue(np.all(np.diff(sites.lons) > 0)) # Always to the east
            for par, val in [('vs30', 800), ('z2pt5', 0.57), ('region', 3), ('backarc', 1)]:
                self.assertTrue(np.all(sites.array[par] == val))

    def test_deep_and_small_ruptures(self):
        """
        Check there is a value for each site if the rupture is deep or small.
        """
        for mag, depth in [(6.5, 20), (6.5, 180), (6.5, 220), (2.0, 20)]:
            mean, _, r_vals = get_curves(
                valid.gsim('AbrahamsonGulerce2020SSlab'), mag=mag, depth=depth, trt='slab')
            self.assertEqual(len(r_vals), 100)
            self.assertTrue(np.all(np.isfinite(mean)))

    def test_hypocenter_not_in_middle(self):
        """
        Check the sites start at the epicentre if using repi or rhypo.
        """
        rup = make_rup(mag=7.0)
        rup.hypocenter = Point(0, 0.2, 12)
        gmm = valid.gsim('BooreEtAl2014')
        for dist_type, r_min in [('repi', 0), ('rhypo', 12)]:
            r_vals = get_curves(gmm, rup=rup, dist_type=dist_type)[2]
            np.testing.assert_allclose(r_vals[0], r_min, atol=1e-6)

    def test_multi_plane_rupture(self):
        """
        Check a rupture with several planes can be used with each distance.
        """
        rup, other = make_rup(), make_rup(lat=0.3, strike=20)
        rup.surface = MultiSurface([rup.surface, other.surface])
        for dist_type in ['rrup', 'rjb', 'repi', 'rhypo']:
            mean, _, r_vals = get_curves(
                valid.gsim('BooreEtAl2014'), rup=rup, dist_type=dist_type)
            self.assertTrue(np.all(np.isfinite(mean)))
            self.assertTrue(np.all(np.diff(r_vals) >= -1e-6))


class RuptureTestCase(unittest.TestCase):
    """
    Tests of the ruptures.
    """
    def test_not_above_surface(self):
        """
        Check the top of the rupture is moved to the surface only if the
        rupture would extend above it. The hypocentre is not modified.
        """
        for mag, depth, dip in [(7.5, 10, 90), (7.5, 10, 45), (8.0, 20, 90)]:
            rup = make_rup(mag, depth=depth, dip=dip)
            self.assertEqual(rup.surface.corner_depths.min(), 0)
            self.assertEqual(rup.hypocenter.depth, depth)
        depths = make_rup(6, depth=20, dip=90).surface.corner_depths
        np.testing.assert_allclose((depths.min() + depths.max()) / 2, 20, atol=1e-4)
        self.assertGreater(depths.min(), 0)

    def test_rupture_corners(self):
        """
        Check the locations of the corners of a rupture striking north and
        dipping to the east (i.e. the left is to the south).
        """
        surface = make_rup(depth=10).surface
        pnts = {loc: _get_first_point(surface, loc)
                for loc in ['TL', 'TR', 'BL', 'BR']}
        for side in ['T', 'B']:
            self.assertLess(pnts[side + 'L'].latitude, pnts[side + 'R'].latitude)
        for side in ['L', 'R']:
            self.assertLess(pnts['T' + side].longitude, pnts['B' + side].longitude)
            self.assertLess(pnts['T' + side].depth, pnts['B' + side].depth)

    def test_unknown_trt(self):
        """
        Check an error is raised if the TRT is not supported.
        """
        with self.assertRaisesRegex(ValueError, 'INTERFACE is not a supported trt'):
            make_rup(7.5, depth=20, dip=20, trt='INTERFACE')


class ModifiableGMPETestCase(unittest.TestCase):
    """
    Tests of the ModifiableGMPEs which are specified within the toml.
    """
    def test_order(self):
        """
        Check the modifications are applied in the order they are specified.
        """
        base = ['gmpe = "AbrahamsonEtAl2014"']
        cond = ['conditional_gmpe = "{\'IA\': \'MacedoEtAl2019SInter\'}"']
        site = ['site_term = "CY14SiteTerm"']
        double = ['median_scaling_scalar = 2', 'sigma_scaling_scalar = 0.5']

        for params, imt in [(base + cond, 'IA'), (base + site, 'PGA')]:
            mean, std, _ = get_curves(get_mgmpe(params), imt, vs30=200)
            mean_2, std_2, _ = get_curves(get_mgmpe(params + double), imt, vs30=200)
            np.testing.assert_allclose(mean_2, mean + np.log(2))
            np.testing.assert_allclose(std_2, std * 0.5)

        # The amplification depends on the median on rock
        first = get_curves(get_mgmpe(base + double + site), vs30=200)[0]
        last = get_curves(get_mgmpe(base + site + double), vs30=200)[0]
        self.assertTrue(np.all(first < last))

        # The conditional GMPE replaces the previous modifications
        np.testing.assert_allclose(
            get_curves(get_mgmpe(base + double + cond), 'IA')[1],
            get_curves(get_mgmpe(base + cond), 'IA')[1])

    @unittest.skipIf(ENGINE_MASTER, 'Requires the devel branch of the engine')
    def test_gmm_arguments(self):
        """
        Check the arguments of the underlying GMM are passed to it, including
        if their names are similar to those of the modifications, and that the
        GMM does not have to be the first parameter.
        """
        gmm = get_mgmpe(['usgs_basin_scaling = true', 'gmpe = "AbrahamsonEtAl2014"',
                         'region = "JPN"', 'median_scaling_scalar = 1.5',
                         'lt_weight_gmc1 = 1.0'])
        self.assertIs(gmm.gmpe.usgs_basin_scaling, True)
        self.assertEqual(gmm.gmpe.region, 'JPN')
        self.assertEqual(len(gmm.adjustments), 1)

        # Check the types of the arguments if they are within the string of the GMM
        gmm = construct_gsim_dict(
            '[AbrahamsonEtAl2014]\nflag = false\nnum = 2\nregion = "JPN"')
        args = gmm['gmpe']['AbrahamsonEtAl2014']
        self.assertIs(args['flag'], False)
        self.assertIsInstance(args['num'], int)
        self.assertEqual(args['region'], 'JPN')

    def test_unknown_site_term(self):
        """
        Check an error is raised if the site term is not supported.
        """
        with self.assertRaisesRegex(ValueError, 'CY15SiteTerm is not'):
            get_mgmpe(['gmpe = "BooreEtAl2014"', 'site_term = "CY15SiteTerm"'])


class UnitsTestCase(unittest.TestCase):
    """
    Tests of the units of the IMTs.
    """
    def test_imt_units(self):
        """
        Check the units of the IMTs, including those with arguments.
        """
        for imt, unit in [("PGA", "g"), ("SA(1.0)", "g"), ("AvgSA", "g"),
                          ("Sa_avg2(1.0)", "g"), ("PGV", "cm/s"),
                          ("SDi(1.0,1.5)", "cm"), ("FIV3(1.0)", "cm/s"),
                          ("IA", "m/s"), ("CAV", "g-sec"), ("RSD595", "s"),
                          ("DRVT(1.0)", "s"), ("FAS(1.0)", "g-sec"),
                          ("EAS(1.0)", "g-sec")]:
            self.assertEqual(get_imtl_unit(from_string(imt)), unit)


class SammonTestCase(unittest.TestCase):
    """
    Tests of the Sammon maps.
    """
    def test_sammon_stress(self):
        """
        Check the Sammon map has a lower stress than the PCA it starts from,
        and that the returned stress is that of the returned map.
        """
        rng = np.random.default_rng(0)
        for _ in range(5):
            x = rng.normal(size=(12, 6))
            y, stress = sammon(x, display=0)
            self.assertAlmostEqual(stress, get_stress(x, y))
            self.assertLess(stress, 0.7 * get_pca_stress(x))

    def test_duplicated_rows(self):
        """
        Check the map is not modified by a duplicated row.
        """
        data = np.random.RandomState(1).normal(size=(6, 40)).cumsum(axis=0)
        coo, stress = sammon(data, display=0)
        coo_dup, stress_dup = sammon(np.vstack([data, data[2]]), display=0)
        np.testing.assert_allclose(coo_dup, np.vstack([coo, coo[2]]))
        self.assertEqual(stress_dup, stress)
        coo_same, _ = sammon(np.vstack([data[0], data[0]]), display=0)
        np.testing.assert_array_equal(coo_same, np.zeros((2, 2)))
