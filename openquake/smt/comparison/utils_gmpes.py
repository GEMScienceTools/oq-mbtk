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
Module with utility functions for gmpes.
"""
import numpy as np
import pandas as pd
import ast
import re
from types import SimpleNamespace
import toml

from openquake.hazardlib import valid
from openquake.hazardlib import scalerel 
from openquake.hazardlib.geo import Point, Mesh
from openquake.hazardlib.geo.geodetic import npoints_towards
from openquake.hazardlib.geo import utils as geo_utils
from openquake.hazardlib.geo.surface import MultiSurface
from openquake.hazardlib.site import SiteCollection
from openquake.hazardlib.const import TRT
from openquake.hazardlib.imt import from_string
from openquake.hazardlib.contexts import ContextMaker
from openquake.hazardlib.calc.filters import magdepdist, MINMAG, MAXMAG
from openquake.hazardlib.gsim.mgmpe.modifiable_gmpe import ModifiableGMPE

from openquake.smt.utils import make_rup, clean_gmm_label


# Distance types the attenuation curves can be computed for
DIST_TYPES = ['repi', 'rrup', 'rjb', 'rhypo']

# ModifiableGMPE modification and option set by each key in the toml
MGMPE_OPTIONS = {
    # Fix total sigma per imt
    'fix_total_sigma': ('set_fixed_total_sigma', 'total_sigma'),
    # Partition total sigma using a specified ratio of within:between
    'with_betw_ratio': ('add_between_within_stds', 'with_betw_ratio'),
    # Set epsilon for tau and use instead of total sigma
    'set_between_epsilon': ('set_between_epsilon', 'epsilon_tau'),
    # Add IMT-constant delta to total sigma, tau or phi
    'add_delta_to_total_scalar': ('add_delta_to_total_std_scalar', 'delta'),
    'add_delta_to_tau_scalar': ('add_delta_to_tau_std_scalar', 'delta'),
    'add_delta_to_phi_scalar': ('add_delta_to_phi_std_scalar', 'delta'),
    # Add IMT-dependent delta to total sigma, tau or phi
    'add_delta_to_total_vector': ('add_delta_to_total_std_vector', 'delta'),
    'add_delta_to_tau_vector': ('add_delta_to_tau_std_vector', 'delta'),
    'add_delta_to_phi_vector': ('add_delta_to_phi_std_vector', 'delta'),
    # Set total sigma to sqrt(tau**2 + delta**2)
    'set_total_sigma_as_tau_plus_delta': ('set_total_std_as_tau_plus_delta', 'delta'),
    # Scale median by constant factor over all imts or by imt-dependent factor
    'median_scaling_scalar': ('set_scale_median_scalar', 'scaling_factor'),
    'median_scaling_vector': ('set_scale_median_vector', 'scaling_factor'),
    # Scale sigma by constant factor over all imts or by imt-dependent factor
    'sigma_scaling_scalar': ('set_scale_total_sigma_scalar', 'scaling_factor'),
    'sigma_scaling_vector': ('set_scale_total_sigma_vector', 'scaling_factor'),
    }

# ModifiableGMPE modification and its options for each sigma model, site term
# and basin term (CEUS2020SiteTerm also requires a reference vs30)
MGMPE_MODELS = {
    'al_atik_2015_sigma': (
        'sigma_model_alatik2015', {"tau_model": "global", "ergodic": False}),
    'CY14SiteTerm': ('cy14_site_term', {}),
    'BA08SiteTerm': ('ba08_site_term', {}),
    'BSSA14SiteTerm': ('bssa14_site_term', {}),
    'NRCan15SiteTerm': ('nrcan15_site_term', {'kind': 'base'}),
    'NRCan15SiteTermLinear': ('nrcan15_site_term', {'kind': 'linear'}),
    'CB14BasinTerm': ('cb14_basin_term', {}),
    'M9BasinTerm': ('m9_basin_term', {}),
    }


def _get_first_point(sfc, from_point):
    """
    Get the first point in the collection of sites from the rupture.
    """
    if isinstance(sfc, MultiSurface):
        # Use the surface closest to the middle point of the rupture
        mid = sfc.get_middle_point()
        mesh = Mesh(np.array([mid.longitude]),
                    np.array([mid.latitude]),
                    np.array([mid.depth]))
        dists = [surf.get_min_distance(mesh)[0] for surf in sfc.surfaces]
        sfc = sfc.surfaces[np.argmin(dists)]

    if from_point == 'MP':
        return sfc.get_middle_point() # Get midpoint of rup surface

    elif from_point == 'TC':  # Get the up-dip edge centre point
        return sfc.get_top_edge_centroid()

    elif from_point == 'BC':  # Get the down-dip edge centre point
        lon, lat = geo_utils.get_middle_point(sfc.corner_lons[2],
                                              sfc.corner_lats[2],
                                              sfc.corner_lons[3],
                                              sfc.corner_lats[3])
        return Point(lon, lat, sfc.corner_depths[2])
        
    elif from_point == 'TL': # Get top left point
        idx = 0
    elif from_point == 'TR': # Get top right point
        idx = 1
    elif from_point == 'BL': # Get bottom left
        idx = 2
    elif from_point == 'BR': # Get bottom right
        idx = 3
    else:
        raise ValueError('Unsupported option from first point')

    return Point(
        sfc.corner_lons[idx], sfc.corner_lats[idx], sfc.corner_depths[idx])


def get_sites_from_rupture(rup,
                           from_point='TC',
                           toward_azimuth=90,
                           direction='positive',
                           hdist=100,
                           step=5.,
                           site_props=None):
    """
    Get the sites from the rupture to create the context with.
    :param rup:
        Rupture object
    :param from_point:
        A string. Options: 'EP', 'MP', 'TC', 'BC', 'TL', 'TR', 'BR', 'BL'
        ('EP' is the epicentre and the others are points of the surface)
    :param direction:
        A string. Options: 'positive' (sites toward the azimuth) or 'negative'
        (sites in the opposite direction, ordered from the furthest one)
    :param site_props:
        A dictionary of the OQ site parameters, which are the same for each site
    :return:
        A :class:`openquake.hazardlib.site.SiteCollection` instance
    """
    if from_point == 'EP':
        from_pnt = rup.hypocenter
    else:
        from_pnt = _get_first_point(rup.surface, from_point)
    azi = rup.surface.get_strike() + toward_azimuth
    if direction == 'negative':
        azi += 180
    lons, lats, _ = npoints_towards(from_pnt.longitude,
                                    from_pnt.latitude,
                                    0, # Depth
                                    azi % 360,
                                    hdist,
                                    0, # Vertical distance
                                    hdist / step)
    if direction == 'negative':
        lons, lats = lons[::-1], lats[::-1]

    # Build from arrays because making an object per site is slow
    sites = SiteCollection.from_points(
        lons, lats, sitemodel=SimpleNamespace(**site_props), req_site_params=set(site_props))

    # Keep the exact longitudes because from_points slightly rounds them, which
    # can move the first site to the other side of the top edge (i.e. rx < 0)
    sites.array['lon'] = lons

    return sites


def get_rup(mag, lon, lat, depth, ztor, aratio, strike, dip, rake, trt):
    """
    Create an OQ rupture.
    """
    # If TRT specified assign it and an MSR
    if trt == 'active_crustal':
        rup_trt = TRT.ACTIVE_SHALLOW_CRUST
        rup_msr = scalerel.WC1994()
    elif trt == 'stable':
        rup_trt = TRT.STABLE_CONTINENTAL
        rup_msr = scalerel.WC1994()
    elif trt == 'slab':
        rup_trt = TRT.SUBDUCTION_INTRASLAB
        rup_msr = scalerel.strasser2010.StrasserIntraslab()
    elif trt == 'interface':
        rup_trt = TRT.SUBDUCTION_INTERFACE
        rup_msr = scalerel.strasser2010.StrasserInterface()
    elif trt == -999:
        rup_trt = None
        rup_msr = scalerel.WC1994()
    else:
        raise ValueError(f"{trt} is not a supported trt (must be -999, "
                         f"'active_crustal', 'stable', 'slab' or 'interface')")

    # Get rupture
    rup = make_rup(lon,
                   lat,
                   depth,
                   msr=rup_msr,
                   mag=mag,
                   aratio=aratio,
                   strike=strike,
                   dip=dip,
                   rake=rake,
                   trt=rup_trt,
                   ztor=ztor)
    
    return rup


def get_cmaker(gmpe, imts, mag, trt):
    """
    Get the ContextMaker of a GMM for the given IMTs.
    """
    oqp = {'imtls': {str(imt): [] for imt in imts}, 'mags': [f'{mag:.2f}'],
           # Use large max dist so no sites are dropped (e.g. rrup can
           # be far larger than maxR for deep ruptures)
           'maximum_distance': magdepdist([(MINMAG, 20000.), (MAXMAG, 20000.)])}
    ctxm = ContextMaker(trt, [gmpe], oqp)

    # Add main R types so can plot against repi, rrup, rjb and rhypo
    # NOTE: They are not added to the GMM because some GMMs select what
    # to compute from the distances they require
    for r_type in DIST_TYPES:
        ctxm.REQUIRES_DISTANCES.add(r_type)
        ctxm.defaultdict[r_type] = 0.

    return ctxm


def get_mean_stds(gmpe, imts, mag, trt, ctx):
    """
    Get the mean, total sigma, tau and phi of a GMM for the given context as an
    array of shape (4, 1, num. IMTs, num. sites). The values are nan for the IMTs
    which are not supported by the GMM.
    """
    try:
        preds = get_cmaker(gmpe, imts, mag, trt).get_mean_stds([ctx])
    except (KeyError, ValueError) as exc:
        # Compute one IMT at a time to find those which are not supported
        if len(imts) > 1:
            return np.concatenate(
                [get_mean_stds(gmpe, [imt], mag, trt, ctx) for imt in imts], axis=2)
        # KeyError is raised if IMT not supported in a CoeffsTable; ValueError
        # raised when PGA-anchored interpolation fallback is unavailable
        key_miss = (isinstance(exc, KeyError) and exc.args
                    and str(exc.args[0]) == str(imts[0]))
        interp_miss = (isinstance(exc, ValueError)
                       and 'PGA-anchored fallback' in str(exc))
        if key_miss or interp_miss:
            # Provide nans as not plotted and skipped in interp for spectra
            preds = np.full((4, 1, 1, len(ctx)), np.nan)
        else:
            raise

    # A conditional GMPE returns zeros if it does not support the IMT
    conditional = getattr(gmpe, 'conditional_model', None)
    if conditional is not None:
        for i, imt in enumerate(imts):
            imt_obj = from_string(str(imt))
            if (imt_obj not in conditional.models
                and imt_obj.name not in conditional.base_names):
                preds[:, :, i] = np.nan

    return preds


def att_curves(gmpe,
               mag,
               lon,
               lat,
               depth,
               ztor,
               aratio,
               strike,
               dip,
               rake,
               trt,
               oq_rup,
               vs30,
               z1pt0,
               z2pt5,
               z1pt4,
               maxR,
               step,
               imts,
               dist_type,
               up_or_down_dip,
               volc_back_arc,
               eshm20_region):
    """
    Compute the ground-motion intensities for the given context created here.

    :param imts:
        An IMT or a list of different IMTs. It is much faster to compute several
        IMTs in one call because they share the same rupture and sites
    :return:
        The mean, total sigma, distances, tau and phi. Except for the distances
        each one is an array of shape (1, num. IMTs, num. sites)
    """
    if dist_type not in DIST_TYPES:
        raise ValueError('No valid distance type specified.')
    if not isinstance(imts, (list, tuple)):
        imts = [imts]

    # Make rupture if not provided from XML or CSV
    if oq_rup is None:
        rup = get_rup(mag, lon, lat, depth, ztor, aratio, strike, dip, rake, trt)
    else:
        rup = oq_rup

    # Set site props
    props = {'vs30': vs30,
             'z1pt0': z1pt0,
             'z2pt5': z2pt5,
             'z1pt4': z1pt4,
             'backarc': volc_back_arc,
             'vs30measured': False,
             'region': eshm20_region} # Name of the OQ site param for the ESHM20 region

    # Check if sites are down-dip (hanging wall) or up-dip (footwall) of rup
    if up_or_down_dip == float(1):
        direction = 'positive'
    elif up_or_down_dip == float(0):
        direction = 'negative'
    else:
        raise ValueError('up_or_down_dip must be 1 (down-dip) or 0 (up-dip).')

    # Get sites
    if dist_type in ['repi', 'rhypo']:
        from_pnt = 'EP' # Sites from epicentre so distances start at repi = 0
    else:
        from_pnt = 'TC' # Sites from center of top edge
    sites = get_sites_from_rupture(rup,
                                   from_point=from_pnt,
                                   toward_azimuth=90,
                                   direction=direction,
                                   hdist=maxR,
                                   step=step,
                                   site_props=props)

    # Create context
    trt_rup = rup.tectonic_region_type
    ctx, = get_cmaker(gmpe, imts, mag, trt_rup).get_ctxs([rup], sites)

    # Compute ground-motions
    mean, std, tau, phi = get_mean_stds(gmpe, imts, mag, trt_rup, ctx)

    return mean, std, ctx[dist_type], tau, phi


def get_rup_pars(strike, dip, rake, aratio, trt):
    """
    Get (crude) proxies for strike, dip and aspect ratio if not
    provided by the user.
    """
    # Strike
    if strike == -999:
        strike_s = 0
    else:
        strike_s = strike

    # Dip
    if dip == -999:
        if rake == 0 or abs(rake) == 180:
            dip_s = 90  # Strike slip (rake = 0, +/-180)
        else:
            dip_s = 45  # Reverse or normal fault
    else:
        dip_s = dip

    # Prevent assigning neither a trt or an aratio
    if trt == -999 and aratio == -999:
        msg = ('An aratio must be provided by the user, or alternatively the user '
               'must provide a TRT (a trt-dependent aratio is then assigned instead)')
        raise ValueError(msg)

    # Aspect ratio
    if aratio != -999.0 and np.isfinite(aratio):
        aratio_s = aratio
    else:
        if trt in ['slab', 'interface']:
            aratio_s = 5
        else:
            aratio_s = 2 # Crustal 

    return strike_s, dip_s, aratio_s


def _parse_gsim_arg(value):
    """
    Convert the string of a GMM argument to a bool or a number if it is one.
    """
    if value in ('true', 'false'): # TOML bools
        return value == 'true'
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def construct_gsim_dict(inputs):
    """
    Build a dictionary of the arguments for a GMM.
    """
    # Build dict
    kwargs = {}
    parts = re.search(r'\[([^\]]+)\]', inputs) # Square brackets = extra inputs
    if parts:
        start = parts.group(1) # GMM without square brackets
        other = inputs.split(parts.group(0))[1]
        other = re.sub(r'\\+n', '\n', other)
        other = re.sub(r'[\\\'"]', '', other)
        kwargs['gmpe'] = {start: {
            key: _parse_gsim_arg(val.strip())
            for key, val in re.findall(r'(\w+)\s*=\s*([^\n]+)', other)}}
    else:
        kwargs['gmpe'] = {inputs: {}} # GMM without any additional arguments

    return kwargs


def _get_mgmpe_model(model):
    """
    Get the name of the ModifiableGMPE modification (and the options for it)
    from the string of a sigma model, site term or basin term.
    """
    # CEUS2020SiteTerm (Stewart et al. 2020)
    if model.startswith('CEUS2020SiteTerm'):
        ref_vs30 = re.search(r'_refVs30=([\d.]+)', model)
        if ref_vs30 is None:
            raise ValueError("If using the CEUS2020SiteTerm the user must also specify a "
                             "ref vs30 to be used for the non-linear scaling component.")
        return 'ceus2020_site_term', {"ref_vs30": float(ref_vs30.group(1)), 'wimp': 0.0}

    if model not in MGMPE_MODELS:
        raise ValueError(f"{model} is not a sigma model, site term or basin "
                         f"term supported in the Comparison module "
                         f"(supported: {sorted(MGMPE_MODELS)})")

    return MGMPE_MODELS[model]


def build_mgmpe(gmpe):
    """
    Build a ModifiableGMPE from a string of a GMPE parsed from a Comparison TOML.

    NOTE: The way ModifiableGMPEs are built from the comparison TOML makes them
    slightly less flexible than when built from an OpenQuake XML. Such limitations
    can be seen by inspecting this code. For example, for the Al Atik sigma model,
    we always use the "global" tau model. An experienced user can of course modify
    below any hard-coded values if they deem necessary.

    The modifications are applied in the order they are specified in the TOML, as
    when specified in an OpenQuake XML.
    """
    # All of the inputs for this model (the first line is the class name)
    params = toml.loads('\n'.join(gmpe.splitlines()[1:]))

    # Construct dict of gsim kwargs for the underlying GMM to modify
    kw_mgmpe = construct_gsim_dict(params.pop('gmpe'))
    gsim_kwargs, = kw_mgmpe['gmpe'].values()

    # NOTE: The modifications are applied in the order they are specified
    for key, val in params.items():
        if 'lt_weight' in key: # Skip if weight for logic tree
            continue

        if key == 'conditional_gmpe': # Escape the new lines within the dict
            val = val.replace('\\', '\\\\').replace('\n', '\\n')
        if isinstance(val, str):
            val = _parse_gsim_arg(val)

        if key in ['sigma_model', 'site_term', 'basin_term']:
            name, options = _get_mgmpe_model(val)
            kw_mgmpe[name] = options

        elif key in MGMPE_OPTIONS:
            name, option = MGMPE_OPTIONS[key]
            kw_mgmpe[name] = {option: val}

        elif key == 'conditional_gmpe':
            kw_mgmpe[key] = {imt: construct_gsim_dict(gmpe_str)
                             for imt, gmpe_str in val.items()}

        else: # Argument of the underlying GMM
            gsim_kwargs[key] = val

    return ModifiableGMPE(**kw_mgmpe)


def gmpe_check(gmpe):
    """
    This function in effect parses the toml parameters for a GMPE into the
    equivalent parameters required for constructing an OQ GSIM object.
    :param gmpe: GMM and params parsed from the Comparison toml.
    """
    # Modifiable GMPE
    if '[ModifiableGMPE]' in gmpe:
        return build_mgmpe(gmpe)

    # Regular GMPE
    else:
        # Clean to ensure arguments can be passed (the logic tree weights
        # are retained in original GMM strings in utils_compare_gmpes.py)
        params = pd.Series(gmpe.splitlines())
        idx_to_drop = []
        for idx_p, par in enumerate(params):
            if 'lt_weight_gmc' in par:
                idx_to_drop.append(idx_p)
        params = params.drop(idx_to_drop)
        gmpe_clean = params.iloc[0].strip()
        if len(params) > 1:
            for idx_p, par in enumerate(params):
                if idx_p > 0:
                    gmpe_clean = gmpe_clean + '\n' + par
        else: # Ensures GSIM aliases work
            gmpe_clean = gmpe_clean.replace('[','').replace(']','')
        
        gmm = valid.gsim(gmpe_clean)

    return gmm


def is_ln_imt(imt):
    """
    Return True if the GMMs provide the values of the IMT in natural log. This
    is the case for all of the IMTs except for the macroseismic intensities.
    """
    return str(imt) not in ['MMI', 'JMA']


def to_linear(vals, imt):
    """
    Convert the values provided by a GMM to the units of the IMT.
    """
    return np.exp(vals) if is_ln_imt(imt) else vals


def get_imtl_unit(i):
    """
    Return a string of the intensity measure type's physical units of
    measurement.
    """
    name = str(i).split('(')[0] # Drop the period or frequency
    if name in ['PGD', 'SDi']:
        unit = 'cm' # PGD, inelastic spectral displacement
    elif name in ['PGV', 'FIV3']:
        unit = 'cm/s' # PGV, filtered incremental velocity
    elif name in ['IA']:
        unit = 'm/s' # Arias intensity
    elif name in ['RSD', 'RSD595', 'RSD575', 'RSD2080', 'DRVT']:
        unit = 's' # Relative significant duration, DRVT
    elif name in ['CAV', 'FAS', 'EAS']:
        unit = 'g-sec' # Cumulative absolute velocity, Fourier/Eff. Amp. Spectrum
    elif name in ['MMI', 'JMA']:
        unit = name # Macroseismic intensities
    else:
        assert name in ['PGA', 'SA', 'AvgSA', 'Sa_avg2', 'Sa_avg3'], name
        unit = 'g'

    return unit


def reformat_att_curves(att_curves, out=None):
    """
    Export the attenuation curves generated by plot_trellis_util
    (found within openquake.smt.comparison.utils_gmpes) into a CSV
    for the given config (i.e. run parameters).
    """
    # Get the key describing the vs30 + truncation level
    params_key = pd.Series(att_curves.keys()).values[0]

    # Get Nstd and make an integer if appropriate
    nstd = float(params_key.split("GMM sigma epsilon = ")[1])
    if nstd.is_integer():
        nstd = int(nstd)

    # Then get the values per gmm (per imt-mag combination)
    gmm_vals = att_curves[params_key]['gmm att curves per imt-mag']
    store = {}
    for imt in gmm_vals.keys():
        unit = get_imtl_unit(imt)
        for scenario in gmm_vals[imt]:
            curves = gmm_vals[imt][scenario]
            for gmpe in curves: 
                gmm_str = clean_gmm_label(gmpe, drop_weight_info=True)
                
                # Next per GMM get medians and sigmas
                if "(km)" not in gmpe:
                    key = f"{imt} ({unit}) | {gmm_str} | {scenario}"
                    
                    # Add median
                    store[f"Median | {key}"] = curves[gmpe][f'median ({unit})']
                    
                    # Will only be median plus/minus sigma if Nstd > 0
                    if f"median plus sigma ({unit})" in curves[gmpe]:
                        store[f"Median Plus Sigma (+ {nstd} epsilon) | {key}"
                              ] = curves[gmpe][f"median plus sigma ({unit})"]
                        store[f"Median Minus Sigma (- {nstd} epsilon) | {key}"
                              ] = curves[gmpe][f"median minus sigma ({unit})"]
                        
                # Then get the distance for given scenario
                else:
                    dkey = f"values of {gmpe} for {scenario}"
                    store.setdefault(dkey, curves[gmpe])

    # Also get the GMC LT values
    gmc_vals = att_curves[params_key]['gmc logic tree curves per imt-mag']
    for lt in gmc_vals.keys():
        for br in gmc_vals[lt].keys():
            for scenario in gmc_vals[lt][br].keys():

                # Get components for the key
                imtx = scenario.split(",")[0].split("=")[1].split()[0]
                rest = ','.join(scenario.split(",")[1:]).strip()
                unit = get_imtl_unit(imtx)
                branch = br.split("(")[0].strip().title()
                if branch == "Median":
                    key = f"{branch} | {imtx} ({unit}) | {lt} | {rest}"
                elif branch == "Median Plus Sigma":
                    key = f"{branch} (+ {nstd} epsilon) | {imtx} ({unit}) | {lt} | {rest}"
                else:
                    assert branch == "Median Minus Sigma"
                    key = f"{branch} (- {nstd} epsilon) | {imtx} ({unit}) | {lt} | {rest}"
                
                # Store the LT curve
                store[key] = gmc_vals[lt][br][scenario]

    # Now into dataframe
    df = pd.DataFrame(store)

    # Reorder columns to get dist cols on left
    df = df[[
        col for col in df.columns if "(km)" in col] + [
            col for col in df.columns if "(km)" not in col]]

    # And export if required
    if out is not None:
        df.to_csv(out, index=False)
        
    return df


def reformat_spectra(spectra, out=None):
    """
    Export the response spectra generated by plot_spectra_util
    (found within openquake.smt.comparison.utils_gmpes) into a
    CSV for the given config (i.e. run parameters).
    """
    store = {}
    eps = spectra['nstd']
    branches = ['median', 'median plus sigma', 'median minus sigma']
    for key in spectra.keys():
        
        # Don't need weighted GMMs (only used for computing aggregated LTs)
        if key in ["periods", "nstd"] or "_wei" in key:
            continue
        
        # Weighted gmm LTs
        if 'gmc' in key:
            for sc in spectra[key]:
                for idx_br, br in enumerate(spectra[key][sc]):

                    if br == {}:
                        continue # Empty dict if no epsilon applied
                    
                    bl = branches[idx_br]

                    if bl == "median plus sigma":
                        s_key = f"{bl.title()} (+ {eps} epsilon) (g) | {key} logic tree | {sc}"
                    elif bl == "median":
                        s_key = f"{bl.title()} (g) | {key} logic tree | {sc}"       
                    else:
                        assert bl == "median minus sigma"
                        s_key = f"{bl.title()} (- {eps} epsilon) (g) | {key} logic tree | {sc}"
                    
                    store[s_key] = np.array(list(br.values()))
        else:

            # Individual gmms
            for gmm in spectra[key]:
                gmm_str = clean_gmm_label(gmm, drop_weight_info=True)
                for sc in spectra[key][gmm]:
                    if key == "add":
                        s_key = f"{gmm_str} | Median Plus Sigma (+ {eps} epsilon) (g) | {sc}"
                    elif key == "med":
                        s_key = f"{gmm_str} | Median (g), {sc}"
                    else:
                        assert key == "min"
                        s_key = f"{gmm_str} | Median Minus Sigma (- {eps} epsilon) (g) | {sc}"
                        
                    store[s_key] = spectra[key][gmm][sc]
                    
    # Make df
    df = pd.DataFrame(store, index=spectra['periods'])
    df.index.name = "Period (s)"

    # Export if required
    if out is not None:
        df.to_csv(out, index=True)

    return df


def matrix_to_df(matrix, ngmms):
    """
    Convert matrix of ground-motions (in natural log) to dataframe
    with one column per IMT and values being the flattened
    array of predictions from each GMPE.
    
    This function also checks that the number of arrays
    per IMT is equal to the number of GMPEs specified in
    the TOML as a sanity check.

    Currently only used in ModifiableGMPE-based unit tests.
    """
    store = {}
    for imt in matrix.keys():
        assert len(matrix[imt]) == ngmms
        store[str(imt)] = np.array(matrix[imt]).flatten()

    return pd.DataFrame(store)