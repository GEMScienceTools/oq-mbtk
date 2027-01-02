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
import ast
import re
import warnings
from types import SimpleNamespace
import numpy as np
import pandas as pd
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
from openquake.hazardlib.gsim.mgmpe.modifiable_gmpe import ModifiableGMPE

from openquake.smt.utils import make_cmaker, make_rup, clean_gmm_label


# Distance types the attenuation curves can be computed for
DIST_TYPES = ['repi', 'rrup', 'rjb', 'rhypo']

# OQ TRT and magnitude scaling relationship for each TRT in the toml
TRTS = {
    'active_crustal': (TRT.ACTIVE_SHALLOW_CRUST, scalerel.WC1994),
    'stable': (TRT.STABLE_CONTINENTAL, scalerel.WC1994),
    'slab': (TRT.SUBDUCTION_INTRASLAB, scalerel.strasser2010.StrasserIntraslab),
    'interface': (TRT.SUBDUCTION_INTERFACE, scalerel.strasser2010.StrasserInterface),
    -999: (None, scalerel.WC1994)
    }

# Errors raised by the GMMs if they do not support the period of an IMT
UNSUPPORTED_IMT = re.compile('PGA-anchored fallback|outside of valid range|'
                             "not in list|'SA_(RotD|geomean)|Invalid output name")

# Errors which are also raised for other reasons (e.g. an unsupported region), so
# they must refer to the IMT
UNSUPPORTED = re.compile('[Uu]nsupported|not supported')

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
        raise ValueError('Unsupported option for from_point')

    return Point(
        sfc.corner_lons[idx], sfc.corner_lats[idx], sfc.corner_depths[idx])


def get_sites_from_rupture(rup,
                           site_props,
                           from_point='TC',
                           toward_azimuth=90,
                           direction='positive',
                           hdist=100,
                           step=5.):
    """
    Get the sites from the rupture to create the context with.
    :param rup:
        Rupture object
    :param site_props:
        A dictionary of the OQ site parameters, which are the same for each site
    :param from_point:
        A string. Options: 'EP', 'MP', 'TC', 'BC', 'TL', 'TR', 'BR', 'BL'
        ('EP' is the epicentre and the others are points of the surface)
    :param toward_azimuth:
        Azimuth of the line of sites relative to the strike of the rupture (degrees)
    :param direction:
        A string. Options: 'positive' (sites toward the azimuth) or 'negative'
        (sites in the opposite direction, ordered from the furthest one)
    :param hdist:
        Length of the line of sites (km)
    :param step:
        Spacing of the sites (km)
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
    Create an OQ rupture (the TRT determines the magnitude scaling relationship).
    """
    if trt not in TRTS:
        raise ValueError(f"{trt} is not a supported trt (must be -999, "
                         f"'active_crustal', 'stable', 'slab' or 'interface')")
    rup_trt, msr = TRTS[trt]

    return make_rup(lon,
                    lat,
                    depth,
                    msr=msr(),
                    mag=mag,
                    aratio=aratio,
                    strike=strike,
                    dip=dip,
                    rake=rake,
                    trt=rup_trt,
                    ztor=ztor)


def get_cmaker(gmpe, imts, mag, trt):
    """
    Get the ContextMaker of a GMM for the given IMTs, which also provides each
    of the DIST_TYPES.
    """
    ctxm = make_cmaker(gmpe, imts, mag, trt)

    # Add main R types so can plot against repi, rrup, rjb and rhypo
    # NOTE: They are not added to the GMM because some GMMs select what
    # to compute from the distances they require
    for r_type in DIST_TYPES:
        ctxm.REQUIRES_DISTANCES.add(r_type)
        ctxm.defaultdict[r_type] = 0.

    return ctxm


def is_defined(gmpe, imt):
    """
    Return False if the IMT is not within those which the GMM is defined for.
    """
    names = {imt_type.__name__ for imt_type in gmpe.DEFINED_FOR_INTENSITY_MEASURE_TYPES}
    return not names or from_string(str(imt)).name in names


def is_imt_error(exc, imt):
    """
    Return True if the error of a GMM is because it does not support the IMT, and
    not for another reason (e.g. an invalid argument of the GMM).
    """
    # KeyError is raised if the IMT is not in a CoeffsTable, and the other
    # errors if the GMM checks the IMT or interpolates between the periods
    if isinstance(exc, KeyError) and exc.args and str(exc.args[0]) == str(imt):
        return True
    msg = str(exc)
    if UNSUPPORTED_IMT.search(msg):
        return True
    return bool(UNSUPPORTED.search(msg)
                and (str(imt) in msg or re.search('IMT|[Pp]eriod', msg)))


def get_mean_stds(gmpe, imts, mag, trt, ctx):
    """
    Get the mean, total sigma, tau and phi of a GMM for the given context as an
    array of shape (4, 1, num. IMTs, num. sites). The values are nan for the IMTs
    which are not supported by the GMM.
    """
    try:
        preds = get_cmaker(gmpe, imts, mag, trt).get_mean_stds([ctx])
    except Exception as exc:
        # Compute one IMT at a time to find those which are not supported
        if len(imts) > 1:
            return np.concatenate(
                [get_mean_stds(gmpe, [imt], mag, trt, ctx) for imt in imts], axis=2)
        if is_defined(gmpe, imts[0]) and not is_imt_error(exc, imts[0]):
            raise
        # Provide nans as not plotted and skipped in interp for spectra
        preds = np.full((4, 1, 1, len(ctx)), np.nan)

    # A conditional GMPE returns zeros if it does not support the IMT
    conditional = getattr(gmpe, 'conditional_model', None)
    if conditional is not None:
        for i, imt in enumerate(imts):
            imt_obj = from_string(str(imt))
            if (imt_obj not in conditional.models
                and imt_obj.name not in conditional.base_names):
                preds[:, :, i] = np.nan

    return preds


def check_gmm(gmpe, imts, mean, props):
    """
    Warn if a GMM provides values for an IMT it is not defined for, or if it
    requires site parameters which are not provided (OQ sets these to zero).
    """
    name = clean_gmm_label(str(gmpe))
    others = [str(imt) for imt, vals in zip(imts, mean[0])
              if not is_defined(gmpe, imt) and not np.isnan(vals).all()]
    if others:
        warnings.warn(f"{name} provides values for {', '.join(others)} but it is "
                      f"not defined for this (check them before using them)")

    # NOTE: f0 is optional, and xvf is only used if there is a faba taper model
    missing = set(gmpe.REQUIRES_SITES_PARAMETERS) - set(props) - {'lon', 'lat', 'f0'}
    if getattr(gmpe, 'faba_model', True) is None:
        missing -= {'xvf'}
    if missing:
        warnings.warn(f"{name} requires site parameters which are missing from the "
                      f"site properties (set to zero): {', '.join(sorted(missing))}")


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
               eshm20_region,
               site_params=None):
    """
    Compute the attenuation curves of a GMM for the given scenario. The sites
    are in a line which is perpendicular to the strike of the rupture.

    :param gmpe:
        A GSIM instance
    :param ztor:
        Depth to the top of the rupture in km (None if not specified)
    :param oq_rup:
        An OQ rupture to use instead of making one (None if not provided)
    :param maxR:
        Length of the line of sites in km
    :param step:
        Spacing of the sites in km
    :param imts:
        An IMT or a list of different IMTs. It is much faster to compute several
        IMTs in one call because they share the same rupture and sites
    :param dist_type:
        Type of the returned distances (repi, rrup, rjb or rhypo)
    :param up_or_down_dip:
        1 for sites which are down-dip (hanging wall) or 0 for up-dip (footwall)
    :param site_params:
        A dictionary of any other OQ site parameters (e.g. {'siteclass': 'C'})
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
             'vs30measured': False, # Inferred unless given in site_params
             'region': eshm20_region, # Name of the OQ site param for the ESHM20 region
             **(site_params or {})}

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
                                   props,
                                   from_point=from_pnt,
                                   toward_azimuth=90,
                                   direction=direction,
                                   hdist=maxR,
                                   step=step)

    # Create context
    trt_rup = rup.tectonic_region_type
    ctx, = get_cmaker(gmpe, imts, mag, trt_rup).get_ctxs([rup], sites)

    # Compute ground-motions
    mean, std, tau, phi = get_mean_stds(gmpe, imts, mag, trt_rup, ctx)
    check_gmm(gmpe, imts, mean, props)

    return mean, std, ctx[dist_type], tau, phi


def get_rup_pars(strike, dip, rake, aratio, trt):
    """
    Get (crude) proxies for strike, dip and aspect ratio if not
    provided by the user.
    """
    if strike == -999:
        strike = 0

    if dip == -999:
        if rake == 0 or abs(rake) == 180:
            dip = 90 # Strike slip (rake = 0, +/-180)
        else:
            dip = 45 # Reverse or normal fault

    if aratio == -999:
        # Prevent assigning neither a trt or an aratio
        if trt == -999:
            raise ValueError('An aratio must be provided by the user, or alternatively '
                             'the user must provide a TRT (a trt-dependent aratio is '
                             'then assigned instead)')
        aratio = 5 if trt in ['slab', 'interface'] else 2 # Subduction or crustal

    return strike, dip, aratio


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

    # Drop the logic tree weights to ensure arguments can be passed (they are
    # retained in original GMM strings in utils_compare_gmpes.py)
    params = [par for par in gmpe.strip().splitlines() if 'lt_weight_gmc' not in par]
    if len(params) == 1: # Ensures GSIM aliases work
        return valid.gsim(params[0].strip().strip('[]'))

    return valid.gsim('\n'.join([params[0].strip()] + params[1:]))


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


def get_imtl_unit(imt):
    """
    Return a string of the intensity measure type's physical units of
    measurement.
    """
    name = str(imt).split('(')[0] # Drop the period or frequency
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


def get_branch_labels(nstd):
    """
    Get the labels of the exported median, median plus sigma and median minus
    sigma for the given number of sigma.
    """
    return {'median': 'Median',
            'median plus sigma': f'Median Plus Sigma (+ {nstd} epsilon)',
            'median minus sigma': f'Median Minus Sigma (- {nstd} epsilon)'}


def reformat_att_curves(att_curves, out=None):
    """
    Export the attenuation curves generated by plot_trellis_util
    (found within openquake.smt.comparison.utils_compare_gmpes) into
    a CSV for the given config (i.e. run parameters).
    """
    # Get the key describing the vs30 + number of sigma
    (params_key, curves), = att_curves.items()

    # Get Nstd and make an integer if appropriate
    nstd = float(params_key.split("GMM sigma epsilon = ")[1])
    if nstd.is_integer():
        nstd = int(nstd)
    labels = get_branch_labels(nstd)

    # Then get the values per gmm (per imt-mag combination)
    dists, store = {}, {}
    for imt, per_scenario in curves['gmm att curves per imt-mag'].items():
        unit = get_imtl_unit(imt)
        for scenario, per_gmm in per_scenario.items():
            for gmpe, vals in per_gmm.items():

                # Get the distance for given scenario
                if "(km)" in gmpe:
                    dists.setdefault(f"values of {gmpe} for {scenario}", vals)
                    continue

                # Get median and (if Nstd > 0) the median plus/minus sigma
                gmm_str = clean_gmm_label(gmpe, drop_weight_info=True)
                for branch, label in labels.items():
                    if f"{branch} ({unit})" in vals:
                        store[f"{label} | {imt} ({unit}) | {gmm_str} | {scenario}"
                              ] = vals[f"{branch} ({unit})"]

    # Also get the GMC LT values
    for lt, per_branch in curves['gmc logic tree curves per imt-mag'].items():
        for branch, per_scenario in per_branch.items():
            label = labels[branch.split(" (")[0]]
            for scenario, vals in per_scenario.items():
                imt, rest = scenario.removeprefix("IMT = ").split(", ", 1)
                store[f"{label} | {imt} ({get_imtl_unit(imt)}) | {lt} | {rest}"] = vals

    # Now into dataframe with the distances on the left
    df = pd.DataFrame({**dists, **store})

    # And export if required
    if out is not None:
        df.to_csv(out, index=False)

    return df


def reformat_spectra(spectra, out=None):
    """
    Export the response spectra generated by plot_spectra_util
    (found within openquake.smt.comparison.utils_compare_gmpes) into a
    CSV for the given config (i.e. run parameters).
    """
    labels = get_branch_labels(spectra['nstd'])
    store = {}
    for key in spectra:

        # Don't need weighted GMMs (only used for computing aggregated LTs)
        if key in ["periods", "nstd"] or "_wei" in key:
            continue

        # Weighted gmm LTs
        if 'gmc' in key:
            for sc, branches in spectra[key].items():
                for label, vals in zip(labels.values(), branches):
                    if vals: # Empty dict if no epsilon applied
                        store[f"{label} (g) | {key} logic tree | {sc}"] = list(vals.values())
            continue

        # Individual gmms
        label = labels[{'med': 'median', 'add': 'median plus sigma',
                        'min': 'median minus sigma'}[key]]
        sep = ',' if key == 'med' else ' |'
        for gmm, per_scenario in spectra[key].items():
            gmm_str = clean_gmm_label(gmm, drop_weight_info=True)
            for sc, vals in per_scenario.items():
                store[f"{gmm_str} | {label} (g){sep} {sc}"] = vals

    # Make df
    df = pd.DataFrame(store, index=spectra['periods'])
    df.index.name = "Period (s)"

    # Export if required
    if out is not None:
        df.to_csv(out, index=True)

    return df
