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
Module to get GMPE residuals.
"""
import warnings
import pickle
import copy
import re
import toml
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm

from openquake.hazardlib import imt, valid, nrml
from openquake.hazardlib.contexts import simple_cmaker
from openquake.baselib.node import Node as N
from openquake.hazardlib.gsim_lt import GsimLogicTree

from openquake.smt.residuals.sm_database_selector import SMRecordSelector
from openquake.smt.utils import CMS_TO_GSEC, convert_accel_units, check_gsim_list


ALL_SIGMA = frozenset({'Inter event', 'Intra event', 'Total'})

# Relative tolerance on the longest usable periods, because some are computed
# from rounded filter frequencies (e.g. 2.9994 s instead of 3 s)
LUP_TOL = 1E-3

# Metrics of Kale and Akkar (2013) in the order they are returned
EDR_METRICS = ["MDE Norm", "sqrt Kappa", "EDR"]

RUP_PAR = ["mag",
           "strike",
           "dip",
           "rake",
           "ztor",
           "width",
           "hypo_lon",
           "hypo_lat",
           "hypo_depth"]

ST_PAR = ["vs30",
          "custom_site_id",
          "lons",
          "lats",
          "depths",
          "z1pt0",
          "z2pt5",
          "rrup",
          "rx",
          "rjb",
          "rhypo",
          "repi",
          "ry0",
          "rvolc",
          "rcdpp"]


# Names of the parameters which are different within the exported residuals
EXPORT_NAMES = {"custom_site_id": "st_code",
                "lons": "st_lon",
                "lats": "st_lat",
                "depths": "st_elevation"}


### Util functions
def get_gmm_from_toml(key, config):
    """
    Get a GMM from a TOML file.
    """
    # ModifiableGMPE is not implemented for use in res module
    if key == "ModifiableGMPE":
        raise ValueError("The use of ModifiableGMPE is not "
        "supported within the residuals module.")

    # If the key contains a number we take the second part
    if re.search("^\\d+\\-", key):
        tmp = re.sub("^\\d+\\-", "", key)
        value = f"[{tmp}] "
    else:
        value = f"[{key}] "
    if len(config['models'][key]):
        config['models'][key].pop('style', None)
        value += '\n' + str(toml.dumps(config['models'][key]))

    # Get GMM
    gmm = valid.gsim(value.strip())

    # HACK: Also make sure still retrieving any rup, dist and site
    # params only specified in the parent class (sometimes the use
    # of gsim aliases means they are not added as expected)
    parent = gmm.__class__.__bases__[0]
    if parent.__name__ != "GMPE": # Must be a subclass
        # Rup params
        for par in parent.REQUIRES_RUPTURE_PARAMETERS:
            if par not in gmm.REQUIRES_RUPTURE_PARAMETERS:
                gmm.REQUIRES_RUPTURE_PARAMETERS |= {par}
        # Site params
        for par in parent.REQUIRES_SITES_PARAMETERS:
            if par not in gmm.REQUIRES_SITES_PARAMETERS:
                gmm.REQUIRES_SITES_PARAMETERS |= {par}
        # Dist params
        for par in parent.REQUIRES_DISTANCES:
            if par not in gmm.REQUIRES_DISTANCES:
                gmm.REQUIRES_DISTANCES |= {par}

    return gmm


def get_gmms_and_imts_from_toml(filename):
    """
    Get the list of GMMs and the list of IMTs from a TOML file.
    """
    # Read in toml file with dict of gmpes and subdict of imts
    config = toml.load(filename)
    gmpe_list = [get_gmm_from_toml(key, config) for key in config['models']]

    return gmpe_list, config['imts']['imt_list']


def get_residual_types(gmm):
    """
    Return a list of the residual types which can be computed using the sigma
    components provided by the GMM.

    :param gmm: a GSIM instance
    """
    # If mixed effects GMPE fix res_type order
    if gmm.DEFINED_FOR_STANDARD_DEVIATION_TYPES == ALL_SIGMA:
        return ['Total', 'Inter event', 'Intra event']

    # For handling of GMPEs with total sigma only
    return list(gmm.DEFINED_FOR_STANDARD_DEVIATION_TYPES)


def get_gmpe_str(gmpe):
    """
    Return a single-line string representative of the given gmpe.
    """
    return str(gmpe).replace('\n', '; ')


def get_residual_units(normalise):
    """
    Return the units of the residuals (for labelling of the outputs).
    """
    return 'normalised' if normalise else 'ln units'


def get_mean_stds(rup_ctx, cmaker):
    """
    :param rup_ctx: an event context with site and distance information
    :param cmaker: the ContextMaker of a GSIM and the IMTs
    :return: an array of shape (4, M, N) with the mean, sig, tau and phi of each
        IMT and record
    """
    ctx = cmaker.recarray([rup_ctx])
    return cmaker.get_mean_stds([ctx])[:, 0]  # (4, M, N)


def get_coeffs_table(gmm):
    """
    Return the first coefficients table of the GMM which has coefficients for
    SA, or any coefficients table if there are none for SA. Returns None if the
    GMM does not have a coefficients table.

    :param gmm: a GSIM instance
    """
    # Some GSIMS have irreg. COEFF attribute names e.g. Z06
    tables = [getattr(gmm, att) for att in dir(gmm) if "COEFFS" in att]
    tables = [table for table in tables if hasattr(table, "sa_coeffs")]
    for table in tables:
        if len(table.sa_coeffs) > 0:
            return table

    return tables[0] if tables else None


def get_missing_params(gsim, rup_ctx):
    """
    Return a sorted list of the parameters and distances required by the GMM
    which are missing (i.e. not available, or nan for any of the records).

    :param gsim: a GSIM instance
    :param rup_ctx: an event context with site and distance information
    """
    # Rupture params can be nan if not applicable e.g. crjb of a mainshock
    missing = [par for par in gsim.REQUIRES_RUPTURE_PARAMETERS
               if not hasattr(rup_ctx, par)]
    for par in gsim.REQUIRES_SITES_PARAMETERS | gsim.REQUIRES_DISTANCES:
        if np.any(pd.isnull(getattr(rup_ctx, par, np.nan))):
            missing.append(par)

    return sorted(missing)


def get_text_table(columns):
    """
    Return the given columns (arrays of numbers or strings) as text with a row
    per line. The columns are aligned to the right, as done by pandas (which is
    slow if used for each event).

    :param columns: dictionary of the header and the values of each column
    """
    aligned = []
    for header, values in columns.items():
        if values.dtype.kind == "f":
            cells = ["NaN" if val != val else f"{val:.8g}" for val in values.tolist()]
        else:
            cells = [str(val) for val in values]
        width = max(map(len, [header, *cells]))
        aligned.append([cell.rjust(width) for cell in [header, *cells]])

    return "\n".join(" ".join(row) for row in zip(*aligned))


def remove_unusable_values(contexts, imts):
    """
    Set the SA values beyond the longest usable period of their record to nan
    within the given contexts. The values of the records without a longest
    usable period are kept.

    :return: the number of values removed per IMT (only the IMTs with any)
    """
    removed = {}
    for imtx in imts:
        if "SA(" not in imtx:
            continue
        period = imt.from_string(imtx).period
        for ctx in contexts:
            usable = period <= ctx["Longest Period"] * (1 + LUP_TOL)
            values = np.where(usable, ctx["Observations"][imtx], np.nan)
            keep = np.flatnonzero(values > 0)
            num = len(ctx["Retained"][imtx]) - len(keep)
            if num > 0:
                removed[imtx] = removed.get(imtx, 0) + num
            ctx["Observations"][imtx] = values
            ctx["Retained"][imtx] = keep

    return removed


class Residuals(object):
    """
    Residuals object for storing ground-motion residuals computed
    for a given list of GMMs and IMTs.
    """
    def __init__(self, gmpe_list, imts):
        """
        :param  gmpe_list:
            A list e.g. ['BooreEtAl2014', 'CauzziEtAl2014']
        :param  imts:
            A list e.g. ['PGA', 'SA(0.1)', 'SA(1.0)']
        """
        # Residuals object
        gmpe_list = copy.deepcopy(gmpe_list)
        self.gmpe_list = check_gsim_list(gmpe_list)
        self.types = {gmpe: {} for gmpe in self.gmpe_list}
        self.normalise = True # Updated when computing the residuals
        self.imts = imts

        sa = any("SA(" in imtx for imtx in self.imts)
        for gmpe in self.gmpe_list:

            # If evaluting GMMs for SA then get the min/max periods
            gmpe_i = self.gmpe_list[gmpe]
            table = get_coeffs_table(gmpe_i)
            if table is not None:
                pers = [sa.period for sa in table.sa_coeffs]
                if len(pers) == 0 and sa is True:
                    raise ValueError(f"No period-dependent coefficients could be "
                                     f"retrieved for {get_gmpe_str(gmpe)} - check "
                                     f"that this GMM supports SA.")
            elif hasattr(gmpe_i, "imtls"):
                # Tabular GMM specified using an alias
                pers = gmpe_i.imtls["T"]
            else:
                # Some GMMs do not store their coefficients in a table
                pers = [0., np.inf]
                if sa is True:
                    warnings.warn(f"The period range of {get_gmpe_str(gmpe)} could "
                                  f"not be retrieved so it is not checked", stacklevel=2)

            # Store min/max periods for given GMM
            if sa is True:
                min_per, max_per = (min(pers), max(pers))

            # Get the residual types for each IMT
            for imtx in self.imts:
                if "SA(" in imtx:
                    period = imt.from_string(imtx).period
                    if period < min_per or period > max_per:
                        raise ValueError(
                            f"IMT {imtx} outside period range for {gmpe} "
                            f"(min GMM period = {min_per} s, "
                            f"max GMM period = {max_per} s)")
                self.types[gmpe][imtx] = get_residual_types(gmpe_i)

        self._reset_stores()

    def _reset_stores(self):
        """
        Empty the stores of the residuals and drop the ranking metrics computed
        from them (the residuals can be recomputed using the same object).
        """
        self.contexts = None
        self.residuals, self.modelled = {}, {}
        for gmpe in self.gmpe_list:
            types = self.types[gmpe]
            self.residuals[gmpe] = {
                imtx: {res_type: [] for res_type in types[imtx]} for imtx in self.imts}
            self.modelled[gmpe] = {
                imtx: {res_type: [] for res_type in types[imtx] + ["Mean"]}
                for imtx in self.imts}
        for metric in ["llh", "llh_weights", "edr_values", "edr_values_wrt_imt",
                       "edr_weights", "stoch_areas_wrt_imt", "sto_weights"]:
            self.__dict__.pop(metric, None)

    @classmethod
    def from_toml(cls, filename):
        """
        Read in gmpe_list and imts from .toml file.
        """
        return cls(*get_gmms_and_imts_from_toml(filename))

    @classmethod
    def from_xml(cls, filename, imts):
        """
        Read in the GMMs from an XML and the IMTs as list of IMTs.

        NOTE: We read all of the GMMs over the potentially multiple
        branchsets. If the user wishes to evaluate only one branchset
        (i.e. for one TRT, which is more likely), then they should just
        remove the not-required branchsets from the XML.
        """
        # Get the GMMs from the xml
        gmpe_list = [gmm.gsim for gmm in GsimLogicTree(filename).branches]

        return cls(gmpe_list, imts)

    def compute_residuals(self,
                          ctx_database,
                          nodal_plane_index=1,
                          component="Geometric",
                          normalise=True,
                          event_terms=None,
                          usable_periods_only=True):
        """
        Calculate the residuals for a set of ground motion records

        :param ctx_database: a :class:`context_db.ContextDB`, i.e. a database of
            records capable of returning dicts of earthquake-based Contexts and
            observed IMTs.
            See e.g., :class:`openquake.smt.residuals.sm_database.GroundMotionDatabase`
            for an example
        :param nodal_plane_index: 1 or 2 for the first or second nodal plane of
                                  each event, or 0 for the idealised dip and rake
                                  of its mechanism type
        :param component: Component of the observed values, i.e. a horizontal
                          component definition ("Geometric", "rotD50", "rotD00"
                          or "rotD100") or an as-recorded component ("U", "V" or
                          "W" for the vertical). It must be in the database
        :param normalise: If True, divide total, inter-event and intra-event
                          residuals by their corresponding standard deviations.
                          If False, return all residuals in natural-log units.
        :param event_terms: Inter-event residuals in natural-log units per event,
                            GMPE and IMT (event id -> gmpe -> imt -> value). Only
                            provided when computing single-station residuals, in
                            which the inter-event residuals must be taken from the
                            records of all of the stations. An error is not raised
                            in this case if all obs values for given IMT are nans
                            at the station (forbidden in a regular analysis).
        :param usable_periods_only: If True, leave out the SA values beyond the
                                    longest usable period of their record (records
                                    without this information are kept). If False,
                                    use all of the SA values.
        """
        # Empty the stores and store if residuals are normalised or in ln units
        self._reset_stores()
        self.normalise = normalise

        # Build initial contexts with the observed values
        contexts = ctx_database.get_contexts(nodal_plane_index,
                                             self.imts,
                                             component)

        # Leave out the SA values beyond the usable periods of the records
        if usable_periods_only:
            removed = remove_unusable_values(contexts, self.imts)
            if removed and event_terms is None: # Warn once in SSA
                num = ", ".join(f"{im} ({n})" for im, n in removed.items())
                warnings.warn(f"Values beyond the longest usable period of their "
                              f"record are left out for: {num}. Set "
                              f"usable_periods_only=False to keep them", stacklevel=2)

        if event_terms is None:
            # Check at least one observed value per IMT (else raise an error)
            for im in self.imts:
                if not any(len(ctx["Retained"][im]) for ctx in contexts):
                    raise ValueError(f"All observed intensity measure "
                                     f"levels for {im} are empty, zero or "
                                     f"beyond the usable periods of the "
                                     f"records - no residuals can be "
                                     f"computed for {im}")
        else:
            # In SSA should be one rec per ev given computing res per station
            for ctx in contexts:
                if ctx["Num. Sites"] > 1:
                    raise ValueError(
                        f"The single-station analysis requires one record per "
                        f"event at each station, but {ctx['Num. Sites']} are "
                        f"available for {ctx['EventID']} at "
                        f"{ctx_database.records[0].site.id}")

        # Some GMMs give values even if a required parameter is missing
        for gmpe, gsim in self.gmpe_list.items():
            missing = {par for context in contexts
                       for par in get_missing_params(gsim, context["Ctx"])}
            if missing:
                warnings.warn(f"{get_gmpe_str(gmpe)} requires parameters which are "
                              f"missing for some or all of the records: "
                              f"{', '.join(sorted(missing))}", stacklevel=2)

        # Get IMTs which need acc. units conv. from cm/s^2 to g
        accel_imts = tuple(
            [imtx for imtx in self.imts if (imtx == "PGA" or "SA(" in imtx)])

        # Make the ContextMaker of each GMM once because this is slow
        cmakers = {gmpe: simple_cmaker([gsim], self.imts)
                   for gmpe, gsim in self.gmpe_list.items()}

        # Contexts is in either case a list of dictionaries
        self.contexts = []
        for context in contexts:
            # If units are acceleration (admitted in cm/s/s) to g
            for a_imt in accel_imts:
                context['Observations'][
                    a_imt] = convert_accel_units(
                        context['Observations'][a_imt], 'cm/s/s', 'g')
            # CAV is admitted in cm/s, but the GMMs give it in g-sec
            if "CAV" in self.imts:
                context['Observations']["CAV"] = (
                    context['Observations']["CAV"] * CMS_TO_GSEC)
            # Get the expected ground motions from GMMs
            context = self.get_exp_motions(context, cmakers)
            context = self.calculate_residuals(context, normalise, event_terms)
            for gmpe in self.residuals.keys():
                for imtx in self.residuals[gmpe].keys():
                    for res_type in self.residuals[gmpe][imtx].keys():
                        res = context["Residual"][gmpe][imtx][res_type]
                        if res_type == "Inter event":
                            # One value per event (nan if no obs values for
                            # given IMT for the event)
                            self.residuals[gmpe][imtx][res_type].append(
                                res[0] if len(res) > 0 else np.nan)
                        else:
                            self.residuals[gmpe][imtx][res_type].extend(res)
                        self.modelled[gmpe][imtx][res_type].extend(
                            context["Expected"][gmpe][imtx][res_type])
                        
                    self.modelled[gmpe][imtx]["Mean"].extend(
                        context["Expected"][gmpe][imtx]["Mean"])

            self.contexts.append(context)

        for gmpe in self.residuals:
            for imtx in self.residuals[gmpe]:
                for res_type in self.residuals[gmpe][imtx].keys():
                    self.residuals[gmpe][imtx][res_type] = np.array(
                        self.residuals[gmpe][imtx][res_type])
                    self.modelled[gmpe][imtx][res_type] = np.array(
                        self.modelled[gmpe][imtx][res_type])
                self.modelled[gmpe][imtx]["Mean"] = np.array(
                    self.modelled[gmpe][imtx]["Mean"])

    def get_exp_motions(self, context, cmakers):
        """
        Calculate the expected ground motions from the context using the
        ContextMaker of each GMM.
        """
        # Get expected
        exp = {gmpe: {} for gmpe in self.gmpe_list}
        for gmpe in self.gmpe_list:
            exp[gmpe] = {imtx: {} for imtx in self.imts}
            gsim = self.gmpe_list[gmpe]
            # Get expected motions
            mean_stds = get_mean_stds(context["Ctx"], cmakers[gmpe])
            for idx_imt, imtx in enumerate(self.imts):
                mean, *stddev = mean_stds[:, idx_imt]
                keep = context["Retained"][imtx]
                mean = mean[keep]
                if np.isnan(mean).any():
                    missing = get_missing_params(gsim, context["Ctx"])
                    raise ValueError(
                        f"{get_gmpe_str(gmpe)} gives nans for {imtx} and event "
                        f"{context['EventID']} (missing parameters: "
                        f"{', '.join(missing) or 'none'})")
                for idx_comp, comp in enumerate(stddev):
                    stddev[idx_comp] = comp[keep]
                # If no sigma for the GMM residuals can't be computed
                if np.all(stddev[0] == 0.) and len(keep) > 0:
                    gs = str(gmpe).split('(')[0]
                    mg = 'A sigma model is not provided for %s' %gs
                    raise ValueError(mg)
                exp[gmpe][imtx]["Mean"] = mean
                for i, res_type in enumerate(self.types[gmpe][imtx]):
                    exp[gmpe][imtx][res_type] = stddev[i]

        context["Expected"] = exp

        return context

    def calculate_residuals(self, context, normalise=True, event_terms=None):
        """
        Calculate all residual terms in natural-log units, or standardised
        by their corresponding sigma components when normalise is True. The
        inter-event residuals are taken from event_terms if provided.
        """
        # Calculate residual
        residual = {}
        for gmpe in self.gmpe_list:
            residual[gmpe] = {}
            for imtx in self.imts:
                residual[gmpe][imtx] = {}
                keep = context["Retained"][imtx]
                obs = np.log(context["Observations"][imtx][keep])
                mean = context["Expected"][gmpe][imtx]["Mean"]
                total_stddev = context["Expected"][gmpe][imtx]["Total"]
                total_residual = obs - mean
                if normalise:
                    total_residual = total_residual / total_stddev
                residual[gmpe][imtx]["Total"] = total_residual
                if "Inter event" in self.residuals[gmpe][imtx].keys():
                    if event_terms is None:
                        event_term = None
                    else:
                        event_term = event_terms[context["EventID"]][gmpe][imtx]
                    inter, intra = self._get_random_effects_residuals(
                        obs,
                        mean,
                        context["Expected"][gmpe][imtx]["Inter event"],
                        context["Expected"][gmpe][imtx]["Intra event"],
                        normalise,
                        event_term
                        )
                    residual[gmpe][imtx]["Inter event"] = inter
                    residual[gmpe][imtx]["Intra event"] = intra
                    
        context["Residual"] = residual
        
        return context

    def _get_random_effects_residuals(self,
                                      obs,
                                      mean,
                                      inter,
                                      intra,
                                      normalise=True,
                                      event_term=None):
        """
        Calculates the random effects residuals (i.e. decomposition of the
        total residuals into inter-event and intra-event) using equation 10
        of Abrahamson & Youngs (1992).

        :param obs: array of observed ground-shaking values for a single ctx
                    (i.e. event) for a given imt, in natural log
        :param mean: array of ground-shaking values for the same ctx 
                     predicted by the given GMPE and imt, in natural log
        :param inter: float representing the inter-event component of GMPE
                      sigma for a given imt
        :param intra: float representing the intra-event component of GMPE
                      sigma for a given imt
        :param normalise: bool which if True normalises the residuals using
                          the corresponding GMPE sigma components
        :param event_term: float representing the inter-event residual of the
                           event in natural log. If None it is computed from
                           the provided observations
        """
        # Get number of values (records for given event)
        nvals = len(mean)

        # No retained observations for this event/imt so return empty arrays
        if nvals == 0:
            return np.array([]), np.array([])

        # Use mean tau/phi of given GMM (AY92 only considers homoskedastic sigma)
        tau = np.mean(inter)
        phi = np.mean(intra)

        # Compute the inter-event if not provided
        if event_term is None:
            # Total variance for all observations combining GMPE tau and phi
            v = nvals * (tau ** 2.) + (phi ** 2.)
            event_term = (tau ** 2.) * np.sum(obs - mean) / v
        inter_res = event_term * np.ones(nvals)

        # Compute the intra-event
        intra_res = obs - (mean + inter_res)

        # Whether to normalise or not
        if normalise:
            return inter_res / tau, intra_res / intra
        else:
            return inter_res, intra_res

    def get_residual_statistics_for(self, gmpe, imtx):
        """
        Retreives the mean and standard deviation values of the residuals for
        a given gmpe and imtx.
        """
        residuals = self.residuals[gmpe][imtx]
        return {
            res_type: {
                "Mean": np.nanmean(residuals[res_type]),
                "Std Dev": np.nanstd(residuals[res_type])
                } for res_type in self.types[gmpe][imtx]}

    def get_expected_stds(self, gmpe, imtx):
        """
        Returns the standard deviation expected for each normalised residual
        component if the given gmpe exactly represents the observations. The
        inter-event and intra-event values are below 1 if events have few
        records, because the inter-event residuals of Abrahamson & Youngs
        (1992) are pulled towards zero.
        """
        expected = {"Total": 1.0}
        if "Inter event" not in self.types[gmpe][imtx]:
            return expected
        inter_var, intra_var = [], []
        for context in self.contexts:
            exp = context["Expected"][gmpe][imtx]
            nvals = len(exp["Mean"])
            if nvals == 0:
                continue # No observations of the given imt for the event
            tau2 = np.mean(exp["Inter event"]) ** 2
            v = nvals * tau2 + np.mean(exp["Intra event"]) ** 2
            inter_var.append(nvals * tau2 / v) # One value per event
            intra_var.extend([1 - tau2 / v] * nvals) # One value per record
        expected["Inter event"] = np.sqrt(np.mean(inter_var))
        expected["Intra event"] = np.sqrt(np.mean(intra_var))

        return expected

    def export_residuals(self, out_fname):
        """
        Export the observed and (median) predicted ground motions, the sigma
        components of each GMM and the residuals to a text file (the header of
        each event states the units of the residuals).
        """
        units = get_residual_units(self.normalise)
        ctxs = self.contexts # List of contexts
        store = {}
        for ctx in ctxs:
            for imtx in self.imts:
                ctx_and_imt = {} # One table per imt and ctx
                for gmpe in self.gmpe_list:                
                    gmpe_str = get_gmpe_str(gmpe)

                    # Get the expected values and the residuals
                    res = ctx["Residual"][gmpe][imtx]
                    exp = ctx["Expected"][gmpe][imtx]

                    # Make a key
                    key = f"GMM={gmpe_str}_IMT={imtx}"
                    key = key.replace(" ", "_")
                    key = key.replace(";", "")

                    # Store each set of values
                    ctx_and_imt[f"{key}_Median_Predicted"] = np.exp(exp["Mean"])
                    for comp in res:
                        comp_key = f"{key}_{comp.replace(' ', '_')}"
                        ctx_and_imt[f"{comp_key}_Residuals"] = res[comp]
                        ctx_and_imt[f"{comp_key}_Sigma"] = exp[comp]

                # Get observed with the NaNs (empty recs for IMT) removed
                obs = ctx["Observations"][imtx]
                keep = ctx["Retained"][imtx]
                if len(keep) == 0:
                    continue # The event does not have records for the IMT
                key_obs = f"IMT={imtx}_Observations"
                ctx_and_imt[key_obs] = obs[keep]

                # Get the event info
                for par in RUP_PAR:
                    val = np.full(len(keep), getattr(ctx["Ctx"], par))
                    ctx_and_imt[par] = val

                # Get the station info
                for par in ST_PAR:
                    val = np.array(getattr(ctx["Ctx"], par))[keep]
                    if par == "depths": # Depth in km to elevation in m
                        val = -1000.0 * val + 0.0 # Prevents elevations of -0
                    ctx_and_imt[EXPORT_NAMES.get(par, par)] = val

                # Store the values for the event and IMT
                store[ctx["EventID"], imtx] = ctx_and_imt

        # Now write results for the event to a text file
        with open(out_fname, 'w') as f:
            for (ev, imtx), columns in store.items():
                f.write(f"Event:{ev} IMT: {imtx} Residuals: {units}\n")
                f.write(get_text_table(columns))
                f.write("\n\n")

    def pickle_residuals(self, out_fname):
        """
        Pickle the residuals object.
        """
        with open(out_fname, 'wb') as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    def export_gmc_xml(self, weight_metric, out_fname):
        """
        Export the GMMs evaluated in the residual analysis to an OQ GMC XML.
        The weights of each GMM can be based on the normalisation of the LLH,
        EDR or Stochastic Area scores (averaged over all considered IMTs).

        NOTE: This function sets a default TRT of "*". Once written to XML
        the user must modify this to match the TRT they wish to apply the
        exported logic tree to within their seismic source model.

        :param weight_metric: Can be "LLH", "EDR", "STO" or "equal".
        """
        # Map the scores to attributes in residuals object
        score_map = {"LLH": "llh_weights",
                     "EDR": "edr_weights",
                     "STO": "sto_weights",
                     "equal": None}

        # Check weight metric is valid
        if weight_metric not in score_map.keys():
            raise ValueError(f"An invalid weight metric has been "
                             f"specified for GMC XML exporting - "
                             f"must be in {list(score_map.keys())}")
        
        # Check required weights are in residuals obj
        if weight_metric != "equal":
            if not hasattr(self, score_map[weight_metric]):
                raise ValueError(
                    f"Cannot use {weight_metric} weights because "
                    f"{score_map[weight_metric]} attribute is missing "
                    f"from residuals obj (you must first compute the "
                    f"{weight_metric}-based weights).")

        # Get the weights
        if weight_metric != "equal":
            weights = getattr(self, score_map[weight_metric])
        else:
            weights = {gmm: 1/len(self.gmpe_list) for gmm in self.gmpe_list}
        
        # Make a branch for each GMM
        branches = []
        for idx_gmm, gmm in enumerate(self.gmpe_list):
            if weight_metric != "equal":
                wei = weights[f"{gmm} {weight_metric}-based weight"]['Avg over imts']
            else:
                wei = weights[gmm]
        
            # Make the branch
            branch = N('logicTreeBranch', {'branchID': f'b{idx_gmm}'}, 
                        nodes=[N('uncertaintyModel', text=str(gmm)),
                               N('uncertaintyWeight', text=str(wei))])
            
            # Store
            branches.append(branch)

        # Make an LT
        lt = N('logicTree', {'logicTreeID': 'lt1'},
               nodes=[N('logicTreeBranchSet',
                        {'applyToTectonicRegionType': '*',
                         'branchSetID': 'bs1',
                         'uncertaintyType': 'gmpeModel'},
                         nodes=branches)])
        gsim_lt = GsimLogicTree('<in-memory>', ['*'], ltnode=lt)

        # Write to XML
        with open(out_fname, 'wb') as f:
            nrml.write([gsim_lt.to_node()], f)

    ### LLH (Scherbaum et al. 2009) functions
    def get_llh_values(self):
        """
        Returns the loglikelihood fit of the GMPEs to data using the
        loglikehood (LLH) function described in Scherbaum et al. (2009):
        
        Scherbaum, F., Delavaud, E., Riggelsen, C. (2009) "Model Selection in
        Seismic Hazard Analysis: An Information-Theoretic Perspective",
        Bulletin of the Seismological Society of America, 99(6), 3234-3247

        The normalised total residuals are always used (including if the
        residuals were computed in ln units).
        """
        # Iterate over the GMMs
        self.llh = {gmpe: {} for gmpe in self.gmpe_list}
        for gmpe in self.gmpe_list:
            log_residuals = np.array([])
            for imtx in self.imts:

                # Get normalised total residuals
                total = self.residuals[gmpe][imtx]["Total"]
                if not self.normalise:
                    total = total / self.modelled[gmpe][imtx]["Total"]

                # Get log-likelihood distance for IMT
                asll = norm.logpdf(total, 0., 1.0) / np.log(2)
                self.llh[gmpe][imtx] = -1 * (1.0 / float(len(asll))) * np.sum(asll)
            
                # Stack
                log_residuals = np.hstack([log_residuals, asll])

            # Get the average over the IMTs
            self.llh[gmpe]["all"] = -1 * (
                1. / float(len(log_residuals))) * np.sum(log_residuals)

    def _get_stacked_values(self, gmpe, imts):
        """
        Stack the observed values, the expected values (both in natural log)
        and the total sigma of each record over the given IMTs.
        """
        obs, exp, std = [], [], []
        for imtx in imts:
            for context in self.contexts:
                keep = context["Retained"][imtx]
                expected = context["Expected"][gmpe][imtx]
                obs.append(np.log(context["Observations"][imtx][keep]))
                exp.append(expected["Mean"])
                std.append(expected["Total"])

        return np.concatenate(obs), np.concatenate(exp), np.concatenate(std)

    ### EDR (Kale and Akkar 2013) functions
    def get_edr_values(self, bandwidth=0.01, multiplier=3.0):
        """
        Calculates the EDR values for each GMPE according to the Euclidean
        Distance Ranking method of Kale & Akkar (2013):

        Kale, O., and Akkar, S. (2013) "A New Procedure for Selecting and
        Ranking Ground-Motion Prediction Equations (GMPEs): The Euclidean
        Distance-Based Ranking Method", Bulletin of the Seismological Society
        of America, 103(2A), 1069 - 1084.

        :param float bandwidth:
            Discretisation width

        :param float multiplier:
            Multiplier of standard deviation (equation 8 of Kale and Akkar)
        """
        self.edr_values = {}
        for gmpe in self.gmpe_list:
            values = self._get_stacked_values(gmpe, self.imts)
            results = self._compute_edr(*values, bandwidth, multiplier)
            self.edr_values[gmpe] = dict(zip(EDR_METRICS, results))

    def get_edr_wrt_imt(self, bandwidth=0.01, multiplier=3.0):
        """
        Calculates the EDR values for each GMPE but per IMT instead.

        :param float bandwidth:
            Discretisation width

        :param float multiplier:
            Multiplier of standard deviation (equation 8 of Kale and Akkar)
        """
        self.edr_values_wrt_imt = {
            gmpe: {metric: {} for metric in EDR_METRICS} for gmpe in self.gmpe_list}
        for gmpe in self.gmpe_list:
            for imtx in self.imts:
                values = self._get_stacked_values(gmpe, [imtx])
                results = self._compute_edr(*values, bandwidth, multiplier)
                for metric, result in zip(EDR_METRICS, results):
                    self.edr_values_wrt_imt[gmpe][metric][imtx] = result

    def _compute_edr(self, obs, exp, std, bandwidth=0.01, multiplier=3.0):
        """
        Calculate the Euclidean Distanced-Based Rank for a set of
        observed and expected values from a particular GMPE. Returns
        the value of each of the EDR_METRICS.
        """
        finite = np.isfinite(obs) & np.isfinite(exp) & np.isfinite(std)
        if not finite.any():
            return np.nan, np.nan, np.nan
        obs, exp, std = obs[finite], exp[finite], std[finite]
        nvals = len(obs)
        min_d = bandwidth / 2.
        kappa = self._get_edr_kappa(obs, exp)
        mu_d = obs - exp
        d1c = np.fabs(obs - (exp - (multiplier * std)))
        d2c = np.fabs(obs - (exp + (multiplier * std)))
        dc_max = np.ceil(np.max(np.array([np.max(d1c), np.max(d2c)])))
        num_d = len(np.arange(min_d, dc_max, bandwidth))
        mde = np.zeros(nvals)
        p_1 = np.zeros(nvals) # Probability of a distance below the lower edge
        for iloc in range(0, num_d):
            d_val = min_d + (float(iloc) * bandwidth)
            d_2 = d_val + min_d # Upper edge (i.e. the lower one of the next bin)
            p_2 = ndtr((d_2 - mu_d) / std) - ndtr((-d_2 - mu_d) / std)
            mde += (p_2 - p_1) * d_val
            p_1 = p_2
        inv_n = 1.0 / float(nvals)
        mde_norm = np.sqrt(inv_n * np.sum(mde ** 2.))
        edr = np.sqrt(kappa * inv_n * np.sum(mde ** 2.))

        return mde_norm, np.sqrt(kappa), edr

    def _get_edr_kappa(self, obs, exp):
        """
        Returns the correction factor kappa, which is the ratio of the original
        to the corrected Euclidean distance (equation 9 of Kale and Akkar).
        """
        mu_a = np.mean(obs)
        mu_y = np.mean(exp)
        b_1 = np.sum((obs - mu_a) * (exp - mu_y)) / np.sum((obs - mu_a) ** 2.)
        b_0 = mu_y - b_1 * mu_a
        y_c = exp - ((b_0 + b_1 * obs) - obs)
        de_orig = np.sqrt(np.sum((obs - exp) ** 2.))
        de_corr = np.sqrt(np.sum((obs - y_c) ** 2.))

        return de_orig / de_corr

    ### Stochastic Area (Sunny et al. 2021) functions
    def get_sto_wrt_imt(self, num_samples=1000):
        """
        Calculates the stochastic area values per GMPE for each IMT
        according to the Stochastic Area Ranking method of Sunny et
        al. (2021):
        
        Sunny, J., M. DeAngelis, and B. Edwards (2021). Ranking and Selection
        of Earthquake Ground Motion Models Using the Stochastic Area Metric,
        Seismol. Res. Lett. 93, 787–797, doi: 10.1785/0220210216
        """
        # Midpoint quantiles give deterministic model samples
        quantiles = norm.ppf((np.arange(num_samples) + 0.5) / num_samples)

        # Create store of values per gmm
        stoch_area_store = {gmpe: {} for gmpe in self.gmpe_list}

        # Iterate over the GMMs
        for gmpe in self.gmpe_list:
            stoch_area_wrt_imt = {}

            # Iterate over the IMTs
            for imtx in self.imts:
                obs, exp, std = self._get_stacked_values(gmpe, [imtx])

                # Take only the finite obs
                assert len(obs) == len(exp) == len(std)
                idx_f = np.isfinite(obs)
                obs, exp, std = obs[idx_f], exp[idx_f], std[idx_f]

                # Get the model distribution including total aleatory sigma
                model_samples = exp[:, None] + std[:, None] * quantiles

                # Integrate the absolute CDF difference over the full domain,
                # which is the mean difference between the sorted obs and samples
                # (each of the obs represents num_samples of the samples)
                sorted_samples = np.sort(model_samples, axis=None)
                stoch_area = np.mean(np.abs(
                    sorted_samples.reshape(model_samples.shape) - np.sort(obs)[:, None]))

                # Store the stoch area per imt for given gmm
                stoch_area_wrt_imt[imtx] = max(1E-09, stoch_area)

            # Store for given gmm
            stoch_area_store[gmpe] = stoch_area_wrt_imt

        # Add to residuals object
        self.stoch_areas_wrt_imt = stoch_area_store


class SingleStationAnalysis(object):
    """
    Residuals object for single station residual analysis.
    """
    def __init__(self, site_id_list, gmpe_list, imts):
        # Station sites are strings like 'MN-PDG', 'HL-KASA', ...
        self.site_ids = site_id_list
        if len(self.site_ids) < 1:
            raise ValueError('No sites meet record threshold for analysis.')
        # Copy the GMMs to avoid recursive issues with check_gsim_list 
        self.frozen_gmpe_list = copy.deepcopy(gmpe_list) 
        self.gmpe_list = check_gsim_list(gmpe_list)
        self.imts = imts
        self.normalise = True # Updated when computing the residuals
        self.site_residuals = []
        self.types = {gmpe: {imtx: get_residual_types(gmm) for imtx in self.imts}
                      for gmpe, gmm in self.gmpe_list.items()}

    @classmethod
    def from_toml(cls, site_id_list, filename):
        """
        Read in GMPEs and IMTs from .toml file.
        """
        return cls(site_id_list, *get_gmms_and_imts_from_toml(filename))

    def _get_event_terms(self, database, component, usable_periods_only,
                         nodal_plane_index):
        """
        Get the inter-event residuals (in natural-log units) of each event using
        the records of all of the stations in the database.
        """
        resid = Residuals(self.frozen_gmpe_list, self.imts)
        resid.compute_residuals(database,
                                nodal_plane_index=nodal_plane_index,
                                component=component,
                                normalise=False,
                                usable_periods_only=usable_periods_only)
        event_terms = {}
        for ctx in resid.contexts:
            event_terms[ctx["EventID"]] = terms = {gmpe: {} for gmpe in self.gmpe_list}
            for gmpe in self.gmpe_list:
                for imtx in self.imts:
                    if "Inter event" not in resid.types[gmpe][imtx]:
                        # GMPE has no inter-event term - skip
                        continue
                    inter = ctx["Residual"][gmpe][imtx]["Inter event"]
                    # Empty if no obs values for given IMT for the event
                    terms[gmpe][imtx] = inter[0] if len(inter) > 0 else np.nan

        return event_terms

    def get_site_residuals(self,
                           database,
                           component="Geometric",
                           normalise=True,
                           usable_periods_only=True,
                           nodal_plane_index=1):
        """
        Calculates the total, inter-event and within-event residuals for
        each site. The inter-event residuals are computed using the records
        of all of the stations in the database (i.e. not only those of the
        sites considered in the single station analysis).

        :param component: Component of the observed values (see
                          Residuals.compute_residuals).
        :param normalise: If True, divide total, inter-event and intra-event
                          residuals by their corresponding standard deviations.
                          If False, return all residuals in natural-log units.
                          The site-specific components of the intra-event
                          residual are always in natural-log units (see
                          station_residual_statistics).
        :param usable_periods_only: If True, leave out the SA values beyond the
                                    longest usable period of their record (see
                                    Residuals.compute_residuals).
        :param nodal_plane_index: 1 or 2 for the first or second nodal plane of
                                  each event, or 0 for the idealised dip and rake
                                  of its mechanism type
        """
        self.normalise = normalise
        self.site_residuals = []
        for metric in ["mean_deltaS2S", "phi_S2S", "phi_ss"]:
            self.__dict__.pop(metric, None) # Drop those of the previous residuals
        selector = SMRecordSelector(database)
        missing = [site for site in self.site_ids if site not in selector.site_ids]
        if missing:
            raise ValueError(f"The following sites are not within the database: "
                             f"{', '.join(missing)}")
        event_terms = self._get_event_terms(
            database, component, usable_periods_only, nodal_plane_index)
        for site_id in self.site_ids:
            site_db = selector.select_from_site_id(site_id, as_db=True)
            # Use a deep copied gmpe list to avoid recursive GMM instantiation
            # issues when using check_gsim_list within Residuals obj's init
            resid = Residuals(self.frozen_gmpe_list, self.imts)
            resid.compute_residuals(site_db,
                                    nodal_plane_index=nodal_plane_index,
                                    component=component,
                                    normalise=normalise,
                                    event_terms=event_terms,
                                    usable_periods_only=usable_periods_only)
            resid.site_analysis = {
                gmpe: {imtx: {} for imtx in self.imts} for gmpe in self.gmpe_list}
            self.site_residuals.append(resid)

    def station_residual_statistics(self, filename=None):
        """
        Get single-station residual statistics for each site.

        Equation numbers throughout this function and those called within refer to
        equations provided within Rodriguez-Marek et al. (2011) for the computation
        of the site-specific components of the intra-event residual.

        The site-specific components are always computed in natural-log units (as
        in the paper), so that phi_ss and phi_S2S can be combined with the sigma
        components of the GMPE.
        """
        for resid in self.site_residuals:
            for gmpe in self.gmpe_list:
                for imtx in self.imts:
                    residuals = resid.residuals[gmpe][imtx]
                    modelled = resid.modelled[gmpe][imtx]

                    # Store number events, total residuals, total (GMM) expected
                    n_events = len(residuals["Total"])
                    analysis = resid.site_analysis[gmpe][imtx]
                    analysis["events"] = n_events
                    analysis["Total"] = residuals["Total"]
                    analysis["Expected total"] = modelled["Total"]

                    if "Intra event" not in residuals:
                        # GMPE has no within-event term - skip
                        continue

                    # Store intra and inter residuals
                    analysis["Intra event"] = residuals["Intra event"]
                    analysis["Inter event"] = residuals["Inter event"]

                    # Get deltaW_es (i.e. the intra-event residuals in ln units)
                    deltaW_es = residuals["Intra event"]
                    if self.normalise:
                        deltaW_es = deltaW_es * modelled["Intra event"]

                    # Get deltaS2S_s (avg within-event for the station - eq 8)
                    # NOTE: the std of deltaS2S_s over the stations is phi_S2S
                    # NOTE: it is nan if no obs values for given IMT at the station
                    deltaS2S_s = np.mean(deltaW_es) if n_events > 0 else np.nan
                    
                    # Get deltaWS_es (within-site residual - eq 9)
                    deltaWS_es = deltaW_es - deltaS2S_s
                    
                    # Get phi_ss,s for given station (i.e. std of deltaWS_es- eq 11)
                    # NOTE: it is nan if there are less than two records
                    phi_ss_s = np.std(deltaWS_es, ddof=1) if n_events > 1 else np.nan
                    
                    # Store
                    analysis["deltaW_es"] = deltaW_es
                    analysis["deltaS2S_s"] = deltaS2S_s
                    analysis["deltaWS_es"] = deltaWS_es
                    analysis["phi_ss,s"] = phi_ss_s

                    # Get expected values too
                    analysis["Expected inter"] = modelled["Inter event"]
                    analysis["Expected intra"] = modelled["Intra event"]

        # Now can get station averaged values of (phi_ss and deltaS2S)
        self._get_station_averaged_values()

        # Export if required
        if filename:
            self._export_ssa_results(filename)

    def _has_intra_event(self, gmpe, imtx):
        """
        Return True if the sigma model of the GMPE has an intra-event component
        (i.e. the site-specific components can be computed).
        """
        return "Intra event" in self.types[gmpe][imtx]

    def _get_station_averaged_values(self):
        """
        Compute the station-averaged standard deviation of deltaWS_es
        (i.e. phi_ss, rather than phi_ss,s which is per station) AND
        the mean and standard deviation (i.e. phi_S2S) of deltaS2S_s
        over the stations. All are in natural-log units.
        """
        self.mean_deltaS2S, self.phi_S2S, self.phi_ss = [
            {gmpe: {imtx: {} for imtx in self.imts} for gmpe in self.gmpe_list}
            for _ in range(3)]
        for gmpe in self.gmpe_list:
            for imtx in self.imts:
                if not self._has_intra_event(gmpe, imtx):
                    warnings.warn(
                        f"GMPE {gmpe} does not have random effects residuals for {imtx}",
                        stacklevel=3)
                    continue

                # Return mean deltaS2S, stddev of deltaS2S (phi_S2S) and phi_ss
                st_averaged = self._compute_station_averaged_values(gmpe, imtx)
                self.mean_deltaS2S[gmpe][imtx] = st_averaged[0]
                self.phi_S2S[gmpe][imtx] = st_averaged[1]
                self.phi_ss[gmpe][imtx] = st_averaged[2]

    def _compute_station_averaged_values(self, gmpe, imtx):
        """
        Computes the following: 

            1) Mean deltaS2S_s w.r.t. all the stations
        
            2) Stddev of deltaS2S_s w.r.t. all the stations (phi_S2S)
            
            3) Compute station-averaged single-station standard deviation
               (phi_ss) using equation 10 of Rodriguez-Marek et al. (2011)
               
        NOTE: This function returns phi_ss (station-averaged) which is
        NOT phi_ss,s (per station) - the prior is computed assuming a
        homoskedastic model (see equation 10). The user is referred to
        pp. 1248 of Rodriguez-Marek et al. (2011) for more info.
        """
        # For each station collect deltaS2S_s and the num. events associated
        site_data = [resid.site_analysis[gmpe][imtx] for resid in self.site_residuals]
        deltaS2S_s = [data["deltaS2S_s"] for data in site_data]
        n_events = [data["events"] for data in site_data]
        numerator_sum = sum(np.sum(data["deltaWS_es"] ** 2) for data in site_data)

        # Compute mean deltaS2S_s (stations without obs values for IMT are nan)
        mean_deltaS2S = np.nanmean(deltaS2S_s)

        # Compute phi_S2S (stddev of deltaS2S_s amongst the stations).
        # Sample standard deviation (ddof=1) for consistency with phi_ss (eq 10)
        # and phi_ss,s (eq 11). The paper does not provide an equation for phi_S2S
        phi_S2S = np.nanstd(deltaS2S_s, ddof=1)

        # Compute station averaged phi_ss,s (eq 10) for given gmpe and imt
        phi_ss = np.sqrt(numerator_sum / (np.sum(n_events) - 1))

        return mean_deltaS2S, phi_S2S, phi_ss

    def _export_ssa_results(self, filename):
        """
        Export the results per station and then those averaged over the stations
        to a text file. All are in natural-log units.
        """
        lines = [f"Residuals: {get_residual_units(normalise=False)}"]

        # Results per station
        for gmpe in self.gmpe_list:
            lines.append(get_gmpe_str(gmpe))
            for imtx in self.imts:
                lines.append(imtx)
                if not self._has_intra_event(gmpe, imtx):
                    continue
                for site_id, resid in zip(self.site_ids, self.site_residuals):
                    data = resid.site_analysis[gmpe][imtx]
                    lines.append(f"Site ID, {site_id}, "
                                 f"deltaS2S_s, {data['deltaS2S_s']}, "
                                 f"phi_ss,s, {data['phi_ss,s']}, "
                                 f"Num Records, {data['events']}")

        # Results averaged over the stations
        lines.append("\nSSA RESULTS PER GMPE")
        for gmpe in self.gmpe_list:
            lines.append(get_gmpe_str(gmpe))
            for imtx in self.imts:
                if self._has_intra_event(gmpe, imtx):
                    phi_ss, deltaS2S, phi_S2S = [vals[gmpe][imtx] for vals in (
                        self.phi_ss, self.mean_deltaS2S, self.phi_S2S)]
                else:
                    phi_ss = deltaS2S = phi_S2S = (
                        'Sigma model of GMPE has no intra-event component')
                lines.append(f"{imtx}, "
                             f"phi_ss, {phi_ss}, "
                             f"mean deltaS2S_s, {deltaS2S}, "
                             f"phi_S2S, {phi_S2S}")

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")
