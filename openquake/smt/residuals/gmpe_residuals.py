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
from scipy.stats import norm, wasserstein_distance

from openquake.hazardlib import imt, valid, nrml, contexts
from openquake.baselib.node import Node as N
from openquake.hazardlib.gsim_lt import GsimLogicTree

from openquake.smt.residuals.sm_database_selector import SMRecordSelector
from openquake.smt.utils import CMS_TO_GSEC, convert_accel_units, check_gsim_list


ALL_SIGMA = frozenset({'Inter event', 'Intra event', 'Total'})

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


def get_mean_stds(rup_ctx, gsim, imt):
    """
    :param rup_ctx: an event context with site and distance information
    :param gsim: a GSIM instance
    :param imt: an IMT string
    :return: an array of shape (4, N) with mean, sig, tau, phi vectors
    """
    cmaker = contexts.simple_cmaker([gsim], [imt])
    ctx = cmaker.recarray([rup_ctx])
    return cmaker.get_mean_stds([ctx])[:, 0, 0, :]  # (4, N)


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
            elif hasattr(gmpe_i, "gmpe_table"):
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

                # If mixed effects GMPE fix res_type order
                if gmpe_i.DEFINED_FOR_STANDARD_DEVIATION_TYPES == ALL_SIGMA:
                    self.types[gmpe][imtx] = ['Total', 'Inter event', 'Intra event']

                # For handling of GMPEs with total sigma only
                else:
                    self.types[gmpe][imtx] = list(
                        gmpe_i.DEFINED_FOR_STANDARD_DEVIATION_TYPES)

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
        # Read in toml file with dict of gmpes and subdict of imts
        config = toml.load(filename)

        # Parsing file with models
        gmpe_list = []
        for _, key in enumerate(config['models']):
            
            # Get toml representation of GMM
            gmm = get_gmm_from_toml(key, config)
            
            # Create valid gsim object
            gmpe_list.append(gmm)
            
        # Get imts    
        imts = config['imts']['imt_list']     
        
        return cls(gmpe_list, imts)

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
                          event_terms=None):
        """
        Calculate the residuals for a set of ground motion records

        :param ctx_database: a :class:`context_db.ContextDB`, i.e. a database of
            records capable of returning dicts of earthquake-based Contexts and
            observed IMTs.
            See e.g., :class:`openquake.smt.sm_database.GroundMotionDatabase`
            for an example
        :param nodal_plane_index: 1 or 2 for the first or second nodal plane of
                                  each event, or 0 for the idealised dip and rake
                                  of its mechanism type
        :param component: Horizontal component definition of the observed values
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
        """
        # Empty the stores and store if residuals are normalised or in ln units
        self._reset_stores()
        self.normalise = normalise

        # Build initial contexts with the observed values
        contexts = ctx_database.get_contexts(nodal_plane_index,
                                             self.imts,
                                             component)
        
        # Check at least one observed value per IMT (else raise an error)
        for im in self.imts:
            obs_check = []
            for ctx in contexts:
                obs = ctx["Observations"][im]
                if event_terms is not None:
                    # In SSA should be one rec per ev
                    # given computing res per station
                    assert len(obs) == 1
                obs_check.append(obs)
            obs_check = np.concatenate(obs_check)
            check = pd.notnull(obs_check)
            if len(check[check]) < 1 and event_terms is None:
                raise ValueError(f"All observed intensity measure "
                                 f"levels for {im} are empty - "
                                 f"no residuals can be computed "
                                 f"for {im}")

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
            context = self.get_exp_motions(context)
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

    def get_exp_motions(self, context):
        """
        Calculate the expected ground motions from the context.
        """
        # Get expected
        exp = {gmpe: {} for gmpe in self.gmpe_list}
        for gmpe in self.gmpe_list:
            exp[gmpe] = {imtx: {} for imtx in self.imts}
            for imtx in self.imts:
                gsim = self.gmpe_list[gmpe]
                # Get expected motions
                mean, *stddev = get_mean_stds(context["Ctx"], gsim, imtx)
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
                ctx_and_imt = {} # One df per imt and ctx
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
                    ctx_and_imt[par] = val

                # Into a dataframe and rename some columns
                ctx_df = pd.DataFrame(ctx_and_imt)
                ctx_df = ctx_df.rename(
                    columns={
                        "custom_site_id": "st_code",
                        "lons": "st_lon",
                        "lats": "st_lat",
                        "depths": "st_elevation"}
                        )

                # Store the DataFrame for the event
                store[f"{ctx['EventID']}_IMT={imtx}"] = ctx_df

        # Now write results for the event to a text file
        with open(out_fname, 'w') as f:
            for ev_imt, ev_imt_df in store.items():
                ev = ev_imt.split("IMT")[0][:-1]
                imtx = ev_imt.split("IMT=")[1]
                f.write(f"Event:{ev} IMT: {imtx} Residuals: {units}\n")
                f.write(ev_imt_df.to_string(index=False, float_format="%.8g"))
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

    ### EDR (Kale and Akkar 2013) functions
    def get_edr_values(self, bandwidth=0.01, multiplier=3.0):
        """
        Calculates the EDR values for each GMPE according to the Euclidean
        Distance Ranking method of Kale & Akkar (2013):

        Kale, O., and Akkar, S. (2013) "A New Procedure for Selecting and
        Ranking Ground Motion Predicion Equations (GMPEs): The Euclidean
        Distance-Based Ranking Method", Bulletin of the Seismological Society
        of America, 103(2A), 1069 - 1084.

        :param float bandwidth:
            Discretisation width

        :param float multiplier:
            "Multiplier of standard deviation (equation 8 of Kale and Akkar)
        """
        # Set store
        self.edr_values = {gmpe: {} for gmpe in self.gmpe_list}

        # Iterate over the GMMs
        for gmpe in self.gmpe_list:
            
            # Set empty arrays
            obs = np.array([], dtype=float)
            exp = np.array([], dtype=float)
            std = np.array([], dtype=float)

            # Stack over the IMTs
            for imtx in self.imts:
                for context in self.contexts:
                    keep = context["Retained"][imtx]
                    obs = np.hstack([obs, np.log(context["Observations"][imtx][keep])])
                    exp = np.hstack([exp, context["Expected"][gmpe][imtx]["Mean"]])
                    std = np.hstack([std, context["Expected"][gmpe][imtx]["Total"]])

            # Now compute EDR
            results = self._compute_edr(obs, exp, std, bandwidth, multiplier)

            # Store
            self.edr_values[gmpe]["MDE Norm"] = results[0]
            self.edr_values[gmpe]["sqrt Kappa"] = results[1]
            self.edr_values[gmpe]["EDR"] = results[2]

    def get_edr_wrt_imt(self, bandwidth=0.01, multiplier=3.0):
        """
        Calculates the EDR values for each GMPE but per IMT instead.

        :param float bandwidth:
            Discretisation width

        :param float multiplier:
            "Multiplier of standard deviation (equation 8 of Kale and Akkar)
        """
        # Set store
        self.edr_values_wrt_imt = {gmpe: {key: {
            imtx: None for imtx in self.imts} for key in [
                "MDE Norm", "sqrt Kappa", "EDR"]} for gmpe in self.gmpe_list}

        # Iterate over the GMMs
        for gmpe in self.gmpe_list:

            # Iterate over IMTs
            for imtx in self.imts:
                obs = np.array([], dtype=float)
                exp = np.array([], dtype=float)
                std = np.array([], dtype=float)
                for context in self.contexts:
                    keep = context["Retained"][imtx]
                    obs_stack = np.log(context["Observations"][imtx][keep])
                    obs = np.hstack([obs, obs_stack])
                    exp = np.hstack([exp, context["Expected"][gmpe][imtx]["Mean"]])
                    std = np.hstack([std, context["Expected"][gmpe][imtx]["Total"]])
               
                # Compute EDR for given IMT
                results = self._compute_edr(obs, exp, std, bandwidth, multiplier)
                
                # Store
                self.edr_values_wrt_imt[gmpe]["MDE Norm"][imtx] = results[0]
                self.edr_values_wrt_imt[gmpe]["sqrt Kappa"][imtx]= results[1]
                self.edr_values_wrt_imt[gmpe]["EDR"][imtx] = results[2]
    
    def _compute_edr(self, obs, exp, std, bandwidth=0.01, multiplier=3.0):
        """
        Calculate the Euclidean Distanced-Based Rank for a set of
        observed and expected values from a particular GMPE.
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
        for iloc in range(0, num_d):
            d_val = (min_d + (float(iloc) * bandwidth)) * np.ones(nvals)
            d_1 = d_val - min_d
            d_2 = d_val + min_d
            p_1 = norm.cdf((d_1 - mu_d) / std) - norm.cdf((-d_1 - mu_d) / std)
            p_2 = norm.cdf((d_2 - mu_d) / std) - norm.cdf((-d_2 - mu_d) / std)
            mde += (p_2 - p_1) * d_val
        inv_n = 1.0 / float(nvals)
        mde_norm = np.sqrt(inv_n * np.sum(mde ** 2.))
        edr = np.sqrt(kappa * inv_n * np.sum(mde ** 2.))

        return mde_norm, np.sqrt(kappa), edr                

    def _get_edr_kappa(self, obs, exp):
        """
        Returns the correction factor kappa.
        """
        mu_a = np.mean(obs)
        mu_y = np.mean(exp)
        b_1 = np.sum((obs - mu_a) * (exp - mu_y)) / np.sum((obs - mu_a) ** 2.)
        b_0 = mu_y - b_1 * mu_a
        y_c = exp - ((b_0 + b_1 * obs) - obs)
        de_orig = np.sum((obs - exp) ** 2.)
        de_corr = np.sum((obs - y_c) ** 2.)
        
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
                # Stack values
                observed, expected, sigmas = [], [], []
                for context in self.contexts:
                    keep = context["Retained"][imtx]
                    values = context["Observations"][imtx][keep]
                    observed.append(np.log(values))
                    model = context["Expected"][gmpe][imtx]
                    expected.append(model["Mean"])
                    sigmas.append(model["Total"])
                obs = np.concatenate(observed)
                exp = np.concatenate(expected)
                std = np.concatenate(sigmas)

                # Take only the finite obs
                assert len(obs) == len(exp) == len(std)
                idx_f = np.isfinite(obs)
                obs, exp, std = obs[idx_f], exp[idx_f], std[idx_f]

                # Get the model distribution including total aleatory sigma
                model_samples = exp[:, None] + std[:, None] * quantiles

                # Integrate the absolute CDF difference over the full domain
                stoch_area = wasserstein_distance(obs, model_samples.ravel())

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
        # we sort them lexicographically since the order they are
        # stored in the database is unspecified
        self.site_ids = site_id_list
        if len(self.site_ids) < 1:
            raise ValueError('No sites meet record threshold for analysis.')
        # Copy the GMMs to avoid recursive issues with check_gsim_list 
        self.frozen_gmpe_list = copy.deepcopy(gmpe_list) 
        self.gmpe_list = check_gsim_list(gmpe_list)
        self.imts = imts
        self.normalise = True # Updated when computing the residuals
        self.site_residuals = []
        self.types = {gmpe: {} for gmpe in self.gmpe_list}
        for gmpe in self.gmpe_list:
            gmpe_i = self.gmpe_list[gmpe]
            for imtx in self.imts:
                self.types[gmpe][imtx] = []
                if gmpe_i.DEFINED_FOR_STANDARD_DEVIATION_TYPES == ALL_SIGMA:
                    for res_type in ['Total','Inter event', 'Intra event']:
                        self.types[gmpe][imtx].append(res_type)
                else:
                    for res_type in (
                        gmpe_i.DEFINED_FOR_STANDARD_DEVIATION_TYPES):
                        self.types[gmpe][imtx].append(res_type)
                        
    @classmethod
    def from_toml(cls, site_id_list, filename):
        """
        Read in GMPEs and IMTs from .toml file.
        """
        # Read in toml file with dict of GMPEs and subdict of IMTs
        config = toml.load(filename)
             
        # Parsing file with models
        gmpe_list = []
        for _, key in enumerate(config['models']):
            
            # Get toml representation of GMM
            gmm = get_gmm_from_toml(key, config)

            # Create valid gsim object
            gmpe_list.append(gmm)
            
        # Get imts    
        imts = config['imts']['imt_list']  

        return cls(site_id_list, gmpe_list, imts)

    def _get_event_terms(self, database, component):
        """
        Get the inter-event residuals (in natural-log units) of each event using
        the records of all of the stations in the database.
        """
        resid = Residuals(self.frozen_gmpe_list, self.imts)
        resid.compute_residuals(database, component=component, normalise=False)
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

    def get_site_residuals(self, database, component="Geometric", normalise=True):
        """
        Calculates the total, inter-event and within-event residuals for
        each site. The inter-event residuals are computed using the records
        of all of the stations in the database (i.e. not only those of the
        sites considered in the single station analysis).

        :param normalise: If True, divide total, inter-event and intra-event
                          residuals by their corresponding standard deviations.
                          If False, return all residuals in natural-log units.
                          The site-specific components of the intra-event
                          residual are always in natural-log units (see
                          station_residual_statistics).
        """
        self.normalise = normalise
        self.site_residuals = []
        event_terms = self._get_event_terms(database, component)
        for site_id in self.site_ids:
            selector = SMRecordSelector(database)
            site_db = selector.select_from_site_id(site_id, as_db=True)
            # Use a deep copied gmpe list to avoid recursive GMM instantiation
            # issues when using check_gsim_list within Residuals obj's init
            resid = Residuals(self.frozen_gmpe_list, self.imts)
            resid.compute_residuals(site_db,
                                    component=component,
                                    normalise=normalise,
                                    event_terms=event_terms)
            setattr(
                resid,
                "site_analysis",
                {gmpe: {imtx: {} for imtx in self.imts} for gmpe in self.gmpe_list}
                )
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
        output_resid = []
        for t_resid in self.site_residuals:
            resid = copy.deepcopy(t_resid)
            for gmpe in self.gmpe_list:
                for imtx in self.imts:

                    # Get number events, total residuals, total (GMM) expected
                    n_events = len(t_resid.residuals[gmpe][imtx]["Total"])
                    total_res = np.copy(t_resid.residuals[gmpe][imtx]["Total"])
                    total_exp = np.copy(t_resid.modelled[gmpe][imtx]["Total"])

                    # Store
                    resid.site_analysis[gmpe][imtx]["events"] = n_events
                    resid.site_analysis[gmpe][imtx]["Total"] = total_res
                    resid.site_analysis[gmpe][imtx]["Expected total"] = total_exp
                    
                    if not "Intra event" in t_resid.residuals[gmpe][imtx]:
                        # GMPE has no within-event term - skip
                        continue

                    # Get deep copy of intra and inter residuals
                    resid.site_analysis[gmpe][imtx]["Intra event"] = np.copy(
                        t_resid.residuals[gmpe][imtx]["Intra event"])
                    resid.site_analysis[gmpe][imtx]["Inter event"] = np.copy(
                        t_resid.residuals[gmpe][imtx]["Inter event"])

                    # Get deltaW_es (i.e. the intra-event residuals in ln units)
                    deltaW_es = np.copy(t_resid.residuals[gmpe][imtx]["Intra event"])
                    if self.normalise:
                        deltaW_es *= t_resid.modelled[gmpe][imtx]["Intra event"]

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
                    resid.site_analysis[gmpe][imtx]["deltaW_es"] = deltaW_es
                    resid.site_analysis[gmpe][imtx]["deltaS2S_s"] = deltaS2S_s
                    resid.site_analysis[gmpe][imtx]["deltaWS_es"] = deltaWS_es
                    resid.site_analysis[gmpe][imtx]["phi_ss,s"] = phi_ss_s
                    
                    # Get expected values too
                    resid.site_analysis[gmpe][imtx]["Expected inter"] =\
                        np.copy(t_resid.modelled[gmpe][imtx]["Inter event"])
                    resid.site_analysis[gmpe][imtx]["Expected intra"] =\
                        np.copy(t_resid.modelled[gmpe][imtx]["Intra event"])
            
            # Store
            output_resid.append(resid)
        
        # Update
        self.site_residuals = output_resid

        # Now can get station averaged values of (phi_ss and deltaS2S)
        self._get_station_averaged_values(filename)

    def _get_station_averaged_values(self, filename=None):
        """
        Compute the station-averaged standard deviation of deltaWS_es
        (i.e. phi_ss, rather than phi_ss,s which is per station) AND
        the mean and standard deviation (i.e. phi_S2S) of deltaS2S_s
        over the stations. All are in natural-log units.
        """
        fid = open(filename, "w") if filename else None
        if fid is not None:
            print(f"Residuals: {get_residual_units(normalise=False)}", file=fid)
        self.mean_deltaS2S = {
            gmpe: {imtx: {} for imtx in self.imts} for gmpe in self.gmpe_list}
        self.phi_S2S = {
            gmpe: {imtx: {} for imtx in self.imts} for gmpe in self.gmpe_list}
        self.phi_ss = {
            gmpe: {imtx: {} for imtx in self.imts} for gmpe in self.gmpe_list}

        for gmpe in self.gmpe_list:
            if fid is not None:
                print(get_gmpe_str(gmpe), file=fid)

            for imtx in self.imts:
                if fid is not None:
                    print(imtx, file=fid)

                if "Intra event" not in self.site_residuals[0].site_analysis[gmpe][imtx]:
                    warnings.warn(
                        f"GMPE {gmpe} does not have random effects residuals for {imtx}",
                        stacklevel=10,
                    )
                    continue
                
                # Return mean deltaS2S, stddev of deltaS2S (phi_S2S) and phi_ss
                st_averaged = self._compute_station_averaged_values(gmpe, imtx, fid)
                self.mean_deltaS2S[gmpe][imtx] = st_averaged[0]
                self.phi_S2S[gmpe][imtx] = st_averaged[1]
                self.phi_ss[gmpe][imtx] = st_averaged[2]

        if fid is not None:
            # Print the rest of the results to file
            self._print_ssa_results(fid, self.mean_deltaS2S, self.phi_ss, self.phi_S2S)
            fid.close()

    def _compute_station_averaged_values(self, gmpe, imtx, fid):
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
        # Set some stores
        deltaS2S_s, n_events = [], []

        # For each station collect deltaS2S_s and the num. events associated
        numerator_sum = 0.0
        for iloc, resid in enumerate(self.site_residuals):
            site_data = resid.site_analysis[gmpe][imtx]
            deltaS2S_s.append(site_data["deltaS2S_s"])
            n_events.append(site_data["events"])
            numerator_sum += np.sum(site_data["deltaWS_es"] ** 2)
            if fid is not None:
                print(
                    f"Site ID, {list(self.site_ids)[iloc]}, "
                    f"deltaS2S_s, {site_data['deltaS2S_s']}, "
                    f"phi_ss,s, {site_data['phi_ss,s']}, "
                    f"Num Records, {site_data['events']}",
                    file=fid
                )

        # Compute mean deltaS2S_s (stations without obs values for IMT are nan)
        mean_deltaS2S = np.nanmean(deltaS2S_s)

        # Compute phi_S2S (stddev of deltaS2S_s amongst the stations).
        # Sample standard deviation (ddof=1) for consistency with phi_ss (eq 10)
        # and phi_ss,s (eq 11). The paper does not provide an equation for phi_S2S
        phi_S2S = np.nanstd(deltaS2S_s, ddof=1)

        # Compute station averaged phi_ss,s (eq 10) for given gmpe and imt
        phi_ss = np.sqrt(numerator_sum / (np.sum(n_events) - 1))

        return mean_deltaS2S, phi_S2S, phi_ss

    def _print_ssa_results(self, fid, mean_deltaS2S, phi_ss, phi_S2S):
        """
        Print SSA results to the file.
        """
        ni = 'Sigma model of GMPE has no intra-event component'
        print("\nSSA RESULTS PER GMPE", file=fid)
        for gmpe in self.gmpe_list:
            gmm_str = get_gmpe_str(gmpe)
            gmm_sigmas = self.gmpe_list[gmpe].DEFINED_FOR_STANDARD_DEVIATION_TYPES
            print(gmm_str, file=fid)
            for imtx in self.imts:
                p_data = (
                    imtx,
                    phi_ss[gmpe][imtx],
                    mean_deltaS2S[gmpe][imtx],
                    phi_S2S[gmpe][imtx],
                ) if gmm_sigmas == ALL_SIGMA else (imtx, ni, ni, ni)
                print(
                    f"{p_data[0]}, "
                    f"phi_ss, {p_data[1]}, "
                    f"deltaS2S, {p_data[2]}, "
                    f"phi_S2S, {p_data[3]}",
                    file=fid
                    )
