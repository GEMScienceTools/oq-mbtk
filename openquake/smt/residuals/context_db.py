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
Module defining the interface of a Context Database (ContextDB), a database of
data capable of yielding Contexts and Observations suitable for Residual analysis
"""
from types import SimpleNamespace

import numpy as np


class _RecordContext(SimpleNamespace):
    # ContextMaker.recarray uses length and keyed distance access.
    src_id = 0
    rup_id = 0

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, name):
        return getattr(self, name)

    def __setitem__(self, name, value):
        setattr(self, name, value)


class ContextDB:
    """
    This abstract-like class represents a database (DB) of data capable of
    yielding Contexts and Observations suitable for residual analysis (see
    argument `ctx_database` of :meth:`gmpe_residuals.Residuals.compute_residuals`).

    NOTE: The missing distance metrics from a record within the database object
    are computed by OQ using the constructed finite rupture (i.e. the distances
    in the admitted flatfile/ground-motion database are used by default).

    Concrete subclasses of `ContextDB` must implement three methods (e.g.
    :class:`openquake.smt.residuals.sm_database.GroundMotionDatabase`):
     - get_event_and_records(self)
     - update_context(self, ctx, records, nodal_plane_index=1)
     - get_observations(self, imts, records, component="Geometric")
       (which is called only if `imts` is given in :meth:`self.get_contexts`, and
       returns a dict with the array of the values of the records for each IMT)
    """
    sites_context_attrs = ('custom_site_id',
                           'vs30',
                           'lons',
                           'lats',
                           'depths',
                           'vs30measured',
                           'z1pt0',
                           'z2pt5',
                           'backarc',
                           'region',
                           'slope')

    def get_contexts(self, nodal_plane_index=1, imts=None,
                     component="Geometric"):
        """
        Return a list of Contexts. Each Context is a `dict` with
        earthquake, sites and distances information (`dict["Ctx"]`)
        and optionally arrays of observed IMT values (`dict["Observations"]`).
        See `create_context` for details.

        This is the only method required by
        :meth:`gmpe_residuals.Residuals.compute_residuals`
        and should only be overridden in very specific circumstances.
        """
        compute_observations = imts is not None and len(imts)
        ctxs = []
        for evt_id, records in self.get_event_and_records():
            dic = self.create_context(evt_id, imts)
            ctx = dic['Ctx']
            self.update_context(ctx, records, nodal_plane_index)
            if compute_observations:
                observations = self.get_observations(imts, records, component)
                for imtx, values in observations.items():
                    dic["Observations"][imtx] = values
                    # Values must be above 0 because the residuals use ln units
                    dic["Retained"][imtx] = np.flatnonzero(values > 0)
                dic["Num. Sites"] = len(records)
                dic["Longest Period"] = np.array(
                    [rec.average_lup or np.inf for rec in records])
            ctx.sids = np.arange(len(records), dtype=np.uint32)
            ctx.custom_site_id = [rec.site.id for rec in records]
            ctxs.append(dic)
        return ctxs

    def create_context(self, evt_id, imts=None):
        """
        Create a new Context `dict`. Objects of this type will be yielded
        by `get_contexts`.

        :param evt_id: the earthquake id (e.g. int, or str)
        :param imts: a list of strings denoting the IMTs to be included in the
            context. If missing or None, the returned dict **will NOT** have
            the keys "Observations", "Retained", "Num. Sites" and "Longest Period"

        :return: the dict with keys:
            ```
            {
            'EventID': evt_id,
            'Ctx': a new context for this event
            'Observations': dict[str, None] # (array of the observed values of the
                                            # records, set in `get_contexts`)
            'Retained': dict[str, None] # (indices of the records with a value
                                        # above zero, set in `get_contexts`)
            'Num. Sites': 0,
            'Longest Period': [] # (longest usable period of each record in s, inf
                                 # if not available, set in `get_contexts`)
            }
            ```
            NOTE: Remember 'Observations', 'Retained', 'Num. Sites' and 'Longest
            Period' are missing if `imts` is missing, None or an empty sequence.
        """
        dic = {'EventID': evt_id, 'Ctx': _RecordContext()}
        if imts is not None and len(imts):
            dic["Observations"] = {imt: None for imt in imts}
            dic["Retained"] = {imt: None for imt in imts}
            dic["Num. Sites"] = 0
            dic["Longest Period"] = []
        return dic
