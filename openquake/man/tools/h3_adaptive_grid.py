# -*- coding: utf-8 -*-
# vim: tabstop=4 shiftwidth=4 softtabstop=4
#
# Copyright (C) 2014-2026 GEM Foundation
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
Adaptive H3 gridding for point data.

Takes a CSV or DataFrame of lon/lat points and places each one in an H3
cell. Where points cluster, smaller cells are used. The returned object
holds the labelled points, a per-cell summary table, and a .plot()
method for drawing the grid as hexagons.
"""
from dataclasses import dataclass
from typing import Callable, Optional, Union

import h3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon


def _validate_ladder(resolutions, thresholds):
    """
    Check the resolutions and thresholds line up and make sense.
    """
    if len(resolutions) < 1:
        raise ValueError("resolutions must contain at least one entry")
    if len(thresholds) != len(resolutions) - 1:
        raise ValueError("thresholds must have length len(resolutions) - 1")
    for a, b in zip(resolutions, resolutions[1:]):
        if b <= a:
            raise ValueError("resolutions must be strictly increasing")


def _densify_level(result, lat_col, lon_col, this_res, next_res, threshold):
    """
    Move rows into a smaller cell when enough of them fall inside it.
    Edits result in place.
    """
    at_this = result["h3_cell"].apply(
        lambda c, r=this_res: h3.get_resolution(c) == r)
    if not at_this.any():
        return
    idx = result.index[at_this]
    children = pd.Series(
        [h3.latlng_to_cell(lat, lon, next_res)
         for lat, lon in zip(result.loc[idx, lat_col],
                             result.loc[idx, lon_col])],
        index=idx)
    counts = children.value_counts()
    dense = set(counts.index[counts >= threshold])
    move = children.isin(dense)
    result.loc[move[move].index, "h3_cell"] = children[move].values


def assign_adaptive_h3_cells(df, lat_col, lon_col, resolutions, thresholds):
    """
    Return a copy of df with an h3_cell column holding each row's cell ID.

    Every row starts in a big cell. Where many rows share a smaller cell
    inside it, they move into the smaller one. resolutions lists the sizes
    to try (biggest first); thresholds says how many rows are needed to
    trigger each step.
    """
    resolutions = tuple(int(r) for r in resolutions)
    thresholds = tuple(int(t) for t in thresholds)
    _validate_ladder(resolutions, thresholds)
    for column in (lat_col, lon_col):
        if column not in df.columns:
            raise ValueError(f"{column!r} not in input columns")

    result = df.copy()
    lats = result[lat_col].to_numpy(dtype=float)
    lons = result[lon_col].to_numpy(dtype=float)
    if not np.all(np.isfinite(lats) & np.isfinite(lons)):
        raise ValueError("lat/lon must be finite")

    result["h3_cell"] = [h3.latlng_to_cell(lat, lon, resolutions[0])
                         for lat, lon in zip(lats, lons)]
    for level, threshold in enumerate(thresholds):
        _densify_level(result, lat_col, lon_col,
                       resolutions[level], resolutions[level + 1], threshold)
    return result


def summarize_cells(points, value_col=None, aggfunc="max"):
    """
    Return one row per cell with its id, centre, resolution and point count.

    If value_col is given, also summarise that column per cell. aggfunc
    picks how to combine the values: 'max', 'min', 'mean', 'median', 'sum',
    'count', 'std', 'var', 'first' or 'last'.
    """
    if "h3_cell" not in points.columns:
        raise ValueError("points must have an 'h3_cell' column")
    if value_col is not None and value_col not in points.columns:
        raise ValueError(f"{value_col!r} not in points columns")
    rows = []
    for cell, group in points.groupby("h3_cell", sort=False):
        lat, lon = h3.cell_to_latlng(cell)
        row = {
            "cell_id": cell,
            "cell_lat": float(lat),
            "cell_lon": float(lon),
            "resolution": int(h3.get_resolution(cell)),
            "n_points": int(len(group)),
        }
        if value_col is not None:
            row["value"] = group[value_col].agg(aggfunc)
        rows.append(row)
    return pd.DataFrame(rows)


def _hex_patch(cell):
    """
    Matplotlib polygon tracing one H3 cell boundary.
    """
    boundary = h3.cell_to_boundary(cell)
    coords = [(lon, lat) for lat, lon in boundary]
    coords.append(coords[0])
    return MplPolygon(coords, closed=True)


@dataclass
class H3AdaptiveGrid:
    """
    What build_h3_grid gives back: the input points labelled with their
    cell, a per-cell summary table, a record of the settings used, and a
    .plot() method to draw the grid.
    """
    points: pd.DataFrame
    cells: pd.DataFrame
    resolutions: tuple
    thresholds: tuple
    lat_col: str
    lon_col: str
    value_col: Optional[str] = None
    agg: Optional[Union[str, Callable]] = None

    def plot(self, ax=None, cmap="viridis", value_col=None,
             edgecolor="k", linewidth=0.3, label=None, title=None, pad=2.0,
             background=None, background_style=None):
        """
        Draw each cell as a hexagon, coloured by value_col, and return the
        matplotlib axes.

        If value_col is not given, colour by the number of points per cell.
        pad is how far to extend the axes beyond the points, in degrees.
        background is an optional GeoDataFrame or GeoSeries whose boundary
        is drawn over the cells (e.g. the SAM country outline);
        background_style is a dict of matplotlib line kwargs overriding the
        defaults {"color": "grey", "linewidth": 0.5}.
        """
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 8))
        if value_col is None:
            value_col = "n_points"
        if value_col not in self.cells.columns:
            raise ValueError(f"{value_col!r} not in cells columns")

        patches = [_hex_patch(cell) for cell in self.cells["cell_id"]]
        pc = PatchCollection(patches, cmap=cmap,
                             edgecolors=edgecolor, linewidths=linewidth)
        pc.set_array(self.cells[value_col].to_numpy(dtype=float))
        ax.add_collection(pc)

        lats = self.points[self.lat_col].to_numpy(dtype=float)
        lons = self.points[self.lon_col].to_numpy(dtype=float)
        ax.set_xlim(lons.min() - pad, lons.max() + pad)
        ax.set_ylim(lats.min() - pad, lats.max() + pad)
        if background is not None:
            style = {"color": "grey", "linewidth": 0.5}
            if background_style:
                style.update(background_style)
            background.boundary.plot(ax=ax, **style)
            ax.set_xlim(lons.min() - pad, lons.max() + pad)
            ax.set_ylim(lats.min() - pad, lats.max() + pad)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        if title is not None:
            ax.set_title(title)
        cbar = ax.figure.colorbar(pc, ax=ax, shrink=0.7)
        cbar.set_label(label or value_col)
        return ax


def build_h3_grid(data, lat_col="lat", lon_col="lon", *,
                  resolutions=(2, 3, 4), thresholds=(10, 15),
                  value_col=None, agg="max", **read_csv_kwargs):
    """
    Build an adaptive H3 grid from a CSV file path or a DataFrame.

    :param data: path to a CSV, or an existing DataFrame of points.

    :param lat_col: name of the latitude column.

    :param lon_col: name of the longitude column.
    :param resolutions: H3 resolutions to try, from biggest cell to smallest.

    :param thresholds: how many points are needed in a smaller cell before
        rows move into it; needs one entry fewer than resolutions.

    :param value_col: column to summarise per cell (e.g. "Mw"). Skipped if None.

    :param agg: how to combine the values in value_col: 'max' (default),
        'min', 'mean', 'median', 'sum', 'count', 'std', 'var', 'first' or
        'last'.

    :param read_csv_kwargs: any extra keyword arguments are passed to
        pandas.read_csv when data is a CSV path.

    :returns: an H3AdaptiveGrid.
    """
    df = (data if isinstance(data, pd.DataFrame)
          else pd.read_csv(data, **read_csv_kwargs))
    points = assign_adaptive_h3_cells(df, lat_col, lon_col,
                                      resolutions, thresholds)
    cells = summarize_cells(points, value_col=value_col, aggfunc=agg)
    return H3AdaptiveGrid(points=points, cells=cells,
                          resolutions=tuple(resolutions),
                          thresholds=tuple(thresholds),
                          lat_col=lat_col, lon_col=lon_col,
                          value_col=value_col, agg=agg)
