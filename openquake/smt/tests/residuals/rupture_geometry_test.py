import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from openquake.hazardlib.contexts import simple_cmaker
from openquake.hazardlib.gsim.abrahamson_2014 import AbrahamsonEtAl2014
from openquake.smt.residuals.gmpe_residuals import get_mean_stds
from openquake.smt.residuals.parsers.base_database_parser import get_im_columns
from openquake.smt.residuals.parsers.gem_flatfile_parser import GEMFlatfileParser
from openquake.smt.residuals.sm_database import GroundMotionDatabase


@pytest.fixture
def gem_record():
    # The first GEM record has supplied dimensions and no distances.
    path = Path(__file__).parent / 'parsers/data/gem_flatfile_test_file.csv'
    with path.open() as f:
        row = next(csv.DictReader(f))
    return GEMFlatfileParser('test', 'test', str(path))._parse_record(
        row, get_im_columns(row))


def test_gem_distances(gem_record):
    db = GroundMotionDatabase('test', 'test', records=[gem_record])
    ctx = db.get_contexts()[0]['Ctx']
    assert_allclose([ctx.rrup[0], ctx.rjb[0], ctx.rx[0], ctx.ry0[0]],
                    [22.383, 22.241, -0.232, 22.222], atol=0.01)


def test_dipping_rupture(gem_record):
    event = gem_record.event
    event.magnitude.value = 6.5
    event.longitude, event.latitude, event.depth = 15., 40., 7.
    event.mechanism.nodal_planes.nodal_plane_1 = dict(
        strike=0., dip=30., rake=90.)
    event.rupture.length, event.rupture.width = 40., 24.
    site = gem_record.site
    site.longitude, site.latitude, site.altitude = 14.92, 40., 0.
    site.vs30, site.vs30_measured = 760., True
    north = deepcopy(gem_record)
    north.site.longitude, north.site.latitude = 15., 40.16
    db = GroundMotionDatabase('test', 'test', records=[gem_record, north])
    ctx = db.get_contexts()[0]['Ctx']
    assert_allclose(ctx.ztor, 1.)
    assert_allclose(db.get_rup(ctx).surface.corner_depths, [1., 1., 13., 13.])
    # Both sites lie on the hanging wall, inside the surface projection.
    assert_allclose(ctx.rx, [3.578, 10.368], atol=0.01)
    assert_allclose(ctx.ry0, [0., 0.])
    mean = get_mean_stds(ctx, simple_cmaker([AbrahamsonEtAl2014()], ['PGA']))[0, 0]
    assert_allclose(np.exp(mean), [0.59689, 0.55124], atol=0.001)


@pytest.mark.parametrize('trt, length, width, expected', [
    ('crustal', None, 24., (48., 24.)),
    ('crustal', 40., None, (40., 10.952)),
    ('stable', None, None, (21.904, 10.952)),
    ('int', None, None, (50.756, 10.151)),
    ('slab', None, None, (42.607, 8.521)),
    ('unknown', 0., np.nan, (26.826, 8.942)),
])
def test_dimension_fallback(gem_record, trt, length, width, expected):
    event = gem_record.event
    event.magnitude.value = 6.5
    event.tectonic_region = trt
    event.mechanism.nodal_planes.nodal_plane_1['rake'] = 90.
    event.rupture.length, event.rupture.width = length, width
    event.rupture.ztor = 0.
    db = GroundMotionDatabase('test', 'test', records=[gem_record])
    ctx = db.get_contexts()[0]['Ctx']
    surface = db.get_rup(ctx).surface
    assert ctx.ztor == 0.
    assert_allclose(ctx.width, expected[1], atol=0.001)
    # The engine measures the rectangle in Cartesian coordinates at depth.
    assert_allclose([surface.length, surface.width], expected, rtol=0.003)


def test_supplied_distances(gem_record):
    dist = gem_record.distance
    dist.rrup, dist.rjb, dist.r_x = 11.4, 0., -1.6
    db = GroundMotionDatabase('test', 'test', records=[gem_record])
    ctx = db.get_contexts()[0]['Ctx']
    assert (ctx.rrup[0], ctx.rjb[0], ctx.rx[0]) == (11.4, 0., -1.6)
    assert_allclose(ctx.ry0, 22.222, atol=0.01)
