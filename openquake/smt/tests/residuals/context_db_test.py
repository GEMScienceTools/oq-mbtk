import numpy as np
import pytest
from numpy.testing import assert_array_equal
from openquake.hazardlib.contexts import simple_cmaker
from openquake.hazardlib.gsim.boore_2014 import BooreEtAl2014
from openquake.hazardlib.imt import from_string
from openquake.smt.residuals.context_db import ContextDB


@pytest.mark.parametrize('minimum_distance', [0.0, 5.0])
@pytest.mark.parametrize('imt', ['PGA', 'SA(1.0)'])
def test_record_context_matches_direct_gsim_evaluation(minimum_distance, imt):
    rjb = np.array([1.0, 10.0, 40.0])
    vs30 = np.array([300.0, 500.0, 760.0])
    ctx = ContextDB().create_context('event')['Ctx']
    ctx.mag, ctx.rake = 6.5, 0.0
    ctx.sids = np.arange(3, dtype=np.uint32)
    ctx.rjb, ctx.vs30 = rjb, vs30
    gsim = BooreEtAl2014()
    cmaker = simple_cmaker([gsim], [imt])
    cmaker.minimum_distance = minimum_distance
    reference = np.rec.fromarrays(
        [np.full(3, 6.5), np.zeros(3), np.maximum(rjb, minimum_distance), vs30],
        names='mag,rake,rjb,vs30')
    expected = np.zeros((4, 1, 3))
    gsim.compute(reference, [from_string(imt)], *expected)
    actual = cmaker.get_mean_stds([cmaker.recarray([ctx])])
    assert actual.shape == (4, 1, 1, 3)
    assert np.isfinite(actual).all()
    assert_array_equal(actual[:, 0], expected)
