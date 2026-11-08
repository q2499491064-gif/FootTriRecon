"""measure_foot with the opt-in bottom-open rules (spec v2.5, 6.2a): `footprint=` (ink branch) and `open_bottom='auto'` (z_arch fallback)."""
import numpy as np
import pytest

from measurement.foot_measure import measure_foot
from measurement.ink_section import Footprint
from measurement.synthetic_foot import make_foot

GIRTHS = ('BG', 'IG', 'IG_GB')


def open_bottom(V, F, nz=-0.7):
    """Delete the faces that look down (n_z < nz): the sole of a scan that never saw the plantar side (`make_foot(closed=False)` removes only a handful of faces)."""
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return F[n[:, 2] >= nz]


@pytest.fixture(scope='module')
def feet():
    Vc, Fc = make_foot(1.5)
    Fo = open_bottom(Vc, Fc)
    return Vc, Fc, Vc, Fo, measure_foot(Vc, Fc), measure_foot(Vc, Fo)


def test_default_call_is_untouched(feet):
    Vc, Fc, Vo, Fo, mc, mo = feet
    assert 'open_bottom' not in mc and 'open_bottom' not in mo
    m2 = measure_foot(Vo, Fo, open_bottom=None, open_params=None)
    assert all(m2[k] == mo[k] for k in GIRTHS) and m2['qc']['flags'] == mo['qc']['flags']


def test_closed_mesh_is_untouched_with_either_option(feet):
    Vc, Fc, Vo, Fo, mc, mo = feet
    fp = Footprint.from_mesh_contact(Vc, Fc, 1.0)
    for kw in (dict(open_bottom='auto'), dict(footprint=fp)):
        m = measure_foot(Vc, Fc, **kw)
        assert not m['open_bottom']['mesh_open_bottom'] and all(m[k] == mc[k] for k in GIRTHS)
    assert 'footprint_ignored_closed_mesh' in measure_foot(Vc, Fc, footprint=fp)['qc']['flags']


def test_open_mesh_with_ink_footprint(feet):
    Vc, Fc, Vo, Fo, mc, mo = feet
    fp = Footprint.from_mesh_contact(Vc, Fc, 1.0)
    m = measure_foot(Vo, Fo, footprint=fp)
    ob = m['open_bottom']
    assert ob['mesh_open_bottom'] and ob['footprint_source'] == 'ink' and ob['rule'] == 'ink' and 'mesh_open_bottom' in m['qc']['flags']
    assert set(ob['sigma']) == set(GIRTHS) and ob['sigma']['IG'] == 1.0 and ob['sigma']['BG'] == 0.2
    for k in GIRTHS:
        assert ob['girth_rim'][k] == mo[k]                                  # the v2.4 value of the open mesh
        assert abs(m[k] - mc[k]) <= abs(mo[k] - mc[k]) + 1e-9               # open + ink is no farther from the closed mesh than the open mesh by v2.4 (this opening, n_z < -0.7, cuts 8 mm high: not realistic)
    assert abs(m['BG'] - mc['BG']) < abs(mo['BG'] - mc['BG']) - 3.0
    assert m['FL'] == mo['FL'] and m['FW'] == mo['FW'] and m['IH'] == mo['IH']


def test_open_mesh_fallback_without_footprint(feet):
    Vc, Fc, Vo, Fo, mc, mo = feet
    m = measure_foot(Vo, Fo, open_bottom='auto')
    ob = m['open_bottom']
    assert ob['mesh_open_bottom'] and ob['footprint_source'] == 'none' and ob['rule'] == 'z_arch'
    assert set(ob['girth_rim']) == set(GIRTHS) and all(ob['girth_rim'][k] == mo[k] for k in GIRTHS)
    assert ob['sigma']['BG'] == 0.0 and ob['sigma']['IG'] == 1.8 and ob['sigma']['IG_GB'] == 2.8
    assert m['BG'] == pytest.approx(mo['BG'], abs=1e-9)                     # BG is never cut
