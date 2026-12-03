import numpy as np

from mst.retrieval import mbmp, mbsp, plume_score


def _scene(rng, plume=0.0):
    surface = rng.uniform(0.15, 0.35, (200, 200))
    b11 = surface * 1.0
    b12 = surface * 0.8
    yy, xx = np.mgrid[:200, :200]
    blob = np.exp(-(((yy - 100) ** 2 + (xx - 110) ** 2) / (2 * 8 ** 2)))
    b12 = b12 * (1 - plume * blob)  # methane dims B12 only
    return b11, b12


def test_mbsp_is_zero_without_plume():
    rng = np.random.default_rng(0)
    b11, b12 = _scene(rng)
    assert np.nanmax(np.abs(mbsp(b11, b12))) < 1e-9


def test_mbmp_finds_synthetic_plume():
    rng = np.random.default_rng(1)
    refs = [mbsp(*_scene(rng)) for _ in range(3)]
    target = mbsp(*_scene(rng, plume=0.08))
    dr = mbmp(target, refs)
    assert dr[100, 110] < -0.05
    assert plume_score(dr) < -3
