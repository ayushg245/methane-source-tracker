import numpy as np

from mst.simplume import PATCH, SRC_COL, SRC_ROW, canonical_patch, plume_field


def test_plume_runs_downwind_of_source():
    p = plume_field(np.random.default_rng(0), patchiness=0)
    assert p[SRC_ROW + 10, SRC_COL] > 0.2
    assert p[SRC_ROW - 6, SRC_COL] < 0.05


def test_canonical_patch_rotates_wind_to_down():
    # a streak running east from the point; wind from the west (270) should make it run down
    m = np.zeros((160, 160))
    m[80, 80:110] = 1.0
    p = canonical_patch(m, 80, 80, 270.0)
    assert p.shape == (PATCH, PATCH)
    assert p[SRC_ROW + 15, SRC_COL] > 0.3
    assert p[SRC_ROW, SRC_COL + 15] < 0.1
