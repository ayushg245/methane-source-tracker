import numpy as np

from mst.attribution import score_sites, upwind_tip


def test_upwind_tip_north_wind():
    # wind FROM north: upwind is north of the plume centre
    x, y = upwind_tip(0, 0, 100, 0)
    assert abs(x) < 1e-6 and abs(y - 100) < 1e-6


def test_picks_upwind_site_over_nearer_crosswind_site():
    sites = np.array([[0.0, 300.0],    # upwind, on the wind line
                      [150.0, 0.0]])   # closer to the plume centre but off to the side
    ranked = score_sites(sites, 0.0, 0.0, 300.0, wind_from_deg=0.0)
    assert ranked[0][0] == 0
