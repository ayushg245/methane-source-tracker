import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin

from mst.cmplumes import template
from mst.simplume import SRC_COL, SRC_ROW


def test_plume_blowing_east_ends_up_pointing_down():
    # 5 m pixels, UTM 13N, source at the image centre, plume extending east (wind from the west)
    from pyproj import Transformer
    x0, y0 = 600_000.0, 3_500_000.0
    a = np.zeros((200, 200))
    a[98:102, 100:180] = 1.0  # east of the source
    t = from_origin(x0, y0, 5, 5)
    lon, lat = Transformer.from_crs("EPSG:32613", "EPSG:4326", always_xy=True).transform(x0 + 500, y0 - 500)
    tpl = template(a, t, rasterio.crs.CRS.from_epsg(32613), lat, lon, wind_from_deg=270.0)
    assert tpl is not None
    rows, cols = np.nonzero(tpl > 0.3)
    assert rows.min() >= SRC_ROW - 2 and rows.max() > SRC_ROW + 10
    assert abs(np.median(cols) - SRC_COL) <= 2
