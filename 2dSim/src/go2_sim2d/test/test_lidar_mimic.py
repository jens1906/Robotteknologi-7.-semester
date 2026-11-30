"""The lidar_obstacles mimic: walls in pieces, 6 m, the blind back, fusion, scan."""

import math

import numpy as np
import pytest

from go2_sim2d.geometry import Box, Circle
from go2_sim2d.lidar_mimic import LidarMimic, LidarMimicParams, line_of_sight_to


def wall(x0, y0, x1, y1, thickness=0.15):
    """A wall segment as the scene's box."""
    return Box((x0 + x1) / 2, (y0 + y1) / 2, math.atan2(y1 - y0, x1 - x0),
               math.hypot(x1 - x0, y1 - y0), thickness)


def clouds(shapes, n=6, robot=(0.0, 0.0, 0.0), noise=0.0, seed=1):
    """A mimic that has seen n clouds (15 Hz) from robot, clustered."""
    m = LidarMimic(LidarMimicParams(), seed=seed, noise_scale=noise)
    for i in range(n):
        m.add_cloud(robot, shapes, i / 15.0)
    m.cluster(robot)
    return m


def test_wall_ahead_is_a_row_of_pieces():
    m = clouds([wall(3.0, -4.0, 3.0, 4.0)])
    ys = sorted(cl.closest[1] for cl in m.clusters)
    assert len(m.clusters) >= 12  # 8 m of wall in 0.5 m pieces (a few cells may lack 2 points)
    assert all(cl.radius < 0.45 for cl in m.clusters)
    gaps = np.diff(ys)
    assert np.median(gaps) == pytest.approx(0.5, abs=0.15)
    assert all(abs(cl.closest[0] - 2.93) < 0.1 for cl in m.clusters)  # the wall's near face


def test_nothing_beyond_6_m_or_behind():
    far = wall(7.0, -2.0, 7.0, 2.0)
    behind = wall(-2.0, -2.0, -2.0, 2.0)
    m = clouds([far, behind])
    assert m.clusters == []
    _, ranges = m.scan()
    assert np.all(np.isinf(ranges))


def test_one_cloud_is_not_enough():
    """A cell needs hits from 2 different clouds (single returns never count)."""
    m = clouds([wall(3.0, -1.0, 3.0, 1.0)], n=1)
    assert m.clusters == []


def test_person_is_one_cluster_at_its_nearest_point():
    m = clouds([Circle(2.0, 0.5, 0.25)])
    assert len(m.clusters) == 1
    cl = m.clusters[0]
    assert math.hypot(*cl.closest) == pytest.approx(math.hypot(2.0, 0.5) - 0.25, abs=0.05)
    assert cl.radius < 0.3


def test_take_is_exclusive_and_gated():
    m = clouds([Circle(2.0, 0.0, 0.25), Circle(2.0, 1.5, 0.25)])
    assert len(m.clusters) == 2
    near = m.take((1.8, 0.05), 0.1)
    assert near is not None and abs(near.closest[1]) < 0.3
    assert m.take((1.8, 0.05), 0.1) is None          # taken already
    assert m.nearest((1.8, 0.05), 0.1) is near       # but still there to look at
    assert m.take((4.0, -3.0), 0.1) is None          # nothing within the gate
    assert len(m.free_clusters()) == 1


def test_scan_follows_the_clusters():
    m = clouds([wall(3.0, -1.0, 3.0, 1.0)])
    bearings, ranges = m.scan()
    ahead = np.abs(bearings) < math.atan2(0.8, 3.0)
    # Interpolated within each cluster only (as lidar_obstacles' BuildScan): the borders between
    # wall pieces can leave a ray or two empty.
    hit = np.isfinite(ranges[ahead])
    assert hit.mean() > 0.85
    assert np.allclose(ranges[ahead][hit], 2.93 / np.cos(bearings[ahead][hit]), atol=0.12)
    assert np.all(np.isinf(ranges[np.abs(bearings) > 2.0]))


def test_line_of_sight_point_is_the_cluster_point_nearest_the_line():
    m = clouds([Circle(2.0, 0.6, 0.25)])
    (cl,) = m.clusters
    x, y = line_of_sight_to(cl, (5.0, 0.0))
    assert y == pytest.approx(0.6 - 0.25, abs=0.08)


def test_noise_keeps_the_pieces():
    m = clouds([wall(3.0, -4.0, 3.0, 4.0)], n=8, noise=1.0)
    assert len(m.clusters) >= 12
    assert all(abs(cl.closest[0] - 2.93) < 0.15 for cl in m.clusters)
