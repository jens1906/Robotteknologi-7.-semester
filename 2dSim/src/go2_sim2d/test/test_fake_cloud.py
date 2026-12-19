"""The fake L1 cloud: scan pattern, floor, extruded shapes, cloud_base crop and spacing filter."""

import math

import numpy as np
import pytest

from go2_sim2d.fake_cloud import FULL_DTYPE, CloudParams, FakeCloud, thin
from go2_sim2d.geometry import Box, Circle

LIDAR = np.array(CloudParams().mount_xyz)


def wall(x0, y0, x1, y1, thickness=0.15):
    return Box((x0 + x1) / 2, (y0 + y1) / 2, math.atan2(y1 - y0, x1 - x0),
               math.hypot(x1 - x0, y1 - y0), thickness)


def exact(**kw):
    """No noise, a level floor at floor_z."""
    return FakeCloud(CloudParams(floor_pitch_deg=0.0, floor_roll_deg=0.0, **kw), seed=1,
                     noise_scale=0.0)


def test_scan_pattern_is_half_circle_lines():
    c = exact()
    d = c.directions(4169)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert np.all(d[:, 2] >= -1e-9)                      # inside the dome (sensor +z)
    steps = np.degrees(np.arccos(np.clip(np.sum(d[1:] * d[:-1], axis=1), -1, 1)))
    along = steps < 1.0
    assert np.mean(along) > 0.95                         # consecutive points on one line
    assert np.allclose(steps[along], 0.58, atol=0.002)  # the line turns a little in azimuth
    breaks = np.count_nonzero(~along)
    assert 12 <= breaks <= 15                            # ~14 lines per scan


def test_sweep_goes_on_between_scans():
    c = exact()
    a = c.directions(100)
    b = c.directions(100)
    step = math.degrees(math.acos(np.clip(a[-1] @ b[0], -1, 1)))
    assert step == pytest.approx(0.58, abs=0.002)


def test_empty_world_is_floor_only():
    c = exact()
    pts = c.scan((0.0, 0.0, 0.0), [], [])
    # The dome reaches ~13 deg above the horizon on one side: with no walls or ceiling, those
    # rays return nothing (outdoors, as on the robot; indoors every ray returns).
    assert 3500 < len(pts) < 4169
    assert np.allclose(pts[:, 2], c.p.floor_z, atol=1e-6)


def test_floor_tilt_follows_params():
    c = FakeCloud(CloudParams(floor_pitch_deg=2.0, floor_roll_deg=1.0), seed=1, noise_scale=0.0)
    pts = c.scan((0.0, 0.0, 0.0), [], [])
    a = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
    coef, *_ = np.linalg.lstsq(a, pts[:, 2], rcond=None)
    assert math.degrees(math.atan(coef[0])) == pytest.approx(2.0, abs=0.05)
    assert math.degrees(math.atan(coef[1])) == pytest.approx(1.0, abs=0.05)


def test_wall_ahead_up_to_its_height():
    shapes, heights = [wall(3.0, -4.0, 3.0, 4.0)], [1.0]
    c = exact()
    pts = c.scan((0.0, 0.0, 0.0), shapes, heights)
    on_wall = pts[pts[:, 2] > c.p.floor_z + 0.01]
    assert len(on_wall) > 30
    assert np.allclose(on_wall[:, 0], 2.925, atol=1e-6)  # the near face
    assert on_wall[:, 2].max() <= c.p.floor_z + 1.0 + 1e-6
    assert np.all(pts[np.abs(pts[:, 1]) < 2.5, 0] <= 2.925 + 1e-6)  # nothing through it


def test_top_of_a_low_box_is_hit():
    c = exact()
    box, top = Box(1.0, 0.0, 0.0, 0.6, 0.6), 0.2        # 0.2 m high, the sensor is ~0.38 up
    pts = c.scan((0.0, 0.0, 0.0), [box], [top])
    on_top = pts[np.abs(pts[:, 2] - (c.p.floor_z + top)) < 1e-6]
    assert len(on_top) > 10
    assert np.all(np.abs(on_top[:, 0] - 1.0) <= 0.3 + 1e-6)
    assert np.all(np.abs(on_top[:, 1]) <= 0.3 + 1e-6)


def test_robot_pose_is_applied():
    shapes, heights = [Circle(5.0, 5.0, 0.25)], [1.75]
    # Robot at (5, 2) looking +y (yaw 90 deg): the person is 3 m straight ahead.
    c = exact()
    pts = c.scan((5.0, 2.0, math.pi / 2), shapes, heights)
    person = pts[pts[:, 2] > c.p.floor_z + 0.05]
    assert len(person) > 5
    assert np.all(np.abs(person[:, 1]) < 0.3)
    assert np.all(np.abs(np.hypot(person[:, 0], person[:, 1]) - 3.0) < 0.3)


def test_cloud_base_crop_and_spacing():
    c = FakeCloud(seed=2)
    p = c.p
    pts = c.generate((0.0, 0.0, 0.0), [wall(2.0, -3.0, 2.0, 3.0)], [2.0])
    assert not np.any((pts[:, 0] < p.crop_x_max) & (np.abs(pts[:, 1]) < p.crop_half_width))
    gaps = []
    for i in range(1, len(pts)):
        gaps.append(np.min(np.linalg.norm(pts[:i] - pts[i], axis=1)))
    assert min(gaps) >= p.min_spacing - 1e-9
    # Real L1: ~4170 points per scan, ~1400 left in cloud_base indoors.
    assert 900 < len(pts) < 2200


def test_thinning_keeps_far_and_drops_near():
    c = FakeCloud(seed=3)
    scan = c.scan((0.0, 0.0, 0.0), [wall(4.0, -5.0, 4.0, 5.0)], [2.0])
    out = ~((scan[:, 0] < c.p.crop_x_max) & (np.abs(scan[:, 1]) < c.p.crop_half_width))
    scan = scan[out]
    kept = np.zeros(len(scan), bool)
    kept[thin(scan, c.p.min_spacing)] = True
    r = np.linalg.norm(scan - LIDAR, axis=1)
    assert kept[(r > 0.35) & (r < 0.5)].mean() < 0.35   # bag: ~15-20 %
    assert kept[r > 2.0].mean() > 0.9                   # bag: all


def test_thin_rule():
    pts = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0]])
    assert list(thin(pts, 0.015)) == [0, 2]
    assert list(thin(pts, 0.0)) == [0, 1, 2, 3]


def test_noise_spreads_the_floor_like_the_l1():
    c = FakeCloud(CloudParams(attitude_std_deg=0.0), seed=4)
    pts = c.scan((0.0, 0.0, 0.0), [], [])
    a = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
    coef, *_ = np.linalg.lstsq(a, pts[:, 2], rcond=None)
    res = pts[:, 2] - a @ coef
    r = np.linalg.norm(pts - LIDAR, axis=1)
    near = (r > 0.6) & (r < 0.8)
    std = 1.4826 * np.median(np.abs(res[near] - np.median(res[near])))
    assert 0.002 < std < 0.009                          # bag: 0.5 cm


def test_struct_layout():
    c = exact()
    s = c.to_struct(c.generate((0.0, 0.0, 0.0), [], []))
    assert s.dtype.itemsize == 32 and s.dtype == FULL_DTYPE
    assert np.all(s['ring'] == 1)
    assert np.all(np.diff(s['time']) >= 0)
