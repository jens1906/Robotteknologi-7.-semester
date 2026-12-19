"""The lidar score: position error against surface distance."""

import pytest

from go2_sim2d.geometry import Box, Circle
from go2_sim2d.lidar_eval import closest_in_cell, in_pieces, score_point, surface_distance

ROBOT = (0.0, 0.0)


def test_exact_point_scores_zero():
    assert score_point(1.75, 0.0, ROBOT, [Circle(2.0, 0.0, 0.25)], [False]) == pytest.approx((0, 0, False))


def test_sliding_along_the_surface_is_a_position_error():
    """The old score (surface distance) gave 0 here."""
    surface, error, _ = score_point(1.8, 0.1, ROBOT, [Box(2.0, 0.0, 0.0, 0.4, 0.4)], [False])
    assert surface == pytest.approx(0.0)
    assert error == pytest.approx(0.1)


def test_surface_distance_counts_inside_too():
    assert surface_distance(Box(0, 0, 0, 2.0, 1.0), 0.0, 0.4) == pytest.approx(0.1)
    assert surface_distance(Circle(0, 0, 0.25), 0.2, 0.0) == pytest.approx(0.05)


def test_wall_piece_is_compared_within_its_cell():
    wall = Box(3.0, 0.0, 0.0, 0.2, 8.0)                 # near face at x = 2.9
    assert closest_in_cell(wall, ROBOT, 2.9, 2.2) == pytest.approx((2.9, 2.0))
    surface, error, large = score_point(2.9, 2.07, ROBOT, [wall], in_pieces([wall]))
    assert large and surface == pytest.approx(0.0)
    assert error == pytest.approx(0.07)
    assert closest_in_cell(wall, ROBOT, 1.2, 2.2) is None


def test_ghost():
    surface, error, _ = score_point(1.0, 0.0, ROBOT, [Circle(2.0, 0.0, 0.25)], [False])
    assert surface == pytest.approx(0.75) and error is None


def test_object_against_a_wall_is_in_pieces():
    """The office cabinet: 7.5 cm from the corridor wall, so linked to it and cut up with it."""
    wall, cabinet = Box(3.2, 1.5, 0.0, 10.4, 0.15), Box(4.0, 1.1, 0.0, 1.0, 0.5)
    assert in_pieces([wall, cabinet, Circle(4.0, 0.0, 0.25)]) == [True, True, False]
    assert in_pieces([cabinet]) == [False]
    _, error, _ = score_point(4.05, 0.85, ROBOT, [wall, cabinet], [True, True])
    assert error == pytest.approx(0.05)                 # its piece starts at x = 4.0
