import numpy as np
import pytest

from aruco_ar.geometry import crosses_horizon, homography, image_corners, marker_window, project

SQUARE = image_corners(100, 100)


def sides(quad):
    return np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)


def test_order_of_rotation_and_translation_matters():
    rotate_90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translate = np.array([[1, 0, 3], [0, 1, 1], [0, 0, 1]])
    assert project([[2, 1]], translate @ rotate_90) == pytest.approx(np.array([[2, 3]]))
    assert project([[2, 1]], rotate_90 @ translate) == pytest.approx(np.array([[-2, 5]]))


def test_affine_keeps_parallel_lines_parallel_and_homography_does_not():
    affine = np.array([[1, 0.5, 10], [0.2, 0.9, 5], [0, 0, 1]])
    perspective = np.array([[1, 0, 0], [0, 1, 0], [0.01, 0, 1]])

    top, _, bottom, _ = sides(project(SQUARE, affine))
    assert top == pytest.approx(bottom)

    _, right, _, left = sides(project(SQUARE, perspective))
    assert (left, right) == pytest.approx((100, 50))


def test_homography_sends_the_four_points_to_their_targets():
    target = np.float32([[10, 20], [90, 5], [110, 95], [0, 80]])
    assert project(SQUARE, homography(SQUARE, target)) == pytest.approx(target, abs=1e-3)


@pytest.mark.parametrize("poster", [(640, 360), (360, 640), (500, 500)])
def test_marker_window_is_square_for_every_poster_shape(poster):
    """Regression test: the first version used width/scale by height/scale."""
    assert sides(marker_window(*poster, scale=5)) == pytest.approx(poster[0] / 5)


def test_positive_offset_moves_the_poster_right_and_down():
    marker = image_corners(1, 1)
    corner = image_corners(500, 500)[:1]
    before = project(corner, homography(marker_window(500, 500), marker))
    after = project(corner, homography(marker_window(500, 500, off_x=1, off_y=2), marker))
    assert after - before == pytest.approx(np.array([[1, 2]]), abs=1e-4)


def test_scale_must_be_positive():
    with pytest.raises(ValueError, match="scale"):
        marker_window(100, 100, scale=0)


def test_horizon_check():
    matrix = np.array([[1, 0, 0], [0, 1, 0], [-0.01, 0, 1]])  # w = 0 at x = 100
    assert not crosses_horizon([[0, 0], [90, 0]], matrix, reference=(50, 0))
    assert crosses_horizon([[0, 0], [110, 0]], matrix, reference=(50, 0))
