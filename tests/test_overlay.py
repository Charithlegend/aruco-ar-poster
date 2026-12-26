import numpy as np
import pytest

from aruco_ar.detection import detect_markers
from aruco_ar.geometry import homography, image_corners, marker_window, project
from aruco_ar.overlay import NoMarkerError, composite, hang_poster
from aruco_ar.synthetic import MARKER_SIDE, make_photo, make_poster, marker_on_wall


@pytest.mark.parametrize("yaw", [-40, 0, 40])
def test_marker_is_found_at_its_true_position(yaw):
    photo, truth = make_photo(marker_id=7, yaw_deg=yaw)
    (marker,) = detect_markers(photo)
    assert marker.id == 7
    errors = np.linalg.norm(marker.corners - project(marker_on_wall(), truth), axis=1)
    assert errors.max() < 1.5  # pixels


def test_poster_has_the_right_size_on_the_wall():
    photo, truth = make_photo()
    (marker,) = detect_markers(photo)
    matrix = homography(marker_window(640, 360, scale=5), marker.corners)
    in_photo = project(image_corners(640, 360), matrix)
    on_wall = project(in_photo, np.linalg.inv(truth)) / MARKER_SIDE
    width, height = on_wall[2] - on_wall[0]
    assert width == pytest.approx(5, abs=0.1)
    assert height == pytest.approx(5 * 360 / 640, abs=0.1)


def test_only_the_poster_area_changes():
    photo, _ = make_photo()
    original = photo.copy()
    result = hang_poster(photo, make_poster())
    assert result.shape == photo.shape
    assert np.array_equal(photo, original)  # the input photo is not modified
    assert np.array_equal(result[:100], photo[:100])
    assert not np.array_equal(result, photo)


def test_composite_has_no_dark_fringe():
    grey = np.full((100, 100, 3), 200, np.uint8)
    poster = np.full((40, 40, 3), 200, np.uint8)
    matrix = homography(image_corners(40, 40), np.float32([[20, 25], [80, 15], [75, 85], [15, 70]]))
    assert np.abs(composite(grey, poster, matrix).astype(int) - 200).max() <= 1


def test_photo_without_marker():
    with pytest.raises(NoMarkerError):
        hang_poster(np.full((300, 300, 3), 200, np.uint8), make_poster())


def test_poster_past_the_horizon_is_refused():
    photo, _ = make_photo(yaw_deg=40)
    with pytest.raises(ValueError, match="horizon"):
        hang_poster(photo, make_poster(), scale=40)


def test_every_marker_gets_a_poster():
    photo = np.vstack([make_photo(marker_id=7)[0], make_photo(marker_id=8)[0]])
    result = hang_poster(photo, make_poster())
    half = len(photo) // 2
    assert not np.array_equal(result[:half], photo[:half])
    assert not np.array_equal(result[half:], photo[half:])
