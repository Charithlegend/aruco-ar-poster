"""The maths of the project. Pure functions: no files, no windows, no marker detection.

Corner order is the same everywhere: top-left, top-right, bottom-right, bottom-left.
"""

import cv2
import numpy as np


def image_corners(width: float, height: float) -> np.ndarray:
    """Four corners of an image, in pixels."""
    return np.float32([[0, 0], [width, 0], [width, height], [0, height]])


def marker_window(
    poster_w: int,
    poster_h: int,
    scale: float = 5.0,
    off_x: float = 0.0,
    off_y: float = 0.0,
) -> np.ndarray:
    """The square on the poster that will land exactly on the marker.

    scale:  poster width on the wall, counted in marker widths.
    off_x, off_y:  shift of the poster on the wall, in marker widths
                   (positive = right / down).

    A real marker is square, so this window has to be square too. If it is not,
    the homography squeezes the poster to make it fit.
    """
    if scale <= 0:
        raise ValueError("scale must be greater than 0")

    side = poster_w / scale
    cx = poster_w / 2 - off_x * side
    cy = poster_h / 2 - off_y * side
    half = side / 2

    return np.float32(
        [
            [cx - half, cy - half],  # top left
            [cx + half, cy - half],  # top right
            [cx + half, cy + half],  # bottom right
            [cx - half, cy + half],  # bottom left
        ]
    )


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 matrix that sends four src points to four dst points."""
    return cv2.getPerspectiveTransform(np.float32(src), np.float32(dst))


def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 3x3 matrix to N points: add a 1, multiply, divide by the third value."""
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    x, y, w = (homogeneous @ matrix.T).T
    return np.column_stack([x / w, y / w])


def crosses_horizon(points: np.ndarray, matrix: np.ndarray, reference: np.ndarray) -> bool:
    """True if any point falls on the other side of the horizon from the reference point.

    The third value w changes sign at the horizon. Past it, a point projects to a
    meaningless place, and the poster would tear across the image.
    """

    def w(p):
        return matrix[2, 0] * p[0] + matrix[2, 1] * p[1] + matrix[2, 2]

    ref = w(reference)
    return any(w(p) * ref <= 0 for p in points)
