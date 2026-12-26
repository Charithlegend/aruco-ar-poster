"""Put the poster into the photo."""

import cv2
import numpy as np

from .detection import detect_markers
from .geometry import crosses_horizon, homography, image_corners, marker_window


class NoMarkerError(RuntimeError):
    """The photo contains no usable marker."""


def composite(background: np.ndarray, poster: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Warp the poster with a 3x3 matrix and blend it over the background."""
    h, w = background.shape[:2]
    warped = cv2.warpPerspective(poster, matrix, (w, h))
    # Warping a white image the same way gives the mask. Its edge pixels are grey
    # (partly covered), so the poster gets a smooth edge.
    white = np.full(poster.shape[:2], 255, dtype=np.uint8)
    alpha = cv2.warpPerspective(white, matrix, (w, h))[..., None].astype(np.float32) / 255
    # `warped` already fades to black at the edge, so it is not multiplied by alpha again.
    blended = warped + background * (1 - alpha)
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def hang_poster(
    photo: np.ndarray,
    poster: np.ndarray,
    scale: float = 5.0,
    off_x: float = 0.0,
    off_y: float = 0.0,
) -> np.ndarray:
    """Detect the markers in the photo and hang the poster over each one."""
    markers = detect_markers(photo)
    if not markers:
        raise NoMarkerError("no ArUco marker (DICT_6X6_250) found in the photo")

    h, w = poster.shape[:2]
    window = marker_window(w, h, scale, off_x, off_y)
    result = photo
    for marker in markers:
        matrix = homography(window, marker.corners)
        if crosses_horizon(image_corners(w, h), matrix, window.mean(axis=0)):
            raise ValueError("poster reaches past the horizon at this angle; use a smaller scale")
        result = composite(result, poster, matrix)
    return result
