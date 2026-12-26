"""Draw a test photo with a marker whose true position is known.

With a real photo you can only look at the result and judge it by eye. Here the
wall-to-photo homography is chosen by us, so tests can compare against the truth.
"""

import cv2
import numpy as np

from .geometry import image_corners

WALL_W, WALL_H = 1200, 900
MARKER_SIDE = 120
MARKER_XY = (540, 390)  # top-left of the marker on the wall
PHOTO_W, PHOTO_H = 1200, 900


def marker_on_wall() -> np.ndarray:
    x, y = MARKER_XY
    return image_corners(MARKER_SIDE, MARKER_SIDE) + np.float32([x, y])


def camera_homography(yaw_deg: float = 40.0, pitch_deg: float = 8.0) -> np.ndarray:
    """Wall-to-photo homography of a pinhole camera: H = K [r1 r2 t].

    The wall is flat, so Z = 0 for every wall point and the third rotation
    column r3 is never used. That is how a 3D camera model becomes a 3x3 matrix.
    """
    focal, distance = 1000.0, 1250.0
    K = np.array([[focal, 0, PHOTO_W / 2], [0, focal, PHOTO_H / 2], [0, 0, 1]])
    a, b = np.radians([yaw_deg, pitch_deg])
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    R = Rx @ Ry
    # Put the centre of the wall straight in front of the camera.
    t = np.array([0, 0, distance]) - R @ np.array([WALL_W / 2, WALL_H / 2, 0])
    H = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return H / H[2, 2]


def make_photo(marker_id: int = 7, yaw_deg: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (photo, true wall-to-photo homography)."""
    wall = np.full((WALL_H, WALL_W, 3), (205, 214, 220), np.uint8)
    for y in range(0, WALL_H, 75):
        cv2.line(wall, (0, y), (WALL_W, y), (180, 190, 198), 2)
        for x in range(75 if (y // 75) % 2 else 0, WALL_W, 150):
            cv2.line(wall, (x, y), (x, y + 75), (180, 190, 198), 2)
    x, y = MARKER_XY
    margin = 20
    end_x, end_y = x + MARKER_SIDE + margin, y + MARKER_SIDE + margin
    wall[y - margin : end_y, x - margin : end_x] = 255
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, MARKER_SIDE)
    wall[y : y + MARKER_SIDE, x : x + MARKER_SIDE] = marker[..., None]

    truth = camera_homography(yaw_deg)
    photo = cv2.warpPerspective(wall, truth, (PHOTO_W, PHOTO_H), borderValue=(70, 74, 78))
    return photo, truth


def make_poster(width: int = 640, height: int = 360) -> np.ndarray:
    """A poster with a circle: if the circle turns into an ellipse, proportions are wrong."""
    poster = np.zeros((height, width, 3), np.uint8)
    poster[:] = (92, 58, 24)
    m = min(width, height)
    cv2.rectangle(poster, (0, 0), (width - 1, height - 1), (60, 190, 250), m // 30)
    cv2.circle(poster, (width // 2, height // 2), int(m * 0.36), (60, 190, 250), -1, cv2.LINE_AA)
    text, font, size = "AR", cv2.FONT_HERSHEY_DUPLEX, m / 150
    (tw, th), _ = cv2.getTextSize(text, font, size, 4)
    origin = ((width - tw) // 2, (height + th) // 2)
    cv2.putText(poster, text, origin, font, size, (92, 58, 24), 4, cv2.LINE_AA)
    return poster
