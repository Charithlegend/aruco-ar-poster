"""Find ArUco markers in a photo."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Marker:
    id: int
    corners: np.ndarray  # 4x2, order: top-left, top-right, bottom-right, bottom-left


def detect_markers(image: np.ndarray, dictionary: int = cv2.aruco.DICT_6X6_250) -> list[Marker]:
    """Return every marker from the given dictionary, sorted by id."""
    params = cv2.aruco.DetectorParameters()
    # The poster is several times larger than the marker, so a small corner error
    # grows with it. Sub-pixel refinement keeps that error down.
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary), params)
    corners, ids, _ = detector.detectMarkers(image)
    if ids is None:  # OpenCV 4; OpenCV 5.1 returns an empty array instead
        return []
    markers = [
        Marker(int(i), np.asarray(c, dtype=np.float32).reshape(4, 2))
        for i, c in zip(np.ravel(ids), corners, strict=True)
    ]
    return sorted(markers, key=lambda m: m.id)
