"""Write the demo images. CI runs this too, so every pull request shows its own result.

Usage: python scripts/render_demo.py [output folder]
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from aruco_ar.geometry import homography, image_corners, project
from aruco_ar.overlay import hang_poster
from aruco_ar.synthetic import make_photo, make_poster

INK, GREY, BLUE = (40, 40, 40), (190, 190, 190), (180, 90, 20)


def transforms_figure() -> np.ndarray:
    """The same poster under each family of transformation."""
    poster = make_poster(200, 140)
    w, h = 200, 140
    c, s = np.cos(np.radians(25)), np.sin(np.radians(25))
    quad = np.float32([[10, 0], [190, 38], [190, 112], [10, 150]])
    cases = [
        ("Translation (2 DoF)", [[1, 0, 45], [0, 1, 30], [0, 0, 1]]),
        ("Rotation (1 DoF)", [[c, -s, 0], [s, c, 0], [0, 0, 1]]),
        ("Scaling (2 DoF)", [[1.3, 0, 0], [0, 0.6, 0], [0, 0, 1]]),
        ("Affine (6 DoF)", [[1, 0.5, 0], [0.2, 0.9, 0], [0, 0, 1]]),
        ("Homography (8 DoF)", homography(image_corners(w, h), quad)),
    ]
    size, tiles = 340, []
    for title, matrix in cases:
        matrix = np.array(matrix, dtype=np.float64)
        tile = np.full((size + 40, size, 3), 255, np.uint8)
        middle = project([[w / 2, h / 2]], matrix)[0]
        move = np.array([w / 2, h / 2]) if "Translation" in title else middle
        shift = np.eye(3)
        shift[:2, 2] = np.array([size / 2, size / 2 + 40]) - move
        full = shift @ matrix
        warped = cv2.warpPerspective(poster, full, (size, size + 40))
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), full, (size, size + 40))
        tile[mask > 127] = warped[mask > 127]
        before = image_corners(w, h) + np.float32([(size - w) / 2, (size - h) / 2 + 40])
        cv2.polylines(tile, [np.int32(before)], True, GREY, 2, cv2.LINE_AA)
        cv2.polylines(
            tile, [np.int32(project(image_corners(w, h), full))], True, BLUE, 2, cv2.LINE_AA
        )
        cv2.putText(tile, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, INK, 2, cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo")
    out.mkdir(parents=True, exist_ok=True)
    photo, _ = make_photo()
    poster = make_poster()
    images = {
        "photo.png": photo,
        "poster.png": poster,
        "result.png": hang_poster(photo, poster),
        "transforms.png": transforms_figure(),
    }
    for name, image in images.items():
        if not cv2.imwrite(str(out / name), image):
            raise SystemExit(f"cannot write {out / name}")
    print(f"wrote {len(images)} images to {out}/")


if __name__ == "__main__":
    main()
