"""Hang one poster in every photo of a folder.

Usage: python scripts/run_folder.py <photo folder> <poster> [output folder]
"""

import sys
from pathlib import Path

import cv2

from aruco_ar.overlay import NoMarkerError, hang_poster


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    photos = sorted(Path(sys.argv[1]).glob("*.jpg"))
    poster = cv2.imread(sys.argv[2])
    out = Path(sys.argv[3] if len(sys.argv) > 3 else "results")
    if poster is None or not photos:
        print("error: poster or photos not found")
        return 2
    out.mkdir(parents=True, exist_ok=True)

    done = 0
    for path in photos:
        photo = cv2.imread(str(path))
        if photo is None:
            print(f"skipped {path.name}: cannot read the file")
            continue
        try:
            result = hang_poster(photo, poster)
        except (NoMarkerError, ValueError) as err:
            print(f"skipped {path.name}: {err}")
            continue
        cv2.imwrite(str(out / path.name), result)
        print(f"saved   {path.name}")
        done += 1

    print(f"{done} of {len(photos)} photos done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
