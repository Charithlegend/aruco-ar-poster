"""Command line: aruco-ar photo.jpg poster.jpg -o result.png"""

import argparse
import sys

import cv2

from .overlay import NoMarkerError, hang_poster


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="aruco-ar", description="Hang a poster on an ArUco marker."
    )
    parser.add_argument("photo", help="photo with a DICT_6X6_250 marker on a flat wall")
    parser.add_argument("poster", help="poster image")
    parser.add_argument("-o", "--output", default="result.png")
    parser.add_argument("--scale", type=float, default=5.0, help="poster width in marker widths")
    parser.add_argument("--offset-x", type=float, default=0.0, help="shift right, in marker widths")
    parser.add_argument("--offset-y", type=float, default=0.0, help="shift down, in marker widths")
    args = parser.parse_args(argv)

    images = {}
    for name in ("photo", "poster"):
        path = getattr(args, name)
        images[name] = cv2.imread(path)
        if images[name] is None:
            print(f"error: cannot read {name}: {path}", file=sys.stderr)
            return 2

    try:
        result = hang_poster(
            images["photo"], images["poster"], args.scale, args.offset_x, args.offset_y
        )
    except (NoMarkerError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    if not cv2.imwrite(args.output, result):
        print(f"error: cannot write {args.output}", file=sys.stderr)
        return 2
    print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
