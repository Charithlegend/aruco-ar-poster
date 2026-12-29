# ArUco AR poster

Hang a virtual poster on a wall in a photo. An ArUco marker on the wall tells the program where the wall is and at what angle, and a homography puts the poster in the same perspective.

| Photo | Result |
|---|---|
| ![Wall with an ArUco marker](docs/images/photo.png) | ![Poster on the wall](docs/images/result.png) |

These images are synthetic: `aruco_ar.synthetic` draws a brick wall and views it through a simulated camera, so the true marker position is known and the tests can measure errors.

## Install and run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Linux and macOS
pip install -e ".[dev]"
aruco-ar photo.jpg poster.jpg -o result.png --scale 5
```

The marker must come from the `DICT_6X6_250` dictionary, with a white border around it. `--scale` is the poster width in marker widths. `--offset-x` and `--offset-y` move the poster right and down, also in marker widths.

To hang the poster in every `.jpg` of a folder, use:

```bash
python scripts/run_folder.py path/to/photos poster.jpg results
```

On 11 real room photos taken from different angles and distances, it found the marker in all 10 photos that contain one and skipped the photo without a marker. The smallest marker was about 57 pixels wide in a 3468 x 4624 photo.

## How it works

1. `detection.py` finds the four marker corners with sub-pixel accuracy.
2. `geometry.py` picks the square on the poster that should land on the marker, and computes the homography between the two.
3. `overlay.py` warps the poster and blends it into the photo.

The theory, with worked numbers, is in [docs/CONCEPTS.md](docs/CONCEPTS.md).

## CI/CD

| Workflow | Runs on | What it does |
|---|---|---|
| `ci.yml` | pull request, push to `main` | ruff, then pytest on Python 3.10 and 3.13 with OpenCV 4 and 5 |
| `demo.yml` | pull request | renders the demo images and attaches them to the run |
| `release.yml` | tag `v*` | runs the CI checks, builds the package, publishes a GitHub Release |

## First version

The first version of the project, from my first semester, is in [legacy/](legacy/). It stretched every poster that was not square; `test_marker_window_is_square_for_every_poster_shape` now guards against that.

## Limits

- The wall must be flat.
- The poster is drawn on top of everything, including people standing in front of the wall.
- Lighting and shadows of the wall are not applied to the poster.
