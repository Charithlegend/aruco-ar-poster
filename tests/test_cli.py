import cv2
import numpy as np
import pytest

from aruco_ar.cli import main
from aruco_ar.synthetic import make_photo, make_poster


@pytest.fixture
def files(tmp_path):
    photo, poster = tmp_path / "photo.png", tmp_path / "poster.png"
    cv2.imwrite(str(photo), make_photo()[0])
    cv2.imwrite(str(poster), make_poster())
    return str(photo), str(poster), str(tmp_path / "result.png")


def test_writes_the_result(files):
    photo, poster, out = files
    assert main([photo, poster, "-o", out]) == 0
    assert cv2.imread(out).shape == cv2.imread(photo).shape


def test_missing_file_gives_exit_code_2(files, capsys):
    _, poster, out = files
    assert main(["nothing.jpg", poster, "-o", out]) == 2
    assert "cannot read photo" in capsys.readouterr().err


def test_no_marker_gives_exit_code_1(files, tmp_path, capsys):
    _, poster, out = files
    blank = str(tmp_path / "blank.png")
    cv2.imwrite(blank, np.full((300, 300, 3), 200, np.uint8))
    assert main([blank, poster, "-o", out]) == 1
    assert "no ArUco marker" in capsys.readouterr().err
