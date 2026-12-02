"""The synthetic dataset the live smoke tests fall back to."""
from pathlib import Path

import numpy as np
import pytest
import tifffile

from tests.desktop.synthetic_dataset import HEIGHT, WIDTH, write_synthetic_dataset


def test_writes_two_conditions_of_three_channels(tmp_path):
    out = write_synthetic_dataset(tmp_path / "synthetic data")
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.tif"))
    assert files == [f"{c}/img1_{w}.tif" for c in ("cond A", "cond B") for w in ("w1", "w2", "w3")]
    plane = tifffile.imread(out / "cond A" / "img1_w1.tif")
    assert plane.shape == (HEIGHT, WIDTH) and plane.dtype == np.uint16
    # Not symmetric: a flipped image does not resemble it.
    r = np.corrcoef(plane.ravel().astype(float), plane[::-1].ravel().astype(float))[0, 1]
    assert r < 0.3


def test_refuses_to_write_outside_the_temp_dir():
    with pytest.raises(ValueError, match="only under"):
        write_synthetic_dataset(Path(__file__).parent / "never written")
    assert not (Path(__file__).parent / "never written").exists()
