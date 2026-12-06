"""The label mask behind ``fixtures/cellquant_written`` (deterministic)."""
import numpy as np
from scipy import ndimage as ndi


def fixture_mask() -> np.ndarray:
    m = np.zeros((64, 96), np.int32)
    m[1, 1] = 1                              # one pixel
    m[1, 5:7] = 2                            # 2x1
    m[5:7, 1] = 3                            # 1x2
    m[3:12, 10:20] = 4                       # rectangle
    m[15:25, 3:6] = 5                        # L shape
    m[22:25, 3:15] = 5
    m[2:14, 30:40] = 6                       # U shape, notch open to the top
    m[2:9, 33:37] = 0
    m[2:9, 40:45] = 7                        # touches the U on its right side
    m[28:31, 28:31] = 8                      # diagonal pinch: a pocket touching outside only diagonally
    m[29, 29] = 0
    m[30, 30] = 0
    m[33, 5:15] = 9                          # thin line
    m[35:39, 40:50] = 10
    m[40:50, 2:12] = 11                      # ring: lossy (hole)
    m[43:46, 5:8] = 0
    m[40:50, 20:23] = 12                     # two fragments: lossy
    m[40:44, 26:28] = 12
    m[44:46, 30:32] = 13                     # cells touching diagonally only
    m[46:48, 32:34] = 14
    rng = np.random.default_rng(3)
    noise = ndi.gaussian_filter(rng.random((14, 40)), 1.2) > 0.5
    lab, _n = ndi.label(noise)
    m[50:64, 50:90] = np.where(lab > 0, lab + 100, 0)
    return m
