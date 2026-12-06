"""The bundled sample, run with every default, quantifies many cells in every image.

"Try it with sample images" is a person's first run. With the app's defaults (channel roles
from the scan, Remove border objects on, every shape filter off, background auto) each image
of both conditions must give a healthy number of measured cells. Cellpose is too slow for CI,
so the masks are deterministic stand-ins: nuclei from the DNA channel (Otsu), grown into the
Actin channel's foreground by a watershed, one label per cell, as Cellpose would give. Real
Cellpose counts on the same images are in the art report.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from cellquant.api.routers.samples import SAMPLE_ROOT
from cellquant.core.io.channel_detect import detect_image_sets

# What the Quantification request carries when nothing was changed (request.ts:
# DEFAULT_QC_SETTINGS through qcFilterRequest; the scan's suggested markers).
DEFAULT_QC = {
    "enabled": True, "remove_border_objects": True, "min_area": None, "max_area": None,
    "area_iqr_factor": 1.5, "use_area_iqr": False, "min_solidity": 0.8, "use_solidity": False,
    "max_eccentricity": 0.9, "use_eccentricity": False, "min_circularity": 0.4, "use_circularity": False,
    "max_aspect_ratio": 3.0, "use_aspect_ratio": False,
}
HEALTHY = 20  # measured cells per 1024 px field, at least


def stand_in_masks(dna: np.ndarray, actin: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi
    from skimage.filters import gaussian, threshold_otsu
    from skimage.measure import label
    from skimage.segmentation import watershed

    d = gaussian(dna.astype(np.float64), 2)
    nuclei = label(ndi.binary_fill_holes(d > threshold_otsu(d)))
    small = np.bincount(nuclei.ravel()) < 150  # debris, not nuclei
    small[0] = False
    nuclei[small[nuclei]] = 0
    a = gaussian(actin.astype(np.float64), 3)
    body = a > threshold_otsu(a) * 0.6
    cells = watershed(-a, markers=nuclei, mask=body | (nuclei > 0))
    return cells.astype(np.int32)


@pytest.fixture(scope="module")
def sample_run(tmp_path_factory):
    from cellquant.tasks.queue import TaskInfo
    from cellquant.tasks.worker import run_quantification_task

    conditions, masks = {}, {}
    for cond in sorted(p for p in SAMPLE_ROOT.iterdir() if p.is_dir()):
        det = detect_image_sets(sorted(cond.glob("*.tif")))
        sets = {b: {k: str(v) for k, v in ch.items()} for b, ch in det.image_sets.items()}
        conditions[cond.name] = {"name": cond.name, "path": str(cond), "image_sets": sets,
                                 "nuclear_suffix": det.suggested_nuclear, "cyto_suffix": det.suggested_cyto}
        masks[cond.name] = {
            b: stand_in_masks(tifffile.imread(ch[det.suggested_nuclear]), tifffile.imread(ch[det.suggested_cyto]))
            for b, ch in sets.items()
        }
    directory: Path = tmp_path_factory.mktemp("sample output")
    session = SimpleNamespace(
        masks=masks, conditions=conditions, directory=directory,
        channel_config={"nuclear_suffix": det.suggested_nuclear, "cyto_suffix": det.suggested_cyto},
        dark_master=None, flat_norm=None, results_df=None, save_results=lambda: None,
    )
    request = {
        "background_method": "auto", "marker_suffixes": det.suggested_markers,
        "marker_names": det.suggested_markers, "mitochondrial_markers": [], "qc_filters": DEFAULT_QC,
        "jc1": None, "negative_control_path": None, "manual_background_value": None,
        "outlier_threshold": 3.5, "use_gpu": False,
    }
    queue = SimpleNamespace(update_progress=lambda task, **kw: None)
    task = TaskInfo(id="q", session_id="s", task_type="quantification", status="running")
    result = run_quantification_task(task, queue, session, request)
    return SimpleNamespace(result=result, df=session.results_df, masks=masks, det=det)


def test_the_scan_gives_a_marker_to_quantify(sample_run):
    # Without a marker channel the default run measures nothing (2-channel samples did).
    assert sample_run.det.suggested_markers == ["Mito"]


def test_every_image_of_both_conditions_quantifies_many_cells(sample_run):
    df = sample_run.df
    assert df is not None and len(df) > 0
    per_image = df.groupby(["Condition", "ImageSet"]).size().to_dict()
    expected = {(c, b) for c, sets in sample_run.masks.items() for b in sets}
    assert set(per_image) == expected  # six images, none left with 0 cells
    assert all(n >= HEALTHY for n in per_image.values()), per_image
    assert sample_run.result["total_cells"] == len(df)


def test_the_border_filter_ran_and_left_whole_cells(sample_run):
    # Defaults keep border removal on: some cells touch the edge and are dropped, most are kept.
    assert sample_run.result["qc_rejected"] > 0
    segmented = sum(int(len(np.unique(m)) - 1) for sets in sample_run.masks.values() for m in sets.values())
    assert len(sample_run.df) > segmented // 2
    assert {"Mito_CTCF"} <= set(sample_run.df.columns)
