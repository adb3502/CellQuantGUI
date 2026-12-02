"""A small synthetic experiment for analysis regression tests (no GPU, no real data).

Everything is computed from closed-form patterns, never from a random number
generator, so the images are the same on every machine and NumPy version.

Layout (one folder per condition, four channels per image set):
    w1  nuclear stain   bright disc in the middle of every cell
    w2  marker "Green"  each cell a different flat level over a textured background
    w3  marker "Red"    as w2, different levels; cell 6 is at background level
    w4  brightfield     cells bright, used for (stub) segmentation
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile

SHAPE = (128, 128)
CONDITIONS = {"ctrl": ["img 01", "img 02"], "drug": ["img 01"]}
CHANNELS = ("w1", "w2", "w3", "w4")
MARKER_SUFFIXES = ["w2", "w3"]
MARKER_NAMES = ["Green", "Red"]

# label -> (kind, centre row, centre col, size...) ; chosen to exercise every QC filter
CELLS = {
    1: ("disc", 30, 30, 8),
    2: ("disc", 30, 70, 9),
    3: ("disc", 70, 30, 7),
    4: ("ellipse", 70, 78, 16, 5),     # elongated: high eccentricity, aspect ratio > 3
    5: ("ell", 100, 100, 14),          # L-shape: low solidity
    6: ("square", 100, 40, 3),         # tiny
    7: ("disc", 40, 105, 15),          # large
    8: ("disc", 0, 60, 6),             # touches the top border
    9: ("disc", 105, 70, 8),
    10: ("disc", 55, 52, 6),
}


def _cell_mask(spec, shape=SHAPE) -> np.ndarray:
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    kind, r0, c0 = spec[0], spec[1], spec[2]
    if kind == "disc":
        return (rr - r0) ** 2 + (cc - c0) ** 2 <= spec[3] ** 2
    if kind == "ellipse":
        a, b = spec[3], spec[4]
        return ((cc - c0) / a) ** 2 + ((rr - r0) / b) ** 2 <= 1.0
    if kind == "ell":
        s = spec[3]
        block = (rr >= r0 - s // 2) & (rr < r0 + s // 2) & (cc >= c0 - s // 2) & (cc < c0 + s // 2)
        notch = (rr >= r0 - s // 2) & (rr < r0 + 1) & (cc >= c0 - s // 2) & (cc < c0 + 1)
        return block & ~notch
    if kind == "square":
        s = spec[3]
        return (rr >= r0) & (rr < r0 + s) & (cc >= c0) & (cc < c0 + s)
    raise ValueError(kind)


def cell_masks(shift: int = 0) -> np.ndarray:
    """The label mask the synthetic cells occupy (shift moves every cell down)."""
    mask = np.zeros(SHAPE, dtype=np.int32)
    for label, spec in CELLS.items():
        mask[np.roll(_cell_mask(spec), shift, axis=0) & (mask == 0)] = label
    return mask


def nuclear_masks(shift: int = 0) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.int32)
    for label, spec in CELLS.items():
        if spec[0] == "square":
            continue
        disc = ("disc", spec[1], spec[2], 3)
        mask[np.roll(_cell_mask(disc), shift, axis=0)] = label
    return mask


def _texture(salt: int) -> np.ndarray:
    rr, cc = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    return ((rr * 31 + cc * 17 + salt * 7) % 13).astype(np.float64)


def channel_image(suffix: str, shift: int = 0) -> np.ndarray:
    cells = cell_masks(shift)
    nuclei = nuclear_masks(shift)
    img = 100.0 + _texture(len(suffix) + ord(suffix[-1]))
    for label in CELLS:
        inside = cells == label
        if suffix == "w1":
            img[nuclei == label] += 900.0
        elif suffix == "w2":
            img[inside] += 150.0 + 40.0 * label
        elif suffix == "w3":
            img[inside] += 0.0 if label == 6 else 1200.0 - 90.0 * label
        elif suffix == "w4":
            img[inside] += 2000.0
    return img.astype(np.uint16)


def write_dataset(root: Path) -> dict:
    """Write the TIFFs under ``root`` and return the conditions dict a scan would build."""
    conditions = {}
    for cond, bases in CONDITIONS.items():
        folder = root / cond
        folder.mkdir(parents=True, exist_ok=True)
        image_sets = {}
        for i, base in enumerate(bases):
            chans = {}
            for suffix in CHANNELS:
                path = folder / f"{base}_{suffix}.tif"
                tifffile.imwrite(path, channel_image(suffix, shift=i))
                chans[suffix] = str(path)
            image_sets[base] = chans
        conditions[cond] = {
            "name": cond, "path": str(folder), "image_sets": image_sets,
            "nuclear_suffix": "w1", "cyto_suffix": "w4",
        }
    return conditions


def all_masks() -> dict:
    return {cond: {base: cell_masks(shift=i) for i, base in enumerate(bases)}
            for cond, bases in CONDITIONS.items()}


def quant_session(conditions: dict, directory: Path, masks: dict | None = None):
    """A session as the quantification worker sees it (baseline.py uses the same shape)."""
    return SimpleNamespace(
        masks=masks if masks is not None else all_masks(),
        conditions=conditions,
        channel_config={"nuclear_suffix": "w1", "cyto_suffix": "w4",
                        "marker_suffixes": MARKER_SUFFIXES, "marker_names": MARKER_NAMES},
        directory=directory,
        dark_master=None,
        flat_norm=None,
        results_df=None,
        save_results=lambda: None,
    )


def fake_queue():
    return SimpleNamespace(
        update_progress=lambda task, **kw: [setattr(task, k, v) for k, v in kw.items() if hasattr(task, k)]
    )


def new_task(kind: str):
    from cellquant.tasks.queue import TaskInfo
    return TaskInfo(id=kind, session_id="s", task_type=kind, status="running")


def run_quant(conditions, directory, params, masks=None):
    """Run the real quantification worker; return the results table (or None)."""
    from cellquant.tasks.worker import run_quantification_task

    session = quant_session(conditions, directory, masks)
    run_quantification_task(new_task("quantification"), fake_queue(), session, params)
    return session.results_df


# The bodies the app sent before these fixes, for a run with every QC filter unticked.
LEGACY_QUANT_PAGE_REQUEST = {
    "background_method": "auto",
    "marker_suffixes": MARKER_SUFFIXES,
    "marker_names": MARKER_NAMES,
    "mitochondrial_markers": [],
    "qc_filters": {"enabled": True, "remove_border_objects": True, "min_area": None, "max_area": None,
                   "area_iqr_factor": 0, "min_solidity": None, "max_eccentricity": None,
                   "min_circularity": None, "max_aspect_ratio": None},
    "jc1": None,
    "negative_control_path": None,
    "manual_background_value": None,
    "outlier_threshold": 3.5,
    "use_gpu": False,
}
LEGACY_SEG_PAGE_REQUEST = {
    **LEGACY_QUANT_PAGE_REQUEST,
    "qc_filters": {"enabled": True, "remove_border_objects": True, "min_area": None, "max_area": None,
                   "area_iqr_factor": 1.5, "min_solidity": 0.80, "max_eccentricity": 0.90,
                   "min_circularity": 0.40, "max_aspect_ratio": 3.0},
}
LEGACY_SEG_REQUEST = {
    "model_type": "cpsam", "diameter": None, "flow_threshold": 0.4, "cellprob_threshold": 0.0,
    "min_size": 15, "channels": [0, 0], "use_gpu": True, "batch_size": 4, "skip_existing": False,
    "segmentation_suffixes": ["w4"], "condition_overrides": {},
}


class FakeEngine:
    """Stands in for CellposeEngine: thresholds the (normalised) input and labels it."""

    created: list = []

    def __init__(self, model_type="cpsam", use_gpu=True, batch_size=4, custom_model_path=None):
        self.model_type = model_type
        self.custom_model_path = custom_model_path
        FakeEngine.created.append({"model_type": model_type, "custom_model_path": custom_model_path,
                                   "use_gpu": use_gpu})

    def segment_single(self, image, diameter=30.0, flow_threshold=0.4, cellprob_threshold=0.0,
                       min_size=15, channels=None):
        from skimage.measure import label

        img = np.asarray(image, dtype=np.float64)
        if img.ndim == 3:
            img = img.mean(axis=0)
        masks = label(img > 0.5).astype(np.int32)
        return SimpleNamespace(masks=masks, n_cells=int(masks.max()))

    def clear_gpu_memory(self):
        pass


def run_seg(monkeypatch, conditions, directory, params):
    """Run the real segmentation worker with FakeEngine; return (session, result)."""
    import cellquant.core.segmentation.cellpose_engine as ce
    from cellquant.sessions.models import Session
    from cellquant.tasks.worker import run_segmentation_task

    FakeEngine.created = []
    monkeypatch.setattr(ce, "CellposeEngine", FakeEngine)
    directory.mkdir(parents=True, exist_ok=True)
    session = Session(id="s", directory=directory)
    session.conditions = conditions
    result = run_segmentation_task(new_task("segmentation"), fake_queue(), session, params)
    return session, result
