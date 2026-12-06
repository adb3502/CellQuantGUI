"""The default analysis must give bit-for-bit the numbers it gave before the 2026-12 fixes.

The reference in tests/fixtures/analysis_reference/ was written by the code at
a140faf (before any of the fixes) from the synthetic experiment in
tests/analysis_synthetic.py: quantification with every QC filter unticked,
default settings, no mitochondrial markers, no JC-1; segmentation with
Cellpose-SAM replaced by a deterministic stub (no GPU, no model).

To rewrite it (only ever from unmodified code):
    set CELLQUANT_WRITE_ANALYSIS_REFERENCE=1 and run this file.

quant_all_objects.parquet is the second reference (plan 2026-12-04, Task 2):
the same request with background_scope "all_objects" (what the app sends),
written by the commit that introduced it. It is written only with
CELLQUANT_WRITE_ALL_OBJECTS_REFERENCE=1; the first reference is never touched
by that.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from tests import analysis_synthetic as syn

REFERENCE = Path(__file__).parent / "fixtures" / "analysis_reference"
WRITE = os.environ.get("CELLQUANT_WRITE_ANALYSIS_REFERENCE") == "1"
WRITE_ALL_OBJECTS = os.environ.get("CELLQUANT_WRITE_ALL_OBJECTS_REFERENCE") == "1"


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "my data"
    return syn.write_dataset(root), tmp_path / "my data_output"


def _check_table(actual: pd.DataFrame, name: str, write: bool = None):
    path = REFERENCE / name
    if WRITE if write is None else write:
        REFERENCE.mkdir(parents=True, exist_ok=True)
        actual.to_parquet(path, index=False)
    expected = pd.read_parquet(path)
    assert_frame_equal(actual.reset_index(drop=True), expected, check_exact=True)


def test_default_quantification_is_unchanged(dataset):
    conditions, out = dataset
    actual = syn.run_quant(conditions, out, dict(syn.LEGACY_QUANT_PAGE_REQUEST))
    assert len(actual) > 0
    _check_table(actual, "quant_default.parquet")


def test_all_objects_quantification_is_unchanged(dataset):
    """The new default rule (background away from every segmented object)."""
    conditions, out = dataset
    actual = syn.run_quant(conditions, out, {**syn.LEGACY_QUANT_PAGE_REQUEST, "background_scope": "all_objects"})
    assert len(actual) > 0
    _check_table(actual, "quant_all_objects.parquet", write=WRITE_ALL_OBJECTS)


def test_the_segmentation_pages_old_default_body_gives_the_same_table(dataset):
    """Before the fix the combined run sent 0.80/0.90/0.40/3.0, which meant 'off'."""
    conditions, out = dataset
    actual = syn.run_quant(conditions, out, dict(syn.LEGACY_SEG_PAGE_REQUEST))
    expected = pd.read_parquet(REFERENCE / "quant_default.parquet")
    assert_frame_equal(actual.reset_index(drop=True), expected, check_exact=True)


def test_default_segmentation_is_unchanged(dataset, monkeypatch):
    conditions, out = dataset
    session, result = syn.run_seg(monkeypatch, conditions, out, dict(syn.LEGACY_SEG_REQUEST))
    arrays = {}
    for cond, bases in syn.CONDITIONS.items():
        for base in bases:
            arrays[f"{cond}/{base}/cells"] = np.load(session.get_mask_path(cond, base))
            arrays[f"{cond}/{base}/nuclei"] = np.load(session.get_nuclear_mask_path(cond, base))
    path = REFERENCE / "seg_default.npz"
    if WRITE:
        REFERENCE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
    expected = np.load(path)
    assert sorted(expected.files) == sorted(arrays)
    for key, arr in arrays.items():
        np.testing.assert_array_equal(arr, expected[key], err_msg=key)
    assert result["total_cells"] == sum(int(a.max()) for k, a in arrays.items() if k.endswith("/cells"))
