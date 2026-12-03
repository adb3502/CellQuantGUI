"""Stale results after mask edits, the partial update, and the re-segmentation guard."""
import os
from pathlib import Path

import pandas as pd
import pytest

from tests.editor.stale_helpers import add_a2_masks, run_quant

REF = Path(__file__).parent / "fixtures" / "quant_reference.parquet"


def test_full_quantification_on_unedited_masks_unchanged(tiny_project):   # G7
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    df = run_quant(client, sid)
    if os.environ.get("CELLQUANT_WRITE_QUANT_REFERENCE") == "1":
        # Written once, with the worker as it was before Task 10.
        df.to_parquet(REF, index=False)
    pd.testing.assert_frame_equal(df, pd.read_parquet(REF), check_exact=True)
