"""A partial update never reuses per-image rows computed under older
measurement rules (plan 2026-12-04): the rules are part of what a kept frame
must match, like the settings and the calibration frames."""
import pandas as pd

from cellquant.tasks import worker
from tests.editor.conftest import make_mask
from tests.editor.stale_helpers import add_a2_masks, commit_edit, last_run, run_quant, run_update, session_of


def without(labels, cid):
    m = labels.copy()
    m[m == cid] = 0
    return m


def test_frames_of_older_measurement_rules_are_not_reused(tiny_project, monkeypatch):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    run_quant(client, sid)
    commit_edit(client, sid, out, "c1", "A1", without(make_mask(), 2))
    monkeypatch.setattr(worker, "MEASUREMENT_RULES", worker.MEASUREMENT_RULES + "-next")
    run_update(client, sid)
    rec = last_run(out)
    assert rec.get("reused", []) == []
    assert set(rec["images"]) == {"c1/A1", "c1/A2", "c2/A1", "c2/A2"}
    assert rec["measurement_rules"] == worker.MEASUREMENT_RULES
    pd.testing.assert_frame_equal(session_of(sid).results_df.copy(), run_quant(client, sid), check_exact=True)
