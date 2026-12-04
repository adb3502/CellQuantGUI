"""Nucleus/cytoplasm measurements with the editor: the edited nuclear mask is
the image's nuclei source, an edit makes the results stale, and a partial
update equals a full run (plan 2026-12-04, Task 4)."""
import pandas as pd

from tests.editor.stale_helpers import (
    add_a2_masks, commit_edit, fingerprint, last_run, manifest, mask_file, run_quant, run_update,
    session_of, stale,
)
from tests.editor.test_stale_update import nuclei, nuclei_calls

REGION = {"nuclear_quant_markers": ["GFP"], "cyto_quant_markers": ["GFP"]}


def exact(a, b):
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_worker_uses_edited_nuclear_mask_when_present(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    run_quant(client, sid, **REGION)
    assert nuclei_calls(stub_cellpose, out) == [("c1", "A1"), ("c1", "A2"), ("c2", "A1"), ("c2", "A2")]
    commit_edit(client, sid, out, "c1", "A1", nuclei(), kind="nuclear")
    stub_cellpose.calls.clear()
    df = run_quant(client, sid, **REGION)
    assert nuclei_calls(stub_cellpose, out) == [("c1", "A2"), ("c2", "A1"), ("c2", "A2")]
    rec = last_run(out)
    assert rec["images"]["c1/A1"]["nuclei_source"]["source"] == "edited_mask"
    assert rec["images"]["c1/A2"]["nuclei_source"]["source"] == "automatic"
    assert manifest(out)["images"]["c1"]["A1"]["nuclear_fp"] == \
        fingerprint(mask_file(out, "c1", "A1", "_nuclear_masks.npy"))
    # the edited nuclei (10x10 squares) are what was measured
    a1 = df[(df.Condition == "c1") & (df.ImageSet == "A1")]
    assert set(a1["GFP_Nuc_Area"].dropna()) <= {100.0}


def test_editing_a_nuclear_mask_marks_results_stale_when_region_markers_were_measured(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    run_quant(client, sid, **REGION)
    assert stale(client, sid)["ctcf"] == []
    commit_edit(client, sid, out, "c1", "A1", nuclei(), kind="nuclear")
    s = stale(client, sid)
    assert s["ctcf"] == [{"condition": "c1", "base_name": "A1", "kinds": ["nuclear"]}]
    assert s["ctcf_update"] == "partial"
    from cellquant.editor.stale import image_status
    assert image_status(session_of(sid), "c1", "A1")["stale"]


def test_partial_update_equals_full_run_with_region_markers(tiny_project, stub_cellpose):
    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    run_quant(client, sid, **REGION)
    commit_edit(client, sid, out, "c1", "A1", nuclei(), kind="nuclear")
    stub_cellpose.calls.clear()
    run_update(client, sid)
    assert nuclei_calls(stub_cellpose, out) == []          # only c1/A1 recomputed, from its edited file
    rec = last_run(out)
    assert rec["partial"] is True and set(rec["images"]) == {"c1/A1"}
    after = session_of(sid).results_df.copy()
    assert "GFP_Cyto_CTCF" in after.columns and "has_nucleus" in after.columns
    exact(after, run_quant(client, sid, **REGION))


def test_the_route_refuses_unknown_region_markers(tiny_project):
    client, sid, out = tiny_project
    from tests.editor.conftest import API
    from tests.editor.stale_helpers import QUANT_BODY

    r = client.post(f"{API}/quantification/run",
                    json={"session_id": sid, **QUANT_BODY, "cyto_quant_markers": ["NotAMarker"]})
    assert r.status_code == 400 and "NotAMarker" in r.json()["detail"]


def test_the_route_refuses_region_markers_without_a_nuclear_channel(tiny_project):
    client, sid, out = tiny_project
    from tests.editor.conftest import API
    from tests.editor.stale_helpers import QUANT_BODY

    session = session_of(sid)
    for c in session.conditions.values():
        c["nuclear_suffix"] = None
    (session.channel_config or {}).pop("nuclear_suffix", None)
    r = client.post(f"{API}/quantification/run", json={"session_id": sid, **QUANT_BODY, **REGION})
    assert r.status_code == 400 and "nuclear channel" in r.json()["detail"]


def test_empty_region_values_reach_the_results_screens_as_empty(tiny_project, stub_cellpose):
    """Cells without a nucleus have NaN region values: the results page and the
    chart data must send them as null (JSON has no NaN), not fail."""
    import math

    from tests.editor.conftest import API

    client, sid, out = tiny_project
    add_a2_masks(out, sid)
    df = run_quant(client, sid, **REGION)
    assert (~df["has_nucleus"]).any() and df["GFP_Nuc_CTCF"].isna().any()
    r = client.get(f"{API}/quantification/results/{sid}/page/0")
    assert r.status_code == 200, r.text[:300]
    body = r.json()
    rows = body["data"]
    assert "GFP_Cyto_Mean" in body["columns"] and "has_nucleus" in body["columns"]
    empty = [row for row in rows if row["has_nucleus"] is False]
    assert empty and all(row["GFP_Nuc_CTCF"] is None for row in empty)
    assert all(not (isinstance(v, float) and math.isnan(v)) for row in rows for v in row.values())
    r = client.get(f"{API}/quantification/chart-data/{sid}")
    assert r.status_code == 200, r.text[:300]
    for path in (f"summary/{sid}", f"qc-summary/{sid}"):
        r = client.get(f"{API}/quantification/{path}")
        assert r.status_code == 200, (path, r.text[:300])
    summary = client.get(f"{API}/quantification/summary/{sid}").json()
    keys = {k for c in summary["per_condition"] for k in c}
    assert "GFP_mean" in keys and not any(k.startswith(("GFP_Nuc", "GFP_Cyto")) for k in keys)
