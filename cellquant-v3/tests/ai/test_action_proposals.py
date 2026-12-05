"""Task 13 (engine half): run and export proposals.

Nothing is run or exported by the assistant. ``propose_run`` and
``propose_export`` only make cards; the page applies them through its own
buttons, after ``/apply`` re-checks the proposal against the experiment as it
is now, with the same permission checks as doing it by hand (423 on a
read-only project). A segmentation run is refused whenever any image set has
masks, so the assistant can never start a run over masks (edited or not).
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cellquant.ai.providers.base import ToolCall
from cellquant.ai.providers.fake import FakeStep
from cellquant.ai.tools import TOOLS, execute
from cellquant.ai.tools.proposals import (
    BUSY,
    EXPORT_READ_ONLY,
    MASKS_EXIST,
    NO_MASKS,
    NO_RESULTS,
    NO_ROI_MASKS,
    READ_ONLY,
    REPLACES_RESULTS,
)
from cellquant.api.schemas.ai import ExportSpec, RunSpec

from .conftest import API, activity_rows, snapshot
from .test_chat_api import Chat, proposals
from .test_tools import make_ctx


def run(ctx, name, args):
    return asyncio.run(execute(ctx, ToolCall("c1", name, args)))


def refusal(ctx, name, args) -> str:
    r, p, _ = run(ctx, name, args)
    assert r.is_error and p is None, r.content
    return r.content


def save_mask(session, condition="ctrl", base="A1"):
    path = Path(session.directory) / "masks" / condition / f"{base}_masks.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    m = np.zeros((200, 300), np.int32)
    m[10:40, 10:40] = 1
    np.save(path, m)


def save_results(session):
    session.results_df = pd.DataFrame({"Condition": ["ctrl"] * 3, "ImageSet": ["A1"] * 3, "CellID": [1, 2, 3],
                                       "Area": [100.0, 120.0, 90.0], "GFP_CTCF": [10.0, 12.0, 11.0]})


SEG = {"action": "segmentation", "reason": "no masks yet"}
QUANT = {"action": "quantification", "reason": "masks are ready"}


# ── propose_run ────────────────────────────────────────────────────


def test_run_segmentation_proposed_when_no_image_set_has_masks(project):
    before = snapshot(Path(project.directory).parent)
    r, p, cats = run(make_ctx(project), "propose_run", SEG)
    assert not r.is_error and p.kind == "run" and p.session_id == project.id
    assert p.run == RunSpec(action="segmentation", image_sets=4, notes=())
    assert p.navigate.control == "segmentation.run"
    assert snapshot(Path(project.directory).parent) == before  # checking masks wrote nothing


def test_run_segmentation_refused_when_masks_exist(project):
    save_mask(project, "ctrl", "A2")  # one image set is enough
    assert MASKS_EXIST in refusal(make_ctx(project), "propose_run", SEG)
    project.masks = {}


def test_run_segmentation_refused_when_masks_are_only_in_memory(project):
    project.masks = {"ctrl": {"A1": np.ones((5, 5), np.int32)}}
    try:
        assert MASKS_EXIST in refusal(make_ctx(project), "propose_run", SEG)
    finally:
        project.masks = {}


def test_run_refused_read_only(project):
    project.read_only, project.locked_by = True, "zoe"
    assert READ_ONLY in refusal(make_ctx(project), "propose_run", SEG)
    assert READ_ONLY in refusal(make_ctx(project), "propose_run", QUANT)


def test_run_refused_while_the_experiment_is_busy(project):
    class Busy:
        def session_busy(self, sid):
            return sid == project.id

    assert BUSY in refusal(make_ctx(project, queue=Busy()), "propose_run", SEG)


def test_quantification_without_masks_refused(project):
    assert NO_MASKS in refusal(make_ctx(project), "propose_run", QUANT)


def test_quantification_proposal_warns_replacing_results(project):
    save_mask(project)
    _, p, _ = run(make_ctx(project), "propose_run", QUANT)
    assert p.run.action == "quantification" and p.run.notes == ()
    save_results(project)
    _, p, _ = run(make_ctx(project), "propose_run", QUANT)
    assert p.run.notes == (REPLACES_RESULTS,) and p.navigate.control == "quantification.run"


def test_run_input_has_no_start_fresh_or_target_options(project):
    for extra in ({"fresh": True}, {"overwrite": True}, {"conditions": ["ctrl"]}, {"path": "C:\\x"}):
        assert "Extra inputs" in refusal(make_ctx(project), "propose_run", {**SEG, **extra})
    assert set(RunSpec.model_fields) == {"action", "image_sets", "notes"}


# ── propose_export ─────────────────────────────────────────────────


@pytest.mark.parametrize("fmt", ["csv", "excel"])
def test_export_requires_results(project, fmt):
    assert NO_RESULTS in refusal(make_ctx(project), "propose_export", {"format": fmt, "reason": "r"})
    save_results(project)
    _, p, _ = run(make_ctx(project), "propose_export", {"format": fmt, "reason": "r"})
    assert p.kind == "export" and p.export == ExportSpec(format=fmt)
    assert p.navigate.control == f"results.export_{fmt}"


def test_roi_export_requires_masks(project):
    save_results(project)
    assert NO_ROI_MASKS in refusal(make_ctx(project), "propose_export", {"format": "rois", "reason": "r"})
    save_mask(project)
    _, p, _ = run(make_ctx(project), "propose_export", {"format": "rois", "reason": "r"})
    assert p.export.format == "rois"


def test_export_refused_read_only(project):
    save_results(project)
    project.read_only, project.locked_by = True, "zoe"
    assert EXPORT_READ_ONLY in refusal(make_ctx(project), "propose_export", {"format": "csv", "reason": "r"})


def test_export_takes_no_path_or_file_name(project):
    save_results(project)
    for extra in ({"path": "C:\\Users\\x.csv"}, {"file_name": "x.csv"}, {"folder": "C:\\"}):
        assert "Extra inputs" in refusal(make_ctx(project), "propose_export", {"format": "csv", "reason": "r",
                                                                               **extra})


def test_no_tool_can_overwrite_or_delete():
    assert not [n for n in TOOLS if re.search(r"delete|remove|overwrite|resegment|fresh|write|save", n)]
    assert {n for n in TOOLS if not n.startswith(("get_", "lookup_", "find_"))} == {
        "propose_channel_roles", "propose_export", "propose_navigation", "propose_run", "propose_settings"}


# ── /apply re-checks against the experiment as it is now ───────────


@pytest.fixture
def chat(client):
    from cellquant.ai.conversations import STORE
    from cellquant.ai.providers import set_provider_for_test
    from cellquant.ai.providers.fake import FakeProvider

    provider = FakeProvider([])
    set_provider_for_test(provider)
    yield Chat(client, provider)
    set_provider_for_test(None)
    STORE.clear()


def _card(chat, project, tool, args):
    ev = chat("do it", session_id=project.id, script=[FakeStep(tool_calls=[(tool, args)]), FakeStep(text="ok")])
    [p] = proposals(ev)
    return p


def _apply(chat, pid, session_id):
    return chat.client.post(f"{API}/ai/proposals/{pid}/apply", headers=chat.login("alice"),
                            json={"session_id": session_id})


def test_apply_run_ok_and_logged(chat, project):
    p = _card(chat, project, "propose_run", SEG)
    assert p["run"] == {"action": "segmentation", "image_sets": 4, "notes": []}
    r = _apply(chat, p["id"], project.id)
    assert r.status_code == 200 and r.json()["run"]["action"] == "segmentation"
    row = next(r for r in activity_rows() if r["action"] == "ai_proposal")
    assert row["detail"] == {"kind": "run", "param_ids": [], "outcome": "checked"}


def test_apply_segmentation_refused_once_masks_exist(chat, project):
    p = _card(chat, project, "propose_run", SEG)
    save_mask(project, "ctrl", "A1")  # e.g. the person ran it by hand meanwhile
    r = _apply(chat, p["id"], project.id)
    assert r.status_code == 409 and r.json()["detail"] == MASKS_EXIST


def test_apply_run_refused_read_only_423(chat, project):
    p = _card(chat, project, "propose_run", SEG)
    project.read_only, project.locked_by = True, "zoe"
    r = _apply(chat, p["id"], project.id)
    assert r.status_code == 423 and r.json() == {"detail": "Project is open read-only — in use by zoe"}


def test_apply_export_refused_once_results_are_gone(chat, project):
    save_results(project)
    p = _card(chat, project, "propose_export", {"format": "excel", "reason": "r"})
    project.results_df = None
    r = _apply(chat, p["id"], project.id)
    assert r.status_code == 409 and r.json()["detail"] == NO_RESULTS


def test_apply_run_needs_the_same_open_experiment(chat, project):
    p = _card(chat, project, "propose_run", SEG)
    assert _apply(chat, p["id"], None).status_code == 409
    assert _apply(chat, p["id"], "another-session").status_code == 409
