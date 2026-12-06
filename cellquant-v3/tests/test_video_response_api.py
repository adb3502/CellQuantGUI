"""Population response analytics: per video, per condition, mean trace."""
import asyncio
import json

import numpy as np
import pandas as pd
import pytest

from cellquant.core.quantification.temporal import TemporalConfig
from cellquant.sessions.models import Session


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture
def sess(tmp_path, monkeypatch):
    s = Session(id="sid", directory=tmp_path / "sess")
    import cellquant.api.routers.video as video_router
    monkeypatch.setattr(video_router, "get_session", lambda sid: s)
    return s


def _summary():
    # v1: two responders (latency 4 s and 8 s), one silent cell
    # v2: one responder; both videos are condition Ach. Epi: none respond.
    r = dict(is_responder=True)
    return pd.DataFrame([
        {"Condition": "Ach", "ImageSet": "v1", "CellID": 1, **r, "latency_s": 4.0,
         "amplitude_dF_F0": 1.0, "fwhm_s": 10.0, "n_oscillations": 1,
         "oscillation_freq_per_min": 1.0},
        {"Condition": "Ach", "ImageSet": "v1", "CellID": 2, **r, "latency_s": 8.0,
         "amplitude_dF_F0": 3.0, "fwhm_s": 20.0, "n_oscillations": 3,
         "oscillation_freq_per_min": 3.0},
        {"Condition": "Ach", "ImageSet": "v1", "CellID": 3, "is_responder": False,
         "latency_s": None, "amplitude_dF_F0": 0.01, "fwhm_s": None,
         "n_oscillations": 0, "oscillation_freq_per_min": None},
        {"Condition": "Ach", "ImageSet": "v2", "CellID": 1, **r, "latency_s": 6.0,
         "amplitude_dF_F0": 2.0, "fwhm_s": 15.0, "n_oscillations": 2,
         "oscillation_freq_per_min": 2.0},
        {"Condition": "Epi", "ImageSet": "v3", "CellID": 1, "is_responder": False,
         "latency_s": None, "amplitude_dF_F0": 0.0, "fwhm_s": None,
         "n_oscillations": 0, "oscillation_freq_per_min": None},
    ])


class TestPerCellColumns:
    def test_summary_table_has_response_columns(self):
        from cellquant.tasks.worker import _build_trace_tables

        stack = np.full((40, 8, 8), 100.0)
        stack[15:25, 0:4, 0:4] = 200.0  # cell 1 responds 5 frames after stim
        masks = np.zeros((8, 8), np.int32)
        masks[0:4, 0:4] = 1
        masks[4:8, 4:8] = 2
        cfg = TemporalConfig(baseline_mode="stim_frame", stim_frame=10, interval_s=1.0)
        _, summ = _build_trace_tables(stack, masks, "A", "v", cfg,
                                      subtract_background=False)
        c1 = summ[summ.CellID == 1].iloc[0]
        c2 = summ[summ.CellID == 2].iloc[0]
        assert bool(c1.is_responder) and not bool(c2.is_responder)
        assert c1.latency_s == pytest.approx(5.0)
        assert c1.amplitude_dF_F0 == pytest.approx(1.0)
        assert c1.fwhm_s == pytest.approx(10.0)
        assert c1.n_oscillations == 1
        assert c1.time_to_peak_from_stim_s == pytest.approx(5.0)
        assert pd.isna(c2.latency_s)


class TestSummaryEndpointJson:
    def test_nan_cells_serialise_as_null(self, sess):
        """NaN (no latency for a silent cell, no decay fit) must not 500."""
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        import cellquant.api.routers.video as video_router

        sess.trace_summary_df = _summary()
        app = FastAPI()
        app.include_router(video_router.router)
        r = TestClient(app).get("/video/summary/sid")
        assert r.status_code == 200
        rows = r.json()["rows"]
        assert rows[2]["latency_s"] is None
        assert rows[0]["latency_s"] == 4.0


class TestPerVideo:
    def test_responders_use_the_stimulus_locked_flag(self, sess):
        from cellquant.api.routers.video import get_per_video_summary

        sess.trace_summary_df = _summary()
        v1 = _run(get_per_video_summary("sid"))["videos"][0]
        assert v1["n_responders"] == 2
        assert v1["pct_responders"] == pytest.approx(66.67, abs=0.01)

    def test_stats_are_over_responders_only(self, sess):
        from cellquant.api.routers.video import get_per_video_summary

        sess.trace_summary_df = _summary()
        st = _run(get_per_video_summary("sid"))["videos"][0]["response"]
        assert st["latency_s"]["mean"] == pytest.approx(6.0)
        assert st["latency_s"]["n"] == 2
        # SEM = sd(ddof=1)/sqrt(n) = 2.828/1.414 = 2
        assert st["latency_s"]["sem"] == pytest.approx(2.0)
        # the silent cell's tiny amplitude is NOT averaged in
        assert st["amplitude_dF_F0"]["mean"] == pytest.approx(2.0)
        assert st["n_oscillations"]["mean"] == pytest.approx(2.0)

    def test_no_responders_is_json_safe(self, sess):
        from cellquant.api.routers.video import get_per_video_summary

        sess.trace_summary_df = _summary()
        out = _run(get_per_video_summary("sid"))
        json.dumps(out, allow_nan=False)
        v3 = out["videos"][2]
        assert v3["n_responders"] == 0
        assert v3["response"]["latency_s"]["mean"] is None


class TestPerCondition:
    def test_pools_cells_across_videos(self, sess):
        from cellquant.api.routers.video import get_per_condition_summary

        sess.trace_summary_df = _summary()
        rows = _run(get_per_condition_summary("sid"))["conditions"]
        ach = rows[0]
        assert ach["condition"] == "Ach"
        assert ach["n_videos"] == 2
        assert ach["n_cells"] == 4
        assert ach["n_responders"] == 3
        assert ach["response"]["latency_s"]["mean"] == pytest.approx(6.0)
        assert ach["response"]["latency_s"]["n"] == 3


def _traces():
    rows = []
    # v1: cells 1, 2 respond (dff 1 and 3 at frame 2), cell 3 flat
    vals = {1: [0, 0, 1, 0], 2: [0, 0, 3, 0], 3: [0, 0, 0, 0]}
    for cid, v in vals.items():
        for f, d in enumerate(v):
            rows.append({"Condition": "Ach", "ImageSet": "v1", "CellID": cid,
                         "Frame": f, "Time_s": f * 0.5, "dF_F0": d})
    for f, d in enumerate([0, 0, 2, 0]):
        rows.append({"Condition": "Ach", "ImageSet": "v2", "CellID": 1,
                     "Frame": f, "Time_s": f * 0.5, "dF_F0": d})
    return pd.DataFrame(rows)


class TestMeanTrace:
    def test_mean_and_sem_of_responders_in_one_video(self, sess):
        from cellquant.api.routers.video import get_mean_trace

        sess.trace_summary_df = _summary()
        sess.traces_df = _traces()
        out = _run(get_mean_trace("sid", "Ach", image_set="v1", cells="responders"))
        assert out["n_cells"] == 2
        assert out["mean"][2] == pytest.approx(2.0)
        assert out["sem"][2] == pytest.approx(1.0)
        assert out["time_s"] == [0.0, 0.5, 1.0, 1.5]

    def test_all_cells(self, sess):
        from cellquant.api.routers.video import get_mean_trace

        sess.trace_summary_df = _summary()
        sess.traces_df = _traces()
        out = _run(get_mean_trace("sid", "Ach", image_set="v1", cells="all"))
        assert out["n_cells"] == 3
        assert out["mean"][2] == pytest.approx(4 / 3)

    def test_whole_condition_pools_videos(self, sess):
        from cellquant.api.routers.video import get_mean_trace

        sess.trace_summary_df = _summary()
        sess.traces_df = _traces()
        out = _run(get_mean_trace("sid", "Ach", image_set=None, cells="responders"))
        assert out["n_cells"] == 3
        assert out["mean"][2] == pytest.approx(2.0)

    def test_reports_the_stimulus_frame(self, sess):
        from cellquant.api.routers.video import get_mean_trace

        sess.trace_summary_df = _summary()
        sess.traces_df = _traces()
        sess.video_params = {"stim_frame": 1}
        out = _run(get_mean_trace("sid", "Ach", image_set="v1", cells="all"))
        assert out["stimulus_frame"] == 1

    def test_no_responders_is_empty_not_nan(self, sess):
        from cellquant.api.routers.video import get_mean_trace

        sess.trace_summary_df = _summary()
        sess.traces_df = _traces().assign(Condition="Epi", ImageSet="v3")
        out = _run(get_mean_trace("sid", "Epi", image_set="v3", cells="responders"))
        json.dumps(out, allow_nan=False)
        assert out["n_cells"] == 0
        assert out["mean"] == []

    def test_bad_cells_value_is_400(self, sess):
        from fastapi import HTTPException
        from cellquant.api.routers.video import get_mean_trace

        sess.trace_summary_df = _summary()
        sess.traces_df = _traces()
        with pytest.raises(HTTPException) as e:
            _run(get_mean_trace("sid", "Ach", image_set="v1", cells="some"))
        assert e.value.status_code == 400


async def _bytes(resp):
    return b"".join([c if isinstance(c, bytes) else c.encode()
                     async for c in resp.body_iterator])


class TestExports:
    def test_per_video_csv_flattens_every_statistic(self, sess):
        import io
        from cellquant.api.routers.video import export_video_csv

        sess.trace_summary_df = _summary()
        df = pd.read_csv(io.BytesIO(_run(_bytes(_run(export_video_csv("sid", kind="per_video"))))))
        assert len(df) == 3
        row = df[df.image_set == "v1"].iloc[0]
        assert row.n_responders == 2
        assert row["latency_s_mean"] == pytest.approx(6.0)
        assert row["latency_s_sem"] == pytest.approx(2.0)
        assert row["latency_s_median"] == pytest.approx(6.0)
        assert row["latency_s_n"] == 2

    def test_per_condition_csv(self, sess):
        import io
        from cellquant.api.routers.video import export_video_csv

        sess.trace_summary_df = _summary()
        df = pd.read_csv(io.BytesIO(_run(_bytes(_run(export_video_csv("sid", kind="per_condition"))))))
        assert list(df.condition) == ["Ach", "Epi"]
        assert df.iloc[0].n_videos == 2

    def test_export_all_zip_holds_every_table(self, sess):
        import io
        import zipfile
        from cellquant.api.routers.video import export_video_all

        sess.trace_summary_df = _summary()
        sess.traces_df = _traces()
        resp = _run(export_video_all("sid"))
        z = zipfile.ZipFile(io.BytesIO(_run(_bytes(resp))))
        assert sorted(z.namelist()) == [
            "video_per_cell.csv", "video_per_condition.csv",
            "video_per_video.csv", "video_traces.csv"]
        per_cell = pd.read_csv(z.open("video_per_cell.csv"))
        assert "latency_s" in per_cell and len(per_cell) == 5
        assert "attachment" in resp.headers["content-disposition"]


class TestNoVideoRunYet:
    """The Video page opens on projects that never ran a video analysis: that is a state, not a missing
    resource, so the page's first requests answer quietly (no 404 in the console)."""

    def test_summary_is_an_empty_list(self, sess):
        from cellquant.api.routers.video import get_video_summary

        assert _run(get_video_summary("sid")) == {"rows": [], "n_cells": 0}

    def test_info_says_whether_this_video_has_traces(self, sess, monkeypatch):
        import cellquant.api.routers.video as video_router
        import cellquant.core.io.timelapse_view as timelapse_view

        monkeypatch.setattr(video_router, "_video_path", lambda s, c, b: "video.tif")
        monkeypatch.setattr(video_router, "_load_video_masks", lambda s, c, b: None)
        monkeypatch.setattr(timelapse_view, "frame_count", lambda path: 12)
        assert _run(video_router.get_video_info("sid", "Ach", "v1"))["has_traces"] is False
        sess.traces_df = pd.DataFrame([{"Condition": "Ach", "ImageSet": "v1", "CellID": 1, "Frame": 0, "dF_F0": 0.0}])
        assert _run(video_router.get_video_info("sid", "Ach", "v1"))["has_traces"] is True
        assert _run(video_router.get_video_info("sid", "Ach", "v2"))["has_traces"] is False
