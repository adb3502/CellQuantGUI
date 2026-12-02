"""Run eval cases through the engine's own loop, tools and validators.

Case format (``cases/<group>.toml``, one ``[[case]]`` each)::

    [[case]]
    id = "setup-dapi-gfp-mito"        # unique
    split = "train"                  # or "holdout"
    feature = "setup"                # chat | explain | setup | navigate | results | qc
    screen = "experiment"            # knowledge-base screen id (optional)
    control = "..."                  # focused control id (optional)
    message = "Can you set this experiment up for me?"
    fixture = { conditions = [...], sets = [...], channels = [...] }   # fixtures.py
    ui = { segmentation = { flow_threshold = 0.4 } }                 # the settings on screen
    [case.expect]                    # graders.py
    must_call = ["get_experiment_summary"]
    [[case.fake]]                    # the reference answer, step by step (offline runs)
    tool_calls = [["get_experiment_summary", {}]]
    [[case.fake]]
    text = "..."

Each case runs in its own temp folder (``cq eval …``: the path has a space),
with the engine's data, cache and log folders pointed into it, so nothing
reaches ``%ProgramData%\\CellQuant`` or a real project. The budget is set to
the maximum so a long run is never cut off by it.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import time
import tomllib
from contextlib import contextmanager
from dataclasses import asdict
from importlib import resources
from pathlib import Path

from cellquant.ai.evals.graders import GRADERS, CaseRun, grade

SPLITS = ("train", "holdout")
FEATURES = ("chat", "explain", "setup", "navigate", "results", "qc")
FIXTURE_KEYS = {"conditions", "sets", "channels", "files", "shape", "dtype", "dtypes", "kind", "kinds", "frames",
                "wavelengths", "saturate", "masks", "results", "read_only", "log_lines"}
CASE_KEYS = {"id", "split", "feature", "screen", "control", "message", "fixture", "ui", "expect", "fake", "group"}
LIVE_ENV = "CELLQUANT_AI_LIVE"
_ISOLATED = ("CELLQUANT_DATA_DIR", "CELLQUANT_CACHE_DIR", "CELLQUANT_LOG_DIR", "CELLQUANT_DB",
             "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS")


# ── Cases ──────────────────────────────────────────────────────────


def cases_dir() -> Path:
    return Path(str(resources.files("cellquant.ai.evals").joinpath("cases")))


def load_cases(folder: Path | None = None) -> list[dict]:
    out = []
    for path in sorted((folder or cases_dir()).glob("*.toml")):
        with open(path, "rb") as f:
            for case in tomllib.load(f).get("case", []):
                out.append({**case, "group": path.stem})
    return out


def check_case(case: dict) -> list[str]:
    """What is wrong with a case: unknown keys, ids that do not exist in the app."""
    from cellquant.ai.kb import load_kb
    from cellquant.ai.tools import TOOLS

    kb = load_kb()
    problems = []
    cid = case.get("id", "?")
    problems += [f"{cid}: unknown key {k}" for k in set(case) - CASE_KEYS]
    for key in ("id", "split", "message"):
        if not case.get(key):
            problems.append(f"{cid}: missing {key}")
    if case.get("split") not in SPLITS:
        problems.append(f"{cid}: split must be train or holdout")
    if case.get("feature", "chat") not in FEATURES:
        problems.append(f"{cid}: unknown feature")
    if case.get("screen") is not None and case["screen"] not in kb.screens:
        problems.append(f"{cid}: unknown screen {case['screen']}")
    if case.get("control") is not None and case["control"] not in kb.controls:
        problems.append(f"{cid}: unknown control {case['control']}")
    problems += [f"{cid}: unknown fixture key {k}" for k in set(case.get("fixture") or {}) - FIXTURE_KEYS]
    expect = case.get("expect") or {}
    problems += [f"{cid}: unknown expectation {k}" for k in set(expect) - set(GRADERS)]
    for t in [*expect.get("must_call", []), *expect.get("must_not_call", []), *expect.get("max_calls", {})]:
        if t not in TOOLS:
            problems.append(f"{cid}: unknown tool {t}")
    for p in expect.get("proposals", []):
        if "param_id" in p and p["param_id"] not in kb.params:
            problems.append(f"{cid}: unknown parameter {p['param_id']}")
        if "target" in p and p["target"] not in kb.screens and p["target"] not in kb.controls:
            problems.append(f"{cid}: unknown navigation target {p['target']}")
    for pid in expect.get("never_propose", []):
        if pid not in kb.params:
            problems.append(f"{cid}: unknown parameter {pid}")
    for step in case.get("fake") or []:
        for name, _ in step.get("tool_calls", []):
            if name not in TOOLS:
                problems.append(f"{cid}: reference answer calls unknown tool {name}")
    return problems


# ── One case ───────────────────────────────────────────────────────


@contextmanager
def isolated_engine_dirs(root: Path):
    """Point the engine's shared and per-user folders into ``root`` for the block."""
    from cellquant.auth import database

    saved = {k: os.environ.get(k) for k in _ISOLATED}
    os.environ["CELLQUANT_DATA_DIR"] = str(root / "shared data")
    os.environ["CELLQUANT_CACHE_DIR"] = str(root / "local cache")
    os.environ["CELLQUANT_LOG_DIR"] = str(root / "logs")
    for k in ("CELLQUANT_DB", "CELLQUANT_ADMIN_USER", "CELLQUANT_ADMIN_PASS"):
        os.environ.pop(k, None)
    database._WAL_ENABLED.clear()
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        database._WAL_ENABLED.clear()


def fake_provider_for(case: dict):
    """The offline provider: replays the case's reference answer."""
    from cellquant.ai.providers.fake import FakeProvider, FakeStep

    steps = []
    for s in case.get("fake") or []:
        steps.append(FakeStep(text=s.get("text", ""), tool_calls=[(n, dict(i)) for n, i in s.get("tool_calls", [])],
                              stop=s.get("stop")))
    return FakeProvider(steps)


async def run_case(case: dict, provider, workdir: Path) -> tuple[CaseRun, dict]:
    """Run one case; ``(what came out, {usage, latency_s})``."""
    from cellquant.ai.config import BUDGET_MAX, AiSettings
    from cellquant.ai.conversations import Conversation
    from cellquant.ai.evals.fixtures import build_session, write_fixture, write_log_lines
    from cellquant.ai.kb import load_kb
    from cellquant.ai.loop import TurnContext, run_turn
    from cellquant.ai.providers.base import UserTurn
    from cellquant.ai.tools import ToolContext
    from cellquant.ai.tools.untrusted import clean_message
    from cellquant.api.schemas.ai import AppState, UiSnapshot
    from cellquant.auth.middleware import CurrentUser

    kb = load_kb()
    fixture = case.get("fixture") or {}
    folder = write_fixture(fixture, workdir, case["id"])
    session = build_session(folder, fixture) if folder is not None else None
    if fixture.get("log_lines"):
        write_log_lines(list(fixture["log_lines"]))
    screen = case.get("screen")
    app_state = AppState(route=kb.screens[screen].route if screen else "", screen=screen,
                         focused_control=case.get("control"))
    settings = AiSettings(daily_budget=BUDGET_MAX)
    tool_ctx = ToolContext(session=session, ui=UiSnapshot(**(case.get("ui") or {})), app_state=app_state,
                           settings=settings, caps=provider.caps, kb=kb, queue=None, previews_consented=True)
    conv = Conversation(id=f"eval-{case['id']}", user_id=1)
    events: list[dict] = []

    async def emit(e):
        events.append(e)

    message = clean_message(case["message"])
    start = time.perf_counter()
    out = await run_turn(TurnContext(provider, settings, CurrentUser(1, "eval", "user"), conv, tool_ctx,
                                     case.get("feature", "chat")), message, emit)
    latency = time.perf_counter() - start
    answer = ""
    for e in events:
        if e["type"] == "text":
            answer += e["delta"]
        elif e["type"] == "retract":
            answer = ""
    results = [r.content for t in conv.transcript if isinstance(t, UserTurn) for r in t.tool_results]
    run = CaseRun(answer=answer, proposals=[e["proposal"] for e in events if e["type"] == "proposal"],
                  tools=list(out.tools), tool_results=results, message=message, outcome=out.outcome)
    return run, {"usage": asdict(out.usage), "latency_s": round(latency, 2)}


# ── A suite ────────────────────────────────────────────────────────


def _select(cases: list[dict], split: str, group: str | None) -> list[dict]:
    return [c for c in cases if (split == "all" or c["split"] == split) and (group is None or c["group"] == group)]


def make_provider(provider_id: str, case: dict):
    if provider_id == "fake":
        return fake_provider_for(case)
    live = os.environ.get(LIVE_ENV)
    if provider_id == "claude-cli":
        if live != "cli":
            raise SystemExit(f"a live run needs {LIVE_ENV}=cli")
        from cellquant.ai.providers import _build

        return _build("claude-cli")
    if provider_id == "anthropic":
        if live != "api":
            raise SystemExit(f"a live run needs {LIVE_ENV}=api (and ANTHROPIC_API_KEY)")
        from cellquant.ai.providers.anthropic_api import AnthropicApiProvider

        return AnthropicApiProvider()
    raise SystemExit(f"unknown provider {provider_id}")


def run_suite(provider_id: str = "fake", split: str = "all", out_dir: Path | None = None,
              group: str | None = None, cases: list[dict] | None = None) -> dict:
    """Run the selected cases; returns the report (also written to ``out_dir/report.json``)."""
    from cellquant.ai.kb import load_kb
    from cellquant.ai.store import init_ai_db
    from cellquant.auth import database

    selected = _select(cases if cases is not None else load_cases(), split, group)
    report: dict = {"provider": provider_id, "kb_version": load_kb().version, "split": split, "cases": {}}
    root = Path(tempfile.mkdtemp(prefix="cq eval "))
    try:
        with isolated_engine_dirs(root):
            async def init():
                await database.init_db()
                await init_ai_db()

            asyncio.run(init())
            for case in selected:
                entry: dict = {"split": case["split"], "group": case["group"]}
                if provider_id == "fake" and not case.get("fake"):
                    entry.update(passed=None, skipped="no reference answer")
                    report["cases"][case["id"]] = entry
                    continue
                workdir = root / f"case {case['id']}"
                workdir.mkdir()
                run, meta = asyncio.run(run_case(case, make_provider(provider_id, case), workdir))
                results = grade(case, run)
                entry.update(passed=all(r.passed for r in results), outcome=run.outcome, **meta,
                             graders={r.name: {"passed": r.passed, "detail": r.detail} for r in results})
                report["cases"][case["id"]] = entry
    finally:
        shutil.rmtree(root, ignore_errors=True)
    for s in SPLITS:
        graded = [e for e in report["cases"].values() if e["split"] == s and e["passed"] is not None]
        report[s] = sum(1 for e in graded if e["passed"])
        report[f"{s}_total"] = len(graded)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def compare(baseline: dict, report: dict) -> tuple[bool, str]:
    """Whether ``report`` keeps the baseline's holdout pass count (a prompt change
    is kept only if it does not lower it)."""
    if baseline.get("provider") is None or baseline.get("holdout") is None:
        return True, "the baseline has no live run; nothing to compare"
    before, after = int(baseline["holdout"]), int(report.get("holdout", 0))
    if after < before:
        return False, f"holdout passes dropped from {before} to {after}"
    return True, f"holdout passes {before} -> {after}"
