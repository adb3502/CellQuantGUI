"""Task 3: the knowledge base generated from the code, and its drift tests."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import get_args

import pytest

from cellquant.ai.kb import KB_DIR, KbValueError, load_kb, render_kb, validate_value
from cellquant.core.quantification.background import BackgroundMethod

from .conftest import API, auth_headers

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "make_ai_kb.py"
NUMERIC = ("int", "float")
SCREENS = {"experiment", "segmentation", "editor", "quantification", "results", "heatmap", "logs",
           "tracking", "video", "sabetagal", "training", "nellie", "admin"}
CONCEPTS = {"ctcf", "background", "mad_outliers", "jc1_ratio", "mask", "roi", "condition", "image_set",
            "channel_suffix", "flat_field", "qc_filters", "cellpose_sam"}
NON_PARAM_CONTROLS = {"experiment.folder", "experiment.channel_table", "segmentation.run", "quantification.run",
                      "results.export_csv", "results.export_excel", "results.export_rois", "editor.canvas",
                      "admin.ai", "editor.tool.select", "editor.tool.brush", "editor.tool.erase",
                      "editor.tool.draw", "editor.tool.split", "editor.tool.wand", "editor.mask_menu",
                      "editor.imagej_menu", "editor.kind_switcher"}


def generated() -> list[dict]:
    return json.loads((KB_DIR / "params.generated.json").read_text(encoding="utf-8"))


def generated_ids() -> set[str]:
    return {p["id"] for p in generated()}


def notes() -> dict:
    return tomllib.loads((KB_DIR / "params.toml").read_text(encoding="utf-8"))


def run_script(*args, env_extra=None):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), **(env_extra or {})}
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env,
                          cwd=ROOT, timeout=120)


# ── Drift between the code and the knowledge base ──────────────────


def test_generated_files_are_current():
    r = run_script("--check")
    assert r.returncode == 0, r.stderr


def test_check_fails_when_a_generated_file_is_stale(tmp_path, monkeypatch):
    """--check really compares: a copy of the KB with one edit is reported."""
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        import make_ai_kb
    finally:
        sys.path.remove(str(SCRIPT.parent))
    for name in ("params.toml", "screens.toml", "params.generated.json", "controls.generated.json"):
        (tmp_path / name).write_bytes((KB_DIR / name).read_bytes())
    rows = json.loads((tmp_path / "params.generated.json").read_text(encoding="utf-8"))
    rows[0]["default"] = "changed"
    (tmp_path / "params.generated.json").write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(make_ai_kb, "KB_DIR", tmp_path)
    assert make_ai_kb.check() == 1


def test_crlf_checkout_is_not_drift(tmp_path, monkeypatch):
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        import make_ai_kb
    finally:
        sys.path.remove(str(SCRIPT.parent))
    for name in ("params.toml", "screens.toml", "params.generated.json", "controls.generated.json"):
        (tmp_path / name).write_bytes((KB_DIR / name).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    monkeypatch.setattr(make_ai_kb, "KB_DIR", tmp_path)
    assert make_ai_kb.check() == 0


def test_every_code_parameter_has_notes():
    assert generated_ids() - set(load_kb().params) == set()


def test_no_orphan_notes():
    assert set(notes()) - generated_ids() == set()


def test_generated_ids_cover_every_source_field():
    """A new field on a request model shows up as a new parameter id."""
    from cellquant.api.schemas.quantification import QCFilterParams
    from cellquant.api.schemas.segmentation import SegmentationRequest

    ids = generated_ids()
    assert {f"quantification.qc.{f}" for f in QCFilterParams.model_fields} <= ids
    assert {f"segmentation.{f}" for f in SegmentationRequest.model_fields} - ids == {
        "segmentation.session_id", "segmentation.condition_overrides", "segmentation.channels",
        "segmentation.custom_model_path"}


def test_frontend_params_present():
    ids = generated_ids()
    for field in ("role", "name", "color", "useForSegmentation", "quantify", "isMitochondrial",
                  "isNuclearQuant", "isCytoQuant", "excluded"):
        assert f"experiment.channel.{field}" in ids


def test_numeric_params_have_ranges_and_defaults_inside():
    for p in load_kb().params.values():
        if p.type in NUMERIC:
            assert p.range is not None, p.id
            lo, hi = p.range
            assert lo < hi, p.id
            assert p.default is None or lo <= p.default <= hi, p.id
        else:
            assert p.range is None, p.id


def test_hand_chosen_ranges_say_so():
    for pid, note in notes().items():
        assert ("range_note" not in note) or ("range" in note), pid


def test_known_values():
    kb = load_kb()
    flow = kb.params["segmentation.flow_threshold"]
    assert flow.default == 0.4 and flow.range == (0, 3)
    assert kb.params["segmentation.cellprob_threshold"].range == (-6, 6)
    assert kb.params["segmentation.diameter"].range == (0, 500)
    assert kb.params["segmentation.min_size"].range == (1, 1000)
    assert kb.params["segmentation.batch_size"].range == (1, 32)
    assert kb.params["quantification.outlier_threshold"].default == 3.5
    assert kb.params["quantification.outlier_threshold"].range == (1, 10)
    assert kb.params["quantification.qc.area_iqr_factor"].range == (0.5, 5)
    for name in ("min_solidity", "max_eccentricity", "min_circularity"):
        assert kb.params[f"quantification.qc.{name}"].range == (0, 1)
    assert kb.params["quantification.qc.max_aspect_ratio"].range == (1, 10)
    assert set(kb.params["quantification.background_method"].choices) == set(get_args(BackgroundMethod))
    assert kb.params["video.baseline_mode"].choices == ["fraction", "stim_frame", "auto"]


def test_every_choice_has_a_note():
    kb = load_kb()
    for method in get_args(BackgroundMethod):
        assert f"background.{method}" in kb.concepts, method


def test_concepts_present():
    assert CONCEPTS <= set(load_kb().concepts)


def test_choices_come_from_one_place():
    gen = {p["id"]: p for p in generated()}
    for pid, note in notes().items():
        if "choices" in note:
            assert gen[pid]["choices"] is None, f"{pid}: choices are in the code and in params.toml"
            assert gen[pid]["type"] in ("str", "list[str]"), pid


# ── Notes a biologist can read ─────────────────────────────────────

CODE_NAME = re.compile(r"\b[a-z]+_[a-z0-9_]+\b")


def test_every_note_is_complete():
    kb = load_kb()
    for p in kb.params.values():
        assert p.label and p.plain and p.when_to_change, p.id
        assert p.screen in SCREENS, p.id
        assert p.control in ("", p.id), p.id
        if p.type in NUMERIC:
            assert p.raise_ and p.lower, p.id


def test_plain_notes_are_short_and_free_of_code_names():
    for p in load_kb().params.values():
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", p.plain.strip()) if s]
        assert 1 <= len(sentences) <= 4, (p.id, len(sentences))
        for field in (p.plain, p.when_to_change, p.raise_, p.lower, p.pitfalls):
            assert not CODE_NAME.search(field), (p.id, CODE_NAME.search(field).group(0))
            assert "<" not in field and ">" not in field, p.id


def test_concept_and_screen_texts_free_of_code_names():
    kb = load_kb()
    for c in kb.concepts.values():
        assert c.title and c.text and not CODE_NAME.search(c.text), c.id
    for s in kb.screens.values():
        assert s.title and s.purpose and s.steps, s.id


# ── Screens and controls ───────────────────────────────────────────


def test_screens_present_with_routes():
    kb = load_kb()
    assert set(kb.screens) == SCREENS
    for s in kb.screens.values():
        assert s.route == "/" + s.id, s.id


def test_controls_reference_known_screens_and_params():
    kb = load_kb()
    for c in kb.controls.values():
        assert c.screen in kb.screens, c.id
        assert c.anchor, c.id
        if c.param_id is not None:
            assert c.param_id in kb.params and c.id == c.param_id, c.id
            assert kb.params[c.param_id].screen == c.screen, c.id
    shown = {p.id for p in kb.params.values() if p.control}
    assert shown == {c.param_id for c in kb.controls.values() if c.param_id}
    assert NON_PARAM_CONTROLS <= set(kb.controls)


def test_controls_file_matches_screens():
    rows = json.loads((KB_DIR / "controls.generated.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in rows] == sorted(load_kb().controls)
    for r in rows:
        assert r["route"] == load_kb().screens[r["screen"]].route


# ── validate_value ─────────────────────────────────────────────────


def test_validate_value():
    kb = load_kb()
    assert validate_value(kb, "segmentation.flow_threshold", 0.6) == 0.6
    assert validate_value(kb, "segmentation.flow_threshold", 1) == 1.0
    assert isinstance(validate_value(kb, "segmentation.flow_threshold", 1), float)
    with pytest.raises(KbValueError, match="between 0 and 3"):
        validate_value(kb, "segmentation.flow_threshold", 5)
    with pytest.raises(KbValueError):
        validate_value(kb, "segmentation.flow_threshold", "high")
    with pytest.raises(KbValueError, match="unknown"):
        validate_value(kb, "segmentation.speed", 1)


def test_validate_value_types():
    kb = load_kb()
    assert validate_value(kb, "segmentation.min_size", 30) == 30
    assert validate_value(kb, "segmentation.min_size", 30.0) == 30
    for bad in (30.5, True, None, math.nan):
        with pytest.raises(KbValueError):
            validate_value(kb, "segmentation.min_size", bad)
    with pytest.raises(KbValueError):
        validate_value(kb, "segmentation.flow_threshold", math.inf)
    with pytest.raises(KbValueError):
        validate_value(kb, "segmentation.flow_threshold", True)
    assert validate_value(kb, "segmentation.use_gpu", False) is False
    with pytest.raises(KbValueError):
        validate_value(kb, "segmentation.use_gpu", "yes")
    # Optional numbers accept "empty".
    assert validate_value(kb, "segmentation.diameter", None) is None
    assert validate_value(kb, "quantification.qc.min_solidity", None) is None
    assert validate_value(kb, "quantification.qc.min_solidity", 0.85) == 0.85


def test_validate_value_choices_and_lists():
    kb = load_kb()
    assert validate_value(kb, "quantification.background_method", "voronoi") == "voronoi"
    with pytest.raises(KbValueError, match="one of"):
        validate_value(kb, "quantification.background_method", "magic")
    assert validate_value(kb, "tracking.mode", "ilp") == "ilp"
    assert validate_value(kb, "nellie.include_levels", ["organelle"]) == ["organelle"]
    with pytest.raises(KbValueError):
        validate_value(kb, "nellie.include_levels", ["everything"])
    with pytest.raises(KbValueError):
        validate_value(kb, "nellie.include_levels", "organelle")
    assert validate_value(kb, "segmentation.segmentation_suffixes", ["DAPI", "GFP"]) == ["DAPI", "GFP"]


def _worker_old_defaults() -> dict:
    """The worker's table of QC values it treats as "not set" (a local, so read from source)."""
    import ast

    tree = ast.parse((ROOT / "src" / "cellquant" / "tasks" / "worker.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "_OLD_DEFAULTS" for t in node.targets):
            return ast.literal_eval(node.value)
    return {}  # the fix landed: no value is treated as "off" any more


def test_values_treated_as_off_point_at_the_notes():
    """When the worker stops treating slider start values as "off", the notes must change."""
    stale = [p.id for p in load_kb().params.values()
             if p.ineffective_values and p.id.rsplit(".", 1)[1] not in _worker_old_defaults()]
    assert not stale, ("tasks/worker.py no longer treats these values as off: remove ineffective_values and "
                       "the 'treated as off' pitfall from src/cellquant/ai/kb/params.toml for " + ", ".join(stale))


def test_values_treated_as_off_match_the_worker():
    kb = load_kb()
    expected = {f"quantification.qc.{k}": (v,) for k, v in _worker_old_defaults().items()}
    actual = {p.id: p.ineffective_values for p in kb.params.values() if p.ineffective_values}
    assert actual == expected


def test_validate_value_accepts_the_old_slider_start_values():
    """A ticked filter applies at any value since requests carry the use_* ticks."""
    kb = load_kb()
    assert validate_value(kb, "quantification.qc.min_solidity", 0.8) == 0.8
    assert validate_value(kb, "quantification.qc.min_solidity", 0.85) == 0.85


def test_validate_value_refuses_settings_without_effect():
    kb = load_kb()
    # The Nucleus / Cytoplasm columns are measured since the analysis-measurements change.
    assert {p.id for p in kb.params.values() if p.no_effect} == {"segmentation.batch_size"}
    with pytest.raises(KbValueError, match="no effect"):
        validate_value(kb, "segmentation.batch_size", 8)


def test_validate_value_refuses_file_paths():
    kb = load_kb()
    for pid in ("quantification.negative_control_path", "preprocessing.dark_frame_paths",
                "preprocessing.flat_field_paths"):
        with pytest.raises(KbValueError, match="file"):
            validate_value(kb, pid, "C:\\x.tif" if pid.endswith("_path") else ["C:\\x.tif"])


# ── Rendering and version ──────────────────────────────────────────


def test_kb_size_cap():
    assert len(render_kb(load_kb())) <= 120_000


def test_render_is_deterministic():
    assert render_kb(load_kb()) == render_kb(load_kb.__wrapped__())
    assert load_kb().version == load_kb.__wrapped__().version


def test_render_has_no_timestamps_and_covers_everything():
    text = render_kb(load_kb())
    assert not re.search(r"20\d\d-\d\d-\d\d", text)
    for pid in load_kb().params:
        assert pid in text
    for cid in load_kb().concepts:
        assert cid in text


def test_version_format_and_line_ending_independence(tmp_path, monkeypatch):
    import cellquant.ai.kb as kbmod

    v = load_kb().version
    assert re.fullmatch(r"[0-9a-f]{12}", v)
    for name in kbmod.VERSIONED_FILES:
        data = (KB_DIR / name).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / name).write_bytes(data.replace(b"\n", b"\r\n"))
    for name in ("controls.generated.json",):
        (tmp_path / name).write_bytes((KB_DIR / name).read_bytes())
    monkeypatch.setattr(kbmod, "KB_DIR", tmp_path)
    assert kbmod.load_kb.__wrapped__().version == v


# ── Drift of statements in the prose ──────────────────────────────

DEFAULT_IN_PROSE = re.compile(r"[Tt]he default(?: is|,) (-?[0-9][0-9.]*)")


def test_defaults_quoted_in_notes_match_the_code():
    checked = 0
    for p in load_kb().params.values():
        for text in (p.plain, p.when_to_change, p.pitfalls):
            for m in DEFAULT_IN_PROSE.finditer(text):
                assert p.default is not None and float(m.group(1).rstrip(".")) == float(p.default), (p.id, text)
                checked += 1
    assert checked >= 8  # flow, cell probability, min size, JC-1 area, response threshold, epochs, ...


SRC_DIR = ROOT / "src" / "cellquant"


def _py_text(*parts: str) -> str:
    return "\n".join(f.read_text(encoding="utf-8") for f in sorted(SRC_DIR.joinpath(*parts).rglob("*.py")))


FRONTEND = ROOT / "frontend" / "src"


def _engine_code() -> str:
    return "\n".join(f.read_text(encoding="utf-8") for f in sorted(SRC_DIR.rglob("*.py"))
                     if "ai" not in f.relative_to(SRC_DIR).parts)


def _cellpose_models() -> list[str] | None:
    try:
        from cellpose.models import MODEL_NAMES
    except Exception:
        return None
    return list(MODEL_NAMES)


# Every statement in params.toml about a known shortcoming of the app, with a
# check that is true while the shortcoming exists. When a fix lands, its
# check turns false and the test names the notes to rewrite.
KNOWN_SHORTCOMINGS = {
    "segmentation.batch_size": (
        "no_effect: images are segmented one at a time",
        lambda: "segment_batch" not in _py_text("tasks") + _py_text("api")
        and "BatchPipeline" not in _py_text("tasks") + _py_text("api")),
    "quantification.jc1.enabled": (
        "not on any screen: no page sends JC-1 settings",
        lambda: not any("jc1:" in p.read_text(encoding="utf-8") for p in FRONTEND.rglob("*.svelte"))),
    "segmentation.model_type": (
        "pitfall: the bundled Cellpose has only Cellpose-SAM built in",
        lambda: _cellpose_models() in (None, ["cpsam"])),
    "segmentation.override.model_type": (
        "pitfall: older model names load Cellpose-SAM and are shown as 'Cellpose-SAM (was: ...)'",
        lambda: "Cellpose-SAM (was: " in (FRONTEND / "routes" / "segmentation" / "models.ts").read_text(
            encoding="utf-8")
        and 'f"Cellpose-SAM (was: {label(model_type)})"' in _py_text("core", "segmentation")),
}


def _offered_models() -> dict[str, list[str]]:
    """The base model values each screen offers, read from the frontend source."""
    seg = (FRONTEND / "routes" / "segmentation" / "models.ts").read_text(encoding="utf-8")
    base = re.search(r"const options: ModelOption\[\] = \[(.*?)\];", seg, re.S)
    assert base, "segmentation/models.ts: the base model list moved; update this test"
    names = {"CELLPOSE_SAM": "cpsam"}
    seg_values = [names.get(v, v.strip("'\"")) for v in re.findall(r"value: ([\w'\"]+)", base.group(1))]
    training = (FRONTEND / "routes" / "training" / "+page.svelte").read_text(encoding="utf-8")
    tr = re.search(r"const baseModels = \[(.*?)\];", training, re.S)
    assert tr, "training/+page.svelte: the base model list moved; update this test"
    return {"segmentation.model_type": seg_values, "segmentation.override.model_type": seg_values,
            "training.base_model": re.findall(r"value: '([^']+)'", tr.group(1))}


def test_model_choices_are_the_models_the_screens_offer():
    """The assistant may propose only a model the screen lists (review I-AI2): the old
    Cyto3/Cyto2/Nuclei/TissueNet names load Cellpose-SAM and are no longer offered.
    (A lab's fine-tuned models are listed at run time and are not proposable.)"""
    kb = load_kb()
    for pid, offered in _offered_models().items():
        assert list(kb.params[pid].choices) == offered, (pid, kb.params[pid].choices, offered)


def test_known_shortcomings_still_hold():
    """Fails loudly when a fix for a documented shortcoming lands."""
    stale = [f"{pid}: {why}. The code no longer behaves this way: rewrite this entry in "
             f"src/cellquant/ai/kb/params.toml (plain, when_to_change, raise, lower, pitfalls; drop "
             f"no_effect if set), then run scripts/make_ai_kb.py."
             for pid, (why, still_true) in KNOWN_SHORTCOMINGS.items() if not still_true()]
    assert not stale, "\n".join(stale)


def test_every_no_effect_flag_is_backed_by_a_check():
    flagged = {p.id for p in load_kb().params.values() if p.no_effect}
    assert flagged <= set(KNOWN_SHORTCOMINGS), flagged - set(KNOWN_SHORTCOMINGS)


# ── Packaging ──────────────────────────────────────────────────────

KB_FILES = ("__init__.py", "params.toml", "concepts.toml", "screens.toml", "params.generated.json",
            "controls.generated.json")


def test_kb_loads_from_an_installed_zip_layout(tmp_path):
    """Read through importlib.resources: works from a zip, with no source tree."""
    import zipfile

    archive = tmp_path / "site packages.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(SRC_DIR / "__init__.py", "cellquant/__init__.py")
        z.write(SRC_DIR / "ai" / "__init__.py", "cellquant/ai/__init__.py")
        for name in KB_FILES:
            z.write(SRC_DIR / "ai" / "kb" / name, f"cellquant/ai/kb/{name}")
    code = "from cellquant.ai.kb import load_kb; kb = load_kb(); print(kb.version, len(kb.params))"
    r = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(archive)!r}); {code}"],
                       capture_output=True, text=True, cwd=tmp_path, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == [load_kb().version, str(len(load_kb().params))]


AI_DATA_FILES = [f"src/cellquant/ai/kb/{n}" for n in KB_FILES if n != "__init__.py"] + [
    "src/cellquant/ai/prompts/core.md", "src/cellquant/ai/providers/cli_probe.json"]


def test_kb_files_are_packaged():
    """Hatch ships every file under src/cellquant that git does not ignore."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    wheel = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert wheel["packages"] == ["src/cellquant"] and "exclude" not in wheel
    r = subprocess.run(["git", "check-ignore", *AI_DATA_FILES], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout == ""  # none ignored


def test_engine_bundle_recipe_carries_the_assistant():
    """build-engine.ps1 checks the wheel for every AI data file; the pins and the smoke check include the SDK."""
    import importlib.metadata as md

    recipe = (ROOT / "scripts" / "build-engine.ps1").read_text(encoding="utf-8")
    for path in AI_DATA_FILES:
        assert path.removeprefix("src/") in recipe, path
    pins = (ROOT / "scripts" / "engine-requirements.txt").read_text(encoding="utf-8")
    assert f"anthropic=={md.version('anthropic')}" in pins
    for dist in md.requires("anthropic") or []:
        name = re.split(r"[ ;<>=!~\[]", dist, maxsplit=1)[0].lower().replace("_", "-")
        if "extra ==" in dist:
            continue
        assert re.search(rf"^{re.escape(name)}==", pins, re.MULTILINE | re.IGNORECASE), name
    smoke = (ROOT / "scripts" / "engine-smoke.py").read_text(encoding="utf-8")
    assert "import anthropic" in smoke and "load_kb()" in smoke and "core_rules()" in smoke
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert any(d.startswith("anthropic") for d in pyproject["project"]["optional-dependencies"]["ai"])


# ── Endpoints ──────────────────────────────────────────────────────


def test_kb_endpoints_need_no_provider_or_login(client):
    r = client.get(f"{API}/ai/kb/parameters")
    assert r.status_code == 200
    body = r.json()
    assert body["version"] == load_kb().version
    flow = next(p for p in body["params"] if p["id"] == "segmentation.flow_threshold")
    assert flow["range"] == [0, 3] and flow["default"] == 0.4 and flow["plain"]
    assert set(flow) == {"id", "label", "screen", "control", "type", "default", "choices", "range", "unit",
                         "plain", "when_to_change"}
    s = client.get(f"{API}/ai/kb/screens").json()
    assert s["version"] == load_kb().version
    assert {x["id"] for x in s["screens"]} == SCREENS
    assert any(c["id"] == "segmentation.flow_threshold" for c in s["controls"])


def test_kb_endpoints_behind_launch_token(client):
    for url in ("/ai/kb/parameters", "/ai/kb/screens"):
        r = client.get(f"{API}{url}", headers={"X-CellQuant-Launch": "wrong"})
        assert r.status_code == 401


def test_status_reports_kb_version(client):
    s = client.get(f"{API}/ai/status", headers=auth_headers(client, "bob")).json()
    assert s["kb_version"] == load_kb().version


# ── The mask editor: tools, menus, kinds and the brush radius ──────────

EDITOR_SRC = ROOT / "frontend" / "src" / "lib"


def _ts(rel: str) -> str:
    return (EDITOR_SRC / rel).read_text(encoding="utf-8")


def test_every_editor_tool_has_a_concept_and_a_control():
    tools = re.search(r"export type Tool = ([^;]+);", _ts("editor/tools.ts")).group(1)
    names = re.findall(r"'([a-z]+)'", tools)
    assert names == ["select", "brush", "erase", "draw", "split", "wand"], names
    kb = load_kb()
    for t in names:
        assert f"editor.tool.{t}" in kb.concepts, t
        assert kb.controls[f"editor.tool.{t}"].screen == "editor", t


def test_every_mask_menu_operation_has_a_concept():
    ops = re.findall(r"\{ op: '([a-z_]+)', label: '([^']+)'", _ts("editor/maskops.ts"))
    assert [o for o, _ in ops] == ["dilate", "erode", "smooth", "fill_holes", "clean_small"], ops
    kb = load_kb()
    menu = kb.concepts["editor.mask_menu"].text
    for op, label in ops:
        c = kb.concepts[f"editor.mask_menu.{op}"]
        assert c.title == f"Mask menu: {label}", op
        assert label in menu, label
    assert "editor.mask_menu" in kb.controls


def test_mask_menu_limits_in_the_concepts_match_the_code():
    code = _ts("editor/maskops.ts")
    iterations = int(re.search(r"MAX_ITERATIONS = (\d+)", code).group(1))
    sigma = int(re.search(r"MAX_SIGMA = (\d+)", code).group(1))
    kb = load_kb()
    for op in ("dilate", "erode"):
        assert re.search(rf"\b1 to {iterations}\b", kb.concepts[f"editor.mask_menu.{op}"].text), op
    assert f"1 to {sigma} pixels" in kb.concepts["editor.mask_menu.smooth"].text


def test_every_imagej_menu_action_has_a_concept():
    menu = (EDITOR_SRC / "components" / "editor" / "ImageJMenu.svelte").read_text(encoding="utf-8")
    kb = load_kb()
    actions = {"import": "Import ROIs…", "write_roiset": "Write RoiSet", "open_in_fiji": "Open in Fiji",
               "choose_fiji": "Choose Fiji…"}
    buttons = set(re.findall(r'class="run"[^>]*>([^<]+)</button>', menu.replace("\n", " ")))
    assert set(actions.values()) <= {b.strip() for b in buttons}, buttons
    listed = kb.concepts["editor.imagej_menu"].text
    for key, label in actions.items():
        c = kb.concepts[f"editor.imagej_menu.{key}"]
        assert c.title == f"ImageJ menu: {label.rstrip('…')}", key
        assert label.rstrip("…") in listed, label
    auto = int(re.search(r"ROISET_AUTO_MAX_CELLS = (\d+)", _ts("editor/imagej.ts")).group(1))
    assert f"{auto:,}" in listed
    assert "editor.imagej_menu" in kb.controls


def test_the_kind_switcher_concept_names_every_kind():
    labels = re.findall(r"^\t(?:cell|nuclear|video|tracked): '([^']+)'", _ts("editor/kinds.ts"), re.M)
    assert labels == ["Cells", "Nuclei", "Video ROIs", "Tracked"], labels
    text = load_kb().concepts["editor.kind_switcher"].text
    for label in labels:
        assert label in text, label
    assert "editor.kind_switcher" in load_kb().controls


def test_wand_tolerance_in_the_concept_matches_the_code():
    threshold = float(re.search(r"WAND_THRESHOLD = ([0-9.]+)", _ts("editor/tools.ts")).group(1))
    assert f"{round(threshold * 100)} percent" in load_kb().concepts["editor.tool.wand"].text


def test_brush_radius_matches_the_editor():
    code = _ts("editor/tools.ts")
    lo, hi, default = (int(re.search(rf"{n} = (\d+)", code).group(1)) for n in ("BRUSH_MIN", "BRUSH_MAX", "BRUSH_DEFAULT"))
    p = load_kb().params["editor.brush_radius"]
    assert (p.type, p.default, p.range, p.control) == ("int", default, (lo, hi), "editor.brush_radius")
    assert load_kb().controls["editor.brush_radius"].param_id == "editor.brush_radius"
