"""Generate the assistant's parameter list from the code, so it cannot drift.

Writes two files into ``src/cellquant/ai/kb/``:

* ``params.generated.json``: every parameter of the request models below
  (and the frontend-only channel-table fields), with its id, the code it was
  read from, its type, default, whether it may be empty, and its choices.
* ``controls.generated.json``: every on-screen control the assistant can
  point at: one per parameter that ``params.toml`` places on a screen, plus
  the non-parameter controls listed in ``screens.toml``.

The plain-language notes live in the hand-written ``params.toml``; the drift
tests (``tests/ai/test_kb.py``) fail when the two disagree.

Usage::

    python scripts/make_ai_kb.py           # rewrite both files
    python scripts/make_ai_kb.py --check   # exit 1 if either file is out of date
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
import tomllib
import typing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

KB_DIR = ROOT / "src" / "cellquant" / "ai" / "kb"
PARAMS_OUT = "params.generated.json"
CONTROLS_OUT = "controls.generated.json"

# Fields of every request that address a project rather than set a parameter.
_PLUMBING = {
    "session_id",  # which open experiment the request is for; never a setting
    "condition",  # which condition a run covers; chosen by the person, not a setting
}

# (model, id prefix, fields left out besides _PLUMBING). Each exclusion says why.
SOURCES: list[tuple[str, str, set[str]]] = [
    ("cellquant.api.schemas.segmentation:SegmentationRequest", "segmentation", {
        "condition_overrides",  # expanded through ConditionOverride below
        "channels",  # never shown in the UI, and Cellpose 4 ignores it (deprecated there)
        "custom_model_path",  # the route does not forward it; custom models are picked by model_type
    }),
    ("cellquant.api.schemas.segmentation:ConditionOverride", "segmentation.override", set()),
    ("cellquant.api.schemas.quantification:QuantificationRequest", "quantification", {
        "qc_filters",  # expanded through QCFilterParams below
        "jc1",  # expanded through JC1Params below
    }),
    ("cellquant.api.schemas.quantification:QCFilterParams", "quantification.qc", set()),
    ("cellquant.api.schemas.quantification:JC1Params", "quantification.jc1", set()),
    ("cellquant.api.schemas.experiments:ChannelConfigSchema", "experiment", set()),
    ("cellquant.api.schemas.experiments:PreprocessingRequest", "preprocessing", set()),
    ("cellquant.api.schemas.video:VideoRunRequest", "video", set()),
    ("cellquant.api.schemas.tracking:TrackingRequest", "tracking", set()),
    ("cellquant.api.schemas.training:FinetuneRequest", "training", set()),
    ("cellquant.api.schemas.nellie:NellieParams", "nellie", set()),
    ("cellquant.api.schemas.sabetagal:SABetaGalRunRequest", "sabetagal", {
        "chromogen_index",  # not on the screen: the stain channel used as the X-gal proxy is fixed
        "stain_vectors",  # not on the screen: the stock stain separation is always used
        "model_type",  # not on the screen: SA-beta-gal always segments with Cellpose-SAM
    }),
]

# Fields whose choices come from a Literal elsewhere in the code.
CHOICES_FROM = {
    "quantification.background_method": ("cellquant.core.quantification.background", "BackgroundMethod"),
}

# Parameters kept only in the frontend: the columns of the Experiment screen's
# channel table (``ChannelRole`` in frontend/src/lib/api/types.ts, defaults set
# per detected role in routes/experiment/+page.svelte). ``segmentation.use_gpu``
# is already a SegmentationRequest field and is not repeated here.
_CHANNEL_SRC = "frontend:lib/api/types.ts ChannelRole"
FRONTEND_PARAMS: list[dict] = [
    {"id": "experiment.channel.role", "type": "str", "default": None, "nullable": False,
     "choices": ["nuclear", "whole_cell", "marker"]},
    {"id": "experiment.channel.name", "type": "str", "default": None, "nullable": False, "choices": None},
    {"id": "experiment.channel.color", "type": "str", "default": None, "nullable": False, "choices": None},
    {"id": "experiment.channel.useForSegmentation", "type": "bool", "default": None, "nullable": False,
     "choices": None},
    {"id": "experiment.channel.quantify", "type": "bool", "default": None, "nullable": False, "choices": None},
    {"id": "experiment.channel.isMitochondrial", "type": "bool", "default": False, "nullable": False,
     "choices": None},
    {"id": "experiment.channel.isNuclearQuant", "type": "bool", "default": None, "nullable": False,
     "choices": None},
    {"id": "experiment.channel.isCytoQuant", "type": "bool", "default": None, "nullable": False,
     "choices": None},
    {"id": "experiment.channel.excluded", "type": "bool", "default": False, "nullable": False, "choices": None},
    # The mask editor's brush and eraser radius (BRUSH_DEFAULT in frontend/src/lib/editor/tools.ts).
    {"id": "editor.brush_radius", "type": "int", "default": 8, "nullable": False, "choices": None,
     "source": "frontend:lib/editor/tools.ts BRUSH_DEFAULT"},
]


def _load(path: str):
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)


def _describe(name: str, annotation) -> tuple[str, bool, list | None]:
    """(type, nullable, choices) for one field annotation."""
    nullable = False
    origin = typing.get_origin(annotation)
    if origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        nullable = len(args) < len(typing.get_args(annotation))
        if len(args) != 1:
            raise SystemExit(f"{name}: unions of several types are not supported")
        annotation = args[0]
        origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        values = list(typing.get_args(annotation))
        if not all(isinstance(v, str) for v in values):
            raise SystemExit(f"{name}: only string literals are supported")
        return "str", nullable, values
    if origin is list:
        (item,) = typing.get_args(annotation)
        kind = {str: "str", int: "int", float: "float"}[item]
        if kind == "str" and name.endswith("_paths"):
            kind = "path"
        return f"list[{kind}]", nullable, None
    kind = {bool: "bool", int: "int", float: "float", str: "str"}.get(annotation)
    if kind is None:
        raise SystemExit(f"{name}: unsupported type {annotation!r}")
    if kind == "str" and name.endswith("_path"):
        kind = "path"
    return kind, nullable, None


def generated_params() -> list[dict]:
    rows = []
    for path, prefix, exclude in SOURCES:
        model = _load(path)
        source = path.replace(":", ".")
        for name, field in model.model_fields.items():
            if name in _PLUMBING or name in exclude:
                continue
            pid = f"{prefix}.{name}"
            kind, nullable, choices = _describe(pid, field.annotation)
            if pid in CHOICES_FROM:
                module, literal = CHOICES_FROM[pid]
                choices = list(typing.get_args(getattr(importlib.import_module(module), literal)))
            default = field.get_default(call_default_factory=True)
            rows.append({"id": pid, "source": f"{source}.{name}", "type": kind, "default": default,
                         "nullable": nullable, "choices": choices})
    for p in FRONTEND_PARAMS:
        rows.append({"source": _CHANNEL_SRC + "." + p["id"].rsplit(".", 1)[1], **p})
    ids = [r["id"] for r in rows]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise SystemExit(f"duplicate parameter ids: {sorted(duplicates)}")
    return sorted(rows, key=lambda r: r["id"])


def generated_controls(kb_dir: Path = KB_DIR) -> list[dict]:
    """Controls for every parameter shown on a screen, plus screens.toml's own controls."""
    screens = tomllib.loads((kb_dir / "screens.toml").read_text(encoding="utf-8"))
    params = tomllib.loads((kb_dir / "params.toml").read_text(encoding="utf-8"))
    routes = {sid: s["route"] for sid, s in screens["screens"].items()}
    rows = []
    for pid, note in params.items():
        if note.get("control"):
            rows.append({"id": note["control"], "screen": note["screen"], "route": routes.get(note["screen"], ""),
                         "label": note["label"], "anchor": note["control"], "param_id": pid})
    for c in screens.get("controls", []):
        rows.append({"id": c["id"], "screen": c["screen"], "route": routes.get(c["screen"], ""),
                     "label": c["label"], "anchor": c.get("anchor", c["id"]), "param_id": c.get("param_id")})
    return sorted(rows, key=lambda r: r["id"])


def _dump(rows: list[dict]) -> str:
    return json.dumps(rows, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def write(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / PARAMS_OUT).write_text(_dump(generated_params()), encoding="utf-8", newline="\n")
    (out_dir / CONTROLS_OUT).write_text(_dump(generated_controls()), encoding="utf-8", newline="\n")


def _normalised(path: Path) -> bytes:
    # A Windows checkout may turn LF into CRLF; that is not a difference.
    return path.read_bytes().replace(b"\r\n", b"\n") if path.exists() else b""


def check() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        write(Path(tmp))
        stale = [name for name in (PARAMS_OUT, CONTROLS_OUT)
                 if _normalised(Path(tmp) / name) != _normalised(KB_DIR / name)]
    for name in stale:
        print(f"{name} is out of date: run python scripts/make_ai_kb.py", file=sys.stderr)
    return 1 if stale else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if the generated files are out of date")
    args = parser.parse_args(argv)
    if args.check:
        return check()
    write(KB_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
