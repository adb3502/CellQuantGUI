"""Regression baseline for the CellQuant analysis: capture it, compare against it.

    python scripts/baseline.py capture --url http://127.0.0.1:7860 --user U --password P \
        --folder /data/test_dataset --out tests/fixtures/baseline/test-dataset
    python scripts/baseline.py compare --baseline tests/fixtures/baseline/test-dataset \
        --candidate <another capture> [--images <local copy of the dataset>]

``capture`` drives a running engine over HTTP exactly as the app's pages do
(scan, channel roles from the scan's detection, segmentation, quantification,
all with the app's default parameters) and saves what came out:

    <out>/masks/<condition>/<base>.npy   label mask per image
    <out>/results.parquet                the quantification table
    <out>/params.json                    every parameter sent, engine and torch versions,
                                         and the scanned conditions (so compare can re-run)

``compare`` has two checks and exits 1 if either fails:

* identity (G7): quantification is re-run in this process, with the engine's own
  worker, on the *baseline masks* and ``params.json``; every column must equal
  the baseline table exactly (``assert_frame_equal(check_exact=True)``), except the
  per-cell intensity standard deviations, which are alignment-sensitive in NumPy and
  are compared to 1e-12 relative (see RELAXED_SUFFIXES; ``--strict`` removes the
  exception). Needs the dataset's images (``--images``) but no GPU.
* segmentation tolerance: per image the cell count is within 2 % (at least 1) and
  the mean best-match IoU of the baseline cells against the candidate cells is
  at least 0.90. The candidate is another ``capture`` of the same folder.

The table is taken from the engine's CSV export, which writes floats with their
shortest round-trip representation, so reading it back loses nothing. Identity
passes both sides through the same CSV round trip before comparing.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path, PureWindowsPath, PurePosixPath
from types import SimpleNamespace

API = "/api/v1"
LAUNCH_HEADER = "X-CellQuant-Launch"
TASK_DONE = {"complete", "error", "cancelled"}

COUNT_TOLERANCE = 0.02
MIN_COUNT_TOLERANCE = 1
MIN_MEAN_IOU = 0.90

# Identity is exact, except for the per-cell standard deviation of intensity: the same masks, images and
# code gave last-digit differences (~1e-14 absolute) between the engine's worker thread and a fresh process
# (measured: 234 of 1345 cells), though two fresh processes agreed. The cause is a working hypothesis, not
# demonstrated (np.std over views into one gathered array, whose SIMD summation order may depend on memory
# alignment). Those columns are compared to 1e-12 relative and reported; any other column drifting fails;
# `compare --strict` makes these exact too.
RELAXED_SUFFIXES = ("_StdIntensity",)
RELAXED_RTOL = 1e-12

# Cross-platform identity (`compare --cross-platform`): for a capture taken on another platform (the
# Docker app runs on Linux; the desktop engine on Windows). Measured on the 2026-12-04 capture of the
# live app (3.1.0, d802c79): the same code re-run on Windows differed only in float last digits (CTCF
# max rel 3.5e-12 from cancellation on small values; Background 1e-14; eccentricity 8e-16), and was
# bit-identical to that code re-run in the same Windows venv. So: every column that is not float, and
# every float column whose values are all whole numbers (ids, areas, pixel counts, sums of integer
# pixels), is compared exactly; the remaining float columns to CROSS_PLATFORM_RTOL relative (atol 0).
CROSS_PLATFORM_RTOL = 1e-10


# ── HTTP ───────────────────────────────────────────────────────────────


class Engine:
    """A minimal client for one running engine."""

    def __init__(self, url: str, launch_token: str | None = None):
        self.url = url.rstrip("/")
        self.headers = {LAUNCH_HEADER: launch_token} if launch_token else {}

    def request(self, method: str, path: str, body=None, *, raw: bool = False, timeout: float = 120):
        data = None
        headers = dict(self.headers)
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise SystemExit(f"{method} {path} failed: HTTP {exc.code} {detail}") from None
        except urllib.error.URLError as exc:
            raise SystemExit(f"cannot reach the engine at {self.url}: {exc.reason}") from None
        return payload if raw else json.loads(payload)

    def wait(self, task_id: str, what: str, timeout: float, poll: float = 2.0) -> dict:
        deadline = time.monotonic() + timeout
        last = ""
        while time.monotonic() < deadline:
            status = self.request("GET", f"{API}/segmentation/status/{task_id}")
            if status["status"] in TASK_DONE:
                if status["status"] != "complete":
                    raise SystemExit(f"{what} ended as {status['status']}: {status.get('error') or status.get('message')}")
                return status
            message = f"{what}: {status['status']} {status['progress']:.0f}% {status.get('message', '')}"
            if message != last:
                print(message, file=sys.stderr)
                last = message
            time.sleep(poll)
        raise SystemExit(f"{what} did not finish within {timeout:.0f} s")


# ── what the app does by default ───────────────────────────────────────


def default_channel_roles(detection: dict) -> list[dict]:
    """Channel roles as the experiment page assigns them after a scan.

    Mirrors ``frontend/src/routes/experiment/+page.svelte``: a wavelength decides
    the role (400-500 nm nuclear, <= 0 whole cell, otherwise marker); without one
    the scan's suggested nuclear / cytoplasm suffixes do.
    """
    wavelengths = detection.get("channel_wavelengths") or {}
    suggested_nuclear = detection.get("suggested_nuclear")
    suggested_cyto = detection.get("suggested_cyto")
    roles = []
    for suffix in detection.get("channel_suffixes", []):
        nm = wavelengths.get(suffix)
        if wavelengths and nm is not None:
            role = "nuclear" if 400 <= nm < 500 else "whole_cell" if nm <= 0 else "marker"
        else:
            role = "nuclear" if suffix == suggested_nuclear else "whole_cell" if suffix == suggested_cyto else "marker"
        if role == "nuclear":
            name = "DAPI/Hoechst"
        elif role == "whole_cell":
            name = "Brightfield" if nm is not None and nm <= 0 else "TL"
        else:
            name = f"{round(nm)}nm" if nm and nm > 0 else suffix
        roles.append({"suffix": suffix, "role": role, "name": name})
    return roles


def default_requests(session_id: str, detection: dict) -> dict:
    """The configure / segmentation / quantification bodies the app sends by default."""
    roles = default_channel_roles(detection)
    markers = [r for r in roles if r["role"] == "marker"]
    nuclear = next((r["suffix"] for r in roles if r["role"] == "nuclear"), None)
    cyto = next((r["suffix"] for r in roles if r["role"] == "whole_cell"), None)
    return {
        "configure": {
            "nuclear_suffix": nuclear,
            "cyto_suffix": cyto,
            "marker_suffixes": [r["suffix"] for r in markers],
            "marker_names": [r["name"] for r in markers],
        },
        "segmentation": {
            "session_id": session_id,
            "model_type": "cpsam",
            "diameter": None,
            "flow_threshold": 0.4,
            "cellprob_threshold": 0.0,
            "min_size": 15,
            "channels": [0, 0],
            "use_gpu": True,
            "batch_size": 4,
            "skip_existing": False,
            # 'use for segmentation' defaults to the whole-cell channel
            "segmentation_suffixes": [r["suffix"] for r in roles if r["role"] == "whole_cell"] or None,
        },
        "quantification": {
            "session_id": session_id,
            "background_method": "auto",
            "marker_suffixes": [r["suffix"] for r in markers],
            "marker_names": [r["name"] for r in markers],
            "mitochondrial_markers": [],
            "qc_filters": {
                "enabled": True,
                "remove_border_objects": True,
                "min_area": None,
                "max_area": None,
                "area_iqr_factor": 1.5,
                "min_solidity": 0.80,
                "max_eccentricity": 0.90,
                "min_circularity": 0.40,
                "max_aspect_ratio": 3.0,
            },
            "outlier_threshold": 3.5,
            "use_gpu": True,
        },
    }


# ── capture ────────────────────────────────────────────────────────────


def _torch_version() -> str | None:
    try:
        import torch

        return torch.__version__
    except Exception:  # not installed in the capturing environment
        return None


def capture(args) -> int:
    import numpy as np
    import pandas as pd

    out = Path(args.out)
    if (out / "params.json").exists() and not args.force:
        raise SystemExit(f"{out} already holds a capture; choose another --out or pass --force")

    engine = Engine(args.url, args.launch_token)
    health = engine.request("GET", "/api/health")
    if args.user:
        token = engine.request("POST", f"{API}/auth/login", {"username": args.user, "password": args.password or ""})
        engine.headers["Authorization"] = f"Bearer {token['access_token']}"

    scan = engine.request("POST", f"{API}/experiments/scan", {"path": args.folder}, timeout=600)
    sid = scan["session_id"]
    if scan.get("read_only"):
        raise SystemExit(f"the project is read-only ({scan.get('locked_by')}); close it elsewhere first")
    detection = scan.get("detection")
    if not detection:
        raise SystemExit(f"no images found under {args.folder}")
    bodies = default_requests(sid, detection)

    engine.request("POST", f"{API}/experiments/{sid}/configure", bodies["configure"])
    task = engine.request("POST", f"{API}/segmentation/run", bodies["segmentation"])
    engine.wait(task["task_id"], "segmentation", args.timeout)
    task = engine.request("POST", f"{API}/quantification/run", bodies["quantification"])
    engine.wait(task["task_id"], "quantification", args.timeout)

    out.mkdir(parents=True, exist_ok=True)
    # The engine has no route that serves a mask file any more (the old editor's were removed):
    # the masks are read from the engine's output folder, as written by the segmentation.
    output = Path(args.output_dir or scan["output_path"])
    conditions = {}
    for cond in scan["conditions"]:
        conditions[cond["name"]] = {
            "path": cond["path"],
            "image_sets": {s["base_name"]: s["channels"] for s in cond["image_sets"]},
        }
        for base in conditions[cond["name"]]["image_sets"]:
            source = output / "masks" / cond["name"] / f"{base}_masks.npy"
            if not source.is_file():
                raise SystemExit(f"{source} not found: pass --output-dir, the engine's output folder "
                                 f"({scan['output_path']}) as this machine sees it")
            mask = np.load(source).astype(np.int32)
            target = out / "masks" / cond["name"] / f"{base}.npy"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, mask)

    csv = engine.request("POST", f"{API}/export/csv/{sid}?include_outliers=true", raw=True, timeout=600)
    table = pd.read_csv(io.BytesIO(csv), float_precision="round_trip")
    table.to_parquet(out / "results.parquet", index=False)

    params = {
        "folder": args.folder,
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "engine_url": args.url,
        "engine_version": health.get("version"),
        # The engine does not report its torch; the capturing environment's is recorded
        # separately, and --torch-version states the engine's when it is known.
        "torch_version": args.torch_version,
        "capture_client_torch_version": _torch_version(),
        "configure": bodies["configure"],
        "segmentation": {k: v for k, v in bodies["segmentation"].items() if k != "session_id"},
        "quantification": {k: v for k, v in bodies["quantification"].items() if k != "session_id"},
        "conditions": conditions,
    }
    (out / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    n_masks = sum(len(c["image_sets"]) for c in conditions.values())
    print(f"captured {n_masks} masks and {len(table)} cells into {out}")
    return 0


# ── compare ────────────────────────────────────────────────────────────


def mean_best_iou(reference, other) -> tuple[float, int]:
    """Mean over the cells of ``reference`` of their best IoU with a cell of ``other``.

    Returns (mean, number of reference cells). Two empty masks agree perfectly.
    """
    import numpy as np

    ref = np.asarray(reference).ravel().astype(np.int64)
    oth = np.asarray(other).ravel().astype(np.int64)
    if ref.shape != oth.shape:
        raise ValueError(f"mask shapes differ: {np.shape(reference)} vs {np.shape(other)}")
    ref_ids = np.unique(ref[ref > 0])
    if len(ref_ids) == 0:
        return (1.0 if not np.any(oth > 0) else 0.0), 0
    n_oth = int(oth.max()) + 1
    ref_area = np.bincount(ref, minlength=int(ref.max()) + 1)
    oth_area = np.bincount(oth, minlength=n_oth)
    both = (ref > 0) & (oth > 0)
    pairs = np.bincount(ref[both] * n_oth + oth[both], minlength=(int(ref.max()) + 1) * n_oth)
    pairs = pairs.reshape(-1, n_oth)[:, 1:]  # drop the other mask's background column
    best = []
    for cell in ref_ids:
        inter = pairs[cell]
        if not inter.any():
            best.append(0.0)
            continue
        union = ref_area[cell] + oth_area[1:] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = np.where(inter > 0, inter / union, 0.0)
        best.append(float(iou.max()))
    return float(np.mean(best)), len(ref_ids)


def n_cells(mask) -> int:
    import numpy as np

    ids = np.unique(mask)
    return int(np.count_nonzero(ids))


def load_masks(root: Path) -> dict[tuple[str, str], Path]:
    masks = root / "masks"
    return {(p.parent.name, p.stem): p for p in sorted(masks.glob("*/*.npy"))} if masks.is_dir() else {}


def check_segmentation(baseline: Path, candidate: Path) -> dict:
    import numpy as np

    base, cand = load_masks(baseline), load_masks(candidate)
    images, passed = [], True
    for key in sorted(set(base) | set(cand)):
        name = f"{key[0]}/{key[1]}"
        if key not in cand:
            images.append({"image": name, "passed": False, "reason": "missing from the candidate"})
        elif key not in base:
            images.append({"image": name, "passed": False, "reason": "not in the baseline"})
        else:
            b, c = np.load(base[key]), np.load(cand[key])
            nb, nc = n_cells(b), n_cells(c)
            allowed = max(MIN_COUNT_TOLERANCE, math.floor(COUNT_TOLERANCE * nb + 1e-9))
            try:
                iou, _ = mean_best_iou(b, c)
                reverse, _ = mean_best_iou(c, b)
                error = None
            except ValueError as exc:
                iou = reverse = float("nan")
                error = str(exc)
            ok = error is None and abs(nb - nc) <= allowed and iou >= MIN_MEAN_IOU
            row = {"image": name, "passed": ok, "baseline_cells": nb, "candidate_cells": nc,
                   "allowed_difference": allowed, "mean_best_iou": round(iou, 4),
                   "mean_best_iou_reverse": round(reverse, 4)}
            if error:
                row["reason"] = error
            images.append(row)
        passed = passed and images[-1]["passed"]
    if not images:
        passed = False
    return {"passed": passed, "images": images,
            **({"reason": "no masks found"} if not images else {})}


def _local_path(engine_path: str, folder: str, images: Path | None) -> str:
    """An image path as the capturing engine saw it, mapped under ``images``."""
    if images is None:
        return engine_path
    pure = PureWindowsPath if "\\" in engine_path or ":" in engine_path[:2] else PurePosixPath
    rel = pure(engine_path).relative_to(pure(folder))
    return str(images.joinpath(*rel.parts))


def rerun_quantification(baseline: Path, images: Path | None):
    """Quantify the baseline masks again, with the engine's own worker and params.json."""
    import numpy as np
    import pandas as pd

    from cellquant.tasks.queue import TaskInfo
    from cellquant.tasks.worker import run_quantification_task

    params = json.loads((baseline / "params.json").read_text(encoding="utf-8"))
    conditions, masks = {}, {}
    for cond, info in params["conditions"].items():
        conditions[cond] = {
            "name": cond,
            "image_sets": {
                base: {suffix: _local_path(p, params["folder"], images) for suffix, p in chans.items()}
                for base, chans in info["image_sets"].items()
            },
            "nuclear_suffix": params["configure"].get("nuclear_suffix"),
            "cyto_suffix": params["configure"].get("cyto_suffix"),
        }
        masks[cond] = {
            base: np.load(baseline / "masks" / cond / f"{base}.npy") for base in info["image_sets"]
        }
    session = SimpleNamespace(
        masks=masks,
        conditions=conditions,
        channel_config=params["configure"],
        directory=baseline,
        dark_master=None,
        flat_norm=None,
        results_df=None,
        save_results=lambda: None,
    )
    queue = SimpleNamespace(update_progress=lambda task, **kw: [setattr(task, k, v) for k, v in kw.items() if hasattr(task, k)])
    task = TaskInfo(id="baseline", session_id="baseline", task_type="quantification", status="running")
    quant = dict(params["quantification"])
    quant["jc1"] = quant.get("jc1") if quant.get("jc1") else None
    # The worker narrates every image on stdout; the report is the only output.
    with contextlib.redirect_stdout(io.StringIO()):
        run_quantification_task(task, queue, session, quant)
    if session.results_df is None:
        raise RuntimeError("quantification produced no results")
    csv = session.results_df.to_csv(index=False)
    return pd.read_csv(io.StringIO(csv), float_precision="round_trip")


def _cross_platform_split(expected) -> tuple[list, list]:
    """(exact, tolerant) columns for a cross-platform identity check."""
    import numpy as np

    exact, tolerant = [], []
    for c in expected.columns:
        col = expected[c]
        if col.dtype.kind == "f":
            values = col.to_numpy()
            finite = values[np.isfinite(values)]
            (exact if np.array_equal(finite, np.round(finite)) else tolerant).append(c)
        else:
            exact.append(c)
    return exact, tolerant


def check_identity(baseline: Path, images: Path | None, strict: bool = False,
                   cross_platform: bool = False) -> dict:
    import numpy as np
    import pandas as pd
    from pandas.testing import assert_frame_equal

    expected = pd.read_parquet(baseline / "results.parquet")
    try:
        actual = rerun_quantification(baseline, images)
    except Exception as exc:  # a missing image is a failed check, not a crash
        return {"passed": False, "reason": f"{type(exc).__name__}: {exc}"}
    if cross_platform:
        exact, relaxed = _cross_platform_split(expected)
        rtol = CROSS_PLATFORM_RTOL
    else:
        relaxed = [] if strict else [c for c in expected.columns if c.endswith(RELAXED_SUFFIXES)]
        exact = [c for c in expected.columns if c not in relaxed]
        rtol = RELAXED_RTOL
    try:
        if list(actual.columns) != list(expected.columns):
            raise AssertionError(f"columns differ: {list(actual.columns)} vs {list(expected.columns)}")
        assert_frame_equal(actual[exact], expected[exact], check_exact=True)
        if relaxed:
            assert_frame_equal(actual[relaxed], expected[relaxed], check_exact=False, rtol=rtol, atol=0)
    except AssertionError as exc:
        return {"passed": False, "reason": str(exc).strip()[:2000],
                "rows_expected": len(expected), "rows_actual": len(actual)}
    result = {"passed": True, "rows": len(expected), "columns": len(expected.columns)}
    if cross_platform:
        result["mode"] = f"cross-platform (exact: {len(exact)} columns; rtol {rtol:g}: {len(relaxed)})"
    if relaxed:
        # Reported, not hidden: how far these columns are from bit-identical.
        with np.errstate(divide="ignore", invalid="ignore"):
            result["relaxed_columns"] = {
                c: float(np.nanmax(np.abs(actual[c] - expected[c]) / np.abs(expected[c]).where(expected[c] != 0, 1)))
                for c in relaxed
            }
    return result


def compare(args) -> int:
    baseline = Path(args.baseline)
    if not (baseline / "params.json").is_file():
        raise SystemExit(f"{baseline} holds no capture (no params.json)")
    report: dict = {"baseline": str(baseline), "candidate": str(args.candidate) if args.candidate else None}
    checks = {"identity", "segmentation"} if args.check == "all" else {args.check}
    if "identity" in checks:
        report["identity"] = check_identity(baseline, Path(args.images) if args.images else None, args.strict,
                                            args.cross_platform)
    if "segmentation" in checks:
        if not args.candidate:
            raise SystemExit("--candidate is required for the segmentation check")
        report["segmentation"] = check_segmentation(baseline, Path(args.candidate))
    report["passed"] = all(report[c]["passed"] for c in checks)
    text = json.dumps(report, indent=2)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


# ── CLI ────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture", help="run the default analysis on a running engine and save the outcome")
    cap.add_argument("--url", required=True, help="engine URL, e.g. http://127.0.0.1:7860")
    cap.add_argument("--user")
    cap.add_argument("--password")
    cap.add_argument("--launch-token", help="per-launch token of a desktop-started engine")
    cap.add_argument("--folder", required=True, help="the dataset folder as the engine sees it")
    cap.add_argument("--out", required=True)
    cap.add_argument("--output-dir", help="the engine's output folder as this machine sees it (default: "
                     "the path the engine reports, right when the engine runs here)")
    cap.add_argument("--torch-version", default="unknown", help="the engine's torch version, if known")
    cap.add_argument("--timeout", type=float, default=3600, help="seconds to wait for each task")
    cap.add_argument("--force", action="store_true", help="overwrite an existing capture")
    cap.set_defaults(run=capture)

    cmp_ = sub.add_parser("compare", help="check a capture against a baseline; exit 1 on failure")
    cmp_.add_argument("--baseline", required=True)
    cmp_.add_argument("--candidate", help="another capture of the same folder (segmentation check)")
    cmp_.add_argument("--images", help="local copy of the dataset folder, for the identity re-run")
    cmp_.add_argument("--strict", action="store_true",
                      help="compare the standard-deviation columns exactly too (see RELAXED_SUFFIXES)")
    cmp_.add_argument("--cross-platform", action="store_true",
                      help="the baseline was captured on another platform: whole-number and non-float "
                           "columns exact, other floats to CROSS_PLATFORM_RTOL")
    cmp_.add_argument("--check", choices=["all", "identity", "segmentation"], default="all")
    cmp_.add_argument("--report", help="also write the JSON report to this file")
    cmp_.set_defaults(run=compare)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
