"""scripts/baseline.py `compare`, on small synthetic captures written to tmp_path."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "baseline.py"
spec = importlib.util.spec_from_file_location("baseline_tool", SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

ENGINE_FOLDER = "/data/my dataset"  # where the capturing engine saw the images
IMAGES = [("ctrl", "img 01"), ("ctrl", "img 02"), ("drug", "img 01")]


def _masks(shift=0):
    """Three 20x20 cells well away from the border (so the QC keeps them)."""
    mask = np.zeros((96, 96), dtype=np.int32)
    for label, (row, col) in enumerate([(12, 12), (40, 50), (70, 20)], start=1):
        mask[row + shift:row + shift + 20, col + shift:col + shift + 20] = label
    return mask


def _write_dataset(root: Path) -> Path:
    """Two-channel images (w1 = marker) for each image set, under `root`."""
    rng = np.random.default_rng(7)
    for cond, base in IMAGES:
        folder = root / cond
        folder.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(folder / f"{base}_w1.tif", rng.integers(100, 4000, (96, 96)).astype(np.uint16))
    return root


def _make_baseline(tmp_path: Path):
    """A capture whose table really is the quantification of its masks."""
    images = _write_dataset(tmp_path / "local data")
    base = tmp_path / "baseline"
    conditions = {}
    for cond, name in IMAGES:
        conditions.setdefault(cond, {"path": f"{ENGINE_FOLDER}/{cond}", "image_sets": {}})
        conditions[cond]["image_sets"][name] = {"w1": f"{ENGINE_FOLDER}/{cond}/{name}_w1.tif"}
        target = base / "masks" / cond / f"{name}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, _masks())
    params = {
        "folder": ENGINE_FOLDER,
        "configure": {"nuclear_suffix": None, "cyto_suffix": None,
                      "marker_suffixes": ["w1"], "marker_names": ["Green"]},
        "quantification": {
            "background_method": "auto", "marker_suffixes": ["w1"], "marker_names": ["Green"],
            "mitochondrial_markers": [], "outlier_threshold": 3.5, "use_gpu": False,
            "qc_filters": {"enabled": True, "remove_border_objects": True, "min_area": None, "max_area": None,
                           "area_iqr_factor": 1.5, "min_solidity": 0.8, "max_eccentricity": 0.9,
                           "min_circularity": 0.4, "max_aspect_ratio": 3.0},
        },
        "conditions": conditions,
    }
    (base / "params.json").write_text(json.dumps(params), encoding="utf-8")
    baseline.rerun_quantification(base, images).to_parquet(base / "results.parquet", index=False)
    return base, images


@pytest.fixture
def capture(tmp_path):
    return _make_baseline(tmp_path)


def _copy_masks(src: Path, dst: Path, edit=None):
    for npy in (src / "masks").glob("*/*.npy"):
        target = dst / "masks" / npy.parent.name / npy.name
        target.parent.mkdir(parents=True, exist_ok=True)
        mask = np.load(npy)
        np.save(target, edit(npy.parent.name, npy.stem, mask) if edit else mask)
    return dst


def _run(*argv):
    return baseline.main([str(a) for a in argv])


# ── identity (G7) ──────────────────────────────────────────────────


def test_identity_passes_on_an_unchanged_capture(capture, capsys):
    base, images = capture
    assert len(pd.read_parquet(base / "results.parquet")) == 9
    code = _run("compare", "--baseline", base, "--images", images, "--check", "identity")
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["passed"] and report["identity"]["rows"] == 9


def test_identity_fails_when_one_number_differs(capture, capsys):
    base, images = capture
    table = pd.read_parquet(base / "results.parquet")
    column = "Green_CTCF"
    table.loc[0, column] = np.nextafter(table.loc[0, column], np.inf)  # one ulp: tolerance would hide it
    table.to_parquet(base / "results.parquet", index=False)
    code = _run("compare", "--baseline", base, "--images", images, "--check", "identity")
    report = json.loads(capsys.readouterr().out)
    assert code == 1 and not report["passed"]
    assert column in report["identity"]["reason"]


def test_std_columns_tolerate_last_digit_noise_unless_strict(capture, capsys):
    """NumPy's std depends on memory alignment (see RELAXED_SUFFIXES), so it is compared to 1e-12 and reported."""
    base, images = capture
    table = pd.read_parquet(base / "results.parquet")
    table.loc[0, "Green_StdIntensity"] = np.nextafter(table.loc[0, "Green_StdIntensity"], np.inf)
    table.to_parquet(base / "results.parquet", index=False)
    assert _run("compare", "--baseline", base, "--images", images, "--check", "identity") == 0
    report = json.loads(capsys.readouterr().out)
    assert 0 < report["identity"]["relaxed_columns"]["Green_StdIntensity"] < 1e-12
    assert _run("compare", "--baseline", base, "--images", images, "--check", "identity", "--strict") == 1
    assert "Green_StdIntensity" in json.loads(capsys.readouterr().out)["identity"]["reason"]


def test_std_columns_still_fail_when_really_different(capture, capsys):
    base, images = capture
    table = pd.read_parquet(base / "results.parquet")
    table.loc[0, "Green_StdIntensity"] *= 1.000001
    table.to_parquet(base / "results.parquet", index=False)
    assert _run("compare", "--baseline", base, "--images", images, "--check", "identity") == 1
    capsys.readouterr()


def test_identity_fails_when_the_images_differ(capture, capsys):
    base, images = capture
    other = _write_dataset(images.parent / "other data")
    for tif in other.glob("*/*.tif"):
        tifffile.imwrite(tif, tifffile.imread(tif) // 2)
    assert _run("compare", "--baseline", base, "--images", other, "--check", "identity") == 1
    assert not json.loads(capsys.readouterr().out)["identity"]["passed"]


def test_identity_fails_cleanly_when_an_image_is_missing(capture, tmp_path, capsys):
    base, _ = capture
    empty = tmp_path / "empty"
    empty.mkdir()
    code = _run("compare", "--baseline", base, "--images", empty, "--check", "identity")
    assert code == 1
    assert not json.loads(capsys.readouterr().out)["identity"]["passed"]


def test_identity_fails_when_a_mask_changed(capture, capsys):
    base, images = capture
    np.save(base / "masks" / "ctrl" / "img 01.npy", _masks(shift=2))  # same cells, other pixels
    assert _run("compare", "--baseline", base, "--images", images, "--check", "identity") == 1
    capsys.readouterr()


# ── segmentation tolerance ─────────────────────────────────────────


def test_segmentation_passes_for_identical_and_slightly_shifted_masks(capture, tmp_path, capsys):
    base, _ = capture
    same = _copy_masks(base, tmp_path / "same")
    assert _run("compare", "--baseline", base, "--candidate", same, "--check", "segmentation") == 0
    capsys.readouterr()
    shifted = _copy_masks(base, tmp_path / "shifted", lambda c, b, m: np.roll(m, 1, axis=1))
    assert _run("compare", "--baseline", base, "--candidate", shifted, "--check", "segmentation") == 0
    report = json.loads(capsys.readouterr().out)
    assert all(0.9 <= row["mean_best_iou"] < 1 for row in report["segmentation"]["images"])


def test_segmentation_fails_on_cell_count(capture, tmp_path, capsys):
    base, _ = capture

    def drop_two(cond, name, mask):
        if (cond, name) == ("ctrl", "img 01"):
            mask = mask.copy()
            mask[mask >= 2] = 0
        return mask

    cand = _copy_masks(base, tmp_path / "fewer", drop_two)
    code = _run("compare", "--baseline", base, "--candidate", cand, "--check", "segmentation")
    report = json.loads(capsys.readouterr().out)
    bad = [r for r in report["segmentation"]["images"] if not r["passed"]]
    assert code == 1 and [r["image"] for r in bad] == ["ctrl/img 01"]
    assert (bad[0]["baseline_cells"], bad[0]["candidate_cells"]) == (3, 1)


def test_segmentation_fails_on_overlap(capture, tmp_path, capsys):
    base, _ = capture
    cand = _copy_masks(base, tmp_path / "moved", lambda c, b, m: np.roll(m, 6, axis=1))  # same count, IoU 0.25
    assert _run("compare", "--baseline", base, "--candidate", cand, "--check", "segmentation") == 1
    rows = json.loads(capsys.readouterr().out)["segmentation"]["images"]
    assert all(r["baseline_cells"] == r["candidate_cells"] and r["mean_best_iou"] < 0.9 for r in rows)


def test_segmentation_fails_when_an_image_is_missing_from_the_candidate(capture, tmp_path, capsys):
    base, _ = capture
    cand = _copy_masks(base, tmp_path / "partial")
    (cand / "masks" / "drug" / "img 01.npy").unlink()
    assert _run("compare", "--baseline", base, "--candidate", cand, "--check", "segmentation") == 1
    rows = json.loads(capsys.readouterr().out)["segmentation"]["images"]
    assert [r["reason"] for r in rows if not r["passed"]] == ["missing from the candidate"]


def test_count_tolerance_is_two_percent_with_a_floor_of_one(capture, tmp_path, capsys):
    base, _ = capture
    big = np.zeros((200, 200), dtype=np.int32)
    n = 0
    for r in range(0, 200, 10):
        for c in range(0, 200, 10):
            n += 1
            big[r:r + 8, c:c + 8] = n  # 400 cells
    ref, ok, bad = (base.parent / name for name in ("ref", "ok", "bad"))
    for root, mask in ((ref, big), (ok, np.where(big > 392, 0, big)), (bad, np.where(big > 391, 0, big))):
        (root / "masks" / "c").mkdir(parents=True)
        np.save(root / "masks" / "c" / "i.npy", mask)
    (ref / "params.json").write_text("{}")
    assert _run("compare", "--baseline", ref, "--candidate", ok, "--check", "segmentation") == 0  # 8 = 2 %
    assert _run("compare", "--baseline", ref, "--candidate", bad, "--check", "segmentation") == 1  # 9 > 2 %
    capsys.readouterr()


def test_compare_needs_a_capture_and_a_candidate(tmp_path):
    with pytest.raises(SystemExit, match="no capture"):
        _run("compare", "--baseline", tmp_path, "--check", "identity")


def test_report_is_also_written_to_a_file(capture, tmp_path, capsys):
    base, images = capture
    out = tmp_path / "report.json"
    assert _run("compare", "--baseline", base, "--images", images, "--check", "identity", "--report", out) == 0
    assert json.loads(out.read_text())["passed"] is True
    capsys.readouterr()


# ── helpers ────────────────────────────────────────────────────────


def test_mean_best_iou_basics():
    a = _masks()
    assert baseline.mean_best_iou(a, a) == (1.0, 3)
    assert baseline.mean_best_iou(np.zeros_like(a), np.zeros_like(a)) == (1.0, 0)
    assert baseline.mean_best_iou(np.zeros_like(a), a) == (0.0, 0)
    assert baseline.mean_best_iou(a, np.zeros_like(a)) == (0.0, 3)
    half = a.copy()
    half[:, :] = np.where(half == 1, 0, half)
    assert baseline.mean_best_iou(a, half)[0] == pytest.approx(2 / 3)
    # best match, not label equality: a relabelled copy is the same segmentation
    relabelled = np.where(a > 0, 4 - a, 0)
    assert baseline.mean_best_iou(a, relabelled)[0] == 1.0


def test_default_roles_follow_wavelength_then_suffix():
    detection = {"channel_suffixes": ["w1", "w2", "w3"],
                 "channel_wavelengths": {"w1": 461.0, "w2": 520.0, "w3": 0.0},
                 "suggested_nuclear": "w2"}
    roles = {r["suffix"]: (r["role"], r["name"]) for r in baseline.default_channel_roles(detection)}
    assert roles == {"w1": ("nuclear", "DAPI/Hoechst"), "w2": ("marker", "520nm"), "w3": ("whole_cell", "Brightfield")}
    by_suffix = baseline.default_channel_roles(
        {"channel_suffixes": ["C0", "C1", "C2"], "suggested_nuclear": "C0", "suggested_cyto": "C1"})
    assert [(r["role"], r["name"]) for r in by_suffix] == [
        ("nuclear", "DAPI/Hoechst"), ("whole_cell", "TL"), ("marker", "C2")]


def test_default_requests_use_the_apps_defaults():
    req = baseline.default_requests("sid", {"channel_suffixes": ["C0", "C1"], "suggested_nuclear": "C0"})
    assert req["segmentation"]["diameter"] is None and req["segmentation"]["model_type"] == "cpsam"
    assert req["quantification"]["marker_suffixes"] == ["C1"]
    assert req["quantification"]["outlier_threshold"] == 3.5 and req["configure"]["nuclear_suffix"] == "C0"
