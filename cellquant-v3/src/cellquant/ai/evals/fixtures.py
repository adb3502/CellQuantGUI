"""Synthetic experiments for eval cases, written into a temp folder whose path has a space.

A case's ``fixture`` table (all keys optional; an empty or missing table
means no experiment is open):

* ``conditions`` (list) and either ``sets`` + ``channels`` (files are
  ``<set>_<channel>.tif``) or ``files`` (name patterns; ``{c}`` is the
  condition, ``{s}`` the set); ``shape = [h, w]``;
* ``dtype`` (``uint16``, ``uint8``, ``float32``) and ``dtypes`` per condition;
* ``kind``: ``image`` (default), ``zstack`` (ImageJ ``ZYX``) or ``timelapse``
  (ImageJ ``TYX``), with ``frames``; ``kinds`` per condition;
* ``wavelengths``: ``{channel: nm}`` written as MetaMorph XML, as microscopes do;
* ``saturate``: channels with a tenth of their pixels at the type's maximum;
* ``masks``: ``"normal"`` for every image set, or a table
  ``{default = "normal", "<condition>/<set>" = "over" | "under" | "none"}``;
* ``results``: a results table (``markers``, ``conditions`` with ``n``,
  ``mean`` (or ``means`` per marker), ``sd`` (0 gives exact values a case can
  quote), ``outliers`` fraction, ``background`` method, ``sets``; ``jc1``
  ratios per condition with ``jc1_sd`` as a fraction of the ratio, default 0);
* ``read_only``: open the experiment read-only;
* ``log_lines``: lines in today's engine log (``write_log_lines``).

``build_session`` turns the folder into a ``Session`` the way the scan endpoint
does (same detector, same data-type summary), without the session manager
and without writing into the output folder.
"""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import numpy as np

CELL = 16  # cell diameter in pixels
PITCH = 24  # distance between cell centres


def _rng(seed: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16))


def _grid(shape, pitch=PITCH):
    h, w = shape
    for y in range(pitch // 2, h - CELL // 2, pitch):
        for x in range(pitch // 2, w - CELL // 2, pitch):
            yield y, x


def cell_labels(shape, mode: str = "normal") -> np.ndarray:
    """Label image of round cells on a grid. ``over``: each cell split in four
    (over-segmentation); ``under``: runs of three neighbours merged into one label."""
    labels = np.zeros(shape, np.int32)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    n = 0
    for i, (y, x) in enumerate(_grid(shape)):
        disk = (yy - y) ** 2 + (xx - x) ** 2 <= (CELL // 2) ** 2
        if mode == "over":
            for qy in (0, 1):
                for qx in (0, 1):
                    n += 1
                    quad = disk & ((yy >= y) == bool(qy)) & ((xx >= x) == bool(qx))
                    labels[quad] = n
        elif mode == "under":
            if i % 3 == 0:
                n += 1
            labels[disk] = n
            if i % 3 != 2 and x + PITCH < shape[1] - CELL // 2:
                bridge = (np.abs(yy - y) <= 2) & (xx >= x) & (xx <= x + PITCH)
                labels[bridge] = n
        else:
            n += 1
            labels[disk] = n
    return labels


def _image(shape, dtype: str, rng, saturate: bool) -> np.ndarray:
    base = rng.normal(200, 20, shape)
    base[cell_labels(shape) > 0] += 1500
    if dtype == "uint8":
        img = np.clip(base / 8, 0, 254).astype(np.uint8)
        top = 255
    elif dtype == "float32":
        img = (base / 4000).astype(np.float32)
        top = None
    else:
        img = np.clip(base, 0, 65534).astype(np.uint16)
        top = 65535
    if saturate and top is not None:
        img[: max(1, shape[0] // 10), :] = top
    return img


def _write_tiff(path: Path, img: np.ndarray, kind: str, frames: int, wavelength: float | None) -> None:
    import tifffile

    desc = None
    if wavelength is not None:
        desc = f'<MetaData><prop id="wavelength" type="float" value="{wavelength}"/></MetaData>'
    if kind in ("zstack", "timelapse"):
        stack = np.stack([img] * frames)
        tifffile.imwrite(path, stack, imagej=True, metadata={"axes": "ZYX" if kind == "zstack" else "TYX"})
    else:
        tifffile.imwrite(path, img, description=desc)


def _channel_of(name: str, channels: list[str]) -> str | None:
    stem = Path(name).stem
    for ch in sorted(channels, key=len, reverse=True):
        if stem.endswith(ch):
            return ch
    return None


def write_fixture(spec: dict, root: Path, seed: str) -> Path | None:
    """Write the experiment; returns its folder (``None`` when there is none)."""
    conditions = spec.get("conditions") or []
    if not conditions:
        return None
    rng = _rng(seed)
    folder = root / "eval experiment"
    shape = tuple(spec.get("shape", [96, 96]))
    channels = list(spec.get("channels") or [])
    sets = list(spec.get("sets") or ["A1"])
    patterns = spec.get("files") or [f"{{s}}_{ch}.tif" for ch in channels]
    wavelengths = spec.get("wavelengths") or {}
    saturate = set(spec.get("saturate") or [])
    frames = int(spec.get("frames", 7))
    for cond in conditions:
        kind = (spec.get("kinds") or {}).get(cond, spec.get("kind", "image"))
        (folder / cond).mkdir(parents=True, exist_ok=True)
        dtype = (spec.get("dtypes") or {}).get(cond, spec.get("dtype", "uint16"))
        for s in sets:
            for pattern in patterns:
                name = pattern.replace("{c}", cond).replace("{s}", s)
                ch = _channel_of(name, channels) or Path(name).stem.rsplit("_", 1)[-1]
                img = _image(shape, dtype, rng, ch in saturate)
                _write_tiff(folder / cond / name, img, kind, frames, wavelengths.get(ch))
    return folder


def output_folder(folder: Path) -> Path:
    return folder.parent / f"{folder.name}_output"


def build_session(folder: Path, spec: dict):
    """A ``Session`` for ``folder``, as the scan endpoint would make it."""
    from cellquant.api.routers.experiments import _summarise_folder_data_type
    from cellquant.core.io.channel_detect import detect_image_sets
    from cellquant.sessions.models import Session

    out = output_folder(folder)
    out.mkdir(parents=True, exist_ok=True)
    session = Session(id=uuid.uuid4().hex, directory=out, read_only=bool(spec.get("read_only")))
    for subdir in sorted(p for p in folder.iterdir() if p.is_dir()):
        tiffs = [f for f in subdir.iterdir() if f.suffix.lower() in (".tif", ".tiff")]
        if not tiffs:
            continue
        det = detect_image_sets(tiffs)
        summary = _summarise_folder_data_type(subdir)
        session.conditions[subdir.name] = {
            "name": subdir.name,
            "path": str(subdir),
            "n_images": det.n_image_sets,
            "image_sets": {bn: {k: str(v) for k, v in chs.items()} for bn, chs in det.image_sets.items()},
            "channel_suffixes": det.channel_suffixes,
            "nuclear_suffix": det.suggested_nuclear,
            "cyto_suffix": det.suggested_cyto,
            "suggested_markers": det.suggested_markers,
            "data_type": summary.data_type.value,
            "n_frames": summary.n_frames_typical,
        }
    session.experiment_path = folder
    _write_masks(session, spec)
    _write_results(session, spec, _rng(str(folder)))
    return session


def _mask_mode(spec_masks, condition: str, base: str) -> str:
    if spec_masks is None:
        return "none"
    if isinstance(spec_masks, str):
        return spec_masks
    return spec_masks.get(f"{condition}/{base}", spec_masks.get("default", "normal"))


def _write_masks(session, spec: dict) -> None:
    masks = spec.get("masks")
    if masks is None:
        return
    for cond, c in session.conditions.items():
        for base, chans in (c.get("image_sets") or {}).items():
            mode = _mask_mode(masks, cond, base)
            if mode == "none":
                continue
            import tifffile

            first = next(iter(chans.values()))
            with tifffile.TiffFile(first) as tif:
                shape = tuple(tif.series[0].shape[-2:])
            path = Path(session.directory) / "masks" / cond / f"{base}_masks.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, cell_labels(shape, mode))


def results_table(spec: dict, rng: np.random.Generator):
    """The results table a quantification run would have saved, from ``spec``."""
    import pandas as pd

    markers = list(spec.get("markers") or ["GFP"])
    jc1 = spec.get("jc1") or {}
    frames = []
    for cond, c in (spec.get("conditions") or {}).items():
        n = int(c.get("n", 100))
        sets = list(c.get("sets") or ["A1", "A2"])
        df = pd.DataFrame({
            "Condition": [cond] * n,
            "SegmentationType": ["whole_cell"] * n,
            "ImageSet": [sets[i % len(sets)] for i in range(n)],
            "CellID": np.arange(1, n + 1),
            "Area": rng.normal(c.get("area", 300), 30, n).round(1),
        })
        for m in markers:
            mean = (c.get("means") or {}).get(m, c.get("mean", 1000))
            df[f"{m}_CTCF"] = rng.normal(mean, c.get("sd", 100), n).round(2)
        k = int(round(n * float(c.get("outliers", 0.0))))
        df["is_outlier_area"] = False
        for m in markers:
            df[f"is_outlier_{m}"] = [j < k for j in range(n)]
        bg = c.get("background", "masked_annular_ring")
        df["background_method"] = bg
        if cond in jc1:
            df["JC1_Ratio"] = rng.normal(jc1[cond], float(spec.get("jc1_sd", 0.0)) * jc1[cond], n).round(3)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else None


def _write_results(session, spec: dict, rng) -> None:
    res = spec.get("results")
    if not res:
        return
    df = results_table(res, rng)
    if df is None:
        return
    path = Path(session.directory) / "results" / "ctcf_results.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def write_log_lines(lines: list[str]) -> None:
    """Append ``lines`` to today's engine log (the folder ``paths.logs_dir()`` names)."""
    from datetime import datetime

    from cellquant import paths

    path = paths.logs_dir() / f"engine-{datetime.now().strftime('%Y%m%d')}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
