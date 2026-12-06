"""What the ROI editor opens: images, masks and the manifest that names them."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import HTTPException

from cellquant import paths
from cellquant.api.schemas.editor import EditorChannel, MaskFingerprint, PrepareResponse
from cellquant.auth.current import get_current_login
from cellquant.core.io.image_loader import TimelapseInputError, load_image
from cellquant.editor.pyramid import PyramidInfo, ensure_pyramid, ensure_pyramids, warm_async

Kind = Literal["cell", "nuclear", "video", "tracked"]


def _mapped_plane(path: Path) -> np.ndarray | None:
    """The plane of a single-page, uncompressed 2D uint16/float32 TIFF, mapped from the file
    rather than decoded into memory (what `load_image` returns for it, read on demand); else None."""
    if path.suffix.lower() not in (".tif", ".tiff"):
        return None
    try:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            if len(tif.pages) != 1 or len(tif.series) != 1:
                return None
            page = tif.pages[0]
            if page.ndim != 2 or not page.is_memmappable:
                return None
            dtype = np.dtype(page.dtype)
            if dtype.newbyteorder("=") not in (np.dtype(np.uint16), np.dtype(np.float32)) or not dtype.isnative:
                return None
        return tifffile.memmap(path, mode="r")
    except Exception:
        return None


def _plane_loader(path: Path):
    def load():
        plane = _mapped_plane(path)
        return plane if plane is not None and plane.ndim == 2 else load_image(path)
    return load


def _mask_path(session, condition: str, base_name: str, kind: str) -> Path:
    if kind == "nuclear":
        return session.get_nuclear_mask_path(condition, base_name)
    if kind == "video":
        return session.get_video_mask_path(condition, base_name)
    return session.get_mask_path(condition, base_name)


def available_kinds(session, condition: str, base_name: str) -> list[str]:
    cond = session.conditions[condition]
    kinds = ["cell"]
    if cond.get("nuclear_suffix") or session.get_nuclear_mask_path(condition, base_name).exists():
        kinds.append("nuclear")
    # The path getter creates its folder in a writable project; asking only
    # whether a projection exists must not leave empty folders behind.
    if ((session.directory / "projections" / condition).is_dir()
            and session.get_video_projection_path(condition, base_name).exists()):
        kinds.append("video")
    if session.tracked_masks.get(condition, {}).get(base_name) is not None:
        kinds.append("tracked")
    return kinds


def _stage_tracked(mask: np.ndarray) -> Path:
    """Write a tracked mask to the cache under a name derived from its content."""
    mask = np.ascontiguousarray(mask)
    h = hashlib.sha256()
    h.update(mask.tobytes())
    h.update(repr(mask.shape).encode())
    h.update(str(mask.dtype).encode())
    target = paths.tracked_cache_dir() / f"{h.hexdigest()}.npy"
    if not target.exists():
        # A name no concurrent request shares; an existing final file wins.
        tmp = target.with_name(f"{target.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}")
        try:
            with open(tmp, "wb") as f:
                np.save(f, mask)
            try:
                os.replace(tmp, target)
            except OSError:
                if not target.exists():
                    raise
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def _roiset_path(mask_path: Path) -> Path:
    stem = mask_path.stem
    if stem.endswith("_masks"):
        stem = stem[: -len("_masks")]
    return mask_path.with_name(f"{stem}_RoiSet.zip")


def _view_only_reason(session, kind: str) -> str | None:
    if session.read_only:
        if session.locked_by:
            return f"this project is open in another CellQuant window ({session.locked_by})"
        return "the output folder cannot be written"
    if kind == "tracked":
        return "tracked time-lapse masks cannot be edited"
    return None


def _npy_shape(path: Path) -> tuple[int, ...]:
    """The array shape a ``.npy`` file's header gives. Read from the header alone: mapping a 1 GB
    mask (``np.load(mmap_mode="r")``) took 2.5 s on Windows right after the file was written."""
    from numpy.lib import format as npy_format

    with open(path, "rb") as f:
        version = npy_format.read_magic(f)
        read = npy_format.read_array_header_1_0 if version == (1, 0) else npy_format.read_array_header_2_0
        shape, _fortran, _dtype = read(f, max_header_size=1 << 20)
    return tuple(shape)


def _fingerprint(path: Path) -> MaskFingerprint | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return MaskFingerprint(size=st.st_size, mtime_ns=st.st_mtime_ns)


def prepare(session, condition: str, base_name: str, kind: Kind) -> PrepareResponse:
    cond = session.conditions.get(condition)
    if cond is None:
        raise HTTPException(404, f"No condition {condition}")
    plane_files = cond.get("image_sets", {}).get(base_name)
    if not plane_files:
        raise HTTPException(404, f"No image set {base_name}")

    kinds = available_kinds(session, condition, base_name)
    if kind not in kinds:
        raise HTTPException(404, f"No {kind} masks for this image")

    # Mask
    if kind == "tracked":
        mask_path = _stage_tracked(session.tracked_masks[condition][base_name])
    else:
        mask_path = _mask_path(session, condition, base_name, kind)
    mask_exists = mask_path.exists()

    # Images
    infos: list[tuple[str, str, PyramidInfo]] = []
    first_file = str(next(iter(plane_files.values())))
    try:
        if kind == "video":
            proj = session.get_video_projection_path(condition, base_name)

            def load_projection(p=proj):
                arr = np.load(p)
                if arr.ndim != 2:
                    raise HTTPException(422, "the video projection is not a 2D image")
                return arr

            infos.append(("projection", str(proj), ensure_pyramid(proj, "projection", load_projection, wait="coarse")))
        else:
            # Each channel's pyramid on its own thread; the editor opens once every channel has its
            # coarse levels, and the finer ones follow in the background.
            items = [(name, Path(file)) for name, file in plane_files.items()]
            built = ensure_pyramids([(path, "plane", _plane_loader(path)) for _name, path in items], wait="coarse")
            infos.extend((name, str(path), info) for (name, path), info in zip(items, built))
    except TimelapseInputError as exc:
        raise HTTPException(422, str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))

    width, height = infos[0][2].width, infos[0][2].height
    if any((i.width, i.height) != (width, height) for _n, _s, i in infos):
        raise HTTPException(422, "mask and image sizes differ")
    if mask_exists:
        mask_shape = _npy_shape(mask_path)
        if tuple(mask_shape) != (height, width):
            raise HTTPException(422, "mask and image sizes differ")

    # Editability
    reason = _view_only_reason(session, kind)
    editable = reason is None
    journal = roiset = None
    if editable:
        journal = mask_path.parent / ".edits" / f"{mask_path.name}.cqj"
        roiset = _roiset_path(mask_path)
        # What a RoiSet write cut off (a window closed mid-write) left beside it.
        from cellquant.editor.roiset import sweep_temp_files
        sweep_temp_files(roiset)

    response = PrepareResponse(
        width=width,
        height=height,
        kind=kind,
        editable=editable,
        view_only_reason=reason,
        available_kinds=kinds,
        login=get_current_login(),
        mask_path=str(mask_path),
        mask_exists=mask_exists,
        mask_fingerprint=_fingerprint(mask_path) if mask_exists else None,
        journal_path=str(journal) if journal else None,
        roiset_path=str(roiset) if roiset else None,
        fiji_image_path=first_file,
        staged_dir=str(paths.staged_dir()),
        channels=[
            EditorChannel(
                name=name,
                source_path=src,
                dtype=info.dtype,
                pyramid_dir=str(info.dir),
                levels=info.levels,
                display_min=info.display_min,
                display_max=info.display_max,
                plane_min=info.plane_min,
                plane_max=info.plane_max,
                ready_from=info.ready_from,
            )
            for name, src, info in infos
        ],
    )

    if kind != "video":
        warm_async([
            (Path(f), "plane", _plane_loader(Path(f)))
            for other, files in cond.get("image_sets", {}).items()
            if other != base_name
            for f in files.values()
        ])
    return response
