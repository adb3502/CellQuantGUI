"""Image tile serving and server-side rendering.

The routes that read or render whole images are plain ``def`` routes, so
FastAPI runs them in its threadpool: as ``async`` routes they ran on the
event loop, and the preview of a 16k image (about 15 s) held up every other
request, the editor's prepare included.
"""

import threading
from pathlib import Path
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from cellquant.api.dependencies import get_session

router = APIRouter(prefix="/images", tags=["images"])

_tile_locks: dict[str, threading.Lock] = {}
_tile_locks_guard = threading.Lock()


def tile_dir_lock(tile_dir: Path) -> threading.Lock:
    """One generator per tile folder at a time (requests now run in parallel)."""
    with _tile_locks_guard:
        return _tile_locks.setdefault(str(tile_dir), threading.Lock())


def _resolve_image_path(session, condition: str, base_name: str, channel: str) -> Path:
    """Resolve a channel to its file path on disk."""
    cond_data = session.conditions.get(condition, {})
    image_sets = cond_data.get("image_sets", {})
    channels = image_sets.get(base_name, {})
    image_path = channels.get(channel) or channels.get(channel.upper())

    if not image_path or not Path(image_path).exists():
        raise HTTPException(404, f"Image not found: {condition}/{base_name}/{channel}")
    return Path(image_path)


@router.get("/{session_id}/{condition}/{base_name}/{channel}/render")
def render_preview(
    session_id: str,
    condition: str,
    base_name: str,
    channel: str,
    size: int = Query(default=800, ge=0, le=4096),
    color: str | None = Query(default=None, description="Hex color for LUT, e.g. #00FF00"),
):
    """
    Render a TIFF with ImageJ-identical auto-contrast.

    size=800 (default): display-size preview, ~30-60KB, instant browsing.
    size=0: full native resolution, lossless.
    color: optional hex color for false-color LUT rendering.
    """
    return _render_preview_impl(session_id, condition, base_name, channel, size, color)


def _render_preview_impl(
    session_id: str,
    condition: str,
    base_name: str,
    channel: str,
    size: int = 800,
    color: str | None = None,
):
    """Internal render implementation (safe to call directly)."""
    session = get_session(session_id)
    src = _resolve_image_path(session, condition, base_name, channel)

    cache_dir = session.get_render_dir(condition, base_name)

    # Include color in cache key so different LUTs get separate files
    color_tag = color.lstrip('#') if color else "gray"
    cache_path = cache_dir / f"{channel}_{size}_{color_tag}.jpg"

    if not cache_path.exists():
        from cellquant.tiles.thumbnail import render_image
        render_image(src, cache_path, max_size=size if size > 0 else 0, color=color)

    return FileResponse(
        cache_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/{session_id}/{condition}/{base_name}/{channel}/tile/{level}/{col}_{row}.png")
def get_tile(
    session_id: str,
    condition: str,
    base_name: str,
    channel: str,
    level: int,
    col: int,
    row: int,
):
    """Serve a DZI tile. Generates on demand if not cached."""
    # OpenLayers may send negative y coords; convert to positive row index
    if row < 0:
        row = -(row + 1)
    session = get_session(session_id)
    tile_dir = session.get_tile_dir(condition, base_name, channel)
    tile_path = tile_dir / str(level) / f"{col}_{row}.png"

    if not tile_path.exists():
        from cellquant.tiles.converter import generate_tiles_for_image
        src = _resolve_image_path(session, condition, base_name, channel)
        with tile_dir_lock(tile_dir):
            if not tile_path.exists():
                generate_tiles_for_image(src, tile_dir)

    if tile_path.exists():
        return FileResponse(tile_path, media_type="image/png")
    raise HTTPException(404, "Tile not found")


@router.get("/{session_id}/{condition}/{base_name}/{channel}/metadata")
def get_image_metadata(
    session_id: str, condition: str, base_name: str, channel: str
):
    """Get image dimensions and metadata."""
    session = get_session(session_id)
    src = _resolve_image_path(session, condition, base_name, channel)

    from cellquant.core.io.image_loader import load_image
    img = load_image(src)

    return {
        "width": img.shape[1],
        "height": img.shape[0],
        "dtype": str(img.dtype),
        "tile_size": 256,
    }


@router.get("/{session_id}/{condition}/{base_name}/{channel}/raw")
async def get_raw_tiff(session_id: str, condition: str, base_name: str, channel: str):
    """Serve the original TIFF file for ImageJ.JS embedding."""
    session = get_session(session_id)
    src = _resolve_image_path(session, condition, base_name, channel)
    return FileResponse(src, media_type="image/tiff", headers={"Cache-Control": "public, max-age=3600"})


@router.get("/{session_id}/{condition}/{base_name}/{channel}/png")
def get_png(session_id: str, condition: str, base_name: str, channel: str):
    """Serve image as 8-bit PNG with auto-contrast for ImageJ.JS."""
    import io
    from fastapi.responses import StreamingResponse
    from cellquant.core.io.image_loader import load_image
    from cellquant.tiles.thumbnail import imagej_auto_contrast
    from PIL import Image

    session = get_session(session_id)
    src = _resolve_image_path(session, condition, base_name, channel)

    cache_dir = session.get_render_dir(condition, base_name)
    cache_path = cache_dir / f"{channel}_full.png"

    if not cache_path.exists():
        img = load_image(src)
        img_8bit = imagej_auto_contrast(img)
        pil_img = Image.fromarray(img_8bit)
        from cellquant.tiles.thumbnail import save_atomically
        save_atomically(pil_img, cache_path, "PNG")

    return FileResponse(
        cache_path,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=3600"},
    )


# Keep legacy thumbnail routes for backward compatibility
@router.get("/{session_id}/{condition}/{base_name}/thumbnail")
def get_thumbnail(session_id: str, condition: str, base_name: str):
    """Legacy: redirect to render endpoint using first channel."""
    session = get_session(session_id)
    cond_data = session.conditions.get(condition, {})
    channels_data = cond_data.get("image_sets", {}).get(base_name, {})
    if not channels_data:
        raise HTTPException(404, "Image set not found")
    first_channel = next(iter(channels_data.keys()))
    return _render_preview_impl(session_id, condition, base_name, first_channel, size=512)
