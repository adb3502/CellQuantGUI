"""Image previews: the rendered channel, its size, and the thumbnail.

The routes that read or render whole images are plain ``def`` routes, so
FastAPI runs them in its threadpool: as ``async`` routes they ran on the
event loop, and the preview of a 16k image (about 15 s) held up every other
request, the editor's prepare included.
"""

from pathlib import Path
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from cellquant.api.dependencies import get_session

router = APIRouter(prefix="/images", tags=["images"])

# How long a preview render waits for an editor open's pyramid build to finish before going ahead.
PREVIEW_DEFERS_S = 30.0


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
        from cellquant.editor.pyramid import wait_foreground_idle
        from cellquant.tiles.thumbnail import render_image
        # An image opening in the editor goes first: rendering a large preview meanwhile reads the
        # same whole planes and doubled the open of a never-seen 16k image. The wait is bounded.
        wait_foreground_idle(PREVIEW_DEFERS_S)
        render_image(src, cache_path, max_size=size if size > 0 else 0, color=color)

    return FileResponse(
        cache_path,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/{session_id}/{condition}/{base_name}/{channel}/metadata")
def get_image_metadata(
    session_id: str, condition: str, base_name: str, channel: str
):
    """Get image dimensions and metadata.

    ``dtype`` is the pixel type stored in the file (what the Inspector shows as bit
    depth); ``working_dtype`` is the type CellQuant measures on, which differs for
    anything that is not 16-bit (``load_image`` keeps uint16 and converts the rest
    to float32).
    """
    session = get_session(session_id)
    src = _resolve_image_path(session, condition, base_name, channel)

    from cellquant.core.io.image_loader import load_image
    img = load_image(src)

    return {
        "width": img.shape[1],
        "height": img.shape[0],
        "dtype": _stored_dtype(src),
        "working_dtype": str(img.dtype),
        "tile_size": 256,
    }


def _stored_dtype(path: Path) -> str:
    """The pixel type as stored in the file, read from the header where possible."""
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as tif:
            return str(tif.series[0].dtype)
    from skimage import io

    return str(io.imread(str(path)).dtype)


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
