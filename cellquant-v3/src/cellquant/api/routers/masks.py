"""Mask read endpoints: cell statistics and the rendered overlay.

Mask edits go through the desktop editor (``api/routers/editor.py``)."""

from pathlib import Path
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from cellquant.api.dependencies import get_session
from cellquant.api.schemas.masks import MaskStatsResponse

router = APIRouter(prefix="/masks", tags=["masks"])


@router.get("/{session_id}/{condition}/{base_name}/stats", response_model=MaskStatsResponse)
async def get_mask_stats(session_id: str, condition: str, base_name: str):
    """Get mask statistics (cell count, areas)."""
    session = get_session(session_id)
    masks = _get_masks(session, condition, base_name)

    import numpy as np
    from scipy.ndimage import sum as ndi_sum

    labels = np.unique(masks)
    labels = labels[labels != 0]
    n_cells = len(labels)

    if n_cells == 0:
        return MaskStatsResponse(n_cells=0, min_area=0, max_area=0, mean_area=0)

    ones = np.ones_like(masks)
    areas = ndi_sum(ones, masks, labels)

    return MaskStatsResponse(
        n_cells=n_cells,
        min_area=float(np.min(areas)),
        max_area=float(np.max(areas)),
        mean_area=float(np.mean(areas)),
    )


@router.get("/{session_id}/{condition}/{base_name}/render")
def render_mask_overlay(
    session_id: str,
    condition: str,
    base_name: str,
    size: int = Query(default=800, ge=100, le=4096),
    style: str = Query(default="filled", pattern="^(filled|outline)$"),
    bg: str = Query(default=""),
    nuclear: bool = Query(default=False),
):
    """Render mask overlay on a background image.

    bg: channel suffix to use as background (e.g. 'C0', 'C1', 'C2').
         If empty, uses the first available channel.
    """
    import numpy as np
    from PIL import Image
    from cellquant.tiles.thumbnail import imagej_auto_contrast
    from cellquant.core.segmentation.cellpose_engine import (
        _create_simple_overlay, _create_outline_overlay,
    )
    from cellquant.core.io.image_loader import load_image

    session = get_session(session_id)

    cond_data = session.conditions.get(condition, {})
    image_sets = cond_data.get("image_sets", {})
    channels = image_sets.get(base_name, {})
    if not channels:
        raise HTTPException(404, f"No channels found: {condition}/{base_name}")

    if nuclear:
        # Load nuclear masks
        nuc_mask_path = session.get_nuclear_mask_path(condition, base_name)
        if not nuc_mask_path.exists():
            raise HTTPException(404, f"Nuclear masks not found: {condition}/{base_name}")
        import numpy as np
        masks = np.load(nuc_mask_path)
        # Use nuclear_suffix as background channel
        nuclear_suffix = cond_data.get("nuclear_suffix", "")
        if nuclear_suffix:
            bg = nuclear_suffix
    else:
        masks = _get_masks(session, condition, base_name)

    # Sanitize bg for cache key
    bg_key = bg if bg else "default"
    cache_dir = session.get_render_dir(condition, base_name)
    # Outlines are saved as PNG (lossless) — JPEG destroys 1-px red lines via DCT compression
    cache_ext = "png" if style == "outline" else "jpg"
    cache_prefix = "nuclear_mask" if nuclear else "mask"
    cache_path = cache_dir / f"{cache_prefix}_{style}_{bg_key}_{size}.{cache_ext}"

    if not cache_path.exists():
        if bg:
            # Load a specific channel by suffix
            ch_path = channels.get(bg) or channels.get(bg.upper()) or channels.get(bg.lower())
            if not ch_path or not Path(ch_path).exists():
                raise HTTPException(404, f"Channel '{bg}' not found: {condition}/{base_name}")
            bg_img = load_image(ch_path)
        else:
            # Fallback: first available channel
            for suffix, ch_path in channels.items():
                if ch_path and Path(ch_path).exists():
                    bg_img = load_image(ch_path)
                    break
            else:
                raise HTTPException(404, f"No channel images found: {condition}/{base_name}")

        bg_uint8 = imagej_auto_contrast(bg_img)

        if style == "outline":
            overlay = _create_outline_overlay(bg_uint8, masks)
        else:
            overlay = _create_simple_overlay(bg_uint8, masks, alpha=0.5)
        pil_img = Image.fromarray(overlay, mode="RGB")
        if max(pil_img.size) > size:
            pil_img.thumbnail((size, size), Image.LANCZOS)
        from cellquant.tiles.thumbnail import save_atomically
        if style == "outline":
            save_atomically(pil_img, cache_path, "PNG")
        else:
            save_atomically(pil_img, cache_path, "JPEG", quality=90)

    media_type = "image/png" if style == "outline" else "image/jpeg"
    return FileResponse(
        cache_path,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=60"},
    )


# ── Helpers ───────────────────────────────────────────────


def _get_masks(session, condition: str, base_name: str):
    """Load masks from session memory or disk."""
    import numpy as np

    if condition in session.masks and base_name in session.masks[condition]:
        return session.masks[condition][base_name]

    mask_path = session.get_mask_path(condition, base_name)
    if mask_path.exists():
        masks = np.load(mask_path)
        if condition not in session.masks:
            session.masks[condition] = {}
        session.masks[condition][base_name] = masks
        return masks

    raise HTTPException(404, f"No masks for {condition}/{base_name}")
