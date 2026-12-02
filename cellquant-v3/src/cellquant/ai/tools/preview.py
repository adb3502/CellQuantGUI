"""``get_image_preview``: a small, 8-bit picture of one image for the model.

* Downsampled always: ``scale = min(0.5, 1024 / longest side)``, so a
  preview is at least 2x smaller than the source and at most ``MAX_EDGE``
  (1024) pixels on its long side; if the PNG still exceeds ``MAX_BYTES``
  (1 000 000 bytes) it is shrunk further until it fits.
* 8-bit, ImageJ-style auto-contrast; raw 16-bit data is never sent.
* The image is named by condition, image set and channel, all checked against
  the open experiment; the file must lie inside the experiment folder. No
  path goes in or comes out.
* Refused (as data, not as an error) when the administrator turned previews
  off, the provider cannot take images, or this login's accepted notice did
  not mention previews.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from cellquant.ai.config import LIMITS
from cellquant.ai.providers.base import ImagePart
from cellquant.ai.tools import ToolContext, ToolError, ToolOutput, register
from cellquant.ai.tools.context import conditions_of

MAX_EDGE = 1024
MAX_BYTES = 1_000_000
OUTLINE_RGB = (255, 255, 0)


class PreviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    condition: str = Field(min_length=1, max_length=300)
    base_name: str = Field(min_length=1, max_length=300)
    channel: Optional[str] = Field(default=None, max_length=120)
    with_masks: bool = False


def _inside(path: Path, root: Path) -> bool:
    try:
        real = Path(os.path.realpath(path))
        base = Path(os.path.realpath(root))
    except OSError:
        return False
    return real == base or base in real.parents


def preview_scale(height: int, width: int) -> float:
    return min(0.5, MAX_EDGE / max(height, width))


def _outlines(labels: np.ndarray) -> np.ndarray:
    edge = np.zeros(labels.shape, dtype=bool)
    edge[:-1, :] |= labels[:-1, :] != labels[1:, :]
    edge[1:, :] |= labels[1:, :] != labels[:-1, :]
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    return edge & (labels > 0)


def render_preview(img: np.ndarray, masks: np.ndarray | None) -> tuple[bytes, int, int, float]:
    """PNG bytes, width, height and scale for one 2-D plane (and its masks)."""
    from PIL import Image

    from cellquant.tiles.thumbnail import imagej_auto_contrast

    h, w = img.shape[:2]
    gray = Image.fromarray(imagej_auto_contrast(img))
    labels = Image.fromarray(masks.astype(np.int32)) if masks is not None else None  # mode "I"
    scale = preview_scale(h, w)
    while True:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = np.asarray(gray.resize(size, Image.Resampling.BOX))
        if labels is not None:
            lab = np.asarray(labels.resize(size, Image.Resampling.NEAREST))
            rgb = np.repeat(small[:, :, None], 3, axis=2)
            rgb[_outlines(lab)] = OUTLINE_RGB
            out = Image.fromarray(np.ascontiguousarray(rgb))
        else:
            out = Image.fromarray(np.ascontiguousarray(small))
        buf = io.BytesIO()
        out.save(buf, format="PNG", optimize=True)
        data = buf.getvalue()
        if len(data) <= MAX_BYTES or max(size) <= 64:
            return data, size[0], size[1], scale
        scale *= 0.75


def _refused(reason: str) -> ToolOutput:
    return ToolOutput({"available": False, "reason": reason})


@register("get_image_preview", "A reduced-size 8-bit preview (at most 1024 pixels on its long side) of one "
          "image of the open experiment, named by condition, image set and channel, optionally with cell "
          "outlines. May be unavailable; then work from names and numbers.", PreviewInput, "read")
async def get_image_preview(ctx: ToolContext, args: PreviewInput) -> ToolOutput:
    if not ctx.settings.previews_enabled:
        return _refused("An administrator has turned image previews off.")
    if not ctx.caps.images:
        return _refused("Image previews are not available on this connection.")
    if not ctx.previews_consented:
        return _refused("This person has not agreed to image previews being sent.")
    if ctx.previews_sent >= LIMITS.max_previews_per_turn:
        return _refused(f"At most {LIMITS.max_previews_per_turn} image previews per question; "
                        "work from the ones already shown.")
    s = ctx.session
    if s is None:
        raise ToolError("no experiment is open")
    cond = conditions_of(s).get(args.condition)
    if cond is None:
        raise ToolError("condition is not a condition of the open experiment")
    channels = (cond.get("image_sets") or {}).get(args.base_name)
    if not channels:
        raise ToolError("base_name is not an image set of that condition")
    channel = args.channel if args.channel is not None else sorted(channels)[0]
    if channel not in channels:
        raise ToolError("channel is not a channel of that image set")
    path = Path(str(channels[channel]))
    root = getattr(s, "experiment_path", None)
    if root is None or not _inside(path, Path(str(root))):
        raise ToolError("that image is not inside the experiment folder")

    import anyio

    def work():
        from cellquant.core.io.image_loader import load_image

        img = np.asarray(load_image(path))
        if img.ndim != 2:
            raise ToolError("that image is not a single 2-D plane")
        masks = None
        if args.with_masks:
            mpath = Path(s.directory) / "masks" / args.condition / f"{args.base_name}_masks.npy"
            if mpath.is_file():
                m = np.load(mpath, allow_pickle=False)
                masks = m if m.shape == img.shape else None
        png, width, height, scale = render_preview(img, masks)
        n_cells = int(len(np.unique(masks)) - (1 if (masks == 0).any() else 0)) if masks is not None else None
        return png, width, height, scale, n_cells, img.shape

    try:
        png, width, height, scale, n_cells, shape = await anyio.to_thread.run_sync(work)
    except ToolError:
        raise
    except Exception:
        raise ToolError("that image could not be read") from None
    payload = {"available": True, "condition": args.condition, "base_name": args.base_name, "channel": channel,
               "width": width, "height": height, "scale": round(scale, 4),
               "source_width": int(shape[1]), "source_height": int(shape[0]),
               "with_masks": n_cells is not None, "n_cells": n_cells, "bytes": len(png)}
    ctx.previews_sent += 1
    return ToolOutput(payload, images=[ImagePart("image/png", base64.b64encode(png).decode("ascii"))],
                      categories={"image_previews", "names"})
