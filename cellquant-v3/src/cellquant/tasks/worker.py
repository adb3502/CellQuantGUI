"""Task workers that wrap core pipeline operations."""

import os
from pathlib import Path
from typing import Optional

from cellquant.core.io.channel_detect import resolve_channel_path
from cellquant.tasks.queue import TaskInfo, TaskQueue

# Which version of the measurement rules produced a quantification's rows
# (recorded per run; part of what a kept per-image frame must match, so a
# partial update never mixes rows computed under different rules).
# 2026-12-04: cytoplasmic MCF for mitochondrial markers.
MEASUREMENT_RULES = "2026-12-04"
# Request values of ``background_scope`` (omitted = "kept_cells", the old rule).
BACKGROUND_SCOPES = ("kept_cells", "all_objects")

NO_NUCLEAR_CHANNEL = (
    "Nucleus and cytoplasm measurements need a nuclear channel (a DNA stain such as DAPI or Hoechst). "
    "Set one in the channel table, or untick Nucleus and Cytoplasm."
)


def run_segmentation_task(
    task: TaskInfo,
    queue: TaskQueue,
    session,
    seg_params: dict,
):
    """Run segmentation in background thread."""
    from cellquant.core.segmentation.cellpose_engine import (
        CellposeEngine,
        SegmentationParams,
        _create_simple_overlay,
        _create_outline_overlay,
    )
    from cellquant.core.io.image_loader import load_image, normalize_image
    from cellquant.core.io.mask_io import save_mask
    from cellquant.tiles.thumbnail import imagej_auto_contrast
    from PIL import Image
    import numpy as np

    # Filter to only fields that SegmentationParams accepts
    import dataclasses
    _param_fields = {f.name for f in dataclasses.fields(SegmentationParams)}
    params = SegmentationParams(**{k: v for k, v in seg_params.items() if k in _param_fields})
    custom_model_path = seg_params.get("custom_model_path")
    from cellquant.core.segmentation.model_names import describe, model_actually_used
    from cellquant.tasks import run_record
    from cellquant.editor import mask_writer, stale as edit_guard, state as edit_state
    # The edited images the person chose, for this run, to overwrite (the
    # route lists them in the confirmation). Any other edited image is kept.
    overwrite_edited = (
        {(str(c), str(b)) for c, b in seg_params.get("overwrite_edited") or []}
        if seg_params.get("edited") == "overwrite" else set()
    )
    model_info = model_actually_used(params.model_type, custom_model_path)
    # Fine-tuned models: name -> weights file, resolved in the model library by the route.
    model_files = seg_params.get("model_files") or {}
    weights = _weights_records(model_files)
    if params.model_type in weights:
        model_info["weights"] = weights[params.model_type]
    run_entry = {"kind": "segmentation", "started_at": run_record.now(), "model": model_info,
                 "images": {}, "nucleus_preview": None}
    print(f"[CellQuant] Segmentation {describe(model_info)}")
    print(f"[CellQuant] Initializing Cellpose engine: requested model={params.model_type}, gpu={params.use_gpu}")
    engine = CellposeEngine(
        model_type=params.model_type,
        use_gpu=params.use_gpu,
        batch_size=params.batch_size,
        custom_model_path=custom_model_path,
    )
    print(f"[CellQuant] Engine created, loading model...")

    # Clear cached renders so previews use fresh channel config
    import shutil
    renders_dir = session.directory / "renders"
    if renders_dir.exists():
        shutil.rmtree(renders_dir, ignore_errors=True)

    total_images = sum(
        len(cond.get("image_sets", {})) for cond in session.conditions.values()
    )
    task.total = total_images
    processed = 0
    total_cells = 0

    # Cache engines by model_type to avoid reloading identical models
    engine_cache: dict = {params.model_type: engine}

    # Nuclear segmentation for preview
    has_any_nuclear = any(
        cond.get("nuclear_suffix") for cond in session.conditions.values()
    )
    nuclear_seg_engine = None
    if has_any_nuclear:
        nuclear_seg_engine = CellposeEngine(
            model_type="nuclei",
            use_gpu=params.use_gpu,
            batch_size=params.batch_size,
        )
        nuclei_info = model_actually_used("nuclei")
        run_entry["nucleus_preview"] = {**nuclei_info, "applied_to": "nuclear channel"}
        print(f"[CellQuant] Nucleus preview: {nuclei_info['label']} on the nuclear channel "
              f"({describe(nuclei_info)})")

    for cond_name, cond_data in session.conditions.items():
        if task.status == "cancelled":
            break

        image_sets = cond_data.get("image_sets", {})
        nuclear_suffix = cond_data.get("nuclear_suffix", "C0")
        cyto_suffix = cond_data.get("cyto_suffix", "C1")

        # Apply per-condition overrides if any
        cond_overrides = seg_params.get("condition_overrides", {}).get(cond_name, {})
        cond_diameter = cond_overrides.get("diameter", params.diameter)
        cond_flow = cond_overrides.get("flow_threshold", params.flow_threshold)
        cond_cellprob = cond_overrides.get("cellprob_threshold", params.cellprob_threshold)
        cond_min_size = cond_overrides.get("min_size", params.min_size)
        cond_pre_smooth = cond_overrides.get("pre_smooth_sigma") or 0

        # Per-condition model type (lazy-loads new engine if different from global)
        cond_model = cond_overrides.get("model_type") or params.model_type
        if cond_model not in engine_cache:
            print(f"[CellQuant] Loading per-condition model for {cond_name} (requested '{cond_model}')")
            engine_cache[cond_model] = CellposeEngine(
                model_type=cond_model,
                use_gpu=params.use_gpu,
                batch_size=params.batch_size,
                custom_model_path=model_files.get(cond_model),
            )
        active_engine = engine_cache[cond_model]
        cond_info = model_info if cond_model == params.model_type else \
            model_actually_used(cond_model, model_files.get(cond_model))
        if cond_model in weights and "weights" not in cond_info:
            cond_info = {**cond_info, "weights": weights[cond_model]}
        if cond_model != params.model_type:
            print(f"[CellQuant] {cond_name}: {describe(cond_info)}")

        # User-selected segmentation channels (per-condition or global)
        seg_suffixes = cond_overrides.get("segmentation_suffixes") or seg_params.get("segmentation_suffixes")

        for base_name, channels in image_sets.items():
            if task.status == "cancelled":
                break

            # Skip existing masks if requested
            if seg_params.get("skip_existing", False):
                mask_path = session.get_mask_path(cond_name, base_name)
                if mask_path.exists():
                    session.masks.setdefault(cond_name, {})[base_name] = np.load(mask_path)
                    n_cells = int(session.masks[cond_name][base_name].max())
                    total_cells += n_cells
                    print(f"[CellQuant] Skipping {cond_name}/{base_name} (mask exists, {n_cells} cells)")
                    run_entry["images"][f"{cond_name}/{base_name}"] = {"model": run_record.EXISTING_MASK}
                    processed += 1
                    queue.update_progress(
                        task,
                        current=processed,
                        stage="segmenting",
                        condition=cond_name,
                        image_set=base_name,
                        message=f"Skipped {cond_name}/{base_name} (existing mask)",
                    )
                    continue

            # Masks edited in the editor are never replaced, unless the person
            # chose, for this run, to overwrite exactly these edited images.
            may_overwrite = (cond_name, base_name) in overwrite_edited
            if not may_overwrite and edit_guard.is_edited(session, edit_guard.CTCF_KINDS, cond_name, base_name):
                total_cells += _keep_edited(session, queue, task, run_entry, cond_name, base_name, processed + 1)
                processed += 1
                continue

            queue.update_progress(
                task,
                current=processed,
                stage="segmenting",
                condition=cond_name,
                image_set=base_name,
                message=f"Segmenting {cond_name}/{base_name}",
            )

            # Build segmentation input from user-selected channels (or default nuclear+cyto)
            if seg_suffixes:
                # Use exactly the channels the user selected for segmentation
                loaded_channels = []
                for suffix in seg_suffixes:
                    ch_path = resolve_channel_path(channels, suffix)
                    if ch_path:
                        img = load_image(ch_path)
                        loaded_channels.append(normalize_image(img))
                if not loaded_channels:
                    print(f"[CellQuant] Skipping {cond_name}/{base_name} (no matching channels for {seg_suffixes})")
                    processed += 1
                    continue
                if len(loaded_channels) == 1:
                    seg_input = loaded_channels[0]
                else:
                    seg_input = np.stack(loaded_channels, axis=0)
            else:
                # Default: cyto/brightfield channel only
                cyto_path = resolve_channel_path(channels, cyto_suffix)
                if cyto_path:
                    cyto_img = load_image(cyto_path)
                    seg_input = normalize_image(cyto_img)
                else:
                    # Fallback to nuclear if no cyto available
                    nuc_path = resolve_channel_path(channels, nuclear_suffix)
                    if not nuc_path:
                        processed += 1
                        continue
                    nuc_img = load_image(nuc_path)
                    seg_input = normalize_image(nuc_img)

            # Pre-smoothing: Gaussian blur fills in hollow/ring-shaped nuclei
            if cond_pre_smooth and cond_pre_smooth > 0:
                from scipy.ndimage import gaussian_filter
                if seg_input.ndim == 2:
                    seg_input = gaussian_filter(seg_input.astype(np.float32), sigma=cond_pre_smooth)
                else:
                    seg_input = np.stack(
                        [gaussian_filter(seg_input[i].astype(np.float32), sigma=cond_pre_smooth)
                         for i in range(seg_input.shape[0])], axis=0
                    )
                print(f"[CellQuant]   -> pre-smoothed with sigma={cond_pre_smooth}")

            print(f"[CellQuant] Segmenting {cond_name}/{base_name} (model: {cond_info['label']})...")
            result = active_engine.segment_single(
                seg_input,
                diameter=cond_diameter,
                flow_threshold=cond_flow,
                cellprob_threshold=cond_cellprob,
                min_size=cond_min_size,
                channels=params.channels,
            )

            masks = result.masks
            n_cells = result.n_cells

            # Save to disk (re-checked under the editor's commit lock: an edit
            # saved while this image was segmented is kept).
            if not mask_writer.write_generated(session, "cell", cond_name, base_name, masks,
                                               allow_edited=may_overwrite):
                total_cells += _keep_edited(session, queue, task, run_entry, cond_name, base_name, processed + 1)
                processed += 1
                continue
            run_entry["images"][f"{cond_name}/{base_name}"] = {
                "model": cond_info["label"], "used": cond_info["used"], "requested": cond_info["requested"]}
            if "weights" in cond_info:
                run_entry["images"][f"{cond_name}/{base_name}"]["weights_sha256"] = cond_info["weights"]["sha256"]
            total_cells += n_cells
            print(f"[CellQuant]   -> {n_cells} cells detected")
            overwritten = {"cell"}

            # Store in session
            if cond_name not in session.masks:
                session.masks[cond_name] = {}
            session.masks[cond_name][base_name] = masks

            # Save outputs to per-image-set folder (matching v1 structure)
            image_set_dir = session.directory / cond_name / base_name
            image_set_dir.mkdir(parents=True, exist_ok=True)
            try:
                from skimage import io as skio

                seg_type = params.model_type

                # Mask TIFF (uint16, compatible with ImageJ/FIJI)
                skio.imsave(
                    str(image_set_dir / f"{base_name}_masks_{seg_type}.tif"),
                    masks.astype(np.uint16),
                    check_contrast=False,
                )

                # Build visual composite from all channels (matching v1)
                channel_imgs = [nuc_img.astype(np.float64)]
                for suffix, ch_path in channels.items():
                    if nuclear_suffix and suffix in (
                        nuclear_suffix, nuclear_suffix.upper()
                    ):
                        continue  # already loaded
                    if ch_path and Path(ch_path).exists():
                        channel_imgs.append(load_image(ch_path).astype(np.float64))
                if len(channel_imgs) == 1:
                    composite = channel_imgs[0]
                else:
                    composite = np.sum(np.stack(channel_imgs, axis=0), axis=0)
                composite_uint8 = imagej_auto_contrast(composite)

                # Outline overlay (red cell boundaries)
                outline = _create_outline_overlay(composite_uint8, masks)
                Image.fromarray(outline, "RGB").save(
                    image_set_dir / f"{base_name}_outline_overlay_{seg_type}.png"
                )

                # Colorful segmentation overlay
                filled = _create_simple_overlay(composite_uint8, masks, alpha=0.5)
                Image.fromarray(filled, "RGB").save(
                    image_set_dir / f"{base_name}_colorful_segmentation_{seg_type}.png"
                )

                print(f"[CellQuant]   -> Saved masks + overlays to {cond_name}/{base_name}/")
            except Exception as e:
                print(f"[CellQuant] Warning: output save failed for {base_name}: {e}")

            # Nuclear segmentation preview
            if nuclear_seg_engine and nuclear_suffix:
                nuc_path = channels.get(nuclear_suffix) or channels.get(nuclear_suffix.upper())
                if nuc_path:
                    try:
                        nuc_img = load_image(nuc_path)
                        nuc_result = nuclear_seg_engine.segment_single(
                            normalize_image(nuc_img),
                            diameter=0,
                            flow_threshold=params.flow_threshold,
                            cellprob_threshold=params.cellprob_threshold,
                        )
                        nuclear_masks = nuc_result.masks
                        # Save nuclear masks (an edited one is kept, as above)
                        if not mask_writer.write_generated(session, "nuclear", cond_name, base_name,
                                                           nuclear_masks, allow_edited=may_overwrite):
                            raise RuntimeError("its nuclear mask was edited in the editor; kept")
                        overwritten.add("nuclear")
                        # Save nuclear overlays
                        nuc_uint8 = imagej_auto_contrast(nuc_img.astype(np.float64))
                        from PIL import Image as PILImage
                        nuc_outline = _create_outline_overlay(nuc_uint8, nuclear_masks)
                        PILImage.fromarray(nuc_outline, "RGB").save(
                            image_set_dir / f"{base_name}_nuclear_outline.png"
                        )
                        nuc_filled = _create_simple_overlay(nuc_uint8, nuclear_masks, alpha=0.5)
                        PILImage.fromarray(nuc_filled, "RGB").save(
                            image_set_dir / f"{base_name}_nuclear_filled.jpg"
                        )
                        print(f"[CellQuant]   -> Nuclear: {nuc_result.n_cells} nuclei")
                        task.progress_data = {"has_nuclear": True}
                    except Exception as e:
                        print(f"[CellQuant] Warning: nuclear seg failed for {base_name}: {e}")

            if may_overwrite:
                # The person chose to overwrite this image's edits: what was
                # replaced is no longer an edit, and its journals are moot.
                try:
                    edit_state.clear_edited(session, overwritten, [(cond_name, base_name)])
                except edit_state.StateUnreadable as exc:
                    print(f"[CellQuant] Warning: could not clear the edited mark of {cond_name}/{base_name}: {exc}")

            processed += 1

    for eng in engine_cache.values():
        eng.clear_gpu_memory()
    if nuclear_seg_engine:
        nuclear_seg_engine.clear_gpu_memory()
    run_entry["finished_at"] = run_record.now()
    if task.status == "cancelled":
        run_entry["cancelled"] = True
    run_record.append_run(session.directory, run_entry)
    return {"total_cells": total_cells, "images_processed": processed,
            "model_used": model_info["label"]}


def _weights_records(model_files: dict) -> dict:
    """``{name: {"name", "file", "sha256"}}`` of the fine-tuned weights a run loads."""
    from cellquant.core.segmentation.model_library import weights_record

    return {name: weights_record(name, file) for name, file in model_files.items()}


def _keep_edited(session, queue, task, run_entry, cond_name, base_name, current) -> int:
    """Pass over an image whose masks were edited in the editor: nothing is
    written; its saved mask is what later steps use. Returns its cell count."""
    import numpy as np
    from cellquant.editor.stale import EDITED_KEPT

    n_cells = 0
    mask_path = session.get_mask_path(cond_name, base_name)
    try:
        if mask_path.exists():
            session.masks.setdefault(cond_name, {})[base_name] = np.load(mask_path)
            n_cells = int(session.masks[cond_name][base_name].max())
    except Exception as exc:  # noqa: BLE001 - kept either way; quantification reads it again
        print(f"[CellQuant] Warning: could not read the edited mask of {cond_name}/{base_name}: {exc}")
    print(f"[CellQuant] Skipping {cond_name}/{base_name} (edited in the editor; its masks are kept)")
    run_entry["images"][f"{cond_name}/{base_name}"] = {"model": EDITED_KEPT}
    queue.update_progress(
        task,
        current=current,
        stage="segmenting",
        condition=cond_name,
        image_set=base_name,
        message=f"Skipped {cond_name}/{base_name} (edited in the editor)",
    )
    return n_cells


# QC filters: request value field -> the field saying whether its box is ticked.
QC_FILTER_TICKS = {
    "area_iqr_factor": "use_area_iqr",
    "min_solidity": "use_solidity",
    "max_eccentricity": "use_eccentricity",
    "min_circularity": "use_circularity",
    "max_aspect_ratio": "use_aspect_ratio",
}
# What the app sent for every shape filter, ticked or not, before requests said
# which boxes were ticked. Only such older requests read these values as "off".
_LEGACY_UNTICKED_VALUES = {
    "min_solidity": 0.80,
    "max_eccentricity": 0.90,
    "min_circularity": 0.40,
    "max_aspect_ratio": 3.0,
}


def qc_config_from_request(qc_raw: dict):
    """The QC filters a quantification request asks for.

    A ticked filter applies at the value sent, whatever it is; an unticked one
    is off. A request that does not say what is ticked (no ``use_*`` field)
    comes from an older client and is read the way it always was: no value, or
    exactly the old slider starting value, meant off, and the area IQR factor
    was never applied.
    """
    from cellquant.core.quantification.qc_filters import QCFilterConfig

    says_ticked = any(qc_raw.get(flag) is not None for flag in QC_FILTER_TICKS.values())

    def value(key: str):
        v = qc_raw.get(key)
        if says_ticked:
            if not qc_raw.get(QC_FILTER_TICKS[key]):
                return None
            if v is None:
                raise ValueError(f"QC filter '{key}' is ticked but no value was sent")
            return v
        if key == "area_iqr_factor" or v is None or v == _LEGACY_UNTICKED_VALUES[key]:
            return None
        return v

    return QCFilterConfig(
        remove_border_objects=qc_raw.get("remove_border_objects", True),
        min_area=qc_raw.get("min_area"),
        max_area=qc_raw.get("max_area"),
        area_iqr_factor=value("area_iqr_factor"),
        min_solidity=value("min_solidity"),
        max_eccentricity=value("max_eccentricity"),
        min_circularity=value("min_circularity"),
        max_aspect_ratio=value("max_aspect_ratio"),
    )


def _read_mask_checked(path, fallback):
    """``(mask, fingerprint)`` read from ``path``, with the file unchanged
    while it was read; ``(fallback, None)`` when there is no readable file
    (``None`` fingerprint: never taken as matching anything recorded)."""
    import numpy as np
    from cellquant.tasks import frames

    if path is None:
        return fallback, None
    arr = fallback
    for _ in range(3):
        before = frames.file_fp(path)
        if before is None:
            return fallback, None
        try:
            arr = np.load(path, allow_pickle=False)
        except Exception:  # noqa: BLE001 - unreadable: the session's copy, never reused later
            return fallback, None
        if frames.file_fp(path) == before:
            return arr, before
    return arr, None


def saved_cell_masks(session, cond_name: str, mask_dir: Path):
    """``(base_name, file)`` of the saved cell masks in ``mask_dir``, sorted.

    ``<base>_nuclear_masks.npy`` and ``<base>_video_masks.npy`` are another
    image set's nuclear mask and video ROIs, not image sets of their own,
    unless the condition really has an image set of that name."""
    image_sets = (session.conditions.get(cond_name) or {}).get("image_sets", {})
    for npy_file in sorted(mask_dir.glob("*_masks.npy")):
        if npy_file.name.endswith(("_nuclear_masks.npy", "_video_masks.npy")) \
                and npy_file.name[: -len("_masks.npy")] not in image_sets:
            continue
        yield npy_file.stem.replace("_masks", ""), npy_file


def _add_missing_masks(session) -> None:
    """Load the saved mask of every image set the session does not hold yet.

    The session holds masks only from a segmentation in this engine (or the
    first quantification after a restart loads them all). A mask committed
    by the editor after a restart is added alone, and the run would then
    have measured that image only. Images it already holds keep their order;
    the added ones follow, in the experiment's order."""
    import numpy as np

    if not callable(getattr(session, "get_mask_path", None)):
        return
    for cond_name, cond_data in session.conditions.items():
        for base_name in cond_data.get("image_sets", {}):
            if base_name in session.masks.get(cond_name, {}):
                continue
            path = session.directory / "masks" / cond_name / f"{base_name}_masks.npy"
            if path.is_file():
                session.masks.setdefault(cond_name, {})[base_name] = np.load(path, allow_pickle=False)


def run_quantification_task(
    task: TaskInfo,
    queue: TaskQueue,
    session,
    quant_params: dict,
    only: Optional[list] = None,
):
    """Run the full CTCF quantification pipeline.

    Pipeline stages:
    1. Optional preprocessing (dark subtraction + flat-field)
    2. QC filtering (border removal, morphology gates)
    3. Background estimation (7 methods + auto)
    4. Enhanced CTCF with error propagation, MCF, quality flags
    5. Outlier detection (MAD-based)

    Every image's rows (as appended before stage 5) are kept in
    ``results/per_image`` with the mask fingerprints and settings they were
    computed from (``tasks.frames``). ``only`` (an update after edits): the
    images listed, and every image whose kept rows do not match its current
    masks and these settings, are recomputed; the others are read back. The
    combined table is then built in the same order and stages 5 and 6 run
    over all of it, exactly as a full run does, so the table equals a full
    run's. An update that is cancelled writes nothing.
    """
    from cellquant.core.io.image_loader import load_image
    from cellquant.core.quantification.ctcf import (
        quantify_multiple_markers,
        results_to_dataframe,
    )
    from cellquant.core.quantification.background import estimate_background
    from cellquant.core.quantification.qc_filters import (
        QCFilterConfig,
        apply_qc_filters,
        compute_cell_morphology,
    )
    from cellquant.core.quantification.outliers import flag_outliers_in_dataframe
    from cellquant.core.preprocessing.correction import (
        PreprocessingConfig,
        correct_image,
    )
    import pandas as pd
    import numpy as np

    bg_method = quant_params.get("background_method", "auto")
    # Which pixels may be background: away from the cells kept after QC
    # ("kept_cells", the rule of requests that do not say) or away from every
    # segmented object, kept or removed ("all_objects", what the app sends).
    background_scope = quant_params.get("background_scope") or "kept_cells"
    if background_scope not in BACKGROUND_SCOPES:
        raise ValueError(f"Unknown background_scope {background_scope!r}; "
                         f"expected one of {', '.join(BACKGROUND_SCOPES)}")
    marker_suffixes = quant_params.get("marker_suffixes", [])
    marker_names = quant_params.get("marker_names", [])
    mitochondrial_markers = quant_params.get("mitochondrial_markers", [])
    # Markers also measured inside the nucleus / in the cytoplasm (omitted: none).
    nuclear_quant_markers = list(quant_params.get("nuclear_quant_markers") or [])
    cyto_quant_markers = list(quant_params.get("cyto_quant_markers") or [])
    region_markers = bool(nuclear_quant_markers or cyto_quant_markers)
    outlier_threshold = quant_params.get("outlier_threshold", 3.5)

    # ── QC filter config ──────────────────────────────────────────
    qc_raw = quant_params.get("qc_filters", {})
    qc_enabled = qc_raw.get("enabled", True) if isinstance(qc_raw, dict) else True
    qc_config = qc_config_from_request(qc_raw) if isinstance(qc_raw, dict) else QCFilterConfig()

    # ── Preprocessing config ──────────────────────────────────────
    pp_config = PreprocessingConfig(
        dark_master=getattr(session, "dark_master", None),
        flat_norm=getattr(session, "flat_norm", None),
    )
    has_preprocessing = (
        pp_config.dark_master is not None or pp_config.flat_norm is not None
    )

    # ── Negative control / manual BG ──────────────────────────────
    neg_control_path = quant_params.get("negative_control_path")
    manual_bg = quant_params.get("manual_background_value")
    negative_control = None
    if neg_control_path:
        try:
            negative_control = load_image(neg_control_path)
            if has_preprocessing:
                negative_control = correct_image(negative_control, pp_config)
        except Exception as e:
            print(f"[CellQuant] Warning: failed to load negative control: {e}")

    # Load masks from disk if not in memory (e.g., after server restart)
    if not session.masks or all(len(v) == 0 for v in session.masks.values()):
        loaded_count = 0
        for cond_name in session.conditions:
            mask_dir = session.directory / "masks" / cond_name
            if mask_dir.exists():
                session.masks.setdefault(cond_name, {})
                for base, npy_file in saved_cell_masks(session, cond_name, mask_dir):
                    session.masks[cond_name][base] = np.load(npy_file)
                    loaded_count += 1
        if loaded_count > 0:
            print(f"[CellQuant] Loaded {loaded_count} masks from disk")
    _add_missing_masks(session)

    from datetime import datetime, timezone
    from cellquant.tasks import frames, run_record
    from cellquant.editor import state as edit_state
    import dataclasses
    task_start = datetime.now(timezone.utc)
    has_paths = callable(getattr(session, "get_mask_path", None))
    # Everything the numbers depend on besides the masks: an image's kept rows
    # are reused only under the same settings and calibration frames.
    params_sha = frames.canonical_sha({
        "params": quant_params,
        "rules": MEASUREMENT_RULES,
        "dark": frames.array_sha(pp_config.dark_master),
        "flat": frames.array_sha(pp_config.flat_norm),
        "negative_control": frames.file_fp(neg_control_path) if neg_control_path else None,
    })
    store = frames.FrameStore(session.directory, frames.QUANT_SUBDIR) if has_paths else None
    old_manifest = store.read_manifest() if (store is not None and only is not None) else None
    only_set = {(str(c), str(b)) for c, b in only} if only is not None else set()
    new_images: dict = {}
    recomputed: list = []
    reused: list = []
    run_entry = {"kind": "quantification", "at": run_record.now(),
                 "settings": {k: quant_params.get(k) for k in (
                     "background_method", "marker_suffixes", "marker_names", "outlier_threshold",
                     "negative_control_path", "manual_background_value", "jc1")},
                 # the filters actually applied (None = QC switched off), what the request
                 # said, and what each filter removed per image
                 "qc_filters": dataclasses.asdict(qc_config) if qc_enabled else None,
                 "qc_request": dict(qc_raw) if isinstance(qc_raw, dict) else None,
                 "qc_removed": {},
                 "mitochondrial_markers": list(mitochondrial_markers),
                 "nuclei_for_mito_correction": None,
                 "background_scope": background_scope,
                 "nuclear_quant_markers": nuclear_quant_markers,
                 "cyto_quant_markers": cyto_quant_markers,
                 # every image processed: quantified, n_segmented, n_after_qc, n_measured
                 "images": {},
                 # every setting, so an update after edits can rerun exactly this
                 "params": dict(quant_params),
                 "params_sha": params_sha,
                 "measurement_rules": MEASUREMENT_RULES,
                 "partial": only is not None}

    # ── Nuclear engine for mito correction ───────────────────────────────
    # If any mitochondrial markers are flagged, run a second Cellpose pass
    # using the 'nuclei' model on the DAPI/nuclear channel per image set,
    # then subtract that nuclear signal from the whole-cell CTCF.
    nuclear_engine = None
    nuclear_suffix_global = (
        (session.channel_config or {}).get("nuclear_suffix")
        or next(
            (cond.get("nuclear_suffix") for cond in session.conditions.values() if cond.get("nuclear_suffix")),
            None,
        )
    )
    if region_markers and not nuclear_suffix_global:
        raise RuntimeError(NO_NUCLEAR_CHANNEL)
    # One source of nuclei per image for every measurement that needs them:
    # mitochondrial correction and the nucleus/cytoplasm measurements.
    nuclei_info = None
    if (mitochondrial_markers or region_markers) and nuclear_suffix_global:
        from cellquant.core.segmentation.cellpose_engine import CellposeEngine
        use_gpu = quant_params.get("use_gpu", True)
        # Reset CUDA context before loading a new Cellpose model — prevents CUBLAS
        # errors when a previous GPU op (e.g. nellie or main segmentation) left the
        # context in a dirty state.
        if use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception:
                pass
        from cellquant.core.segmentation.model_names import describe, model_actually_used
        nuclei_info = model_actually_used("nuclei")
        purpose = " and ".join(p for p, on in (("mito correction", bool(mitochondrial_markers)),
                                               ("nucleus/cytoplasm measurements", region_markers)) if on)
        print(
            f"[CellQuant] Finding nuclei for {purpose}: {nuclei_info['label']} on the nuclear "
            f"channel {nuclear_suffix_global} (gpu={use_gpu}; {describe(nuclei_info)})"
        )
        if mitochondrial_markers:
            run_entry["nuclei_for_mito_correction"] = {
                **nuclei_info, "applied_to": f"nuclear channel {nuclear_suffix_global}"}
        nuclear_engine = CellposeEngine(model_type="nuclei", use_gpu=use_gpu)
    elif mitochondrial_markers:
        print("[CellQuant] Warning: mitochondrial markers flagged but no nuclear channel configured — skipping nuclear subtraction")

    # Nuclear masks edited in the editor replace the nuclei pass for their
    # images only; every other image keeps the automatic nuclei.
    edited_nuclear: set = set()
    if nuclear_engine is not None and has_paths:
        try:
            edited_nuclear = set(edit_state.edited_items(session, {"nuclear"}))
        except edit_state.StateUnreadable as exc:
            raise RuntimeError(
                "CellQuant cannot tell which nuclear masks were edited in the editor (its state file "
                "cannot be read), so the measurements that need nuclei were not run. Try again in a moment."
            ) from exc

    total = sum(len(masks) for masks in session.masks.values())
    task.total = total
    processed = 0
    all_dfs = []
    total_rejected = 0

    for cond_name, cond_masks in session.masks.items():
        if task.status == "cancelled":
            break

        cond_data = session.conditions.get(cond_name, {})
        image_sets = cond_data.get("image_sets", {})

        for base_name, masks in list(cond_masks.items()):
            if task.status == "cancelled":
                break

            key = (cond_name, base_name)
            mask_path = session.get_mask_path(cond_name, base_name) if has_paths else None
            nuclear_file = (session.get_nuclear_mask_path(cond_name, base_name)
                            if nuclear_engine is not None and key in edited_nuclear else None)
            if only is not None and key not in only_set:
                kept = _reusable_frame(store, old_manifest, key, mask_path, nuclear_file, params_sha)
                if kept is not None:
                    df, entry = kept
                    new_images.setdefault(cond_name, {})[base_name] = entry
                    if df is not None:
                        all_dfs.append(df)
                    reused.append(key)
                    processed += 1
                    continue

            queue.update_progress(
                task,
                current=processed,
                stage="quantifying",
                condition=cond_name,
                image_set=base_name,
                message=f"Quantifying {cond_name}/{base_name}",
            )
            masks, mask_fp = _read_mask_checked(mask_path, masks)
            cond_masks[base_name] = masks
            nuclear_fp = None

            def keep_rows(df, cond_name=cond_name, base_name=base_name):
                """This image's rows, kept for later updates (best effort)."""
                recomputed.append((cond_name, base_name))
                if store is None:
                    return
                entry = {"mask_fp": mask_fp, "nuclear_fp": nuclear_fp, "params_sha": params_sha,
                         "rows": 0, "file": None, "file_sha256": None}
                if df is not None and len(df) > 0:
                    entry["rows"] = int(len(df))
                    try:
                        name = store.frame_name([cond_name, base_name, mask_fp, nuclear_fp, params_sha])
                        entry.update(file=name, file_sha256=store.write_frame(name, df))
                    except Exception as exc:  # noqa: BLE001 - not kept: an update recomputes it
                        print(f"[CellQuant] Warning: could not keep the rows of {cond_name}/{base_name}: {exc}")
                new_images.setdefault(cond_name, {})[base_name] = entry

            # ── Stage 1: Compute morphology + QC filter ───────────
            morphology = compute_cell_morphology(masks)
            if qc_enabled:
                filtered_masks, morphology, rej_counts = apply_qc_filters(
                    masks, qc_config, morphology
                )
                total_rejected += rej_counts.get("total_rejected", 0)
                run_entry["qc_removed"][f"{cond_name}/{base_name}"] = dict(rej_counts)
                # Detailed per-filter breakdown
                breakdown = []
                for key in ("border", "area_small", "area_large", "solidity",
                            "eccentricity", "circularity", "aspect_ratio"):
                    count = rej_counts.get(key, 0)
                    if count > 0:
                        breakdown.append(f"{key}={count}")
                detail = f" ({', '.join(breakdown)})" if breakdown else ""
                print(
                    f"[CellQuant] QC {cond_name}/{base_name}: "
                    f"kept {rej_counts.get('total_kept', 0)}, "
                    f"rejected {rej_counts.get('total_rejected', 0)}{detail}"
                )
                if "area_iqr_skipped_cells" in rej_counts:
                    print(
                        f"[CellQuant] Area filter skipped for {cond_name}/{base_name}: "
                        f"{rej_counts['area_iqr_skipped_cells']} cells left after the other filters "
                        f"(needs at least 4)"
                    )
                # Send structured QC data to frontend
                task.progress_data = {
                    "qc": {
                        "condition": cond_name,
                        "image_set": base_name,
                        "total": rej_counts.get("total_kept", 0) + rej_counts.get("total_rejected", 0),
                        "kept": rej_counts.get("total_kept", 0),
                        "rejected": rej_counts.get("total_rejected", 0),
                        "border": rej_counts.get("border", 0),
                        "area_small": rej_counts.get("area_small", 0),
                        "area_large": rej_counts.get("area_large", 0),
                        "solidity": rej_counts.get("solidity", 0),
                        "eccentricity": rej_counts.get("eccentricity", 0),
                        "circularity": rej_counts.get("circularity", 0),
                        "aspect_ratio": rej_counts.get("aspect_ratio", 0),
                    }
                }
            else:
                filtered_masks = masks
            # Every processed image is recorded, so "no cell passed QC" (n_measured 0)
            # can be told apart from "never quantified". n_measured is filled in at the end.
            image_record = {
                "quantified": True,
                "n_segmented": int(len(morphology.labels)),
                "n_after_qc": int(rej_counts.get("total_kept", 0)) if qc_enabled else int(len(morphology.labels)),
                "n_measured": 0,
            }
            run_entry["images"][f"{cond_name}/{base_name}"] = image_record

            if not np.any(filtered_masks > 0):
                print(
                    f"[CellQuant] Skipping quantification for {cond_name}/{base_name}: "
                    "no cells remain in the mask"
                )
                task.progress_data = {
                    "quant_warning": {
                        "condition": cond_name,
                        "image_set": base_name,
                        "reason": "no_cells_after_filtering",
                    }
                }
                keep_rows(None)
                processed += 1
                continue

            # ── Stage 2: Load marker images + preprocess ──────────
            channels = image_sets.get(base_name, {})
            marker_images = {}
            for suffix, name in zip(marker_suffixes, marker_names):
                path = resolve_channel_path(channels, suffix)
                if path:
                    img = load_image(path)
                    if has_preprocessing:
                        img = correct_image(img, pp_config)
                    marker_images[name] = img

            if not marker_images:
                image_record["quantified"] = False  # no marker image found: nothing measured
                keep_rows(None)
                processed += 1
                continue

            # ── Stage 3: Background estimation ────────────────────
            backgrounds = {}
            per_cell_bgs = {}
            bg_stds = {}
            actual_bg_method = ""

            for name, img in marker_images.items():
                bg_result = estimate_background(
                    img,
                    filtered_masks,
                    method=bg_method,
                    negative_control=negative_control,
                    manual_bg=manual_bg,
                    # the segmentation as loaded, before edge removal and QC
                    exclude=masks if background_scope == "all_objects" else None,
                )
                backgrounds[name] = bg_result.global_value
                bg_stds[name] = bg_result.background_std
                if bg_result.per_cell_values is not None:
                    per_cell_bgs[name] = bg_result.per_cell_values
                actual_bg_method = bg_result.method_used
                has_per_cell = bg_result.per_cell_values is not None
                # Diagnostic: compare bg to cell signal
                cell_median = float(np.median(img[filtered_masks > 0].astype(np.float64)))
                bg_vs_cell = ""
                if bg_result.global_value > cell_median:
                    bg_vs_cell = f" | WARNING: bg ({bg_result.global_value:.0f}) > cell median ({cell_median:.0f})"
                else:
                    bg_vs_cell = f" | cell median={cell_median:.0f}"
                print(
                    f"[CellQuant] BG {cond_name}/{base_name} [{name}]: "
                    f"method={bg_result.method_used}, "
                    f"value={bg_result.global_value:.1f}, "
                    f"std={bg_result.background_std:.1f}, "
                    f"per_cell={'yes' if has_per_cell else 'no'}"
                    f"{' | ' + bg_result.method_reason if bg_result.method_reason else ''}"
                    f"{bg_vs_cell}"
                )

            # ── Stage 3b: Nuclear segmentation for mito correction ───────
            nuclear_masks_for_quant = None
            if nuclear_engine is not None:
                image_record["nuclei_source"] = {"source": "none"}  # until found below
            if nuclear_file is not None:
                nuclear_masks_for_quant, nuclear_fp = _read_mask_checked(nuclear_file, None)
                if nuclear_masks_for_quant is None:
                    raise RuntimeError(
                        f"The nuclear mask of {cond_name}/{base_name} was edited in the editor "
                        f"but cannot be read: {nuclear_file}"
                    )
                print(
                    f"[CellQuant] Nuclei {cond_name}/{base_name}: the nuclear mask edited in the editor "
                    f"({len(np.unique(nuclear_masks_for_quant)) - 1} nuclei)"
                )
                image_record["nuclei_source"] = {"source": "edited_mask"}
            elif nuclear_engine is not None:
                nuc_path = channels.get(nuclear_suffix_global) or channels.get(nuclear_suffix_global.upper())
                if nuc_path:
                    from cellquant.core.io.image_loader import normalize_image
                    nuc_img = load_image(nuc_path)
                    if has_preprocessing:
                        nuc_img = correct_image(nuc_img, pp_config)
                    nuc_result = nuclear_engine.segment_single(
                        normalize_image(nuc_img),
                        diameter=0,  # auto-detect nuclear diameter
                    )
                    nuclear_masks_for_quant = nuc_result.masks
                    image_record["nuclei_source"] = {
                        "source": "automatic", "used": nuclei_info["used"], "label": nuclei_info["label"],
                        "channel": nuclear_suffix_global}
                    print(
                        f"[CellQuant] Nuclear seg {cond_name}/{base_name}: "
                        f"{nuc_result.n_cells} nuclei detected"
                    )
                    if not np.any(nuclear_masks_for_quant > 0):
                        print(
                            f"[CellQuant] Warning: 0 nuclei found in {cond_name}/{base_name} — "
                            f"its cells are NOT corrected (mito_corrected = False)"
                            f"{' and have no nucleus/cytoplasm values (has_nucleus = False)' if region_markers else ''}"
                        )
                else:
                    print(
                        f"[CellQuant] Warning: nuclear channel '{nuclear_suffix_global}' not found "
                        f"in {cond_name}/{base_name} — its cells are NOT corrected (mito_corrected = False)"
                        f"{' and have no nucleus/cytoplasm values (has_nucleus = False)' if region_markers else ''}"
                    )
                    image_record["nuclei_source"] = {
                        "source": "none", "reason": f"nuclear channel {nuclear_suffix_global} image not found"}

            # ── Stage 4: Enhanced CTCF ────────────────────────────
            results = quantify_multiple_markers(
                marker_images=marker_images,
                masks=filtered_masks,
                backgrounds=backgrounds,
                per_cell_backgrounds_map=per_cell_bgs if per_cell_bgs else None,
                background_stds=bg_stds,
                mitochondrial_markers=mitochondrial_markers,
                nuclear_quant_markers=nuclear_quant_markers,
                cyto_quant_markers=cyto_quant_markers,
                nuclear_masks=nuclear_masks_for_quant,
            )

            df = results_to_dataframe(
                results=results,
                condition=cond_name,
                image_set=base_name,
                morphology=morphology,
            )
            if len(df) > 0:
                df["background_method"] = actual_bg_method
                all_dfs.append(df)
            keep_rows(df)

            processed += 1

    if nuclear_engine is not None:
        nuclear_engine.clear_gpu_memory()
    run_entry["cancelled"] = task.status == "cancelled"
    if only is not None:
        run_entry["reused"] = [f"{c}/{b}" for c, b in reused]
    if run_entry["cancelled"]:
        # A cancelled run (full or update) changes nothing: no table, no kept
        # rows, no marks. The results of the last finished run stay, with the
        # manifest that describes them.
        run_entry["images"] = {}
        run_record.append_run(session.directory, run_entry)
        return {"total_cells": 0, "conditions": 0, "qc_rejected": 0, "outliers_flagged": 0,
                "cancelled": True}

    result = {"total_cells": 0, "conditions": 0, "qc_rejected": 0, "outliers_flagged": 0}
    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)

        # ── Stage 5: JC-1 ratio ───────────────────────────────────
        # Before the outlier flags: the cells JC-1 removes leave the whole table, so they
        # must not move the per-condition median/MAD the flags are judged on.
        jc1_raw = quant_params.get("jc1")
        jc1_removed = None
        if jc1_raw:
            from cellquant.core.quantification.jc1 import JC1Config, add_jc1_ratio_column
            jc1_cfg = JC1Config(**jc1_raw)
            n_before_jc1 = len(combined)
            combined = add_jc1_ratio_column(combined, jc1_cfg)
            jc1_removed = n_before_jc1 - len(combined)
            if len(combined) == 0:
                all_dfs = []  # every cell left out for the ratio: no rows, as below

        # ── Stage 6: Outlier detection ────────────────────────────
        if all_dfs:
            combined = flag_outliers_in_dataframe(combined, threshold=outlier_threshold)

    if all_dfs:
        # rows each image has in the final table (after any JC-1 removal)
        # (an update lists only the images it recomputed)
        for (cond, base), n in combined.groupby(["Condition", "ImageSet"]).size().items():
            if f"{cond}/{base}" in run_entry["images"]:
                run_entry["images"][f"{cond}/{base}"]["n_measured"] = int(n)
        run_record.append_run(session.directory, run_entry)

        session.results_df = combined
        session.save_results()
        n_outliers = 0
        outlier_cols = [c for c in combined.columns if c.startswith("is_outlier_")]
        if outlier_cols:
            n_outliers = int(combined[outlier_cols].any(axis=1).sum())
        result = {
            "total_cells": len(combined),
            "conditions": len(session.masks),
            "qc_rejected": total_rejected,
            "outliers_flagged": n_outliers,
        }
        if jc1_removed is not None:
            result["jc1_removed"] = jc1_removed  # cells left out of the table for the ratio
    else:
        run_entry["no_rows"] = True
        run_record.append_run(session.directory, run_entry)

    _settle_kept_rows(session, store, new_images, params_sha, run_entry, task_start,
                      None if only is None else recomputed)
    if not all_dfs:
        _refuse_no_rows(session, processed, total_rejected)
    return result


def _refuse_no_rows(session, processed: int, rejected: int) -> None:
    """A run that measured no cell at all fails loudly, and the previous
    results table (which no longer matches these masks and settings) is set
    aside, renamed, never deleted, so no page shows it as this run's."""
    from datetime import datetime

    session.results_df = None
    set_aside = []
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    paths = [session.get_results_path(), session.directory / "results" / "cellquant_results.csv"] \
        if callable(getattr(session, "get_results_path", None)) else []
    for path in paths:
        if path.is_file():
            target = path.with_name(f"{path.name}.superseded-{stamp}")
            os.replace(path, target)
            set_aside.append(target.name)
    where = (f" The previous results table no longer matches; it was renamed "
             f"{' and '.join(set_aside)} in the results folder.") if set_aside else ""
    raise NoCellsMeasured(
        f"No cell was measured in any of the {processed} image(s) "
        f"({rejected} cell(s) were removed by QC). No results table was written.{where}")


class NoCellsMeasured(RuntimeError):
    """A quantification run measured no cell at all."""


def _reusable_frame(store, manifest, key, mask_path, nuclear_file, params_sha):
    """``(rows or None, manifest entry)`` when this image's kept rows were
    computed from exactly its current masks and these settings, else None."""
    from cellquant.tasks import frames

    if store is None:
        return None
    entry = frames.entry_of(manifest, *key)
    if entry is None or entry.get("params_sha") != params_sha:
        return None
    mask_fp = frames.file_fp(mask_path)
    if mask_fp is None or entry.get("mask_fp") != mask_fp:
        return None
    if entry.get("nuclear_fp") != (frames.file_fp(nuclear_file) if nuclear_file is not None else None):
        return None
    if nuclear_file is not None and entry.get("nuclear_fp") is None:
        return None
    rows = entry.get("rows")
    if rows == 0 and entry.get("file") is None:
        return None, dict(entry)
    df = store.read_frame(entry.get("file"), entry.get("file_sha256"), rows)
    return (df, dict(entry)) if df is not None else None


def _settle_kept_rows(session, store, new_images, params_sha, run_entry, task_start, updated) -> None:
    """After a run: record the kept rows (a cancelled full run leaves none
    usable), and mark the results of the images it computed up to date.
    ``updated`` is None for a full run (every edit saved before it started
    is now measured), else the images an update recomputed."""
    from cellquant.editor import state as edit_state
    from cellquant.tasks import run_record

    if store is None:
        return
    try:
        if run_entry.get("cancelled"):
            store.remove_manifest()
        else:
            store.write_manifest({"version": 1, "params_sha": params_sha, "at": run_record.now(),
                                  "images": new_images})
            store.prune({e["file"] for imgs in new_images.values() for e in imgs.values() if e.get("file")})
    except Exception as exc:  # noqa: BLE001 - an update then recomputes everything
        print(f"[CellQuant] Warning: could not record the per-image results: {exc}")
        store.remove_manifest()
    if run_entry.get("cancelled"):
        return
    try:
        edit_state.clear_stale(session, {"cell", "nuclear"}, updated, before=task_start)
    except Exception as exc:  # noqa: BLE001 - the marks stay: shown as out of date, never wrongly fresh
        print(f"[CellQuant] Warning: could not mark the updated results as up to date: {exc}")


def run_nellie_task(
    task: TaskInfo,
    queue: TaskQueue,
    session,
    nellie_params: dict,
):
    """Run nellie organelle analysis pipeline in a background thread.

    For each condition + image-set that has a cell mask, we:
      1. Locate the organelle channel TIFF.
      2. Run nellie.run() via the wrapper.
      3. Collect per-cell organelle features.
      4. Merge results into the session's existing results_df
         (or create a standalone DataFrame if CTCF hasn't been run yet).
    """
    from cellquant.core.quantification.nellie_wrapper import (
        NellieParams,
        run_nellie_on_image,
    )
    from cellquant.core.io.image_loader import load_image
    import numpy as np
    import pandas as pd

    params_raw = nellie_params.get("nellie_params", {})
    params = NellieParams(
        channel_index=params_raw.get("channel_index", 0),
        remove_edges=params_raw.get("remove_edges", False),
        otsu_thresh_intensity=params_raw.get("otsu_thresh_intensity", False),
        threshold=params_raw.get("threshold"),
        device=params_raw.get("device", "auto"),
        low_memory=params_raw.get("low_memory", False),
        pixel_size_xy=params_raw.get("pixel_size_xy"),
        pixel_size_z=params_raw.get("pixel_size_z"),
        time_interval=params_raw.get("time_interval"),
        include_levels=params_raw.get("include_levels", ["organelle", "branch"]),
    )
    channel_suffix = params_raw.get("channel_suffix", "")

    # Ensure masks are loaded from disk if needed
    if not session.masks or all(len(v) == 0 for v in session.masks.values()):
        loaded_count = 0
        for cond_name in session.conditions:
            mask_dir = session.directory / "masks" / cond_name
            if mask_dir.exists():
                session.masks.setdefault(cond_name, {})
                for base, npy_file in saved_cell_masks(session, cond_name, mask_dir):
                    session.masks[cond_name][base] = np.load(npy_file)
                    loaded_count += 1
        if loaded_count > 0:
            print(f"[Nellie] Loaded {loaded_count} masks from disk")

    total = sum(len(masks) for masks in session.masks.values())
    task.total = total
    processed = 0
    all_dfs: list[pd.DataFrame] = []

    for cond_name, cond_masks in session.masks.items():
        if task.status == "cancelled":
            break

        cond_data = session.conditions.get(cond_name, {})
        image_sets = cond_data.get("image_sets", {})

        for base_name, masks in cond_masks.items():
            if task.status == "cancelled":
                break

            queue.update_progress(
                task,
                current=processed,
                stage="nellie",
                condition=cond_name,
                image_set=base_name,
                message=f"Nellie: {cond_name}/{base_name}",
            )

            channels = image_sets.get(base_name, {})

            # Locate the organelle channel file
            image_path = None
            if channel_suffix:
                image_path = (
                    channels.get(channel_suffix)
                    or channels.get(channel_suffix.upper())
                    or channels.get(channel_suffix.lower())
                )
            # Fallback: pick the first available channel
            if not image_path and channels:
                image_path = next(iter(channels.values()))

            if not image_path:
                print(f"[Nellie] Skipping {cond_name}/{base_name}: no channel file found")
                processed += 1
                continue

            # Output directory: per-image-set subfolder so nellie doesn't clobber files
            nellie_output_dir = (
                session.directory / "nellie_output" / cond_name / base_name
            )

            try:
                df = run_nellie_on_image(
                    image_path=image_path,
                    cell_masks=masks,
                    output_dir=nellie_output_dir,
                    condition=cond_name,
                    image_set=base_name,
                    params=params,
                )
                n_cells = len(df)
                print(
                    f"[Nellie] {cond_name}/{base_name}: {n_cells} cells, "
                    f"{int(df['nellie_n_organelles'].sum()) if 'nellie_n_organelles' in df.columns else '?'} organelles"
                )
                if n_cells > 0:
                    all_dfs.append(df)
            except Exception as exc:
                print(f"[Nellie] Error on {cond_name}/{base_name}: {exc}")

            processed += 1

    if not all_dfs:
        return {"total_cells": 0, "conditions": 0}

    nellie_combined = pd.concat(all_dfs, ignore_index=True)

    # Merge into existing results_df if it exists; otherwise store standalone
    if session.results_df is not None and len(session.results_df) > 0:
        existing = session.results_df
        merge_keys = ["Condition", "ImageSet", "CellID"]
        # Only merge on keys that exist in both
        shared_keys = [k for k in merge_keys if k in existing.columns and k in nellie_combined.columns]
        if shared_keys:
            # Drop any nellie columns already in existing to avoid duplicates
            nellie_new_cols = [c for c in nellie_combined.columns if c not in shared_keys and c not in existing.columns]
            if nellie_new_cols:
                merged = existing.merge(
                    nellie_combined[shared_keys + nellie_new_cols],
                    on=shared_keys,
                    how="left",
                )
                session.results_df = merged
                print(f"[Nellie] Merged {len(nellie_new_cols)} new columns into existing results")
            else:
                print("[Nellie] All nellie columns already present — skipping merge")
        session.save_results()
    else:
        # No prior quantification — try to load from disk first
        session.load_results()
        if session.results_df is not None and len(session.results_df) > 0:
            # Results were on disk (e.g. after server restart) — merge into them
            existing = session.results_df
            merge_keys = ["Condition", "ImageSet", "CellID"]
            shared_keys = [k for k in merge_keys if k in existing.columns and k in nellie_combined.columns]
            if shared_keys:
                nellie_new_cols = [c for c in nellie_combined.columns if c not in shared_keys and c not in existing.columns]
                if nellie_new_cols:
                    session.results_df = existing.merge(
                        nellie_combined[shared_keys + nellie_new_cols],
                        on=shared_keys,
                        how="left",
                    )
                    print(f"[Nellie] Merged {len(nellie_new_cols)} columns into disk-loaded results")
            session.save_results()
        else:
            # Truly standalone — make nellie results the primary results_df
            session.results_df = nellie_combined
            session.save_results()
            print(f"[Nellie] No prior quantification — nellie results set as primary results")

    return {
        "total_cells": len(nellie_combined),
        "conditions": nellie_combined["Condition"].nunique(),
    }


def _save_nellie_results(session, df: "pd.DataFrame") -> None:
    """Persist standalone nellie results to disk."""
    import pandas as pd
    out_dir = session.directory / "nellie_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "nellie_results.csv", index=False)
    try:
        df.to_parquet(out_dir / "nellie_results.parquet", index=False)
    except Exception:
        pass


def run_tracking_task(
    task: TaskInfo,
    queue: TaskQueue,
    session,
    tracking_params: dict,
):
    """Run Trackastra cell tracking in background thread."""
    try:
        from trackastra.model import Trackastra
        from trackastra.tracking import graph_to_ctc
    except ImportError:
        raise ImportError("trackastra required. Install with: pip install trackastra")

    import numpy as np
    from cellquant.core.io.image_loader import load_image

    model_name = tracking_params.get("model", "general_2d")
    mode = tracking_params.get("mode", "greedy")
    condition = tracking_params.get("condition")
    device = tracking_params.get("device", "automatic")

    queue.update_progress(task, stage="loading_model", message="Loading Trackastra model...")

    model = Trackastra.from_pretrained(model_name, device=device)

    # Get timelapse images and masks for this condition
    cond_data = session.conditions.get(condition, {})
    cond_masks = session.masks.get(condition, {})

    # Sort by base_name to get temporal order
    sorted_names = sorted(cond_masks.keys())
    task.total = len(sorted_names)

    queue.update_progress(
        task,
        stage="preparing",
        message=f"Preparing {len(sorted_names)} frames for tracking",
    )

    # Stack masks and images into timelapse arrays
    masks_list = [cond_masks[name] for name in sorted_names]
    masks_stack = np.stack(masks_list, axis=0)

    image_sets = cond_data.get("image_sets", {})
    nuclear_suffix = cond_data.get("nuclear_suffix", "C0")
    imgs_list = []
    for name in sorted_names:
        channels = image_sets.get(name, {})
        path = resolve_channel_path(channels, nuclear_suffix)
        if path:
            imgs_list.append(load_image(path))
        else:
            imgs_list.append(np.zeros_like(masks_list[0], dtype=np.uint16))
    imgs_stack = np.stack(imgs_list, axis=0)

    queue.update_progress(task, stage="tracking", message="Running Trackastra tracking...")

    track_graph, masks_tracked = model.track(imgs_stack, masks_stack, mode=mode)

    # Store tracked results
    if condition not in session.tracked_masks:
        session.tracked_masks[condition] = {}
    for i, name in enumerate(sorted_names):
        session.tracked_masks[condition][name] = masks_tracked[i]

    # Export CTC format
    export_dir = session.get_export_dir() / f"tracks_{condition}"
    export_dir.mkdir(parents=True, exist_ok=True)
    ctc_tracks, ctc_masks = graph_to_ctc(
        track_graph, masks_tracked, outdir=str(export_dir)
    )

    n_tracks = len(set(masks_tracked[masks_tracked > 0].flatten()))
    return {"n_tracks": n_tracks, "n_frames": len(sorted_names)}


def _estimate_frame_backgrounds(stack, masks):
    """Per-frame background level outside the cell masks.

    Spec 4.4 requires background-subtracted traces. A constant offset B in
    F0 compresses dF/F0 by F_true0/(F_true0+B), so leaving it in
    systematically understates every response.
    """
    import numpy as np

    stack = np.asarray(stack, dtype=np.float64)
    masks = np.asarray(masks)
    out = np.zeros(stack.shape[0], dtype=np.float64)
    for t in range(stack.shape[0]):
        frame_mask = masks[t] if masks.ndim == 3 else masks
        bg_pixels = stack[t][frame_mask == 0]
        if bg_pixels.size == 0:
            out[t] = 0.0
        else:
            out[t] = float(np.median(bg_pixels))
    return out


def build_projection(stack, mode: str = "max", percentile: float = 99.0):
    """Collapse a (T, Y, X) recording to one 2-D image for segmentation.

    The choice matters more than it looks. A MEAN projection was the original
    default for SNR, but it works against the goal: a cell bright for 10 of
    120 frames contributes 8% of its peak to the average, so exactly the
    responding cells you care about are the ones it dilutes.

    Measured on the Vasu IX83 dose series (13 recordings), foreground/
    background contrast: mean 3.56, max 4.19, std 5.84 (medians). Max found
    every cell mean found, plus one it missed.

      max        - any cell that ever lit up. Good default.
      percentile - max without the hot pixels and cosmic rays.
      std        - pixels that CHANGED over time; the strongest discriminator,
                   but a bright constant cell has std ~ 0 and disappears, which
                   biases a dose series toward responders.
      mean       - stable morphology, lowest noise, dilutes transients.
    """
    import numpy as np

    stack = np.asarray(stack)
    mode = (mode or "max").lower()
    if mode == "mean":
        return stack.mean(axis=0)
    if mode == "std":
        return stack.std(axis=0)
    if mode == "percentile":
        return np.percentile(stack, percentile, axis=0)
    if mode == "max":
        return stack.max(axis=0)
    raise ValueError(
        f"Unknown projection mode {mode!r}: "
        "expected one of max, percentile, std, mean"
    )


def _persist_video_artifacts(session, condition, base_name, masks, projection, write_masks=True):
    """Keep the ROIs and the image they came from.

    The video task used to segment, build traces, then discard the masks, so
    there was no way to check which ROIs produced the numbers. Best-effort:
    a failure to persist must never fail an analysis that already succeeded.

    The ROI file is written through ``editor.mask_writer`` (the editor's
    commit lock; never over ROIs edited in the editor). Returns the written
    ROI file's fingerprint, ``False`` when edited ROIs were kept instead, or
    None (not written: ``write_masks`` is off, or the write failed).
    """
    import numpy as np
    from cellquant.editor import mask_writer

    written = None
    try:
        if write_masks:
            written = mask_writer.write_generated(session, "video", condition, base_name, masks)
            if written is None:
                written = False
        if written is not False:
            session.video_masks.setdefault(condition, {})[base_name] = masks
        session.video_projections.setdefault(condition, {})[base_name] = projection
        np.save(session.get_video_projection_path(condition, base_name),
                np.asarray(projection, dtype=np.float32))
    except Exception as exc:
        print(f"[CellQuant] Warning: could not persist video artifacts "
              f"for {condition}/{base_name}: {exc}")
    return written


def _reusable_video(store, manifest, key, mask_path, params_sha):
    """``(traces, summary, manifest entry)`` when this video's kept rows were
    computed from exactly its current ROI file and these settings, else None."""
    import pandas as pd
    from cellquant.tasks import frames

    if store is None:
        return None
    entry = frames.entry_of(manifest, *key)
    if entry is None or entry.get("params_sha") != params_sha:
        return None
    mask_fp = frames.file_fp(mask_path)
    if mask_fp is None or entry.get("mask_fp") != mask_fp:
        return None
    out = []
    for rows_key, file_key, sha_key in (("rows", "file", "file_sha256"),
                                        ("summary_rows", "summary_file", "summary_sha256")):
        rows = entry.get(rows_key)
        if rows == 0 and entry.get(file_key) is None:
            out.append(pd.DataFrame([]))  # what an empty video's table is built as
            continue
        df = store.read_frame(entry.get(file_key), entry.get(sha_key), rows)
        if df is None:
            return None
        out.append(df)
    return out[0], out[1], dict(entry)


def _response_columns(r) -> dict:
    """Stimulus-locked response metrics as summary-table columns.

    Times here count from the stimulus. The older time_to_peak_s column
    counts from frame 0, hence the explicit _from_stim names.
    """
    nan = float("nan")

    def v(x):
        return nan if x is None else x

    if r is None:
        return {"is_responder": False}
    return {
        "stimulus_frame": v(r.stimulus_frame),
        "response_threshold_dF_F0": r.threshold,
        "is_responder": bool(r.is_responder),
        "onset_frame": v(r.onset_frame),
        "latency_frames": v(r.latency_frames),
        "latency_s": v(r.latency_s),
        "amplitude_dF_F0": r.amplitude,
        "time_to_peak_from_stim_frames": v(r.time_to_peak_frames),
        "time_to_peak_from_stim_s": v(r.time_to_peak_s),
        "fwhm_frames": v(r.fwhm_frames),
        "fwhm_s": v(r.fwhm_s),
        "duration_truncated": bool(r.duration_truncated),
        "time_above_threshold_frames": v(r.time_above_frames),
        "time_above_threshold_s": v(r.time_above_s),
        "n_oscillations": int(r.n_oscillations),
        "oscillation_freq_per_min": v(r.oscillation_freq_per_min),
        "mean_interpeak_frames": v(r.mean_interpeak_frames),
        "mean_interpeak_s": v(r.mean_interpeak_s),
    }


def _build_trace_tables(stack, masks, condition, image_set, config,
                        subtract_background=True):
    """Build the long traces table and the per-cell summary table."""
    import numpy as np
    import pandas as pd

    from cellquant.core.quantification.temporal import (
        compute_baseline,
        compute_dff,
        extract_traces,
        summarize_trace,
    )

    traces = extract_traces(stack, masks)
    backgrounds = (_estimate_frame_backgrounds(stack, masks)
                   if subtract_background else np.zeros(np.shape(stack)[0]))
    trace_rows = []
    summary_rows = []

    tracked = np.asarray(masks).ndim == 3
    for cell_id, trace in sorted(traces.items()):
        corrected = np.asarray(trace, dtype=np.float64) - backgrounds
        f0 = compute_baseline(corrected, config)
        dff = compute_dff(corrected, f0)
        summary = summarize_trace(corrected, config, cell_id=cell_id)

        for frame, (raw, corr, d) in enumerate(zip(trace, corrected, dff)):
            trace_rows.append({
                "Condition": condition,
                "ImageSet": image_set,
                "CellID": int(cell_id),
                "TrackID": int(cell_id) if tracked else None,
                "Frame": int(frame),
                "Time_s": frame * config.interval_s if config.interval_s else None,
                "F_raw": float(raw),
                "F_bg_corrected": float(corr),
                "dF_F0": float(d),
            })

        summary_rows.append({
            "Condition": condition,
            "ImageSet": image_set,
            "CellID": int(cell_id),
            "TrackID": int(cell_id) if tracked else None,
            "baseline_f0": summary.baseline_f0,
            "baseline_is_fallback": summary.baseline_is_fallback,
            "peak_dF_F0": summary.peak_dff,
            "peak_frame": summary.peak_frame,
            "time_to_peak_s": summary.time_to_peak_s,
            "auc": summary.auc,
            "rise_time_10_90": summary.rise_time_10_90,
            "decay_tau_frames": summary.decay_tau_frames,
            "decay_tau_s": summary.decay_tau_s,
            "snr": summary.snr,
            "n_events": summary.n_events,
            "event_freq_hz": summary.event_freq_hz,
            **_response_columns(summary.response),
        })

    return pd.DataFrame(trace_rows), pd.DataFrame(summary_rows)


def run_video_task(task, queue, session, video_params: dict, only: Optional[list] = None,
                   use_saved_masks: bool = False) -> dict:
    """Analyse time-lapse videos: traces, response metrics, dose-response.

    Each video's traces and summary rows are kept in
    ``results/video_per_video`` with the ROI file's fingerprint and the
    settings (``tasks.frames``). ``use_saved_masks``: the ROIs are the saved
    ones (``get_video_mask_path``), nothing is segmented; the projection is
    still computed. ``only`` (an update after ROI edits): those videos, and
    any whose kept rows do not match their ROIs and these settings, are
    recomputed; the others are read back, and the tables are concatenated in
    the same order as a full run. ROIs edited in the editor are never
    replaced: a run that would segment such a video uses its edited ROIs.
    """
    import numpy as np
    import pandas as pd
    from datetime import datetime, timezone

    from cellquant.core.io.image_loader import load_timelapse, normalize_image
    from cellquant.core.quantification.temporal import TemporalConfig
    from cellquant.editor import mask_writer, stale as edit_guard, state as edit_state
    from cellquant.tasks import frames, run_record

    task_start = datetime.now(timezone.utc)
    has_paths = callable(getattr(session, "get_video_mask_path", None))
    params_sha = frames.canonical_sha(video_params)
    store = frames.FrameStore(session.directory, frames.VIDEO_SUBDIR) if has_paths else None
    old_manifest = store.read_manifest() if (store is not None and only is not None) else None
    only_set = {(str(c), str(b)) for c, b in only} if only is not None else set()
    new_videos: dict = {}
    recomputed: list = []
    reused: list = []

    config = TemporalConfig(
        baseline_mode=video_params.get("baseline_mode", "fraction"),
        baseline_fraction=video_params.get("baseline_fraction", 0.10),
        stim_frame=video_params.get("stim_frame"),
        interval_s=video_params.get("interval_s"),
        detrend=video_params.get("detrend", False),
        event_threshold_sigma=video_params.get("event_threshold_sigma", 3.0),
        event_refractory_frames=video_params.get("event_refractory_frames", 5),
    )
    mode = video_params.get("mode", "static_roi")
    only_condition = video_params.get("condition")
    session.video_params = dict(video_params)

    targets = []
    for cond_name, cond in session.conditions.items():
        if only_condition and cond_name != only_condition:
            continue
        for base_name, channels in cond.get("image_sets", {}).items():
            path = next(iter(channels.values()))
            targets.append((cond_name, base_name, path))

    queue.update_progress(task, current=0, total=len(targets) or 1,
                          stage="video", message="Starting video analysis")

    all_traces, all_summaries = [], []
    engine = None

    for idx, (cond_name, base_name, path) in enumerate(targets):
        if task.status == "cancelled":
            break

        key = (cond_name, base_name)
        mask_path = session.get_video_mask_path(cond_name, base_name) if has_paths else None
        if only is not None and key not in only_set:
            kept = _reusable_video(store, old_manifest, key, mask_path, params_sha)
            if kept is not None:
                traces_kept, summary_kept, entry = kept
                new_videos.setdefault(cond_name, {})[base_name] = entry
                all_traces.append(traces_kept)
                all_summaries.append(summary_kept)
                reused.append(key)
                continue

        queue.update_progress(task, current=idx, total=len(targets), stage="video",
                              condition=cond_name, image_set=base_name,
                              message=f"Analysing {base_name}")

        stack, meta = load_timelapse(path)
        stack = np.asarray(stack, dtype=np.float64)

        proj_mode = video_params.get("projection", "max")
        projection = build_projection(
            stack, proj_mode, video_params.get("projection_percentile", 99.0)
        )

        mask_fp = None
        kept_edit = (not use_saved_masks and mode != "whole_field" and has_paths
                     and edit_guard.is_edited(session, ["video"], cond_name, base_name))
        if use_saved_masks or kept_edit:
            masks, mask_fp = _read_mask_checked(mask_path, None)
            if masks is None:
                raise RuntimeError(f"No saved ROIs for {cond_name}/{base_name}: run the video analysis first")
            if kept_edit:
                print(f"{base_name}: using the ROIs edited in the editor (not segmented again)")
        elif mode == "whole_field":
            masks = np.ones(stack.shape[1:], dtype=np.int32)
        else:
            # Build the model once per run, on first use. Loading Cellpose
            # costs seconds; doing it per video multiplied that by every
            # recording in the experiment.
            if engine is None:
                from cellquant.core.segmentation.cellpose_engine import CellposeEngine
                engine = CellposeEngine(model_type=video_params.get("model_type", "cpsam"))
                from cellquant.core.segmentation.model_names import describe, model_actually_used
                print(f"Video segmentation {describe(model_actually_used(video_params.get('model_type', 'cpsam')))}")
            result = engine.segment_single(
                normalize_image(projection),
                diameter=video_params.get("diameter", 30.0),
            )
            masks = result.masks
            print(f"{base_name}: segmented {result.n_cells} cells "
                  f"on {proj_mode} projection")

        # Keep the ROIs and the image they came from, so the user can SEE
        # which cells produced the numbers. ROIs read from the file are not
        # written back; ROIs edited meanwhile are kept (then used instead).
        written = _persist_video_artifacts(session, cond_name, base_name, masks, projection,
                                           write_masks=not (use_saved_masks or kept_edit))
        if written is False:
            saved, saved_fp = _read_mask_checked(mask_path, None)
            if mode != "whole_field" and saved is not None:
                print(f"{base_name}: its ROIs were edited in the editor meanwhile; using those")
                masks, mask_fp = saved, saved_fp
        elif isinstance(written, dict):
            mask_fp = written

        traces_df, summary_df = _build_trace_tables(
            stack, masks, cond_name, base_name, config
        )
        all_traces.append(traces_df)
        all_summaries.append(summary_df)
        recomputed.append(key)
        if store is not None:
            entry = {"mask_fp": mask_fp, "params_sha": params_sha,
                     "rows": int(len(traces_df)), "summary_rows": int(len(summary_df)),
                     "file": None, "file_sha256": None, "summary_file": None, "summary_sha256": None}
            try:
                stem = [cond_name, base_name, mask_fp, params_sha]
                if len(traces_df) > 0:
                    name = store.frame_name(stem, "_traces")
                    entry.update(file=name, file_sha256=store.write_frame(name, traces_df))
                if len(summary_df) > 0:
                    name = store.frame_name(stem, "_summary")
                    entry.update(summary_file=name, summary_sha256=store.write_frame(name, summary_df))
            except Exception as exc:  # noqa: BLE001 - not kept: an update recomputes it
                print(f"Warning: could not keep the traces of {cond_name}/{base_name}: {exc}")
                entry["mask_fp"] = None
            new_videos.setdefault(cond_name, {})[base_name] = entry

    cancelled = task.status == "cancelled"
    if cancelled:
        # A cancelled run (full or update) changes nothing (but is recorded):
        # the traces of the last finished run stay, with their manifest.
        if store is not None:
            run_record.append_run(session.directory, {
                "kind": "video", "at": run_record.now(), "params": dict(video_params),
                "params_sha": params_sha, "partial": only is not None, "cancelled": True,
                "use_saved_masks": bool(use_saved_masks), "videos": [], "reused": []})
        return {"videos_processed": 0, "cells_analysed": 0, "conditions": [], "cancelled": True}

    traces_df = pd.concat(all_traces, ignore_index=True) if all_traces else pd.DataFrame()
    summary_df = (pd.concat(all_summaries, ignore_index=True)
                  if all_summaries else pd.DataFrame())

    session.traces_df = traces_df
    session.trace_summary_df = summary_df

    try:
        results_dir = session.directory / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        if not traces_df.empty:
            # Each file replaced in one step: a reader sees old or new, never a mix.
            import io as _io

            for df_out, name in ((traces_df, "video_traces.parquet"), (summary_df, "video_summary.parquet")):
                buf = _io.BytesIO()
                df_out.to_parquet(buf)
                frames.write_bytes_atomically(results_dir / name, buf.getvalue())
            frames.write_bytes_atomically(results_dir / "video_summary.csv",
                                          summary_df.to_csv(index=False).encode("utf-8"))
    except Exception as exc:
        print(f"Warning: could not persist video results: {exc}")

    if store is not None:
        try:
            if cancelled:
                store.remove_manifest()
            else:
                store.write_manifest({"version": 1, "params_sha": params_sha, "at": run_record.now(),
                                      "images": new_videos})
                store.prune({e[f] for imgs in new_videos.values() for e in imgs.values()
                             for f in ("file", "summary_file") if e.get(f)})
        except Exception as exc:  # noqa: BLE001 - an update then recomputes everything
            print(f"Warning: could not record the per-video results: {exc}")
            store.remove_manifest()
        run_record.append_run(session.directory, {
            "kind": "video", "at": run_record.now(), "params": dict(video_params),
            "params_sha": params_sha, "partial": only is not None, "cancelled": cancelled,
            "use_saved_masks": bool(use_saved_masks),
            "videos": [f"{c}/{b}" for c, b in recomputed], "reused": [f"{c}/{b}" for c, b in reused]})
        if not cancelled:
            try:
                edit_state.clear_stale(session, {"video"}, None if only is None else recomputed,
                                       before=task_start)
            except Exception as exc:  # noqa: BLE001 - the marks stay: shown as out of date
                print(f"Warning: could not mark the updated traces as up to date: {exc}")

    queue.update_progress(task, current=len(targets), total=len(targets) or 1,
                          stage="video", message="Video analysis complete")

    return {
        "videos_processed": len(targets),
        "cells_analysed": int(summary_df["CellID"].count()) if not summary_df.empty else 0,
        "conditions": sorted({c for c, _, _ in targets}),
    }


def run_sabetagal_task(task, queue, session, sabetagal_params: dict) -> dict:
    """Quantify SA-beta-gal brightfield staining and merge into results."""
    import numpy as np
    import pandas as pd

    from cellquant.core.io.image_loader import load_rgb, normalize_image
    from cellquant.core.quantification.sabetagal import (
        SABetaGalConfig,
        quantify_sabetagal,
        summarize_positivity,
    )

    config = SABetaGalConfig(
        white_percentile=sabetagal_params.get("white_percentile", 95.0),
        chromogen_index=sabetagal_params.get("chromogen_index", 0),
        threshold=sabetagal_params.get("threshold"),
        stain_vectors=sabetagal_params.get("stain_vectors"),
        min_area=sabetagal_params.get("min_area", 10),
    )
    only_condition = sabetagal_params.get("condition")

    targets = []
    for cond_name, cond in session.conditions.items():
        if only_condition and cond_name != only_condition:
            continue
        for base_name, channels in cond.get("image_sets", {}).items():
            targets.append((cond_name, base_name, next(iter(channels.values()))))

    queue.update_progress(task, current=0, total=len(targets) or 1,
                          stage="sabetagal", message="Starting SA-beta-gal analysis")

    frames = []
    for idx, (cond_name, base_name, path) in enumerate(targets):
        if task.status == "cancelled":
            break

        queue.update_progress(task, current=idx, total=len(targets),
                              stage="sabetagal", condition=cond_name,
                              image_set=base_name, message=f"Analysing {base_name}")

        rgb = load_rgb(path)

        masks = session.masks.get(cond_name, {}).get(base_name)
        if masks is None:
            from cellquant.core.segmentation.cellpose_engine import CellposeEngine
            gray = 255.0 - np.asarray(rgb, dtype=np.float64).mean(axis=-1)
            engine = CellposeEngine(
                model_type=sabetagal_params.get("model_type", "cyto3"))
            from cellquant.core.segmentation.model_names import describe, model_actually_used
            print(f"{base_name}: segmentation "
                  f"{describe(model_actually_used(sabetagal_params.get('model_type', 'cyto3')))}")
            result = engine.segment_single(
                normalize_image(gray),
                diameter=sabetagal_params.get("diameter", 30.0),
            )
            masks = result.masks
            print(f"{base_name}: segmented {result.n_cells} cells")

        frames.append(quantify_sabetagal(rgb, masks, config, cond_name, base_name))

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    session.sabetagal_df = df

    summary = summarize_positivity(df)

    try:
        results_dir = session.directory / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        if not df.empty:
            df.to_parquet(results_dir / "sabetagal_results.parquet")
            summary.to_csv(results_dir / "sabetagal_summary.csv", index=False)
    except Exception as exc:
        print(f"Warning: could not persist SA-beta-gal results: {exc}")

    if not df.empty and session.results_df is not None:
        try:
            keys = ["Condition", "ImageSet", "CellID"]
            session.results_df = session.results_df.merge(
                df[keys + ["mean_OD", "integrated_OD", "is_positive"]],
                on=keys, how="left",
            )
        except Exception as exc:
            print(f"Warning: merge into results_df failed: {exc}")

    queue.update_progress(task, current=len(targets), total=len(targets) or 1,
                          stage="sabetagal", message="SA-beta-gal analysis complete")

    return {
        "images_processed": len(targets),
        "total_cells": int(len(df)),
        "summary": summary.to_dict(orient="records"),
        "provisional": True,  # uncalibrated stain vectors - see spec 9.2
    }
