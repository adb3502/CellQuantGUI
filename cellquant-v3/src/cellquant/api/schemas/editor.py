"""Schemas for the ROI editor endpoints."""

from typing import Annotated, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class EditorChannel(BaseModel):
    name: str
    source_path: str
    dtype: str  # "u16" | "f32"
    pyramid_dir: str
    levels: int
    display_min: float
    display_max: float
    plane_min: float
    plane_max: float
    # The finest pyramid level already written; > 0 while the finer ones are still being built
    # (follow GET /editor/pyramids/progress).
    ready_from: int = 0


class PyramidDirs(BaseModel):
    dirs: List[str]


class PyramidProgress(BaseModel):
    dir: str
    ready_from: Optional[int] = None
    done_bytes: int
    total_bytes: int
    complete: bool
    cancelled: bool
    error: Optional[str] = None


class MaskFingerprint(BaseModel):
    size: int
    mtime_ns: int


class PrepareResponse(BaseModel):
    width: int
    height: int
    kind: str
    editable: bool
    view_only_reason: Optional[str] = None
    available_kinds: List[str]
    login: str
    mask_path: str
    mask_exists: bool
    mask_fingerprint: Optional[MaskFingerprint] = None
    journal_path: Optional[str] = None
    roiset_path: Optional[str] = None
    fiji_image_path: Optional[str] = None
    staged_dir: str
    channels: List[EditorChannel]


class CommitRequest(BaseModel):
    condition: str
    base_name: str
    kind: Literal["cell", "nuclear", "video", "tracked"]
    # ".<mask file name>.cq-<pid>-<16 hex>.tmp", in the mask's own folder.
    tmp_name: str
    # The mask file the editor opened; None when there was none.
    base_fingerprint: Optional[MaskFingerprint] = None
    # Replace the mask even if it changed since (the person chose "Keep my edits").
    force: bool = False


class CommitResponse(BaseModel):
    fingerprint: MaskFingerprint
    n_cells: int
    saved_at: str


class OpRequest(BaseModel):
    """A Mask-menu operation on the committed mask of one image."""
    condition: str
    base_name: str
    kind: Literal["cell", "nuclear", "video", "tracked"]
    op: Literal["dilate", "erode", "smooth", "fill_holes", "clean_small"]
    # The cells to act on; empty means every cell.
    cell_ids: List[Annotated[int, Field(ge=1, le=2**31 - 1)]] = Field(default_factory=list, max_length=5_000_000)
    iterations: int = Field(1, ge=1, le=100)
    sigma: float = Field(1.0, gt=0, le=20, allow_inf_nan=False)
    max_hole_size: Optional[int] = Field(None, ge=0, le=1_000_000_000)
    min_size: int = Field(50, ge=0, le=1_000_000_000)
    # The mask file the editor's store is reading; the op runs on exactly that file.
    fingerprint: MaskFingerprint


class OpResponse(BaseModel):
    # ``<uuid>.npy`` in the per-user staged folder: the whole mask after the op.
    staged_path: str


class CellFlagsResponse(BaseModel):
    # The image has result rows.
    quantified: bool
    # Its masks were edited since quantification (or a save is pending).
    stale: bool
    # cell id -> ["outlier:<x>", ...] or ["qc_rejected"]; JSON keys are strings.
    flags: Dict[int, List[str]]
    # The project has CTCF results at all: an image without rows in a quantified
    # project may have had every cell rejected by QC (nothing records which).
    project_quantified: bool
    # "ctcf", "other" (results without CTCF columns: Nellie's alone) or None.
    results_source: Optional[str] = None
    # The saved mask is newer than the results (or they cannot be dated): stale.
    results_older_than_mask: bool = False
# ── ImageJ / Fiji (Task 12) ──

class RoisetRequest(BaseModel):
    """Write the ImageJ RoiSet.zip beside one image's committed mask."""
    condition: str
    base_name: str
    kind: Literal["cell", "nuclear", "video", "tracked"]
    # The editor asked on its own (leaving an image, closing the window):
    # above 20 000 cells nothing is written.
    auto: bool = False


class RoisetResponse(BaseModel):
    n_cells: int
    # Cells with holes or several fragments, written as their largest outline.
    lossy_ids: List[int]
    # Entries taken unchanged from the previous RoiSet.
    reused: int
    # False when ``auto`` and the image has more than 20 000 cells.
    written: bool
    roiset_path: str


class ImportRoisRequest(BaseModel):
    """Stage the mask that importing an ImageJ .roi or RoiSet .zip would make."""
    condition: str
    base_name: str
    kind: Literal["cell", "nuclear", "video", "tracked"]
    # The ROI file the person chose (anywhere on disk; read, never written).
    path: str = Field(max_length=32_767)
    # "replace": the mask becomes the ROIs; "add": the ROIs are added above the largest id.
    mode: Literal["replace", "add"] = "replace"
    # The mask file the editor's store is reading; the import is combined with exactly that file.
    # None: the image has no mask file yet, and the import starts from an empty mask of
    # ``height`` x ``width`` (the image's size, from the editor).
    fingerprint: Optional[MaskFingerprint] = None
    width: Optional[int] = Field(None, ge=1, le=1 << 20)
    height: Optional[int] = Field(None, ge=1, le=1 << 20)
    # A preview: plan the import and answer its summary; nothing is staged.
    dry_run: bool = False
    # The ROI file's sha256 from the preview the person confirmed: a file that
    # changed since is refused (400), so exactly what was summarised is applied.
    expect_sha256: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")


# Names and ids in an import summary: the counts are exact, the lists their first entries.
IMPORT_LIST_MAX = 20


class ImportRoisResponse(BaseModel):
    # ``<uuid>.npy`` in the per-user staged folder: the whole mask after the
    # import. None for a preview (``dry_run``).
    staged_path: Optional[str] = None
    source_sha256: str
    # ROIs that will be in the mask (unchanged + changed + new).
    n_rois: int
    # ``Cell_<id>`` ROIs exactly as CellQuant wrote them: those cells stay as they are.
    n_unchanged: int
    unchanged: List[str]
    # ``Cell_<id>`` ROIs of cells in the mask, drawn differently: redrawn under their id.
    n_changed: int
    changed: List[str]
    # Every other ROI: a new cell.
    n_new: int
    new: List[str]
    # Cells of the mask with no ROI in the file (Replace only): taken out.
    n_removed: int
    removed: List[int]
    # Cells of the mask that give up any of their pixels (the removed ones included).
    n_losing: int
    losing: List[int]
    # "<ROI name>: <why it was left out>".
    n_skipped: int
    skipped: List[str]
    # ROIs left out because they belong to another slice, channel or frame of a stack.
    off_plane: int
    # ROIs that reach past the image's edge: imported, cut at the edge.
    clipped: List[str]
    # New ROIs that cover pixels of existing cells.
    overlapped: int
    # Of the changed cells, how many end up different from the current mask.
    changed_differ: int = 0
    # Where the ROI file came from, as far as the image's RoiSet sidecar tells:
    # "current" (written from this mask), "earlier" (CellQuant's own RoiSet of an
    # earlier version of the mask) or "unknown".
    sidecar: str = "unknown"


class StaleImage(BaseModel):
    condition: str
    base_name: str
    kinds: List[Literal["cell", "nuclear"]]


class StaleVideo(BaseModel):
    condition: str
    base_name: str


class StaleResponse(BaseModel):
    """Results out of date after mask edits, and what an update can do."""
    ctcf: List[StaleImage]
    video: List[StaleVideo]
    # partial: only the stale images are recomputed; full: every image, with
    # the recorded settings; unavailable: no run recorded its settings.
    ctcf_update: Literal["partial", "full", "unavailable"]
    video_update: Literal["partial", "full", "unavailable"]
    # Set while which masks were edited is unknown (a corrupt state file was
    # set aside and nobody has checked yet): every image with a mask is listed.
    edits_unknown: Optional["EditsUnknown"] = None


class EditsUnknown(BaseModel):
    since: Optional[str] = None
    set_aside: List[str] = []


class EditsUnknownCleared(BaseModel):
    renamed: List[str]


StaleResponse.model_rebuild()
