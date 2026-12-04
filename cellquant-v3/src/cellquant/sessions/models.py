"""Per-session state model, replacing the v2 global AppState."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Optional
import hashlib
import os
import numpy as np
import pandas as pd
import json
import time

if TYPE_CHECKING:
    from cellquant.sessions.project_lock import ProjectLock


@dataclass
class Session:
    """Isolated state for a single user session."""

    id: str
    directory: Path
    created_at: float = field(default_factory=time.time)

    # Another engine holds this project's output folder (``locked_by`` names
    # who), or the folder cannot be written at all (``locked_by`` is None).
    # A read-only session never writes into ``directory``.
    read_only: bool = False
    locked_by: Optional[str] = None
    # The ProjectLock this session shares while it may write (owned by the
    # SessionManager, which releases it when the last session lets go).
    _project_lock: Optional["ProjectLock"] = field(default=None, repr=False)

    # Experiment state
    experiment_path: Optional[Path] = None
    conditions: Dict[str, dict] = field(default_factory=dict)
    channel_config: Dict[str, any] = field(default_factory=dict)

    # Masks: {condition_name: {base_name: np.ndarray}}
    masks: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)

    # Tracking: {condition_name: {base_name: np.ndarray}} (tracked masks)
    tracked_masks: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    track_graphs: Dict[str, dict] = field(default_factory=dict)

    # Preprocessing calibration frames (numpy arrays, not serialized)
    dark_master: Optional[np.ndarray] = None
    flat_norm: Optional[np.ndarray] = None

    # Edit history (undo system) — initialized lazily
    _edit_history: Optional[any] = field(default=None, repr=False)

    # Training data collector — initialized lazily
    _training_collector: Optional[any] = field(default=None, repr=False)

    # Results
    results_df: Optional[pd.DataFrame] = None

    # Video analytics
    traces_df: Optional[pd.DataFrame] = None
    trace_summary_df: Optional[pd.DataFrame] = None
    # ROIs the video analysis segmented, kept separate from `masks` so a video
    # run never overwrites a segmentation result for the same image set.
    video_masks: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    video_projections: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    # Parameters of the last video run. The pixel activity overlay needs the
    # run's own baseline window to compute dF/F0 the same way the traces did.
    video_params: Dict[str, any] = field(default_factory=dict)

    # SA-beta-gal analytics
    sabetagal_df: Optional[pd.DataFrame] = None

    @property
    def edit_history(self):
        """Lazy-init edit history."""
        if self._edit_history is None:
            from cellquant.core.segmentation.edit_history import EditHistory
            self._edit_history = EditHistory(self.directory)
        return self._edit_history

    @property
    def training_collector(self):
        """Lazy-init training data collector."""
        if self._training_collector is None:
            from cellquant.core.segmentation.training_data import TrainingDataCollector
            self._training_collector = TrainingDataCollector(self.directory)
        return self._training_collector

    @property
    def cache_root(self) -> Path:
        """Where derived files (renders, tiles, thumbnails) go.

        The output folder while this session may write it; otherwise this
        Windows account's own cache, one folder per output folder, so a
        read-only window never writes into someone else's project.
        """
        if not self.read_only:
            return self.directory
        from cellquant import paths
        key = os.path.normcase(os.path.abspath(str(self.directory)))
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return paths.cache_dir() / digest

    def _output_subdir(self, *parts: str) -> Path:
        """A folder inside the output folder, created only if we may write."""
        p = self.directory.joinpath(*parts)
        if not self.read_only:
            p.mkdir(parents=True, exist_ok=True)
        return p

    def get_render_dir(self, condition: str, base_name: str) -> Path:
        p = self.cache_root / "renders" / condition / base_name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_tile_dir(self, condition: str, base_name: str, channel: str) -> Path:
        p = self.cache_root / "tiles" / condition / base_name / channel
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_mask_path(self, condition: str, base_name: str) -> Path:
        return self._output_subdir("masks", condition) / f"{base_name}_masks.npy"

    def get_video_mask_path(self, condition: str, base_name: str) -> Path:
        """ROIs from a video run. Distinct from get_mask_path so the two
        analyses can coexist for the same image set."""
        return self._output_subdir("masks", condition) / f"{base_name}_video_masks.npy"

    def get_video_projection_path(self, condition: str, base_name: str) -> Path:
        """The projection the ROIs were segmented from - needed to render an
        overlay the user can check."""
        return self._output_subdir("projections", condition) / f"{base_name}_projection.npy"

    def get_nuclear_mask_path(self, condition: str, base_name: str) -> Path:
        return self._output_subdir("masks", condition) / f"{base_name}_nuclear_masks.npy"

    def get_thumbnail_path(self, condition: str, base_name: str, channel: str) -> Path:
        p = self.cache_root / "thumbnails" / condition
        p.mkdir(parents=True, exist_ok=True)
        return p / f"{base_name}_{channel}.jpg"

    def get_results_path(self) -> Path:
        return self._output_subdir("results") / "ctcf_results.parquet"

    def get_export_dir(self) -> Path:
        return self._output_subdir("exports")

    def save_state(self):
        """Persist session metadata to JSON for recovery."""
        state = {
            "id": self.id,
            "created_at": self.created_at,
            "experiment_path": str(self.experiment_path) if self.experiment_path else None,
            "conditions": {
                k: {
                    "name": v.get("name", k),
                    "path": str(v.get("path", "")),
                    "n_images": v.get("n_images", 0),
                }
                for k, v in self.conditions.items()
            },
        }
        with open(self.directory / "session.json", "w") as f:
            json.dump(state, f, indent=2)

    def save_results(self):
        """Save results DataFrame as Parquet and update the live CSV.

        Each file is replaced in one step (an exclusively created temp file,
        then ``os.replace``): another window reading the results meanwhile
        sees the old table or the new one, never part of each."""
        if self.results_df is not None and len(self.results_df) > 0:
            from cellquant.tasks.frames import parquet_bytes, write_bytes_atomically
            write_bytes_atomically(self.get_results_path(), parquet_bytes(self.results_df))
            # Also keep a live CSV so users can open it without triggering an export
            csv_path = self.directory / "results" / "cellquant_results.csv"
            write_bytes_atomically(csv_path, self.results_df.to_csv(index=False).encode("utf-8"))

    def load_results(self) -> Optional[pd.DataFrame]:
        """Load results from Parquet if available, falling back to nellie standalone CSV."""
        path = self.get_results_path()
        if path.exists():
            self.results_df = pd.read_parquet(path)
            return self.results_df
        # Fall back to nellie standalone CSV if quantification was never run
        nellie_csv = self.directory / "nellie_output" / "nellie_results.csv"
        if nellie_csv.exists():
            self.results_df = pd.read_csv(nellie_csv)
            return self.results_df
        return None
