/* ═══════════════════════════════════════════════════════════
   TypeScript interfaces matching backend Pydantic schemas
   ═══════════════════════════════════════════════════════════ */

// ── Experiments ──────────────────────────────────────────

export interface ImageSetInfo {
	base_name: string;
	channels: Record<string, string>; // suffix -> filepath
}

export interface ConditionInfo {
	name: string;
	path: string;
	n_image_sets: number;
	image_sets: ImageSetInfo[];
}

export interface DetectionResult {
	channel_suffixes: string[];
	n_channels: number;
	n_image_sets: number;
	n_complete: number;
	n_incomplete: number;
	suggested_nuclear?: string;
	suggested_cyto?: string;
	suggested_markers: string[];
	channel_wavelengths?: Record<string, number>;  // suffix -> nm
	channel_colors?: Record<string, string>;       // suffix -> hex from wavelength
	// What kind of data this is, so the UI can route the user. A 120-frame
	// recording is indistinguishable from a single image without this.
	data_type?: 'image' | 'timelapse' | 'zstack';
	n_frames_typical?: number;
	mixed_data_types?: boolean;
	acquisition_channel?: string | null;
	objective?: string | null;
}

export interface ScanResponse {
	session_id: string;
	conditions: ConditionInfo[];
	detection?: DetectionResult;
	output_path?: string;
	/** Another window holds this project, or the folder is not writable: every change is refused. */
	read_only?: boolean;
	/** Login of the window holding the project; null when the folder is simply not writable. */
	locked_by?: string | null;
}

export interface ChannelConfig {
	nuclear_suffix?: string;
	cyto_suffix?: string;
	marker_suffixes: string[];
	marker_names?: string[];
	mitochondrial_markers?: string[];
}

/** Per-channel UI state for the experiment page */
export interface ChannelRole {
	suffix: string;
	role: 'nuclear' | 'whole_cell' | 'marker';
	name: string;
	color: string; // hex color for LUT, e.g. '#00AAFF'
	useForSegmentation: boolean;
	quantify: boolean;
	isMitochondrial: boolean;
	isNuclearQuant: boolean;   // also measure this channel inside the nucleus ({marker}_Nuc_*)
	isCytoQuant: boolean;      // also measure it in the cell outside the nucleus ({marker}_Cyto_*)
	excluded: boolean;
}

/** Default LUT colors by role */
export const DEFAULT_CHANNEL_COLORS: Record<ChannelRole['role'], string> = {
	nuclear: '#4488FF',    // Blue (DAPI/Hoechst)
	whole_cell: '#FFFFFF',  // Grayscale (transmitted light)
	marker: '#00CC44',     // Green (fluorescent markers)
};

// ── Segmentation ─────────────────────────────────────────

export interface SegmentationParams {
	model_type: string;
	diameter: number | null;
	flow_threshold: number;
	cellprob_threshold: number;
	min_size: number;
	channels: [number, number];
	use_gpu: boolean;
	/** No longer sent: it never changed how segmentation ran. Old saved settings may hold it. */
	batch_size?: number;
	skip_existing?: boolean;
	custom_model_path?: string | null;
	segmentation_suffixes?: string[] | null;
}

export interface SegmentationStatus {
	task_id: string;
	status: 'pending' | 'running' | 'complete' | 'error' | 'cancelled';
	progress: number;
	message: string;
	elapsed_seconds: number;
	result?: { total_cells?: number; images_processed?: number };
	/** Why the task failed, one plain sentence, when status is 'error'. */
	error?: string | null;
	/** `gpu`: the GPU failed (the page offers the CPU); `memory`; or null. */
	error_code?: string | null;
}

// ── Tracking ─────────────────────────────────────────────

export interface TrackingParams {
	model: string;
	mode: 'greedy' | 'greedy_nodiv' | 'ilp';
	condition: string;
}

export interface TrackingSummary {
	condition: string;
	n_frames: number;
	n_tracks: number;
	frame_names: string[];
}

// ── Masks ────────────────────────────────────────────────

export interface CellInfo {
	cell_id: number;
	area: number;
	centroid_y: number;
	centroid_x: number;
}

// ── Quantification ───────────────────────────────────────

export interface QCFilterParams {
	enabled: boolean;
	remove_border_objects: boolean;
	min_area: number | null;
	max_area: number | null;
	area_iqr_factor: number;
	min_solidity: number | null;
	max_eccentricity: number | null;
	min_circularity: number | null;
	max_aspect_ratio: number | null;
	/** The checkboxes: a ticked filter applies at its value, whatever it is. */
	use_area_iqr?: boolean;
	use_solidity?: boolean;
	use_eccentricity?: boolean;
	use_circularity?: boolean;
	use_aspect_ratio?: boolean;
}

export interface QuantificationParams {
	background_method: string;
	marker_suffixes: string[];
	marker_names: string[];
	mitochondrial_markers: string[];
	qc_filters?: QCFilterParams;
	negative_control_path?: string | null;
	manual_background_value?: number | null;
	outlier_threshold?: number;
	/** The Segmentation page's "Use GPU" box: used by the nuclei pass of the mito correction. */
	use_gpu?: boolean;
	/** Markers also measured inside the nucleus / in the cytoplasm (channel table; need a nuclear channel). */
	nuclear_quant_markers?: string[];
	cyto_quant_markers?: string[];
	/** Background away from every segmented object ('all_objects', what the app sends) or the kept cells only (omitted). */
	background_scope?: 'all_objects' | 'kept_cells';
}

export interface ResultsPage {
	page: number;
	per_page: number;
	total_rows: number;
	total_pages: number;
	columns: string[];
	data: Record<string, unknown>[];
	/** With a view query: each row's position in the full table (a stable key), the rows before filtering, and the results' version. */
	row_ids?: number[];
	unfiltered_rows?: number;
	version?: string;
}

export interface ResultsSummary {
	total_cells: number;
	n_conditions: number;
	n_image_sets: number;
	per_condition: Record<string, unknown>[];
}

export interface QCSummary {
	summary: Record<string, unknown>[];
	fov_data: Record<string, unknown>[];
}

// ── Mask Status ─────────────────────────────────────────

export interface ConditionMaskStatus {
	name: string;
	mask_count: number;
	base_names: string[];
}

export interface MaskStatusResponse {
	conditions: ConditionMaskStatus[];
	total_masks: number;
	expected_total: number;
	is_complete: boolean;
	has_results: boolean;
	results_n_cells: number;
	/** Some image set has a saved nucleus mask (never counted in `total_masks`). */
	has_nuclear?: boolean;
}

// ── Progress / WebSocket ─────────────────────────────────

/** `stage` of a running task that is queued for the machine-wide GPU slot. */
export const STAGE_WAITING_GPU = 'waiting_gpu';

export interface ProgressMessage {
	type: 'progress' | 'task_complete' | 'heartbeat';
	task_id?: string;
	task_type?: string;
	status?: string;
	progress?: number;
	current?: number;
	total?: number;
	stage?: string;
	condition?: string;
	image_set?: string;
	message?: string;
	elapsed_seconds?: number;
	data?: Record<string, unknown>;
	/** Why the task failed: one plain sentence (the traceback stays in the engine log). */
	error?: string;
	/** `gpu`: the GPU failed (the page offers the CPU); `memory`; or null. */
	error_code?: string | null;
	logs?: string[];
}

// ── Images / Tiles ───────────────────────────────────────

export interface ImageMetadata {
	width: number;
	height: number;
	n_channels: number;
	/** The pixel type stored in the file (the Inspector's bit depth). */
	dtype: string;
	/** The type CellQuant measures on: uint16 kept, anything else converted to float32. */
	working_dtype?: string;
	tile_levels: number;
}

// ── Session ──────────────────────────────────────────────

export interface SessionInfo {
	session_id: string;
	created_at: string;
	experiment_path?: string;
	n_conditions: number;
	n_images: number;
}

// ── Training ─────────────────────────────────────────────

export interface CustomModelInfo {
	name: string;
	path: string;
	base_model: string;
	n_training_images: number;
	created_at: number;
	final_loss?: number;
}

// ── System status (Studio Panels status area) ─────────────

export type JobState = 'queued' | 'waiting_gpu' | 'running' | 'done' | 'failed' | 'cancelled';

export interface TaskStatusItem {
	task_id: string;
	session_id: string;
	kind: string;
	state: JobState;
	progress: number | null;
	message: string | null;
	/** ISO time the job started working (after any GPU wait); null while queued. */
	started_at: string | null;
}

export interface SystemStatus {
	gpu: { name: string | null; available: boolean };
	/** The login holding the GPU (any engine on this machine), or null. */
	gpu_holder: string | null;
	tasks: TaskStatusItem[];
}
