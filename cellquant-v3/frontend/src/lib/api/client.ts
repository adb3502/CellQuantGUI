/**
 * Typed fetch wrapper for the CellQuant REST API.
 * All endpoints are prefixed with /api/v1.
 */

import { saveExport, suggestedName, FILTERS, type SaveOutcome } from '$lib/shell/export';
import { projectName } from '$lib/shell/project';
import { experimentPath, outputPath } from '$stores/experiment';
import { get } from 'svelte/store';
import { authToken } from '$stores/auth';
import { setProjectAccess } from '$stores/experiment';
import { showToast } from '$stores/toast';
import { apiUrl, apiRequestUrl, healthUrl, launchHeaders, refreshEngine, whenReady } from './base';
import type {
	ScanResponse,
	ConditionInfo,
	ChannelConfig,
	SegmentationParams,
	SegmentationStatus,
	TrackingParams,
	TrackingSummary,
	QuantificationParams,
	ResultsPage,
	ResultsSummary,
	QCSummary,
	MaskStatusResponse,
	CellInfo,
	ImageMetadata,
	SystemStatus
} from './types';


export class ApiError extends Error {
	constructor(
		public status: number,
		message: string
	) {
		super(message);
		this.name = 'ApiError';
	}
}

function authHeaders(): Record<string, string> {
	const token = get(authToken);
	return token ? { Authorization: `Bearer ${token}` } : {};
}

/**
 * fetch against the engine: waits for it to be Ready and carries the launch
 * token. A 401 "launch token required" means the engine restarted (or the token
 * is stale), not that the user signed out: refresh the engine info and retry
 * once. Any other 401 is returned untouched for the caller to handle.
 */
export async function engineFetch(path: string, init: RequestInit = {}): Promise<Response> {
	const send = async () => {
		await whenReady();
		return fetch(apiRequestUrl(path), {
			...init,
			headers: { ...launchHeaders(), ...(init.headers as Record<string, string> | undefined) }
		});
	};
	const res = await send();
	if (res.status !== 401) return res;
	const body = await res.clone().text();
	if (!isLaunchTokenRejection(body)) return res;
	await refreshEngine();
	return send();
}

function isLaunchTokenRejection(body: string): boolean {
	try {
		return JSON.parse(body)?.detail === 'launch token required';
	} catch {
		return false;
	}
}

/**
 * `quiet`: the caller shows a failure itself, so a 423/409 is not also shown as
 * a notice. The error is thrown either way.
 */
interface CallOptions {
	quiet?: boolean;
}

/** For run starts whose page renders the failure itself (video: `errorText`; training: the error status). */
const QUIET: CallOptions = { quiet: true };

async function request<T>(path: string, init?: RequestInit, opts: CallOptions = {}): Promise<T> {
	const res = await engineFetch(path, {
		...init,
		headers: { 'Content-Type': 'application/json', ...authHeaders(), ...(init?.headers as Record<string, string> | undefined) }
	});
	if (!res.ok) {
		const body = await res.text();
		if (res.status === 423 || res.status === 409) throw refusal(res.status, body, opts.quiet === true);
		throw new ApiError(res.status, body);
	}
	return res.json();
}

/**
 * A read-only (423) or busy (409) refusal: its message is the server's own
 * sentence, and it is shown once as a notice wherever the call was made from.
 */
function refusal(status: number, body: string, quiet: boolean): ApiError {
	let message = body;
	try {
		const detail = JSON.parse(body)?.detail;
		if (typeof detail === 'string' && detail) message = detail;
	} catch {
		// not JSON: the body is the message
	}
	if (!quiet) showToast(message);
	return new ApiError(status, message);
}

// ── Auth ─────────────────────────────────────────────────

export interface LoginResult {
	access_token: string;
	token_type: string;
	username: string;
	role: string;
}

/**
 * The text to show for a failed call: the server's `detail` when it sent one
 * (its fixed messages are written for people), else the error's own message.
 */
export function apiErrorMessage(err: unknown, fallback = 'Something went wrong'): string {
	if (!(err instanceof Error)) return fallback;
	try {
		const detail = JSON.parse(err.message)?.detail;
		if (typeof detail === 'string' && detail) return detail;
		if (Array.isArray(detail)) {
			// FastAPI validation errors: [{ loc, msg }, ...]
			const msgs = detail.map((d) => d?.msg).filter((m): m is string => typeof m === 'string');
			if (msgs.length) return msgs.join('. ');
		}
	} catch {
		// not JSON: use the message as is
	}
	return err.message || fallback;
}

/** `remember` asks for a 30-day token instead of 8 hours. */
export async function login(
	username: string,
	password: string,
	remember = false
): Promise<LoginResult> {
	return request('/auth/login', {
		method: 'POST',
		body: JSON.stringify({ username, password, remember })
	});
}

/** Whether this install has no accounts yet. */
export async function getSetupStatus(): Promise<{ needs_setup: boolean }> {
	return request('/auth/setup-status');
}

/** Create the first (administrator) account; the answer is a login. */
export async function setupAdmin(
	username: string,
	email: string,
	password: string
): Promise<LoginResult> {
	return request('/auth/setup', {
		method: 'POST',
		body: JSON.stringify({ username, email, password })
	});
}

/** Copy accounts, projects and activity from a previous CellQuant database file. */
export async function importDb(
	path: string
): Promise<{ users: number; projects: number; activity: number }> {
	return request('/auth/import-db', { method: 'POST', body: JSON.stringify({ path }) });
}

/** Copy the bundled sample experiment into a new sub-folder of `destination`; returns its path. */
export async function copySampleImages(
	destination: string
): Promise<{ path: string; conditions: number; files: number }> {
	return request('/samples/copy', { method: 'POST', body: JSON.stringify({ destination }) });
}

/** Release the project's lock. 409 while tasks are still running. */
export async function closeExperiment(sessionId: string): Promise<void> {
	// Sign-out shows a refusal (tasks still running) itself.
	await request(`/experiments/${encodeURIComponent(sessionId)}/close`, { method: 'POST' }, { quiet: true });
}

export async function logout(): Promise<void> {
	await request('/auth/logout', { method: 'POST' });
}

export interface UserProfile {
	id: number;
	username: string;
	email: string;
	role: string;
	is_active: boolean;
}

export async function getMe(): Promise<UserProfile> {
	return request('/auth/me');
}

export async function registerUser(
	username: string,
	email: string,
	password: string,
	role: string = 'user'
): Promise<UserProfile> {
	return request('/auth/register', {
		method: 'POST',
		body: JSON.stringify({ username, email, password, role })
	}, { quiet: true }); // the admin form shows the error under the fields
}

// ── Admin ─────────────────────────────────────────────────

export interface AdminUser {
	id: number;
	username: string;
	email: string;
	role: string;
	is_active: boolean;
	created_at: string;
	last_login: string | null;
}

export async function adminListUsers(): Promise<AdminUser[]> {
	return request('/admin/users');
}

export async function adminPatchUser(
	userId: number,
	patch: { role?: string; is_active?: boolean }
): Promise<AdminUser> {
	return request(`/admin/users/${userId}`, {
		method: 'PATCH',
		body: JSON.stringify(patch)
	});
}

export async function adminDeleteUser(userId: number): Promise<void> {
	await request(`/admin/users/${userId}`, { method: 'DELETE' });
}

export interface ActivityRow {
	id: number;
	user_id: number;
	username: string;
	action: string;
	resource: string;
	detail_json: string;
	ip_address: string;
	timestamp: string;
}

export interface ActivityPage {
	total: number;
	page: number;
	per_page: number;
	data: ActivityRow[];
}

export async function adminGetActivity(
	opts: { user_id?: number; action?: string; page?: number; per_page?: number } = {}
): Promise<ActivityPage> {
	const params = new URLSearchParams();
	if (opts.user_id != null) params.set('user_id', String(opts.user_id));
	if (opts.action) params.set('action', opts.action);
	if (opts.page != null) params.set('page', String(opts.page));
	if (opts.per_page != null) params.set('per_page', String(opts.per_page));
	return request(`/admin/activity?${params}`);
}

// ── Projects ──────────────────────────────────────────────

export interface Project {
	id: number;
	name: string;
	description: string;
	folder_path: string;
	settings: Record<string, unknown>;
	created_at: string;
	updated_at: string;
}

export async function listProjects(): Promise<Project[]> {
	return request('/projects');
}

export async function createProject(
	name: string,
	description: string = '',
	folder_path: string = '',
	settings: Record<string, unknown> = {}
): Promise<Project> {
	return request('/projects', {
		method: 'POST',
		body: JSON.stringify({ name, description, folder_path, settings })
	});
}

export async function updateProject(
	id: number,
	patch: { name?: string; description?: string; folder_path?: string; settings?: Record<string, unknown> }
): Promise<Project> {
	return request(`/projects/${id}`, {
		method: 'PUT',
		body: JSON.stringify(patch)
	});
}

export async function deleteProject(id: number): Promise<void> {
	await request(`/projects/${id}`, { method: 'DELETE' });
}

// ── Experiments ──────────────────────────────────────────

/** Native folder dialog (desktop); `null` when cancelled or in browser dev. */
export { pickFolder as browseFolder } from '$lib/desktop';

export async function scanExperiment(folderPath: string, outputPath?: string): Promise<ScanResponse> {
	const scan = await request<ScanResponse>('/experiments/scan', {
		method: 'POST',
		body: JSON.stringify({ path: folderPath, output_path: outputPath ?? null })
	}, { quiet: true }); // callers show a failed scan where the scan was started
	setProjectAccess(scan);
	return scan;
}

export async function getExperiment(sessionId: string): Promise<ScanResponse> {
	const scan = await request<ScanResponse>(`/experiments/${sessionId}`);
	setProjectAccess(scan);
	return scan;
}

export async function configureChannels(
	sessionId: string,
	config: ChannelConfig
): Promise<void> {
	await request(`/experiments/${sessionId}/configure`, {
		method: 'POST',
		body: JSON.stringify(config)
	});
}

export async function saveChannelRoles(sessionId: string, roles: unknown[]): Promise<{ status: string; path: string }> {
	return request(`/experiments/${sessionId}/save-channel-roles`, {
		method: 'POST',
		body: JSON.stringify({ roles })
	});
}

export async function loadChannelRoles(sessionId: string): Promise<{ roles: unknown[] | null; path?: string }> {
	return request(`/experiments/${sessionId}/load-channel-roles`);
}

export async function setOutputPath(
	sessionId: string,
	outputPath: string,
	opts: CallOptions = {}
): Promise<{ status: string; output_path: string }> {
	return request(`/experiments/${sessionId}/set-output`, {
		method: 'POST',
		body: JSON.stringify({ output_path: outputPath })
	}, opts);
}

export async function openResultFolder(
	sessionId: string,
	condition: string,
	baseName: string
): Promise<void> {
	await request(`/experiments/${sessionId}/open-folder`, {
		method: 'POST',
		body: JSON.stringify({ condition, base_name: baseName })
	});
}

// ── Images / Tiles ───────────────────────────────────────

export function tileUrl(
	sessionId: string,
	condition: string,
	baseName: string,
	channel: string,
	level: number,
	col: number,
	row: number
): string {
	return apiUrl(`/images/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/${encodeURIComponent(channel)}/tile/${level}/${col}_${row}.png`);
}

export function tileUrlTemplate(
	sessionId: string,
	condition: string,
	baseName: string,
	channel: string
): string {
	return apiUrl(`/images/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/${encodeURIComponent(channel)}/tile/{z}/{x}_{y}.png`);
}

export function thumbnailUrl(
	sessionId: string,
	condition: string,
	baseName: string
): string {
	return apiUrl(`/images/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/thumbnail`);
}

export function renderUrl(
	sessionId: string,
	condition: string,
	baseName: string,
	channel: string,
	color?: string
): string {
	const base = `/images/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/${encodeURIComponent(channel)}/render`;
	if (color && color !== '#FFFFFF' && color !== '#ffffff') {
		return apiUrl(`${base}?color=${encodeURIComponent(color)}`);
	}
	return apiUrl(base);
}

export function rawTiffUrl(
	sessionId: string,
	condition: string,
	baseName: string,
	channel: string
): string {
	return apiUrl(`/images/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/${encodeURIComponent(channel)}/raw`);
}

export function imagePngUrl(
	sessionId: string,
	condition: string,
	baseName: string,
	channel: string
): string {
	return apiUrl(`/images/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/${encodeURIComponent(channel)}/png`);
}

export function maskTiffUrl(
	sessionId: string,
	condition: string,
	baseName: string
): string {
	return apiUrl(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/tiff`);
}

export function maskPngUrl(
	sessionId: string,
	condition: string,
	baseName: string
): string {
	return apiUrl(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/png`);
}

export async function getImageMetadata(
	sessionId: string,
	condition: string,
	baseName: string,
	channel: string
): Promise<ImageMetadata> {
	return request(`/images/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/${encodeURIComponent(channel)}/metadata`);
}

// ── Segmentation ─────────────────────────────────────────

/** An image whose masks were edited by hand in the editor. */
export interface EditedImage {
	condition: string;
	base_name: string;
}

/**
 * The segmentation run was refused because it would overwrite masks edited
 * in the editor: the person must choose, for this run, `skip` or `overwrite`.
 */
export class EditedMasksError extends ApiError {
	constructor(
		public edited_count: number,
		public edited: EditedImage[],
		/** Set when which masks were edited is unknown: every image with a mask is listed. */
		public edits_unknown: EditsUnknown | null = null
	) {
		super(409, `${edited_count} image(s) have masks edited by hand.`);
		this.name = 'EditedMasksError';
	}
}

/**
 * Start a segmentation run. When it would overwrite masks edited in the
 * editor and `edited` is not given, rejects with {@link EditedMasksError}
 * (an `ApiError(409)` carrying `edited_count` and `edited`); nothing runs.
 */
export async function runSegmentation(
	sessionId: string,
	params: SegmentationParams & { edited?: 'overwrite' | 'skip' }
): Promise<{ task_id: string }> {
	const res = await engineFetch(`/segmentation/run`, {
		method: 'POST',
		headers: { 'Content-Type': 'application/json', ...authHeaders() },
		body: JSON.stringify({ session_id: sessionId, ...params })
	});
	if (res.status === 409) {
		const text = await res.text();
		let body: { detail?: unknown; edited_count?: unknown; edited?: unknown; edits_unknown?: unknown } | null = null;
		try {
			body = JSON.parse(text);
		} catch {
			body = null;
		}
		if (body?.detail === 'edited_masks' && typeof body.edited_count === 'number' && Array.isArray(body.edited)) {
			const edited = body.edited
				.filter((e): e is EditedImage => typeof e?.condition === 'string' && typeof e?.base_name === 'string')
				.map((e) => ({ condition: e.condition, base_name: e.base_name }));
			throw new EditedMasksError(body.edited_count, edited, editsUnknownOf(body.edits_unknown));
		}
		throw refusal(409, text, false);
	}
	if (!res.ok) {
		const text = await res.text();
		if (res.status === 423) throw refusal(423, text, false);
		throw new ApiError(res.status, text);
	}
	return res.json();
}

export async function getSegmentationStatus(taskId: string): Promise<SegmentationStatus> {
	return request(`/segmentation/status/${taskId}`);
}

/**
 * Cancel any task, whatever its type: one waiting for the GPU or still queued
 * stops as well as one at work. `false` when it had already finished.
 */
export async function cancelTask(taskId: string): Promise<boolean> {
	const res = await request<{ cancelled: boolean }>(`/segmentation/cancel/${taskId}`, { method: 'POST' }, QUIET);
	return res?.cancelled === true;
}

export async function cancelSegmentation(taskId: string): Promise<void> {
	await request(`/segmentation/cancel/${taskId}`, { method: 'POST' });
}

export async function getMaskStatus(sessionId: string): Promise<MaskStatusResponse> {
	return request(`/segmentation/masks/status/${sessionId}`);
}

// ── Tracking ─────────────────────────────────────────────

export async function runTracking(
	sessionId: string,
	params: TrackingParams
): Promise<{ task_id: string }> {
	return request(`/tracking/run`, {
		method: 'POST',
		body: JSON.stringify({ session_id: sessionId, ...params })
	});
}

export async function getTrackingSummary(
	sessionId: string,
	condition: string
): Promise<TrackingSummary> {
	return request(`/tracking/tracks/${sessionId}/${encodeURIComponent(condition)}`);
}

// ── Masks ────────────────────────────────────────────────

export function maskRenderUrl(
	sessionId: string,
	condition: string,
	baseName: string,
	size: number = 800,
	style: 'filled' | 'outline' = 'filled',
	bg: string = '',
	nuclear = false
): string {
	return apiUrl(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/render?size=${size}&style=${style}&bg=${encodeURIComponent(bg)}&nuclear=${nuclear}`);
}

export function maskTileUrl(
	sessionId: string,
	condition: string,
	baseName: string,
	z: number,
	x: number,
	y: number
): string {
	return apiUrl(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/tile/${z}/${x}_${y}.png`);
}

export function maskTileUrlTemplate(
	sessionId: string,
	condition: string,
	baseName: string
): string {
	return apiUrl(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/tile/{z}/{x}_{y}.png`);
}

export async function getCellAt(
	sessionId: string,
	condition: string,
	baseName: string,
	row: number,
	col: number
): Promise<{ cell_id: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/cell-at/${row}/${col}`);
}

export async function deleteCell(
	sessionId: string,
	condition: string,
	baseName: string,
	cellId: number
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/delete-cell`, {
		method: 'PUT',
		body: JSON.stringify({ cell_id: cellId })
	});
}

export async function mergeCells(
	sessionId: string,
	condition: string,
	baseName: string,
	cellIds: number[]
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/merge-cells`, {
		method: 'PUT',
		body: JSON.stringify({ cell_ids: cellIds })
	});
}

export async function getMaskStats(
	sessionId: string,
	condition: string,
	baseName: string
): Promise<{ n_cells: number; min_area: number; max_area: number; mean_area: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/stats`);
}

export async function addCellPolygon(
	sessionId: string,
	condition: string,
	baseName: string,
	polygonCoords: number[][],
	overwrite: boolean = false
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/add-cell`, {
		method: 'PUT',
		body: JSON.stringify({ polygon_coords: polygonCoords, overwrite })
	});
}

export async function addCellFlood(
	sessionId: string,
	condition: string,
	baseName: string,
	row: number,
	col: number,
	threshold: number = 0.3
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/add-cell-flood`, {
		method: 'PUT',
		body: JSON.stringify({ row, col, threshold })
	});
}

export async function dilateCells(
	sessionId: string,
	condition: string,
	baseName: string,
	cellIds: number[],
	iterations: number = 1
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/dilate`, {
		method: 'PUT',
		body: JSON.stringify({ cell_ids: cellIds, iterations })
	});
}

export async function erodeCells(
	sessionId: string,
	condition: string,
	baseName: string,
	cellIds: number[],
	iterations: number = 1
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/erode`, {
		method: 'PUT',
		body: JSON.stringify({ cell_ids: cellIds, iterations })
	});
}

export async function smoothMasks(
	sessionId: string,
	condition: string,
	baseName: string,
	cellIds?: number[],
	sigma: number = 1.0
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/smooth`, {
		method: 'PUT',
		body: JSON.stringify({ cell_ids: cellIds ?? null, sigma })
	});
}

export async function fillHoles(
	sessionId: string,
	condition: string,
	baseName: string,
	maxHoleSize?: number
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/fill-holes`, {
		method: 'PUT',
		body: JSON.stringify({ max_hole_size: maxHoleSize ?? null })
	});
}

export async function cleanSmall(
	sessionId: string,
	condition: string,
	baseName: string,
	minSize: number = 50
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/clean-small`, {
		method: 'PUT',
		body: JSON.stringify({ min_size: minSize })
	});
}

export async function undoMaskEdit(
	sessionId: string,
	condition: string,
	baseName: string
): Promise<{ success: boolean; n_cells: number }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/undo`, {
		method: 'POST'
	});
}

export async function getUndoDepth(
	sessionId: string,
	condition: string,
	baseName: string
): Promise<{ depth: number; can_undo: boolean }> {
	return request(`/masks/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/undo-depth`);
}

export async function getEditStatus(
	sessionId: string
): Promise<{ edited_images: { condition: string; base_name: string }[] }> {
	return request(`/masks/${sessionId}/edit-status`);
}

// ── ImageJ RoiSet (editor, Task 12) ──────────────────────

/** What `POST /editor/{session}/roiset` did. */
export interface RoisetReport {
	n_cells: number;
	/** Cells with holes or several fragments, written as the outline of their largest part. */
	lossy_ids: number[];
	/** Entries taken unchanged from the previous RoiSet. */
	reused: number;
	/** False when `auto` and the image has too many cells (nothing written). */
	written: boolean;
	roiset_path: string;
}

/**
 * Write `<image>_RoiSet.zip` beside a committed mask (a no-op when the one on
 * disk is current). `auto`: the editor asks on its own, and above 20 000
 * cells nothing is written. Quiet: callers show the outcome themselves.
 */
export async function writeRoiset(
	sessionId: string,
	body: { condition: string; base_name: string; kind: string; auto: boolean }
): Promise<RoisetReport> {
	return request(`/editor/${encodeURIComponent(sessionId)}/roiset`, { method: 'POST', body: JSON.stringify(body) }, QUIET);
}

// ── Quantification ───────────────────────────────────────

export async function runQuantification(
	sessionId: string,
	params: QuantificationParams
): Promise<{ task_id: string }> {
	return request(`/quantification/run`, {
		method: 'POST',
		body: JSON.stringify({ session_id: sessionId, ...params })
	});
}

/** Results out of date after mask edits (desktop app only: 404 in the browser). */
export interface StaleResults {
	ctcf: { condition: string; base_name: string; kinds: ('cell' | 'nuclear')[] }[];
	video: { condition: string; base_name: string }[];
	ctcf_update: 'partial' | 'full' | 'unavailable';
	video_update: 'partial' | 'full' | 'unavailable';
	/** Which masks were edited is unknown (a damaged record was set aside). */
	edits_unknown?: EditsUnknown | null;
}

/** CellQuant's record of hand edits was damaged and set aside; nobody has checked the masks yet. */
export interface EditsUnknown {
	/** When the record was started afresh (ISO time), if known. */
	since: string | null;
	set_aside: string[];
}

export function editsUnknownOf(v: unknown): EditsUnknown | null {
	if (!v || typeof v !== 'object') return null;
	const o = v as { since?: unknown; set_aside?: unknown };
	return {
		since: typeof o.since === 'string' ? o.since : null,
		set_aside: Array.isArray(o.set_aside) ? o.set_aside.filter((n): n is string => typeof n === 'string') : []
	};
}

/**
 * "I have checked the masks": clear the unknown-edits flag (an administrator
 * or the project's owner only; the engine answers 403 otherwise).
 */
export async function clearEditsUnknown(sessionId: string): Promise<{ renamed: string[] }> {
	return request(`/editor/${sessionId}/edits-unknown/clear`, { method: 'POST' }, QUIET);
}

export async function getStaleResults(sessionId: string): Promise<StaleResults> {
	return request(`/editor/${sessionId}/stale`, undefined, QUIET);
}

/** Re-quantify only the images edited since the last quantification, with its settings. */
export async function updateQuantification(sessionId: string): Promise<{ task_id: string }> {
	return request(`/quantification/update`, {
		method: 'POST',
		body: JSON.stringify({ session_id: sessionId })
	}, QUIET);
}

/** Recompute the traces of videos whose ROIs were edited, from the saved ROIs. */
export async function updateVideo(sessionId: string): Promise<{ task_id: string }> {
	return request(`/video/update`, {
		method: 'POST',
		body: JSON.stringify({ session_id: sessionId })
	}, QUIET);
}

/** The Results table's view: engine-side sort, filters and Show flagged (Studio Panels Task 15). */
export interface ResultsQuery {
	sort?: string | null;
	desc?: boolean;
	hideFlagged?: boolean;
	conditions?: string[];
	filters?: { col: string; op: string; value: unknown }[];
}

/** The page URL's query string; no query at all asks for exactly the old response. */
export function resultsQueryString(query?: ResultsQuery, perPage?: number): string {
	const q = new URLSearchParams();
	if (perPage !== undefined) q.set('per_page', String(perPage));
	if (query) {
		if (query.sort) q.set('sort', query.sort);
		if (query.desc !== undefined) q.set('desc', String(query.desc));
		if (query.hideFlagged !== undefined) q.set('hide_flagged', String(query.hideFlagged));
		for (const c of query.conditions ?? []) q.append('conditions', c);
		if (query.filters && query.filters.length) q.set('filters', JSON.stringify(query.filters));
	}
	const s = q.toString();
	return s ? `?${s}` : '';
}

export async function getResultsPage(
	sessionId: string,
	page: number,
	query?: ResultsQuery,
	perPage?: number,
	signal?: AbortSignal
): Promise<ResultsPage> {
	return request(`/quantification/results/${sessionId}/page/${page}${resultsQueryString(query, perPage)}`, { signal });
}

export async function getChartData(sessionId: string): Promise<{
	columns: string[];
	data: Record<string, unknown>[];
	total_rows: number;
}> {
	return request(`/quantification/chart-data/${sessionId}`);
}

export async function getResultsSummary(sessionId: string): Promise<ResultsSummary> {
	return request(`/quantification/summary/${sessionId}`);
}

export async function getQCSummary(sessionId: string): Promise<QCSummary> {
	return request(`/quantification/qc-summary/${sessionId}`);
}

export async function configurePreprocessing(
	sessionId: string,
	darkFramePaths: string[],
	flatFieldPaths: string[]
): Promise<{ status: string; has_dark: boolean; has_flat: boolean; warnings: string[] }> {
	return request(`/experiments/${sessionId}/preprocessing`, {
		method: 'POST',
		body: JSON.stringify({ dark_frame_paths: darkFramePaths, flat_field_paths: flatFieldPaths })
	});
}

// ── Nellie ───────────────────────────────────────────────

export interface NellieParams {
	channel_suffix?: string;
	channel_index?: number;
	remove_edges?: boolean;
	otsu_thresh_intensity?: boolean;
	threshold?: number | null;
	device?: string;
	low_memory?: boolean;
	pixel_size_xy?: number | null;
	pixel_size_z?: number | null;
	time_interval?: number | null;
	include_levels?: string[];
}

export async function runNellie(
	sessionId: string,
	params: NellieParams = {}
): Promise<{ task_id: string }> {
	return request('/nellie/run', {
		method: 'POST',
		body: JSON.stringify({ session_id: sessionId, nellie_params: params })
	});
}

export async function cancelNellie(taskId: string): Promise<void> {
	await request(`/nellie/cancel/${taskId}`, { method: 'POST' });
}

export async function getNellieResultsPage(
	sessionId: string,
	page: number,
	perPage = 1000
): Promise<{
	page: number;
	per_page: number;
	total_rows: number;
	total_pages: number;
	columns: string[];
	data: Record<string, unknown>[];
}> {
	return request(`/nellie/results/${sessionId}/page/${page}?per_page=${perPage}`);
}

export async function getNellieSummary(sessionId: string): Promise<{
	total_cells: number;
	n_conditions: number;
	n_image_sets: number;
	per_condition: Record<string, unknown>[];
}> {
	return request(`/nellie/summary/${sessionId}`);
}

export async function getNellieColumns(sessionId: string): Promise<{ columns: string[] }> {
	return request(`/nellie/columns/${sessionId}`);
}

// ── Export ────────────────────────────────────────────────

/** An export's bytes from the engine (the engine also keeps its own copy in the output folder). */
export async function fetchExportBytes(path: string, method: 'GET' | 'POST' = 'POST'): Promise<ArrayBuffer> {
	const res = await engineFetch(path, { method });
	if (!res.ok) throw new ApiError(res.status, await res.text());
	return res.arrayBuffer();
}

function exportProject(): string | null {
	return projectName(get(experimentPath));
}

/** Save as, then the engine's CSV export, byte for byte. */
export async function exportCsv(sessionId: string, includeOutliers = false): Promise<SaveOutcome> {
	return saveExport({
		suggestedName: suggestedName('csv', { project: exportProject() }),
		filters: FILTERS.csv,
		defaultDir: get(outputPath),
		bytes: () => fetchExportBytes(`/export/csv/${sessionId}?include_outliers=${includeOutliers}`)
	});
}

export async function exportExcel(sessionId: string, includeOutliers = false): Promise<SaveOutcome> {
	return saveExport({
		suggestedName: suggestedName('xlsx', { project: exportProject() }),
		filters: FILTERS.xlsx,
		defaultDir: get(outputPath),
		bytes: () => fetchExportBytes(`/export/excel/${sessionId}?include_outliers=${includeOutliers}`)
	});
}

export async function exportRois(sessionId: string, condition: string, baseName: string): Promise<SaveOutcome> {
	return saveExport({
		suggestedName: suggestedName('rois', { project: exportProject(), base: baseName }),
		filters: FILTERS.zip,
		defaultDir: get(outputPath),
		bytes: () => fetchExportBytes(`/export/rois/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}`)
	});
}

// ── Napari ───────────────────────────────────────────────

export async function launchNapari(
	sessionId: string,
	condition: string,
	baseName: string
): Promise<void> {
	await request('/napari/launch', {
		method: 'POST',
		body: JSON.stringify({ session_id: sessionId, condition, base_name: baseName })
	});
}

// ── Training ─────────────────────────────────────────────

export async function getTrainingData(
	sessionId: string
): Promise<{ pair_count: number; pairs: { key: string; condition: string; base_name: string; collected_at: number }[] }> {
	return request(`/training/data/${sessionId}`);
}

export async function collectTrainingPair(
	sessionId: string,
	condition: string,
	baseName: string
): Promise<{ success: boolean; pair_count: number }> {
	return request(`/training/data/${sessionId}/collect`, {
		method: 'POST',
		body: JSON.stringify({ condition, base_name: baseName })
	});
}

export async function removeTrainingPair(
	sessionId: string,
	condition: string,
	baseName: string
): Promise<{ success: boolean; pair_count: number }> {
	return request(`/training/data/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}`, {
		method: 'DELETE'
	});
}

export async function startFinetune(params: {
	session_id: string;
	base_model?: string;
	model_name?: string;
	n_epochs?: number;
	learning_rate?: number;
	batch_size?: number;
}): Promise<{ task_id: string }> {
	return request('/training/finetune', {
		method: 'POST',
		body: JSON.stringify(params)
	}, QUIET);
}

export async function getFinetuneStatus(taskId: string): Promise<{
	task_id: string;
	status: string;
	progress: number;
	message: string;
}> {
	return request(`/training/status/${taskId}`);
}

export async function listCustomModels(): Promise<{
	models: {
		name: string;
		path: string;
		base_model: string;
		n_training_images: number;
		created_at: number;
		final_loss?: number;
	}[];
}> {
	return request('/training/models');
}

// ── Health ───────────────────────────────────────────────

/** This engine's jobs, the GPU name and who holds the GPU (the status bar). */
export async function getSystemStatus(): Promise<SystemStatus> {
	return request<SystemStatus>('/system/status');
}

export async function healthCheck(): Promise<{ status: string; version: string }> {
	const res = await fetch(healthUrl());
	return res.json();
}

// ---- Video analytics ----

export interface VideoRunParams {
	mode?: 'static_roi' | 'tracked' | 'whole_field';
	condition?: string;
	baseline_mode?: 'fraction' | 'stim_frame' | 'auto';
	baseline_fraction?: number;
	stim_frame?: number | null;
	interval_s?: number | null;
	detrend?: boolean;
	event_threshold_sigma?: number;
	event_refractory_frames?: number;
	diameter?: number;
	projection?: 'max' | 'percentile' | 'std' | 'mean';
	projection_percentile?: number;
}

export async function runVideo(
	sessionId: string,
	params: VideoRunParams
): Promise<{ task_id: string }> {
	return request(`/video/run`, {
		method: 'POST',
		body: JSON.stringify({ session_id: sessionId, ...params })
	}, QUIET);
}

export async function getVideoSummary(sessionId: string): Promise<any> {
	return request(`/video/summary/${sessionId}`);
}

export async function getVideoTraces(sessionId: string, condition: string): Promise<any> {
	return request(`/video/traces/${sessionId}/${encodeURIComponent(condition)}`);
}

export async function parseDoses(sessionId: string): Promise<any> {
	return request(`/video/parse-doses/${sessionId}`);
}

export interface VideoTraceMatrix {
	frames: number[];
	time_s: (number | null)[] | null;
	cells: { cell_id: number; dff: (number | null)[] }[];
	mean: (number | null)[];
}

export async function getVideoTraceMatrix(
	sessionId: string, condition: string, baseName: string
): Promise<VideoTraceMatrix> {
	return request(`/video/trace-matrix/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}`);
}

export async function getVideoInfo(
	sessionId: string, condition: string, baseName: string
): Promise<{ n_frames: number; has_rois: boolean; n_cells: number }> {
	return request(`/video/info/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}`);
}

export async function getVideoRoiSummary(
	sessionId: string
): Promise<{ rois: { condition: string; image_set: string; n_cells: number }[] }> {
	return request(`/video/roi-summary/${sessionId}`);
}

// Plain URLs for <img src>, matching maskRenderUrl: images load without
// going through request(), so the browser can cache and stream them.
export function videoOverlayUrl(
	sessionId: string, condition: string, baseName: string,
	style: 'outline' | 'filled' = 'outline', bust = ''
): string {
	return apiUrl(`/video/overlay/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}?style=${style}&v=${bust}`);
}

/** mean / SEM / median of one response metric over RESPONDING cells. */
export interface MetricStat {
	n: number;
	mean: number | null;
	sem: number | null;
	median: number | null;
}

export type ResponseMetricKey =
	| 'latency_s' | 'latency_frames'
	| 'amplitude_dF_F0'
	| 'time_to_peak_from_stim_s' | 'time_to_peak_from_stim_frames'
	| 'fwhm_s' | 'fwhm_frames'
	| 'time_above_threshold_s' | 'time_above_threshold_frames'
	| 'n_oscillations' | 'oscillation_freq_per_min'
	| 'mean_interpeak_s' | 'mean_interpeak_frames';

export interface PopulationStats {
	n_cells: number;
	n_responders: number;
	pct_responders: number;
	response: Record<ResponseMetricKey, MetricStat>;
}

export interface PerVideoRow extends PopulationStats {
	condition: string;
	image_set: string;
	median_peak_dF_F0: number | null;
	median_peak_frame: number | null;
	median_auc: number | null;
}

export interface PerConditionRow extends PopulationStats {
	condition: string;
	n_videos: number;
}

export async function getVideoPerVideo(sessionId: string): Promise<{ videos: PerVideoRow[] }> {
	return request(`/video/per-video/${sessionId}`);
}

export async function getVideoPerCondition(
	sessionId: string
): Promise<{ conditions: PerConditionRow[] }> {
	return request(`/video/per-condition/${sessionId}`);
}

export interface MeanTrace {
	frames: number[];
	time_s: (number | null)[] | null;
	mean: (number | null)[];
	sem: (number | null)[];
	n_cells: number;
	stimulus_frame: number | null;
	cells: 'responders' | 'all';
}

/** Population-average dF/F0 for one video, or a whole condition when baseName is null. */
export async function getMeanTrace(
	sessionId: string, condition: string, baseName: string | null,
	cells: 'responders' | 'all' = 'responders'
): Promise<MeanTrace> {
	const q = new URLSearchParams({ cells });
	if (baseName) q.set('image_set', baseName);
	return request(`/video/mean-trace/${sessionId}/${encodeURIComponent(condition)}?${q}`);
}

export type VideoExportKind = 'summary' | 'per_video' | 'per_condition' | 'traces';

export function videoExportUrl(sessionId: string, kind: VideoExportKind): string {
	return apiUrl(`/video/export/${sessionId}?kind=${kind}`);
}

/** ZIP of every calculated table: per cell, per video, per condition, traces. */
export function videoExportAllUrl(sessionId: string): string {
	return apiUrl(`/video/export-all/${sessionId}`);
}

export type VideoHeat = 'none' | 'cell' | 'pixel';

export function videoFrameUrl(
	sessionId: string, condition: string, baseName: string,
	frame: number, overlay = true, bust = '', heat: VideoHeat = 'none'
): string {
	return apiUrl(`/video/frame/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}/${frame}?overlay=${overlay}&heat=${heat}&v=${bust}`);
}

export async function getActivityRange(
	sessionId: string, condition: string, baseName: string, mode: 'cell' | 'pixel'
): Promise<{ lo: number; hi: number; mode: string }> {
	return request(`/video/activity-range/${sessionId}/${encodeURIComponent(condition)}/${encodeURIComponent(baseName)}?mode=${mode}`);
}

// ---- SA-beta-gal analytics ----

export interface SABetaGalRunParams {
	condition?: string;
	white_percentile?: number;
	chromogen_index?: number;
	threshold?: number | null;
	min_area?: number;
	diameter?: number;
}

export async function runSABetaGal(
	sessionId: string,
	params: SABetaGalRunParams
): Promise<{ task_id: string }> {
	return request(`/sabetagal/run`, {
		method: 'POST',
		body: JSON.stringify({ session_id: sessionId, ...params })
	});
}

export async function getSABetaGalSummary(sessionId: string): Promise<any> {
	return request(`/sabetagal/summary/${sessionId}`);
}

export async function getSABetaGalResults(sessionId: string): Promise<any> {
	return request(`/sabetagal/results/${sessionId}`);
}

// ── Editor: cell flags (Task 9) ──────────────────────────

/** `GET /editor/{sid}/flags`: outlier and QC flags of one image's cells (desktop only). */
export interface CellFlagsResponse {
	/** The image has result rows. */
	quantified: boolean;
	/** Its masks were edited since it was quantified: no `qc_rejected` is reported. */
	stale: boolean;
	/** Cell id (a JSON key, so a string) -> `"outlier:<x>"` flags, or `["qc_rejected"]`. */
	flags: Record<string, string[]>;
	/** The project has results at all (an image without rows may have had every cell rejected by QC). */
	project_quantified: boolean;
	/** `"ctcf"`, `"other"` (results without CTCF columns: Nellie's alone) or null. */
	results_source?: string | null;
	/** The saved mask is newer than the results (or they cannot be dated): stale. */
	results_older_than_mask?: boolean;
}

/** A failure throws; its text is `apiErrorMessage(e)` (the engine's sentence). */
export async function getCellFlags(sessionId: string, condition: string, baseName: string): Promise<CellFlagsResponse> {
	const q = new URLSearchParams({ condition, base_name: baseName });
	return request(`/editor/${encodeURIComponent(sessionId)}/flags?${q}`, undefined, QUIET);
}
