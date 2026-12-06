import { get, writable, type Writable } from 'svelte/store';
import type { SegmentationParams, SegmentationStatus } from '$api/types';
import { persisted } from '$lib/shell/persist';
import { experimentPath } from '$stores/experiment';

/** Keys older builds used. They were shared by every login and every project. */
const LEGACY_KEYS = ['cellquant_seg_params', 'cellquant_seg_overrides', 'cellquant_nellie_params'];

/** Remove the old unscoped settings once; they are not carried over, since nobody can say whose they were. */
export function migrateLegacySegKeys(): void {
	try {
		for (const k of LEGACY_KEYS) localStorage.removeItem(k);
	} catch {
		// storage unavailable: nothing to remove
	}
}
migrateLegacySegKeys();

/** Short stable id for a project path (FNV-1a), so a key stays short and free of separators. */
function projectId(path: string | null): string {
	if (!path) return 'none';
	let h = 0x811c9dc5;
	for (let i = 0; i < path.length; i++) {
		h ^= path.charCodeAt(i);
		h = Math.imul(h, 0x01000193);
	}
	return (h >>> 0).toString(16).padStart(8, '0');
}

const isObject = (v: unknown): v is Record<string, unknown> =>
	typeof v === 'object' && v !== null && !Array.isArray(v);

/**
 * A setting remembered per login (through `persisted`) and per open project: it follows
 * `experimentPath`, so opening another folder shows that folder's own settings.
 */
function projectPersisted<T extends object>(name: string, defaults: T, merge: boolean): Writable<T> {
	const stores = new Map<string, Writable<T>>();
	const fill = (v: T): T => (merge ? { ...defaults, ...v } : v);
	const storeFor = (path: string | null) => {
		const key = `seg.${name}.${projectId(path)}`;
		let s = stores.get(key);
		if (!s) {
			s = persisted<T>(key, defaults, { scope: 'login', validate: (v): v is T => isObject(v) });
			stores.set(key, s);
		}
		return s;
	};
	const out = writable<T>(defaults, (set) => {
		let stopInner: (() => void) | null = null;
		const stopPath = experimentPath.subscribe((path) => {
			stopInner?.();
			stopInner = storeFor(path).subscribe((v) => set(fill(v)));
		});
		return () => {
			stopPath();
			stopInner?.();
		};
	});
	const current = () => storeFor(get(experimentPath));
	return {
		subscribe: out.subscribe,
		set: (v) => current().set(fill(v)),
		update: (fn) => current().set(fill(fn(get(out))))
	};
}

const defaultSegParams: SegmentationParams = {
	model_type: 'cpsam',
	diameter: null,
	flow_threshold: 0.4,
	cellprob_threshold: 0.0,
	min_size: 15,
	channels: [0, 0],
	use_gpu: true,
	batch_size: 4,
};

export interface NellieSegParams {
	enabled: boolean;
	channel_suffix: string;
	device: string;
	remove_edges: boolean;
	otsu_thresh_intensity: boolean;
	low_memory: boolean;
	include_organelle: boolean;
	include_branch: boolean;
	pixel_size_xy: string;
	pixel_size_z: string;
	time_interval: string;
}

const defaultNellieParams: NellieSegParams = {
	enabled: false,
	channel_suffix: '',
	device: 'auto',
	remove_edges: false,
	otsu_thresh_intensity: false,
	low_memory: false,
	include_organelle: true,
	include_branch: true,
	pixel_size_xy: '',
	pixel_size_z: '',
	time_interval: '',
};

export const nellieSegParams = projectPersisted<NellieSegParams>('nellie', defaultNellieParams, true);

export const segParams = projectPersisted<SegmentationParams>('params', defaultSegParams, true);

/** Per-condition parameter overrides. Keys are condition names.
 *  Only non-null fields override the global defaults. */
export interface ConditionSegOverride {
	diameter?: number | null;
	flow_threshold?: number;
	cellprob_threshold?: number;
	min_size?: number;
	segmentation_suffixes?: string[] | null;
	model_type?: string;
	pre_smooth_sigma?: number | null;
}

export const conditionOverrides = projectPersisted<Record<string, ConditionSegOverride>>('overrides', {}, false);

/**
 * The overrides a run sends: only conditions of the open experiment, and only the fields that
 * are set. An override left from a condition the experiment does not have is never sent.
 */
export function overridesFor(
	all: Record<string, ConditionSegOverride>,
	present: readonly string[]
): Record<string, Record<string, unknown>> {
	const keep = new Set(present);
	const out: Record<string, Record<string, unknown>> = {};
	for (const [name, ov] of Object.entries(all)) {
		if (!keep.has(name)) continue;
		const filtered = Object.fromEntries(Object.entries(ov).filter(([, v]) => v !== undefined && v !== null));
		if (Object.keys(filtered).length > 0) out[name] = filtered;
	}
	return out;
}

export const segStatus = writable<SegmentationStatus | null>(null);
export const segTaskId = writable<string | null>(null);

// ── Runtime state (persists across tab navigation) ──

export interface CompletedImage {
	condition: string;
	baseName: string;
}

export const segRunning = writable(false);
export const segProgress = writable(0);
export const segMessage = writable('');
/** `waiting_gpu` while the task is queued for the GPU. */
export const segStage = writable('');
export const segWsStatus = writable('pending');
export const segElapsed = writable(0);
export const segResult = writable<Record<string, unknown> | null>(null);
export const segLogs = writable<string[]>([]);
export const segCompletedImages = writable<CompletedImage[]>([]);
export const nuclearSegAvailable = writable(false);

// Nellie runtime state (persists across tab navigation)
export const nellieTaskId = writable<string | null>(null);
export const nellieRunning = writable(false);
export const nellieProgress = writable(0);
export const nellieMessage = writable('');
export const nellieStatus = writable('pending');
export const nellieStage = writable('');
export const nellieResult = writable<Record<string, unknown> | null>(null);

/** Reset all runtime state for a new run */
export function resetSegState() {
	segRunning.set(false);
	segProgress.set(0);
	segMessage.set('');
	segWsStatus.set('pending');
	segStage.set('');
	segElapsed.set(0);
	segResult.set(null);
	segLogs.set([]);
	segCompletedImages.set([]);
	segTaskId.set(null);
	nuclearSegAvailable.set(false);
	nellieTaskId.set(null);
	nellieRunning.set(false);
	nellieProgress.set(0);
	nellieMessage.set('');
	nellieStatus.set('pending');
	nellieStage.set('');
	nellieResult.set(null);
}
