/**
 * The editor's mask kinds: Cells, Nuclei, Video ROIs and Tracked. Each kind
 * of an image is its own mask file, store, journal and save; switching kind
 * closes the open store (its edits are saved, or kept in its journal) and
 * opens the same image in the other kind.
 *
 * Deep links (`/editor?condition=&base=&kind=`) come from the app's own pages
 * (Video "Edit ROIs", Tracking "View masks") but are still checked: names
 * only, never paths, and they must name an image of the open project.
 */
import type { MaskKind, SaveState } from './protocol';

export type EditorKind = MaskKind;

/** Switcher order. */
export const EDITOR_KINDS: readonly EditorKind[] = ['cell', 'nuclear', 'video', 'tracked'];

export const KIND_LABELS: Readonly<Record<EditorKind, string>> = {
	cell: 'Cells',
	nuclear: 'Nuclei',
	video: 'Video ROIs',
	tracked: 'Tracked'
};

/** Shown while Video ROIs are open, before the first edit. */
export const VIDEO_ROI_NOTICE =
	'Video ROIs are drawn on the projection. An edit applies to the whole video: every frame is measured with these ROIs, and its traces are marked out of date until they are updated.';

export function isEditorKind(v: unknown): v is EditorKind {
	return typeof v === 'string' && (EDITOR_KINDS as readonly string[]).includes(v);
}

/** Longest condition or image name a link may carry. */
const MAX_NAME = 255;

/** A condition or image-set name: no path separators, drive colons, `..` or control characters. */
function isName(v: string | null): v is string {
	return (
		v !== null &&
		v.length > 0 &&
		v.length <= MAX_NAME &&
		// eslint-disable-next-line no-control-regex
		!/[\\/:\u0000-\u001f\u007f]/.test(v) &&
		!v.includes('..')
	);
}

/** `?condition=&base=&kind=` of an editor URL; `null` unless every part is valid. No `kind` means `cell`. */
export function parseEditorQuery(url: URL): { condition: string; base: string; kind: EditorKind } | null {
	const p = url.searchParams;
	const condition = p.get('condition');
	const base = p.get('base');
	const kind = p.get('kind') ?? 'cell';
	if (!isName(condition) || !isName(base) || !isEditorKind(kind)) return null;
	return { condition, base, kind };
}

/** The editor URL that opens `base` of `condition` in `kind`. */
export function editorHref(condition: string, base: string, kind: EditorKind): string {
	return `/editor?${new URLSearchParams({ condition, base, kind }).toString()}`;
}

export interface ProjectConditions {
	name: string;
	image_sets: { base_name: string }[];
}

export type DeepLink =
	| { ok: true; condition: string; base: string; kind: EditorKind }
	| { ok: false; message: string };

/** Check a parsed link against the open project: exactly that image, or a plain message. */
export function resolveDeepLink(
	q: { condition: string; base: string; kind: EditorKind } | null,
	conditions: readonly ProjectConditions[]
): DeepLink {
	if (!q) return { ok: false, message: 'This editor link is not valid.' };
	if (conditions.length === 0) return { ok: false, message: 'Open a project first: this editor link is for an image of a project.' };
	const cond = conditions.find((c) => c.name === q.condition);
	if (!cond) return { ok: false, message: `This project has no condition "${q.condition}".` };
	if (!cond.image_sets.some((s) => s.base_name === q.base)) {
		return { ok: false, message: `Condition "${q.condition}" has no image "${q.base}".` };
	}
	return { ok: true, ...q };
}

/** The switcher's buttons: every kind, in order; only `available` ones enabled. */
export function kindButtons(
	available: string[],
	current: EditorKind
): { kind: EditorKind; label: string; enabled: boolean; active: boolean }[] {
	return EDITOR_KINDS.map((kind) => ({
		kind,
		label: KIND_LABELS[kind],
		enabled: available.includes(kind),
		active: kind === current
	}));
}

/** The next (`dir` 1) or previous (-1) available kind after `current`, round the end; `null` when there is none other. */
export function stepKind(available: string[], current: EditorKind, dir: 1 | -1): EditorKind | null {
	const n = EDITOR_KINDS.length;
	const at = EDITOR_KINDS.indexOf(current);
	for (let i = 1; i < n; i++) {
		const k = EDITOR_KINDS[(at + dir * i + n * n) % n];
		if (available.includes(k)) return k;
	}
	return null;
}

/**
 * What the status area says about the kind just left (its store closes and
 * saves in the background, as when leaving an image), or `null` once its
 * edits are on disk. Switching never waits for that save.
 */
export function switchNotice(label: string, state: SaveState | undefined): string | null {
	switch (state) {
		case 'dirty':
		case 'saving':
			return `${label}: saving your edits…`;
		case 'error':
			return `${label}: not saved yet. Your edits are kept in the edit journal and saving is retried; they are offered again when you open ${label}.`;
		case 'conflict':
			return `${label}: the mask changed on disk. Your edits are kept; open ${label} again to choose what to keep.`;
		default:
			return null;
	}
}
