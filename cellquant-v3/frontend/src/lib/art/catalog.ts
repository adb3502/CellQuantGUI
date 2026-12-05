/**
 * The bundled micrographs (frontend/static/art) and their Cellpose outlines (./data).
 * Both are generated once by scripts/art/export_art.py; see static/art/CREDITS.md.
 * Everything here is local: images are static files, outlines are bundled JSON.
 */
import raw from './catalog.json';

export type ArtChannel = {
	/** The dye or label, as the image's author names it. */
	stain: string;
	/** What it marks: Nuclei, F-actin, Mitochondria... */
	structure: string;
	/** The colour this channel has in the image (used for legends, never as decoration). */
	colour: string;
	/** A WebP holding only this channel, for split and merge. */
	layer: string | null;
};

export type ArtImage = {
	id: string;
	title: string;
	author: string;
	licence: string;
	licenceUrl: string;
	source: string;
	notes: string;
	/** Size of the segmented working copy; outlines are in these pixels. */
	w: number;
	h: number;
	/** Micrometres per working-copy pixel, when the original carried a scale bar. */
	umPerPx: number | null;
	channels: ArtChannel[];
	cells: number;
	nuclei: number;
};

export type Cell = {
	/** Cell outline, SVG path data. */
	d: string;
	/** Nucleus outline, when Cellpose found one inside this cell. */
	n: string | null;
	/** Centroid (x, y). */
	c: [number, number];
	/** Area in pixels. */
	a: number;
	/** Touches the image border. */
	edge: boolean;
};

export type Outlines = { id: string; w: number; h: number; cells: Cell[] };

export const ART: readonly ArtImage[] = raw as ArtImage[];

/** Which micrograph each screen shows. Launch and sign-in share one so the drawing carries on. */
export const PLATES = {
	launch: 'osteosarcoma',
	setup: 'bpae-rod-2',
	segment: 'bpae-rod-3',
	edit: 'bpae-rod-1',
	quantify: 'osteosarcoma',
	results: 'muntjac'
} as const;

export function artImage(id: string): ArtImage {
	const a = ART.find((x) => x.id === id);
	if (!a) throw new Error(`Unknown art image: ${id}`);
	return a;
}

/** The merged image's URL (a static file, served by the app itself). */
export const artSrc = (id: string) => `/art/${id}.webp`;
export const layerSrc = (file: string) => `/art/${file}`;

// Outlines load with their screen (one chunk per image), never over the network.
const loaders = import.meta.glob<Outlines>('./data/*.json', { import: 'default' });

const cache = new Map<string, Outlines>();

// The launch plate's outlines are in the first bundle, so the start screen never waits for them.
const eager = import.meta.glob<Outlines>('./data/osteosarcoma.json', { eager: true, import: 'default' });
for (const o of Object.values(eager)) cache.set(o.id, o);

export async function loadOutlines(id: string): Promise<Outlines> {
	const hit = cache.get(id);
	if (hit) return hit;
	const load = loaders[`./data/${id}.json`];
	if (!load) throw new Error(`No outlines for ${id}`);
	const o = await load();
	cache.set(id, o);
	return o;
}

/** For screens that must paint at once (launch, sign-in): hand over already-imported outlines. */
export function primeOutlines(o: Outlines): void {
	cache.set(o.id, o);
}

export function cachedOutlines(id: string): Outlines | undefined {
	return cache.get(id);
}

/** A short plain caption line: "Nuclei (DAPI), F-actin (phalloidin)". */
export function channelLine(a: ArtImage): string {
	return a.channels.map((c) => `${c.structure} (${c.stain})`).join(', ');
}

/** A scale bar that is a round length and about `target` screen pixels long. */
export function scaleBar(umPerPx: number, screenPxPerImagePx: number, target = 90): { um: number; px: number } {
	const umPerScreenPx = umPerPx / screenPxPerImagePx;
	const want = target * umPerScreenPx;
	const steps = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500];
	const um = steps.reduce((best, s) => (Math.abs(s - want) < Math.abs(best - want) ? s : best), steps[0]);
	return { um, px: um / umPerScreenPx };
}
