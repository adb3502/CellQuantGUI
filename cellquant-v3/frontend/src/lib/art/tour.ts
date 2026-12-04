/**
 * The first-run tour: five steps through the analysis, each illustrated with a bundled
 * micrograph and its real Cellpose outlines. Shown once per login after the first sign-in;
 * Help > Take the tour (and the command palette) opens it again.
 */
import { get, writable, type Writable } from 'svelte/store';
import { persisted } from '$lib/shell/persist';
import { registerCommands } from '$lib/shell/commands';
import { PLATES } from './catalog';

export type TourStep = {
	id: string;
	title: string;
	body: string;
	art: string;
	motif: 'merge' | 'trace' | 'focus' | 'light' | 'static';
	/** The workspace this step is about (for the "Go there" link at the end). */
	href: string;
};

export const TOUR: readonly TourStep[] = [
	{
		id: 'setup',
		title: 'Set up: open a folder of TIFFs',
		body:
			'Each sub-folder is a condition. CellQuant groups the files of one field of view by the channel name in the file name (cell1_DAPI.tif, cell1_GFP.tif), then you say which channel shows nuclei and which ones to measure.',
		art: PLATES.setup,
		motif: 'merge',
		href: '/experiment'
	},
	{
		id: 'segment',
		title: 'Segment: outline every cell',
		body:
			'Cellpose draws an outline around each cell and each nucleus. Try the settings on one image, then run all of them. It uses the GPU when this computer has one.',
		art: PLATES.segment,
		motif: 'trace',
		href: '/segmentation'
	},
	{
		id: 'edit',
		title: 'Edit ROIs: fix what Cellpose got wrong',
		body:
			'Open any image in the editor to paint with the brush, erase, merge two cells into one or delete debris. Edits are saved with the masks and every later step uses them.',
		art: PLATES.edit,
		motif: 'focus',
		href: '/segmentation'
	},
	{
		id: 'quantify',
		title: 'Quantify: measure each cell',
		body:
			'For every cell and channel CellQuant measures the corrected total cell fluorescence (CTCF), with the image background subtracted, and flags outliers instead of dropping them.',
		art: PLATES.quantify,
		motif: 'light',
		href: '/quantification'
	},
	{
		id: 'results',
		title: 'Results: compare conditions',
		body:
			"One row per cell, sortable and filterable, with charts per condition. Export writes every cell's values to CSV or Excel.",
		art: PLATES.results,
		motif: 'static',
		href: '/results'
	}
];

/** Open state of the tour dialog. */
export const tourOpen: Writable<boolean> = writable(false);

/** Seen (finished or skipped) by this login. */
export const tourSeen = persisted<boolean>('tour.seen', false, {
	validate: (v): v is boolean => typeof v === 'boolean'
});

export function openTour(): void {
	tourOpen.set(true);
}

/** Close the tour and remember that this login has seen it. */
export function closeTour(): void {
	tourOpen.set(false);
	tourSeen.set(true);
}

/** First sign-in of a login: open the tour once. Returns whether it opened. */
export function offerTourOnce(): boolean {
	if (get(tourSeen) || get(tourOpen)) return false;
	tourOpen.set(true);
	return true;
}

export function registerTourCommands(): () => void {
	return registerCommands([{ id: 'help.tour', title: 'Take the tour', group: 'Help', run: openTour }]);
}
