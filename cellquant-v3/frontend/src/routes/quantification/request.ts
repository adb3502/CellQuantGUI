/**
 * The quantification request, built in one place for both ways of running it:
 * the Quantification page's Run and the Segmentation page's "Run Quantification After".
 */
import type { ChannelRole, QCFilterParams } from '$api/types';

/** The channel-table columns Nucleus / Cytoplasm need nuclei, found on the nuclear channel. */
export const NO_NUCLEAR_CHANNEL_REASON =
	'Needs a nuclear channel (a DNA stain such as DAPI or Hoechst): set the role of one channel to Nuclear.';

/**
 * Why the Nucleus / Cytoplasm columns cannot be used, or null when they can:
 * they need a nuclear channel that is not excluded.
 */
export function regionColumnsBlocked(roles: ChannelRole[]): string | null {
	return roles.some((r) => r.role === 'nuclear' && !r.excluded) ? null : NO_NUCLEAR_CHANNEL_REASON;
}

/**
 * Which channels to quantify, under which names, which of them get the
 * mitochondrial (nuclear-signal) correction, and which are also measured
 * inside the nucleus / in the cytoplasm: all from the channel table of the
 * Experiment page. Without a channel table, the scan's suggested markers are
 * quantified, none is corrected and no region is measured.
 */
export function quantChannels(
	roles: ChannelRole[],
	suggestedMarkers: string[] = []
): {
	marker_suffixes: string[];
	marker_names: string[];
	mitochondrial_markers: string[];
	nuclear_quant_markers: string[];
	cyto_quant_markers: string[];
} {
	const quantified = roles.filter((r) => r.quantify && !r.excluded);
	if (quantified.length === 0) {
		return {
			marker_suffixes: [...suggestedMarkers], marker_names: [...suggestedMarkers], mitochondrial_markers: [],
			nuclear_quant_markers: [], cyto_quant_markers: []
		};
	}
	const name = (r: ChannelRole) => r.name || r.suffix;
	// A region needs nuclei: without a nuclear channel nothing is asked for (the boxes are disabled).
	const regions = regionColumnsBlocked(roles) === null;
	return {
		marker_suffixes: quantified.map((r) => r.suffix),
		marker_names: quantified.map(name),
		// Must be the same names as marker_names: the engine matches them by name.
		mitochondrial_markers: quantified.filter((r) => r.isMitochondrial).map(name),
		nuclear_quant_markers: regions ? quantified.filter((r) => r.isNuclearQuant).map(name) : [],
		cyto_quant_markers: regions ? quantified.filter((r) => r.isCytoQuant).map(name) : []
	};
}

/**
 * Everything both Run buttons take from shared settings: the channels (see
 * quantChannels) and the GPU choice, which is the Segmentation page's
 * "Use GPU" box (it decides whether the nuclei pass for the mitochondrial
 * correction runs on the GPU).
 */
export function quantRunChoices(
	roles: ChannelRole[],
	suggestedMarkers: string[],
	useGpu: boolean
): ReturnType<typeof quantChannels> & { use_gpu: boolean; background_scope: 'all_objects' } {
	// Background is measured away from every segmented object, kept or removed.
	return { ...quantChannels(roles, suggestedMarkers), use_gpu: useGpu, background_scope: 'all_objects' };
}

/** What the QC Filters panel shows: a checkbox and a value per filter. */
export interface QCSettings {
	enabled: boolean;
	removeBorder: boolean;
	filterArea: boolean;
	areaIqrFactor: number;
	filterSolidity: boolean;
	minSolidity: number;
	filterEccentricity: boolean;
	maxEccentricity: number;
	filterCircularity: boolean;
	minCircularity: number;
	filterAspectRatio: boolean;
	maxAspectRatio: number;
}

/** The panel's starting state: border removal only, every shape filter unticked. */
export const DEFAULT_QC_SETTINGS: QCSettings = {
	enabled: true,
	removeBorder: true,
	filterArea: false,
	areaIqrFactor: 1.5,
	filterSolidity: false,
	minSolidity: 0.8,
	filterEccentricity: false,
	maxEccentricity: 0.9,
	filterCircularity: false,
	minCircularity: 0.4,
	filterAspectRatio: false,
	maxAspectRatio: 3.0
};

/**
 * The QC part of the request. Every value is sent as shown; whether a filter
 * applies is carried by its checkbox (use_*), never by a special value.
 */
export function qcFilterRequest(s: QCSettings): QCFilterParams {
	return {
		enabled: s.enabled,
		remove_border_objects: s.removeBorder,
		min_area: null,
		max_area: null,
		area_iqr_factor: s.areaIqrFactor,
		use_area_iqr: s.filterArea,
		min_solidity: s.minSolidity,
		use_solidity: s.filterSolidity,
		max_eccentricity: s.maxEccentricity,
		use_eccentricity: s.filterEccentricity,
		min_circularity: s.minCircularity,
		use_circularity: s.filterCircularity,
		max_aspect_ratio: s.maxAspectRatio,
		use_aspect_ratio: s.filterAspectRatio
	};
}
