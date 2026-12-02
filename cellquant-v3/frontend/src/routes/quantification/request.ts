/**
 * The quantification request, built in one place for both ways of running it:
 * the Quantification page's Run and the Segmentation page's "Run Quantification After".
 */
import type { QCFilterParams } from '$api/types';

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
