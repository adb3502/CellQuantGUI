/**
 * Run state that belongs to one open experiment: segmentation, Nellie and quantification task
 * ids, their results and summaries. Opening another folder, Close experiment and an engine
 * restart all call `resetRunState()`, so a page never shows the previous experiment's run as
 * if it were the current one.
 */
import { resetSegState } from '$stores/segmentation';
import { nellieColumns, nellieSummary, resetNellieState } from '$stores/nellie';
import {
	qcFilterResults,
	qcSummary,
	quantRunning,
	quantSummary,
	quantTaskId,
	resultsPage
} from '$stores/quantification';

export function resetRunState(): void {
	resetSegState();
	resetNellieState();
	nellieSummary.set(null);
	nellieColumns.set([]);
	quantRunning.set(false);
	quantTaskId.set(null);
	quantSummary.set(null);
	qcSummary.set(null);
	qcFilterResults.set([]);
	resultsPage.set(null);
}
