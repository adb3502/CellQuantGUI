import { get } from 'svelte/store';
import { apiErrorMessage, scanExperiment } from '$api/client';
import { sessionId } from '$stores/session';
import {
	conditions, detection, experimentPath, outputPath, scanInProgress
} from '$stores/experiment';
import { showToast } from '$stores/toast';

/**
 * Scan the open folder again without leaving the current page: the engine
 * re-reads the project (a read-only window does not see the holder's later
 * edits until then) and the scan reports whether it is writable now. Channel
 * roles and exclusions stay as they are. The experiment page runs its own
 * fuller flow and does not use this.
 */
export async function rescanOpenProject(): Promise<void> {
	const folder = get(experimentPath);
	if (!folder || get(scanInProgress)) return;
	scanInProgress.set(true);
	try {
		const scan = await scanExperiment(folder, get(outputPath) ?? undefined);
		sessionId.set(scan.session_id);
		conditions.set(scan.conditions);
		detection.set(scan.detection ?? null);
		if (scan.output_path) outputPath.set(scan.output_path);
	} catch (e) {
		showToast(apiErrorMessage(e, 'Could not scan the folder'));
	} finally {
		scanInProgress.set(false);
	}
}
