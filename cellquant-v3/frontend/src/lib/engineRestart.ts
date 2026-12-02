/**
 * The analysis engine keeps open folders in its own memory, so a restarted
 * engine (a crash and automatic restart, or Retry) knows none of them. When
 * the engine comes back Ready on a different address than the one the open
 * folder was scanned on, forget that folder and send the person to the
 * Experiment page to open it again. The folder path stays filled in there.
 *
 * The first Ready of the window's life only records the address.
 */

import { get } from 'svelte/store';
import { goto } from '$app/navigation';
import { engine } from '$api/base';
import { sessionId } from '$stores/session';
import {
	conditions,
	detection,
	selectedCondition,
	excludedConditions,
	excludedTiffs,
	excludedUndoStack,
	excludedReasons,
	setProjectAccess
} from '$stores/experiment';
import { showToast } from '$stores/toast';
import { resetSegState } from '$stores/segmentation';
import { resetNellieState } from '$stores/nellie';
import { quantRunning, quantTaskId } from '$stores/quantification';
import { trackTaskId } from '$stores/tracking';
import { videoTaskId } from '$stores/video';
import { sabetagalTaskId } from '$stores/sabetagal';
import { activeTaskId } from '$stores/progress';

export const ENGINE_RESTARTED_NOTICE =
	'The analysis engine restarted. Open your folder again to continue.';

function forgetOpenFolder(): void {
	sessionId.set(null);
	conditions.set([]);
	detection.set(null);
	selectedCondition.set(null);
	excludedConditions.set(new Set());
	excludedTiffs.set(new Set());
	excludedUndoStack.set([]);
	excludedReasons.set(new Map());
	setProjectAccess({});
	// Jobs that were running died with the engine: unstick their pages.
	resetSegState();
	resetNellieState();
	quantRunning.set(false);
	for (const id of [quantTaskId, trackTaskId, videoTaskId, sabetagalTaskId, activeTaskId]) id.set(null);
}

/** Start watching; returns a function that stops. */
export function watchEngineRestart(): () => void {
	let readyUrl: string | null = null;
	return engine.subscribe((e) => {
		if (e.state !== 'Ready' || !e.base_url) return;
		const previous = readyUrl;
		readyUrl = e.base_url;
		if (previous === null || previous === e.base_url) return;
		// Nothing open: nothing to lose, nothing to say.
		if (get(sessionId) === null) return;
		forgetOpenFolder();
		showToast(ENGINE_RESTARTED_NOTICE, 'info');
		void goto('/experiment');
	});
}
