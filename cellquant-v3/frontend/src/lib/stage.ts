import { STAGE_WAITING_GPU } from '$api/types';

const WAITING_PREFIX = 'Waiting for GPU';

/**
 * Whether a task is queued for the machine-wide GPU slot. Live progress carries
 * `stage`; the status endpoints that pages poll carry only `message`, so the
 * engine's fixed "Waiting for GPU ..." wording counts as well.
 */
export function isWaitingForGpu(task: { stage?: string | null; message?: string | null }): boolean {
	return task.stage === STAGE_WAITING_GPU || (task.message ?? '').startsWith(WAITING_PREFIX);
}
