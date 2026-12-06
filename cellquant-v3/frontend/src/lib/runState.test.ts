import { describe, expect, it } from 'vitest';
import { get } from 'svelte/store';
import { resetRunState } from './runState';
import { segTaskId, segResult, segCompletedImages, nuclearSegAvailable, segRunning } from '$stores/segmentation';
import { nellieTaskId, nellieSummary } from '$stores/nellie';
import { quantTaskId, quantRunning, quantSummary, qcSummary, qcFilterResults, resultsPage } from '$stores/quantification';

describe('resetRunState', () => {
	it('forgets every run of the previous experiment', () => {
		segTaskId.set('t1');
		segRunning.set(true);
		segResult.set({ n: 3 });
		segCompletedImages.set([{ condition: 'A', baseName: 'img1' }]);
		nuclearSegAvailable.set(true);
		nellieTaskId.set('n1');
		nellieSummary.set([{}]);
		quantTaskId.set('q1');
		quantRunning.set(true);
		quantSummary.set({} as never);
		qcSummary.set({} as never);
		qcFilterResults.set([{} as never]);
		resultsPage.set({} as never);

		resetRunState();

		expect(get(segTaskId)).toBeNull();
		expect(get(segRunning)).toBe(false);
		expect(get(segResult)).toBeNull();
		expect(get(segCompletedImages)).toEqual([]);
		expect(get(nuclearSegAvailable)).toBe(false);
		expect(get(nellieTaskId)).toBeNull();
		expect(get(nellieSummary)).toBeNull();
		expect(get(quantTaskId)).toBeNull();
		expect(get(quantRunning)).toBe(false);
		expect(get(quantSummary)).toBeNull();
		expect(get(qcSummary)).toBeNull();
		expect(get(qcFilterResults)).toEqual([]);
		expect(get(resultsPage)).toBeNull();
	});
});
