import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import { authUser, type AuthUser } from '$stores/auth';
import { experimentPath } from '$stores/experiment';
import { _resetPersistedForTests, flushPersisted } from '$lib/shell/persist';
import {
	conditionOverrides,
	migrateLegacySegKeys,
	nellieSegParams,
	overridesFor,
	segParams
} from './segmentation';

const user = (username: string): AuthUser => ({ id: 1, username, email: `${username}@lab`, role: 'user', is_active: true });

beforeEach(() => {
	vi.useFakeTimers();
	localStorage.clear();
	_resetPersistedForTests();
	authUser.set(null);
	experimentPath.set(null);
});
afterEach(() => {
	flushPersisted();
	vi.useRealTimers();
	authUser.set(null);
	experimentPath.set(null);
});

describe('segmentation settings are kept per login and per project', () => {
	it('a diameter set in one project is not the default of another project or another login', () => {
		authUser.set(user('alice'));
		experimentPath.set('D:/data/project1');
		segParams.update((p) => ({ ...p, diameter: 30 }));
		conditionOverrides.set({ Control: { diameter: 45 } });
		nellieSegParams.update((p) => ({ ...p, enabled: true }));
		flushPersisted();

		experimentPath.set('D:/data/project2');
		expect(get(segParams).diameter).toBeNull();
		expect(get(conditionOverrides)).toEqual({});
		expect(get(nellieSegParams).enabled).toBe(false);

		authUser.set(user('bob'));
		experimentPath.set('D:/data/project1');
		expect(get(segParams).diameter).toBeNull();
		expect(get(conditionOverrides)).toEqual({});

		authUser.set(user('alice'));
		expect(get(segParams).diameter).toBe(30);
		expect(get(conditionOverrides)).toEqual({ Control: { diameter: 45 } });
		expect(get(nellieSegParams).enabled).toBe(true);
	});

	it('old saved settings fill in new fields from the defaults', () => {
		authUser.set(user('alice'));
		experimentPath.set('D:/data/p');
		segParams.set({ diameter: 12 } as never);
		expect(get(segParams).flow_threshold).toBe(0.4);
		expect(get(segParams).diameter).toBe(12);
	});

	it('the old unscoped keys are removed and not used', () => {
		localStorage.setItem('cellquant_seg_params', JSON.stringify({ diameter: 99 }));
		localStorage.setItem('cellquant_seg_overrides', JSON.stringify({ Control: { diameter: 99 } }));
		localStorage.setItem('cellquant_nellie_params', JSON.stringify({ enabled: true }));
		migrateLegacySegKeys();
		expect(localStorage.getItem('cellquant_seg_params')).toBeNull();
		expect(localStorage.getItem('cellquant_seg_overrides')).toBeNull();
		expect(localStorage.getItem('cellquant_nellie_params')).toBeNull();
		authUser.set(user('alice'));
		experimentPath.set('D:/data/p');
		expect(get(segParams).diameter).toBeNull();
	});

	it('only overrides for conditions in the open experiment are sent', () => {
		const sent = overridesFor(
			{ Control: { diameter: 30, min_size: undefined }, Gone: { diameter: 10 }, Empty: { flow_threshold: undefined } },
			['Control', 'Empty']
		);
		expect(sent).toEqual({ Control: { diameter: 30 } });
	});
});
