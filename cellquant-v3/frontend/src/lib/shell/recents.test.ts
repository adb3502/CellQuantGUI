import { afterEach, describe, expect, it } from 'vitest';
import { get } from 'svelte/store';
import { addRecent, recents, removeRecent } from './recents';
import { anchorElement, getControl, registerControl, registeredControls } from './controls';

afterEach(() => {
	for (const r of get(recents)) removeRecent(r.path);
});

describe('recents', () => {
	it('addRecent keeps ten, newest first, and dedupes D:\\A and d:\\a', () => {
		for (let i = 0; i < 12; i++) addRecent(`D:\\Imaging\\exp ${i}`, new Date(2026, 0, 1, 0, i));
		let list = get(recents);
		expect(list).toHaveLength(10);
		expect(list[0].path).toBe('D:\\Imaging\\exp 11');
		expect(list[0].name).toBe('exp 11');
		expect(list.at(-1)!.path).toBe('D:\\Imaging\\exp 2');

		addRecent('D:\\A');
		addRecent('d:/a/');
		list = get(recents);
		expect(list.filter((r) => r.path.toLowerCase().replace(/[\\/]+$/, '').replace('/', '\\') === 'd:\\a')).toHaveLength(1);
		expect(list[0].path).toBe('d:/a/');
	});

	it('removeRecent drops a folder whatever its case', () => {
		addRecent('C:\\Saini Lab\\data');
		removeRecent('c:\\saini lab\\DATA');
		expect(get(recents)).toEqual([]);
	});
});

describe('control registry (the assistant seam)', () => {
	it('registers, replaces and unregisters a control by its knowledge-base id', () => {
		let v = 0.4;
		const off1 = registerControl('segmentation.flow_threshold', { get: () => v });
		const off2 = registerControl('segmentation.flow_threshold', { get: () => v, set: (x) => { v = x as number; } });
		off1(); // an old unregister does not remove the newer handle
		expect(registeredControls()).toContain('segmentation.flow_threshold');
		getControl('segmentation.flow_threshold')!.set!(0.6);
		expect(getControl('segmentation.flow_threshold')!.get!()).toBe(0.6);
		off2();
		expect(getControl('segmentation.flow_threshold')).toBeUndefined();
	});

	it('anchorElement finds the control inside its data-cq-control anchor', () => {
		document.body.innerHTML = '<div data-cq-control="segmentation.diameter"><label>D</label><input id="d"></div>';
		expect(anchorElement('segmentation.diameter')?.id).toBe('d');
		expect(anchorElement('segmentation.nothing')).toBeNull();
		document.body.innerHTML = '';
	});
});
