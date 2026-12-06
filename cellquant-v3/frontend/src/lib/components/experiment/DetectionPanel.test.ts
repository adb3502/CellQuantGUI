import { afterEach, describe, expect, it } from 'vitest';
import { flushSync, mount, unmount } from 'svelte';
import DetectionPanel from './DetectionPanel.svelte';

let app: ReturnType<typeof mount> | null = null;
let target: HTMLElement;

function render(output: string | null): HTMLElement {
	target = document.createElement('div');
	document.body.appendChild(target);
	app = mount(DetectionPanel, {
		target,
		props: {
			conditions: [],
			detection: null,
			channels: [],
			excludedConditions: new Set<string>(),
			excludedTiffs: new Set<string>(),
			activeSets: 6,
			totalSets: 6,
			activeTiffs: 18,
			totalTiffs: 18,
			output
		}
	});
	flushSync();
	return target;
}

afterEach(() => {
	if (app) unmount(app);
	app = null;
	target?.remove();
});

describe('DetectionPanel output row', () => {
	it('shows the whole output path, cut at its start so the folder name stays visible', () => {
		const path = 'C:\\Users\\lab\\Data\\CellQuant test dataset_output';
		const el = render(path).querySelector<HTMLElement>('[data-testid="setup-output"]')!;
		expect(el).not.toBeNull();
		expect(el.textContent).toBe(path);
		expect(el.title).toBe(path);
		expect(el.classList.contains('path-start')).toBe(true);
		// The path is isolated so the right-to-left cut does not reorder its characters.
		expect(el.querySelector('bdi')?.textContent).toBe(path);
	});

	it('shows a dash when there is no output folder', () => {
		const el = render(null);
		expect(el.querySelector('[data-testid="setup-output"]')).toBeNull();
		expect(el.textContent).toContain('Output');
	});
});
