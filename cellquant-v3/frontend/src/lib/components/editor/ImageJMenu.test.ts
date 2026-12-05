import { flushSync, mount, tick, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo } from '$lib/editor/protocol';

const { pickFile, showToast, chooseFiji, fijiStatus } = vi.hoisted(() => ({
	pickFile: vi.fn(),
	showToast: vi.fn(),
	chooseFiji: vi.fn(),
	fijiStatus: vi.fn()
}));
vi.mock('$lib/desktop', () => ({ pickFile }));
vi.mock('$stores/toast', () => ({ showToast }));
vi.mock('$lib/editor/core', () => ({
	pickExact: vi.fn(),
	save: vi.fn(),
	onSaveEvent: vi.fn(async () => () => {}),
	chooseFiji,
	fijiStatus
}));
vi.mock('$api/client', () => ({ writeRoiset: vi.fn(), apiErrorMessage: () => 'x' }));

import ImageJMenu from './ImageJMenu.svelte';
import { LEGACY_FIJI_PATH_KEY, roisetStatus } from '$lib/editor/imagej';
import { closeEditor, editor, setOpened } from '$lib/editor/state';

const info = (): OpenInfo => ({
	handle: 3,
	width: 600,
	height: 400,
	tile: 512,
	levels: 1,
	channels: [],
	editable: true,
	view_only_reason: null,
	available_kinds: ['cell'],
	kind: 'cell',
	preview: false,
	cells_ready: true,
	recovered_edits: 0,
	journal_notice: null
});

const settle = async () => {
	for (let i = 0; i < 6; i++) await tick();
	flushSync();
};

describe('ImageJMenu', () => {
	let target: HTMLElement;
	let component: Record<string, unknown> | null = null;
	const onImport = vi.fn();
	const onPreview = vi.fn();
	const onWriteRoiset = vi.fn();
	const onOpenInFiji = vi.fn();

	const mountMenu = (disabled = false) => {
		component = mount(ImageJMenu, { target, props: { onPreview, onImport, onWriteRoiset, onOpenInFiji, disabled } });
		flushSync();
	};
	const trigger = () => target.querySelector<HTMLButtonElement>('button[aria-haspopup]')!;
	const button = (label: string) =>
		[...target.querySelectorAll<HTMLButtonElement>('.run')].find((b) => b.textContent?.trim() === label);
	const openMenu = () => {
		trigger().click();
		flushSync();
	};

	beforeEach(() => {
		target = document.createElement('div');
		document.body.append(target);
		for (const f of [pickFile, showToast, onPreview, onImport, onWriteRoiset, onOpenInFiji, chooseFiji, fijiStatus]) f.mockReset();
		fijiStatus.mockResolvedValue({ path: null, how: null });
		localStorage.removeItem(LEGACY_FIJI_PATH_KEY);
		roisetStatus.set(null);
		setOpened(info());
	});
	afterEach(() => {
		if (component) unmount(component);
		component = null;
		target.remove();
		closeEditor();
	});

	const preview = (over: Record<string, unknown> = {}) => ({
		token: 7,
		mode: 'add',
		file: 'RoiSet.zip',
		lines: ['3 cells come back exactly as CellQuant wrote them and stay as they are', '1 ROIs become new cells (x)'],
		summary: { n_rois: 4, n_unchanged: 3, n_changed: 0, n_new: 1, n_removed: 0, n_losing: 0, n_skipped: 0, off_plane: 0, overlapped: 0 },
		...over
	});

	it('shows what a chosen import would do and applies it only when confirmed', async () => {
		mountMenu();
		openMenu();
		expect(trigger().getAttribute('aria-expanded')).toBe('true');
		pickFile.mockResolvedValueOnce('C:\\Saini Lab\\fiji out\\RoiSet.zip');
		button('Import ROIs…')!.click();
		await settle();
		expect(pickFile).toHaveBeenCalledWith({ title: 'Import ImageJ ROIs', filters: [{ name: 'ImageJ ROIs (.roi, RoiSet .zip)', extensions: ['roi', 'zip'] }] });
		expect(target.textContent).toContain('RoiSet.zip');
		onPreview.mockResolvedValueOnce(preview());
		button('Add to the cells')!.click();
		await settle();
		expect(onPreview).toHaveBeenCalledWith('C:\\Saini Lab\\fiji out\\RoiSet.zip', 'add');
		expect(onImport).not.toHaveBeenCalled();
		const summary = target.querySelector('.summary')!.textContent!;
		expect(summary).toContain('3 cells come back exactly as CellQuant wrote them');
		expect(summary).toContain('1 ROIs become new cells');
		button('Import')!.click();
		flushSync();
		expect(onImport).toHaveBeenCalledWith(7);
		expect(target.querySelector('#imagej-menu-panel')).toBeNull();
	});

	it('Replace says how many existing cells lose pixels before it is confirmed; Cancel applies nothing', async () => {
		mountMenu();
		openMenu();
		pickFile.mockResolvedValueOnce('C:\\x\\one.roi');
		button('Import ROIs…')!.click();
		await settle();
		onPreview.mockResolvedValueOnce(preview({ mode: 'replace', lines: ['2 cells have no ROI in the file and are removed (cells 4, 5)'],
			summary: { ...preview().summary, n_removed: 2, n_losing: 3 } }));
		button('Replace the cells')!.click();
		await settle();
		expect(onPreview).toHaveBeenLastCalledWith('C:\\x\\one.roi', 'replace');
		expect(target.querySelector('[role=alert]')?.textContent).toContain('3 existing cells lose pixels');
		button('Cancel')!.click();
		flushSync();
		expect(onImport).not.toHaveBeenCalled();
		expect(button('Import ROIs…')).toBeDefined();
		// A refused preview (said by the canvas) goes back to the menu.
		pickFile.mockResolvedValueOnce('C:\\x\\one.roi');
		button('Import ROIs…')!.click();
		await settle();
		onPreview.mockResolvedValueOnce(null);
		button('Add to the cells')!.click();
		await settle();
		expect(button('Import ROIs…')).toBeDefined();
		expect(onImport).not.toHaveBeenCalled();
	});

	it('does nothing when the file dialog is cancelled, and Cancel goes back', async () => {
		mountMenu();
		openMenu();
		pickFile.mockResolvedValueOnce(null);
		button('Import ROIs…')!.click();
		await settle();
		expect(button('Replace the cells')).toBeUndefined();
		pickFile.mockResolvedValueOnce('C:\\x\\a.zip');
		button('Import ROIs…')!.click();
		await settle();
		button('Cancel')!.click();
		flushSync();
		expect(button('Import ROIs…')).toBeDefined();
		expect(onImport).not.toHaveBeenCalled();
	});

	it('starts Fiji without naming a program, and shows the one the desktop app keeps', async () => {
		fijiStatus.mockResolvedValue({ path: 'C:\\Users\\Saini Lab\\Downloads\\Fiji\\fiji-windows-x64.exe', how: 'chosen' });
		mountMenu();
		openMenu();
		await settle();
		expect(target.querySelector('.fiji-program')?.textContent).toContain(
			'CellQuant will start the program you chose: C:\\Users\\Saini Lab\\Downloads\\Fiji\\fiji-windows-x64.exe'
		);
		onOpenInFiji.mockResolvedValueOnce(undefined);
		button('Open in Fiji')!.click();
		await settle();
		expect(onOpenInFiji).toHaveBeenCalledWith();
		expect(pickFile).not.toHaveBeenCalled();
		expect(chooseFiji).not.toHaveBeenCalled();
		expect(showToast).toHaveBeenLastCalledWith('Opening in Fiji: the image, with its cells in the ROI Manager', 'info');
	});

	it('when Fiji is not found, asks the person to choose it and starts it once chosen', async () => {
		mountMenu();
		openMenu();
		await settle();
		expect(target.querySelector('.fiji-program')?.textContent).toContain('No Fiji chosen yet');
		onOpenInFiji
			.mockRejectedValueOnce({ kind: 'NotFound', message: 'Fiji was not found. Use Choose Fiji\u2026' })
			.mockResolvedValueOnce(undefined);
		button('Open in Fiji')!.click();
		await settle();
		expect(target.querySelector('[role="alert"]')?.textContent).toBe('Fiji was not found. Use Choose Fiji\u2026');
		expect(chooseFiji).not.toHaveBeenCalled();
		chooseFiji.mockResolvedValueOnce({ path: 'C:\\Tools\\Fiji.app\\fiji-windows-x64.exe', how: 'chosen' });
		button('Choose Fiji\u2026')!.click();
		await settle();
		expect(chooseFiji).toHaveBeenCalledWith();
		expect(onOpenInFiji).toHaveBeenCalledTimes(2);
		expect(pickFile).not.toHaveBeenCalled();
		expect(localStorage.getItem('cq.fijiPath')).toBeNull();
		expect(showToast).toHaveBeenLastCalledWith('Opening in Fiji: the image, with its cells in the ROI Manager', 'info');
	});

	it('a refused or cancelled choice starts nothing', async () => {
		mountMenu();
		openMenu();
		onOpenInFiji.mockRejectedValueOnce({ kind: 'Invalid', message: 'C:\\x\\fiji.exe cannot be used as Fiji: it is on a network share' });
		button('Open in Fiji')!.click();
		await settle();
		expect(target.querySelector('[role="alert"]')?.textContent).toContain('network share');
		chooseFiji.mockResolvedValueOnce(null);
		button('Choose Fiji\u2026')!.click();
		await settle();
		expect(onOpenInFiji).toHaveBeenCalledTimes(1);
		chooseFiji.mockRejectedValueOnce({ kind: 'Invalid', message: 'D:\\fiji.exe cannot be used as Fiji: it is not on a fixed local drive' });
		button('Choose Fiji\u2026')!.click();
		await settle();
		expect(target.querySelector('[role="alert"]')?.textContent).toContain('fixed local drive');
		expect(onOpenInFiji).toHaveBeenCalledTimes(1);
	});

	it('Choose Fiji from the menu only chooses', async () => {
		mountMenu();
		openMenu();
		chooseFiji.mockResolvedValueOnce({ path: 'C:\\Fiji\\ImageJ-win64.exe', how: 'chosen' });
		button('Choose Fiji\u2026')!.click();
		await settle();
		expect(onOpenInFiji).not.toHaveBeenCalled();
		expect(target.querySelector('.fiji-program')?.textContent).toContain('C:\\Fiji\\ImageJ-win64.exe');
	});

	it('removes the program path older versions kept in the webview', () => {
		localStorage.setItem('cq.fijiPath', 'C:\\Fiji\\ImageJ-win64.exe');
		mountMenu();
		expect(localStorage.getItem('cq.fijiPath')).toBeNull();
	});

	it('a declined confirmation of a changed program is shown, not asked again', async () => {
		mountMenu();
		openMenu();
		onOpenInFiji.mockRejectedValueOnce({ kind: 'Invalid', message: 'Fiji was not started: its program changed since you chose it' });
		button('Open in Fiji')!.click();
		await settle();
		expect(showToast).toHaveBeenCalledWith('Could not open in Fiji: Fiji was not started: its program changed since you chose it', 'error');
		expect(target.querySelector('[role="alert"]')).toBeNull();
	});

	it('shows other failures without asking for Fiji', async () => {
		mountMenu();
		openMenu();
		onOpenInFiji.mockRejectedValueOnce({ kind: 'Conflict', message: 'The mask changed on disk' });
		button('Open in Fiji')!.click();
		await settle();
		expect(pickFile).not.toHaveBeenCalled();
		expect(chooseFiji).not.toHaveBeenCalled();
		expect(showToast).toHaveBeenCalledWith('Could not open in Fiji: The mask changed on disk', 'error');
	});

	it('writes the RoiSet on demand and shows RoiSet problems', async () => {
		mountMenu();
		openMenu();
		button('Write RoiSet')!.click();
		await settle();
		expect(onWriteRoiset).toHaveBeenCalledTimes(1);
		roisetStatus.set('RoiSet of c/A1 not written: disk full');
		flushSync();
		expect(target.querySelector('[role="status"]')?.textContent).toBe('RoiSet of c/A1 not written: disk full');
	});

	it('is off for a view-only image and while an operation runs', () => {
		mountMenu(true);
		expect(trigger().disabled).toBe(true);
		unmount(component!);
		mountMenu();
		editor.update((s) => ({ ...s, opRunning: 'import' }));
		openMenu();
		expect(button('Import ROIs…')!.disabled).toBe(true);
		expect(button('Open in Fiji')!.disabled).toBe(true);
	});

	it('closes on a press outside it (on the image), as the Mask menu does, and stays open for a press inside', () => {
		mountMenu();
		openMenu();
		target.querySelector('#imagej-menu-panel')!.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
		flushSync();
		expect(target.querySelector('#imagej-menu-panel')).not.toBeNull();
		const canvas = document.createElement('canvas');
		document.body.appendChild(canvas);
		canvas.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
		flushSync();
		expect(target.querySelector('#imagej-menu-panel')).toBeNull();
		canvas.remove();
	});

	it('closes on Escape and returns focus to its button', () => {
		mountMenu();
		openMenu();
		target.querySelector('#imagej-menu-panel')!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
		flushSync();
		expect(target.querySelector('#imagej-menu-panel')).toBeNull();
		expect(document.activeElement).toBe(trigger());
	});
});
