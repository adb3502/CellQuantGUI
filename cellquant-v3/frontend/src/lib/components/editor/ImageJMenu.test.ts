import { flushSync, mount, tick, unmount } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { OpenInfo } from '$lib/editor/protocol';

const { pickFile, showToast } = vi.hoisted(() => ({ pickFile: vi.fn(), showToast: vi.fn() }));
vi.mock('$lib/desktop', () => ({ pickFile }));
vi.mock('$stores/toast', () => ({ showToast }));
vi.mock('$lib/editor/core', () => ({ pickExact: vi.fn(), save: vi.fn(), onSaveEvent: vi.fn(async () => () => {}) }));
vi.mock('$api/client', () => ({ writeRoiset: vi.fn(), apiErrorMessage: () => 'x' }));

import ImageJMenu from './ImageJMenu.svelte';
import { FIJI_PATH_KEY, roisetStatus } from '$lib/editor/imagej';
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
	const onWriteRoiset = vi.fn();
	const onOpenInFiji = vi.fn();

	const mountMenu = (disabled = false) => {
		component = mount(ImageJMenu, { target, props: { onImport, onWriteRoiset, onOpenInFiji, disabled } });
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
		for (const f of [pickFile, showToast, onImport, onWriteRoiset, onOpenInFiji]) f.mockReset();
		localStorage.removeItem(FIJI_PATH_KEY);
		roisetStatus.set(null);
		setOpened(info());
	});
	afterEach(() => {
		if (component) unmount(component);
		component = null;
		target.remove();
		closeEditor();
	});

	it('imports a chosen ROI file as Replace or Add', async () => {
		mountMenu();
		openMenu();
		expect(trigger().getAttribute('aria-expanded')).toBe('true');
		pickFile.mockResolvedValueOnce('C:\\Saini Lab\\fiji out\\RoiSet.zip');
		button('Import ROIs…')!.click();
		await settle();
		expect(pickFile).toHaveBeenCalledWith({ title: 'Import ImageJ ROIs', filters: [{ name: 'ImageJ ROIs (.roi, RoiSet .zip)', extensions: ['roi', 'zip'] }] });
		expect(target.textContent).toContain('RoiSet.zip');
		button('Add to the cells')!.click();
		flushSync();
		expect(onImport).toHaveBeenCalledWith('C:\\Saini Lab\\fiji out\\RoiSet.zip', 'add');
		expect(target.querySelector('#imagej-menu-panel')).toBeNull();

		openMenu();
		pickFile.mockResolvedValueOnce('C:\\x\\one.roi');
		button('Import ROIs…')!.click();
		await settle();
		button('Replace the cells')!.click();
		expect(onImport).toHaveBeenLastCalledWith('C:\\x\\one.roi', 'replace');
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

	it('asks for Fiji once when it is not found, remembers it and retries', async () => {
		mountMenu();
		openMenu();
		onOpenInFiji.mockRejectedValueOnce({ kind: 'NotFound', message: 'Fiji was not found' }).mockResolvedValueOnce(undefined);
		pickFile.mockResolvedValueOnce('C:\\Tools\\Fiji.app\\fiji-windows-x64.exe');
		button('Open in Fiji')!.click();
		await settle();
		expect(onOpenInFiji.mock.calls).toEqual([[''], ['C:\\Tools\\Fiji.app\\fiji-windows-x64.exe']]);
		expect(pickFile.mock.calls[0][0].filters).toEqual([{ name: 'Fiji or ImageJ program', extensions: ['exe'] }]);
		expect(localStorage.getItem('cq.fijiPath')).toBe('C:\\Tools\\Fiji.app\\fiji-windows-x64.exe');
		expect(showToast).toHaveBeenLastCalledWith('Opening in Fiji: the image, with its cells in the ROI Manager', 'info');
	});

	it('uses the remembered Fiji without asking, and asks again when it no longer works', async () => {
		localStorage.setItem(FIJI_PATH_KEY, 'C:\\Fiji\\ImageJ-win64.exe');
		mountMenu();
		openMenu();
		onOpenInFiji.mockResolvedValueOnce(undefined);
		button('Open in Fiji')!.click();
		await settle();
		expect(onOpenInFiji).toHaveBeenCalledWith('C:\\Fiji\\ImageJ-win64.exe');
		expect(pickFile).not.toHaveBeenCalled();

		openMenu();
		onOpenInFiji.mockRejectedValueOnce({ kind: 'NotFound', message: 'C:\\Fiji\\ImageJ-win64.exe does not exist' });
		pickFile.mockResolvedValueOnce(null);
		button('Open in Fiji')!.click();
		await settle();
		expect(localStorage.getItem('cq.fijiPath')).toBeNull();
		expect(pickFile).toHaveBeenCalledTimes(1);
	});

	it('shows other failures without asking for Fiji', async () => {
		mountMenu();
		openMenu();
		onOpenInFiji.mockRejectedValueOnce({ kind: 'Conflict', message: 'The mask changed on disk' });
		button('Open in Fiji')!.click();
		await settle();
		expect(pickFile).not.toHaveBeenCalled();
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

	it('closes on Escape and returns focus to its button', () => {
		mountMenu();
		openMenu();
		target.querySelector('#imagej-menu-panel')!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
		flushSync();
		expect(target.querySelector('#imagej-menu-panel')).toBeNull();
		expect(document.activeElement).toBe(trigger());
	});
});
