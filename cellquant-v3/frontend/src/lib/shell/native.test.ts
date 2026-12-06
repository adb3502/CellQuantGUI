import { afterEach, describe, expect, it } from 'vitest';
import { installNativeGuard } from './native';
import { installAppKeys } from '$lib/keys/dispatch';

const offs: (() => void)[] = [];
afterEach(() => {
	while (offs.length) offs.pop()!();
	document.body.innerHTML = '';
});

function fire<T extends Event>(target: EventTarget, e: T): T {
	target.dispatchEvent(e);
	return e;
}

const keydown = (key: string, init: KeyboardEventInit = {}) =>
	new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true, ...init });

describe('installNativeGuard', () => {
	it('the context menu is blocked outside text fields and allowed inside them', () => {
		offs.push(installNativeGuard());
		document.body.innerHTML =
			'<div id="panel"><span id="label">x</span></div><input id="in"/><textarea id="ta"></textarea><div contenteditable="true" id="ce"><b id="ceb">y</b></div><div data-native-menu><span id="rows">r</span></div>';
		const ctx = () => new MouseEvent('contextmenu', { bubbles: true, cancelable: true });
		expect(fire(document.getElementById('label')!, ctx()).defaultPrevented).toBe(true);
		expect(fire(document.getElementById('in')!, ctx()).defaultPrevented).toBe(false);
		expect(fire(document.getElementById('ta')!, ctx()).defaultPrevented).toBe(false);
		expect(fire(document.getElementById('ceb')!, ctx()).defaultPrevented).toBe(false);
		expect(fire(document.getElementById('rows')!, ctx()).defaultPrevented).toBe(false);
	});

	it('F5, Ctrl+R, Ctrl+P, Ctrl+F, Alt+Left and mouse back are prevented, in inputs too; a later Ctrl+R listener still runs', () => {
		offs.push(installNativeGuard());
		const ran: string[] = [];
		offs.push(installAppKeys((a) => ran.push(a)));
		document.body.innerHTML = '<input id="in"/>';
		const input = document.getElementById('in')!;
		for (const [key, init] of [
			['F5', {}],
			['r', { ctrlKey: true }],
			['R', { ctrlKey: true, shiftKey: true }],
			['p', { ctrlKey: true }],
			['f', { ctrlKey: true }],
			['g', { ctrlKey: true }],
			['u', { ctrlKey: true }],
			['F3', {}],
			['F7', {}],
			['ArrowLeft', { altKey: true }],
			['ArrowRight', { altKey: true }],
			['BrowserBack', {}]
		] as [string, KeyboardEventInit][]) {
			expect(fire(document.body, keydown(key, init)).defaultPrevented, key).toBe(true);
			expect(fire(input, keydown(key, init)).defaultPrevented, `${key} in input`).toBe(true);
		}
		// Ctrl+R still reaches the app: it runs the workspace's main job.
		expect(ran.filter((a) => a === 'run.main')).toHaveLength(2);
		// Ordinary typing is untouched.
		expect(fire(input, keydown('r')).defaultPrevented).toBe(false);
		expect(fire(input, keydown('ArrowLeft')).defaultPrevented).toBe(false);
		const back = new MouseEvent('mouseup', { button: 3, bubbles: true, cancelable: true });
		expect(fire(document.body, back).defaultPrevented).toBe(true);
		const aux = new MouseEvent('auxclick', { button: 4, bubbles: true, cancelable: true });
		expect(fire(document.body, aux).defaultPrevented).toBe(true);
		const middle = new MouseEvent('auxclick', { button: 1, bubbles: true, cancelable: true });
		expect(fire(document.body, middle).defaultPrevented).toBe(false);
	});

	it('images and links cannot be dragged out', () => {
		offs.push(installNativeGuard());
		document.body.innerHTML = '<img id="i"/><a id="a" href="#"><span id="as">l</span></a><a id="d" draggable="true">d</a><div id="x" draggable="true">x</div>';
		const drag = () => new Event('dragstart', { bubbles: true, cancelable: true });
		expect(fire(document.getElementById('i')!, drag()).defaultPrevented).toBe(true);
		expect(fire(document.getElementById('as')!, drag()).defaultPrevented).toBe(true);
		expect(fire(document.getElementById('d')!, drag()).defaultPrevented).toBe(false);
		expect(fire(document.getElementById('x')!, drag()).defaultPrevented).toBe(false);
	});

	it('the returned function removes the guard', () => {
		const off = installNativeGuard();
		off();
		expect(fire(document.body, keydown('F5')).defaultPrevented).toBe(false);
	});
});
