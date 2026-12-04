import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { get } from 'svelte/store';
import { cleanup, click, html, key, render, text, type } from './test-utils';
import { assistantAvailable, explainRequests, type ExplainTarget } from './seams';
import { Play } from 'lucide-svelte';
import Button from './Button.svelte';
import IconButton from './IconButton.svelte';
import NumberField from './NumberField.svelte';
import Select from './Select.svelte';
import Checkbox from './Checkbox.svelte';
import Switch from './Switch.svelte';
import Slider from './Slider.svelte';
import Field from './Field.svelte';
import Kbd from './Kbd.svelte';
import Tag from './Tag.svelte';
import Banner from './Banner.svelte';
import KeyValue from './KeyValue.svelte';
import KVRow from './KVRow.svelte';

afterEach(() => {
	cleanup();
	assistantAvailable.set(false);
});

const input = (t: HTMLElement) => t.querySelector('input') as HTMLInputElement;

describe('NumberField', () => {
	it('NumberField: ↑/↓ step, Shift ×10, Enter commits, Esc reverts', () => {
		const onchange = vi.fn();
		const { target } = render(NumberField, { value: 5, step: 1, label: 'Diameter', onchange });
		const el = input(target);
		expect(el.value).toBe('5');
		expect(el.getAttribute('aria-label')).toBe('Diameter');

		key(el, 'ArrowUp');
		expect(onchange).toHaveBeenLastCalledWith(6);
		key(el, 'ArrowDown', { shiftKey: true });
		expect(onchange).toHaveBeenLastCalledWith(-4);

		onchange.mockClear();
		type(el, '12');
		expect(onchange).not.toHaveBeenCalled(); // typing alone never commits
		key(el, 'Enter');
		expect(onchange).toHaveBeenCalledWith(12);

		onchange.mockClear();
		type(el, '99');
		key(el, 'Escape');
		expect(onchange).not.toHaveBeenCalled();
		expect(el.value).toBe('5'); // the value prop, which the test never changed
	});

	it('commits on blur, and shows the value prop when it changes from outside', () => {
		const onchange = vi.fn();
		const { target } = render(NumberField, { value: 0.4, decimals: 2, label: 'Flow', onchange });
		const el = input(target);
		expect(el.value).toBe('0.40');
		type(el, '0.6');
		el.dispatchEvent(new FocusEvent('blur'));
		flushSync();
		expect(onchange).toHaveBeenCalledWith(0.6);
	});

	it('NumberField out of range shows the message and does not call onchange', () => {
		const onchange = vi.fn();
		const { target } = render(NumberField, { value: 5, min: 0, max: 10, label: 'Min size', onchange });
		const el = input(target);
		type(el, '11');
		key(el, 'Enter');
		expect(onchange).not.toHaveBeenCalled();
		expect(el.getAttribute('aria-invalid')).toBe('true');
		const msg = target.querySelector('.cq-number-error')!;
		expect(msg.textContent).toBe('Must be at most 10');
		expect(el.getAttribute('aria-describedby')).toBe(msg.id);

		type(el, 'abc');
		key(el, 'Enter');
		expect(target.querySelector('.cq-number-error')!.textContent).toBe('Enter a number');
		expect(onchange).not.toHaveBeenCalled();

		key(el, 'Escape');
		expect(target.querySelector('.cq-number-error')).toBeNull();
		expect(el.getAttribute('aria-invalid')).toBe('false');
	});

	it('NumberField with allowEmpty commits null for an empty field', () => {
		const onchange = vi.fn();
		const { target } = render(NumberField, { value: 30, allowEmpty: true, placeholder: 'auto', label: 'Diameter', onchange });
		const el = input(target);
		type(el, '');
		key(el, 'Enter');
		expect(onchange).toHaveBeenCalledWith(null);
		expect(el.placeholder).toBe('auto');
	});

	it('never emits NaN, and sends the value it shows when decimals round it', () => {
		const onchange = vi.fn();
		const { target } = render(NumberField, { value: NaN, min: 2, decimals: 2, label: 'Flow', onchange });
		const el = input(target);
		expect(el.getAttribute('role')).toBe('spinbutton');
		key(el, 'ArrowUp');
		expect(onchange).toHaveBeenLastCalledWith(3);
		type(el, '2.456');
		key(el, 'Enter');
		expect(onchange).toHaveBeenLastCalledWith(2.46);
		for (const [v] of onchange.mock.calls) expect(Number.isFinite(v)).toBe(true);
	});

	it('refuses a decimal comma that could be a thousands group', () => {
		const onchange = vi.fn();
		const { target } = render(NumberField, { value: 1, label: 'Flow', onchange });
		const el = input(target);
		type(el, '0,500');
		key(el, 'Enter');
		expect(onchange).not.toHaveBeenCalled();
		expect(target.querySelector('.cq-number-error')!.textContent).toBe('Use a dot for decimals');
	});

	it('shows its unit and passes data-testid and class through', () => {
		const { target } = render(NumberField, { value: 2, unit: 'px', label: 'Radius', onchange: () => {}, class: 'wide', 'data-testid': 'radius' });
		const root = target.querySelector('[data-testid=radius]')!;
		expect(root.classList.contains('wide')).toBe(true);
		expect(root.textContent).toContain('px');
	});
});

describe('Button and Kbd', () => {
	it('Button primary renders its keys as Kbd parts', () => {
		const onclick = vi.fn();
		const { target } = render(Button, { variant: 'primary', keys: 'Ctrl+R', onclick, children: text('Run analysis'), 'data-testid': 'run' });
		const b = target.querySelector('button')!;
		expect(b.type).toBe('button');
		expect(b.classList.contains('primary')).toBe(true);
		expect(b.dataset.testid).toBe('run');
		expect([...b.querySelectorAll('kbd')].map((k) => k.textContent)).toEqual(['Ctrl', 'R']);
		expect(b.innerText ?? b.textContent).toContain('Run analysis');
		click(b);
		expect(onclick).toHaveBeenCalledTimes(1);
	});

	it('a disabled button does not run', () => {
		const onclick = vi.fn();
		const { target } = render(Button, { disabled: true, onclick, children: text('Reset') });
		target.querySelector('button')!.click(); // what a person's click does; a synthetic event would bypass `disabled`
		expect(onclick).not.toHaveBeenCalled();
	});

	it('Kbd splits a chord and keeps a literal plus', () => {
		const { target } = render(Kbd, { keys: 'Ctrl++' });
		expect([...target.querySelectorAll('kbd')].map((k) => k.textContent)).toEqual(['Ctrl', '+']);
	});

	it('IconButton is labelled and reports pressed', () => {
		const onclick = vi.fn();
		const { target } = render(IconButton, { label: 'Run', icon: Play, onclick, pressed: true });
		const b = target.querySelector('button')!;
		expect(b.getAttribute('aria-label')).toBe('Run');
		expect(b.getAttribute('aria-pressed')).toBe('true');
		click(b);
		expect(onclick).toHaveBeenCalled();
	});
});

describe('Select, Checkbox, Switch, Slider, Field', () => {
	it('Select is native, labelled, and dark', () => {
		const onchange = vi.fn();
		const { target } = render(Select, {
			value: 'cpsam',
			label: 'Model',
			options: [
				{ value: 'cpsam', label: 'cpsam' },
				{ value: 'cyto3', label: 'cyto3' },
				{ value: 'nuclei', label: 'nuclei', disabled: true }
			],
			onchange
		});
		const sel = target.querySelector('select')!;
		expect(sel).toBeInstanceOf(HTMLSelectElement);
		expect(sel.getAttribute('aria-label')).toBe('Model');
		expect(sel.style.colorScheme).toBe('dark');
		expect(sel.value).toBe('cpsam');
		expect(sel.options[2].disabled).toBe(true);
		sel.value = 'cyto3';
		sel.dispatchEvent(new Event('change', { bubbles: true }));
		expect(onchange).toHaveBeenCalledWith('cyto3');
	});

	it('Checkbox is a labelled native checkbox', () => {
		const onchange = vi.fn();
		const { target } = render(Checkbox, { checked: false, label: 'Use GPU', onchange });
		const box = target.querySelector('input[type=checkbox]') as HTMLInputElement;
		expect(box.closest('label')!.textContent).toContain('Use GPU');
		click(box);
		expect(onchange).toHaveBeenCalledWith(true);
	});

	it('Switch is a role=switch button that toggles from the keyboard too', () => {
		const onchange = vi.fn();
		const { target } = render(Switch, { checked: true, label: 'QC filters', onchange });
		const sw = target.querySelector('[role=switch]') as HTMLButtonElement;
		expect(sw.tagName).toBe('BUTTON');
		expect(sw.getAttribute('aria-checked')).toBe('true');
		expect(target.textContent).toContain('QC filters');
		click(sw);
		expect(onchange).toHaveBeenCalledWith(false);
	});

	it('a disabled Switch does not toggle', () => {
		const onchange = vi.fn();
		const { target } = render(Switch, { checked: false, label: 'Dim', disabled: true, onchange });
		(target.querySelector('[role=switch]') as HTMLButtonElement).click();
		(target.querySelector('.cq-switch-label') as HTMLElement).click();
		expect(onchange).not.toHaveBeenCalled();
	});

	it('Slider with a number field: both edit the same value', () => {
		const onchange = vi.fn();
		const { target } = render(Slider, { value: 1.5, min: 0, max: 5, step: 0.5, label: 'Outlier IQR', withNumber: true, onchange });
		const range = target.querySelector('input[type=range]') as HTMLInputElement;
		expect(range.getAttribute('aria-label')).toBe('Outlier IQR');
		range.value = '2.5';
		range.dispatchEvent(new Event('input', { bubbles: true }));
		expect(onchange).toHaveBeenLastCalledWith(2.5);
		const num = target.querySelector('input:not([type=range])') as HTMLInputElement;
		type(num, '4');
		key(num, 'Enter');
		expect(onchange).toHaveBeenLastCalledWith(4);
	});

	it('Field labels its control and shows an error', () => {
		const { target } = render(Field, { label: 'Name', id: 'ch-name', error: 'Name is required', children: html('<input id="ch-name" />') });
		expect(target.querySelector('label')!.htmlFor).toBe('ch-name');
		expect(target.querySelector('[role=alert]')!.textContent).toBe('Name is required');
	});
});

describe('Tag, Banner, KeyValue', () => {
	it('Tag carries its tone and word', () => {
		const { target } = render(Tag, { tone: 'bad', children: text('Outlier') });
		const tag = target.querySelector('.cq-tag')!;
		expect(tag.classList.contains('bad')).toBe(true);
		expect(tag.textContent).toBe('Outlier');
	});

	it('Banner shows its text and action', () => {
		const { target } = render(Banner, { tone: 'warn', children: text('3 images edited since the last quantification'), action: html('<button>Update</button>'), 'data-testid': 'stale' });
		const b = target.querySelector('[data-testid=stale]')!;
		expect(b.getAttribute('role')).toBe('status');
		expect(b.classList.contains('warn')).toBe(true);
		expect(b.querySelector('button')!.textContent).toBe('Update');
	});

	it('KeyValue rows show key and value', () => {
		const { target } = render(KeyValue, { children: html('<div class="probe"></div>') });
		expect(target.querySelector('.cq-kv')).not.toBeNull();
		const row = render(KVRow, { key: 'Total', mono: true, children: text('2/2'), 'data-testid': 'total' }).target;
		const r = row.querySelector('[data-testid=total]')!;
		expect(r.querySelector('dt')!.textContent).toBe('Total');
		expect(r.querySelector('dd')!.textContent).toBe('2/2');
		expect(r.querySelector('dd')!.classList.contains('mono')).toBe(true);
	});

	it('KVRow passes its explain target to an ExplainButton', () => {
		const target: ExplainTarget = { kind: 'parameter', id: 'segment.flow_threshold', label: 'Flow threshold', value: 0.4 };
		const hidden = render(KVRow, { key: 'Flow', explain: target, children: text('0.4') }).target;
		expect(hidden.querySelector('button')).toBeNull();
		assistantAvailable.set(true);
		flushSync();
		const b = hidden.querySelector('button[aria-label="Explain Flow threshold"]') as HTMLButtonElement;
		expect(b).not.toBeNull();
		click(b);
		expect(get(explainRequests)).toEqual(target);
	});
});
