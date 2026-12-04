import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';

const { gotoMock, fetchMock } = vi.hoisted(() => ({ gotoMock: vi.fn(), fetchMock: vi.fn() }));
vi.mock('$app/navigation', () => ({ goto: gotoMock }));

import { setEngineForTest } from '$api/base';
import { sessionId } from '$stores/session';
import { runCommand } from '$lib/shell/commands';
import { buttonByText, legacyIn, mountRoute, settle, type Mounted } from '$lib/components/workspace/route-test';
import { getControl, focusControl } from '$lib/shell/controls';
import { kbControlIds, roundTrip } from '$lib/ai/roundtrip-test';
import Page from './+page.svelte';

const PAIRS = { pair_count: 1, pairs: [{ key: 'A/s1', condition: 'A', base_name: 's1', collected_at: 1 }] };
const MODELS = {
	models: [
		{ name: 'old_model', path: 'C:/m/old_model', base_model: 'cyto3', n_training_images: 4, created_at: 1700000000, final_loss: 0.1234 },
		{ name: 'new_model', path: 'C:/m/new_model', base_model: 'cpsam', n_training_images: 7, created_at: 1700000000 }
	]
};

function respond(url: string, init?: RequestInit): Response {
	if (url.includes('/training/data') || (url.includes('/training/') && url.includes('/data'))) return new Response(JSON.stringify(PAIRS));
	if (url.includes('models')) return new Response(JSON.stringify(MODELS));
	if (init?.method === 'POST') return new Response(JSON.stringify({ task_id: 't1' }));
	return new Response(JSON.stringify(PAIRS));
}

describe('Training workspace', () => {
	let m: Mounted;

	beforeEach(() => {
		fetchMock.mockReset();
		fetchMock.mockImplementation(async (u: string, init?: RequestInit) => respond(String(u), init));
		vi.stubGlobal('fetch', fetchMock);
		setEngineForTest({ state: 'Ready', base_url: 'http://127.0.0.1:5123', token: 't', error: null, log_path: '' });
		sessionId.set('s1');
	});

	afterEach(() => {
		m?.destroy();
		sessionId.set(null);
		vi.unstubAllGlobals();
		document.body.replaceChildren();
	});

	async function open() {
		m = mountRoute(Page);
		await settle();
		flushSync();
	}

	it('renders inside <Workspace id="training"> with its panels and no legacy classes', async () => {
		await open();
		expect(m.page.querySelector('.cq-workspace[data-workspace="training"]')).not.toBeNull();
		const titles = [...m.page.querySelectorAll('.cq-panel-head .title')].map((t) => t.textContent);
		expect(titles).toEqual(['Training data', 'Fine-tune', 'Model library']);
		expect(legacyIn(m.page)).toEqual([]);
	});

	it('without a project the empty state links to Setup', async () => {
		sessionId.set(null);
		await open();
		buttonByText(m.page, 'Go to Setup')!.click();
		expect(gotoMock).toHaveBeenCalledWith('/experiment');
	});

	it('the model library is a VirtualTable and labels old models as recorded', async () => {
		await open();
		const table = m.page.querySelector('[data-testid="training-models"]')!;
		expect(table.getAttribute('role')).toBe('grid');
		expect(table.textContent).toContain('Cellpose-SAM (recorded as: cyto3)');
		expect(table.textContent).toContain('new_model');
	});

	it('offers only Cellpose-SAM as the base model', async () => {
		await open();
		const sel = m.page.querySelector('[data-cq-control="training.base_model"] select') as HTMLSelectElement;
		expect([...sel.options].map((o) => o.textContent)).toEqual(['Cellpose-SAM']);
	});

	it('removing a pair asks for confirmation first', async () => {
		await open();
		(m.page.querySelector('[aria-label="Remove A/s1"]') as HTMLButtonElement).click();
		flushSync();
		await settle();
		expect(fetchMock.mock.calls.some(([, i]) => (i as RequestInit | undefined)?.method === 'DELETE')).toBe(false);
		const dialog = document.querySelector('[role=alertdialog]') as HTMLElement;
		expect(document.activeElement?.textContent?.trim()).toBe('Cancel');
		buttonByText(dialog, 'Remove')!.click();
		await settle();
		expect(fetchMock.mock.calls.some(([, i]) => (i as RequestInit | undefined)?.method === 'DELETE')).toBe(true);
	});

	it('run.main starts fine-tuning with the form values', async () => {
		await open();
		expect(await runCommand('run.main')).toBe(true);
		await settle();
		const post = fetchMock.mock.calls.find(([u, i]) => String(u).includes('finetune') && (i as RequestInit | undefined)?.method === 'POST');
		expect(JSON.parse((post![1] as RequestInit).body as string)).toMatchObject({ session_id: 's1', base_model: 'cpsam', model_name: 'custom_senescent', n_epochs: 100, learning_rate: 0.00001 });
	});

	it('registers every Training control of the knowledge base; a proposal applies through the page', async () => {
		m = mountRoute(Page);
		await settle();
		for (const id of kbControlIds('training')) expect(getControl(id), id).toBeDefined();
		const r = await roundTrip('training.n_epochs', 200);
		expect(r).toMatchObject({ result: { state: 'applied' }, from: 100, after: 200 });
		expect((await roundTrip('training.n_epochs', 5)).after).toBe(200); // below the field's 10
		expect((await roundTrip('training.model_name', '   ')).result.state).toBe('failed');
		expect((await roundTrip('training.base_model', 'cyto3')).result.state).toBe('failed'); // not offered here
		const name = await roundTrip('training.model_name', 'hela_dec');
		expect(name.after).toBe('hela_dec');
	});

});
