import { afterEach, describe, expect, it, vi } from 'vitest';
import { get } from 'svelte/store';
import { commandKeys, commands, registerCommands, runCommand, type Command } from './commands';
import { assistantAvailable, explainRequests, requestExplain } from './explain';

function cmd(id: string, extra: Partial<Command> = {}): Command {
	return { id, title: id, group: 'File', run: vi.fn(), ...extra };
}

const cleanups: (() => void)[] = [];
afterEach(() => {
	while (cleanups.length) cleanups.pop()!();
	assistantAvailable.set(false);
});

describe('command registry', () => {
	it('registerCommands then its unregister restores the earlier command with that id', () => {
		const a = cmd('file.open', { title: 'A' });
		const b = cmd('file.open', { title: 'B' });
		const offA = registerCommands([a]);
		cleanups.push(offA);
		expect(get(commands).get('file.open')?.title).toBe('A');
		const offB = registerCommands([b]);
		expect(get(commands).get('file.open')?.title).toBe('B');
		offB();
		expect(get(commands).get('file.open')?.title).toBe('A');
		offA();
		expect(get(commands).has('file.open')).toBe(false);
	});

	it('unregistering out of order never brings back the removed command', () => {
		const offA = registerCommands([cmd('x', { title: 'A' })]);
		const offB = registerCommands([cmd('x', { title: 'B' })]);
		offA();
		expect(get(commands).get('x')?.title).toBe('B');
		offB();
		expect(get(commands).has('x')).toBe(false);
	});

	it('calling an unregister twice is harmless', () => {
		const off = registerCommands([cmd('y')]);
		off();
		off();
		expect(get(commands).has('y')).toBe(false);
	});

	it('runCommand runs an enabled command and returns true', async () => {
		const run = vi.fn();
		cleanups.push(registerCommands([cmd('ok', { run })]));
		expect(await runCommand('ok')).toBe(true);
		expect(run).toHaveBeenCalledTimes(1);
	});

	it('runCommand returns false for a disabled or missing command and never calls run', async () => {
		const run = vi.fn();
		cleanups.push(registerCommands([cmd('off', { run, enabled: () => false })]));
		cleanups.push(registerCommands([cmd('hidden', { run, visible: () => false })]));
		expect(await runCommand('off')).toBe(false);
		expect(await runCommand('hidden')).toBe(false);
		expect(await runCommand('missing')).toBe(false);
		expect(run).not.toHaveBeenCalled();
	});

	it('commandKeys reads editor keys for a command bound to an editor action', () => {
		expect(commandKeys(cmd('editor.delete', { keyAction: { scope: 'editor', action: 'delete' } }))).toEqual([
			'Del',
			'Backspace'
		]);
		expect(commandKeys(cmd('palette.open'))).toEqual(['Ctrl+K']);
		expect(commandKeys(cmd('no.keys'))).toEqual([]);
	});
});

describe('explain contract', () => {
	it('requestExplain does nothing while the assistant is unavailable', () => {
		requestExplain({ kind: 'parameter', id: 'segment.diameter', label: 'Diameter' });
		expect(get(explainRequests)).toBeNull();
	});

	it('requestExplain delivers the target once the assistant is available', () => {
		assistantAvailable.set(true);
		const t = { kind: 'parameter' as const, id: 'segment.diameter', label: 'Diameter', value: 30 };
		requestExplain(t);
		expect(get(explainRequests)).toEqual(t);
	});
});
