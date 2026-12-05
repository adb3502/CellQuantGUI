/**
 * The command registry: menus, the palette and app shortcuts all run commands by id.
 * Routes register their commands on mount and remove them on destroy. Registering an id that
 * exists shadows it; removing restores whatever it shadowed (in any order).
 */
import { derived, writable, type Readable } from 'svelte/store';
import { keysFor, type Scope } from '$lib/keys/keymap';
import type { ExplainTarget } from './explain';

export type CommandGroup = 'File' | 'Edit' | 'View' | 'Image' | 'Cells' | 'Analyze' | 'Window' | 'Help' | 'Workspace';

export interface Command {
	id: string;
	title: string;
	group: CommandGroup;
	run: () => void | Promise<void>;
	enabled?: () => boolean;
	visible?: () => boolean;
	/** A checkable menu item's state (e.g. Reopen last experiment on sign-in). */
	checked?: () => boolean;
	/** The binding whose keys this command shows (defaults to the app binding of its id). */
	keyAction?: { scope: Scope; action: string };
	explain?: ExplainTarget;
}

/** Per id, every registration still alive, oldest first; the last one is current. */
const stacks = writable<Map<string, Command[]>>(new Map());

export const commands: Readable<ReadonlyMap<string, Command>> = derived(stacks, (s) => {
	const out = new Map<string, Command>();
	for (const [id, list] of s) if (list.length) out.set(id, list[list.length - 1]);
	return out;
});

export function registerCommands(list: Command[]): () => void {
	const mine = [...list];
	stacks.update((s) => {
		const next = new Map(s);
		for (const c of mine) next.set(c.id, [...(next.get(c.id) ?? []), c]);
		return next;
	});
	let done = false;
	return () => {
		if (done) return;
		done = true;
		stacks.update((s) => {
			const next = new Map(s);
			for (const c of mine) {
				const rest = (next.get(c.id) ?? []).filter((x) => x !== c);
				if (rest.length) next.set(c.id, rest);
				else next.delete(c.id);
			}
			return next;
		});
	};
}

let current: ReadonlyMap<string, Command> = new Map();
commands.subscribe((m) => (current = m));

export function getCommand(id: string): Command | undefined {
	return current.get(id);
}

export function isRunnable(c: Command | undefined): c is Command {
	if (!c) return false;
	if (c.visible && !c.visible()) return false;
	if (c.enabled && !c.enabled()) return false;
	return true;
}

/** False when the command is missing, invisible or disabled; `run` is then never called. */
export async function runCommand(id: string): Promise<boolean> {
	const c = current.get(id);
	if (!isRunnable(c)) return false;
	await c.run();
	return true;
}

export function commandKeys(c: Command): string[] {
	return keysFor(c.keyAction?.action ?? c.id, c.keyAction?.scope ?? 'app');
}
