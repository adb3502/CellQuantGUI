/** The shell's own commands (menus, palette and keys run them by id). Registered once by the root layout. */
import { get, writable, type Writable } from 'svelte/store';
import { registerCommands } from './commands';
import { paletteOpen, shortcutsOpen } from './palette';
import { nextRegion } from './regions';
import { clearPersisted } from './persist';
import { assistantOffered, assistantShown, toggleAssistant } from './assistant';
import { workspaceFor } from './workspaces';

export const aboutOpen: Writable<boolean> = writable(false);

export interface AppCommandDeps {
	goto: (href: string) => unknown;
	pathname: () => string;
	/** Release the open experiment and forget it in the stores; rejects with the engine's refusal. */
	closeExperiment: () => Promise<void>;
	hasExperiment: () => boolean;
	signOut: () => Promise<void>;
	exit: () => Promise<void>;
	openEngineLog: () => Promise<void>;
	notify: (message: string) => void;
}

export function registerAppCommands(d: AppCommandDeps): () => void {
	return registerCommands([
		{ id: 'palette.open', title: 'Command palette', group: 'View', run: () => paletteOpen.set(true) },
		{ id: 'shortcuts.open', title: 'Keyboard shortcuts', group: 'Help', run: () => shortcutsOpen.set(true) },
		{ id: 'region.next', title: 'Next region', group: 'Window', run: () => void nextRegion(1) },
		{ id: 'region.prev', title: 'Previous region', group: 'Window', run: () => void nextRegion(-1) },
		{
			id: 'file.close-experiment',
			title: 'Close experiment',
			group: 'File',
			enabled: d.hasExperiment,
			run: async () => {
				try {
					await d.closeExperiment();
					void d.goto('/experiment');
				} catch (e) {
					d.notify(e instanceof Error ? e.message : 'The experiment could not be closed.');
				}
			}
		},
		{ id: 'file.switch-user', title: 'Switch user', group: 'File', run: d.signOut },
		{ id: 'file.sign-out', title: 'Sign out', group: 'File', run: d.signOut },
		{ id: 'file.exit', title: 'Exit', group: 'File', run: d.exit },
		{
			id: 'view.reset-layout',
			title: 'Reset layout',
			group: 'View',
			enabled: () => !!workspaceFor(d.pathname()),
			run: () => {
				const ws = workspaceFor(d.pathname());
				if (ws) clearPersisted(`layout.${ws.id}`);
			}
		},
		{
			id: 'window.reset-layouts',
			title: 'Reset all layouts',
			group: 'Window',
			run: () => {
				clearPersisted('layout.');
				clearPersisted('table.');
			}
		},
		{
			id: 'window.assistant',
			title: 'Assistant',
			group: 'Window',
			visible: () => get(assistantOffered),
			checked: () => get(assistantShown),
			run: () => toggleAssistant(true)
		},
		{ id: 'help.engine-log', title: 'Open engine log', group: 'Help', run: d.openEngineLog },
		{ id: 'help.about', title: 'About CellQuant', group: 'Help', run: () => aboutOpen.set(true) }
	]);
}
