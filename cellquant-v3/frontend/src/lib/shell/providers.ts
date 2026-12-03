/** The palette's built-in providers: commands, workspaces, images and recent experiments. */
import { get } from 'svelte/store';
import { commandKeys, commands, isRunnable, runCommand } from './commands';
import { noteCommandRun, registerPaletteProvider, type PaletteItem, type PaletteProvider } from './palette';
import { WORKSPACES } from './workspaces';
import { recents } from './recents';
import { conditions, pendingScanFolder } from '$stores/experiment';
import { isAdmin } from '$stores/auth';

type Go = (href: string) => unknown;

export function commandsProvider(): PaletteProvider {
	return {
		id: 'commands',
		group: 'Commands',
		order: 0,
		items: () => {
			const out: PaletteItem[] = [];
			for (const c of get(commands).values()) {
				if (!isRunnable(c) || c.id.startsWith('workspace.')) continue;
				out.push({
					id: `cmd:${c.id}`,
					title: c.title,
					keys: commandKeys(c)[0],
					group: 'Commands',
					explain: c.explain,
					run: async () => {
						noteCommandRun(c.id);
						await runCommand(c.id);
					}
				});
			}
			return out;
		}
	};
}

export function workspacesProvider(go: Go): PaletteProvider {
	return {
		id: 'workspaces',
		group: 'Workspaces',
		order: 1,
		items: () =>
			WORKSPACES.filter((w) => !w.adminOnly || get(isAdmin)).map((w) => ({
				id: `ws:${w.id}`,
				title: `Go to ${w.label}`,
				keys: w.keys,
				group: 'Workspaces',
				run: () => void go(w.href)
			}))
	};
}

/** Image sets of the open experiment; each opens in Edit. */
export function imagesProvider(go: Go): PaletteProvider {
	return {
		id: 'images',
		group: 'Images',
		order: 2,
		minQueryLength: 1,
		items: () => {
			const out: PaletteItem[] = [];
			for (const c of get(conditions))
				for (const s of c.image_sets)
					out.push({
						id: `img:${c.name}/${s.base_name}`,
						title: s.base_name,
						subtitle: c.name,
						group: 'Images',
						run: () => void go(`/editor?${new URLSearchParams({ condition: c.name, base: s.base_name, kind: 'cell' })}`)
					});
			return out;
		}
	};
}

export function recentsProvider(go: Go): PaletteProvider {
	return {
		id: 'recents',
		group: 'Recent experiments',
		order: 4,
		items: () =>
			get(recents).map((r) => ({
				id: `recent:${r.path}`,
				title: r.name,
				subtitle: r.path,
				group: 'Recent experiments',
				run: () => {
					pendingScanFolder.set(r.path);
					void go('/experiment');
				}
			}))
	};
}

/** Registers the built-in providers; returns the remover. (Cells, `#212` in Edit, arrives with the Edit migration.) */
export function registerBuiltInProviders(go: Go): () => void {
	const offs = [commandsProvider(), workspacesProvider(go), imagesProvider(go), recentsProvider(go)].map(registerPaletteProvider);
	return () => offs.forEach((off) => off());
}
