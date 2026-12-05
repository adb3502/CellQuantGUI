/**
 * The menu bar as data (spec §8.3). Items name commands; an item whose command is not
 * registered (or not visible) is hidden, a disabled one shows disabled, and its keys come
 * from the one binding table through commandKeys.
 */
import type { MenuItem } from '$lib/ui/menu';
import { tidySeparators } from '$lib/ui/menu';
import { commandKeys, runCommand, type Command } from './commands';

export type DynamicMenu = 'recents' | 'workspaces' | 'panels' | 'channels';
export type MenuEntry =
	| { command: string; label?: string }
	| { separator: true }
	| { submenu: string; items: MenuEntry[] }
	| { dynamic: DynamicMenu; label?: string };

export interface MenuDef {
	id: string;
	label: string;
	mnemonic: string;
	items: MenuEntry[];
}

const sep = { separator: true } as const;
const c = (command: string, label?: string): MenuEntry => (label ? { command, label } : { command });

export const MENUS: readonly MenuDef[] = [
	{
		id: 'file',
		label: 'File',
		mnemonic: 'F',
		items: [
			c('file.open-folder'),
			{ dynamic: 'recents', label: 'Open recent' },
			c('file.reopen-last'),
			c('file.close-experiment'),
			sep,
			c('file.export-csv'),
			c('file.export-excel'),
			c('file.export-rois'),
			sep,
			c('file.switch-user'),
			c('file.sign-out'),
			sep,
			c('file.exit')
		]
	},
	{
		id: 'edit',
		label: 'Edit',
		mnemonic: 'E',
		items: [c('editor.undo'), c('editor.redo'), sep, c('editor.delete'), c('editor.merge'), c('editor.select-none'), sep, c('results.copy-rows')]
	},
	{
		id: 'view',
		label: 'View',
		mnemonic: 'V',
		items: [
			{ dynamic: 'workspaces', label: 'Workspaces' },
			c('palette.open'),
			sep,
			c('editor.fit'),
			c('editor.one-to-one'),
			c('editor.toggle-masks'),
			c('editor.cycle-mask-mode'),
			sep,
			{ dynamic: 'panels', label: 'Panels' },
			c('view.reset-layout')
		]
	},
	{
		id: 'image',
		label: 'Image',
		mnemonic: 'I',
		items: [
			c('editor.next-image'),
			c('editor.prev-image'),
			c('editor.next-condition'),
			c('editor.prev-condition'),
			sep,
			{ dynamic: 'channels', label: 'Channels' },
			c('editor.auto-contrast'),
			c('editor.reset-contrast'),
			sep,
			c('editor.import-rois'),
			c('editor.open-in-fiji')
		]
	},
	{
		id: 'cells',
		label: 'Cells',
		mnemonic: 'C',
		items: [
			c('editor.next-cell'),
			c('editor.prev-cell'),
			sep,
			c('editor.grow'),
			c('editor.shrink'),
			c('editor.fill-holes'),
			c('editor.smooth'),
			sep,
			c('editor.dilate-all'),
			c('editor.erode-all'),
			c('editor.clean-small'),
			c('editor.only-flagged')
		]
	},
	{
		id: 'analyze',
		label: 'Analyze',
		mnemonic: 'A',
		// run.main is each workspace's main job ("Run analysis", "Run quantification", ...).
		items: [c('run.main'), c('analyze.run-tracking'), c('analyze.run-video'), c('analyze.run-sabetagal'), c('analyze.run-nellie'), sep, c('analyze.cancel')]
	},
	{
		id: 'window',
		label: 'Window',
		mnemonic: 'W',
		items: [{ dynamic: 'workspaces' }, sep, c('window.jobs'), c('window.assistant'), sep, c('window.reset-layouts')]
	},
	{
		id: 'help',
		label: 'Help',
		mnemonic: 'H',
		items: [c('help.tour'), c('shortcuts.open'), c('help.engine-log'), sep, c('help.about')]
	}
];

/** What the dynamic entries contain right now (already as menu items). */
export type DynamicMenus = Partial<Record<DynamicMenu, MenuItem[]>>;

function itemFor(cmd: Command, label?: string): MenuItem | null {
	if (cmd.visible && !cmd.visible()) return null;
	const keys = commandKeys(cmd)[0];
	const item: MenuItem = {
		kind: 'item',
		id: cmd.id,
		label: label ?? cmd.title,
		keys,
		disabled: cmd.enabled ? !cmd.enabled() : false,
		run: () => void runCommand(cmd.id)
	};
	if (cmd.checked) item.checked = cmd.checked();
	return item;
}

function entries(list: readonly MenuEntry[], cmds: ReadonlyMap<string, Command>, dyn: DynamicMenus): MenuItem[] {
	const out: MenuItem[] = [];
	for (const e of list) {
		if ('separator' in e) out.push({ kind: 'separator' });
		else if ('command' in e) {
			const cmd = cmds.get(e.command);
			const item = cmd ? itemFor(cmd, e.label) : null;
			if (item) out.push(item);
		} else if ('submenu' in e) {
			const items = entries(e.items, cmds, dyn);
			if (items.some((i) => i.kind !== 'separator')) out.push({ kind: 'submenu', label: e.submenu, items });
		} else {
			const items = dyn[e.dynamic] ?? [];
			if (!items.length) continue;
			if (e.label) out.push({ kind: 'submenu', label: e.label, items });
			else out.push(...items);
		}
	}
	return out;
}

/** A menu's items now: unregistered or invisible commands hidden, disabled ones disabled. */
export function menuItemsFor(def: MenuDef, cmds: ReadonlyMap<string, Command>, dyn: DynamicMenus = {}): MenuItem[] {
	return tidySeparators(entries(def.items, cmds, dyn));
}
