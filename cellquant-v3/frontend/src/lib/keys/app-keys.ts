/**
 * The app's own shortcuts (scope `app`). Editor shortcuts stay in `lib/editor/keys.ts`;
 * `lib/keys/keymap.ts` composes both into the one table every reader uses.
 *
 * Grammar: the editor's chord grammar, plus `F1`–`F12` (parsed by `keymap.ts`).
 */
export type AppAction =
	| 'workspace.setup'
	| 'workspace.segment'
	| 'workspace.edit'
	| 'workspace.quantify'
	| 'workspace.results'
	| 'palette.open'
	| 'shortcuts.open'
	| 'file.open-folder'
	| 'run.main'
	| 'file.export-csv'
	| 'region.next'
	| 'region.prev'
	| 'window.assistant';

export type AppGroup = 'Workspaces' | 'General' | 'Navigation';

export interface AppBinding {
	keys: string;
	action: AppAction;
	label: string;
	group: AppGroup;
}

export const APP_BINDINGS: readonly AppBinding[] = [
	{ keys: 'Shift+1', action: 'workspace.setup', label: 'Go to Setup', group: 'Workspaces' },
	{ keys: 'Shift+2', action: 'workspace.segment', label: 'Go to Segment', group: 'Workspaces' },
	{ keys: 'Shift+3', action: 'workspace.edit', label: 'Go to Edit', group: 'Workspaces' },
	{ keys: 'Shift+4', action: 'workspace.quantify', label: 'Go to Quantify', group: 'Workspaces' },
	{ keys: 'Shift+5', action: 'workspace.results', label: 'Go to Results', group: 'Workspaces' },
	{ keys: 'Ctrl+K', action: 'palette.open', label: 'Command palette', group: 'General' },
	{ keys: '?', action: 'shortcuts.open', label: 'Keyboard shortcuts', group: 'General' },
	{ keys: 'Ctrl+O', action: 'file.open-folder', label: 'Open experiment folder…', group: 'General' },
	{ keys: 'Ctrl+R', action: 'run.main', label: "Run the workspace's main job", group: 'General' },
	{ keys: 'Ctrl+Shift+E', action: 'file.export-csv', label: 'Export results as CSV…', group: 'General' },
	{ keys: 'F6', action: 'region.next', label: 'Next region', group: 'Navigation' },
	{ keys: 'Shift+F6', action: 'region.prev', label: 'Previous region', group: 'Navigation' },
	{ keys: 'Ctrl+Shift+A', action: 'window.assistant', label: 'Show or hide the assistant', group: 'General' }
];
