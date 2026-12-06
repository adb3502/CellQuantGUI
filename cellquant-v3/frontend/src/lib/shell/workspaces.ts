/**
 * The workspaces (spec §8.1). The URL is the source of truth: each workspace is a route, and
 * the bottom tabs are plain links to it.
 */
import type { Component } from 'svelte';
import { derived, type Readable } from 'svelte/store';
import { page } from '$app/stores';
import {
	BarChart3,
	Brain,
	Calculator,
	Droplet,
	Film,
	LayoutGrid,
	Layers,
	Microscope,
	Network,
	PenTool,
	Route,
	ScrollText,
	Shield
} from 'lucide-svelte';
import { registerCommands, type Command } from './commands';

export type WorkspaceId =
	| 'setup'
	| 'segment'
	| 'edit'
	| 'quantify'
	| 'results'
	| 'video'
	| 'tracking'
	| 'training'
	| 'heatmaps'
	| 'sabetagal'
	| 'nellie'
	| 'logs'
	| 'admin';

export interface WorkspaceDef {
	id: WorkspaceId;
	label: string;
	href: string;
	icon: Component;
	primary: boolean;
	keys?: string;
	adminOnly?: boolean;
}

const icon = (c: unknown) => c as Component;

export const WORKSPACES: readonly WorkspaceDef[] = [
	{ id: 'setup', label: 'Setup', href: '/experiment', icon: icon(LayoutGrid), primary: true, keys: 'Shift+1' },
	{ id: 'segment', label: 'Segment', href: '/segmentation', icon: icon(Microscope), primary: true, keys: 'Shift+2' },
	{ id: 'edit', label: 'Edit', href: '/editor', icon: icon(PenTool), primary: true, keys: 'Shift+3' },
	{ id: 'quantify', label: 'Quantify', href: '/quantification', icon: icon(Calculator), primary: true, keys: 'Shift+4' },
	{ id: 'results', label: 'Results', href: '/results', icon: icon(BarChart3), primary: true, keys: 'Shift+5' },
	{ id: 'video', label: 'Video', href: '/video', icon: icon(Film), primary: false },
	{ id: 'tracking', label: 'Tracking', href: '/tracking', icon: icon(Route), primary: false },
	{ id: 'training', label: 'Training', href: '/training', icon: icon(Brain), primary: false },
	{ id: 'heatmaps', label: 'Heatmaps', href: '/heatmap', icon: icon(Layers), primary: false },
	{ id: 'sabetagal', label: 'SA-β-gal', href: '/sabetagal', icon: icon(Droplet), primary: false },
	{ id: 'nellie', label: 'Nellie', href: '/nellie', icon: icon(Network), primary: false },
	{ id: 'logs', label: 'Logs', href: '/logs', icon: icon(ScrollText), primary: false },
	{ id: 'admin', label: 'Admin', href: '/admin', icon: icon(Shield), primary: false, adminOnly: true }
];

/** The workspace a path belongs to (query and trailing slash ignored), or null (login, root). */
export function workspaceFor(pathname: string): WorkspaceDef | null {
	const path = pathname.split(/[?#]/)[0].replace(/\/+$/, '') || '/';
	return WORKSPACES.find((w) => path === w.href || path.startsWith(w.href + '/')) ?? null;
}

export function visibleWorkspaces(admin: boolean): WorkspaceDef[] {
	return WORKSPACES.filter((w) => !w.adminOnly || admin);
}

export const currentWorkspace: Readable<WorkspaceDef | null> = derived(page, ($p) =>
	$p?.url ? workspaceFor($p.url.pathname) : null
);

/**
 * `workspace.{id}` commands ("Go to {label}"), which the Shift+1…5 bindings run. `go` is the
 * navigation function (SvelteKit's goto). Admin is runnable only when `admin()` says so.
 */
export function registerWorkspaceCommands(
	go: (href: string) => unknown,
	admin: () => boolean = () => false
): () => void {
	const list: Command[] = WORKSPACES.map((w) => ({
		id: `workspace.${w.id}`,
		title: `Go to ${w.label}`,
		group: 'Workspace',
		run: () => {
			go(w.href);
		},
		visible: w.adminOnly ? admin : undefined
	}));
	return registerCommands(list);
}
