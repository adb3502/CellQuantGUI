/**
 * The runtime of one dock: a row of columns (Dock) or a stack of panels (DockStack). Items
 * register in DOM order; the group works out their sizes, remembers them per workspace, and
 * gives each splitter its range. Pure maths lives in dock.ts.
 */
import { getContext, setContext } from 'svelte';
import { get } from 'svelte/store';
import { persisted } from './seams';
import { clampSizes, COLLAPSED_SIZE, FILL_MIN, sanitizeLayout, type ColumnSpec, type Layout } from './dock';

export interface DockItem {
	id: string;
	label: string;
	size: number | 'fill';
	min: number;
	max?: number;
	collapsible: boolean;
}

const GROUP = Symbol('cq.dock.group');
const PATH = Symbol('cq.dock.path');
/** One px between items: the gutter line (spec §7.3). */
export const GUTTER = 1;

/** A CSS custom property name for an item id. */
export const sizeVar = (id: string) => `--cq-size-${id.replace(/[^\w-]/g, '_')}`;

export class DockGroup {
	readonly key: string;
	readonly direction: 'row' | 'column';
	items = $state<DockItem[]>([]);
	layout = $state<Layout>({});
	/** The group's length along its axis, once measured; 0 before. */
	measured = $state(0);
	/** Collapsed by the shell (a narrow window), on top of the person's own state; never saved. */
	forced = $state<ReadonlySet<string>>(new Set());
	/** Asked when the person tries to expand a column the shell has collapsed. */
	onexpandrequest: ((id: string) => void) | undefined = undefined;
	root: HTMLElement | null = null;
	private store: ReturnType<typeof persisted<unknown>>;

	constructor(key: string, direction: 'row' | 'column') {
		this.key = key;
		this.direction = direction;
		this.store = persisted<unknown>(key, {}, { scope: 'login' });
		// Anything malformed in storage is dropped item by item, never trusted (Review Focus 4).
		this.layout = sanitizeLayout(get(this.store));
	}

	/**
	 * Follow the store while mounted (review I-2): a login change re-reads the new person's layout
	 * and a cleared store (Reset layout) puts the defaults back on a live dock. Returns the cleanup.
	 */
	connect(): () => void {
		return this.store.subscribe((v) => (this.layout = sanitizeLayout(v)));
	}

	register(item: DockItem): () => void {
		this.items.push(item);
		return () => {
			const i = this.items.findIndex((x) => x.id === item.id);
			if (i >= 0) this.items.splice(i, 1);
		};
	}

	/** Room for the items: measured, or the window before layout exists (and in jsdom). */
	available = $derived.by(() => {
		const whole =
			this.measured ||
			(typeof window === 'undefined' ? 1024 : this.direction === 'row' ? window.innerWidth : window.innerHeight);
		return whole - GUTTER * Math.max(0, this.items.length - 1);
	});

	collapsed = $derived(
		new Set(
			this.items
				.filter((i) => i.collapsible && (this.forced.has(i.id) || this.layout[i.id]?.collapsed))
				.map((i) => i.id)
		)
	);

	private specs = $derived(this.items.map<ColumnSpec>((i) => ({ id: i.id, size: i.size, min: i.min, max: i.max })));

	/** The size of every fixed, expanded item. */
	sizes = $derived.by(() => {
		const saved: Record<string, number> = {};
		for (const [id, l] of Object.entries(this.layout)) if (l.size !== undefined) saved[id] = l.size;
		return clampSizes(this.specs, saved, this.available, this.collapsed);
	});

	/** The CSS variables the group's root carries: one size per fixed item. */
	vars = $derived(
		this.items
			.filter((i) => i.size !== 'fill')
			.map((i) => `${sizeVar(i.id)}: ${this.isCollapsed(i.id) ? COLLAPSED_SIZE : this.sizes[i.id]}px`)
			.join('; ')
	);

	isCollapsed(id: string): boolean {
		return this.collapsed.has(id);
	}

	sizeOf(id: string): number {
		return this.isCollapsed(id) ? COLLAPSED_SIZE : (this.sizes[id] ?? 0);
	}

	/** The size an item has, or comes back to when expanded: what its splitter reports. */
	expandedSize(id: string): number {
		const item = this.items.find((i) => i.id === id);
		if (!item || item.size === 'fill') return 0;
		if (this.sizes[id] !== undefined) return this.sizes[id];
		const v = this.layout[id]?.size ?? item.size;
		return Math.round(Math.min(item.max ?? Infinity, Math.max(item.min, v)));
	}

	/** An item's largest size now: its max, and never so big the fill item drops under FILL_MIN. */
	maxFor(id: string): number {
		const item = this.items.find((i) => i.id === id);
		if (!item) return 0;
		const others = this.items
			.filter((i) => i.id !== id && i.size !== 'fill')
			.reduce((sum, i) => sum + this.sizeOf(i.id), 0);
		const hasFill = this.items.some((i) => i.size === 'fill');
		const room = this.available - others - (hasFill ? FILL_MIN : 0);
		return Math.max(item.min, Math.min(item.max ?? Infinity, room));
	}

	/** Where an item's splitter goes: on the edge that faces the fill item. */
	side(id: string): 'before' | 'after' {
		const fill = this.items.findIndex((i) => i.size === 'fill');
		const at = this.items.findIndex((i) => i.id === id);
		return fill >= 0 && at > fill ? 'after' : 'before';
	}

	/** During a drag: write the one CSS variable; nothing re-renders. */
	preview(id: string, size: number) {
		this.root?.style.setProperty(sizeVar(id), `${size}px`);
	}

	commit(id: string, size: number) {
		this.save({ ...this.layout, [id]: { ...this.layout[id], size: Math.round(size) } });
	}

	toggle(id: string) {
		if (this.forced.has(id)) {
			// The shell collapsed it for the window size: it decides (e.g. opens it as an overlay).
			this.onexpandrequest?.(id);
			return;
		}
		const cur = this.layout[id] ?? {};
		this.save({ ...this.layout, [id]: { ...cur, collapsed: !cur.collapsed } });
	}

	reset(id: string) {
		const { size: _drop, ...rest } = this.layout[id] ?? {};
		this.save({ ...this.layout, [id]: rest });
	}

	private save(next: Layout) {
		this.layout = next;
		this.store.set(next);
	}
}

/** Called by Dock: the layout key is layout.{workspace} for a top-level dock, layout.{parent}.{id} below it. */
export function provideGroup(id: string, direction: 'row' | 'column'): DockGroup {
	const parent = getContext<string | undefined>(PATH);
	const path = parent ? `${parent}.${id}` : id;
	setContext(PATH, path);
	const group = new DockGroup(`layout.${path}`, direction);
	setContext(GROUP, group);
	return group;
}

/** The dock path (workspace, then nested stack ids) of whatever is inside a Dock; null outside any. */
export function dockPath(): string | null {
	return getContext<string | undefined>(PATH) ?? null;
}

/** The group an item belongs to, if it sits directly in one. */
export function groupOf(): DockGroup | null {
	return getContext<DockGroup | null>(GROUP) ?? null;
}

/** Items call this for their children: what is inside an item is not in the item's group. */
export function endGroup(): void {
	setContext(GROUP, null);
}
