/** A menu's contents as data: the menu bar, dropdowns and context menus all render this. */
export type MenuItem =
	| { kind: 'item'; id: string; label: string; keys?: string; disabled?: boolean; checked?: boolean; run: () => void }
	| { kind: 'separator' }
	| { kind: 'submenu'; label: string; items: MenuItem[] };

/** Drops leading, trailing and doubled separators (left behind when hidden items are filtered out). */
export function tidySeparators(items: MenuItem[]): MenuItem[] {
	const out: MenuItem[] = [];
	for (const item of items) {
		if (item.kind === 'separator' && (out.length === 0 || out[out.length - 1].kind === 'separator')) continue;
		out.push(item.kind === 'submenu' ? { ...item, items: tidySeparators(item.items) } : item);
	}
	while (out.length && out[out.length - 1].kind === 'separator') out.pop();
	return out;
}
