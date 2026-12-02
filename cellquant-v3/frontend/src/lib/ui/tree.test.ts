import { afterEach, describe, expect, it, vi } from 'vitest';
import { flushSync } from 'svelte';
import { cleanup, key, render, click } from './test-utils';
import { flatten, type TreeNode } from './tree';
import Tree from './Tree.svelte';

const NODES: TreeNode[] = [
	{
		id: 'root',
		label: '2026-11-28_HeLa',
		children: [
			{ id: 'control', label: 'Control', meta: '36', children: [{ id: 'c1', label: 'Control_s01_C1.tif' }, { id: 'c2', label: 'Control_s01_C2.tif', muted: true }] },
			{ id: 'h2o2', label: 'H2O2_100uM', meta: '18', children: [{ id: 'h1', label: 'H2O2_s01_C1.tif' }] }
		]
	}
];

afterEach(cleanup);

describe('flatten', () => {
	it('lists roots and the children of expanded nodes, depth first, with levels and positions', () => {
		const rows = flatten(NODES, new Set(['root', 'control']));
		expect(rows.map((r) => [r.node.id, r.level, r.expanded, r.posinset, r.setsize])).toEqual([
			['root', 1, true, 1, 1],
			['control', 2, true, 1, 2],
			['c1', 3, false, 1, 2],
			['c2', 3, false, 2, 2],
			['h2o2', 2, false, 2, 2]
		]);
		expect(rows[2].parentId).toBe('control');
		expect(rows[4].hasChildren).toBe(true);
		expect(rows[2].hasChildren).toBe(false);
	});

	it('handles a deep tree without recursion', () => {
		let node: TreeNode = { id: 'leaf', label: 'leaf' };
		const ids = new Set<string>();
		for (let d = 0; d < 20_000; d++) {
			node = { id: `n${d}`, label: `n${d}`, children: [node] };
			ids.add(`n${d}`);
		}
		expect(flatten([node], ids)).toHaveLength(20_001);
	});
});

describe('Tree', () => {
	function setup(expanded: string[], selected: string | null) {
		const ontoggle = vi.fn();
		const onselect = vi.fn();
		const { target } = render(Tree, { nodes: NODES, expanded: new Set(expanded), selected, label: 'Files', ontoggle, onselect });
		const tree = target.querySelector('[role=tree]') as HTMLElement;
		return { target, tree, ontoggle, onselect };
	}

	it('Tree: ←/→ collapse and expand, ↑/↓ move, aria-level and aria-expanded', () => {
		const { tree, ontoggle, onselect } = setup(['root', 'control'], 'control');
		expect(tree.getAttribute('aria-label')).toBe('Files');
		expect(tree.tabIndex).toBe(0);
		const items = [...tree.querySelectorAll('[role=treeitem]')];
		expect(items.map((i) => i.getAttribute('aria-level'))).toEqual(['1', '2', '3', '3', '2']);
		expect(items[1].getAttribute('aria-expanded')).toBe('true');
		expect(items[4].getAttribute('aria-expanded')).toBe('false');
		expect(items[2].hasAttribute('aria-expanded')).toBe(false); // a leaf
		expect(items[1].getAttribute('aria-selected')).toBe('true');
		expect(tree.getAttribute('aria-activedescendant')).toBe(items[1].id);
		expect(items[4].getAttribute('aria-setsize')).toBe('2');
		expect(items[4].getAttribute('aria-posinset')).toBe('2');

		key(tree, 'ArrowLeft'); // expanded: collapse
		expect(ontoggle).toHaveBeenLastCalledWith('control');
		key(tree, 'ArrowDown');
		expect(onselect).toHaveBeenLastCalledWith('c1');
		key(tree, 'ArrowUp');
		expect(onselect).toHaveBeenLastCalledWith('root');
		key(tree, 'End');
		expect(onselect).toHaveBeenLastCalledWith('h2o2');
		key(tree, 'Home');
		expect(onselect).toHaveBeenLastCalledWith('root');
	});

	it('→ on a collapsed node expands it, → on an open one moves to its first child; ← on a leaf goes to its parent', () => {
		const a = setup(['root'], 'h2o2');
		key(a.tree, 'ArrowRight');
		expect(a.ontoggle).toHaveBeenLastCalledWith('h2o2');
		cleanup();

		const b = setup(['root', 'control'], 'control');
		key(b.tree, 'ArrowRight');
		expect(b.onselect).toHaveBeenLastCalledWith('c1');
		expect(b.ontoggle).not.toHaveBeenCalled();
		cleanup();

		const c = setup(['root', 'control'], 'c2');
		key(c.tree, 'ArrowLeft');
		expect(c.onselect).toHaveBeenLastCalledWith('control');
	});

	it('a click selects; a click on the twisty toggles; meta and muted rows show', () => {
		const { target, ontoggle, onselect } = setup(['root', 'control'], null);
		const items = [...target.querySelectorAll('[role=treeitem]')] as HTMLElement[];
		click(items[2]);
		expect(onselect).toHaveBeenLastCalledWith('c1');
		click(items[4].querySelector('.twisty')!);
		expect(ontoggle).toHaveBeenLastCalledWith('h2o2');
		expect(items[1].textContent).toContain('36');
		expect(items[3].classList.contains('muted')).toBe(true);
	});

	it('is virtualised: a 10 000-file folder renders a bounded number of rows', () => {
		const big: TreeNode[] = [{ id: 'f', label: 'f', children: Array.from({ length: 10_000 }, (_, i) => ({ id: `t${i}`, label: `t${i}.tif` })) }];
		const { target } = render(Tree, { nodes: big, expanded: new Set(['f']), selected: null, label: 'Files', ontoggle: () => {}, onselect: () => {} });
		const items = target.querySelectorAll('[role=treeitem]');
		expect(items.length).toBeLessThanOrEqual(80);
		const body = target.querySelector('.cq-tree-rows') as HTMLElement;
		expect(body.style.paddingBottom).toBe(`${(10_001 - items.length) * 20}px`);
		flushSync();
	});
});
