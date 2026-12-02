import type { IconComponent } from './Button.svelte';

export interface TreeNode {
	id: string;
	label: string;
	icon?: IconComponent;
	/** Right-aligned, e.g. a file count. */
	meta?: string;
	/** Shown receded (an excluded file). */
	muted?: boolean;
	children?: TreeNode[];
}

/** One visible row of a tree: what the virtualised list renders. */
export interface FlatNode {
	node: TreeNode;
	/** 1 for a root (aria-level). */
	level: number;
	parentId: string | null;
	hasChildren: boolean;
	expanded: boolean;
	/** 1-based position among its siblings, and their number (aria-posinset / aria-setsize). */
	posinset: number;
	setsize: number;
}

/** The rows a tree shows: every root, and the children of each expanded node, depth first. */
export function flatten(nodes: readonly TreeNode[], expanded: ReadonlySet<string>): FlatNode[] {
	const out: FlatNode[] = [];
	// Iterative, so a deep folder tree cannot overflow the stack.
	const stack: { nodes: readonly TreeNode[]; i: number; level: number; parentId: string | null }[] = [
		{ nodes, i: 0, level: 1, parentId: null }
	];
	while (stack.length) {
		const top = stack[stack.length - 1];
		if (top.i >= top.nodes.length) {
			stack.pop();
			continue;
		}
		const node = top.nodes[top.i++];
		const hasChildren = !!node.children && node.children.length > 0;
		const isOpen = hasChildren && expanded.has(node.id);
		out.push({
			node,
			level: top.level,
			parentId: top.parentId,
			hasChildren,
			expanded: isOpen,
			posinset: top.i,
			setsize: top.nodes.length
		});
		if (isOpen) stack.push({ nodes: node.children!, i: 0, level: top.level + 1, parentId: node.id });
	}
	return out;
}
