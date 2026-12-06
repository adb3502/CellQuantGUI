<script lang="ts">
	/** Setup's Files panel: the scanned folder as a tree (condition, image set, TIFF), with exclusion. */
	import { Eye, EyeOff, File, Folder, Layers, Undo2 } from 'lucide-svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import Tree from '$lib/ui/Tree.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import type { TreeNode } from '$lib/ui/tree';
	import type { IconComponent } from '$lib/ui/Button.svelte';
	import type { ConditionInfo } from '$api/types';

	let {
		folderName,
		conditions,
		excludedConditions,
		excludedTiffs,
		excludedChannels,
		canUndo,
		onToggleCondition,
		onExcludeSet,
		onExcludeTiff,
		onUndo,
		onShow
	}: {
		folderName: string;
		conditions: ConditionInfo[];
		excludedConditions: ReadonlySet<string>;
		excludedTiffs: ReadonlySet<string>;
		excludedChannels: ReadonlySet<string>;
		canUndo: boolean;
		onToggleCondition: (name: string) => void;
		onExcludeSet: (condition: string, base: string) => void;
		onExcludeTiff: (condition: string, base: string, channel: string) => void;
		onUndo: () => void;
		/** Show this image set (and channel) in the preview. */
		onShow: (condition: string, base: string, channel?: string) => void;
	} = $props();

	const icon = (c: unknown) => c as IconComponent;
	const fileName = (p: string) => p.split(/[\\/]/).pop() ?? p;

	// Node ids: c\0cond, s\0cond\0base, t\0cond\0base\0channel (\0 never occurs in a path).
	const nodes = $derived<TreeNode[]>(
		conditions.map((c) => {
			const condOut = excludedConditions.has(c.name);
			return {
				id: `c\0${c.name}`,
				label: c.name,
				icon: icon(Folder),
				meta: `${c.n_image_sets}`,
				muted: condOut,
				children: c.image_sets.map((s) => ({
					id: `s\0${c.name}\0${s.base_name}`,
					label: s.base_name,
					icon: icon(Layers),
					muted: condOut,
					children: Object.entries(s.channels).map(([ch, path]) => ({
						id: `t\0${c.name}\0${s.base_name}\0${ch}`,
						label: fileName(String(path)),
						icon: icon(File),
						muted:
							condOut || excludedChannels.has(ch) || excludedTiffs.has(`${c.name}/${s.base_name}/${ch}`)
					}))
				}))
			};
		})
	);

	const tiffCount = $derived(conditions.reduce((n, c) => n + c.image_sets.reduce((m, s) => m + Object.keys(s.channels).length, 0), 0));

	let expanded = $state<Set<string>>(new Set());
	let selected = $state<string | null>(null);
	// The first condition starts open, as in a file explorer.
	$effect(() => {
		if (expanded.size === 0 && conditions[0]) expanded = new Set([`c\0${conditions[0].name}`]);
	});

	const sel = $derived(selected ? selected.split('\0') : null);

	function toggle(id: string) {
		const next = new Set(expanded);
		if (next.has(id)) next.delete(id);
		else next.add(id);
		expanded = next;
	}

	function select(id: string) {
		selected = id;
		const [kind, cond, base, ch] = id.split('\0');
		if (kind === 's') onShow(cond, base);
		else if (kind === 't') onShow(cond, base, ch);
		else if (kind === 'c') {
			const first = conditions.find((c) => c.name === cond)?.image_sets[0];
			if (first) onShow(cond, first.base_name);
		}
	}

	const selectedOut = $derived.by(() => {
		if (!sel) return false;
		const [kind, cond, base, ch] = sel;
		if (excludedConditions.has(cond)) return true;
		if (kind === 't') return excludedChannels.has(ch) || excludedTiffs.has(`${cond}/${base}/${ch}`);
		return false;
	});

	function excludeSelected() {
		if (!sel) return;
		const [kind, cond, base, ch] = sel;
		if (kind === 'c') onToggleCondition(cond);
		else if (kind === 's') onExcludeSet(cond, base);
		else if (kind === 't') onExcludeTiff(cond, base, ch);
	}
</script>

<Panel id="files" title="Files" fill meta={`${tiffCount} TIFFs`} data-testid="setup-files">
	{#snippet actions()}
		<IconButton
			label={sel?.[0] === 'c' && selectedOut ? 'Include the selected condition' : 'Exclude the selection'}
			icon={sel?.[0] === 'c' && selectedOut ? Eye : EyeOff}
			disabled={!sel || (sel[0] !== 'c' && selectedOut)}
			onclick={excludeSelected}
		/>
		<IconButton label="Undo the last exclusion" icon={Undo2} disabled={!canUndo} onclick={onUndo} />
	{/snippet}
	<div class="root cq-chrome" title={folderName}><Folder size={12} aria-hidden="true" />{folderName}</div>
	<Tree {nodes} {expanded} {selected} label="Files in the experiment folder" ontoggle={toggle} onselect={select} class="files-tree" />
</Panel>

<style>
	.root {
		display: flex;
		align-items: center;
		gap: 5px;
		height: var(--cq-h-tree);
		padding: 0 var(--cq-s4);
		color: var(--cq-muted);
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
		flex: none;
	}
	:global(.files-tree) {
		flex: 1;
		min-height: 0;
	}
</style>
