<script lang="ts" module>
	export type TagTone = 'bad' | 'warn' | 'ok' | 'muted' | 'accent';
</script>

<script lang="ts">
	import type { Snippet } from 'svelte';

	let {
		tone,
		children,
		class: klass = '',
		'data-testid': testid
	}: { tone: TagTone; children: Snippet; class?: string; 'data-testid'?: string } = $props();
</script>

<!-- A flag is never colour alone: the tag always carries its word (spec §13). -->
<span class="cq-tag {tone} {klass}" data-testid={testid}>{@render children()}</span>

<style>
	.cq-tag {
		display: inline-flex;
		align-items: center;
		height: 15px;
		padding: 0 5px;
		border-radius: var(--cq-r-xs);
		font-size: var(--cq-fs-xs);
		font-weight: 600;
		white-space: nowrap;
	}
	.bad {
		background: var(--cq-bad-soft);
		color: var(--cq-bad);
	}
	.warn {
		background: var(--cq-warn-soft);
		color: var(--cq-warn);
	}
	.ok {
		background: var(--cq-p3);
		color: var(--cq-ok);
	}
	.muted {
		background: var(--cq-p3);
		color: var(--cq-muted);
	}
	.accent {
		background: var(--cq-accent-soft);
		color: var(--cq-accent);
	}
</style>
