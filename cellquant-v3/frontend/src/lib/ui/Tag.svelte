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

<!--
	A flag is never colour alone: the tag always carries its word (spec §13).
	Plain text, like a value in a printed table: no pill. Colour only on the
	exception (bad, warn); routine words (ok, muted, accent) are ink or muted text.
-->
<span class="cq-tag {tone} {klass}" data-testid={testid}>{@render children()}</span>

<style>
	.cq-tag {
		display: inline;
		font-size: inherit;
		white-space: nowrap;
	}
	.bad {
		color: var(--cq-bad);
		font-weight: 600;
	}
	.warn {
		color: var(--cq-warn);
		font-weight: 600;
	}
	.ok,
	.accent {
		color: var(--cq-ink);
	}
	.muted {
		color: var(--cq-muted);
	}
</style>
