<script lang="ts" module>
	// When the last tooltip closed: moving to another within 300 ms shows it at once (spec §7.6).
	let lastClosedAt = -Infinity;
	const DELAY = 500;
	const SKIP = 300;
</script>

<script lang="ts">
	import type { Snippet } from 'svelte';
	import { Tooltip } from 'bits-ui';
	import Kbd from './Kbd.svelte';
	import { keysFor, type Scope } from './seams';

	let {
		label,
		action,
		scope = 'app',
		hint,
		children,
		class: klass = ''
	}: {
		label: string;
		/** A bound action: its first chord is shown next to the label. */
		action?: string;
		scope?: Scope;
		/** A short how-to after the keys ("drag across a cell, release to cut"). */
		hint?: string;
		/** The control the tooltip describes. */
		children: Snippet;
		class?: string;
	} = $props();

	let open = $state(false);
	let delay = $state(DELAY);
	const keys = $derived(action ? keysFor(action, scope)[0] : undefined);

	function onOpenChange(o: boolean) {
		if (!o) lastClosedAt = Date.now();
	}

	// The wrapper must not become a tab stop of its own, and focus arrives on the control inside it.
	function triggerProps(props: Record<string, unknown>) {
		const { tabindex: _t, disabled: _d, onfocus: _f, onblur: _b, type: _ty, ...rest } = props;
		return rest;
	}
</script>

<Tooltip.Provider delayDuration={delay} skipDelayDuration={SKIP}>
	<!-- The tip is not hoverable (pointer-events: none), so leaving the trigger closes it. -->
	<Tooltip.Root bind:open {onOpenChange} disableHoverableContent>
		<Tooltip.Trigger>
			{#snippet child({ props })}
				<span
					{...triggerProps(props)}
					class="cq-tooltip-trigger {klass}"
					role="presentation"
					onpointerenter={() => (delay = Date.now() - lastClosedAt < SKIP ? 0 : DELAY)}
					onfocusin={() => (open = true)}
					onfocusout={() => (open = false)}
				>
					{@render children()}
				</span>
			{/snippet}
		</Tooltip.Trigger>
		<Tooltip.Portal>
			<Tooltip.Content side="bottom" sideOffset={6} collisionPadding={8}>
				{#snippet child({ wrapperProps, props, open: shown })}
					{#if shown}
						<div {...wrapperProps}>
							<div {...props} class="cq-tooltip" role="tooltip" data-cq-tooltip>
								<span class="label">{label}</span>
								{#if keys}<Kbd {keys} />{/if}
								{#if hint}<span class="hint">{hint}</span>{/if}
							</div>
						</div>
					{/if}
				{/snippet}
			</Tooltip.Content>
		</Tooltip.Portal>
	</Tooltip.Root>
</Tooltip.Provider>

<style>
	.cq-tooltip-trigger {
		display: inline-flex;
	}
	.cq-tooltip {
		display: flex;
		align-items: center;
		gap: 8px;
		max-width: 360px;
		padding: 5px 8px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-md);
		background: var(--cq-tooltip);
		color: var(--cq-ink);
		font: var(--cq-fs-base) / 1.35 var(--cq-font-ui);
		white-space: nowrap;
		pointer-events: none;
		z-index: var(--cq-z-tooltip);
	}
	.hint {
		color: var(--cq-muted);
	}
</style>
