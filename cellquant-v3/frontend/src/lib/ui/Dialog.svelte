<script lang="ts" module>
	/** The top-level layer dialogs render into: a direct child of <body>, after the app. */
	function dialogLayer(): HTMLElement | undefined {
		if (typeof document === 'undefined') return undefined; // prerender
		let layer = document.querySelector<HTMLElement>('body > [data-cq-layer="dialogs"]');
		if (!layer) {
			layer = document.createElement('div');
			layer.dataset.cqLayer = 'dialogs';
			document.body.append(layer);
		}
		return layer;
	}
</script>

<script lang="ts">
	import type { Snippet } from 'svelte';
	import { Dialog } from 'bits-ui';
	import { X } from 'lucide-svelte';

	let {
		open,
		title,
		role = 'dialog',
		width = 440,
		initialFocus,
		inline = false,
		onclose,
		children,
		footer,
		class: klass = '',
		'data-testid': testid
	}: {
		open: boolean;
		title: string;
		/** 'alertdialog' for a destructive question: a click outside does not dismiss it. */
		role?: 'dialog' | 'alertdialog';
		width?: number;
		/** A selector inside the dialog for the element that gets focus first (the safe choice). */
		initialFocus?: string;
		/** Render in place instead of in the top-level dialog layer (only for legacy tests). */
		inline?: boolean;
		/** Esc, the close button or (for a plain dialog) a click outside. The owner sets open = false. */
		onclose: () => void;
		children: Snippet;
		footer?: Snippet;
		class?: string;
		'data-testid'?: string;
	} = $props();

	let content = $state<HTMLElement | null>(null);
	// Focus goes back where it was when the dialog opened (bits-ui only does that for its own trigger).
	let returnTo: HTMLElement | null = null;

	$effect.pre(() => {
		if (open) returnTo = document.activeElement instanceof HTMLElement ? document.activeElement : null;
	});

	function onOpenAutoFocus(e: Event) {
		if (!initialFocus) return; // bits-ui focuses the first tabbable element
		e.preventDefault();
		// The content is mounted but our ref may not be bound yet: look once the tick has run.
		const selector = initialFocus;
		setTimeout(() => {
			const el = content?.querySelector<HTMLElement>(selector) ?? content?.querySelector<HTMLElement>('button, input, select, textarea, [tabindex]');
			(el ?? content)?.focus();
		}, 0);
	}

	function onCloseAutoFocus(e: Event) {
		if (returnTo?.isConnected) {
			e.preventDefault();
			returnTo.focus();
		}
		returnTo = null;
	}
</script>

<!-- In a top-level layer, so no ancestor's contain, transform or stacking context can clip it
     or put it under the title bar (review I-5). -->
<Dialog.Root {open} onOpenChange={(o) => !o && onclose()}>
	<Dialog.Portal disabled={inline} to={inline ? undefined : dialogLayer()}>
		<Dialog.Overlay class="cq-dialog-overlay" />
		<Dialog.Content
			bind:ref={content}
			{onOpenAutoFocus}
			{onCloseAutoFocus}
			onInteractOutside={(e) => {
				if (role === 'alertdialog') e.preventDefault();
			}}
		>
			{#snippet child({ props })}
				<div
					{...props}
					{role}
					class="cq-dialog {klass}"
					style:width="min({width}px, calc(100vw - 32px))"
					data-testid={testid}
				>
					<Dialog.Title level={2} class="cq-dialog-title">{title}</Dialog.Title>
					<div class="cq-dialog-body">{@render children()}</div>
					{#if footer}<div class="cq-dialog-foot">{@render footer()}</div>{/if}
					<!-- Last in the DOM, so Tab and the first focus reach the content before it. -->
					<Dialog.Close class="cq-dialog-x" aria-label="Close">
						<X size={13} aria-hidden="true" />
					</Dialog.Close>
				</div>
			{/snippet}
		</Dialog.Content>
	</Dialog.Portal>
</Dialog.Root>

<style>
	:global(.cq-dialog-overlay) {
		position: fixed;
		inset: 0;
		z-index: var(--cq-z-dialog);
		/* Opaque enough to read over Remote Desktop without blur. */
		background: color-mix(in srgb, var(--cq-canvas) 55%, transparent);
	}
	:global(.cq-dialog) {
		position: fixed;
		top: 50%;
		left: 50%;
		z-index: var(--cq-z-dialog);
		max-height: calc(100vh - 64px);
		display: flex;
		flex-direction: column;
		transform: translate(-50%, -50%);
		border: 1px solid var(--cq-palette-line);
		border-radius: var(--cq-r-2xl);
		background: var(--cq-palette);
		box-shadow: var(--cq-e2);
		color: var(--cq-ink);
		font: var(--cq-fs-base) / 1.35 var(--cq-font-ui);
		animation: cq-dialog-in var(--cq-dur) var(--cq-ease);
	}
	@keyframes cq-dialog-in {
		from {
			opacity: 0;
			transform: translate(-50%, -50%) scale(0.98);
		}
	}
	:global(.cq-dialog-title) {
		margin: 0;
		padding: 13px 40px 6px 16px;
		font-size: var(--cq-fs-lg);
		font-weight: 600;
		user-select: none;
	}
	:global(.cq-dialog-x) {
		position: absolute;
		top: 10px;
		right: 10px;
		display: inline-grid;
		place-items: center;
		width: var(--cq-h-control);
		height: var(--cq-h-control);
		padding: 0;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: transparent;
		color: var(--cq-muted);
		cursor: default;
	}
	:global(.cq-dialog-x:hover) {
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
	.cq-dialog-body {
		padding: 4px 16px 16px;
		overflow: auto;
		color: var(--cq-muted);
		user-select: text;
	}
	.cq-dialog-foot {
		display: flex;
		justify-content: flex-end;
		gap: 6px;
		padding: 10px 16px 14px;
		border-top: 1px solid var(--cq-line);
	}
</style>
