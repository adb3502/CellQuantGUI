<script lang="ts">
	import type { Snippet } from 'svelte';
	import Dialog from '$lib/ui/Dialog.svelte';
	import Button from '$lib/ui/Button.svelte';

	interface DialogAction {
		label: string;
		/** 'danger' is the quiet, dismissive style these dialogs have always used (Cancel, Discard). */
		variant: 'primary' | 'secondary' | 'danger';
		onclick: () => void;
	}

	let {
		open = false,
		title = '',
		message = '',
		actions = [],
		body
	}: {
		open: boolean;
		title: string;
		message: string;
		actions: DialogAction[];
		body?: Snippet;
	} = $props();

	// The safe choice gets focus first and is what Esc does: a Cancel if there is one, else the
	// secondary action ("Keep working", "Decide later"). With neither, Esc leaves the dialog up.
	const safe = $derived(
		actions.findIndex((a) => /^cancel$/i.test(a.label.trim())) >= 0
			? actions.findIndex((a) => /^cancel$/i.test(a.label.trim()))
			: actions.findIndex((a) => a.variant === 'secondary')
	);

	const BUTTON_VARIANT = { primary: 'primary', secondary: 'default', danger: 'ghost' } as const;
</script>

<!-- A confirmation interrupts and needs an answer: an alertdialog (spec §9). -->
<Dialog
	{open}
	{title}
	role="alertdialog"
	initialFocus="[data-cq-safe]"
	onclose={() => {
		if (safe >= 0) actions[safe].onclick();
	}}
>
	{#if body}
		{@render body()}
	{:else}
		<p class="dialog-message">{message}</p>
	{/if}
	{#snippet footer()}
		{#each actions as action, i (i)}
			<Button variant={BUTTON_VARIANT[action.variant]} onclick={action.onclick} data-cq-safe={i === safe ? '' : undefined}>
				{action.label}
			</Button>
		{/each}
	{/snippet}
</Dialog>

<style>
	.dialog-message {
		margin: 0;
		line-height: 1.5;
	}
</style>
