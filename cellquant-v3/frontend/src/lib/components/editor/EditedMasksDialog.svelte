<script lang="ts">
	/**
	 * A segmentation run would overwrite masks edited by hand in the editor.
	 * Lists exactly which images, says what each choice does, and makes
	 * overwriting a deliberate second step that names how many images lose
	 * their edits. Skip is the default (focused). The choice is for one run:
	 * nothing here is remembered.
	 */
	import type { EditedImage, EditsUnknown } from '$api/client';
	import Dialog from '$lib/ui/Dialog.svelte';
	import Button from '$lib/ui/Button.svelte';
	import { countOf } from '$lib/ui/number';

	let {
		open,
		count,
		edited,
		unknown = null,
		onchoose
	}: {
		open: boolean;
		count: number;
		edited: EditedImage[];
		/**
		 * Which masks were edited by hand is unknown (CellQuant's record of
		 * edits was damaged): every image that has a mask is listed, and the
		 * choices are to keep all of them or to overwrite them, counted.
		 */
		unknown?: EditsUnknown | null;
		/** `null`: Cancel, nothing is submitted. */
		onchoose: (choice: 'skip' | 'overwrite' | null) => void;
	} = $props();

	let step = $state<'choose' | 'confirm'>('choose');

	$effect(() => {
		if (!open) step = 'choose';
	});

	// The safe default of each step gets focus when the step appears (the dialog focuses the
	// first step's when it opens).
	let shownStep: 'choose' | 'confirm' = 'choose';
	$effect(() => {
		const now = step;
		if (!open || now === shownStep) return;
		shownStep = now;
		setTimeout(() => {
			document.querySelector<HTMLElement>('[data-testid="edited-masks"] [data-default]')?.focus();
		}, 0);
	});

	const images = $derived(countOf(count, 'image'));

	let title = $derived(
		step === 'confirm'
			? unknown
				? `Overwrite ${countOf(count, 'existing mask')}?`
				: `Overwrite the hand edits of ${images}?`
			: unknown
				? 'CellQuant cannot tell which masks were edited by hand'
				: `${images} ${count === 1 ? 'has a mask' : 'have masks'} edited by hand`
	);

	/** Esc: from the confirmation back to the choice; from the choice, Cancel. */
	function onclose() {
		if (step === 'confirm') step = 'choose';
		else onchoose(null);
	}
</script>

<Dialog {open} {title} role="alertdialog" width={480} initialFocus="[data-default]" {onclose} class="edited-masks" data-testid="edited-masks">
	{#if step === 'choose'}
		{#if unknown}
			<p class="msg" data-testid="edits-unknown">
				Its record of hand edits was damaged and set aside{unknown.since ? ` (${new Date(unknown.since).toLocaleString()})` : ''}.
				Until an administrator or the project's owner has checked the masks and cleared this, every image that
				already has a mask counts as edited: {images}.
			</p>
		{:else}
			<p class="msg">Edited in the mask editor:</p>
		{/if}
		<ul class="list">
			{#each edited as e (e.condition + '\u0000' + e.base_name)}
				<li>{e.condition} / {e.base_name}</li>
			{/each}
		</ul>
		<dl class="choices">
			{#if unknown}
				<dt>Skip all existing masks</dt>
				<dd>Every image that has a mask keeps it and is not segmented again. Images without a mask are segmented.</dd>
				<dt>Overwrite</dt>
				<dd>All {countOf(count, 'existing mask')} are replaced, including any edited by hand. This cannot be undone.</dd>
			{:else}
				<dt>Skip edited images</dt>
				<dd>These images keep their edited masks and are not segmented again. Every other image is segmented.</dd>
				<dt>Overwrite edits</dt>
				<dd>These images are segmented again too, and their hand edits are replaced. This cannot be undone.</dd>
			{/if}
		</dl>
	{:else}
		<p class="msg">
			The new segmentation replaces the edited masks of the {images} listed before. The edits cannot be
			recovered. This applies to this run only.
		</p>
	{/if}
	{#snippet footer()}
		{#if step === 'choose'}
			<Button variant="primary" data-default onclick={() => onchoose('skip')}>
				{unknown ? 'Skip all existing masks' : 'Skip edited images'}
			</Button>
			<Button variant="danger" onclick={() => (step = 'confirm')}>{unknown ? 'Overwrite…' : 'Overwrite edits…'}</Button>
			<Button onclick={() => onchoose(null)}>Cancel</Button>
		{:else}
			<Button variant="danger" onclick={() => onchoose('overwrite')}>
				Overwrite {count} edited {count === 1 ? 'image' : 'images'}
			</Button>
			<Button variant="primary" data-default onclick={() => (step = 'choose')}>Back</Button>
		{/if}
	{/snippet}
</Dialog>

<style>
	.msg {
		margin: 0 0 var(--cq-s4);
		line-height: 1.45;
		overflow-wrap: anywhere;
	}
	.list {
		margin: 0 0 var(--cq-s5);
		padding-left: var(--cq-s7);
		max-height: 10em;
		overflow: auto;
		color: var(--cq-ink);
		font: var(--cq-fs-mono) / 1.5 var(--cq-font-mono);
		overflow-wrap: anywhere;
	}
	.choices {
		margin: 0;
	}
	.choices dt {
		color: var(--cq-ink);
		font-weight: 600;
	}
	.choices dd {
		margin: 0 0 var(--cq-s3);
	}
</style>
