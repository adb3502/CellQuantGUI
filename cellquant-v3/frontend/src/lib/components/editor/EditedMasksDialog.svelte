<script lang="ts">
	/**
	 * A segmentation run would overwrite masks edited by hand in the editor.
	 * Lists exactly which images, says what each choice does, and makes
	 * overwriting a deliberate second step that names how many images lose
	 * their edits. Skip is the default (focused). The choice is for one run:
	 * nothing here is remembered.
	 */
	import type { EditedImage, EditsUnknown } from '$api/client';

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
	let card = $state<HTMLElement | null>(null);

	$effect(() => {
		if (!open) step = 'choose';
	});

	// Focus the safe default of each step when it appears.
	$effect(() => {
		void step;
		if (open && card) {
			const el = card.querySelector<HTMLButtonElement>('[data-default]');
			el?.focus();
		}
	});

	function onkeydown(e: KeyboardEvent) {
		if (e.key === 'Escape') {
			e.preventDefault();
			if (step === 'confirm') step = 'choose';
			else onchoose(null);
		}
	}
</script>

{#if open}
	<div class="dialog-backdrop" role="presentation">
		<!-- svelte-ignore a11y_no_noninteractive_element_interactions -->
		<div class="dialog-card edited-masks" role="dialog" aria-modal="true" aria-label="Masks edited by hand"
			tabindex="-1" bind:this={card} {onkeydown}>
			{#if step === 'choose' && unknown}
				<h3 class="dialog-title font-display">CellQuant cannot tell which masks were edited by hand.</h3>
				<p class="dialog-message font-ui" data-testid="edits-unknown">
					Its record of hand edits was damaged and set aside{unknown.since ? ` (${new Date(unknown.since).toLocaleString()})` : ''}.
					Until an administrator or the project's owner has checked the masks and cleared this, every image that
					already has a mask counts as edited: {count} image(s).
				</p>
				<ul class="edited-list font-mono">
					{#each edited as e (e.condition + '\u0000' + e.base_name)}
						<li>{e.condition} / {e.base_name}</li>
					{/each}
				</ul>
				<dl class="choices font-ui">
					<dt>Skip all existing masks</dt>
					<dd>Every image that has a mask keeps it and is not segmented again. Images without a mask are segmented.</dd>
					<dt>Overwrite</dt>
					<dd>All {count} existing mask(s) are replaced, including any edited by hand. This cannot be undone.</dd>
				</dl>
				<div class="dialog-actions">
					<button class="dialog-btn primary" data-default onclick={() => onchoose('skip')}>Skip all existing masks</button>
					<button class="dialog-btn danger" onclick={() => (step = 'confirm')}>Overwrite…</button>
					<button class="dialog-btn secondary" onclick={() => onchoose(null)}>Cancel</button>
				</div>
			{:else if step === 'choose'}
				<h3 class="dialog-title font-display">{count} image(s) have masks edited by hand.</h3>
				<p class="dialog-message font-ui">Edited in the mask editor:</p>
				<ul class="edited-list font-mono">
					{#each edited as e (e.condition + '\u0000' + e.base_name)}
						<li>{e.condition} / {e.base_name}</li>
					{/each}
				</ul>
				<dl class="choices font-ui">
					<dt>Skip edited images</dt>
					<dd>These images keep their edited masks and are not segmented again. Every other image is segmented.</dd>
					<dt>Overwrite edits</dt>
					<dd>These images are segmented again too, and their hand edits are replaced. This cannot be undone.</dd>
				</dl>
				<div class="dialog-actions">
					<button class="dialog-btn primary" data-default onclick={() => onchoose('skip')}>Skip edited images</button>
					<button class="dialog-btn danger" onclick={() => (step = 'confirm')}>Overwrite edits…</button>
					<button class="dialog-btn secondary" onclick={() => onchoose(null)}>Cancel</button>
				</div>
			{:else}
				<h3 class="dialog-title font-display">
					{unknown ? `Overwrite ${count} existing mask(s)?` : `Overwrite the hand edits of ${count} image(s)?`}
				</h3>
				<p class="dialog-message font-ui">
					The new segmentation replaces the edited masks of the {count} image(s) listed before. The edits
					cannot be recovered. This applies to this run only.
				</p>
				<div class="dialog-actions">
					<button class="dialog-btn danger" onclick={() => onchoose('overwrite')}>Overwrite {count} edited image(s)</button>
					<button class="dialog-btn primary" data-default onclick={() => (step = 'choose')}>Back</button>
				</div>
			{/if}
		</div>
	</div>
{/if}

<style>
	.dialog-backdrop {
		position: fixed;
		inset: 0;
		background: rgba(0, 0, 0, 0.5);
		display: flex;
		align-items: center;
		justify-content: center;
		z-index: 1000;
	}
	.dialog-card {
		background: var(--bg-elevated);
		border: 1px solid var(--border);
		border-radius: var(--radius-lg, 12px);
		padding: 24px;
		max-width: 520px;
		width: 90%;
		box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
		overflow-wrap: anywhere;
	}
	.dialog-title {
		margin: 0 0 8px;
		font-size: 16px;
		font-weight: 600;
		color: var(--text);
	}
	.dialog-message {
		margin: 0 0 8px;
		font-size: 13px;
		color: var(--text-muted);
		line-height: 1.5;
	}
	.edited-list {
		margin: 0 0 12px;
		padding-left: 18px;
		max-height: 10em;
		overflow: auto;
		font-size: 12px;
	}
	.choices {
		margin: 0 0 16px;
		font-size: 13px;
	}
	.choices dt {
		font-weight: 600;
	}
	.choices dd {
		margin: 0 0 6px;
		color: var(--text-muted);
	}
	.dialog-actions {
		display: flex;
		gap: 8px;
		justify-content: flex-end;
		flex-wrap: wrap;
	}
	.dialog-btn {
		padding: 6px 14px;
		border-radius: 6px;
		border: 1px solid var(--border);
		cursor: pointer;
		font-size: 13px;
	}
	.dialog-btn.primary {
		background: var(--accent);
		color: var(--bg);
	}
	.dialog-btn.danger {
		color: var(--error, #c0392b);
	}
</style>
