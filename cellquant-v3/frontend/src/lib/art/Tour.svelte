<!--
  The first-run tour as a figure plate: the micrograph for the step fills the left, its
  outlines doing what that step does (once, when the step opens); the ruled column on the
  right says what the step is and how to get there.
  Keyboard: Left/Right move between steps, Esc closes, Tab stays inside; focus goes back to
  where it was when the tour closes.
-->
<script lang="ts">
	import { goto } from '$app/navigation';
	import { tick } from 'svelte';
	import Button from '$lib/ui/Button.svelte';
	import CellPlate from './CellPlate.svelte';
	import PlateCaption from './PlateCaption.svelte';
	import Logo from './Logo.svelte';
	import { TOUR, closeTour, tourOpen } from './tour';

	let index = $state(0);
	let dialog = $state<HTMLElement | null>(null);
	let returnTo: HTMLElement | null = null;

	const step = $derived(TOUR[index]);
	const last = $derived(index === TOUR.length - 1);

	$effect(() => {
		if (!$tourOpen) return;
		returnTo = document.activeElement instanceof HTMLElement ? document.activeElement : null;
		index = 0;
		void tick().then(() => {
			const first = dialog?.querySelector<HTMLElement>('[data-autofocus] button');
			(first ?? dialog)?.focus();
		});
		return () => {
			const el = returnTo;
			returnTo = null;
			if (el?.isConnected) queueMicrotask(() => el.focus());
		};
	});

	function close() {
		closeTour();
	}

	function finish(href?: string) {
		closeTour();
		if (href) void goto(href);
	}

	function move(by: number) {
		index = Math.min(TOUR.length - 1, Math.max(0, index + by));
	}

	function focusables(): HTMLElement[] {
		return Array.from(
			dialog?.querySelectorAll<HTMLElement>('button:not([disabled]), [href], [tabindex]:not([tabindex="-1"])') ?? []
		);
	}

	function onkeydown(e: KeyboardEvent) {
		if (e.key === 'Escape') {
			e.preventDefault();
			e.stopPropagation();
			close();
		} else if (e.key === 'ArrowRight' && !(e.target instanceof HTMLInputElement)) {
			e.preventDefault();
			move(1);
		} else if (e.key === 'ArrowLeft' && !(e.target instanceof HTMLInputElement)) {
			e.preventDefault();
			move(-1);
		} else if (e.key === 'Tab') {
			const f = focusables();
			if (f.length === 0) return;
			const first = f[0];
			const lastEl = f[f.length - 1];
			if (e.shiftKey && document.activeElement === first) {
				e.preventDefault();
				lastEl.focus();
			} else if (!e.shiftKey && document.activeElement === lastEl) {
				e.preventDefault();
				first.focus();
			}
		}
		// Every other key stays in the tour: app shortcuts must not act behind it.
		e.stopPropagation();
	}
</script>

{#if $tourOpen}
	<div
		class="tour"
		role="dialog"
		aria-modal="true"
		aria-labelledby="tour-title"
		aria-describedby="tour-body"
		tabindex="-1"
		bind:this={dialog}
		{onkeydown}
		data-testid="tour"
	>
		{#key step.id}
			<CellPlate id={step.art} motif={step.motif} class="tour-plate" />
		{/key}
		<aside class="column">
			<header class="brand">
				<Logo size={22} />
				<span>A tour of CellQuant</span>
				<span class="count" aria-label="Step {index + 1} of {TOUR.length}">{index + 1} of {TOUR.length}</span>
			</header>
			<ol class="steps" aria-label="Steps">
				{#each TOUR as s, i (s.id)}
					<li>
						<button
							type="button"
							class:current={i === index}
							aria-current={i === index ? 'step' : undefined}
							onclick={() => (index = i)}>{s.title.split(':')[0]}</button
						>
					</li>
				{/each}
			</ol>
			<div class="text">
				<h2 id="tour-title">{step.title}</h2>
				<p id="tour-body">{step.body}</p>
			</div>
			<div class="nav">
				{#if last}
					<span data-autofocus><Button variant="primary" onclick={() => finish()}>Start working</Button></span>
				{:else}
					<span data-autofocus><Button variant="primary" onclick={() => move(1)} keys="Right">Next</Button></span>
				{/if}
				{#if index > 0}<Button onclick={() => move(-1)}>Back</Button>{/if}
				<Button variant="ghost" onclick={close} keys="Esc">{last ? 'Close' : 'Skip the tour'}</Button>
			</div>
			<PlateCaption id={step.art} compact class="tour-caption" />
		</aside>
	</div>
{/if}

<style>
	.tour {
		position: fixed;
		inset: var(--cq-h-title) 0 0 0;
		z-index: var(--cq-z-dialog);
		display: grid;
		grid-template-columns: minmax(0, 1fr) 360px;
		background: #000;
		outline: none;
	}
	.tour :global(.tour-plate) {
		height: 100%;
		min-height: 0;
	}
	.column {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s7);
		min-height: 0;
		overflow: auto;
		padding: var(--cq-s8);
		background: var(--cq-p0);
		border-left: 1px solid var(--cq-line);
	}
	.brand {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		padding-bottom: var(--cq-s6);
		border-bottom: 1px solid var(--cq-line);
		color: var(--cq-ink);
		font-weight: 600;
	}
	.count {
		margin-left: auto;
		color: var(--cq-faint-aa);
		font-weight: 400;
		font-variant-numeric: tabular-nums;
	}
	.steps {
		display: flex;
		flex-direction: column;
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.steps li {
		border-bottom: 1px solid var(--cq-line-2);
	}
	.steps button {
		width: 100%;
		height: var(--cq-h-row);
		padding: 0 var(--cq-s4);
		border: 0;
		background: none;
		color: var(--cq-muted);
		font: inherit;
		font-size: var(--cq-fs-md);
		text-align: left;
		cursor: default;
	}
	.steps button:hover {
		color: var(--cq-ink);
		background: var(--cq-p2);
	}
	.steps button.current {
		color: var(--cq-ink);
		font-weight: 600;
		background: var(--cq-p2);
	}
	.steps button:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.text h2 {
		margin: 0 0 var(--cq-s5);
		color: var(--cq-ink);
		font-size: var(--cq-fs-xl);
		font-weight: 600;
		line-height: 1.25;
	}
	.text p {
		margin: 0;
		max-width: 44ch;
		color: var(--cq-muted);
		font-size: var(--cq-fs-md);
		line-height: 1.55;
	}
	.nav {
		display: flex;
		flex-wrap: wrap;
		gap: var(--cq-s4);
	}
	.column :global(.tour-caption) {
		margin-top: auto;
		padding-top: var(--cq-s6);
		border-top: 1px solid var(--cq-line);
	}
</style>
