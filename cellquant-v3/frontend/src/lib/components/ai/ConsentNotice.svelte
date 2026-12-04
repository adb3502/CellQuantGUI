<!--
  The first-use notice (spec §11.1), per login and per notice version, exactly
  as the engine words it (/ai/status). "Continue" records consent for this
  version; "Not now" records nothing.

  Props: notice {title, body}, version, accept (default: POST /ai/consent),
         onaccepted, ondeclined.
-->
<script lang="ts">
	import './ai.css';
	import { postConsent } from '$lib/ai/client';
	import type { AiNotice } from '$lib/ai/types';

	let {
		notice,
		version,
		accept = postConsent,
		onaccepted,
		ondeclined
	}: {
		notice: AiNotice;
		version: number;
		accept?: (version: number) => Promise<unknown>;
		onaccepted?: () => void;
		ondeclined?: () => void;
	} = $props();

	let busy = $state(false);
	let problem = $state('');

	async function onContinue() {
		busy = true;
		problem = '';
		try {
			await accept(version);
			onaccepted?.();
		} catch (e) {
			problem = e instanceof Error && e.message ? e.message : 'Could not record your answer. Try again.';
		} finally {
			busy = false;
		}
	}
</script>

<section class="consent cq-ai" aria-labelledby="ai-consent-title">
	<h3 id="ai-consent-title">{notice.title}</h3>
	<p>{notice.body}</p>
	{#if problem}<p class="problem" role="alert">{problem}</p>{/if}
	<div class="actions">
		<button type="button" class="primary" disabled={busy} onclick={onContinue}>Continue</button>
		<button type="button" disabled={busy} onclick={() => ondeclined?.()}>Not now</button>
	</div>
</section>

<style>
	.consent {
		padding: var(--cq-s5);
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-md);
		background: var(--cq-p2);
	}
	.consent h3 {
		margin-bottom: var(--cq-s3);
	}
	.consent p {
		color: var(--cq-muted);
		white-space: pre-line;
	}
	.actions {
		display: flex;
		gap: var(--cq-s3);
	}
</style>
