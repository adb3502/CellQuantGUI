<!--
  The first-use notice (spec §11.1), per login and per notice version, exactly
  as the engine words it (/ai/status). "Continue" records consent for this
  version; "Not now" records nothing.

  Props: notice {title, body}, version, accept (default: POST /ai/consent),
         onaccepted, ondeclined.
-->
<script lang="ts">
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

<section class="consent" aria-labelledby="ai-consent-title">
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
		padding: 10px;
		border: 1px solid var(--border, #ccc);
		border-radius: 6px;
	}
	.consent h3 {
		margin: 0 0 6px;
	}
	.problem {
		color: var(--danger, #b00020);
	}
	.actions {
		display: flex;
		gap: 6px;
	}
</style>
