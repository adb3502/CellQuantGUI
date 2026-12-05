<script lang="ts">
	/**
	 * "Results are out of date": masks were edited in the editor since the
	 * results were computed. Says what is out of date, how many images, and
	 * offers one button that updates just those, with the last run's settings.
	 * Never blocks anything: it is a line above the results, not a dialog.
	 *
	 * Refreshes when mounted, when the session changes, and whenever the
	 * editor reports a save ("saved"). Names from the dataset are text only.
	 */
	import { onDestroy, onMount } from 'svelte';
	import {
		ApiError,
		apiErrorMessage,
		clearEditsUnknown,
		getSegmentationStatus,
		getStaleResults,
		updateQuantification,
		updateVideo,
		type StaleResults
	} from '$api/client';
	import { onSaveEvent } from '$lib/editor/core';
	import { get } from 'svelte/store';
	import { sessionId as windowSession } from '$stores/session';

	let {
		kind,
		sessionId,
		onupdated
	}: {
		/** `ctcf`: the Results page; `video`: the Video page. */
		kind: 'ctcf' | 'video';
		sessionId: string | null;
		/** Runs after an update finished: the page reloads its tables. */
		onupdated?: () => void;
	} = $props();

	let stale = $state.raw<StaleResults | null>(null);
	let updating = $state(false);
	let error = $state('');
	let unlisten: (() => void) | null = null;
	let destroyed = false;

	const POLL_MS = 1000;
	/**
	 * A save is reported while the window may be switching projects (a scan
	 * saves the open image, then replaces the session): the banner asks a
	 * moment later, for the session it then shows, never for one already gone.
	 */
	const SAVE_REFRESH_MS = 250;
	let saveTimer: ReturnType<typeof setTimeout> | null = null;

	function refreshSoon() {
		if (saveTimer !== null) clearTimeout(saveTimer);
		saveTimer = setTimeout(() => {
			saveTimer = null;
			if (!destroyed) refresh();
		}, SAVE_REFRESH_MS);
	}

	async function refresh() {
		if (destroyed) return; // a page left behind asks nothing (its session may be gone)
		const sid = sessionId;
		// Only the window's current session: an instance still holding a replaced one asks nothing.
		if (sid && sid !== get(windowSession)) return;
		if (!sid) {
			stale = null;
			return;
		}
		try {
			const s = await getStaleResults(sid);
			if (sid === sessionId) stale = s;
		} catch {
			// Not the desktop app, or the state cannot be read right now: no banner.
			if (sid === sessionId) stale = null;
		}
	}

	let items = $derived(kind === 'ctcf' ? (stale?.ctcf ?? []) : (stale?.video ?? []));
	let mode = $derived(kind === 'ctcf' ? stale?.ctcf_update : stale?.video_update);
	let count = $derived(items.length);
	let unknown = $derived(stale?.edits_unknown ?? null);
	let clearing = $state(false);

	async function clearUnknown() {
		if (!sessionId || clearing) return;
		clearing = true;
		error = '';
		try {
			await clearEditsUnknown(sessionId);
		} catch (e) {
			error =
				e instanceof ApiError && e.status === 403
					? "Only an administrator or the project's owner can clear this."
					: apiErrorMessage(e, 'Could not clear it');
		} finally {
			clearing = false;
			await refresh();
		}
	}

	let headline = $derived(
		kind === 'ctcf'
			? `${count} image(s) edited since the last quantification`
			: `${count} video ROI set(s) edited since traces were computed`
	);

	let detail = $derived.by(() => {
		if (mode === 'unavailable') {
			return kind === 'ctcf'
				? 'Run quantification once from the Quantification page; later edits can then be updated here.'
				: 'Run the video analysis once from this page; later ROI edits can then be updated here.';
		}
		if (kind === 'ctcf') {
			return mode === 'full'
				? 'Update measures every image again with the settings of the last run (the per-image results a quicker update needs are missing). Masks are not changed.'
				: 'Update measures only these images again, with the settings of the last run. Every other image keeps its results; masks are not changed.';
		}
		return mode === 'full'
			? 'Update computes every video’s traces again from its saved ROIs, with the settings of the last run. Nothing is segmented again.'
			: 'Update computes only these videos’ traces again from their saved ROIs, with the settings of the last run. Other videos keep their traces; nothing is segmented again.';
	});

	async function waitFor(taskId: string) {
		while (!destroyed) {
			await new Promise((r) => setTimeout(r, POLL_MS));
			const st = await getSegmentationStatus(taskId);
			if (st.status === 'complete') return;
			if (st.status === 'error' || st.status === 'cancelled') throw new Error(st.error || st.message || 'The update did not finish');
		}
	}

	async function update() {
		if (!sessionId || updating) return;
		updating = true;
		error = '';
		try {
			const start = kind === 'ctcf' ? updateQuantification : updateVideo;
			const { task_id } = await start(sessionId);
			await waitFor(task_id);
			onupdated?.();
		} catch (e) {
			error = apiErrorMessage(e, 'The update did not finish');
		} finally {
			updating = false;
			await refresh();
		}
	}

	$effect(() => {
		void sessionId;
		refresh();
	});

	onMount(() => {
		onSaveEvent((e) => {
			if (e.state === 'saved') refreshSoon();
		}).then((u) => {
			if (destroyed) u();
			else unlisten = u;
		});
	});

	onDestroy(() => {
		destroyed = true;
		if (saveTimer !== null) clearTimeout(saveTimer);
		unlisten?.();
	});
</script>

{#if count > 0}
	<div class="stale-banner font-ui" role="status" data-testid="stale-banner" data-mode={mode}>
		<div class="stale-text">
			<strong>{headline}</strong>
			{#if unknown}
				<span class="stale-unknown" data-testid="stale-unknown">
					CellQuant's record of hand edits was damaged and set aside{unknown.since ? ` (${new Date(unknown.since).toLocaleString()})` : ''},
					so it cannot tell which masks were edited: every image with a mask is listed. Once the masks have been
					checked, an administrator or the project's owner can clear this.
				</span>
				<button class="stale-clear font-ui" onclick={clearUnknown} disabled={clearing}>
					I have checked — clear the unknown-edits flag
				</button>
			{/if}
			<span class="stale-detail">{detail}</span>
			<details class="stale-list">
				<summary>Which</summary>
				<ul>
					{#each items as it (it.condition + '\u0000' + it.base_name)}
						<li>{it.condition} / {it.base_name}</li>
					{/each}
				</ul>
			</details>
			{#if error}
				<span class="stale-error">{error}</span>
			{/if}
		</div>
		{#if mode === 'partial' || mode === 'full'}
			<button class="stale-update font-ui" onclick={update} disabled={updating}>
				{updating ? 'Updating…' : 'Update'}
			</button>
		{/if}
	</div>
{/if}

<style>
	.stale-banner {
		display: flex;
		align-items: flex-start;
		gap: 12px;
		padding: 8px 12px;
		margin-bottom: 12px;
		border: 1px solid var(--warning, #c9a227);
		border-radius: 6px;
		background: color-mix(in srgb, var(--warning, #c9a227) 12%, transparent);
		font-size: 13px;
	}
	.stale-text {
		display: flex;
		flex-direction: column;
		gap: 2px;
		min-width: 0;
		flex: 1;
		overflow-wrap: anywhere;
	}
	.stale-detail {
		opacity: 0.85;
	}
	.stale-list ul {
		margin: 4px 0 0;
		padding-left: 18px;
		max-height: 8em;
		overflow: auto;
	}
	.stale-unknown {
		font-weight: 600;
	}
	.stale-clear {
		align-self: flex-start;
		padding: 2px 10px;
		border-radius: 4px;
		cursor: pointer;
	}
	.stale-error {
		color: var(--error, #c0392b);
	}
	.stale-update {
		flex: none;
		padding: 4px 12px;
		border-radius: 4px;
		cursor: pointer;
	}
</style>
