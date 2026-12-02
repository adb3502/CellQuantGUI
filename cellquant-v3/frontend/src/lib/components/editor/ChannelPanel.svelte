<script lang="ts">
	/** Per-channel visibility, colour and contrast of the open image. */
	import { showToast } from '$stores/toast';
	import {
		autoRange,
		hexToRgb,
		resetRange,
		rgbToHex,
		toggleChannel,
		TOO_MANY_CHANNELS,
		type ChannelDisplay
	} from '$lib/editor/display';
	import { editor, planeRanges } from '$lib/editor/state';

	let display = $derived($editor.display);
	let channels = $derived($editor.info?.channels ?? []);

	function setChannel(i: number, change: Partial<ChannelDisplay>) {
		editor.update((s) =>
			s.display
				? { ...s, display: { ...s.display, channels: s.display.channels.map((c, k) => (k === i ? { ...c, ...change } : c)) } }
				: s
		);
	}

	function toggle(i: number) {
		if (!display) return;
		const { display: next, refused } = toggleChannel(display, i);
		if (refused) showToast(TOO_MANY_CHANNELS, 'info');
		else editor.update((s) => ({ ...s, display: next }));
	}

	function auto(i: number) {
		const [min, max] = autoRange(channels[i]);
		setChannel(i, { min, max });
	}

	function reset(i: number) {
		const range = resetRange(channels[i].dtype, planeRanges.get(i) ?? null);
		if (!range) {
			showToast('The range of this channel is not known yet', 'info');
			return;
		}
		setChannel(i, { min: range[0], max: range[1] });
	}

	function setLimit(i: number, which: 'min' | 'max', raw: string) {
		const v = Number(raw);
		if (raw.trim() !== '' && Number.isFinite(v)) setChannel(i, { [which]: v });
	}
</script>

{#if display && channels.length}
	<div class="channel-panel font-ui">
		<div class="panel-label">Channels</div>
		{#each channels as ch, i (ch.name)}
			{@const c = display.channels[i]}
			<div class="channel" class:hidden={!c.visible}>
				<div class="row">
					<label class="name">
						<input type="checkbox" checked={c.visible} onchange={(e) => { e.currentTarget.checked = c.visible; toggle(i); }} />
						<span title={ch.name}>{ch.name}</span>
					</label>
					<input
						class="color"
						type="color"
						value={rgbToHex(c.color)}
						oninput={(e) => setChannel(i, { color: hexToRgb(e.currentTarget.value) })}
						aria-label="Colour of {ch.name}"
					/>
				</div>
				<div class="row limits">
					<input
						type="number"
						value={c.min}
						onchange={(e) => setLimit(i, 'min', e.currentTarget.value)}
						aria-label="Minimum of {ch.name}"
					/>
					<input
						type="number"
						value={c.max}
						onchange={(e) => setLimit(i, 'max', e.currentTarget.value)}
						aria-label="Maximum of {ch.name}"
					/>
				</div>
				<div class="row">
					<button class="small" onclick={() => auto(i)} title="The automatic contrast">Auto</button>
					<button class="small" onclick={() => reset(i)} title={ch.dtype === 'u16' ? 'The full 16-bit range' : 'The image’s own range'}>Reset</button>
				</div>
			</div>
		{/each}
	</div>
{/if}

<style>
	.channel-panel {
		display: flex;
		flex-direction: column;
		gap: 8px;
		padding: 12px;
		font-size: 12px;
	}

	.panel-label {
		font-size: 11px;
		font-weight: 500;
		color: var(--text-muted);
		text-transform: uppercase;
		letter-spacing: 0.04em;
	}

	.channel {
		display: flex;
		flex-direction: column;
		gap: 4px;
		padding-bottom: 8px;
		border-bottom: 1px solid var(--border);
	}
	.channel.hidden {
		opacity: 0.6;
	}

	.row {
		display: flex;
		align-items: center;
		gap: 6px;
	}

	.name {
		flex: 1;
		display: flex;
		align-items: center;
		gap: 6px;
		min-width: 0;
		color: var(--text);
	}
	.name span {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.color {
		width: 28px;
		height: 20px;
		padding: 0;
		border: 1px solid var(--border);
		background: none;
	}

	.limits input {
		width: 50%;
		min-width: 0;
		padding: 3px 5px;
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		color: var(--text);
		font-size: 11px;
	}

	.small {
		padding: 2px 8px;
		background: transparent;
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		color: var(--text-muted);
		font-size: 11px;
		cursor: pointer;
	}
	.small:hover {
		color: var(--text);
		background: var(--bg-hover);
	}
</style>
