<script lang="ts">
	/**
	 * Setup's Channels panel: the channel table, bound to the page's channels. Every edit calls
	 * `onchange` (the page's saveChannelConfig). Nucleus / Cytoplasm measure a quantified channel
	 * inside the nucleus / in the cell outside it; both need a nuclear channel (`regionBlocked`
	 * says why they are disabled) and are off by default for every channel.
	 */
	import { Eye, EyeOff, Save } from 'lucide-svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import Button from '$lib/ui/Button.svelte';
	import ExplainButton from '$lib/ui/ExplainButton.svelte';
	import type { ChannelRole } from '$api/types';

	let {
		channels = $bindable(),
		selected,
		readOnly,
		canSave,
		message,
		warnings,
		regionBlocked = null,
		onchange,
		onselect,
		onsave
	}: {
		channels: ChannelRole[];
		selected: number;
		readOnly: boolean;
		canSave: boolean;
		message: string;
		warnings: string[];
		/** Why the Nucleus / Cytoplasm columns cannot be used (no nuclear channel), or null. */
		regionBlocked?: string | null;
		onchange: () => void;
		onselect: (i: number) => void;
		onsave: () => void;
	} = $props();

	type Col = { key: keyof ChannelRole | 'use'; label: string; title?: string; control: string; col?: string };
	const COLS: Col[] = [
		{ key: 'use', label: 'Use', title: 'Include or exclude this channel', control: 'experiment.channel.excluded' },
		{ key: 'suffix', label: 'Suffix', control: 'experiment.channel.suffix' },
		{ key: 'name', label: 'Name', control: 'experiment.channel.name' },
		{ key: 'role', label: 'Role', control: 'experiment.channel.role' },
		{ key: 'useForSegmentation', label: 'Seg', title: 'Use for Cellpose segmentation', control: 'experiment.channel.useForSegmentation' },
		{ key: 'quantify', label: 'Quant', title: 'Include in quantification', control: 'experiment.channel.quantify' },
		{
			key: 'isMitochondrial',
			label: 'Mito',
			title:
				'Mitochondrial marker: subtract its background-corrected signal inside the nucleus (nuclei found by Cellpose-SAM on the nuclear channel); the amount is in the NuclearSignal column',
			control: 'experiment.channel.isMitochondrial'
		},
		{
			key: 'isNuclearQuant',
			label: 'Nucleus',
			col: 'nucleus',
			title: 'Measure this channel inside the nucleus (nuclei found on the nuclear channel); for channels ticked Quant',
			control: 'experiment.channel.isNuclearQuant'
		},
		{
			key: 'isCytoQuant',
			label: 'Cytoplasm',
			col: 'cytoplasm',
			title: 'Measure this channel in the cell outside the nucleus; for channels ticked Quant',
			control: 'experiment.channel.isCytoQuant'
		},
		{ key: 'color', label: 'LUT', title: 'LUT colour for the preview', control: 'experiment.channel.color' }
	];
	// The knowledge base has no entry for the suffix (it is detected, rarely edited): no explain button.
	const KB = new Set(COLS.map((c) => c.control).filter((c) => c !== 'experiment.channel.suffix'));
</script>

<Panel id="channels" title="Channels" size={170} min={90} collapsible data-testid="setup-channels" meta="Marker / roles">
	{#snippet actions()}
		<Button icon={Save} onclick={onsave} disabled={!canSave || readOnly} title={readOnly ? 'Read-only project' : undefined}>
			Save configuration
		</Button>
	{/snippet}
	<div class="cq-scroll">
		<table class="cq-table" data-cq-control="experiment.channel_table" aria-label="Channels">
			<thead>
				<tr>
					{#each COLS as c (c.key)}
						<th title={c.col && regionBlocked ? `${c.title}. ${regionBlocked}` : c.title} data-col={c.col} class:c={c.key !== 'suffix' && c.key !== 'name' && c.key !== 'role'}>
							<span class="th">
								{c.label}
								{#if KB.has(c.control)}
									<ExplainButton target={{ kind: 'parameter', id: c.control, label: c.label }} />
								{/if}
							</span>
						</th>
					{/each}
				</tr>
			</thead>
			<tbody>
				{#each channels as ch, i (i)}
					<tr class:sel={selected === i} class:muted={ch.excluded} onclick={() => onselect(i)}>
						<td class="c" data-cq-control="experiment.channel.excluded">
							<button
								type="button"
								class="eye"
								aria-label="{ch.excluded ? 'Include' : 'Exclude'} channel {ch.suffix}"
								aria-pressed={!ch.excluded}
								onclick={() => {
									channels[i].excluded = !channels[i].excluded;
									onchange();
								}}
							>
								{#if ch.excluded}<EyeOff size={12} aria-hidden="true" />{:else}<Eye size={12} aria-hidden="true" />{/if}
							</button>
						</td>
						<td class="suffix" data-cq-control="experiment.channel.suffix">
							<input type="text" class="mono" aria-label="Suffix of channel {i + 1}" bind:value={channels[i].suffix} onchange={onchange} />
						</td>
						<td data-cq-control="experiment.channel.name">
							<input type="text" aria-label="Name of channel {ch.suffix}" bind:value={channels[i].name} onchange={onchange} />
						</td>
						<td data-cq-control="experiment.channel.role">
							<select aria-label="Role of channel {ch.suffix}" bind:value={channels[i].role} onchange={onchange}>
								<option value="nuclear">Nuclear</option>
								<option value="whole_cell">Whole cell</option>
								<option value="marker">Marker</option>
							</select>
						</td>
						<td class="c" data-cq-control="experiment.channel.useForSegmentation">
							<input type="checkbox" aria-label="Segment on {ch.suffix}" bind:checked={channels[i].useForSegmentation} onchange={onchange} />
						</td>
						<td class="c" data-cq-control="experiment.channel.quantify">
							<input type="checkbox" aria-label="Quantify {ch.suffix}" bind:checked={channels[i].quantify} onchange={onchange} />
						</td>
						<td class="c" data-cq-control="experiment.channel.isMitochondrial">
							<input
								type="checkbox"
								aria-label="{ch.suffix} is a mitochondrial marker"
								bind:checked={channels[i].isMitochondrial}
								disabled={ch.role !== 'marker'}
								onchange={onchange}
							/>
						</td>
						<td class="c" data-cq-control="experiment.channel.isNuclearQuant">
							<input
								type="checkbox"
								data-col="nucleus"
								aria-label="Measure {ch.suffix} inside the nucleus"
								title={regionBlocked ?? 'Measure this channel inside the nucleus'}
								bind:checked={channels[i].isNuclearQuant}
								disabled={regionBlocked !== null}
								onchange={onchange}
							/>
						</td>
						<td class="c" data-cq-control="experiment.channel.isCytoQuant">
							<input
								type="checkbox"
								data-col="cytoplasm"
								aria-label="Measure {ch.suffix} in the cytoplasm"
								title={regionBlocked ?? 'Measure this channel in the cell outside the nucleus'}
								bind:checked={channels[i].isCytoQuant}
								disabled={regionBlocked !== null}
								onchange={onchange}
							/>
						</td>
						<td class="c" data-cq-control="experiment.channel.color">
							<input type="color" aria-label="LUT colour of {ch.suffix}" bind:value={channels[i].color} onchange={onchange} title={ch.color} />
						</td>
					</tr>
				{/each}
			</tbody>
		</table>
		{#if message}<p class="cq-note ok">{message}</p>{/if}
		{#if regionBlocked}<p class="cq-note" data-testid="region-blocked">Nucleus and cytoplasm: {regionBlocked}</p>{/if}
		{#each warnings as w (w)}<p class="cq-note warn">{w}</p>{/each}
	</div>
</Panel>

<style>
	.th {
		display: inline-flex;
		align-items: center;
		gap: 3px;
	}
	.suffix {
		width: 90px;
	}
	.mono {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
	.eye {
		display: inline-grid;
		place-items: center;
		width: 18px;
		height: 18px;
		padding: 0;
		border: 0;
		border-radius: var(--cq-r-xs);
		background: none;
		color: var(--cq-muted);
		cursor: default;
	}
	.eye:hover {
		color: var(--cq-ink);
		background: var(--cq-p3);
	}
	.eye:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -1px;
	}
</style>
