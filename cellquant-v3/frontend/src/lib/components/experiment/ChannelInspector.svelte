<script lang="ts">
	/** Setup's Inspector: the selected channel's settings and what the image on show is made of. */
	import Panel from '$lib/ui/Panel.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import Select from '$lib/ui/Select.svelte';
	import Checkbox from '$lib/ui/Checkbox.svelte';
	import type { ChannelRole, ImageMetadata } from '$api/types';

	let {
		channels = $bindable(),
		index,
		meta,
		onchange
	}: {
		channels: ChannelRole[];
		index: number;
		/** The preview image's metadata for this channel, when known. */
		meta: ImageMetadata | null;
		onchange: () => void;
	} = $props();

	const ch = $derived(channels[index] ?? null);
	const ROLES = [
		{ value: 'nuclear', label: 'Nuclear' },
		{ value: 'whole_cell', label: 'Whole cell' },
		{ value: 'marker', label: 'Marker' }
	];
	const bits = (dtype: string) => (/(\d+)/.exec(dtype)?.[1] ?? dtype);
	const p = (key: keyof ChannelRole, label: string) => ({ kind: 'parameter' as const, id: `experiment.channel.${key}`, label });
</script>

<Panel id="inspector" title="Inspector" fill meta={ch ? `Channel ${ch.suffix}` : undefined} data-testid="setup-inspector">
	{#if ch}
		<KeyValue>
			<KVRow key="Name" explain={p('name', 'Name')}>
				<span class="cq-anchor" data-cq-control="experiment.channel.name">
					<input
						class="cq-field-input"
						type="text"
						aria-label="Channel name"
						bind:value={channels[index].name}
						onchange={onchange}
					/>
				</span>
			</KVRow>
			<KVRow key="Suffix" mono>{ch.suffix}</KVRow>
			<KVRow key="Role" explain={p('role', 'Role')}>
				<span class="cq-anchor" data-cq-control="experiment.channel.role">
					<Select
						label="Channel role"
						value={ch.role}
						options={ROLES}
						onchange={(v) => {
							channels[index].role = v as ChannelRole['role'];
							onchange();
						}}
					/>
				</span>
			</KVRow>
			<KVRow key="Marker" explain={p('isMitochondrial', 'Mito')}>
				<span class="cq-anchor" data-cq-control="experiment.channel.isMitochondrial">
					<Checkbox
						label="Mitochondrial"
						checked={ch.isMitochondrial}
						disabled={ch.role !== 'marker'}
						onchange={(v) => {
							channels[index].isMitochondrial = v;
							onchange();
						}}
					/>
				</span>
			</KVRow>
			<KVRow key="Used for">
				<span class="uses">
					<Checkbox
						label="Seg"
						checked={ch.useForSegmentation}
						onchange={(v) => {
							channels[index].useForSegmentation = v;
							onchange();
						}}
					/>
					<Checkbox
						label="Quant"
						checked={ch.quantify}
						onchange={(v) => {
							channels[index].quantify = v;
							onchange();
						}}
					/>
				</span>
			</KVRow>
			<KVRow key="LUT" explain={p('color', 'LUT')}>
				<span class="lut"><span class="sw" style:background={ch.color}></span><span class="cq-mono">{ch.color.toUpperCase()}</span></span>
			</KVRow>
			<KVRow key="Status">{ch.excluded ? 'Excluded' : 'In use'}</KVRow>
			<KVRow key="Bit depth" mono>{meta ? bits(meta.dtype) : '—'}</KVRow>
			<KVRow key="Size" mono>{meta ? `${meta.width} × ${meta.height}` : '—'}</KVRow>
		</KeyValue>
	{:else}
		<p class="cq-note">Select a channel to see its settings.</p>
	{/if}
</Panel>

<style>
	.uses,
	.lut {
		display: inline-flex;
		align-items: center;
		gap: var(--cq-s5);
	}
	.lut {
		gap: 6px;
	}
	.sw {
		width: 10px;
		height: 10px;
		border-radius: var(--cq-r);
		flex: none;
	}
	.cq-field-input {
		width: 100%;
	}
</style>
