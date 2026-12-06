<script lang="ts">
	/**
	 * Segment's Parameters panel: the Cellpose parameters as an inspector, then what runs after
	 * segmentation (quantification, Nellie). Every control is bound to the existing stores, so the
	 * request builders are untouched; each carries its knowledge-base id (data-cq-control).
	 */
	import Panel from '$lib/ui/Panel.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import NumberField from '$lib/ui/NumberField.svelte';
	import Select from '$lib/ui/Select.svelte';
	import Checkbox from '$lib/ui/Checkbox.svelte';
	import Switch from '$lib/ui/Switch.svelte';
	import Tag from '$lib/ui/Tag.svelte';
	import type { ExplainTarget } from '$lib/shell/explain';
	import { segParams, nellieSegParams } from '$stores/segmentation';
	import { systemStatus } from '$lib/shell/status';
	import { channelRoles } from '$stores/experiment';

	let {
		alsoQuantify = $bindable(),
		modelOptions,
		markerSuffixes
	}: {
		alsoQuantify: boolean;
		modelOptions: { value: string; label: string }[];
		markerSuffixes: string[];
	} = $props();

	const ex = (id: string, label: string, value?: unknown): ExplainTarget => ({ kind: 'parameter', id, label, value });
	// The store keeps these as text (the request parses them); empty means auto.
	const toNum = (s: string | number | null | undefined) => (s === '' || s === null || s === undefined ? null : Number(s));
	const nellieChannels =$derived($channelRoles.filter((r) => !r.excluded));
	const DEVICES = [
		{ value: 'gpu', label: 'GPU (CUDA)' },
		{ value: 'auto', label: 'Auto' },
		{ value: 'cpu', label: 'CPU' }
	];
</script>

<Panel id="parameters" title="Parameters" fill data-testid="segment-parameters">
	<div class="cq-scroll">
		<div class="cq-section">Cellpose</div>
		<KeyValue>
			<KVRow key="Model" explain={ex('segmentation.model_type', 'Model', $segParams.model_type)}>
				<span class="cq-anchor" data-cq-control="segmentation.model_type">
					<Select
						label="Model"
						value={$segParams.model_type}
						options={modelOptions}
						onchange={(v) => ($segParams.model_type = v)}
						data-testid="segment-model"
					/>
				</span>
			</KVRow>
			<KVRow key="Diameter" explain={ex('segmentation.diameter', 'Diameter (px)', $segParams.diameter)}>
				<span class="cq-anchor" data-cq-control="segmentation.diameter">
					<NumberField
						label="Diameter (px)"
						value={$segParams.diameter ?? null}
						min={1}
						max={500}
						allowEmpty
						placeholder="auto"
						unit="px"
						onchange={(v) => ($segParams.diameter = v)}
					/>
				</span>
			</KVRow>
			<KVRow key="Flow" explain={ex('segmentation.flow_threshold', 'Flow threshold', $segParams.flow_threshold)}>
				<span class="cq-anchor" data-cq-control="segmentation.flow_threshold">
					<NumberField
						label="Flow threshold"
						value={$segParams.flow_threshold}
						min={0}
						max={3}
						step={0.1}
						decimals={1}
						onchange={(v) => v !== null && ($segParams.flow_threshold = v)}
					/>
				</span>
			</KVRow>
			<KVRow key="Cell prob" explain={ex('segmentation.cellprob_threshold', 'Cell probability', $segParams.cellprob_threshold)}>
				<span class="cq-anchor" data-cq-control="segmentation.cellprob_threshold">
					<NumberField
						label="Cell probability"
						value={$segParams.cellprob_threshold}
						min={-6}
						max={6}
						step={0.5}
						decimals={1}
						onchange={(v) => v !== null && ($segParams.cellprob_threshold = v)}
					/>
				</span>
			</KVRow>
			<KVRow key="Min size" explain={ex('segmentation.min_size', 'Min cell size (px)', $segParams.min_size)}>
				<span class="cq-anchor" data-cq-control="segmentation.min_size">
					<NumberField
						label="Min cell size (px)"
						value={$segParams.min_size}
						min={1}
						max={1000}
						unit="px"
						onchange={(v) => v !== null && ($segParams.min_size = v)}
					/>
				</span>
			</KVRow>
			<KVRow key="Device" explain={ex('segmentation.use_gpu', 'Use GPU', $segParams.use_gpu)}>
				<span class="cq-anchor" data-cq-control="segmentation.use_gpu">
					<Checkbox label="Use GPU" checked={$segParams.use_gpu} onchange={(v) => ($segParams.use_gpu = v)} />
				</span>
			</KVRow>
		</KeyValue>
		{#if $segParams.use_gpu && $systemStatus && !$systemStatus.gpu.available}
			<!-- The engine falls back to the CPU on its own; say so, and offer to untick the box. -->
			<p class="gpu-note" role="note" data-testid="no-gpu-note">
				No GPU was found on this computer, so the analysis runs on the CPU, which is slower.
				<button type="button" class="link-btn" onclick={() => ($segParams.use_gpu = false)}>Use the CPU</button>
			</p>
		{/if}

		<div class="cq-section">After segmentation</div>
		<div class="block">
			<Switch label="Run quantification after" checked={alsoQuantify} onchange={(v) => (alsoQuantify = v)} />
			{#if alsoQuantify}
				<p class="hint">Auto background, border cells removed (no shape filters), MAD outlier detection (3.5).</p>
				{#if markerSuffixes.length > 0}
					<span class="tags">{#each markerSuffixes as s (s)}<Tag tone="accent">{s}</Tag>{/each}</span>
				{/if}
			{/if}
			<Switch
				label="Run organelle analysis after (Nellie)"
				checked={$nellieSegParams.enabled}
				onchange={(v) => ($nellieSegParams.enabled = v)}
			/>
		</div>

		{#if $nellieSegParams.enabled}
			<div class="cq-section">Nellie</div>
			<KeyValue>
				<KVRow key="Channel" explain={ex('nellie.channel_suffix', 'Channel', $nellieSegParams.channel_suffix)}>
					<span class="cq-anchor" data-cq-control="nellie.channel_suffix">
						{#if nellieChannels.length > 0}
							<Select
								label="Nellie channel"
								value={$nellieSegParams.channel_suffix}
								options={[
									{ value: '', label: 'Auto (first available)' },
									...nellieChannels.map((c) => ({ value: c.suffix, label: `${c.suffix} (${c.name || c.suffix})` }))
								]}
								onchange={(v) => ($nellieSegParams.channel_suffix = v)}
							/>
						{:else}
							<input
								class="cq-field-input mono"
								aria-label="Nellie channel"
								placeholder="e.g. C1, mito"
								bind:value={$nellieSegParams.channel_suffix}
							/>
						{/if}
					</span>
				</KVRow>
				<KVRow key="Device" explain={ex('nellie.device', 'Device', $nellieSegParams.device)}>
					<span class="cq-anchor" data-cq-control="nellie.device">
						<Select label="Nellie device" value={$nellieSegParams.device} options={DEVICES} onchange={(v) => ($nellieSegParams.device = v as typeof $nellieSegParams.device)} />
					</span>
				</KVRow>
				<KVRow key="Features" explain={ex('nellie.include_levels', 'Features')}>
					<span class="cq-anchor stack" data-cq-control="nellie.include_levels">
						<Checkbox label="Organelle" checked={$nellieSegParams.include_organelle} onchange={(v) => ($nellieSegParams.include_organelle = v)} />
						<Checkbox label="Branches" checked={$nellieSegParams.include_branch} onchange={(v) => ($nellieSegParams.include_branch = v)} />
					</span>
				</KVRow>
				<KVRow key="Edges" explain={ex('nellie.remove_edges', 'Remove edges', $nellieSegParams.remove_edges)}>
					<span class="cq-anchor" data-cq-control="nellie.remove_edges">
						<Checkbox label="Remove edge organelles" checked={$nellieSegParams.remove_edges} onchange={(v) => ($nellieSegParams.remove_edges = v)} />
					</span>
				</KVRow>
				<KVRow key="Threshold" explain={ex('nellie.otsu_thresh_intensity', 'Otsu threshold', $nellieSegParams.otsu_thresh_intensity)}>
					<span class="cq-anchor" data-cq-control="nellie.otsu_thresh_intensity">
						<Checkbox label="Otsu" checked={$nellieSegParams.otsu_thresh_intensity} onchange={(v) => ($nellieSegParams.otsu_thresh_intensity = v)} />
					</span>
				</KVRow>
				<KVRow key="Memory" explain={ex('nellie.low_memory', 'Low memory', $nellieSegParams.low_memory)}>
					<span class="cq-anchor" data-cq-control="nellie.low_memory">
						<Checkbox label="Low-memory mode" checked={$nellieSegParams.low_memory} onchange={(v) => ($nellieSegParams.low_memory = v)} />
					</span>
				</KVRow>
				<KVRow key="XY (µm)" explain={ex('nellie.pixel_size_xy', 'XY (µm)', $nellieSegParams.pixel_size_xy)}>
					<span class="cq-anchor" data-cq-control="nellie.pixel_size_xy">
						<NumberField label="Pixel size XY (µm)" value={toNum($nellieSegParams.pixel_size_xy)} min={0} step={0.001} allowEmpty placeholder="auto" onchange={(v) => ($nellieSegParams.pixel_size_xy = v === null ? '' : String(v))} />
					</span>
				</KVRow>
				<KVRow key="Z (µm)" explain={ex('nellie.pixel_size_z', 'Z (µm)', $nellieSegParams.pixel_size_z)}>
					<span class="cq-anchor" data-cq-control="nellie.pixel_size_z">
						<NumberField label="Pixel size Z (µm)" value={toNum($nellieSegParams.pixel_size_z)} min={0} step={0.01} allowEmpty placeholder="2D" onchange={(v) => ($nellieSegParams.pixel_size_z = v === null ? '' : String(v))} />
					</span>
				</KVRow>
				<KVRow key="T (s)" explain={ex('nellie.time_interval', 'T (s)', $nellieSegParams.time_interval)}>
					<span class="cq-anchor" data-cq-control="nellie.time_interval">
						<NumberField label="Time interval (s)" value={toNum($nellieSegParams.time_interval)} min={0} step={1} allowEmpty placeholder="static" onchange={(v) => ($nellieSegParams.time_interval = v === null ? '' : String(v))} />
					</span>
				</KVRow>
			</KeyValue>
		{/if}
	</div>
</Panel>

<style>
	.block {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s3);
		padding: var(--cq-s4);
	}
	.hint {
		margin: 0 0 0 30px;
		color: var(--cq-faint-aa);
		line-height: 1.4;
	}
	.tags {
		display: flex;
		flex-wrap: wrap;
		gap: var(--cq-s4);
		margin-left: 30px;
	}
	.stack {
		gap: var(--cq-s4);
	}
	.gpu-note {
		margin: 0;
		padding: var(--cq-s3) var(--cq-s4);
		color: var(--cq-muted);
		line-height: 1.4;
	}
	.link-btn {
		padding: 0;
		border: 0;
		background: none;
		color: var(--cq-accent);
		font: inherit;
		text-decoration: underline;
		cursor: pointer;
	}
</style>
