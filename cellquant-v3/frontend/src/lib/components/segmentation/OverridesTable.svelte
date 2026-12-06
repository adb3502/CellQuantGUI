<script lang="ts">
	/**
	 * Per-condition segmentation overrides: one row per active condition. "Customize" opens a row
	 * for editing; an empty field uses the global value (shown as its placeholder). Writes go to
	 * $conditionOverrides exactly as the old page did, so the run request is unchanged.
	 */
	import Panel from '$lib/ui/Panel.svelte';
	import Button from '$lib/ui/Button.svelte';
	import NumberField from '$lib/ui/NumberField.svelte';
	import ExplainButton from '$lib/ui/ExplainButton.svelte';
	import { conditionOverrides, segParams, type ConditionSegOverride } from '$stores/segmentation';
	import { channelRoles } from '$stores/experiment';
	import { modelOptions as buildModelOptions, type CustomModel } from '../../../routes/segmentation/models';

	let {
		conditions,
		customModels,
		modelLabel
	}: { conditions: string[]; customModels: CustomModel[]; modelLabel: string } = $props();

	const channels = $derived($channelRoles.filter((r) => !r.excluded));
	const globalSeg = $derived(channels.filter((r) => r.useForSegmentation).map((r) => r.suffix));
	const customized = $derived(Object.keys($conditionOverrides).length);

	function set(cond: string, patch: Partial<ConditionSegOverride>) {
		$conditionOverrides = { ...$conditionOverrides, [cond]: { ...$conditionOverrides[cond], ...patch } };
	}
	function toggleCustom(cond: string) {
		if ($conditionOverrides[cond]) {
			const copy = { ...$conditionOverrides };
			delete copy[cond];
			$conditionOverrides = copy;
		} else $conditionOverrides = { ...$conditionOverrides, [cond]: {} };
	}
	function toggleSeg(cond: string, suffix: string) {
		const current = $conditionOverrides[cond]?.segmentation_suffixes ?? [...globalSeg];
		const next = current.includes(suffix) ? current.filter((s) => s !== suffix) : [...current, suffix];
		set(cond, { segmentation_suffixes: next.length > 0 ? next : undefined });
	}
	const num = (v: number | null) => (v === null ? undefined : v);
	const HEAD: [string, string | null][] = [
		['Condition', null],
		['', null],
		['Seg channels', 'segmentation.override.segmentation_suffixes'],
		['Diameter', 'segmentation.override.diameter'],
		['Flow', 'segmentation.override.flow_threshold'],
		['Min size', 'segmentation.override.min_size'],
		['Model', 'segmentation.override.model_type'],
		['Pre-blur σ', 'segmentation.override.pre_smooth_sigma']
	];
</script>

<Panel
	id="overrides"
	title="Per-condition overrides"
	size={150}
	min={60}
	collapsible
	meta={customized ? `${customized} customized` : `${conditions.length} conditions`}
	data-testid="segment-overrides"
>
	<div class="cq-scroll">
		<table class="cq-table" aria-label="Per-condition overrides">
			<thead>
				<tr>
					{#each HEAD as [label, id] (label)}
						<th>
							<span class="th">{label}{#if id}<ExplainButton target={{ kind: 'parameter', id, label }} />{/if}</span>
						</th>
					{/each}
				</tr>
			</thead>
			<tbody>
				{#each conditions as cond (cond)}
					{@const ov = $conditionOverrides[cond]}
					{@const seg = ov?.segmentation_suffixes ?? globalSeg}
					<tr class:muted={!ov}>
						<td class="name">{cond}</td>
						<td>
							<Button variant="ghost" onclick={() => toggleCustom(cond)}>{ov ? 'Reset' : 'Customize'}</Button>
						</td>
						{#if ov}
							<td data-cq-control="segmentation.override.segmentation_suffixes">
								<span class="chips">
									{#each channels as ch (ch.suffix)}
										<label class="chip" style:--sw={ch.color}>
											<input type="checkbox" checked={seg.includes(ch.suffix)} onchange={() => toggleSeg(cond, ch.suffix)} />
											{ch.name || ch.suffix}
										</label>
									{/each}
								</span>
							</td>
							<td data-cq-control="segmentation.override.diameter">
								<NumberField label="Diameter for {cond}" value={ov.diameter ?? null} min={1} max={500} allowEmpty placeholder={String($segParams.diameter ?? 'auto')} onchange={(v) => set(cond, { diameter: num(v) })} />
							</td>
							<td data-cq-control="segmentation.override.flow_threshold">
								<NumberField label="Flow for {cond}" value={ov.flow_threshold ?? null} min={0} max={3} step={0.1} allowEmpty placeholder={String($segParams.flow_threshold)} onchange={(v) => set(cond, { flow_threshold: num(v) })} />
							</td>
							<td data-cq-control="segmentation.override.min_size">
								<NumberField label="Min size for {cond}" value={ov.min_size ?? null} min={1} max={1000} allowEmpty placeholder={String($segParams.min_size)} onchange={(v) => set(cond, { min_size: num(v) })} />
							</td>
							<td data-cq-control="segmentation.override.model_type">
								<select
									aria-label="Model for {cond}"
									value={ov.model_type ?? ''}
									onchange={(e) => set(cond, { model_type: e.currentTarget.value || undefined })}
								>
									<option value="">Global ({modelLabel})</option>
									<!-- fine-tuned models only load as the global model -->
									{#each buildModelOptions(ov.model_type, customModels, { includeCustom: false, globalModel: $segParams.model_type }) as opt (opt.value)}
										<option value={opt.value}>{opt.label}</option>
									{/each}
								</select>
							</td>
							<td data-cq-control="segmentation.override.pre_smooth_sigma" title="Gaussian pre-blur sigma: fills in hollow, ring-shaped nuclei (0 = off)">
								<NumberField label="Pre-blur sigma for {cond}" value={ov.pre_smooth_sigma ?? null} min={0} step={0.5} allowEmpty placeholder="0" onchange={(v) => set(cond, { pre_smooth_sigma: num(v) })} />
							</td>
						{:else}
							<td colspan="6" class="global">Global settings</td>
						{/if}
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
</Panel>

<style>
	.th {
		display: inline-flex;
		align-items: center;
		gap: 3px;
	}
	.name {
		color: var(--cq-ink);
	}
	.global {
		color: var(--cq-faint-aa);
	}
	td :global(.cq-number) {
		width: 76px;
	}
	.chips {
		display: inline-flex;
		gap: 8px;
	}
	.chip {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		padding-left: 5px;
		border-left: 2px solid var(--sw);
	}
	select {
		min-width: 140px;
	}
</style>
