<script lang="ts">
	/** Setup's Preview panel: condition tabs, channel tabs, the image and its exclusion buttons. */
	import { ChevronLeft, ChevronRight, Palette, Undo2, X, XCircle } from 'lucide-svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import Button from '$lib/ui/Button.svelte';
	import type { ChannelRole } from '$api/types';

	type Item = { condition: string; baseName: string; channels: string[] };

	let {
		conditionNames,
		current,
		index,
		count,
		channels,
		visibleChannels,
		channel,
		src,
		lut,
		canUndo,
		onCondition,
		onChannel,
		onPrev,
		onNext,
		onToggleLut,
		onExcludeChannel,
		onExcludeAll,
		onUndo
	}: {
		conditionNames: string[];
		current: Item | null;
		index: number;
		count: number;
		channels: ChannelRole[];
		visibleChannels: string[];
		channel: string;
		src: string | null;
		lut: boolean;
		canUndo: boolean;
		onCondition: (name: string) => void;
		onChannel: (suffix: string) => void;
		onPrev: () => void;
		onNext: () => void;
		onToggleLut: () => void;
		onExcludeChannel: () => void;
		onExcludeAll: () => void;
		onUndo: () => void;
	} = $props();

	const nameOf = (suffix: string) => {
		const c = channels.find((x) => x.suffix === suffix);
		return c && c.name && c.name !== suffix ? `${c.name} ${suffix}` : suffix;
	};
	const colourOf = (suffix: string) => channels.find((x) => x.suffix === suffix)?.color ?? 'var(--cq-faint)';
</script>

<Panel id="preview" title="Preview" fill data-testid="setup-preview" meta={current ? `${index + 1}/${count}` : undefined}>
	{#snippet actions()}
		<IconButton
			label={lut ? 'Show in grey' : 'Show in false colour'}
			icon={Palette}
			pressed={lut}
			onclick={onToggleLut}
		/>
	{/snippet}
	{#if current}
		<div class="doc" role="tablist" aria-label="Conditions">
			{#each conditionNames as name (name)}
				<button
					type="button"
					role="tab"
					class="doc-tab"
					aria-selected={current.condition === name}
					onclick={() => onCondition(name)}>{name}</button
				>
			{/each}
		</div>
		<div class="chans" role="tablist" aria-label="Channels">
			{#each visibleChannels as ch (ch)}
				<button type="button" role="tab" class="chan" aria-selected={channel === ch} onclick={() => onChannel(ch)}>
					<span class="sw" style:background={colourOf(ch)}></span>{nameOf(ch)}
				</button>
			{/each}
		</div>
		<div class="frame">
			{#if src}
				{#key src}
					<img {src} alt="{current.condition}/{current.baseName}/{channel}" />
				{/key}
			{/if}
		</div>
		<div class="nav cq-chrome">
			<IconButton label="Previous image set" icon={ChevronLeft} disabled={index === 0} onclick={onPrev} />
			<span class="where">{current.condition} / {current.baseName}</span>
			<IconButton label="Next image set" icon={ChevronRight} disabled={index >= count - 1} onclick={onNext} />
			<span class="grow"></span>
			<Button variant="ghost" icon={X} onclick={onExcludeChannel} title="Exclude this channel of this image set">Exclude channel</Button>
			<Button variant="ghost" icon={XCircle} onclick={onExcludeAll} title="Exclude every channel of this image set">Exclude set</Button>
			{#if canUndo}
				<Button variant="ghost" icon={Undo2} onclick={onUndo}>Undo exclusion</Button>
			{/if}
		</div>
	{:else}
		<p class="cq-note">Images appear here once a folder is scanned.</p>
	{/if}
</Panel>

<style>
	.doc {
		display: flex;
		align-items: flex-end;
		gap: 1px;
		height: var(--cq-h-doc);
		padding: 0 6px;
		background: var(--cq-p0);
		flex: none;
		overflow: hidden;
	}
	.doc-tab {
		height: 24px;
		padding: 0 10px;
		border: 0;
		border-radius: var(--cq-r-md) var(--cq-r-md) 0 0;
		background: var(--cq-p1);
		color: var(--cq-muted);
		font: inherit;
		white-space: nowrap;
		cursor: default;
	}
	.doc-tab[aria-selected='true'] {
		background: var(--cq-bg);
		color: var(--cq-ink);
	}
	.doc-tab:focus-visible,
	.chan:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.chans {
		display: flex;
		gap: 2px;
		height: 26px;
		align-items: center;
		padding: 0 var(--cq-s3);
		background: var(--cq-bg);
		border-bottom: 1px solid var(--cq-line-2);
		flex: none;
		overflow: hidden;
	}
	.chan {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: 20px;
		padding: 0 8px;
		border: 0;
		border-radius: var(--cq-r-sm);
		background: transparent;
		color: var(--cq-muted);
		font: inherit;
		white-space: nowrap;
		cursor: default;
	}
	.chan[aria-selected='true'] {
		background: var(--cq-p2);
		color: var(--cq-ink);
	}
	.sw {
		width: 8px;
		height: 8px;
		border-radius: var(--cq-r);
		flex: none;
	}
	.frame {
		flex: 1;
		min-height: 0;
		display: grid;
		place-items: center;
		background: var(--cq-canvas);
		overflow: hidden;
	}
	.frame img {
		max-width: 100%;
		max-height: 100%;
		object-fit: contain;
		image-rendering: auto;
	}
	.nav {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		height: 28px;
		padding: 0 var(--cq-s3);
		background: var(--cq-p1);
		border-top: 1px solid var(--cq-gutter);
		flex: none;
		overflow: hidden;
	}
	.where {
		color: var(--cq-ink);
		white-space: nowrap;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.grow {
		flex: 1;
	}
</style>
