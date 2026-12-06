<script lang="ts">
	import { countOf } from '$lib/ui/number';
	import { onMount, tick } from 'svelte';
	import { Trash2, Undo2, Check, Copy, Search } from 'lucide-svelte';
	import {
		logEntries, conditions, detection, excludedConditions,
		excludedTiffs, channelRoles,
		excludedReasons, EXCLUSION_REASONS, setExclusionReasons,
		experimentPath, outputPath, activeImageCount, activeTiffCount, totalImages
	} from '$stores/experiment';
	import { sessionId } from '$stores/session';
	import { qcFilterResults } from '$stores/quantification';
	import { showToast } from '$stores/toast';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import Select from '$lib/ui/Select.svelte';
	import Button from '$lib/ui/Button.svelte';
	import Tag from '$lib/ui/Tag.svelte';
	import CtxItem from '$lib/components/workspace/CtxItem.svelte';
	import TextField from '$lib/components/workspace/TextField.svelte';
	import LogList, { logLineText } from '$lib/components/logs/LogList.svelte';

	// ── Exclusion table state ──
	let selectedRows = $state<Set<string>>(new Set());
	let bulkReason = $state('');
	let customReason = $state('');

	// Parse TIFF key into parts
	function parseKey(key: string) {
		const parts = key.split('/');
		return { condition: parts[0], baseName: parts[1], channel: parts[2] };
	}

	// Select / deselect
	function toggleRow(key: string) {
		selectedRows = new Set(selectedRows);
		if (selectedRows.has(key)) selectedRows.delete(key);
		else selectedRows.add(key);
	}

	function toggleSelectAll() {
		if (selectedRows.size === $excludedTiffs.size) {
			selectedRows = new Set();
		} else {
			selectedRows = new Set($excludedTiffs);
		}
	}

	// Apply reason to selected rows
	function applyBulkReason() {
		const reason = bulkReason === 'Other' ? customReason : bulkReason;
		if (!reason || selectedRows.size === 0) return;
		setExclusionReasons([...selectedRows], reason);
		selectedRows = new Set();
		bulkReason = '';
		customReason = '';
	}

	// Inline edit a single row's reason
	function setRowReason(key: string, reason: string) {
		setExclusionReasons([key], reason);
	}

	// Restore selected exclusions
	function restoreSelected() {
		$excludedTiffs = new Set([...$excludedTiffs].filter(k => !selectedRows.has(k)));
		$excludedReasons = new Map([...$excludedReasons].filter(([k]) => !selectedRows.has(k)));
		selectedRows = new Set();
	}

	let allSelected = $derived(selectedRows.size > 0 && selectedRows.size === $excludedTiffs.size);
	let someSelected = $derived(selectedRows.size > 0 && selectedRows.size < $excludedTiffs.size);

	function clearLog() {
		$logEntries = [];
	}

	// ── Event log: category filter, text search, copy ──
	const CATEGORIES = ['info', 'exclude', 'include', 'config', 'action'] as const;
	let category = $state<string>('all');
	let query = $state('');
	let searchEl: HTMLElement | undefined = $state();

	/** Newest first, filtered; one pass over the store (fine for 100 000 lines). */
	const shownLines = $derived.by(() => {
		const q = query.trim().toLowerCase();
		const all = $logEntries;
		const out = [];
		for (let i = all.length - 1; i >= 0; i--) {
			const e = all[i];
			if (category !== 'all' && e.category !== category) continue;
			if (q && !e.message.toLowerCase().includes(q)) continue;
			out.push(e);
		}
		return out;
	});

	async function copyShown() {
		try {
			await navigator.clipboard.writeText(shownLines.map(logLineText).join('\n'));
			showToast(`Copied ${shownLines.length} log ${shownLines.length === 1 ? 'line' : 'lines'}`, 'success');
		} catch {
			showToast('Could not copy the log: the clipboard is not available', 'error');
		}
	}

	async function focusFilter() {
		await tick();
		searchEl?.querySelector<HTMLInputElement>('input')?.focus();
	}

	onMount(() => registerCommands([{ id: 'logs.filter', title: 'Filter the event log', group: 'View', run: focusFilter }]));

	// ── Sections (left) and their details (right) ──
	type SectionId = 'session' | 'channels' | 'conditions' | 'tiffs' | 'qc';
	let section = $state<SectionId>('session');
	const sections = $derived<{ id: SectionId; label: string; count?: number }[]>([
		{ id: 'session', label: 'Session parameters' },
		{ id: 'channels', label: 'Channel configuration', count: $channelRoles.length },
		{ id: 'conditions', label: 'Excluded conditions', count: $excludedConditions.size },
		{ id: 'tiffs', label: 'Excluded TIFFs', count: $excludedTiffs.size },
		{ id: 'qc', label: 'QC filtering results', count: $qcFilterResults.length }
	]);
	const sectionLabel = $derived(sections.find((s) => s.id === section)?.label ?? '');

	function onSectionKey(e: KeyboardEvent, i: number) {
		const n = sections.length;
		const next = e.key === 'ArrowDown' ? (i + 1) % n : e.key === 'ArrowUp' ? (i - 1 + n) % n : -1;
		if (next < 0) return;
		e.preventDefault();
		section = sections[next].id;
		(e.currentTarget as HTMLElement).parentElement?.querySelectorAll<HTMLElement>('[role=option]')[next]?.focus();
	}

	const reasonOptions = [{ value: '', label: '—' }, ...EXCLUSION_REASONS.map((r) => ({ value: r, label: r }))];
	const bulkOptions = [{ value: '', label: 'Set reason…' }, ...EXCLUSION_REASONS.map((r) => ({ value: r, label: r }))];

	useContextBar(contextBar);
</script>

{#snippet contextBar()}
	<CtxItem label="Category">
		<Select
			label="Category"
			value={category}
			options={[{ value: 'all', label: 'All' }, ...CATEGORIES.map((c) => ({ value: c, label: c }))]}
			onchange={(v) => (category = v)}
			data-testid="logs-category"
		/>
	</CtxItem>
	<span class="ctx-search" bind:this={searchEl}>
		<Search size={12} aria-hidden="true" />
		<TextField type="search" label="Search the event log" placeholder="Search messages" value={query} oninput={(v) => (query = v)} data-testid="logs-search" />
	</span>
	<span class="ctx-count">{shownLines.length.toLocaleString()} of {countOf($logEntries.length, 'line')}</span>
	<span class="ctx-spacer"></span>
	<Button icon={Copy} onclick={copyShown} disabled={shownLines.length === 0} data-testid="logs-copy">Copy</Button>
	<CtxItem fold>
		<Button variant="ghost" icon={Trash2} onclick={clearLog} disabled={$logEntries.length === 0}>Clear log</Button>
	</CtxItem>
{/snippet}

<Workspace id="logs">
	<WorkspaceDock id="logs" sides={['sections', 'details']}>
		<DockColumn id="sections" size={200} min={160} max={300} collapsible label="Sections">
			<Panel id="sections" title="Sections">
				<div class="sections" role="listbox" aria-label="Sections">
					{#each sections as s, i (s.id)}
						<div
							role="option"
							class="section-row"
							aria-selected={section === s.id}
							tabindex={section === s.id ? 0 : -1}
							onclick={() => (section = s.id)}
							onkeydown={(e) => onSectionKey(e, i)}
						>
							<span class="section-label">{s.label}</span>
							{#if s.count !== undefined}<span class="section-count">{s.count}</span>{/if}
						</div>
					{/each}
				</div>
			</Panel>
		</DockColumn>
		<DockColumn id="centre" fill label="Event log">
			<Panel id="events" title="Event log" meta={countOf($logEntries.length, 'event')} data-testid="logs-events">
				<PanelState
					state={shownLines.length ? 'ready' : 'empty'}
					empty={$logEntries.length
						? { title: 'No matching events', body: 'Change the category or the search text.' }
						: { title: 'No events logged yet', body: 'Scans, exclusions and configuration changes appear here.' }}
				>
					<LogList lines={shownLines} data-testid="logs-list" />
				</PanelState>
			</Panel>
		</DockColumn>
		<DockColumn id="details" size={320} min={240} max={720} collapsible label="Details">
			<Panel id="details" title={sectionLabel} data-testid="logs-details">
				<div class="details">
					{#if section === 'session'}
						<KeyValue>
							<KVRow key="Session ID" mono>{$sessionId ?? 'None'}</KVRow>
							<KVRow key="Experiment path" mono><span title={$experimentPath ?? ''}>{$experimentPath ?? 'Not set'}</span></KVRow>
							<KVRow key="Output path" mono><span title={$outputPath ?? ''}>{$outputPath ?? 'Not set'}</span></KVRow>
							<KVRow key="Conditions" mono>{$conditions.length - $excludedConditions.size} / {$conditions.length} active</KVRow>
							<KVRow key="Image sets" mono>{$activeImageCount} / {$totalImages} active</KVRow>
							<KVRow key="TIFFs" mono>{$activeTiffCount.active} / {$activeTiffCount.total} active</KVRow>
							<KVRow key="Channels" mono>{$detection?.n_channels ?? 0}</KVRow>
						</KeyValue>
					{:else if section === 'channels'}
						{#if $channelRoles.length > 0}
							<table class="dense">
								<thead>
									<tr><th>Suffix</th><th>Role</th><th>Name</th><th>LUT</th><th>Seg</th><th>Quant</th><th>Mito</th><th>Status</th></tr>
								</thead>
								<tbody>
									{#each $channelRoles as ch}
										<tr class:muted={ch.excluded}>
											<td class="mono">{ch.suffix}</td>
											<td>{ch.role}</td>
											<td>{ch.name}</td>
											<td><span class="swatch" style:background={ch.color}></span></td>
											<td class="mono">{ch.useForSegmentation ? 'Yes' : '-'}</td>
											<td class="mono">{ch.quantify ? 'Yes' : '-'}</td>
											<td class="mono">{ch.isMitochondrial ? 'Yes' : '-'}</td>
											<td>{ch.excluded ? 'Excluded' : 'Active'}</td>
										</tr>
									{/each}
								</tbody>
							</table>
						{:else}
							<p class="empty">No channels yet. Open an experiment folder in Setup.</p>
						{/if}
					{:else if section === 'conditions'}
						{#if $excludedConditions.size > 0}
							<div class="tags">
								{#each [...$excludedConditions] as name}<Tag tone="bad">{name}</Tag>{/each}
							</div>
						{:else}
							<p class="empty">No conditions are excluded.</p>
						{/if}
					{:else if section === 'tiffs'}
						{#if $excludedTiffs.size > 0}
							<div class="toolbar">
								<span class="sel-count">{selectedRows.size} selected</span>
								{#if selectedRows.size > 0}
									<Select label="Reason for the selected TIFFs" value={bulkReason} options={bulkOptions} onchange={(v) => (bulkReason = v)} />
									{#if bulkReason === 'Other'}
										<TextField label="Custom reason" placeholder="Custom reason…" value={customReason} oninput={(v) => (customReason = v)} />
									{/if}
									<Button icon={Check} onclick={applyBulkReason} disabled={!bulkReason || (bulkReason === 'Other' && !customReason)}>Apply</Button>
									<Button icon={Undo2} onclick={restoreSelected} title="Restore selected exclusions">Restore {selectedRows.size}</Button>
								{/if}
							</div>
							<table class="dense">
								<thead>
									<tr>
										<th class="check">
											<input type="checkbox" aria-label="Select all excluded TIFFs" checked={allSelected} indeterminate={someSelected} onchange={toggleSelectAll} />
										</th>
										<th>Condition</th><th>Image set</th><th>Channel</th><th>Reason</th>
									</tr>
								</thead>
								<tbody>
									{#each [...$excludedTiffs] as key}
										{@const p = parseKey(key)}
										{@const reason = $excludedReasons.get(key) ?? ''}
										<tr class:selected={selectedRows.has(key)}>
											<td class="check"><input type="checkbox" aria-label="Select {key}" checked={selectedRows.has(key)} onchange={() => toggleRow(key)} /></td>
											<td class="mono">{p.condition}</td>
											<td class="mono">{p.baseName}</td>
											<td class="mono">{p.channel}</td>
											<td><div class="reason">
												<Select label="Reason for {key}" value={EXCLUSION_REASONS.includes(reason as any) ? reason : ''} options={reasonOptions} onchange={(v) => setRowReason(key, v)} />
												{#if reason === 'Other'}
													<TextField label="Reason detail" placeholder="Detail…" value="" onchange={(v) => setRowReason(key, `Other: ${v}`)} />
												{/if}
												{#if reason && !EXCLUSION_REASONS.includes(reason as any) && reason !== 'Other'}
													<span class="custom" title={reason}>{reason}</span>
												{/if}
											</div></td>
										</tr>
									{/each}
								</tbody>
							</table>
						{:else}
							<p class="empty">No TIFFs are excluded.</p>
						{/if}
					{:else if section === 'qc'}
						{#if $qcFilterResults.length > 0}
							{@const totalCells = $qcFilterResults.reduce((s, r) => s + r.total, 0)}
							{@const totalKept = $qcFilterResults.reduce((s, r) => s + r.kept, 0)}
							{@const totalRejected = $qcFilterResults.reduce((s, r) => s + r.rejected, 0)}
							<KeyValue>
								<KVRow key="Cells detected" mono>{totalCells}</KVRow>
								<KVRow key="Kept" mono>{totalKept} ({(100 * totalKept / totalCells).toFixed(1)}%)</KVRow>
								<KVRow key="Rejected" mono>{totalRejected} ({(100 * totalRejected / totalCells).toFixed(1)}%)</KVRow>
							</KeyValue>
							<table class="dense">
								<thead>
									<tr>
										<th>Condition</th><th>Image set</th>
										<th class="num">Total</th><th class="num">Kept</th><th class="num">Rejected</th>
										<th class="num" title="Cells touching image edge">Border</th>
										<th class="num" title="Area below IQR lower fence">Too small</th>
										<th class="num" title="Area above IQR upper fence">Too large</th>
										<th class="num" title="Solidity below threshold">Solidity</th>
										<th class="num" title="Eccentricity above threshold">Eccentric</th>
										<th class="num" title="Circularity below threshold">Circularity</th>
										<th class="num" title="Aspect ratio above threshold">Asp. ratio</th>
									</tr>
								</thead>
								<tbody>
									{#each $qcFilterResults as r}
										<tr>
											<td class="mono">{r.condition}</td>
											<td class="mono">{r.image_set}</td>
											<td class="mono num">{r.total}</td>
											<td class="mono num ok">{r.kept}</td>
											<td class="mono num bad">{r.rejected}</td>
											<td class="mono num">{r.border || '-'}</td>
											<td class="mono num">{r.area_small || '-'}</td>
											<td class="mono num">{r.area_large || '-'}</td>
											<td class="mono num">{r.solidity || '-'}</td>
											<td class="mono num">{r.eccentricity || '-'}</td>
											<td class="mono num">{r.circularity || '-'}</td>
											<td class="mono num">{r.aspect_ratio || '-'}</td>
										</tr>
									{/each}
								</tbody>
								<tfoot>
									<tr>
										<td colspan="2">Total</td>
										<td class="mono num">{totalCells}</td>
										<td class="mono num ok">{totalKept}</td>
										<td class="mono num bad">{totalRejected}</td>
										<td class="mono num">{$qcFilterResults.reduce((s, r) => s + r.border, 0) || '-'}</td>
										<td class="mono num">{$qcFilterResults.reduce((s, r) => s + r.area_small, 0) || '-'}</td>
										<td class="mono num">{$qcFilterResults.reduce((s, r) => s + r.area_large, 0) || '-'}</td>
										<td class="mono num">{$qcFilterResults.reduce((s, r) => s + r.solidity, 0) || '-'}</td>
										<td class="mono num">{$qcFilterResults.reduce((s, r) => s + r.eccentricity, 0) || '-'}</td>
										<td class="mono num">{$qcFilterResults.reduce((s, r) => s + r.circularity, 0) || '-'}</td>
										<td class="mono num">{$qcFilterResults.reduce((s, r) => s + r.aspect_ratio, 0) || '-'}</td>
									</tr>
								</tfoot>
							</table>
						{:else}
							<p class="empty">QC results appear after quantification.</p>
						{/if}
					{/if}
				</div>
			</Panel>
		</DockColumn>
	</WorkspaceDock>
</Workspace>

<style>
	.ctx-search {
		display: inline-flex;
		align-items: center;
		gap: var(--cq-s3);
		color: var(--cq-faint-aa);
		flex: 0 1 220px;
		min-width: 120px;
	}
	.ctx-search :global(.cq-text) {
		flex: 1;
		width: 100%;
	}
	.ctx-count {
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		flex: none;
	}
	.ctx-spacer {
		flex: 1;
	}
	.sections {
		display: flex;
		flex-direction: column;
		padding: var(--cq-s2) 0;
		overflow: auto;
	}
	.section-row {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		height: var(--cq-h-tree);
		padding: 0 8px;
		color: var(--cq-muted);
		cursor: default;
		user-select: none;
	}
	.section-row:hover {
		background: var(--cq-p2);
		color: var(--cq-ink);
	}
	.section-row[aria-selected='true'] {
		background: var(--cq-sel-soft);
		color: var(--cq-ink);
	}
	.section-row:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.section-label {
		flex: 1;
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.section-count {
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
	.details {
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
	.empty {
		margin: 0;
		padding: var(--cq-s5) 8px;
		color: var(--cq-faint-aa);
	}
	.tags {
		display: flex;
		flex-wrap: wrap;
		gap: var(--cq-s4);
		padding: var(--cq-s4) 8px;
	}
	.toolbar {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--cq-s3);
		padding: var(--cq-s3) 8px;
		border-bottom: 1px solid var(--cq-line-2);
	}
	.sel-count {
		color: var(--cq-muted);
	}
	table.dense {
		width: 100%;
		border-collapse: collapse;
	}
	.dense th {
		position: sticky;
		top: 0;
		z-index: var(--cq-z-sticky);
		height: var(--cq-h-th);
		padding: 0 6px;
		background: var(--cq-p1);
		border-bottom: 1px solid var(--cq-line);
		color: var(--cq-faint-aa);
		font-weight: 500;
		text-align: left;
		white-space: nowrap;
		user-select: none;
	}
	.dense td {
		height: var(--cq-h-row);
		padding: 0 6px;
		border-bottom: 1px solid var(--cq-line-2);
		white-space: nowrap;
	}
	.dense tfoot td {
		border-top: 1px solid var(--cq-line);
		font-weight: 500;
	}
	.dense .num {
		text-align: right;
	}
	.mono {
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}
	.dense .ok {
		color: var(--cq-ok);
	}
	.dense .bad {
		color: var(--cq-bad);
	}
	.dense tr.muted td {
		color: var(--cq-faint-aa);
	}
	.dense tr.selected td {
		background: var(--cq-sel-soft);
	}
	.check {
		width: 22px;
	}
	.reason {
		display: flex;
		align-items: center;
		gap: var(--cq-s2);
	}
	.custom {
		color: var(--cq-muted);
		max-width: 160px;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.swatch {
		display: inline-block;
		width: 10px;
		height: 10px;
		border-radius: var(--cq-r-xs);
		vertical-align: middle;
	}
</style>
