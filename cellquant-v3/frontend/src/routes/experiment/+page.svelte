<script lang="ts">
	import { onMount, untrack } from 'svelte';
	import { resetRunState } from '$lib/runState';
	import { goto } from '$app/navigation';
	import { ArrowRight, FolderOpen, RefreshCw, X } from 'lucide-svelte';
	import { scanExperiment, configureChannels, setOutputPath, renderUrl, browseFolder, saveChannelRoles, loadChannelRoles, getImageMetadata } from '$api/client';
	import ArtEmpty from '$lib/art/ArtEmpty.svelte';
	import { PLATES } from '$lib/art/catalog';
	import { trySampleImages } from '$lib/art/samples';
	import { wholeCellChannelName } from './channel-name';
	import type { ChannelRole, ImageMetadata } from '$api/types';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import { useControls } from '$lib/shell/controls';
	import { boolValue, choiceValue, ControlValueError, textValue } from '$lib/shell/control-values';
	import type { RoleChange } from '$lib/ai/types';
	import SetupHelperCard from '$lib/components/ai/SetupHelperCard.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import { assistantAvailable } from '$lib/shell/explain';
	import { addRecent, recents, removeRecent } from '$lib/shell/recents';
	import { projectName } from '$lib/shell/project';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import Button from '$lib/ui/Button.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import Banner from '$lib/ui/Banner.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import ExplainButton from '$lib/ui/ExplainButton.svelte';
	import FilesPanel from '$lib/components/experiment/FilesPanel.svelte';
	import ImageSetsPanel from '$lib/components/experiment/ImageSetsPanel.svelte';
	import PreviewPanel from '$lib/components/experiment/PreviewPanel.svelte';
	import ChannelsPanel from '$lib/components/experiment/ChannelsPanel.svelte';
	import ChannelInspector from '$lib/components/experiment/ChannelInspector.svelte';
	import DetectionPanel from '$lib/components/experiment/DetectionPanel.svelte';
	import '$lib/components/studio/studio.css';
	import { DEFAULT_CHANNEL_COLORS } from '$api/types';
	import { regionColumnsBlocked } from '../quantification/request';
	import { sessionId } from '$stores/session';
	import {
		conditions, detection, experimentPath, outputPath,
		totalImages, channelSuffixes, excludedConditions, markerNames,
		channelRoles, excludedTiffs, excludedUndoStack,
		excludeTiff, excludeImageSet, undoExclude,
		activeImageCount, activeTiffCount, addLog, pendingScanFolder, scanInProgress, projectAccess
	} from '$stores/experiment';

	// ── State ──
	let folderPath = $state($experimentPath ?? '');
	let outPath = $state($outputPath ?? '');
	let scanning = $state(false);
	let error = $state('');

	// The channel the Inspector shows
	let selectedChannel = $state(0);

	// Channel roles — synced with store
	let channels = $state<ChannelRole[]>($channelRoles);

	// LUT toggle
	let lutEnabled = $state(true);

	// Preview carousel
	type PreviewItem = { condition: string; baseName: string; channels: string[] };
	let allPreviewItems = $state<PreviewItem[]>([]);
	let previewIndex = $state(0);
	let previewChannel = $state<string>('');

	// Filter: show image set if condition is active AND at least one non-excluded channel remains
	let previewItems = $derived(
		allPreviewItems.filter(item => {
			if ($excludedConditions.has(item.condition)) return false;
			const excludedChannels = new Set(channels.filter(c => c.excluded).map(c => c.suffix));
			return item.channels.some(ch =>
				!excludedChannels.has(ch) &&
				!$excludedTiffs.has(`${item.condition}/${item.baseName}/${ch}`)
			);
		})
	);

	// Unique condition names for tabs (active only)
	let previewConditionNames = $derived(
		[...new Set(previewItems.map(item => item.condition))]
	);

	let currentPreview = $derived(previewItems[previewIndex] ?? null);
	let currentChannelColor = $derived(
		lutEnabled ? channels.find(c => c.suffix === previewChannel)?.color : undefined
	);
	let previewSrc = $derived(
		currentPreview && $sessionId && previewChannel
			? renderUrl($sessionId, currentPreview.condition, currentPreview.baseName, previewChannel, currentChannelColor)
			: null
	);

	// Clamp index when items shrink (e.g. condition excluded)
	$effect(() => {
		if (previewIndex >= previewItems.length && previewItems.length > 0) {
			previewIndex = previewItems.length - 1;
		}
	});

	// Rebuild preview items from store data on mount
	$effect(() => {
		if ($conditions.length > 0 && allPreviewItems.length === 0) {
			const items: PreviewItem[] = [];
			for (const cond of $conditions) {
				for (const imgSet of cond.image_sets) {
					items.push({
						condition: cond.name,
						baseName: imgSet.base_name,
						channels: Object.keys(imgSet.channels)
					});
				}
			}
			allPreviewItems = items;
			if (!previewChannel && items[0]?.channels[0]) {
				previewChannel = items[0].channels[0];
			}
		}
	});

	// Prefetch adjacent images for instant arrow-key navigation
	$effect(() => {
		if (!$sessionId || !previewChannel) return;
		const prefetchOffsets = [-1, 1, -2, 2];
		for (const offset of prefetchOffsets) {
			const item = previewItems[previewIndex + offset];
			if (item) {
				const ch = item.channels.includes(previewChannel) ? previewChannel : item.channels[0];
				if (ch) {
					const chColor = lutEnabled ? channels.find(c => c.suffix === ch)?.color : undefined;
					const img = new window.Image();
					img.src = renderUrl($sessionId, item.condition, item.baseName, ch, chColor);
				}
			}
		}
	});

	function jumpToCondition(condName: string) {
		const idx = previewItems.findIndex(item => item.condition === condName);
		if (idx >= 0) previewIndex = idx;
	}

	/** Exclude just the currently viewed channel TIFF */
	function handleExcludeChannel() {
		if (!currentPreview || !previewChannel) return;
		excludeTiff(currentPreview.condition, currentPreview.baseName, previewChannel);
	}

	/** Exclude all channels for the current image set */
	function handleExcludeAll() {
		if (!currentPreview) return;
		excludeImageSet(currentPreview.condition, currentPreview.baseName, currentPreview.channels);
	}

	async function openFolderPicker(target: 'experiment' | 'output') {
		let path: string | null;
		try {
			path = await browseFolder({
				title: target === 'experiment' ? 'Select experiment folder' : 'Select output folder'
			});
		} catch (e) {
			error = `Could not open the folder dialog: ${e instanceof Error ? e.message : String(e)}`;
			return;
		}
		if (!path) return;

		if (target === 'experiment') {
			folderPath = path;
			void handleScan();
			return;
		}

		await applyOutputPath(path);
	}

	/** Point the project at a new output folder; a refusal (shown as a notice) leaves the old one. */
	async function applyOutputPath(path: string) {
		const previous = $outputPath ?? '';
		outPath = path;
		$outputPath = path;
		if (!$sessionId) return;
		try {
			await setOutputPath($sessionId, path, { quiet: true });
			error = '';
		} catch (e) {
			outPath = previous;
			$outputPath = previous || null;
			error = e instanceof Error ? e.message : 'Could not change the output folder';
		}
	}

	// A folder dropped on the window (see FolderDrop in the layout) is scanned here,
	// whether this page was already open or was just navigated to.
	$effect(() => {
		const dropped = $pendingScanFolder;
		if (!dropped) return;
		$pendingScanFolder = null;
		folderPath = dropped;
		untrack(() => void handleScan());
	});

	function handleUndo() {
		undoExclude();
	}

	async function handleScan() {
		if (!folderPath.trim()) return;
		scanning = true;
		$scanInProgress = true;
		error = '';
		try {
			// Compute output path before scan so backend creates it
			const folderName = folderPath.replace(/.*[\\/]/, '');
			const defaultOutput = folderPath.replace(/[\\/][^\\/]+$/, '') + '/' + folderName + '_output';
			const result = await scanExperiment(folderPath, defaultOutput);
			// The previous experiment's runs must not show as this one's.
			resetRunState();
			$sessionId = result.session_id;
			$conditions = result.conditions;
			$detection = result.detection ?? null;
			$experimentPath = folderPath;
			$excludedConditions = new Set();
			$excludedTiffs = new Set();
			$excludedUndoStack = [];

			// Use backend's output path as source of truth
			outPath = result.output_path ?? defaultOutput;
			$outputPath = outPath;
			addLog('info', `Scanned ${folderPath}: ${result.conditions.length} conditions, ${result.detection?.n_image_sets ?? 0} image sets, ${result.detection?.n_channels ?? 0} channels`);

			// Build channel roles from detection
			if (result.detection) {
				const sugNuc = result.detection.suggested_nuclear;
				const sugCyto = result.detection.suggested_cyto;
				const sugMarkers = result.detection.suggested_markers ?? [];
				const wlColors = result.detection.channel_colors ?? {};
				const wlNm = result.detection.channel_wavelengths ?? {};
				const hasWavelengths = Object.keys(wlNm).length > 0;

				channels = result.detection.channel_suffixes.map((suffix, idx) => {
					const nm = wlNm[suffix];

					// Determine role: wavelength overrides suffix heuristic
					let role: 'nuclear' | 'whole_cell' | 'marker';
					if (hasWavelengths && nm !== undefined) {
						if (nm >= 400 && nm < 500) role = 'nuclear';         // blue (DAPI ~461, Hoechst ~470)
						else if (nm <= 0) role = 'whole_cell';               // transmitted light / brightfield
						else role = 'marker';                                // fluorescence
					} else {
						role = suffix === sugNuc ? 'nuclear'
							: suffix === sugCyto ? 'whole_cell'
							: 'marker';
					}

					// Color: wavelength-detected > role-based default
					let color: string;
					if (wlColors[suffix]) {
						color = wlColors[suffix];
					} else {
						const markerColors = ['#00CC44', '#FF4444', '#FF00FF', '#FFAA00', '#00DDDD'];
						color = role === 'nuclear' ? DEFAULT_CHANNEL_COLORS.nuclear
							: role === 'whole_cell' ? DEFAULT_CHANNEL_COLORS.whole_cell
							: markerColors[idx % markerColors.length];
					}

					// Name: wavelength-aware
					let name: string;
					if (role === 'nuclear') name = 'DAPI/Hoechst';
					else if (role === 'whole_cell') name = wholeCellChannelName(suffix, nm);
					else if (nm && nm > 0) name = `${Math.round(nm)}nm`;
					else name = suffix;

					return {
						suffix, role, name, color,
						useForSegmentation: role === 'whole_cell',
						quantify: role === 'marker',
						isMitochondrial: false,
						// Off for every channel: measuring a region is a choice, never a default.
						isNuclearQuant: false,
						isCytoQuant: false,
						excluded: false
					};
				});

				// Log wavelength detection
				const wlEntries = Object.entries(wlNm);
				if (wlEntries.length > 0) {
					addLog('info', `Wavelengths detected: ${wlEntries.map(([s, nm]) => `${s}=${nm}nm`).join(', ')}`);
				}

				// Restore saved channel config from disk if available
				try {
					const savedResult = await loadChannelRoles(result.session_id);
					const saved = savedResult.roles as ChannelRole[] | null;
					if (saved && saved.length > 0) {
						const savedBySuffix = Object.fromEntries(saved.map((r) => [r.suffix, r]));
						const merged = channels.map((ch) => savedBySuffix[ch.suffix] ?? ch);
						const restoredCount = merged.filter((ch) => savedBySuffix[ch.suffix]).length;
						if (restoredCount === channels.length) {
							channels = merged;
							configSaveMessage = 'Channel configuration restored from saved settings';
						}
					}
				} catch { /* no saved config yet */ }
			}

			// Build preview items list
			const items: PreviewItem[] = [];
			for (const cond of result.conditions) {
				for (const imgSet of cond.image_sets) {
					items.push({
						condition: cond.name,
						baseName: imgSet.base_name,
						channels: Object.keys(imgSet.channels)
					});
				}
			}
			allPreviewItems = items;
			previewIndex = 0;
			previewChannel = items[0]?.channels[0] ?? '';

			// Auto-save channel config
			await saveChannelConfig();
			addRecent(folderPath);
		} catch (e) {
			error = e instanceof Error ? e.message : 'Scan failed';
		} finally {
			scanning = false;
			$scanInProgress = false;
		}
	}

	function toggleConditionExclude(name: string) {
		$excludedConditions = new Set($excludedConditions);
		if ($excludedConditions.has(name)) {
			$excludedConditions.delete(name);
			addLog('include', `Restored condition: ${name}`);
		} else {
			$excludedConditions.add(name);
			addLog('exclude', `Excluded condition: ${name}`);
		}
	}

	function prevPreview() {
		if (previewIndex > 0) previewIndex--;
	}

	function nextPreview() {
		if (previewIndex < previewItems.length - 1) previewIndex++;
	}

	// When switching images or excluding channels/TIFFs, reset to first visible channel
	$effect(() => {
		const item = previewItems[previewIndex];
		if (!item) return;
		const excludedSuffixes = new Set(channels.filter(c => c.excluded).map(c => c.suffix));
		const visibleChannels = item.channels.filter(ch =>
			!excludedSuffixes.has(ch) &&
			!$excludedTiffs.has(`${item.condition}/${item.baseName}/${ch}`)
		);
		if (!visibleChannels.includes(previewChannel)) {
			previewChannel = visibleChannels[0] ?? item.channels[0] ?? '';
		}
	});

	let channelWarnings = $state<string[]>([]);
	let configSaveMessage = $state('');


	async function saveChannelConfig() {
		// Persist to store
		$channelRoles = [...channels];


		// Validation warnings
		const warnings: string[] = [];
		const hasMitoMarker = channels.some(c => c.isMitochondrial && !c.excluded);
		const hasNuclearChannel = channels.some(c => c.role === 'nuclear' && !c.excluded);

		if (hasMitoMarker && !hasNuclearChannel) {
			warnings.push('Mitochondrial correction needs a nuclear channel. Without one, the nuclear signal is not subtracted.');
		}
		channelWarnings = warnings;
		if (warnings.length > 0) {
			warnings.forEach(w => addLog('config', `Warning: ${w}`));
		}

		if (!$sessionId) return;
		const nucSuffix = channels.find((c) => c.role === 'nuclear')?.suffix;
		const cytoSuffix = channels.find((c) => c.role === 'whole_cell')?.suffix;
		const markerSuffixes = channels.filter((c) => c.role === 'marker').map((c) => c.suffix);
		const markerNamesList = channels.filter((c) => c.role === 'marker').map((c) => c.name);
		const mitoMarkers = channels.filter((c) => c.isMitochondrial).map((c) => c.name);

		// A read-only project cannot be configured; the engine would refuse.
		if (!$projectAccess.readOnly) {
			await configureChannels($sessionId, {
				nuclear_suffix: nucSuffix,
				cyto_suffix: cytoSuffix,
				marker_suffixes: markerSuffixes,
				marker_names: markerNamesList,
				mitochondrial_markers: mitoMarkers
			});
		}
		$markerNames = markerNamesList.join(', ');
	}

	async function handleSaveConfig() {
		await saveChannelConfig();
		if ($sessionId && !$projectAccess.readOnly) {
			try {
				const result = await saveChannelRoles($sessionId, channels);
				configSaveMessage = `Configuration saved to: ${result.path}`;
			} catch {
				configSaveMessage = 'Failed to save configuration';
			}
		}
		setTimeout(() => { configSaveMessage = ''; }, 5000);
	}

	function handleKeydown(e: KeyboardEvent) {
		if (e.ctrlKey || e.altKey || e.metaKey || e.defaultPrevented) return;
		// ← / → step the preview, except where they move a caret or a table/tree row.
		const t = e.target as Element | null;
		if (t?.closest?.('input, textarea, select, [contenteditable="true"], [role=grid], [role=tree], [role=tablist], [role=dialog]')) return;
		if (e.key === 'ArrowLeft') prevPreview();
		else if (e.key === 'ArrowRight') nextPreview();
	}

	// ── Studio Panels: the panels' inputs ──

	const folderName = $derived(projectName($experimentPath ?? folderPath) ?? '');
	const excludedChannelSet = $derived(new Set(channels.filter((c) => c.excluded).map((c) => c.suffix)));
	const visibleChannels = $derived(
		currentPreview
			? currentPreview.channels.filter(
					(ch) => !excludedChannelSet.has(ch) && !$excludedTiffs.has(`${currentPreview.condition}/${currentPreview.baseName}/${ch}`)
				)
			: []
	);
	const currentKey = $derived(currentPreview ? `${currentPreview.condition}/${currentPreview.baseName}` : null);

	/** Show an image set (and a channel) in the preview, from the tree or the table. */
	function showSet(condition: string, base: string, channel?: string) {
		const i = previewItems.findIndex((it) => it.condition === condition && it.baseName === base);
		if (i >= 0) previewIndex = i;
		if (channel) previewChannel = channel;
	}

	// The Inspector's image facts (bit depth, size) for the selected channel of the image on show.
	let channelMeta = $state<ImageMetadata | null>(null);
	$effect(() => {
		const sid = $sessionId;
		const item = currentPreview;
		const suffix = channels[selectedChannel]?.suffix;
		channelMeta = null;
		if (!sid || !item || !suffix || !item.channels.includes(suffix)) return;
		// A new scan sets the session before the preview list is rebuilt: never ask the new session
		// about an image of the project shown before (a 404 the webview logs as an error).
		const inProject = $conditions.some(
			(c) => c.name === item.condition && c.image_sets.some((s) => s.base_name === item.baseName && suffix in s.channels)
		);
		if (!inProject) return;
		let stale = false;
		getImageMetadata(sid, item.condition, item.baseName, suffix)
			.then((m) => !stale && (channelMeta = m))
			.catch(() => {});
		return () => (stale = true);
	});

	$effect(() => {
		if (selectedChannel >= channels.length) selectedChannel = Math.max(0, channels.length - 1);
	});

	const hasProject = $derived($conditions.length > 0);
	const pageState = $derived<'ready' | 'loading' | 'empty' | 'error'>(
		scanning ? 'loading' : hasProject ? 'ready' : error ? 'error' : 'empty'
	);

	function openRecent(path: string) {
		folderPath = path;
		void handleScan();
	}

	useContextBar(contextBar);

	onMount(() =>
		registerCommands([
			{ id: 'file.open-folder', title: 'Open experiment folder…', group: 'File', run: () => openFolderPicker('experiment') },
			{ id: 'setup.rescan', title: 'Rescan folder', group: 'File', run: () => handleScan(), enabled: () => !!folderPath.trim() && !scanning },
			{
				id: 'setup.save-config',
				title: 'Save channel configuration',
				group: 'File',
				run: () => handleSaveConfig(),
				enabled: () => !!folderPath && !$projectAccess.readOnly && channels.length > 0
			},
			{ id: 'run.main', title: 'Next: Segment', group: 'Analyze', run: () => void goto('/segmentation'), enabled: () => hasProject }
		])
	);

	const ROLES = ['nuclear', 'whole_cell', 'marker'] as const;
	type ChannelField = 'role' | 'name' | 'color' | 'useForSegmentation' | 'quantify' | 'isMitochondrial' | 'isNuclearQuant' | 'isCytoQuant' | 'excluded';
	/** A Nucleus / Cytoplasm tick: refused while there is no nuclear channel (the boxes are disabled then). */
	function regionValue(x: unknown): boolean {
		const on = boolValue(x);
		const blocked = regionColumnsBlocked(channels);
		if (on && blocked) throw new ControlValueError(blocked);
		return on;
	}
	/**
	 * One column of the channel table: get gives `{suffix: value}` for every channel; set takes the
	 * same shape (only the channels named change) and saves like a person's edit in that column.
	 */
	function perChannel<K extends ChannelField>(key: K, check: (v: unknown) => ChannelRole[K]) {
		return {
			get: () => Object.fromEntries(channels.map((c) => [c.suffix, c[key]])),
			set: async (v: unknown) => {
				if (!v || typeof v !== 'object' || Array.isArray(v)) throw new ControlValueError('Not a value per channel.');
				const next = channels.map((c) => ({ ...c }));
				for (const [suffix, value] of Object.entries(v as Record<string, unknown>)) {
					const row = next.find((c) => c.suffix === suffix);
					if (!row) throw new ControlValueError(`No channel ${suffix} in this experiment.`);
					row[key] = check(value);
				}
				channels = next;
				await saveChannelConfig();
			},
			focus: () => {
				const el = document.querySelector<HTMLElement>(`[data-cq-control="experiment.channel.${key}"] input, [data-cq-control="experiment.channel.${key}"] select, [data-cq-control="experiment.channel.${key}"] button`);
				el?.scrollIntoView?.({ block: 'nearest' });
				el?.focus();
			}
		};
	}

	useControls({
		'experiment.folder': {
			get: () => folderPath,
			set: (v) => {
				folderPath = String(v ?? '');
				void handleScan();
			},
			activate: () => openFolderPicker('experiment')
		},
		// The assistant's channel-role suggestion: a list of {suffix, from, to}. Each `to` value that
		// is set replaces that column of the matching channel; colour and Use stay as they are.
		// Then the same save as a person's edit in the table.
		'experiment.channel_table': {
			get: () => channels.map((c) => ({ ...c })),
			set: async (v) => {
				if (!Array.isArray(v)) throw new ControlValueError('Not a channel list.');
				const next = channels.map((c) => ({ ...c }));
				for (const change of v as RoleChange[]) {
					const row = next.find((c) => c.suffix === change?.suffix);
					if (!row) throw new ControlValueError(`No channel ${change?.suffix} in this experiment.`);
					const to = change.to ?? ({} as RoleChange['to']);
					if (to.role !== null && to.role !== undefined) row.role = choiceValue(to.role, ROLES);
					if (to.name !== null && to.name !== undefined) row.name = textValue(to.name);
					if (to.useForSegmentation !== null && to.useForSegmentation !== undefined) row.useForSegmentation = boolValue(to.useForSegmentation);
					if (to.quantify !== null && to.quantify !== undefined) row.quantify = boolValue(to.quantify);
					if (to.isMitochondrial !== null && to.isMitochondrial !== undefined) row.isMitochondrial = boolValue(to.isMitochondrial);
				}
				channels = next;
				await saveChannelConfig();
			}
		},
		'experiment.channel.role': perChannel('role', (x) => choiceValue(x, ROLES)),
		'experiment.channel.name': perChannel('name', textValue),
		'experiment.channel.color': perChannel('color', (x) => {
			const c = textValue(x);
			if (!/^#[0-9a-fA-F]{6}$/.test(c)) throw new ControlValueError('Not a colour.');
			return c;
		}),
		'experiment.channel.useForSegmentation': perChannel('useForSegmentation', boolValue),
		'experiment.channel.quantify': perChannel('quantify', boolValue),
		'experiment.channel.isMitochondrial': perChannel('isMitochondrial', boolValue),
		'experiment.channel.isNuclearQuant': perChannel('isNuclearQuant', regionValue),
		'experiment.channel.isCytoQuant': perChannel('isCytoQuant', regionValue),
		'experiment.channel.excluded': perChannel('excluded', boolValue)
	});
</script>

{#snippet contextBar()}
	<span class="cq-ctx-label">Folder</span>
	<span class="cq-anchor folder" data-cq-control="experiment.folder">
		<input
			type="text"
			class="cq-field-input mono"
			aria-label="Experiment folder"
			placeholder="Select experiment folder…"
			bind:value={folderPath}
			onkeydown={(e) => e.key === 'Enter' && handleScan()}
		/>
	</span>
	<Button onclick={() => openFolderPicker('experiment')} disabled={scanning}>Browse…</Button>
	<ExplainButton target={{ kind: 'parameter', id: 'experiment.folder', label: 'Experiment folder' }} />
	{#if hasProject}
		<span class="cq-ctx-sep" data-fold></span>
		<span class="cq-ctx-group" data-fold>
			<span class="cq-ctx-label">Output</span>
			<input
				type="text"
				class="cq-field-input mono output"
				aria-label="Output folder"
				placeholder="Output folder…"
				bind:value={outPath}
				disabled={$projectAccess.readOnly}
				title={$projectAccess.readOnly ? 'Read-only project' : outPath}
				onchange={() => applyOutputPath(outPath)}
			/>
			<Button
				onclick={() => openFolderPicker('output')}
				disabled={$projectAccess.readOnly}
				title={$projectAccess.readOnly ? 'Read-only project' : undefined}>Browse…</Button
			>
		</span>
		<span data-fold><Button icon={RefreshCw} onclick={handleScan} disabled={scanning || !folderPath.trim()}>Rescan</Button></span>
	{/if}
	<span class="cq-ctx-grow"></span>
	<Button variant={hasProject ? 'primary' : 'default'} icon={ArrowRight} keys="Shift+2" disabled={!hasProject} onclick={() => goto('/segmentation')}>
		Next: Segment
	</Button>
{/snippet}

<svelte:window onkeydown={handleKeydown} />

<Workspace id="setup">
	<WorkspaceDock id="setup" sides={['files', 'right']} data-testid="setup-dock">
		<DockColumn id="files" size={250} min={180} max={420} collapsible label="Files">
			<FilesPanel
				{folderName}
				conditions={$conditions}
				excludedConditions={$excludedConditions}
				excludedTiffs={$excludedTiffs}
				excludedChannels={excludedChannelSet}
				canUndo={$excludedUndoStack.length > 0}
				onToggleCondition={toggleConditionExclude}
				onExcludeSet={(c, b) => {
					const item = allPreviewItems.find((it) => it.condition === c && it.baseName === b);
					if (item) excludeImageSet(c, b, item.channels);
				}}
				onExcludeTiff={excludeTiff}
				onUndo={handleUndo}
				onShow={showSet}
			/>
		</DockColumn>
		<DockColumn id="centre" fill label="Image sets and preview">
			{#if pageState === 'empty'}
				<!-- Nothing open: the whole centre is the empty state (no empty panels under it). -->
				{@render emptySetup()}
			{:else}
			<DockStack id="centre">
				<ImageSetsPanel
					conditions={$conditions}
					{channels}
					excludedConditions={$excludedConditions}
					excludedTiffs={$excludedTiffs}
					current={currentKey}
					onShow={(c, b) => showSet(c, b)}
					children={pageState === 'ready' ? undefined : states}
					banner={$detection?.data_type || error ? dataBanner : undefined}
				/>
				<PreviewPanel
					conditionNames={previewConditionNames}
					current={currentPreview}
					index={previewIndex}
					count={previewItems.length}
					{channels}
					{visibleChannels}
					channel={previewChannel}
					src={previewSrc}
					lut={lutEnabled}
					canUndo={$excludedUndoStack.length > 0}
					onCondition={jumpToCondition}
					onChannel={(ch) => (previewChannel = ch)}
					onPrev={prevPreview}
					onNext={nextPreview}
					onToggleLut={() => (lutEnabled = !lutEnabled)}
					onExcludeChannel={handleExcludeChannel}
					onExcludeAll={handleExcludeAll}
					onUndo={handleUndo}
				/>
				<ChannelsPanel
					bind:channels
					selected={selectedChannel}
					readOnly={$projectAccess.readOnly}
					canSave={!!folderPath}
					message={configSaveMessage}
					warnings={channelWarnings}
					regionBlocked={regionColumnsBlocked(channels)}
					onchange={saveChannelConfig}
					onselect={(i) => (selectedChannel = i)}
					onsave={handleSaveConfig}
				/>
			</DockStack>
			{/if}
		</DockColumn>
		<DockColumn id="right" size={280} min={220} max={440} collapsible label="Inspector and detection">
			<DockStack id="right">
				{#if hasProject && $assistantAvailable}
					<Panel id="setup-helper" title="Set-up helper" size={150} min={80} collapsible data-testid="setup-helper">
						<div class="cq-scroll"><SetupHelperCard aiAvailable /></div>
					</Panel>
				{/if}
				<ChannelInspector bind:channels index={selectedChannel} meta={channelMeta} onchange={saveChannelConfig} />
				<DetectionPanel
					conditions={$conditions}
					detection={$detection}
					{channels}
					excludedConditions={$excludedConditions}
					excludedTiffs={$excludedTiffs}
					activeSets={$activeImageCount}
					totalSets={$totalImages}
					activeTiffs={$activeTiffCount.active}
					totalTiffs={$activeTiffCount.total}
					output={$outputPath}
				/>
			</DockStack>
		</DockColumn>
	</WorkspaceDock>
</Workspace>

{#snippet states()}
	{#if pageState === 'loading' || pageState === 'error'}
		<PanelState
			state={pageState}
			skeleton="rows"
			error={error ? `The folder could not be scanned: ${error}` : undefined}
			onretry={folderPath.trim() ? handleScan : undefined}
		>
			{#snippet children()}{/snippet}
		</PanelState>
	{/if}
{/snippet}

{#snippet emptySetup()}
		<ArtEmpty
			id={PLATES.setup}
			motif="merge"
			title="No experiment open"
			body="Choose a folder of TIFFs. Each sub-folder becomes a condition."
			note="The sample is 18 public TIFFs of U2OS cells (Cell Painting Gallery, CC0): DMSO and BAY-87-2243, three fields each, copied into a folder you choose."
			data-testid="setup-empty"
		>
			<Button variant="primary" icon={FolderOpen} onclick={() => openFolderPicker('experiment')}>Open folder…</Button>
			<Button
				variant="ghost"
				onclick={() =>
					trySampleImages((path) => {
						folderPath = path;
						void handleScan();
					})}
				data-testid="setup-try-sample">Try it with sample images…</Button
			>
			{#if $recents.length > 0}
				<div class="recents" data-testid="setup-recents">
					<div class="cq-section">Recent experiments</div>
					<ul>
						{#each $recents as r (r.path)}
							<li>
								<button type="button" class="recent" onclick={() => openRecent(r.path)} title={r.path}>
									<FolderOpen size={12} aria-hidden="true" /><span class="name">{r.name}</span><span class="path">{r.path}</span>
								</button>
								<IconButton label="Remove {r.name} from the list" icon={X} size={11} onclick={() => removeRecent(r.path)} />
							</li>
						{/each}
					</ul>
				</div>
			{/if}
		</ArtEmpty>
{/snippet}

{#snippet dataBanner()}
	{#if error}
		<Banner tone="bad"><span class="error-text">{error}</span></Banner>
	{/if}
	{#if $detection?.data_type}
		{@const dt = $detection.data_type}
		{@const frames = $detection.n_frames_typical ?? 1}
		<Banner tone={dt === 'timelapse' || $detection.mixed_data_types ? 'warn' : 'info'} data-testid="setup-data-type">
			{#if dt === 'timelapse'}
				Time-lapse: {frames} frames per recording, {$detection.n_image_sets} videos. Segmentation and Quantification read a
				single frame and will refuse these files; use Video to get per-cell traces across all {frames} frames.
			{:else if dt === 'zstack'}
				Z-stack: {frames} z-slices, {$detection.n_image_sets} stacks.
			{:else}
				Images: {$detection.n_image_sets} single images{#if $detection.acquisition_channel}, {$detection.acquisition_channel
						.replace('Channel Name:', '')
						.replace(/;$/, '')
						.trim()}{/if}.
			{/if}
			{#if $detection.mixed_data_types}
				This folder mixes data types. Check each condition before running an analysis.
			{/if}
			{#snippet action()}
				{#if dt === 'timelapse'}
					<Button onclick={() => goto('/video')}>Open video</Button>
				{/if}
			{/snippet}
		</Banner>
	{/if}
{/snippet}

<style>
	.folder {
		flex: 0 1 420px;
		min-width: 160px;
	}
	.folder input {
		width: 100%;
	}
	.output {
		width: 220px;
	}
	.recents {
		width: 100%;
		max-width: 640px;
	}
	.recents ul {
		margin: 0;
		padding: 0;
		list-style: none;
	}
	.recents li {
		display: flex;
		align-items: center;
		gap: var(--cq-s2);
		border-bottom: 1px solid var(--cq-line-2);
	}
	.recent {
		display: flex;
		flex: 1;
		align-items: center;
		gap: 6px;
		min-width: 0;
		height: var(--cq-h-row);
		padding: 0 var(--cq-s4);
		border: 0;
		background: none;
		color: var(--cq-ink);
		font: inherit;
		text-align: left;
		cursor: default;
	}
	.recent:hover {
		background: var(--cq-p2);
	}
	.recent:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.recent .path {
		margin-left: auto;
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
</style>
