<script lang="ts">
	import { onMount, onDestroy } from 'svelte';
	import { get } from 'svelte/store';
	import { Microscope, Play, Square, RotateCcw, ChevronLeft, ChevronRight, ChevronDown, FolderOpen, Calculator, Info, Settings2, Activity } from 'lucide-svelte';
	import { runSegmentation, cancelSegmentation, maskRenderUrl, openResultFolder, runQuantification, getMaskStatus, runNellie, cancelNellie, getSegmentationStatus, listCustomModels } from '$api/client';
	import { modelOptions as buildModelOptions, modelLabel as describeModel, customModelPath, type CustomModel } from './models';
	import { ProgressSocket } from '$api/websocket';
	import type { ProgressMessage, MaskStatusResponse } from '$api/types';
	import { DEFAULT_QC_SETTINGS, qcFilterRequest, quantRunChoices } from '../quantification/request';
	import ConfirmDialog from '$components/ui/ConfirmDialog.svelte';
	import EditedMasksDialog from '$lib/components/editor/EditedMasksDialog.svelte';
	import { EditedMasksError, type EditedImage, type EditsUnknown } from '$api/client';
	import { sessionId } from '$stores/session';
	import { detection, channelRoles, conditions, excludedConditions, activeImageCount, projectAccess } from '$stores/experiment';
	import {
		segParams, segTaskId, resetSegState,
		segRunning, segProgress, segMessage, segStage, segWsStatus,
		segElapsed, segResult, segLogs, segCompletedImages,
		nuclearSegAvailable,
		conditionOverrides, type ConditionSegOverride, type CompletedImage,
		nellieSegParams, type NellieSegParams,
		nellieTaskId, nellieRunning, nellieProgress, nellieMessage, nellieStage, nellieStatus, nellieResult,
	} from '$stores/segmentation';
	import { quantTaskId, qcFilterResults, type QCFilterResult } from '$stores/quantification';
	import TaskStatus from '$components/progress/TaskStatus.svelte';
	import GpuWait from '$components/progress/GpuWait.svelte';
	import { isWaitingForGpu } from '$lib/stage';

	let logPre: HTMLPreElement | undefined = $state();
	let socket: ProgressSocket | null = null;

	// Combined analysis: run quantification after segmentation
	let alsoQuantify = $state(true);
	let quantRunning = $state(false);
	let quantProgress = $state(0);
	let quantMessage = $state('');
	let quantStage = $state('');
	let quantWaiting = $derived(quantRunning && isWaitingForGpu({ stage: quantStage, message: quantMessage }));
	let segWaiting = $derived($segRunning && $segWsStatus === 'running' && isWaitingForGpu({ stage: $segStage, message: $segMessage }));
	let nellieWaiting = $derived($nellieRunning && isWaitingForGpu({ stage: $nellieStage, message: $nellieMessage }));
	let quantStatus = $state('pending');
	let quantElapsed = $state(0);
	let quantResult = $state<Record<string, unknown> | null>(null);
	let quantSocket: ProgressSocket | null = null;

	// Nellie chained analysis
	let nellieSocket: ProgressSocket | null = null;
	let nellieAdvExpanded = $state(false);
	let nelliePixelExpanded = $state(false);

	let availableChannels = $derived($detection?.suggested_markers ?? []);

	// Use the user's channel config (quantify checkbox) — fall back to auto-detection
	// Same source and same rules as the Quantification page's Run.
	let channelsToQuantify = $derived(quantRunChoices($channelRoles, $detection?.suggested_markers ?? [], $segParams.use_gpu));
	let markerSuffixes = $derived(channelsToQuantify.marker_suffixes);

	// Mask status (existing masks on disk)
	let maskStatus = $state<MaskStatusResponse | null>(null);
	let dialogOpen = $state(false);
	let dialogTitle = $state('');
	let dialogMessage = $state('');
	let dialogActions = $state<Array<{label: string; variant: 'primary' | 'secondary' | 'danger'; onclick: () => void}>>([]);

	async function checkMaskStatus() {
		if (!$sessionId) return;
		try {
			const status = await getMaskStatus($sessionId);
			maskStatus = status;
			if (status.has_nuclear) $nuclearSegAvailable = true;
		} catch {
			maskStatus = null;
		}
	}

	// WS message tracking (local — only needed while connected)
	let prevCurrent = -1;
	let prevCondition = '';
	let prevImageSet = '';

	// ── Preview carousel state (local UI, derived from store) ──
	let previewIndex = $state(0);
	let activeCondition = $state('');
	let overlayStyle: 'filled' | 'outline' = $state('outline');
	let overlayBg = $state('');  // channel suffix, set dynamically
	let previewMode = $state<'cells' | 'nuclei'>('cells');

	// Build preview channel options from channel roles
	let previewChannelOptions = $derived(
		$channelRoles
			.filter(r => !r.excluded)
			.map(r => ({ suffix: r.suffix, label: r.name || r.suffix }))
	);

	// Default to cyto/brightfield suffix if available
	$effect(() => {
		if (!overlayBg && previewChannelOptions.length > 0) {
			const cyto = $channelRoles.find(r => r.role === 'whole_cell' && !r.excluded);
			overlayBg = cyto?.suffix ?? previewChannelOptions[0].suffix;
		}
	});

	let previewConditions = $derived(
		[...new Set($segCompletedImages.map(img => img.condition))]
	);

	let filteredImages = $derived(
		activeCondition
			? $segCompletedImages.filter(img => img.condition === activeCondition)
			: $segCompletedImages
	);

	let currentPreview = $derived(filteredImages[previewIndex] ?? null);

	let previewSrc = $derived(
		currentPreview && $sessionId
			? maskRenderUrl($sessionId, currentPreview.condition, currentPreview.baseName, 800, overlayStyle, overlayBg, previewMode === 'nuclei')
			: null
	);

	// Clamp index when filter changes
	$effect(() => {
		if (previewIndex >= filteredImages.length && filteredImages.length > 0) {
			previewIndex = filteredImages.length - 1;
		}
	});

	// Auto-select first condition tab
	$effect(() => {
		if (!activeCondition && previewConditions.length > 0) {
			activeCondition = previewConditions[0];
		}
	});

	// Only models that really load: Cellpose-SAM and the lab's fine-tuned models.
	// A saved legacy name (Cyto3, Nuclei...) is shown as "Cellpose-SAM (was: Cyto3)".
	let customModels = $state<CustomModel[]>([]);
	onMount(async () => {
		try {
			customModels = (await listCustomModels()).models ?? [];
		} catch {
			customModels = [];
		}
	});
	let modelOptions = $derived(buildModelOptions($segParams.model_type, customModels));

	function connectWebSocket() {
		if (!$sessionId || socket) return;
		socket = new ProgressSocket($sessionId);
		socket.onMessage(handleWSMessage);
		socket.onExhausted(() => {
			$segRunning = false;
			$segWsStatus = 'error';
			$segMessage = 'Connection lost — please re-scan and try again';
			socket = null;
		});
		socket.connect();
	}

	function disconnectWebSocket() {
		socket?.disconnect();
		socket = null;
	}

	function handleWSMessage(msg: ProgressMessage) {

		if (msg.logs && msg.logs.length > 0) {
			$segLogs = msg.logs;
			if (logPre) {
				requestAnimationFrame(() => {
					if (logPre) logPre.scrollTop = logPre.scrollHeight;
				});
			}
		}

		if (msg.type === 'progress') {
			$segProgress = msg.progress ?? 0;
			$segMessage = msg.message ?? '';
			$segStage = msg.stage ?? '';
			$segWsStatus = 'running';
			$segElapsed = msg.elapsed_seconds ?? 0;

			// Detect completed image: when current increments, previous image finished
			const cur = msg.current ?? 0;
			if (cur > prevCurrent && prevCurrent >= 0 && prevCondition && prevImageSet) {
				const images = get(segCompletedImages);
				const already = images.some(
					img => img.condition === prevCondition && img.baseName === prevImageSet
				);
				if (!already) {
					$segCompletedImages = [...images, { condition: prevCondition, baseName: prevImageSet }];
					previewIndex = filteredImages.length;
				}
			}
			prevCurrent = cur;
			prevCondition = msg.condition ?? '';
			prevImageSet = msg.image_set ?? '';
			if ((msg.data as Record<string, unknown>)?.has_nuclear) {
				$nuclearSegAvailable = true;
			}
		} else if (msg.type === 'task_complete') {
			// Last image also completed
			if (prevCondition && prevImageSet) {
				const images = get(segCompletedImages);
				const already = images.some(
					img => img.condition === prevCondition && img.baseName === prevImageSet
				);
				if (!already) {
					$segCompletedImages = [...images, { condition: prevCondition, baseName: prevImageSet }];
				}
			}
			$segStage = '';
			$segProgress = 100;
			$segWsStatus = msg.status ?? 'complete';
			$segMessage = msg.message ?? '';
			$segElapsed = msg.elapsed_seconds ?? 0;
			$segResult = (msg.data as Record<string, unknown>) ?? null;
			$segRunning = false;
			disconnectWebSocket();
			checkMaskStatus();

			// Auto-chain quantification
			if (alsoQuantify && (msg.status === 'complete') && $sessionId) {
				startQuantification();
			}
		}
	}

	// Confirmation dialog content
	let confirmSkipExisting = $state(false);

	// Derived summary for confirmation
	let activeConditionNames = $derived(
		$conditions.filter(c => !$excludedConditions.has(c.name)).map(c => c.name)
	);
	let segChannels = $derived(
		$channelRoles.filter(r => r.useForSegmentation && !r.excluded)
	);
	let quantChannels = $derived(
		$channelRoles.filter(r => r.quantify && !r.excluded)
	);
	let modelLabel = $derived(describeModel($segParams.model_type, customModels));
	let condChOverrideSummary = $derived(
		Object.entries($conditionOverrides)
			.filter(([, ov]) => ov.segmentation_suffixes && ov.segmentation_suffixes.length > 0)
			.map(([name, ov]) => `${name}: ${ov.segmentation_suffixes!.map(s => $channelRoles.find(r => r.suffix === s)?.name || s).join(', ')}`)
	);

	async function handleRun() {
		if (!$sessionId) return;

		// Check for existing masks
		await checkMaskStatus();

		// Build confirmation dialog
		dialogTitle = 'Confirm Analysis';
		confirmSkipExisting = false;

		if (maskStatus && maskStatus.total_masks > 0) {
			if (maskStatus.is_complete) {
				dialogActions = [
					{ label: 'Re-run All', variant: 'primary', onclick: () => { dialogOpen = false; doRun(false); } },
					{ label: 'Cancel', variant: 'danger', onclick: () => { dialogOpen = false; } },
				];
			} else {
				confirmSkipExisting = true;
				dialogActions = [
					{ label: 'Continue', variant: 'primary', onclick: () => { dialogOpen = false; doRun(true); } },
					{ label: 'Start Fresh', variant: 'secondary', onclick: () => { dialogOpen = false; doRun(false); } },
					{ label: 'Cancel', variant: 'danger', onclick: () => { dialogOpen = false; } },
				];
			}
		} else {
			dialogActions = [
				{ label: alsoQuantify ? 'Run Analysis' : 'Run Segmentation', variant: 'primary', onclick: () => { dialogOpen = false; doRun(false); } },
				{ label: 'Cancel', variant: 'danger', onclick: () => { dialogOpen = false; } },
			];
		}

		dialogOpen = true;
	}

	// Local task-id refs — must be declared before use in doRun/startQuantification/startNellie
	let _segTaskId = '';
	let _quantTaskId = '';
	let _nellieTaskIdLocal = '';

	// The websocket is the primary progress channel, but it is connected AFTER
	// the run POST returns. A task that fails immediately (e.g. a broken torch
	// import) emits its terminal event into an empty callback list, and the UI
	// would sit at "Submitting... 0%" forever. Poll the status endpoint as a
	// fallback so a missed event can never strand the page.
	let segPollTimer: ReturnType<typeof setInterval> | null = null;

	function stopSegPoll() {
		if (segPollTimer !== null) {
			clearInterval(segPollTimer);
			segPollTimer = null;
		}
	}

	function startSegPoll(taskId: string) {
		stopSegPoll();
		segPollTimer = setInterval(async () => {
			if (!taskId) {
				stopSegPoll();
				return;
			}
			try {
				const st = await getSegmentationStatus(taskId);
				// Only act on terminal states: the websocket owns live progress.
				if (st.status === 'error' || st.status === 'cancelled') {
					$segStage = '';
					$segWsStatus = st.status;
					$segMessage = st.error || st.message || 'Task failed';
					$segRunning = false;
					stopSegPoll();
					disconnectWebSocket();
				} else if (st.status === 'complete') {
					$segWsStatus = 'complete';
					$segRunning = false;
					stopSegPoll();
				}
			} catch {
				// A 404 means the server no longer knows this task - it cannot
				// progress, so stop rather than poll a dead id forever.
				$segWsStatus = 'error';
				$segMessage = 'Task is no longer known to the server';
				$segRunning = false;
				stopSegPoll();
			}
		}, 3000);
	}

	// A run refused because it would overwrite hand-edited masks: the person
	// chooses, for this run only, then the same run is submitted again.
	let editedPrompt = $state<{ count: number; edited: EditedImage[]; skipExisting: boolean; unknown: EditsUnknown | null } | null>(null);

	function chooseEdited(choice: 'skip' | 'overwrite' | null) {
		const prompt = editedPrompt;
		editedPrompt = null;
		if (prompt && choice) doRun(prompt.skipExisting, choice);
	}

	async function doRun(skipExisting: boolean, edited?: 'skip' | 'overwrite') {
		if (!$sessionId) return;
		$segRunning = true;
		$segProgress = 0;
		$segMessage = 'Submitting...';
		$segStage = '';
		$segWsStatus = 'pending';
		$segResult = null;
		$segLogs = [];
		if (!skipExisting) {
			$segCompletedImages = [];
		}
		prevCurrent = -1;
		prevCondition = '';
		prevImageSet = '';
		activeCondition = '';
		previewIndex = 0;

		try {
			// Send user's channel selection for segmentation input
			const userSegSuffixes = $channelRoles
				.filter(r => r.useForSegmentation && !r.excluded)
				.map(r => r.suffix);

			// Build per-condition overrides (filter out empty ones)
			const overrides: Record<string, Record<string, unknown>> = {};
			for (const [name, ov] of Object.entries($conditionOverrides)) {
				const filtered = Object.fromEntries(
					Object.entries(ov).filter(([, v]) => v !== undefined && v !== null)
				);
				if (Object.keys(filtered).length > 0) overrides[name] = filtered;
			}

			// Batch size had no effect on segmentation (images are segmented one
			// at a time), so it is no longer offered or sent; old saved settings may hold one.
			const { batch_size: _unusedBatchSize, ...params } = $segParams;
			const { task_id } = await runSegmentation($sessionId, {
				...params,
				// A fine-tuned model is loaded from its file; null for Cellpose-SAM.
				custom_model_path: customModelPath(params.model_type, customModels),
				skip_existing: skipExisting,
				segmentation_suffixes: userSegSuffixes.length > 0 ? userSegSuffixes : null,
				condition_overrides: Object.keys(overrides).length > 0 ? overrides : undefined,
				...(edited ? { edited } : {}),
			} as any);
			$segTaskId = task_id;
			_segTaskId = task_id;
			$segWsStatus = 'running';

			// Connect WS after we have the task_id so filtering works immediately
			connectWebSocket();
			startSegPoll(task_id);
		} catch (e) {
			$segRunning = false;
			if (e instanceof EditedMasksError) {
				// Nothing was queued: back to idle, and ask.
				$segWsStatus = 'pending';
				$segMessage = '';
				editedPrompt = { count: e.edited_count, edited: e.edited, skipExisting, unknown: e.edits_unknown };
				return;
			}
			$segWsStatus = 'error';
			$segMessage = e instanceof Error ? e.message : 'Failed to start segmentation';
			disconnectWebSocket();
		}
	}

	async function startQuantification() {
		if (!$sessionId) return;
		quantRunning = true;
		quantProgress = 0;
		quantMessage = 'Starting quantification...';
		quantStage = '';
		quantStatus = 'running';
		quantResult = null;
		$qcFilterResults = [];

		try {
			// The Quantification page's starting QC panel: border cells removed,
			// every shape filter unticked (what this run always did).
			const defaultQC = qcFilterRequest(DEFAULT_QC_SETTINGS);

			const { task_id } = await runQuantification($sessionId, {
				background_method: 'auto',
				...channelsToQuantify,
				qc_filters: defaultQC,
				outlier_threshold: 3.5,
			});
			$quantTaskId = task_id;
			_quantTaskId = task_id;

			// Connect WS after we have the task_id so filtering works immediately
			quantSocket = new ProgressSocket($sessionId);
			quantSocket.onMessage(handleQuantWSMessage);
			quantSocket.connect();
		} catch (e) {
			quantRunning = false;
			quantStatus = 'error';
			quantMessage = e instanceof Error ? e.message : 'Quantification failed';
			quantSocket?.disconnect();
			quantSocket = null;
		}
	}

	function handleQuantWSMessage(msg: ProgressMessage) {

		// Append quantification logs to the shared terminal output
		if (msg.logs && msg.logs.length > 0) {
			$segLogs = msg.logs;
			if (logPre) {
				requestAnimationFrame(() => {
					if (logPre) logPre.scrollTop = logPre.scrollHeight;
				});
			}
		}

		if (msg.type === 'progress') {
			quantProgress = msg.progress ?? 0;
			quantMessage = msg.message ?? '';
			quantStage = msg.stage ?? '';
			quantStatus = 'running';
			quantElapsed = msg.elapsed_seconds ?? 0;
			// Capture QC filter results
			const qc = (msg.data as Record<string, unknown>)?.qc as QCFilterResult | undefined;
			if (qc) {
				$qcFilterResults = [...$qcFilterResults, qc];
			}
		} else if (msg.type === 'task_complete') {
			quantStage = '';
			quantProgress = 100;
			quantStatus = msg.status ?? 'complete';
			quantMessage = msg.message ?? '';
			quantElapsed = msg.elapsed_seconds ?? 0;
			quantResult = (msg.data as Record<string, unknown>) ?? null;
			quantRunning = false;
			quantSocket?.disconnect();
			quantSocket = null;
			// Auto-chain nellie
			if ($nellieSegParams.enabled && quantStatus === 'complete') {
				startNellie();
			}
		}
	}

	async function startNellie() {
		if (!$sessionId) return;
		$nellieRunning = true;
		$nellieProgress = 0;
		$nellieMessage = 'Starting organelle analysis...';
		$nellieStage = '';
		$nellieStatus = 'running';
		$nellieResult = null;

		const p = $nellieSegParams;
		const includeLevels: string[] = [];
		if (p.include_organelle) includeLevels.push('organelle');
		if (p.include_branch) includeLevels.push('branch');

		try {
			const { task_id } = await runNellie($sessionId, {
				channel_suffix: p.channel_suffix || undefined,
				device: p.device,
				remove_edges: p.remove_edges,
				otsu_thresh_intensity: p.otsu_thresh_intensity,
				low_memory: p.low_memory,
				pixel_size_xy: p.pixel_size_xy ? parseFloat(p.pixel_size_xy) : null,
				pixel_size_z: p.pixel_size_z ? parseFloat(p.pixel_size_z) : null,
				time_interval: p.time_interval ? parseFloat(p.time_interval) : null,
				include_levels: includeLevels,
			});
			$nellieTaskId = task_id;
			_nellieTaskIdLocal = task_id;

			// Connect WS after we have the task_id so filtering works immediately
			nellieSocket = new ProgressSocket($sessionId);
			nellieSocket.onMessage(handleNellieWSMessage);
			nellieSocket.connect();
		} catch (e) {
			$nellieRunning = false;
			$nellieStatus = 'error';
			$nellieMessage = e instanceof Error ? e.message : 'Nellie failed';
			nellieSocket?.disconnect();
			nellieSocket = null;
		}
	}

	async function doNellieCancel() {
		if ($nellieTaskId) {
			try { await cancelNellie($nellieTaskId); } catch { /* ignore */ }
		}
		$nellieRunning = false;
		$nellieStatus = 'error';
		$nellieMessage = 'Cancelled';
		nellieSocket?.disconnect();
		nellieSocket = null;
	}

	function handleNellieWSMessage(msg: ProgressMessage) {

		if (msg.logs && msg.logs.length > 0) {
			$segLogs = msg.logs;
			if (logPre) requestAnimationFrame(() => { if (logPre) logPre.scrollTop = logPre.scrollHeight; });
		}

		if (msg.type === 'progress') {
			$nellieProgress = msg.progress ?? 0;
			$nellieMessage = msg.message ?? '';
			$nellieStage = msg.stage ?? '';
			$nellieStatus = 'running';
		} else if (msg.type === 'task_complete') {
			$nellieStage = '';
			$nellieProgress = 100;
			$nellieStatus = msg.status ?? 'complete';
			$nellieMessage = msg.message ?? '';
			$nellieResult = (msg.data as Record<string, unknown>) ?? null;
			$nellieRunning = false;
			nellieSocket?.disconnect();
			nellieSocket = null;
		}
	}

	async function handleCancel() {
		if ($segTaskId) {
			try {
				await cancelSegmentation($segTaskId);
			} catch {
				return; // refused: the engine's message is already shown as a notice
			}
			$segRunning = false;
			$segWsStatus = 'cancelled';
			$segMessage = 'Cancelled by user';
			disconnectWebSocket();
		}
	}

	// Cancelled while waiting for the GPU: back to idle, nothing to report.
	function handleCancelledWaiting() {
		disconnectWebSocket();
		handleReset();
	}

	function handleCancelledQuantWaiting() {
		quantSocket?.disconnect();
		quantSocket = null;
		quantRunning = false;
		quantProgress = 0;
		quantMessage = '';
		quantStage = '';
		quantStatus = 'pending';
		checkMaskStatus();
	}

	function handleCancelledNellieWaiting() {
		nellieSocket?.disconnect();
		nellieSocket = null;
		$nellieRunning = false;
		$nellieProgress = 0;
		$nellieMessage = '';
		$nellieStage = '';
		$nellieStatus = 'pending';
	}

	function handleReset() {
		stopSegPoll();
		resetSegState();
		activeCondition = '';
		previewIndex = 0;
		previewMode = 'cells';
		quantRunning = false;
		quantProgress = 0;
		quantMessage = '';
		quantStage = '';
		quantStatus = 'pending';
		quantResult = null;
		checkMaskStatus();
	}

	function prevPreview() {
		if (previewIndex > 0) previewIndex--;
	}

	function nextPreview() {
		if (previewIndex < filteredImages.length - 1) previewIndex++;
	}

	// Reconnect WebSocket if task is still running when we mount
	onMount(() => {
		if ($segRunning && $segTaskId && $sessionId) {
			connectWebSocket();
		}
	});

	// Check mask status when session changes (runs on mount + session change)
	let prevSessionId = '';
	$effect(() => {
		const sid = $sessionId;
		if (sid && sid !== prevSessionId) {
			prevSessionId = sid;
			checkMaskStatus();
		}
	});

	onDestroy(() => {
		stopSegPoll();
		disconnectWebSocket();
		quantSocket?.disconnect();
		quantSocket = null;
		nellieSocket?.disconnect();
		nellieSocket = null;
	});
</script>

<ConfirmDialog
	open={dialogOpen}
	title={dialogTitle}
	message=""
	actions={dialogActions}
>
	{#snippet body()}
		<div class="confirm-summary">
			{#if confirmSkipExisting && maskStatus}
				<div class="confirm-notice font-ui">
					Found masks for {maskStatus.total_masks} of {maskStatus.expected_total} images.
				</div>
			{/if}

			<div class="confirm-section">
				<div class="confirm-label font-ui">Conditions</div>
				<div class="confirm-tags">
					{#each activeConditionNames as name}
						<span class="confirm-tag cond-tag">{name}</span>
					{/each}
				</div>
				<div class="confirm-detail font-mono">{$activeImageCount} image sets</div>
			</div>

			<div class="confirm-section">
				<div class="confirm-label font-ui">Segmentation Channels</div>
				<div class="confirm-tags">
					{#each segChannels as ch}
						<span class="confirm-tag" style="border-left: 3px solid {ch.color}">
							{ch.name || ch.suffix}
						</span>
					{/each}
					{#if segChannels.length === 0}
						<span class="confirm-detail font-mono">Auto-detect</span>
					{/if}
				</div>
				{#if condChOverrideSummary.length > 0}
					<div class="confirm-detail font-mono" style="margin-top: 2px;">
						{#each condChOverrideSummary as line}
							{line}{' '}
						{/each}
					</div>
				{/if}
			</div>

			<div class="confirm-section">
				<div class="confirm-label font-ui">Model</div>
				<div class="confirm-detail font-mono">
					{modelLabel} &middot; diameter {$segParams.diameter ?? 'auto'} &middot; flow {$segParams.flow_threshold.toFixed(1)} &middot; prob {$segParams.cellprob_threshold.toFixed(1)} &middot; min {$segParams.min_size}px
				</div>
			</div>

			{#if alsoQuantify}
				<div class="confirm-section">
					<div class="confirm-label font-ui">Quantify Markers</div>
					<div class="confirm-tags">
						{#each quantChannels as ch}
							<span class="confirm-tag" style="border-left: 3px solid {ch.color}">
								{ch.name || ch.suffix}
							</span>
						{/each}
						{#if quantChannels.length === 0}
							<span class="confirm-detail font-mono">{markerSuffixes.join(', ') || 'Auto-detect'}</span>
						{/if}
					</div>
				</div>
			{/if}

			<div class="confirm-section">
				<div class="confirm-detail font-mono">
					GPU {$segParams.use_gpu ? 'on' : 'off'}
					{#if alsoQuantify}&middot; + quantification{/if}
				</div>
			</div>
		</div>
	{/snippet}
</ConfirmDialog>

<EditedMasksDialog open={editedPrompt !== null} count={editedPrompt?.count ?? 0}
	edited={editedPrompt?.edited ?? []} unknown={editedPrompt?.unknown ?? null} onchoose={chooseEdited} />

<div class="page-segmentation">
	<div class="two-col">
		<!-- Parameters Panel -->
		<section class="panel">
			<h2 class="section-header">Analysis Parameters</h2>

			<div class="form-grid">
				<div class="form-field">
					<label class="field-label font-ui">Model</label>
					<select class="field-input font-ui" bind:value={$segParams.model_type}>
						{#each modelOptions as opt}
							<option value={opt.value}>{opt.label}</option>
						{/each}
					</select>
				</div>

				<div class="form-field">
					<label class="field-label font-ui">Diameter (px)</label>
					<input
						type="number"
						class="field-input font-mono"
						bind:value={$segParams.diameter}
						placeholder="Auto-detect"
						min="1"
						max="500"
					/>
					<span class="field-hint font-ui">Leave empty for auto-detection</span>
				</div>

				<div class="form-field">
					<label class="field-label font-ui">Flow Threshold</label>
					<div class="range-row">
						<input
							type="range"
							class="field-range"
							bind:value={$segParams.flow_threshold}
							min="0"
							max="3"
							step="0.1"
						/>
						<span class="field-value font-mono">{$segParams.flow_threshold.toFixed(1)}</span>
					</div>
				</div>

				<div class="form-field">
					<label class="field-label font-ui">Cell Probability</label>
					<div class="range-row">
						<input
							type="range"
							class="field-range"
							bind:value={$segParams.cellprob_threshold}
							min="-6"
							max="6"
							step="0.5"
						/>
						<span class="field-value font-mono">{$segParams.cellprob_threshold.toFixed(1)}</span>
					</div>
				</div>

				<div class="form-field">
					<label class="field-label font-ui">Min Cell Size (px)</label>
					<input
						type="number"
						class="field-input font-mono"
						bind:value={$segParams.min_size}
						min="1"
						max="1000"
					/>
				</div>

				<div class="form-field">
					<label class="field-label font-ui">
						<input type="checkbox" bind:checked={$segParams.use_gpu} />
						Use GPU
					</label>
				</div>

				<div class="divider"></div>

				<div class="form-field">
					<label class="field-label quantify-toggle font-ui">
						<input type="checkbox" bind:checked={alsoQuantify} />
						<Calculator size={14} />
						Run Quantification After
					</label>
					{#if alsoQuantify}
						<span class="field-hint font-ui">
							Auto background, border cells removed (no shape filters), MAD outlier detection (3.5)
						</span>
						{#if markerSuffixes.length > 0}
							<div class="marker-list font-mono">
								{#each markerSuffixes as suffix}
									<span class="marker-tag">{suffix}</span>
								{/each}
							</div>
						{/if}
					{/if}
				</div>

				<div class="form-field">
					<label class="field-label quantify-toggle font-ui">
						<input type="checkbox" bind:checked={$nellieSegParams.enabled} />
						<Activity size={14} />
						Run Organelle Analysis After
					</label>
					{#if $nellieSegParams.enabled}
						<span class="field-hint font-ui">
							Nellie: organelle segmentation, morphology, network metrics per cell
						</span>

						<!-- Nellie channel -->
						<div class="nellie-sub">
							<label class="field-label font-ui" for="nellie-ch">Channel</label>
							{#if $channelRoles.filter(r => !r.excluded).length > 0}
								<select id="nellie-ch" class="field-input font-ui" bind:value={$nellieSegParams.channel_suffix}>
									<option value="">Auto (first available)</option>
									{#each $channelRoles.filter(r => !r.excluded) as ch}
										<option value={ch.suffix}>{ch.suffix} ({ch.name || ch.suffix})</option>
									{/each}
								</select>
							{:else}
								<input id="nellie-ch" type="text" class="field-input font-mono"
									bind:value={$nellieSegParams.channel_suffix}
									placeholder="e.g. C1, mito" />
							{/if}
						</div>

						<!-- Device -->
						<div class="nellie-sub">
							<label class="field-label font-ui" for="nellie-device">Device</label>
							<select id="nellie-device" class="field-input font-ui" bind:value={$nellieSegParams.device}>
								<option value="gpu">GPU (CUDA)</option>
								<option value="auto">Auto</option>
								<option value="cpu">CPU</option>
							</select>
						</div>

						<!-- Feature levels -->
						<div class="nellie-sub">
							<label class="field-label font-ui">Features</label>
							<div class="nellie-checks">
								<label class="toggle-row font-ui">
									<input type="checkbox" bind:checked={$nellieSegParams.include_organelle} />
									<span>Organelle morphology</span>
								</label>
								<label class="toggle-row font-ui">
									<input type="checkbox" bind:checked={$nellieSegParams.include_branch} />
									<span>Network / branch metrics</span>
								</label>
							</div>
						</div>

						<!-- Advanced -->
						<details class="nellie-details">
							<summary class="nellie-summary font-ui" onclick={(e) => { nellieAdvExpanded = !(e.currentTarget.parentElement as HTMLDetailsElement).open; }}>
								Advanced &amp; pixel size
							</summary>
							<div class="nellie-advanced">
								<label class="toggle-row font-ui">
									<input type="checkbox" bind:checked={$nellieSegParams.remove_edges} />
									<span>Remove edge organelles</span>
								</label>
								<label class="toggle-row font-ui">
									<input type="checkbox" bind:checked={$nellieSegParams.otsu_thresh_intensity} />
									<span>Otsu thresholding</span>
								</label>
								<label class="toggle-row font-ui">
									<input type="checkbox" bind:checked={$nellieSegParams.low_memory} />
									<span>Low-memory mode</span>
								</label>
								<div class="nellie-pixel-row">
									<div class="nellie-px-field">
										<label class="field-label font-ui">XY (µm)</label>
										<input type="number" class="field-input font-mono"
											bind:value={$nellieSegParams.pixel_size_xy}
											placeholder="auto" step="0.001" min="0" />
									</div>
									<div class="nellie-px-field">
										<label class="field-label font-ui">Z (µm)</label>
										<input type="number" class="field-input font-mono"
											bind:value={$nellieSegParams.pixel_size_z}
											placeholder="2D" step="0.01" min="0" />
									</div>
									<div class="nellie-px-field">
										<label class="field-label font-ui">T (s)</label>
										<input type="number" class="field-input font-mono"
											bind:value={$nellieSegParams.time_interval}
											placeholder="static" step="1" min="0" />
									</div>
								</div>
							</div>
						</details>
					{/if}
				</div>
			</div>

			<!-- Per-condition overrides -->
			{#if activeConditionNames.length > 1}
				<details class="per-condition-section">
					<summary class="per-condition-summary font-ui">
						<Settings2 size={14} />
						Per-Condition Settings
						{#if Object.keys($conditionOverrides).length > 0}
							<span class="override-count font-mono">{Object.keys($conditionOverrides).length} customized</span>
						{/if}
					</summary>
					<div class="per-condition-grid">
						{#each activeConditionNames as condName}
							{@const hasOverride = !!$conditionOverrides[condName]}
							<div class="per-condition-row" class:has-override={hasOverride}>
								<div class="per-condition-header">
									<label class="font-ui per-condition-name">{condName}</label>
									<button class="btn-tiny font-ui" onclick={() => {
										if (hasOverride) {
											const copy = {...$conditionOverrides};
											delete copy[condName];
											$conditionOverrides = copy;
										} else {
											$conditionOverrides = {...$conditionOverrides, [condName]: {}};
										}
									}}>
										{hasOverride ? 'Reset' : 'Customize'}
									</button>
								</div>
								{#if hasOverride}
									{@const globalSegSuffixes = $channelRoles.filter(r => r.useForSegmentation && !r.excluded).map(r => r.suffix)}
									{@const condSegSuffixes = $conditionOverrides[condName]?.segmentation_suffixes ?? null}
									<div class="per-condition-channels">
										<label class="field-label font-ui">Seg Channels</label>
										<div class="per-condition-ch-row">
											{#each $channelRoles.filter(r => !r.excluded) as ch}
												{@const isActive = condSegSuffixes ? condSegSuffixes.includes(ch.suffix) : globalSegSuffixes.includes(ch.suffix)}
												<label class="per-condition-ch-label font-ui" style="border-left: 2px solid {ch.color}; padding-left: 4px;">
													<input type="checkbox" checked={isActive}
														onchange={() => {
															const current = condSegSuffixes ?? [...globalSegSuffixes];
															const next = isActive
																? current.filter((s: string) => s !== ch.suffix)
																: [...current, ch.suffix];
															$conditionOverrides = {...$conditionOverrides, [condName]: {
																...$conditionOverrides[condName],
																segmentation_suffixes: next.length > 0 ? next : undefined
															}};
														}} />
													{ch.name || ch.suffix}
												</label>
											{/each}
										</div>
									</div>
									<div class="per-condition-fields">
										<label class="field-label font-ui">Diameter</label>
										<input type="number" class="field-input field-sm font-mono"
											value={$conditionOverrides[condName]?.diameter ?? ''}
											placeholder={String($segParams.diameter ?? 'auto')}
											onchange={(e) => {
												const v = e.currentTarget.value;
												$conditionOverrides = {...$conditionOverrides, [condName]: {
													...$conditionOverrides[condName],
													diameter: v ? Number(v) : undefined
												}};
											}} />
										<label class="field-label font-ui">Flow</label>
										<input type="number" class="field-input field-sm font-mono" step="0.1"
											value={$conditionOverrides[condName]?.flow_threshold ?? ''}
											placeholder={String($segParams.flow_threshold)}
											onchange={(e) => {
												const v = e.currentTarget.value;
												$conditionOverrides = {...$conditionOverrides, [condName]: {
													...$conditionOverrides[condName],
													flow_threshold: v ? Number(v) : undefined
												}};
											}} />
										<label class="field-label font-ui">Min Size</label>
										<input type="number" class="field-input field-sm font-mono"
											value={$conditionOverrides[condName]?.min_size ?? ''}
											placeholder={String($segParams.min_size)}
											onchange={(e) => {
												const v = e.currentTarget.value;
												$conditionOverrides = {...$conditionOverrides, [condName]: {
													...$conditionOverrides[condName],
													min_size: v ? Number(v) : undefined
												}};
											}} />
										<label class="field-label font-ui" title="Override Cellpose model for this condition">Model</label>
										<select class="field-input field-sm font-mono"
											value={$conditionOverrides[condName]?.model_type ?? ''}
											onchange={(e) => {
												const v = e.currentTarget.value;
												$conditionOverrides = {...$conditionOverrides, [condName]: {
													...$conditionOverrides[condName],
													model_type: v || undefined
												}};
											}}>
											<option value="">Global ({modelLabel})</option>
											<!-- fine-tuned models only load as the global model -->
											{#each buildModelOptions($conditionOverrides[condName]?.model_type, customModels, { includeCustom: false, globalModel: $segParams.model_type }) as opt}
												<option value={opt.value}>{opt.label}</option>
											{/each}
										</select>
										<label class="field-label font-ui" title="Gaussian pre-blur sigma — fills in hollow/ring-shaped nuclei (0 = off)">Pre-blur σ</label>
										<input type="number" class="field-input field-sm font-mono" step="0.5" min="0"
											value={$conditionOverrides[condName]?.pre_smooth_sigma ?? ''}
											placeholder="0"
											onchange={(e) => {
												const v = e.currentTarget.value;
												$conditionOverrides = {...$conditionOverrides, [condName]: {
													...$conditionOverrides[condName],
													pre_smooth_sigma: v ? Number(v) : undefined
												}};
											}} />
									</div>
								{/if}
							</div>
						{/each}
					</div>
				</details>
			{/if}

			{#if maskStatus && !$segRunning && !quantRunning}
				{#if maskStatus.total_masks > 0}
					<div class="mask-banner">
						<Info size={14} />
						<span class="font-ui">
							{maskStatus.total_masks} mask{maskStatus.total_masks !== 1 ? 's' : ''} found
							{#if !maskStatus.is_complete}
								({maskStatus.expected_total - maskStatus.total_masks} remaining)
							{/if}
						</span>
					</div>
				{/if}
				{#if maskStatus.has_results}
					<div class="mask-banner results-banner">
						<Info size={14} />
						<span class="font-ui">
							Results found ({maskStatus.results_n_cells} cells)
							— <a href="/results">view results</a>
						</span>
					</div>
				{/if}
			{/if}

			<div class="action-row">
				<button
					class="btn btn-primary font-ui"
					onclick={handleRun}
					disabled={$segRunning || quantRunning || !$sessionId || $projectAccess.readOnly}
					title={$projectAccess.readOnly ? 'Read-only project' : undefined}
				>
					<Play size={16} />
					{alsoQuantify && $nellieSegParams.enabled ? 'Run Full Analysis' : alsoQuantify ? 'Run Analysis' : 'Run Segmentation'}
				</button>
				{#if maskStatus && maskStatus.total_masks > 0 && !$segRunning && !quantRunning}
					<button
						class="btn btn-secondary font-ui"
						onclick={startQuantification}
						disabled={!$sessionId || $projectAccess.readOnly}
						title={$projectAccess.readOnly ? 'Read-only project' : undefined}
					>
						<Calculator size={16} />
						Quantify Existing Masks
					</button>
					{#if $nellieRunning}
						<!-- While it waits for the GPU, the waiting state has the one Cancel. -->
						{#if !nellieWaiting}
							<button
								class="btn btn-danger font-ui"
								onclick={doNellieCancel}
							>
								<Square size={16} />
								Cancel Nellie
							</button>
						{/if}
					{:else}
						<button
							class="btn btn-secondary font-ui"
							onclick={startNellie}
							disabled={!$sessionId || $projectAccess.readOnly}
							title={$projectAccess.readOnly ? 'Read-only project' : undefined}
						>
							<Activity size={16} />
							Nellie from Masks
						</button>
					{/if}
				{/if}
				{#if $segRunning && !segWaiting}
					<button class="btn btn-secondary font-ui" onclick={handleCancel}>
						<Square size={16} />
						Cancel
					</button>
				{/if}
				{#if !$segRunning && $segWsStatus !== 'pending'}
					<button class="btn btn-secondary font-ui" onclick={handleReset}>
						<RotateCcw size={16} />
						Reset
					</button>
				{/if}
			</div>
		</section>

		<!-- Status / Preview Panel -->
		<section class="panel preview-panel">
			<h2 class="section-header">Analysis Status</h2>

			{#if $segTaskId}
				<TaskStatus
					taskId={$segTaskId}
					status={$segWsStatus}
					progress={$segProgress}
					message={$segMessage}
					stage={$segStage}
					elapsed={$segElapsed}
					result={$segResult}
					oncancelled={handleCancelledWaiting}
				/>

				<!-- Quantification status (chained) -->
				{#if alsoQuantify && (quantStatus !== 'pending' || quantRunning)}
					<div class="quant-status">
						<h3 class="quant-status-header font-ui">
							<Calculator size={14} />
							Quantification
						</h3>
						{#if quantWaiting}
							<GpuWait taskId={$quantTaskId} message={quantMessage} oncancelled={handleCancelledQuantWaiting} />
						{:else if quantRunning}
							<div class="quant-progress-row">
								<div class="quant-progress-bar">
									<div class="quant-progress-fill" style="width: {quantProgress}%"></div>
								</div>
								<span class="quant-progress-pct font-mono">{Math.round(quantProgress)}%</span>
							</div>
							<p class="quant-message font-ui">{quantMessage}</p>
						{:else if quantStatus === 'complete'}
							<p class="quant-done font-ui">
								Quantification complete
								{#if quantResult}
									&mdash; {quantResult.total_cells} cells,
									{quantResult.qc_rejected} QC rejected,
									{quantResult.outliers_flagged} outliers flagged
								{/if}
							</p>
						{:else if quantStatus === 'error'}
							<p class="quant-error font-ui">{quantMessage}</p>
						{/if}
					</div>
				{/if}

				<!-- Nellie status (chained after seg+quant) -->
				{#if $nellieRunning || $nellieStatus !== 'pending'}
					<div class="quant-status">
						<h3 class="quant-status-header font-ui">
							<Activity size={14} />
							Organelle Analysis (Nellie)
						</h3>
						{#if nellieWaiting}
							<GpuWait taskId={$nellieTaskId} message={$nellieMessage} oncancelled={handleCancelledNellieWaiting} />
						{:else if $nellieRunning}
							<div class="quant-progress-row">
								<div class="quant-progress-bar">
									<div class="quant-progress-fill" style="width: {$nellieProgress}%"></div>
								</div>
								<span class="quant-progress-pct font-mono">{Math.round($nellieProgress)}%</span>
							</div>
							<p class="quant-message font-ui">{$nellieMessage}</p>
						{:else if $nellieStatus === 'complete'}
							<p class="quant-done font-ui">
								Organelle analysis complete
								{#if $nellieResult}
									— {$nellieResult.total_cells} cells across {$nellieResult.conditions} conditions
								{/if}
							</p>
						{:else if $nellieStatus === 'error'}
							<p class="quant-error font-ui">{$nellieMessage}</p>
						{/if}
					</div>
				{/if}

				<!-- Segmentation Preview carousel -->
				{#if $segCompletedImages.length > 0}
					<div class="seg-preview">
						<h3 class="seg-preview-header font-ui">
							Segmentation Preview
							<span class="seg-preview-count font-mono">{$segCompletedImages.length} images</span>
							<span class="style-toggle">
								{#each previewChannelOptions as ch}
									<button class="style-btn font-ui" class:active={overlayBg === ch.suffix}
										onclick={() => { overlayBg = ch.suffix; }}>{ch.label}</button>
								{/each}
							</span>
							<span class="style-toggle">
								<button class="style-btn font-ui" class:active={overlayStyle === 'filled'}
									onclick={() => { overlayStyle = 'filled'; }}>Filled</button>
								<button class="style-btn font-ui" class:active={overlayStyle === 'outline'}
									onclick={() => { overlayStyle = 'outline'; }}>Outline</button>
							</span>
							{#if $nuclearSegAvailable}
								<span class="style-toggle">
									<button class="style-btn font-ui" class:active={previewMode === 'cells'}
										onclick={() => previewMode = 'cells'}>Cells</button>
									<button class="style-btn font-ui" class:active={previewMode === 'nuclei'}
										title="Nuclei found by Cellpose-SAM on the nuclear channel"
										onclick={() => previewMode = 'nuclei'}>Nuclei</button>
								</span>
							{/if}
						</h3>

						<!-- Condition tabs -->
						{#if previewConditions.length > 1}
							<div class="preview-tabs">
								{#each previewConditions as cName}
									<button class="preview-tab font-ui" class:active={activeCondition === cName}
										onclick={() => { activeCondition = cName; previewIndex = 0; }}>
										{cName}
									</button>
								{/each}
							</div>
						{/if}

						<!-- Preview frame -->
						<div class="preview-frame">
							{#if previewSrc}
								{#key previewSrc}
									<img src={previewSrc} alt="{currentPreview?.condition}/{currentPreview?.baseName}" class="preview-img" />
								{/key}
							{/if}
						</div>

						<!-- Navigation -->
						<div class="preview-nav">
							<button class="icon-btn" onclick={prevPreview} disabled={previewIndex === 0}>
								<ChevronLeft size={18} />
							</button>
							<span class="preview-label font-ui">
								{currentPreview?.condition} / {currentPreview?.baseName}
								<span class="preview-count font-mono">({previewIndex + 1}/{filteredImages.length})</span>
							</span>
							<button class="icon-btn" onclick={nextPreview} disabled={previewIndex >= filteredImages.length - 1}>
								<ChevronRight size={18} />
							</button>
							<button
								class="icon-btn folder-btn"
								title="Open result folder"
								onclick={() => {
									if (currentPreview && $sessionId) {
										openResultFolder($sessionId, currentPreview.condition, currentPreview.baseName);
									}
								}}
								disabled={!currentPreview}
							>
								<FolderOpen size={16} />
							</button>
						</div>
					</div>
				{/if}

				<details class="log-panel">
					<summary class="log-summary font-ui">
						Terminal Output {#if $segLogs.length > 0}<span class="log-count">{$segLogs.length} lines</span>{/if}
					</summary>
					<pre class="log-output font-mono" bind:this={logPre}>{$segLogs.length > 0 ? $segLogs.join('\n') : 'Waiting for output...'}</pre>
				</details>

			{:else}
				<!-- Standalone quantification status (no seg task running) -->
				{#if quantStatus !== 'pending' || quantRunning}
					<div class="quant-status">
						<h3 class="quant-status-header font-ui">
							<Calculator size={14} />
							Quantification
						</h3>
						{#if quantWaiting}
							<GpuWait taskId={$quantTaskId} message={quantMessage} oncancelled={handleCancelledQuantWaiting} />
						{:else if quantRunning}
							<div class="quant-progress-row">
								<div class="quant-progress-bar">
									<div class="quant-progress-fill" style="width: {quantProgress}%"></div>
								</div>
								<span class="quant-progress-pct font-mono">{Math.round(quantProgress)}%</span>
							</div>
							<p class="quant-message font-ui">{quantMessage}</p>
						{:else if quantStatus === 'complete'}
							<p class="quant-done font-ui">
								Quantification complete
								{#if quantResult}
									— {quantResult.total_cells} cells,
									{quantResult.qc_rejected} QC rejected,
									{quantResult.outliers_flagged} outliers flagged
								{/if}
							</p>
						{:else if quantStatus === 'error'}
							<p class="quant-error font-ui">{quantMessage}</p>
						{/if}

						{#if $segLogs.length > 0}
							<details class="log-panel" style="margin-top: 12px;" open>
								<summary class="log-summary font-ui">
									Terminal Output <span class="log-count">{$segLogs.length} lines</span>
								</summary>
								<pre class="log-output font-mono" bind:this={logPre}>{$segLogs.join('\n')}</pre>
							</details>
						{/if}
					</div>
				{/if}

				<!-- Standalone nellie status -->
				{#if $nellieRunning || $nellieStatus !== 'pending'}
					<div class="quant-status">
						<h3 class="quant-status-header font-ui">
							<Activity size={14} />
							Organelle Analysis (Nellie)
						</h3>
						{#if nellieWaiting}
							<GpuWait taskId={$nellieTaskId} message={$nellieMessage} oncancelled={handleCancelledNellieWaiting} />
						{:else if $nellieRunning}
							<div class="quant-progress-row">
								<div class="quant-progress-bar">
									<div class="quant-progress-fill" style="width: {$nellieProgress}%"></div>
								</div>
								<span class="quant-progress-pct font-mono">{Math.round($nellieProgress)}%</span>
							</div>
							<p class="quant-message font-ui">{$nellieMessage}</p>
						{:else if $nellieStatus === 'complete'}
							<p class="quant-done font-ui">
								Organelle analysis complete
								{#if $nellieResult}
									— {$nellieResult.total_cells} cells across {$nellieResult.conditions} conditions
								{/if}
							</p>
						{:else if $nellieStatus === 'error'}
							<p class="quant-error font-ui">{$nellieMessage}</p>
						{/if}
						{#if $segLogs.length > 0}
							<details class="log-panel" style="margin-top: 12px;" open>
								<summary class="log-summary font-ui">
									Terminal Output <span class="log-count">{$segLogs.length} lines</span>
								</summary>
								<pre class="log-output font-mono" bind:this={logPre}>{$segLogs.join('\n')}</pre>
							</details>
						{/if}
					</div>
				{/if}

				{#if quantStatus === 'pending' && !quantRunning && !$nellieRunning && $nellieStatus === 'pending'}
					<div class="preview-area">
						<div class="placeholder font-ui">
							<Microscope size={48} strokeWidth={1} />
							<p>Configure parameters and run segmentation</p>
							<p class="hint">Cellpose will detect cells across all loaded conditions</p>
						</div>
					</div>
				{/if}
			{/if}
		</section>
	</div>
</div>

<style>
	.page-segmentation {
		max-width: 1200px;
	}

	.two-col {
		display: grid;
		grid-template-columns: 380px 1fr;
		gap: 24px;
		align-items: start;
	}

	.panel {
		background: var(--bg-elevated);
		border: 1px solid var(--border);
		border-radius: var(--radius-lg);
		padding: 24px;
		box-shadow: var(--shadow-card);
		transition: var(--transition-theme);
	}

	:global(.dark) .panel {
		box-shadow: none;
	}

	.form-grid {
		display: flex;
		flex-direction: column;
		gap: 18px;
	}

	.form-field {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}

	.field-label {
		font-size: 12px;
		font-weight: 500;
		color: var(--text);
		display: flex;
		align-items: center;
		gap: 6px;
	}

	:global(.dark) .field-label {
		color: var(--text-muted);
		text-transform: uppercase;
		letter-spacing: 0.04em;
		font-size: 11px;
	}

	.field-input {
		padding: 10px 12px;
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
		color: var(--text);
		font-size: 13px;
	}

	.field-input:focus {
		border-color: var(--accent);
		outline: none;
		box-shadow: 0 0 0 3px var(--accent-soft);
	}

	.range-row {
		display: flex;
		align-items: center;
		gap: 10px;
	}

	.field-range {
		flex: 1;
		accent-color: var(--accent);
	}

	.field-value {
		font-size: 12px;
		color: var(--accent);
		min-width: 36px;
		text-align: right;
	}

	.field-hint {
		font-size: 11px;
		color: var(--text-faint);
	}

	.action-row {
		display: flex;
		gap: 10px;
		margin-top: 24px;
	}

	.btn {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		padding: 10px 20px;
		border-radius: var(--radius-md);
		font-size: 13px;
		font-weight: 600;
		cursor: pointer;
		transition: all var(--transition-fast);
		border: none;
	}

	.btn:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}

	.btn-primary {
		background: var(--accent);
		color: white;
	}

	:global(.dark) .btn-primary {
		color: #000;
	}

	.btn-primary:hover:not(:disabled) {
		filter: brightness(1.1);
		transform: translateY(-1px);
	}

	.btn-secondary {
		background: var(--bg);
		color: var(--text);
		border: 1px solid var(--border);
	}

	.btn-secondary:hover {
		border-color: var(--accent);
		color: var(--accent);
	}

	.preview-panel {
		min-height: 400px;
		display: flex;
		flex-direction: column;
		gap: 16px;
	}

	.preview-area {
		flex: 1;
		display: flex;
		align-items: center;
		justify-content: center;
	}

	.placeholder {
		text-align: center;
		color: var(--text-faint);
	}

	.placeholder p {
		margin-top: 12px;
		font-size: 13px;
	}

	.placeholder .hint {
		font-size: 11px;
		margin-top: 4px;
	}

	/* ── Segmentation preview ──────────────────────────── */

	.seg-preview {
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
		padding: 12px;
	}

	.seg-preview-header {
		font-size: 13px;
		font-weight: 600;
		color: var(--text);
		margin: 0 0 10px;
		display: flex;
		align-items: center;
		gap: 8px;
	}

	.seg-preview-count {
		font-weight: 400;
		font-size: 11px;
		color: var(--text-faint);
	}

	.style-toggle {
		margin-left: auto;
		display: flex;
		gap: 1px;
		background: var(--border);
		border-radius: var(--radius-sm);
		overflow: hidden;
	}

	.style-btn {
		background: var(--bg-elevated);
		border: none;
		padding: 3px 10px;
		font-size: 11px;
		font-weight: 500;
		color: var(--text-muted);
		cursor: pointer;
		transition: all var(--transition-fast);
	}

	.style-btn:hover {
		color: var(--text);
	}

	.style-btn.active {
		background: var(--accent);
		color: white;
	}

	:global(.dark) .style-btn.active {
		color: #000;
	}

	.preview-tabs {
		display: flex;
		gap: 1px;
		margin-bottom: 8px;
		border-bottom: 1px solid var(--border);
	}

	.preview-tab {
		background: none;
		border: none;
		padding: 5px 12px;
		font-size: 12px;
		font-weight: 600;
		color: var(--text-muted);
		cursor: pointer;
		border-bottom: 2px solid transparent;
		transition: all var(--transition-fast);
	}

	.preview-tab:hover {
		color: var(--text);
	}

	.preview-tab.active {
		color: var(--accent);
		border-bottom-color: var(--accent);
	}

	.preview-frame {
		background: #000;
		border-radius: var(--radius-md);
		overflow: hidden;
		position: relative;
		aspect-ratio: 4 / 3;
	}

	.preview-img {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
		object-fit: contain;
	}

	.preview-nav {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 10px;
		margin-top: 8px;
	}

	.preview-label {
		font-size: 12px;
		color: var(--text);
		text-align: center;
	}

	.preview-count {
		color: var(--text-muted);
		font-size: 11px;
	}

	.icon-btn {
		background: none;
		border: none;
		color: var(--text-muted);
		cursor: pointer;
		padding: 4px;
		display: inline-flex;
		align-items: center;
		border-radius: var(--radius-sm);
	}

	.icon-btn:hover:not(:disabled) {
		color: var(--accent);
		background: var(--accent-soft);
	}

	.icon-btn:disabled {
		opacity: 0.3;
		cursor: not-allowed;
	}

	.folder-btn {
		margin-left: 8px;
	}

	/* ── Log panel ──────────────────────────────────────── */

	.log-panel {
		margin-top: 16px;
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
		overflow: hidden;
	}

	.log-summary {
		padding: 10px 14px;
		cursor: pointer;
		font-size: 13px;
		font-weight: 600;
		color: var(--text);
		user-select: none;
		display: flex;
		align-items: center;
		gap: 8px;
	}

	.log-summary:hover {
		color: var(--accent);
	}

	.log-count {
		font-weight: 400;
		font-size: 11px;
		color: var(--text-faint);
	}

	.log-output {
		max-height: 320px;
		overflow-y: auto;
		padding: 12px 14px;
		margin: 0;
		font-size: 12px;
		line-height: 1.5;
		color: #d4d4d4;
		background: #1e1e1e;
		border-top: 1px solid var(--border);
		white-space: pre-wrap;
		word-break: break-all;
	}

	/* ── Mask status banner ───────────────────────────── */

	.mask-banner {
		display: flex;
		align-items: center;
		gap: 8px;
		padding: 10px 14px;
		background: var(--accent-soft);
		border: 1px solid var(--accent);
		border-radius: var(--radius-md);
		font-size: 12px;
		color: var(--accent);
		margin-top: 4px;
	}

	.results-banner {
		background: rgba(76, 175, 80, 0.08);
		border-color: rgba(76, 175, 80, 0.4);
		color: #4caf50;
	}

	.results-banner a {
		color: inherit;
		text-decoration: underline;
	}

	/* ── Quantify toggle + chained status ──────────────── */

	.divider {
		height: 1px;
		background: var(--border);
		margin: 4px 0;
	}

	.quantify-toggle {
		color: var(--accent) !important;
	}

	.marker-list {
		display: flex;
		flex-wrap: wrap;
		gap: 4px;
		margin-top: 2px;
	}

	.marker-tag {
		font-size: 10px;
		padding: 2px 8px;
		background: var(--accent-soft);
		color: var(--accent);
		border-radius: var(--radius-pill);
	}

	.quant-status {
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
		padding: 12px;
		margin-top: 12px;
	}

	.quant-status-header {
		font-size: 12px;
		font-weight: 600;
		color: var(--accent);
		margin: 0 0 10px;
		display: flex;
		align-items: center;
		gap: 6px;
	}

	.quant-progress-row {
		display: flex;
		align-items: center;
		gap: 10px;
	}

	.quant-progress-bar {
		flex: 1;
		height: 6px;
		background: var(--border);
		border-radius: 3px;
		overflow: hidden;
	}

	.quant-progress-fill {
		height: 100%;
		background: var(--accent);
		border-radius: 3px;
		transition: width 0.3s ease;
	}

	.quant-progress-pct {
		font-size: 11px;
		color: var(--text-muted);
		min-width: 36px;
		text-align: right;
	}

	.quant-message {
		font-size: 11px;
		color: var(--text-muted);
		margin: 6px 0 0;
	}

	.quant-done {
		font-size: 12px;
		color: var(--accent);
		margin: 0;
	}

	.quant-error {
		font-size: 12px;
		color: #e44;
		margin: 0;
	}

	/* ── Confirm dialog summary ────────────────────────── */

	.confirm-summary {
		display: flex;
		flex-direction: column;
		gap: 12px;
	}

	.confirm-notice {
		font-size: 12px;
		color: var(--accent);
		padding: 8px 12px;
		background: var(--accent-soft);
		border-radius: var(--radius-md);
		border: 1px solid var(--accent);
	}

	.confirm-section {
		display: flex;
		flex-direction: column;
		gap: 4px;
	}

	.confirm-label {
		font-size: 11px;
		font-weight: 600;
		color: var(--text-muted);
		text-transform: uppercase;
		letter-spacing: 0.04em;
	}

	.confirm-tags {
		display: flex;
		flex-wrap: wrap;
		gap: 4px;
	}

	.confirm-tag {
		font-size: 11px;
		padding: 2px 8px;
		border: 1px solid var(--border);
		border-radius: var(--radius-pill);
		background: var(--bg);
		font-family: var(--font-mono);
	}

	.cond-tag {
		border-color: var(--accent);
		color: var(--accent);
	}

	.confirm-detail {
		font-size: 12px;
		color: var(--text-muted);
	}

	/* ── Per-condition settings ──────────────────────────── */

	.per-condition-section {
		margin-top: 16px;
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
		overflow: hidden;
	}

	.per-condition-summary {
		padding: 10px 14px;
		cursor: pointer;
		font-size: 12px;
		font-weight: 600;
		color: var(--text-muted);
		display: flex;
		align-items: center;
		gap: 6px;
		user-select: none;
	}

	.per-condition-summary:hover {
		color: var(--text);
	}

	.override-count {
		font-size: 10px;
		font-weight: 400;
		color: var(--accent);
		margin-left: auto;
	}

	.per-condition-grid {
		padding: 8px 14px 14px;
		display: flex;
		flex-direction: column;
		gap: 8px;
	}

	.per-condition-row {
		padding: 8px;
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
	}

	.per-condition-row.has-override {
		border-color: var(--accent);
		background: var(--accent-soft);
	}

	.per-condition-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
	}

	.per-condition-name {
		font-size: 12px;
		font-weight: 600;
		color: var(--text);
	}

	.btn-tiny {
		font-size: 10px;
		padding: 2px 8px;
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		background: var(--bg-elevated);
		color: var(--text-muted);
		cursor: pointer;
	}

	.btn-tiny:hover {
		border-color: var(--accent);
		color: var(--accent);
	}

	.per-condition-channels {
		margin-bottom: 6px;
	}

	.per-condition-channels .field-label {
		margin-bottom: 4px;
	}

	.per-condition-ch-row {
		display: flex;
		flex-wrap: wrap;
		gap: 6px 10px;
	}

	.per-condition-ch-label {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		font-size: 11px;
		color: var(--text);
		cursor: pointer;
	}

	.per-condition-ch-label input[type="checkbox"] {
		accent-color: var(--accent);
		width: 13px;
		height: 13px;
		cursor: pointer;
	}

	.per-condition-fields {
		display: grid;
		grid-template-columns: auto 1fr;
		gap: 4px 8px;
		margin-top: 8px;
		align-items: center;
	}

	.field-sm {
		padding: 4px 8px;
		font-size: 12px;
	}

	@media (max-width: 900px) {
		.two-col {
			grid-template-columns: 1fr;
		}
	}

	/* ── Nellie sub-controls ──────────────────────────────── */

	.nellie-sub {
		display: flex;
		flex-direction: column;
		gap: 4px;
		margin-top: 8px;
		padding-left: 22px;
	}

	.nellie-checks {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}

	.toggle-row {
		display: flex;
		align-items: center;
		gap: 6px;
		font-size: 12px;
		color: var(--text);
		cursor: pointer;
	}

	.toggle-row input[type='checkbox'] {
		accent-color: var(--accent);
	}

	.nellie-details {
		margin-top: 8px;
		padding-left: 22px;
	}

	.nellie-summary {
		font-size: 11px;
		color: var(--text-muted);
		cursor: pointer;
		user-select: none;
		list-style: none;
	}

	.nellie-summary:hover {
		color: var(--accent);
	}

	.nellie-advanced {
		display: flex;
		flex-direction: column;
		gap: 8px;
		margin-top: 8px;
		padding: 10px;
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-md);
	}

	.nellie-pixel-row {
		display: grid;
		grid-template-columns: 1fr 1fr 1fr;
		gap: 8px;
		margin-top: 4px;
	}

	.nellie-px-field {
		display: flex;
		flex-direction: column;
		gap: 4px;
	}
</style>
