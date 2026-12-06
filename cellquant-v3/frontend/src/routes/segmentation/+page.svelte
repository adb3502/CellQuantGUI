<script lang="ts">
	import { countOf } from '$lib/ui/number';
	import { onMount, onDestroy } from 'svelte';
	import { get } from 'svelte/store';
	import { goto } from '$app/navigation';
	import { Play, Square, RotateCcw, ChevronLeft, ChevronRight, FolderOpen, Calculator, Activity } from 'lucide-svelte';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import { useControls } from '$lib/shell/controls';
	import { boolValue, choiceValue, ControlValueError, numberValue, requiredNumber } from '$lib/shell/control-values';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import { PLATES } from '$lib/art/catalog';
	import Button from '$lib/ui/Button.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import Banner from '$lib/ui/Banner.svelte';
	import ExplainButton from '$lib/ui/ExplainButton.svelte';
	import ParametersPanel from '$lib/components/segmentation/ParametersPanel.svelte';
	import OverridesTable from '$lib/components/segmentation/OverridesTable.svelte';
	import '$lib/components/studio/studio.css';
	import { runSegmentation, cancelSegmentation, maskRenderUrl, openResultFolder, runQuantification, getMaskStatus, runNellie, cancelNellie, getSegmentationStatus, listCustomModels } from '$api/client';
	import { modelOptions as buildModelOptions, modelLabel as describeModel, customModelPath, type CustomModel } from './models';
	import { ProgressSocket } from '$api/websocket';
	import type { ProgressMessage, MaskStatusResponse } from '$api/types';
	import { DEFAULT_QC_SETTINGS, qcFilterRequest, quantRunChoices } from '../quantification/request';
	import ConfirmDialog from '$components/ui/ConfirmDialog.svelte';
	import EditedMasksDialog from '$lib/components/editor/EditedMasksDialog.svelte';
	import { EditedMasksError, getEditedInRun, type EditedImage, type EditsUnknown } from '$api/client';
	import { sessionId } from '$stores/session';
	import { detection, channelRoles, conditions, excludedConditions, activeImageCount, projectAccess } from '$stores/experiment';
	import {
		segParams, segTaskId, resetSegState,
		segRunning, segProgress, segMessage, segStage, segWsStatus,
		segElapsed, segResult, segLogs, segCompletedImages,
		nuclearSegAvailable,
		conditionOverrides, overridesFor, type ConditionSegOverride, type CompletedImage,
		nellieSegParams, type NellieSegParams,
		nellieTaskId, nellieRunning, nellieProgress, nellieMessage, nellieStage, nellieStatus, nellieResult,
	} from '$stores/segmentation';
	import { quantTaskId, qcFilterResults, type QCFilterResult } from '$stores/quantification';
	import { maskCoverage } from '$lib/masks/summary';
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
			$segMessage = 'Connection to the engine lost. Rescan the folder and run again.';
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
			$segMessage = (msg.status === 'error' ? msg.error : null) ?? msg.message ?? '';
			segErrorCode = msg.status === 'error' ? (msg.error_code ?? null) : null;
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
			.filter(([name]) => $conditions.some((c) => c.name === name))
			.filter(([, ov]) => ov.segmentation_suffixes && ov.segmentation_suffixes.length > 0)
			.map(([name, ov]) => `${name}: ${ov.segmentation_suffixes!.map(s => $channelRoles.find(r => r.suffix === s)?.name || s).join(', ')}`)
	);

	async function handleRun() {
		if (!$sessionId) return;

		// Check for existing masks
		await checkMaskStatus();

		// Build confirmation dialog
		dialogTitle = 'Confirm analysis';
		confirmSkipExisting = false;

		if (maskStatus && maskStatus.total_masks > 0) {
			if (maskStatus.is_complete) {
				dialogActions = [
					{ label: 'Re-run all', variant: 'primary', onclick: () => { dialogOpen = false; doRun(false); } },
					{ label: 'Cancel', variant: 'danger', onclick: () => { dialogOpen = false; } },
				];
			} else {
				confirmSkipExisting = true;
				dialogActions = [
					{ label: 'Continue', variant: 'primary', onclick: () => { dialogOpen = false; doRun(true); } },
					{ label: 'Start fresh', variant: 'secondary', onclick: () => { dialogOpen = false; doRun(false); } },
					{ label: 'Cancel', variant: 'danger', onclick: () => { dialogOpen = false; } },
				];
			}
		} else {
			dialogActions = [
				{ label: alsoQuantify ? 'Run analysis' : 'Run segmentation', variant: 'primary', onclick: () => { dialogOpen = false; doRun(false); } },
				{ label: 'Cancel', variant: 'danger', onclick: () => { dialogOpen = false; } },
			];
		}

		dialogOpen = true;
	}

	// Local task-id refs — must be declared before use in doRun/startQuantification/startNellie
	let _segTaskId = '';
	/** Why the last segmentation failed, from the engine: `gpu` offers a run on the CPU. */
	let segErrorCode = $state<string | null>(null);

	/** The GPU failed: untick Use GPU and ask to run again (the usual confirmation). */
	function runOnCpu() {
		$segParams.use_gpu = false;
		segErrorCode = null;
		void handleRun();
	}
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
					segErrorCode = st.error_code ?? null;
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
		if (!edited) {
			// Ask first whether this run would touch masks edited by hand, so the usual path never
			// meets the run's 409 (which stays as the guard for an edit made in between).
			try {
				const found = await getEditedInRun($sessionId, skipExisting);
				if (found.edited_count > 0) {
					editedPrompt = { count: found.edited_count, edited: found.edited, skipExisting, unknown: found.edits_unknown };
					return;
				}
			} catch {
				// Not answered: the run's own guard asks instead.
			}
		}
		$segRunning = true;
		$segProgress = 0;
		$segMessage = 'Submitting...';
		$segStage = '';
		$segWsStatus = 'pending';
		segErrorCode = null;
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
			const overrides = overridesFor($conditionOverrides, $conditions.map((c) => c.name));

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

		_quantTaskId = '';
		stopQuantPoll();
		// Connect before the request: the engine sends a task's end only to sockets open at that
		// moment, and a run that fails at once must still reach this page.
		quantSocket?.disconnect();
		quantSocket = new ProgressSocket($sessionId);
		quantSocket.onMessage(handleQuantWSMessage);
		quantSocket.connect();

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
			// A terminal event sent before the socket was ready is never replayed: poll as well.
			startQuantPoll(task_id);
		} catch (e) {
			quantRunning = false;
			quantStatus = 'error';
			quantMessage = e instanceof Error ? e.message : 'Quantification failed';
			quantSocket?.disconnect();
			quantSocket = null;
		}
	}

	let quantPollTimer: ReturnType<typeof setInterval> | null = null;

	function stopQuantPoll() {
		if (quantPollTimer !== null) {
			clearInterval(quantPollTimer);
			quantPollTimer = null;
		}
	}

	/** Same fallback as startSegPoll: only terminal states, the socket owns live progress. */
	function startQuantPoll(taskId: string) {
		stopQuantPoll();
		quantPollTimer = setInterval(async () => {
			if (taskId !== _quantTaskId || !quantRunning) {
				stopQuantPoll();
				return;
			}
			try {
				const st = await getSegmentationStatus(taskId);
				if (taskId !== _quantTaskId || !quantRunning) return;
				if (st.status === 'error' || st.status === 'cancelled' || st.status === 'complete')
					finishQuant(st.status, st.error || st.message || (st.status === 'complete' ? '' : 'Quantification failed'), (st.result as Record<string, unknown> | null) ?? null, st.elapsed_seconds ?? quantElapsed);
			} catch {
				finishQuant('error', 'Task is no longer known to the server', null, quantElapsed);
			}
		}, 3000);
	}

	function finishQuant(status: string, message: string, data: Record<string, unknown> | null, elapsed: number) {
		stopQuantPoll();
		quantStage = '';
		quantProgress = status === 'complete' ? 100 : quantProgress;
		quantStatus = status;
		quantMessage = message;
		quantElapsed = elapsed;
		quantResult = data;
		quantRunning = false;
		quantSocket?.disconnect();
		quantSocket = null;
		// Auto-chain nellie
		if ($nellieSegParams.enabled && status === 'complete') {
			startNellie();
		}
	}

	function handleQuantWSMessage(msg: ProgressMessage) {
		// Only this run's messages: before its id is known, none are.
		if (msg.task_id && msg.task_id !== _quantTaskId) return;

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
			quantProgress = 100;
			finishQuant(msg.status ?? 'complete', msg.message ?? '', (msg.data as Record<string, unknown>) ?? null, msg.elapsed_seconds ?? 0);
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
		stopQuantPoll();
		disconnectWebSocket();
		quantSocket?.disconnect();
		quantSocket = null;
		nellieSocket?.disconnect();
		nellieSocket = null;
	});

	// ── Studio Panels: context bar, commands, control anchors ──

	const runLabel = $derived(alsoQuantify && $nellieSegParams.enabled ? 'Run full analysis' : alsoQuantify ? 'Run analysis' : 'Run segmentation');
	const canRun = $derived(!$segRunning && !quantRunning && !!$sessionId && !$projectAccess.readOnly);
	const hasMasks = $derived(!!maskStatus && maskStatus.total_masks > 0 && !$segRunning && !quantRunning);
	const showQuant = $derived((quantStatus !== 'pending' || quantRunning) && (!$segTaskId || alsoQuantify));
	const showNellie = $derived($nellieRunning || $nellieStatus !== 'pending');
	const idle = $derived(!$segTaskId && !showQuant && !showNellie);

	useContextBar(contextBar);

	onMount(() =>
		registerCommands([
			{ id: 'run.main', title: 'Run analysis', group: 'Analyze', run: () => handleRun(), enabled: () => canRun },
			{ id: 'analyze.cancel', title: 'Cancel running job', group: 'Analyze', run: () => handleCancel(), enabled: () => $segRunning }
		])
	);

	// The assistant's handles: the same stores the Parameters panel binds to, with the panel's own
	// rules (a NumberField's range and empty rule, the model list, a checkbox's on/off).
	const segRules = {
		model_type: (v: unknown) => choiceValue(v, modelOptions.map((o) => o.value)),
		diameter: (v: unknown) => numberValue(v, { min: 1, max: 500, allowEmpty: true }),
		flow_threshold: (v: unknown) => requiredNumber(v, { min: 0, max: 3 }),
		cellprob_threshold: (v: unknown) => requiredNumber(v, { min: -6, max: 6 }),
		min_size: (v: unknown) => requiredNumber(v, { min: 1, max: 1000 }),
		use_gpu: boolValue
	};
	const seg = (key: keyof typeof segRules) => ({
		get: () => get(segParams)[key] ?? null,
		set: (v: unknown) => {
			const x = segRules[key](v);
			segParams.update((p) => ({ ...p, [key]: x }));
		}
	});
	// Nellie keeps its numbers as text (the request parses them); empty means auto.
	const nellieText = (v: unknown) => {
		const n = numberValue(v, { min: 0, allowEmpty: true });
		return n === null ? '' : String(n);
	};
	const nellieNum = (s: string | number | null | undefined) => (s === '' || s === null || s === undefined ? null : Number(s));
	const nelRules = {
		channel_suffix: (v: unknown) => choiceValue(v, get(channelRoles).filter((r) => !r.excluded).map((r) => r.suffix)),
		device: (v: unknown) => choiceValue(v, ['gpu', 'auto', 'cpu'] as const),
		low_memory: boolValue,
		otsu_thresh_intensity: boolValue,
		remove_edges: boolValue,
		pixel_size_xy: nellieText,
		pixel_size_z: nellieText,
		time_interval: nellieText
	};
	const NELLIE_NUMBERS = new Set(['pixel_size_xy', 'pixel_size_z', 'time_interval']);
	const nel = (key: keyof typeof nelRules) => ({
		get: () => {
			const v = get(nellieSegParams)[key];
			return NELLIE_NUMBERS.has(key) ? nellieNum(v as string) : v;
		},
		set: (v: unknown) => {
			const x = nelRules[key](v);
			nellieSegParams.update((p) => ({ ...p, [key]: x }));
		}
	});
	const overrideRules: Record<keyof ConditionSegOverride, (v: unknown) => unknown> = {
		diameter: (v) => numberValue(v, { min: 1, max: 500, allowEmpty: true }),
		flow_threshold: (v) => numberValue(v, { min: 0, max: 3, allowEmpty: true }),
		cellprob_threshold: (v) => numberValue(v, { min: -6, max: 6, allowEmpty: true }),
		min_size: (v) => numberValue(v, { min: 1, max: 1000, allowEmpty: true }),
		model_type: (v) => (v === null || v === '' ? null : choiceValue(v, modelOptions.map((o) => o.value))),
		pre_smooth_sigma: (v) => numberValue(v, { min: 0, allowEmpty: true }),
		segmentation_suffixes: (v) => {
			if (v === null) return null;
			if (!Array.isArray(v) || v.length === 0) throw new ControlValueError('Not a list of channels.');
			const known = get(channelRoles).filter((r) => !r.excluded).map((r) => r.suffix);
			return v.map((x) => choiceValue(x, known));
		}
	} as Record<keyof ConditionSegOverride, (v: unknown) => unknown>;
	const override = (key: keyof ConditionSegOverride) => ({
		get: (cond?: string | null) => (cond ? (get(conditionOverrides)[cond]?.[key] ?? null) : null),
		set: (v: unknown, cond?: string | null) => {
			if (!cond || !get(conditions).some((c) => c.name === cond)) throw new ControlValueError('No such condition.');
			const x = (overrideRules[key] ?? ((y: unknown) => y))(v);
			// The Overrides table's own edit: patch this condition, empty means "use the global value".
			conditionOverrides.update((o) => ({ ...o, [cond]: { ...o[cond], [key]: x ?? undefined } }));
		}
	});
	useControls({
		'segmentation.model_type': seg('model_type'),
		'segmentation.diameter': seg('diameter'),
		'segmentation.flow_threshold': seg('flow_threshold'),
		'segmentation.cellprob_threshold': seg('cellprob_threshold'),
		'segmentation.min_size': seg('min_size'),
		'segmentation.use_gpu': seg('use_gpu'),
		'segmentation.run': { activate: () => handleRun() },
		'nellie.channel_suffix': nel('channel_suffix'),
		'nellie.device': nel('device'),
		'nellie.low_memory': nel('low_memory'),
		'nellie.otsu_thresh_intensity': nel('otsu_thresh_intensity'),
		'nellie.pixel_size_xy': nel('pixel_size_xy'),
		'nellie.pixel_size_z': nel('pixel_size_z'),
		'nellie.time_interval': nel('time_interval'),
		'nellie.remove_edges': nel('remove_edges'),
		'nellie.include_levels': {
			get: () => {
				const p = get(nellieSegParams);
				return [...(p.include_organelle ? ['organelle'] : []), ...(p.include_branch ? ['branch'] : [])];
			},
			set: (v) => {
				if (!Array.isArray(v)) throw new ControlValueError('Not a list of levels.');
				const levels = v.map((x) => choiceValue(x, ['organelle', 'branch'] as const));
				nellieSegParams.update((p) => ({ ...p, include_organelle: levels.includes('organelle'), include_branch: levels.includes('branch') }));
			}
		},
		'segmentation.override.diameter': override('diameter'),
		'segmentation.override.flow_threshold': override('flow_threshold'),
		'segmentation.override.min_size': override('min_size'),
		'segmentation.override.model_type': override('model_type'),
		'segmentation.override.pre_smooth_sigma': override('pre_smooth_sigma'),
		'segmentation.override.segmentation_suffixes': override('segmentation_suffixes')
	});
</script>

{#snippet contextBar()}
	<span class="summary cq-mono" data-fold title="The parameters this run uses (edit them in Parameters)">
		{modelLabel} · diameter {$segParams.diameter ?? 'auto'} · flow {$segParams.flow_threshold.toFixed(1)} · prob {$segParams.cellprob_threshold.toFixed(1)} · min {$segParams.min_size} px · GPU {$segParams.use_gpu ? 'on' : 'off'}
	</span>
	<span class="cq-ctx-grow"></span>
	{#if !$segRunning && $segWsStatus !== 'pending'}
		<Button icon={RotateCcw} onclick={handleReset}>Reset</Button>
	{/if}
	{#if $segRunning && !segWaiting}
		<Button icon={Square} onclick={handleCancel}>Cancel</Button>
	{/if}
	<Button
		variant="primary"
		icon={Play}
		keys="Ctrl+R"
		onclick={handleRun}
		disabled={!canRun}
		title={$projectAccess.readOnly ? 'Read-only project' : undefined}
		data-cq-control="segmentation.run">{runLabel}</Button
	>
	<ExplainButton target={{ kind: 'command', id: 'segmentation.run', label: 'Run segmentation' }} />
{/snippet}

{#snippet progress(value: number, label: string)}
	<div class="bar-row">
		<span class="bar" role="progressbar" aria-label={label} aria-valuenow={Math.round(value)} aria-valuemin={0} aria-valuemax={100}>
			<span class="fill" style:width="{value}%"></span>
		</span>
		<span class="cq-mono pct">{Math.round(value)}%</span>
	</div>
{/snippet}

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
					{maskCoverage(maskStatus)}.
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
				<div class="confirm-label font-ui">Segmentation channels</div>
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
					<div class="confirm-label font-ui">Quantify markers</div>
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

<Workspace id="segment">
	<WorkspaceDock id="segment" sides={['left', 'right']} data-testid="segment-dock">
		<DockColumn id="left" size={300} min={240} max={440} collapsible label="Parameters">
			<ParametersPanel bind:alsoQuantify {modelOptions} {markerSuffixes} />
		</DockColumn>
		<DockColumn id="centre" fill label="Preview">
			<DockStack id="centre">
				<Panel
					id="preview"
					title="Preview"
					fill
					meta={$segCompletedImages.length ? `${$segCompletedImages.length} images` : undefined}
					data-testid="segment-preview"
				>
					{#if !$sessionId}
						<PanelState
							state="empty"
							art={{ id: PLATES.segment, motif: 'trace' }}
							empty={{ title: 'No experiment open', body: 'Open an experiment folder in Setup first.', action: { label: 'Go to Setup', run: () => void goto('/experiment') } }}
						>
							{#snippet children()}{/snippet}
						</PanelState>
					{:else if $segCompletedImages.length === 0}
						<PanelState state="empty" empty={{ title: 'No previews yet', body: 'Previews appear here as images finish.' }}>
							{#snippet children()}{/snippet}
						</PanelState>
					{:else}
						<div class="doc" role="tablist" aria-label="Conditions">
							{#each previewConditions as cName (cName)}
								<button
									type="button"
									role="tab"
									class="doc-tab"
									aria-selected={activeCondition === cName}
									onclick={() => {
										activeCondition = cName;
										previewIndex = 0;
									}}>{cName}</button
								>
							{/each}
						</div>
						<div class="tools cq-chrome">
							<span class="seg-group" role="group" aria-label="Background channel">
								{#each previewChannelOptions as ch (ch.suffix)}
									<button type="button" class="seg-btn" aria-pressed={overlayBg === ch.suffix} onclick={() => (overlayBg = ch.suffix)}>{ch.label}</button>
								{/each}
							</span>
							<span class="seg-group" role="group" aria-label="Mask style">
								<button type="button" class="seg-btn" aria-pressed={overlayStyle === 'filled'} onclick={() => (overlayStyle = 'filled')}>Filled</button>
								<button type="button" class="seg-btn" aria-pressed={overlayStyle === 'outline'} onclick={() => (overlayStyle = 'outline')}>Outline</button>
							</span>
							{#if $nuclearSegAvailable}
								<span class="seg-group" role="group" aria-label="Masks shown">
									<button type="button" class="seg-btn" aria-pressed={previewMode === 'cells'} onclick={() => (previewMode = 'cells')}>Cells</button>
									<button
										type="button"
										class="seg-btn"
										aria-pressed={previewMode === 'nuclei'}
										title="Nuclei found by Cellpose-SAM on the nuclear channel"
										onclick={() => (previewMode = 'nuclei')}>Nuclei</button
									>
								</span>
							{/if}
						</div>
						<div class="frame">
							{#if previewSrc}
								{#key previewSrc}
									<img src={previewSrc} alt="{currentPreview?.condition}/{currentPreview?.baseName}" />
								{/key}
							{/if}
						</div>
						<div class="nav cq-chrome">
							<IconButton label="Previous image" icon={ChevronLeft} disabled={previewIndex === 0} onclick={prevPreview} />
							<span class="where">{currentPreview?.condition} / {currentPreview?.baseName}</span>
							<span class="cq-mono count">{previewIndex + 1}/{filteredImages.length}</span>
							<IconButton label="Next image" icon={ChevronRight} disabled={previewIndex >= filteredImages.length - 1} onclick={nextPreview} />
							<span class="cq-ctx-grow"></span>
							<IconButton
								label="Open the result folder"
								icon={FolderOpen}
								disabled={!currentPreview}
								onclick={() => {
									if (currentPreview && $sessionId) openResultFolder($sessionId, currentPreview.condition, currentPreview.baseName);
								}}
							/>
						</div>
					{/if}
				</Panel>
				{#if activeConditionNames.length > 1}
					<OverridesTable conditions={activeConditionNames} {customModels} {modelLabel} />
				{/if}
			</DockStack>
		</DockColumn>
		<DockColumn id="right" size={300} min={240} max={460} collapsible label="Status">
			<Panel id="status" title="Status" fill data-testid="segment-status">
				<div class="cq-scroll">
					{#if maskStatus && !$segRunning && !quantRunning}
						{#if maskStatus.total_masks > 0}
							<Banner tone="info">
								{maskCoverage(maskStatus)}
							</Banner>
						{/if}
						{#if maskStatus.has_results}
							<Banner tone="info">
								Results found ({maskStatus.results_n_cells} cells)
								{#snippet action()}<Button variant="ghost" onclick={() => goto('/results')}>View results</Button>{/snippet}
							</Banner>
						{/if}
					{/if}
					{#if hasMasks}
						<div class="cq-actions">
							<Button icon={Calculator} onclick={startQuantification} disabled={!$sessionId || $projectAccess.readOnly} title={$projectAccess.readOnly ? 'Read-only project' : undefined}>
								Quantify existing masks
							</Button>
							{#if $nellieRunning}
								<!-- While it waits for the GPU, the waiting state has the one Cancel. -->
								{#if !nellieWaiting}
									<Button variant="danger" icon={Square} onclick={doNellieCancel}>Cancel Nellie</Button>
								{/if}
							{:else}
								<Button icon={Activity} onclick={startNellie} disabled={!$sessionId || $projectAccess.readOnly} title={$projectAccess.readOnly ? 'Read-only project' : undefined}>
									Nellie from masks
								</Button>
							{/if}
						</div>
					{/if}

					{#if $segTaskId}
						<div class="cq-section">Segmentation</div>
						<div class="job">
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
							{#if $segWsStatus === 'error' && segErrorCode === 'gpu' && $segParams.use_gpu}
								<div class="gpu-fallback" data-testid="gpu-fallback">
									<Button variant="primary" onclick={runOnCpu}>Run on the CPU</Button>
								</div>
							{/if}
						</div>
					{/if}

					{#if showQuant}
						<div class="cq-section"><Calculator size={12} aria-hidden="true" />Quantification</div>
						<div class="job">
							{#if quantWaiting}
								<GpuWait taskId={$quantTaskId} message={quantMessage} oncancelled={handleCancelledQuantWaiting} />
							{:else if quantRunning}
								{@render progress(quantProgress, 'Quantification progress')}
								<p class="msg">{quantMessage}</p>
							{:else if quantStatus === 'complete'}
								<p class="msg done">
									Quantification complete{#if quantResult}: {quantResult.total_cells} cells, {quantResult.qc_rejected} removed by QC, {quantResult.outliers_flagged} flagged as outliers{/if}
								</p>
							{:else if quantStatus === 'error'}
								<p class="msg quant-error">{quantMessage}</p>
							{/if}
						</div>
					{/if}

					{#if showNellie}
						<div class="cq-section"><Activity size={12} aria-hidden="true" />Organelle analysis (Nellie)</div>
						<div class="job">
							{#if nellieWaiting}
								<GpuWait taskId={$nellieTaskId} message={$nellieMessage} oncancelled={handleCancelledNellieWaiting} />
							{:else if $nellieRunning}
								{@render progress($nellieProgress, 'Nellie progress')}
								<p class="msg">{$nellieMessage}</p>
							{:else if $nellieStatus === 'complete'}
								<p class="msg done">
									Organelle analysis complete{#if $nellieResult}: {$nellieResult.total_cells} cells in {$nellieResult.conditions} conditions{/if}
								</p>
							{:else if $nellieStatus === 'error'}
								<p class="msg quant-error">{$nellieMessage}</p>
							{/if}
						</div>
					{/if}

					{#if idle}
						<p class="cq-note">Set the parameters, then press {runLabel}. Cellpose segments every active condition.</p>
					{/if}

					{#if $segTaskId || $segLogs.length > 0}
						<details class="log" open={!$segTaskId}>
							<summary class="cq-section">Terminal output<span class="meta">{countOf($segLogs.length, 'line')}</span></summary>
							<pre class="cq-mono" bind:this={logPre}>{$segLogs.length > 0 ? $segLogs.join('\n') : 'Waiting for output…'}</pre>
						</details>
					{/if}
				</div>
			</Panel>
		</DockColumn>
	</WorkspaceDock>
</Workspace>

<style>
	.summary {
		color: var(--cq-muted);
		min-width: 0;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	/* The confirmation body (portalled into the dialog). */
	.confirm-summary {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s4);
	}
	.confirm-notice {
		color: var(--cq-warn);
	}
	.confirm-label {
		margin-bottom: 3px;
		color: var(--cq-faint-aa);
	}
	.confirm-tags {
		display: flex;
		flex-wrap: wrap;
		gap: 4px;
	}
	.confirm-tag {
		padding: 1px 6px;
		border-radius: var(--cq-r-xs);
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
	.confirm-detail {
		color: var(--cq-muted);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
	}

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
	.seg-btn:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.tools {
		display: flex;
		align-items: center;
		gap: var(--cq-s5);
		height: 28px;
		padding: 0 var(--cq-s4);
		background: var(--cq-bg);
		border-bottom: 1px solid var(--cq-line-2);
		flex: none;
		overflow: hidden;
	}
	.seg-group {
		display: inline-flex;
		padding: 1px;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p0);
	}
	.seg-btn {
		height: 19px;
		padding: 0 8px;
		border: 0;
		border-radius: var(--cq-r-xs);
		background: transparent;
		color: var(--cq-muted);
		font: inherit;
		white-space: nowrap;
		cursor: default;
	}
	.seg-btn[aria-pressed='true'] {
		background: var(--cq-p3);
		color: var(--cq-ink);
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
	}
	.nav {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		height: 28px;
		padding: 0 var(--cq-s3);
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
	.count {
		color: var(--cq-faint-aa);
	}
	.job {
		padding: var(--cq-s3) var(--cq-s4);
	}
	.gpu-fallback {
		margin-top: var(--cq-s3);
	}
	.msg {
		margin: var(--cq-s2) 0 0;
		color: var(--cq-muted);
		line-height: 1.4;
		overflow-wrap: anywhere;
	}
	.msg.done {
		color: var(--cq-ok);
	}
	.quant-error {
		color: var(--cq-bad);
	}
	.bar-row {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
	}
	.bar {
		flex: 1;
		height: 4px;
		border-radius: var(--cq-r);
		background: var(--cq-p3);
		overflow: hidden;
	}
	.fill {
		display: block;
		height: 100%;
		background: var(--cq-accent);
	}
	.pct {
		color: var(--cq-muted);
	}
	.log summary {
		list-style: none;
		cursor: default;
	}
	.log pre {
		margin: 0;
		max-height: 260px;
		overflow: auto;
		padding: var(--cq-s3) var(--cq-s4);
		background: var(--cq-p0);
		color: var(--cq-muted);
		white-space: pre-wrap;
		user-select: text;
	}
</style>
