<script lang="ts">
	import { onDestroy, onMount, untrack } from 'svelte';
	import { Play, Pause, ChevronLeft, ChevronRight, Film, FlaskConical, X } from 'lucide-svelte';
	import { goto } from '$app/navigation';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import { useControls } from '$lib/shell/controls';
	import { choiceValue, numberValue, requiredNumber } from '$lib/shell/control-values';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import NumberField from '$lib/ui/NumberField.svelte';
	import Select from '$lib/ui/Select.svelte';
	import Slider from '$lib/ui/Slider.svelte';
	import Button from '$lib/ui/Button.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import VirtualTable, { type Column } from '$lib/ui/VirtualTable.svelte';
	import { arraySource, type Row } from '$lib/ui/sources';
	import CtxItem from '$lib/components/workspace/CtxItem.svelte';
	import ParamRow from '$lib/components/workspace/ParamRow.svelte';
	import JobProgress from '$lib/components/workspace/JobProgress.svelte';
	import { ProgressSocket } from '$lib/api/websocket';
	import { isDesktop, launchHeaders } from '$lib/api/base';
	import { editorHref } from '$lib/editor/kinds';
	import StaleBanner from '$lib/components/editor/StaleBanner.svelte';
	import {
		runVideo, getVideoSummary, parseDoses, getSegmentationStatus,
		getVideoTraceMatrix, getVideoInfo, videoOverlayUrl, videoFrameUrl, getActivityRange,
		getVideoPerVideo, getVideoPerCondition,
		type VideoTraceMatrix, type VideoHeat, type PerVideoRow, type PerConditionRow
	} from '$lib/api/client';
	import ResponseStatsTable from '$lib/components/video/ResponseStatsTable.svelte';
	import MeanTraceChart from '$lib/components/video/MeanTraceChart.svelte';
	import { figureAxis, figureColors, figureLayout, SCREEN_METRICS, yTitleAnnotation } from '$lib/components/charts/figure/theme';
	import VideoExportButtons from '$lib/components/video/VideoExportButtons.svelte';
	import { sessionId } from '$lib/stores/session';
	import { conditions, projectAccess } from '$lib/stores/experiment';
	import GpuWait from '$lib/components/progress/GpuWait.svelte';
	import { isWaitingForGpu } from '$lib/stage';
	import { videoTaskId, videoMode, videoSummary, frameIntervalS, doseTable, videoFocus } from '$lib/stores/video';

	// ── Parameters ─────────────────────────────────────────────
	let projection = $state<'max' | 'percentile' | 'std' | 'mean'>('max');
	let projectionPercentile = $state(99);
	let diameter = $state(30);
	let baselineMode = $state<'fraction' | 'stim_frame' | 'auto'>('fraction');
	let baselineFraction = $state(0.1);
	let stimFrame = $state<number | null>(null);
	let intervalS = $state<number | null>($frameIntervalS);
	let thresholdSigma = $state(3.0);

	const projectionHelp: Record<string, string> = {
		max: 'Brightest value of each pixel over all frames. Finds any cell that ever lit up.',
		percentile: 'Like max, but ignores single-frame hot pixels and cosmic rays.',
		std: 'Pixels that changed over time. Drops cells that never respond, which biases a dose series.',
		mean: 'Time average. Lowest noise, but dims cells that respond only briefly.'
	};

	// ── Run state ──────────────────────────────────────────────
	let running = $state(false);
	let wsProgress = $state(0);
	let wsMessage = $state('');
	let wsStage = $state('');
	let waiting = $derived(running && isWaitingForGpu({ stage: wsStage, message: wsMessage }));
	let wsStatus = $state('');
	let errorText = $state('');
	let socket: ProgressSocket | null = null;
	let pollTimer: ReturnType<typeof setInterval> | null = null;
	// Changes after every run so the browser refetches overlays and frames.
	let runStamp = $state(String(Date.now()));

	// ── Viewer state ───────────────────────────────────────────
	type VideoRef = { condition: string; baseName: string };
	let videos = $derived<VideoRef[]>(
		$conditions.flatMap((c) => c.image_sets.map((s) => ({ condition: c.name, baseName: s.base_name })))
	);
	let conditionNames = $derived([...new Set(videos.map((v) => v.condition))]);
	let activeCondition = $state('');
	let filtered = $derived(videos.filter((v) => v.condition === activeCondition));
	let videoIndex = $state(0);
	let current = $derived<VideoRef | null>(filtered[videoIndex] ?? null);

	// The video is the main view; the projection with its ROIs is secondary.
	let viewMode = $state<'rois' | 'frames'>('frames');
	let overlayStyle = $state<'outline' | 'filled'>('outline');
	let showRoisOnFrames = $state(true);
	// Pseudocolour on the video: each cell (or pixel) tinted by dF/F0.
	let heat = $state<VideoHeat>('none');
	let heatRange = $state<{ lo: number; hi: number } | null>(null);

	let nFrames = $state(0);
	let hasRois = $state(false);
	let nCells = $state(0);
	let frame = $state(0);
	let playing = $state(false);

	// Playback speed. 1x is real time when the frame interval is known,
	// otherwise 10 frames per second.
	const SPEEDS = [0.25, 0.5, 1, 2, 4];
	let speed = $state(1);
	let baseFps = $derived(intervalS && intervalS > 0 ? Math.min(30, 1 / intervalS) : 10);
	let fps = $derived(Math.min(60, baseFps * speed));

	// Every frame is fetched once into memory so playback never waits on the
	// server. Keyed by frame index; a new video or overlay setting refills it.
	let frameCache = $state<Record<number, string>>({});
	let buffered = $state(0);
	let frameError = $state('');
	let loadToken = 0;

	let matrix = $state<VideoTraceMatrix | null>(null);
	let chartEl: HTMLDivElement | undefined = $state();
	let plotly: any = null;

	// Open on the recording the user clicked on the Results page, if any.
	$effect(() => {
		const f = $videoFocus;
		if (!f || !videos.length) return;
		const inCond = videos.filter((v) => v.condition === f.condition);
		const idx = inCond.findIndex((v) => v.baseName === f.baseName);
		if (idx >= 0) {
			activeCondition = f.condition;
			videoIndex = idx;
			viewMode = 'frames';
			heat = 'cell';
		}
		videoFocus.set(null);
	});

	$effect(() => {
		if (!activeCondition && conditionNames.length) activeCondition = conditionNames[0];
	});
	$effect(() => {
		if (videoIndex >= filtered.length && filtered.length > 0) videoIndex = filtered.length - 1;
	});

	let imgSrc = $derived.by(() => {
		if (!current || !$sessionId) return null;
		if (viewMode === 'rois') {
			return hasRois
				? videoOverlayUrl($sessionId, current.condition, current.baseName, overlayStyle, runStamp)
				: null;
		}
		return frameCache[frame] ?? frameUrl(frame);
	});

	function frameUrl(f: number): string {
		if (!current || !$sessionId) return '';
		return videoFrameUrl(
			$sessionId, current.condition, current.baseName, f,
			showRoisOnFrames && hasRois, runStamp, effectiveHeat
		);
	}

	// A heat mode needs ROIs (and, per cell, traces); fall back to plain.
	let effectiveHeat = $derived<VideoHeat>(
		!hasRois ? 'none' : heat === 'cell' && !matrix ? 'none' : heat
	);

	function clearFrameCache() {
		for (const u of Object.values(frameCache)) URL.revokeObjectURL(u);
		frameCache = {};
		buffered = 0;
	}

	// Refill the frame cache whenever what a frame looks like changes.
	$effect(() => {
		const v = current;
		const sid = $sessionId;
		const n = nFrames;
		void showRoisOnFrames; void hasRois; void effectiveHeat; void runStamp;
		if (!v || !sid || n < 1 || viewMode !== 'frames') return;
		// untrack: preloading reads `frame` and writes `frameCache`; tracked,
		// either would re-run this effect and restart the load endlessly.
		untrack(() => preloadFrames(n));
	});

	let cacheKey = '';

	async function preloadFrames(n: number) {
		const key = `${current?.condition}|${current?.baseName}|${showRoisOnFrames && hasRois}|${effectiveHeat}|${runStamp}|${n}`;
		if (key === cacheKey && !frameError && buffered > 0) return;
		cacheKey = key;
		const token = ++loadToken;
		clearFrameCache();
		frameError = '';
		// Start from the frame on screen so it and its neighbours come first.
		const start = frame;
		const order = Array.from({ length: n }, (_, i) => (start + i) % n);
		const urls = order.map((f) => [f, frameUrl(f)] as const);
		let next = 0;
		async function worker() {
			while (next < urls.length) {
				const [f, url] = urls[next++];
				try {
					const res = await fetch(url, { headers: launchHeaders() });
					if (!res.ok) throw new Error(await res.text());
					const blobUrl = URL.createObjectURL(await res.blob());
					if (token !== loadToken) { URL.revokeObjectURL(blobUrl); return; }
					frameCache[f] = blobUrl;
					buffered += 1;
				} catch (e: any) {
					if (token === loadToken) frameError = `Frame ${f} failed to load: ${e?.message ?? e}`;
					return;
				}
			}
		}
		await Promise.all([worker(), worker(), worker(), worker()]);
	}

	// The colour bar's numbers: one fixed scale for the whole recording.
	$effect(() => {
		const v = current;
		const sid = $sessionId;
		const h = effectiveHeat;
		heatRange = null;
		if (!v || !sid || h === 'none') return;
		getActivityRange(sid, v.condition, v.baseName, h)
			.then((r) => { if (effectiveHeat === h) heatRange = { lo: r.lo, hi: r.hi }; })
			.catch(() => { heatRange = null; });
	});

	// Advance at the chosen speed, but never past a frame that has not
	// arrived yet: playback holds instead of stuttering through blanks.
	$effect(() => {
		if (!playing || viewMode !== 'frames' || nFrames < 2) return;
		const id = setInterval(() => {
			const nxt = frame + 1 >= nFrames ? 0 : frame + 1;
			if (frameCache[nxt]) frame = nxt;
		}, 1000 / fps);
		return () => clearInterval(id);
	});

	// Load frame count, ROI status and traces whenever the video changes.
	$effect(() => {
		const v = current;
		const sid = $sessionId;
		void runStamp;
		if (!v || !sid) return;
		playing = false;
		loadVideo(sid, v);
	});

	async function loadVideo(sid: string, v: VideoRef) {
		let hasTraces = false;
		try {
			const info = await getVideoInfo(sid, v.condition, v.baseName);
			nFrames = info.n_frames;
			hasRois = info.has_rois;
			nCells = info.n_cells;
			hasTraces = info.has_traces ?? true;
			if (frame >= nFrames) frame = 0;
			if (!hasRois && viewMode === 'rois') viewMode = 'frames';
		} catch {
			nFrames = 0;
			hasRois = false;
			nCells = 0;
		}
		// Traces exist only after a video run: never ask for ones the engine said are not there.
		if (!hasTraces) {
			matrix = null;
			return;
		}
		try {
			matrix = await getVideoTraceMatrix(sid, v.condition, v.baseName);
		} catch {
			matrix = null;
		}
	}

	// ── Playback ───────────────────────────────────────────────
	function togglePlay() {
		if (viewMode !== 'frames') viewMode = 'frames';
		playing = !playing;
	}

	function step(delta: number) {
		playing = false;
		if (nFrames > 0) frame = (frame + delta + nFrames) % nFrames;
	}

	function onKey(e: KeyboardEvent) {
		const t = e.target as HTMLElement | null;
		if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA')) return;
		// Tables, lists, tabs, menus and dialogs use the arrows (and space) themselves.
		if (e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey) return;
		if (t?.closest?.('[role=grid],[role=listbox],[role=tablist],[role=menu],[role=dialog],[role=alertdialog],[role=separator]')) return;
		if (e.key === ' ' && t?.closest?.('button,a')) return;
		if (viewMode !== 'frames' || nFrames < 2) return;
		if (e.key === ' ') { e.preventDefault(); togglePlay(); }
		else if (e.key === 'ArrowRight') { e.preventDefault(); step(1); }
		else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); }
	}

	// ── Colour map (same as the backend overlay) ───────────────
	// Turbo, started at 0.1: its bottom end is near-black and would make
	// "no change" look like "no cell". Must match timelapse_view.TURBO_START.
	const TURBO_START = 0.1;
	function turbo(x: number): [number, number, number] {
		x = Math.min(1, Math.max(0, x));
		const r = 0.13572138 + x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
		const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
		const b = 0.1066733 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
		const c = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * 255);
		return [c(r), c(g), c(b)];
	}
	const turboScale: [number, string][] = Array.from({ length: 11 }, (_, i) => {
		const [r, g, b] = turbo(TURBO_START + (1 - TURBO_START) * (i / 10));
		return [i / 10, `rgb(${r},${g},${b})`];
	});
	const turboGradient = `linear-gradient(to right, ${turboScale.map(([p, c]) => `${c} ${p * 100}%`).join(', ')})`;

	function prevVideo() {
		if (videoIndex > 0) videoIndex -= 1;
	}
	function nextVideo() {
		if (videoIndex < filtered.length - 1) videoIndex += 1;
	}

	// ── Trace chart ────────────────────────────────────────────
	function hasTime(m: VideoTraceMatrix) {
		return !!m.time_s && m.time_s.every((t) => t !== null);
	}

	function xValues(m: VideoTraceMatrix): number[] {
		return hasTime(m) ? (m.time_s as number[]) : m.frames;
	}

	function frameMarker(m: VideoTraceMatrix) {
		const xs = xValues(m);
		const x = xs[Math.min(frame, xs.length - 1)] ?? 0;
		return [{
			type: 'line', x0: x, x1: x, yref: 'paper', y0: 0, y1: 1,
			line: { color: figureColors('dark').ink, width: 1, dash: 'dot' }
		}];
	}

	// Which way to look at the cells-by-time matrix.
	let chartView = $state<'lines' | 'heatmap' | 'surface'>('lines');
	// Row order for heatmap and surface. Sorting by peak time is what shows
	// whether a response travels through the population or hits all at once.
	let heatSort = $state<'peak_time' | 'peak' | 'cell'>('peak_time');
	// A cell picked from the table, drawn on top of the others.
	let selectedCell = $state<number | null>(null);

	function finite(v: number | null): v is number {
		return v !== null && Number.isFinite(v);
	}

	function cellOrder(m: VideoTraceMatrix) {
		const stats = m.cells.map((c) => {
			let peak = -Infinity;
			let at = Infinity;
			c.dff.forEach((v, i) => {
				if (finite(v) && v > peak) { peak = v; at = i; }
			});
			return { c, peak, at };
		});
		if (heatSort === 'peak_time') stats.sort((a, b) => a.at - b.at || b.peak - a.peak);
		else if (heatSort === 'peak') stats.sort((a, b) => b.peak - a.peak);
		else stats.sort((a, b) => a.c.cell_id - b.c.cell_id);
		return stats.map((s) => s.c);
	}

	// Colour range clipped to the 2nd-98th percentile: a handful of very bright
	// cells would otherwise compress everyone else into one colour.
	function colourLimits(m: VideoTraceMatrix): [number, number] {
		const all = m.cells.flatMap((c) => c.dff.filter(finite)).sort((a, b) => a - b);
		if (!all.length) return [0, 1];
		const q = (p: number) => all[Math.min(all.length - 1, Math.max(0, Math.round(p * (all.length - 1))))];
		const lo = Math.min(0, q(0.02));
		const hi = Math.max(q(0.98), lo + 1e-6);
		return [lo, hi];
	}

	async function drawChart() {
		if (!chartEl || !matrix) return;
		if (!plotly) plotly = await import('plotly.js-dist-min');
		const m = matrix;
		const xs = xValues(m);
		// The shared figure theme: Prism axes, ink text, the categorical slots for mean and highlight.
		const c = figureColors('dark');
		const fm = { ...SCREEN_METRICS, tick: 11, title: 11.5, label: 11.5, margin: { l: 52, r: 12, t: 26, b: 40 } };
		const accent = c.series[0];
		const xTitle = hasTime(m) ? 'Time (s)' : 'Frame';
		const base = { ...figureLayout(c, fm, true), dragmode: 'zoom' };
		const axis = (extra: Record<string, unknown> = {}) => ({ ...figureAxis(c, fm), fixedrange: false, ...extra });
		const xTitleObj = { text: xTitle, font: { family: fm.font, size: fm.title, color: c.ink }, standoff: 6 };
		const config = { displaylogo: false, responsive: true };
		const el = chartEl as any;

		if (chartView === 'lines') {
			// All cells in ONE trace separated by nulls: hundreds of separate
			// traces make Plotly sluggish, one trace with gaps draws instantly.
			const cx: (number | null)[] = [];
			const cy: (number | null)[] = [];
			for (const c of m.cells) {
				cx.push(...xs, null);
				cy.push(...c.dff, null);
			}
			const traces: any[] = [
				{
					x: cx, y: cy, type: 'scattergl', mode: 'lines', name: `cells (${m.cells.length})`,
					line: { color: c.muted, width: 0.6 }, opacity: 0.35, hoverinfo: 'skip', connectgaps: false
				},
				{
					x: xs, y: m.mean, type: 'scatter', mode: 'lines', name: 'mean',
					line: { color: accent, width: 2.5 }
				}
			];
			const sel = m.cells.find((c) => c.cell_id === selectedCell);
			if (sel) {
				traces.push({
					x: xs, y: sel.dff, type: 'scatter', mode: 'lines', name: `cell ${sel.cell_id}`,
					line: { color: c.series[1], width: 2 }
				});
			}
			await plotly.react(chartEl, traces, {
				...base,
				showlegend: true,
				xaxis: axis({ title: xTitleObj }),
				yaxis: axis({ zeroline: true, zerolinecolor: c.grid, zerolinewidth: 1 }),
				shapes: frameMarker(m),
				annotations: [yTitleAnnotation('ΔF/F₀', c, fm)],
				legend: { orientation: 'h', y: 1, yanchor: 'bottom', x: 1, xanchor: 'right', font: { family: fm.font, size: fm.label, color: c.ink }, bgcolor: 'rgba(0,0,0,0)' },
				hovermode: 'x'
			}, config);
		} else {
			const ordered = cellOrder(m);
			const z = ordered.map((c) => c.dff);
			const rows = ordered.map((_, i) => i + 1);
			const [zmin, zmax] = colourLimits(m);
			const hover = ordered.map((c) => xs.map(() => `cell ${c.cell_id}`));
			const sortLabel = heatSort === 'peak_time' ? 'cells, by time of peak'
				: heatSort === 'peak' ? 'cells, by peak ΔF/F₀' : 'cells, by ID';

			if (chartView === 'heatmap') {
				await plotly.react(chartEl, [{
					x: xs, y: rows, z, type: 'heatmap', colorscale: turboScale, zmin, zmax,
					text: hover, hovertemplate: '%{text}<br>' + xTitle + ' %{x}<br>ΔF/F₀ %{z:.3f}<extra></extra>',
					colorbar: { title: { text: 'ΔF/F₀', side: 'right', font: { family: fm.font, size: fm.small, color: c.ink } }, thickness: 10, outlinewidth: 0, tickfont: { family: fm.font, size: fm.tick, color: c.ink } }
				}], {
					...base,
					xaxis: axis({ title: xTitleObj }),
					yaxis: axis({ autorange: 'reversed', showticklabels: false, ticks: '' }),
					annotations: [yTitleAnnotation(sortLabel, c, fm)],
					shapes: frameMarker(m)
				}, config);
			} else {
				await plotly.react(chartEl, [{
					x: xs, y: rows, z, type: 'surface', colorscale: turboScale, cmin: zmin, cmax: zmax,
					text: hover, hovertemplate: '%{text}<br>' + xTitle + ' %{x}<br>ΔF/F₀ %{z:.3f}<extra></extra>',
					contours: { z: { show: true, usecolormap: true, project: { z: true } } },
					colorbar: { title: { text: 'ΔF/F₀', side: 'right', font: { family: fm.font, size: fm.small, color: c.ink } }, thickness: 10, outlinewidth: 0, tickfont: { family: fm.font, size: fm.tick, color: c.ink } }
				}], {
					...base,
					margin: { t: 0, r: 0, b: 0, l: 0 },
					scene: {
						xaxis: { title: xTitle, color: c.ink, gridcolor: c.grid },
						yaxis: { title: sortLabel, color: c.ink, gridcolor: c.grid, showticklabels: false },
						zaxis: { title: 'ΔF/F₀', color: c.ink, gridcolor: c.grid },
						camera: { eye: { x: 1.6, y: -1.6, z: 0.9 } },
						aspectratio: { x: 1.6, y: 1, z: 0.6 }
					}
				}, config);
			}
		}

		// Clicking the chart jumps the viewer to that frame (2-D views only:
		// in 3D a click is a rotation).
		el.removeAllListeners?.('plotly_click');
		if (chartView !== 'surface') {
			el.on?.('plotly_click', (ev: any) => {
				const x = ev?.points?.[0]?.x;
				if (x === undefined || x === null) return;
				const idx = xs.findIndex((v) => v >= x);
				frame = Math.max(0, idx === -1 ? xs.length - 1 : idx);
				playing = false;
				viewMode = 'frames';
			});
		}
	}

	$effect(() => {
		void matrix;
		void chartEl;
		void chartView;
		void heatSort;
		void selectedCell;
		drawChart();
	});

	$effect(() => {
		const f = frame;
		if (plotly && chartEl && matrix && chartView !== 'surface') {
			void f;
			plotly.relayout(chartEl, { shapes: frameMarker(matrix) });
		}
	});

	// ── Running ────────────────────────────────────────────────
	function connectWebSocket() {
		if (!$sessionId) return;
		socket = new ProgressSocket($sessionId);
		socket.onMessage(handleWSMessage);
		socket.connect();
	}

	function disconnectWebSocket() {
		socket?.disconnect();
		socket = null;
	}

	function stopPoll() {
		if (pollTimer) clearInterval(pollTimer);
		pollTimer = null;
	}

	function finish(status: string, message = '') {
		running = false;
		wsStage = '';
		wsStatus = status;
		stopPoll();
		disconnectWebSocket();
		if (status === 'complete') {
			wsProgress = 100;
			wsMessage = 'Video analysis complete';
			errorText = '';
			runStamp = String(Date.now());
			// Show the result as a video, cells coloured by response, playing.
			viewMode = 'frames';
			heat = $videoMode === 'static_roi' ? 'cell' : 'none';
			frame = 0;
			playing = true;
			loadSummary();
		} else if (status === 'cancelled') {
			// The person cancelled it: idle again, not a failure.
			errorText = '';
			wsProgress = 0;
			wsMessage = '';
		} else {
			errorText = message || 'Video analysis failed';
		}
	}

	// Cancelled while waiting for the GPU: back to idle, nothing to report.
	function handleCancelledWaiting() {
		finish('cancelled');
		wsStatus = '';
	}

	// The websocket owns live progress, but a task that fails before the
	// socket subscribes would leave this page stuck at 0% forever. Poll for
	// terminal states as a backstop, exactly as the segmentation page does.
	function startPoll(taskId: string) {
		stopPoll();
		pollTimer = setInterval(async () => {
			try {
				const st = await getSegmentationStatus(taskId);
				if (st.status === 'complete') finish('complete');
				else if (st.status === 'error' || st.status === 'cancelled')
					finish(st.status, st.error || st.message);
			} catch {
				finish('error', 'Task is no longer known to the server');
			}
		}, 3000);
	}

	function handleWSMessage(msg: any) {
		if (msg.task_id && msg.task_id !== $videoTaskId) return;
		if (msg.type === 'progress') {
			wsProgress = msg.progress ?? 0;
			wsMessage = msg.message ?? '';
			wsStage = msg.stage ?? '';
			wsStatus = msg.status ?? '';
		} else if (msg.type === 'task_complete') {
			finish(msg.status ?? 'complete', msg.error ?? msg.message);
		}
	}

	async function loadSummary() {
		if (!$sessionId) return;
		try {
			const data = await getVideoSummary($sessionId);
			videoSummary.set(data.rows ?? []);
			if (!data.rows?.length) {
				// No video run yet: the summaries do not exist either.
				perVideo = [];
				perCondition = [];
				return;
			}
			const [v, c] = await Promise.all([getVideoPerVideo($sessionId), getVideoPerCondition($sessionId)]);
			perVideo = v.videos;
			perCondition = c.conditions;
		} catch {
			// No results yet for this session.
		}
	}

	async function loadDoses() {
		if (!$sessionId) return;
		try {
			const data = await parseDoses($sessionId);
			doseTable.set(data.doses ?? []);
		} catch (e) {
			console.error('Failed to parse doses', e);
		}
	}

	async function start() {
		if (!$sessionId) return;
		running = true;
		wsProgress = 0;
		wsStatus = '';
		wsStage = '';
		wsMessage = 'Submitting…';
		errorText = '';
		connectWebSocket();
		try {
			const res = await runVideo($sessionId, {
				mode: $videoMode,
				projection,
				projection_percentile: projectionPercentile,
				diameter,
				baseline_mode: baselineMode,
				baseline_fraction: baselineFraction,
				stim_frame: stimFrame,
				interval_s: intervalS,
				event_threshold_sigma: thresholdSigma
			});
			videoTaskId.set(res.task_id);
			frameIntervalS.set(intervalS);
			startPoll(res.task_id);
		} catch (e: any) {
			finish('error', e?.message ?? String(e));
		}
	}

	onMount(loadSummary);
	onDestroy(() => {
		playing = false;
		loadToken += 1;
		clearFrameCache();
		stopPoll();
		disconnectWebSocket();
		if (plotly && chartEl) plotly.purge(chartEl);
	});

	// ── Per-cell table for the video on screen ─────────────────
	let currentSummary = $derived(
		current
			? $videoSummary.filter((r) => r.Condition === current!.condition && r.ImageSet === current!.baseName)
			: []
	);
	let summarySort = $state<'peak' | 'cell'>('peak');
	let sortedSummary = $derived(
		[...currentSummary].sort((a, b) =>
			summarySort === 'peak'
				? (b.peak_dF_F0 ?? -Infinity) - (a.peak_dF_F0 ?? -Infinity)
				: a.CellID - b.CellID
		)
	);
	// Stimulus-locked responders; results from before that existed fall back to "has events".
	let responders = $derived(currentSummary.filter((r) =>
		r.is_responder !== undefined ? !!r.is_responder : (r.n_events ?? 0) > 0).length);
	let perVideo = $state<PerVideoRow[]>([]);
	let perCondition = $state<PerConditionRow[]>([]);
	let responseRows = $derived.by(() => {
		if (!current) return [];
		const out: { label: string; sub?: string; stats: any }[] = [];
		const v = perVideo.find((r) => r.condition === current!.condition && r.image_set === current!.baseName);
		if (v) out.push({ label: 'This recording', sub: v.image_set, stats: v });
		const c = perCondition.find((r) => r.condition === current!.condition);
		if (c && c.n_videos > 1) out.push({ label: `All ${c.condition}`, sub: `${c.n_videos} recordings`, stats: c });
		return out;
	});
	let tUnit = $derived(currentSummary.some((r) => r.latency_s !== null && r.latency_s !== undefined) ? 's' : 'frames');
	const num = (v: any, d: number) => (v === null || v === undefined || Number.isNaN(v) ? '–' : Number(v).toFixed(d));
	let timeLabel = $derived(intervalS ? `${(frame * intervalS).toFixed(2)} s` : '');

	// ── Studio Panels ─────────────────────────────────────────────
	const canRun = $derived(!running && !!$sessionId && !$projectAccess.readOnly);

	onMount(() =>
		registerCommands([
			{ id: 'run.main', title: 'Run video analysis', group: 'Analyze', run: start, enabled: () => canRun }
			// video.edit-rois ("Edit ROIs", the ROI editor deep link with kind=video) is registered by
			// the desktop/editor branch together with its button: see the marked slot in the context bar.
		])
	);

	const projectionOptions = [
		{ value: 'max', label: 'Max projection' },
		{ value: 'percentile', label: 'Percentile projection' },
		{ value: 'std', label: 'Std-dev projection' },
		{ value: 'mean', label: 'Mean projection' }
	];
	const baselineOptions = [
		{ value: 'fraction', label: 'First fraction of frames' },
		{ value: 'stim_frame', label: 'Frames before stimulus' },
		{ value: 'auto', label: 'Auto-detect onset' }
	];
	const modeOptions = [
		{ value: 'static_roi', label: 'Per-cell (segment once, fixed ROIs)' },
		{ value: 'whole_field', label: 'Whole field (no segmentation)' }
	];

	// The assistant's handles: this page's own state with each control's own rules.
	const values = <T,>(o: { value: string }[]) => o.map((x) => x.value as T);
	useControls({
		'video.mode': {
			get: () => $videoMode,
			set: (x) => videoMode.set(choiceValue(x, values<typeof $videoMode>(modeOptions)))
		},
		'video.projection': {
			get: () => projection,
			set: (x) => (projection = choiceValue(x, values<typeof projection>(projectionOptions)))
		},
		'video.projection_percentile': {
			get: () => projectionPercentile,
			set: (x) => (projectionPercentile = requiredNumber(x, { min: 90, max: 99.9 }))
		},
		'video.diameter': { get: () => diameter, set: (x) => (diameter = requiredNumber(x, { min: 5, max: 300 })) },
		'video.baseline_mode': {
			get: () => baselineMode,
			set: (x) => (baselineMode = choiceValue(x, values<typeof baselineMode>(baselineOptions)))
		},
		'video.baseline_fraction': {
			get: () => baselineFraction,
			set: (x) => (baselineFraction = requiredNumber(x, { min: 0.02, max: 0.5 }))
		},
		'video.stim_frame': { get: () => stimFrame, set: (x) => (stimFrame = numberValue(x, { min: 1, integer: true, allowEmpty: true })) },
		'video.interval_s': { get: () => intervalS, set: (x) => (intervalS = numberValue(x, { min: 0, allowEmpty: true })) },
		'video.event_threshold_sigma': {
			get: () => thresholdSigma,
			set: (x) => (thresholdSigma = requiredNumber(x, { min: 1, max: 8 }))
		}
	});

	const cellColumns = $derived<Column[]>([
		{ id: 'CellID', label: 'Cell', width: 52, align: 'right', mono: true },
		{ id: 'is_responder', label: 'Responds', width: 70, format: (v) => (v ? 'Yes' : v === false ? '–' : '') },
		{ id: 'latency', label: `Response time (${tUnit})`, width: 120, align: 'right', mono: true, format: (_v, r) => num(tUnit === 's' ? r.latency_s : r.latency_frames, 1) },
		{ id: 'amplitude', label: 'Amplitude', width: 84, align: 'right', mono: true, format: (_v, r) => num(r.amplitude_dF_F0 ?? r.peak_dF_F0, 3) },
		{ id: 'duration', label: `Duration (${tUnit})`, width: 100, align: 'right', mono: true, format: (_v, r) => `${num(tUnit === 's' ? r.fwhm_s : r.fwhm_frames, 1)}${r.duration_truncated ? '+' : ''}` },
		{ id: 'n_oscillations', label: 'Oscillations', width: 84, align: 'right', mono: true, format: (v, r) => (r.is_responder ? String(v ?? '') : '–') },
		{ id: 'peak_frame', label: 'Peak frame', width: 76, align: 'right', mono: true, format: (v) => (v ?? '–') as string },
		{ id: 'auc', label: 'AUC', width: 64, align: 'right', mono: true, format: (v) => num(v, 2) },
		{ id: 'snr', label: 'SNR', width: 56, align: 'right', mono: true, format: (v) => num(v, 1) }
	]);
	const cellSource = $derived(arraySource(sortedSummary as Row[], { keyOf: (r) => r.CellID as number }));
	const cellSelection = $derived(new Set(sortedSummary.flatMap((r, i) => (r.CellID === selectedCell ? [i] : []))));

	const doseColumns: Column[] = [
		{ id: 'source', label: 'Source', width: 160 },
		{ id: 'parsed', label: 'Parsed', width: 56, tag: (v) => (v ? null : { tone: 'bad', text: 'No' }) },
		{ id: 'molar', label: 'Molar', width: 80, align: 'right', mono: true, format: (v) => (v ?? '–') as string },
		{ id: 'volume_ul', label: 'Volume (µL)', width: 80, align: 'right', mono: true, format: (v) => (v ?? '–') as string },
		{ id: 'group_key', label: 'Group', width: 100, mono: true },
		{ id: 'note', label: 'Note', width: 160 }
	];
	const doseSource = $derived(arraySource($doseTable as Row[]));

	const videoOptions = $derived(filtered.map((v, i) => ({ value: String(i), label: v.baseName })));

	useContextBar(contextBar);
</script>

<svelte:window onkeydown={onKey} />

{#snippet seg(options: { value: string; label: string; disabled?: boolean; title?: string }[], value: string, onpick: (v: string) => void, label: string)}
	<span class="seg" role="group" aria-label={label}>
		{#each options as o (o.value)}
			<button type="button" aria-pressed={value === o.value} disabled={o.disabled} title={o.title} onclick={() => onpick(o.value)}>{o.label}</button>
		{/each}
	</span>
{/snippet}

{#snippet contextBar()}
	<CtxItem label="Condition">
		<Select label="Condition" value={activeCondition} options={conditionNames.map((c) => ({ value: c, label: c }))} onchange={(v) => { activeCondition = v; videoIndex = 0; }} data-testid="video-condition" />
	</CtxItem>
	<CtxItem label="Video">
		<IconButton label="Previous recording" icon={ChevronLeft} onclick={prevVideo} disabled={videoIndex === 0} />
		<Select label="Recording" value={String(videoIndex)} options={videoOptions} onchange={(v) => (videoIndex = Number(v))} data-testid="video-recording" />
		<IconButton label="Next recording" icon={ChevronRight} onclick={nextVideo} disabled={videoIndex >= filtered.length - 1} />
		<span class="ctx-count">{filtered.length ? videoIndex + 1 : 0}/{filtered.length}</span>
	</CtxItem>
	<CtxItem fold>
		{@render seg(
			[
				{ value: 'frames', label: 'Video' },
				{ value: 'rois', label: 'ROIs', disabled: !hasRois, title: hasRois ? 'The projection the cells were segmented on' : 'Run video analysis to segment cells' }
			],
			viewMode,
			(v) => { viewMode = v as 'frames' | 'rois'; if (v === 'rois') playing = false; },
			'View'
		)}
	</CtxItem>
	{#if viewMode === 'frames' && hasRois}
		<CtxItem label="Heat" fold>
			{@render seg(
				[
					{ value: 'none', label: 'Off' },
					{ value: 'cell', label: 'Cell', disabled: !matrix, title: 'Each cell filled with its measured ΔF/F₀ at this frame - the numbers in the table' },
					{ value: 'pixel', label: 'Pixel', title: 'Each pixel inside the cells coloured by its own ΔF/F₀ - shows where in a cell the signal rises' }
				],
				heat,
				(v) => (heat = v as VideoHeat),
				'Colour by ΔF/F₀'
			)}
		</CtxItem>
	{/if}
	{#if viewMode === 'frames' && nFrames > 1}
		<CtxItem data-testid="video-playback">
			<IconButton label={playing ? 'Pause (space)' : 'Play (space)'} icon={playing ? Pause : Play} pressed={playing} onclick={togglePlay} />
		</CtxItem>
		<CtxItem label="Speed" fold>
			{@render seg(SPEEDS.map((sp) => ({ value: String(sp), label: `${sp}×` })), String(speed), (v) => (speed = Number(v)), 'Playback speed')}
		</CtxItem>
	{/if}
	<span class="ctx-spacer"></span>
	<!-- Edit ROIs: this video's ROIs in the editor (kind video), on the projection. -->
	{#if isDesktop() && hasRois && current}
		<CtxItem fold>
			<Button
				data-testid="edit-rois"
				title="Open these ROIs in the editor, on the projection. An edit applies to the whole video."
				onclick={() => current && goto(editorHref(current.condition, current.baseName, 'video'))}
			>
				Edit ROIs
			</Button>
		</CtxItem>
	{/if}
	<CtxItem fold><Button icon={FlaskConical} onclick={loadDoses} disabled={!$sessionId}>Parse doses</Button></CtxItem>
	<Button
		variant="primary"
		icon={Play}
		keys="Ctrl+R"
		onclick={start}
		disabled={!canRun}
		title={$projectAccess.readOnly ? 'Read-only project' : undefined}
		data-testid="video-run"
	>{running ? 'Running…' : 'Run video analysis'}</Button>
{/snippet}

<Workspace id="video">
	{#if $conditions.length === 0}
		<div class="whole">
			<PanelState
				state="empty"
				empty={{ title: 'No experiment open', body: 'Scan a folder of recordings in Setup first.', action: { label: 'Go to Setup', run: () => goto('/experiment') } }}
			>
				{#snippet children()}{/snippet}
			</PanelState>
		</div>
	{:else}
		<WorkspaceDock id="video" sides={['params', 'stats']}>
			<DockColumn id="params" size={300} min={250} max={440} collapsible label="Parameters">
				<Panel id="params" title="Parameters" data-testid="video-params">
					<div class="scroll">
						<KeyValue>
							<ParamRow key="Mode" control="video.mode" value={$videoMode}>
								<Select id="v-mode" label="Mode" value={$videoMode} options={modeOptions} onchange={(v) => videoMode.set(v as typeof $videoMode)} />
							</ParamRow>
						</KeyValue>
						<p class="hint">Fixed ROIs assume cells do not move during the recording.</p>
						{#if $videoMode === 'static_roi'}
							<KeyValue>
								<ParamRow key="Segment on" control="video.projection" value={projection}>
									<Select id="v-proj" label="Segment on" value={projection} options={projectionOptions} onchange={(v) => (projection = v as typeof projection)} />
								</ParamRow>
							</KeyValue>
							<p class="hint">{projectionHelp[projection]}</p>
							<KeyValue>
								{#if projection === 'percentile'}
									<ParamRow key="Percentile" control="video.projection_percentile" value={projectionPercentile}>
										<Slider label="Percentile" value={projectionPercentile} min={90} max={99.9} step={0.1} decimals={1} withNumber onchange={(v) => (projectionPercentile = v)} />
									</ParamRow>
								{/if}
								<ParamRow key="Cell diameter" control="video.diameter" value={diameter}>
									<NumberField id="v-diam" label="Cell diameter (px)" value={diameter} min={5} max={300} unit="px" onchange={(v) => (diameter = v ?? diameter)} />
								</ParamRow>
							</KeyValue>
						{/if}
						<KeyValue>
							<ParamRow key="Baseline (F₀)" control="video.baseline_mode" value={baselineMode}>
								<Select id="v-base" label="Baseline (F₀)" value={baselineMode} options={baselineOptions} onchange={(v) => (baselineMode = v as typeof baselineMode)} />
							</ParamRow>
							{#if baselineMode === 'fraction'}
								<ParamRow key="Baseline fraction" control="video.baseline_fraction" value={baselineFraction}>
									<Slider label="Baseline fraction" value={baselineFraction} min={0.02} max={0.5} step={0.01} decimals={2} withNumber onchange={(v) => (baselineFraction = v)} />
								</ParamRow>
							{/if}
						</KeyValue>
						{#if baselineMode === 'fraction' && nFrames}
							<p class="hint">= first {Math.max(1, Math.round(baselineFraction * nFrames))} of {nFrames} frames ({(baselineFraction * 100).toFixed(0)}%)</p>
						{/if}
						<KeyValue>
							<ParamRow key="Stimulus frame" control="video.stim_frame" value={stimFrame}>
								<NumberField id="v-stim" label="Stimulus frame{baselineMode === 'stim_frame' ? '' : ' (optional)'}" value={stimFrame} min={1} allowEmpty placeholder="Not set" onchange={(v) => (stimFrame = v)} />
							</ParamRow>
						</KeyValue>
						<div class="inline-action">
							<Button variant="ghost" onclick={() => (stimFrame = frame)}>Use frame shown in preview ({frame})</Button>
						</div>
						<p class="hint" class:warn={stimFrame === null && baselineMode !== 'fraction'}>
							{#if stimFrame !== null}
								When the agonist / stimulus was added. Response time is measured from here; activity
								before it is spontaneous and doesn't count as a response.
							{:else if baselineMode === 'auto'}
								Not set: response time can't be measured with auto-detected baselines.
							{:else}
								Not set: the end of the baseline window is treated as the stimulus. Scrub the preview
								to the frame where the agonist went in and set it here.
							{/if}
						</p>
						<KeyValue>
							<ParamRow key="Frame interval" control="video.interval_s" value={intervalS}>
								<NumberField id="v-int" label="Frame interval (s)" value={intervalS} min={0} step={0.01} allowEmpty unit="s" placeholder="Not set" onchange={(v) => (intervalS = v)} />
							</ParamRow>
							<ParamRow key="Response threshold" control="video.event_threshold_sigma" value={thresholdSigma}>
								<Slider label="Response threshold (σ)" value={thresholdSigma} min={1} max={8} step={0.5} decimals={1} withNumber onchange={(v) => (thresholdSigma = v)} />
							</ParamRow>
						</KeyValue>
						{#if !intervalS}<p class="hint warn">Frame interval not set: time metrics will be in frames, not seconds.</p>{/if}
						<p class="hint">A cell responds when ΔF/F₀ stays above this many noise SDs for 3+ frames after the stimulus.</p>
						<div class="run-status">
							{#if waiting}
								<GpuWait taskId={$videoTaskId} message={wsMessage} oncancelled={handleCancelledWaiting} />
							{:else if running || wsStatus === 'complete'}
								<JobProgress progress={wsProgress} message={wsMessage} label="Video analysis progress" />
							{/if}
							{#if errorText}<pre class="error-box" role="alert">{errorText}</pre>{/if}
						</div>
					</div>
				</Panel>
			</DockColumn>
			<DockColumn id="centre" fill label="Preview and traces">
				<!-- ROIs edited since the traces were computed: one button recomputes just those videos. -->
				<StaleBanner kind="video" sessionId={$sessionId} onupdated={() => { runStamp = String(Date.now()); loadSummary(); }} />
				<DockStack id="centre">
					<Panel
						id="preview"
						title="Preview"
						meta={current ? `${current.condition} / ${current.baseName} · ${nFrames} frames${hasRois ? ` · ${nCells} cells` : ''}` : undefined}
						fill
						data-testid="video-preview"
					>
						{#snippet actions()}
							{#if viewMode === 'rois'}
								{@render seg([{ value: 'filled', label: 'Filled' }, { value: 'outline', label: 'Outline' }], overlayStyle, (v) => (overlayStyle = v as 'filled' | 'outline'), 'Overlay style')}
							{:else if hasRois}
								<button type="button" class="chip" aria-pressed={showRoisOnFrames} onclick={() => (showRoisOnFrames = !showRoisOnFrames)}>Outlines {showRoisOnFrames ? 'on' : 'off'}</button>
							{/if}
						{/snippet}
						<div class="preview-frame">
							{#if imgSrc}
								<img src={imgSrc} alt="{current?.condition}/{current?.baseName}" class="preview-img" />
							{:else if viewMode === 'rois'}
								<p class="hint">No ROIs yet. Run video analysis to segment this recording.</p>
							{:else if !current}
								<p class="hint">This condition has no recordings.</p>
							{/if}
						</div>
						{#if viewMode === 'frames' && effectiveHeat !== 'none'}
							<div class="colourbar">
								<span>{heatRange ? heatRange.lo.toFixed(2) : '…'}</span>
								<div class="colourbar-ramp" style:background={turboGradient}></div>
								<span>{heatRange ? heatRange.hi.toFixed(2) : '…'}</span>
								<span class="colourbar-label">ΔF/F₀ {effectiveHeat === 'cell' ? 'per cell' : 'per pixel'} · same scale for every frame</span>
							</div>
						{/if}
						{#if viewMode === 'rois' && hasRois}
							<p class="hint">Cells were found once on the projection, and these same outlines are measured in every frame.</p>
						{/if}
						{#if viewMode === 'frames' && nFrames > 1}
							<div class="scrubber">
								<IconButton label="Previous frame (←)" icon={ChevronLeft} onclick={() => step(-1)} />
								<IconButton label={playing ? 'Pause (space)' : 'Play (space)'} icon={playing ? Pause : Play} pressed={playing} onclick={togglePlay} />
								<IconButton label="Next frame (→)" icon={ChevronRight} onclick={() => step(1)} />
								<div class="scrub-track">
									<div class="buffer-bar" style:width="{nFrames ? (buffered / nFrames) * 100 : 0}%"></div>
									<input type="range" class="range" aria-label="Frame" min="0" max={nFrames - 1} step="1" bind:value={frame} oninput={() => (playing = false)} />
								</div>
								<span class="frame-label">{frame + 1}/{nFrames}{timeLabel ? ` · ${timeLabel}` : ''}</span>
								<span class="frame-label muted">{fps.toFixed(fps < 10 ? 1 : 0)} fps{intervalS ? '' : ' (set a frame interval for real time)'}</span>
								{#if buffered < nFrames}<span class="frame-label muted">loading {buffered}/{nFrames}</span>{/if}
							</div>
							{#if frameError}<p class="hint warn">{frameError}</p>{/if}
						{/if}
					</Panel>
					<Panel id="traces" title="Traces" meta={matrix ? `${matrix.cells.length} cells` : undefined} size={280} min={120} collapsible data-testid="video-traces">
						{#snippet actions()}
							{#if matrix}
								{@render seg([{ value: 'lines', label: 'Lines' }, { value: 'heatmap', label: 'Heatmap' }, { value: 'surface', label: '3D surface' }], chartView, (v) => (chartView = v as typeof chartView), 'Trace view')}
								{#if chartView !== 'lines'}
									{@render seg([{ value: 'peak_time', label: 'Peak time' }, { value: 'peak', label: 'Peak size' }, { value: 'cell', label: 'Cell ID' }], heatSort, (v) => (heatSort = v as typeof heatSort), 'Sort rows by')}
								{:else if selectedCell !== null}
									<button type="button" class="chip" aria-pressed="true" onclick={() => (selectedCell = null)}>Cell {selectedCell} <X size={10} aria-hidden="true" /></button>
								{/if}
							{/if}
						{/snippet}
						{#if matrix}
							<p class="hint caption">
								{#if chartView === 'lines'}
									Grey: each cell. Bold: mean of {matrix.cells.length} cells. Dotted line: the frame in the
									preview. Click the chart to jump to a frame; select a cell in Per-cell results to highlight it.
								{:else if chartView === 'heatmap'}
									One row per cell ({matrix.cells.length}), one column per frame, colour = ΔF/F₀. Colour range
									clipped to the 2nd–98th percentile so a few very bright cells don't wash out the rest.
								{:else}
									Same data as the heatmap, drawn as a surface. Drag to rotate, scroll to zoom.
								{/if}
							</p>
							<div class="chart" bind:this={chartEl}></div>
						{:else}
							<p class="hint">No traces for this recording yet. Run video analysis.</p>
						{/if}
					</Panel>
				</DockStack>
			</DockColumn>
			<DockColumn id="stats" size={340} min={260} max={620} collapsible label="Response stats">
				<DockStack id="stats">
					<Panel id="response" title="Response stats" size={300} min={80} collapsible data-testid="video-response">
						{#snippet actions()}<a class="link" href="/results">All in Results</a>{/snippet}
						<div class="scroll">
							{#if current && responseRows.length > 0}
								<div class="exports"><VideoExportButtons sessionId={$sessionId!} /></div>
								<ResponseStatsTable rows={responseRows} />
								<h3 class="sub-title">Mean response</h3>
								<MeanTraceChart sessionId={$sessionId!} condition={current.condition} baseName={current.baseName} refresh={runStamp} />
							{:else}
								<p class="hint">Response statistics appear after video analysis.</p>
							{/if}
						</div>
					</Panel>
					<Panel id="cells" title="Per-cell results" meta={currentSummary.length ? `${currentSummary.length} cells · ${responders} responding` : undefined} fill collapsible data-testid="video-cells">
						{#snippet actions()}
							{#if currentSummary.length}
								{@render seg([{ value: 'peak', label: 'Peak' }, { value: 'cell', label: 'Cell' }], summarySort, (v) => (summarySort = v as 'peak' | 'cell'), 'Sort cells by')}
							{/if}
						{/snippet}
						<PanelState state={currentSummary.length ? 'ready' : 'empty'} empty={{ title: 'No per-cell results', body: 'Run video analysis on this recording.' }}>
							<VirtualTable
								id="video.cells"
								label="Per-cell results"
								columns={cellColumns}
								source={cellSource}
								selection={cellSelection}
								onselect={(_s, active) => {
									const r = sortedSummary[active];
									if (r) { selectedCell = r.CellID; chartView = 'lines'; }
								}}
								onactivate={(i) => {
									const r = sortedSummary[i];
									if (r) { frame = r.peak_frame ?? 0; playing = false; viewMode = 'frames'; }
								}}
								data-testid="video-cells-table"
							/>
						</PanelState>
					</Panel>
					{#if $doseTable.length > 0}
						<Panel id="doses" title="Parsed doses" meta="confirm before fitting" size={180} min={80} collapsible data-testid="video-doses">
							<VirtualTable id="video.doses" label="Parsed doses" columns={doseColumns} source={doseSource} />
						</Panel>
					{/if}
				</DockStack>
			</DockColumn>
		</WorkspaceDock>
	{/if}
</Workspace>

<style>
	.whole {
		display: flex;
		flex-direction: column;
		height: 100%;
		background: var(--cq-p1);
	}
	.ctx-count,
	.frame-label {
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		white-space: nowrap;
	}
	.frame-label {
		color: var(--cq-ink);
	}
	.frame-label.muted {
		color: var(--cq-faint-aa);
	}
	.ctx-spacer {
		flex: 1;
	}
	.seg {
		display: inline-flex;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
		overflow: hidden;
		flex: none;
	}
	.seg button,
	.chip {
		height: 19px;
		padding: 0 7px;
		border: 0;
		background: transparent;
		color: var(--cq-muted);
		font-size: var(--cq-fs-xs);
		cursor: default;
		white-space: nowrap;
	}
	.chip {
		display: inline-flex;
		align-items: center;
		gap: 3px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
	}
	.seg button[aria-pressed='true'],
	.chip[aria-pressed='true'] {
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
	.seg button:disabled {
		color: var(--cq-faint);
	}
	.seg button:focus-visible,
	.chip:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.scroll {
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
	.hint {
		margin: 0;
		padding: var(--cq-s3) 8px;
		color: var(--cq-faint-aa);
		line-height: 1.4;
	}
	.hint.warn {
		color: var(--cq-warn);
	}
	.inline-action {
		padding: var(--cq-s2) 4px 0;
	}
	.run-status {
		padding: var(--cq-s4) 0;
	}
	.error-box {
		margin: var(--cq-s4) 8px 0;
		padding: var(--cq-s4);
		background: var(--cq-bad-soft);
		color: var(--cq-bad);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		white-space: pre-wrap;
		user-select: text;
	}
	.preview-frame {
		flex: 1;
		min-height: 0;
		display: grid;
		place-items: center;
		background: var(--cq-canvas);
		overflow: hidden;
	}
	.preview-img {
		max-width: 100%;
		max-height: 100%;
		object-fit: contain;
	}
	.colourbar {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		padding: var(--cq-s3) 8px;
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		color: var(--cq-muted);
	}
	.colourbar-ramp {
		width: 140px;
		height: 8px;
		border-radius: var(--cq-r);
	}
	.colourbar-label {
		font-family: var(--cq-font-ui);
		font-size: var(--cq-fs-xs);
		color: var(--cq-faint-aa);
	}
	.scrubber {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		padding: var(--cq-s3) 8px;
		border-top: 1px solid var(--cq-line-2);
		flex: none;
		min-width: 0;
	}
	.scrub-track {
		position: relative;
		flex: 1;
		min-width: 80px;
		display: flex;
		align-items: center;
	}
	.buffer-bar {
		position: absolute;
		left: 0;
		top: 50%;
		height: 3px;
		margin-top: -1.5px;
		background: var(--cq-p3);
		border-radius: var(--cq-r);
		pointer-events: none;
	}
	.range {
		position: relative;
		width: 100%;
		accent-color: var(--cq-accent);
		background: transparent;
	}
	.caption {
		padding-bottom: 0;
	}
	.chart {
		flex: 1;
		min-height: 0;
		min-width: 0;
	}
	.exports {
		padding: var(--cq-s4) 8px;
	}
	.sub-title {
		margin: 0;
		padding: var(--cq-s4) 8px var(--cq-s2);
		font-size: var(--cq-fs-base);
		font-weight: 600;
		color: var(--cq-ink);
	}
	.link {
		color: var(--cq-sel);
		font-size: var(--cq-fs-xs);
		text-decoration: none;
	}
	.link:hover {
		text-decoration: underline;
	}
</style>
