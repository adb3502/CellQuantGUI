<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { Download, RefreshCw } from 'lucide-svelte';
	import { getResultsPage, getResultsSummary, getQCSummary, getChartData, exportCsv, exportExcel, exportRois, exportStatistics, getStatistics } from '$api/client';
	import { sessionId } from '$stores/session';
	import { quantSummary, qcSummary } from '$stores/quantification';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar, useStatusExtra } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import { useControls } from '$lib/shell/controls';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import { PLATES } from '$lib/art/catalog';
	import Button from '$lib/ui/Button.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import Checkbox from '$lib/ui/Checkbox.svelte';
	import Select from '$lib/ui/Select.svelte';
	import ExplainButton from '$lib/ui/ExplainButton.svelte';
	import type { SortState } from '$lib/ui/VirtualTable.svelte';
	import type { Row } from '$lib/ui/sources';
	import type { MenuItem } from '$lib/ui/menu';
	import ResultsTablePanel from '$lib/components/results/ResultsTablePanel.svelte';
	import SummaryPanel from '$lib/components/results/SummaryPanel.svelte';
	import QualityPanel from '$lib/components/results/QualityPanel.svelte';
	import StatisticsSection from '$lib/components/results/StatisticsSection.svelte';
	import { buildColumns, editorLink, formatValue, NO_FILTERS, resultsSource, ROW_KEY, toQuery, type ViewFilters } from '$lib/components/results/results-query';
	import '$lib/components/studio/studio.css';
	import VideoResultsSection from '$lib/components/video/VideoResultsSection.svelte';
	import StaleBanner from '$lib/components/editor/StaleBanner.svelte';
	import Figure from '$lib/components/charts/figure/Figure.svelte';
	import SceneFigure from '$lib/components/charts/figure/SceneFigure.svelte';
	import FigureExport from '$lib/components/charts/figure/FigureExport.svelte';
	import type { FigureBuilder, FigureSource } from '$lib/components/charts/figure/export';
	import { buildColumnFigure, statisticFor, type FigureResult } from '$lib/components/charts/figure/column';
	import { buildFrequencyFigure } from '$lib/components/charts/figure/frequency';
	import { summarise, type Cell, type SummaryTable } from '$lib/components/charts/figure/summary';
	import { buildScatter, buildSpatial } from '$lib/components/charts/figure/maps';
	import { metricName, metricTitle } from '$lib/components/charts/figure/format';
	import { cellsByCondition, fieldMedianCells, measurementValue, type Measurement, type StatsRequest } from '$lib/components/charts/figure/cells';
	import { bracketStats, statsExport, type BracketStats, type EngineStats, type StatsLevel } from '$lib/components/charts/figure/engine-stats';
	import { colourConditions, PALETTES, resolvePalette, type FigureMode } from '$lib/components/charts/figure/palettes';
	import { sizeById, type FigureSize } from '$lib/components/charts/figure/style';
	import { ERROR_OPTIONS, figureStyle, GRAPH_OPTIONS, levelKey, SIG_OPTIONS, statsPrefs, WHISKER_OPTIONS, type FigureGraph, type StatsPrefs } from '$lib/components/charts/figure/prefs';
	import {
		conditionColors, conditionPrefs, conditionSetKey, naturalCompare, setConditionPrefs, viewOf
	} from '$lib/components/charts/figure/conditions';
	import { showToast } from '$stores/toast';

	type TabId = 'table' | 'distribution' | 'scatter' | 'spatial' | 'background' | 'qcsummary' | 'perfov' | 'jc1';
	let activeTab = $state<TabId>('distribution');
	let showFlagged = $state(true);
	let exportIncludeOutliers = $state(false);
	let selectedCtcfCol = $state('');

	// Figure options that belong to this view of the data (the figure style is per login: prefs.ts).
	let showOutliers = $state(false);
	let logScale = $state(false);
	let excludeZeros = $state(false);

	// JC-1 ratio mode
	let jc1RedCol = $state('');
	let jc1GreenCol = $state('');
	const JC1_RED_KW = ['red','cy3','555','561','mcherry','tritc','rfp'];
	const JC1_GREEN_KW = ['green','gfp','fitc','488','alexa488'];
	// Table: every row, from the engine's sorted and filtered view (results-query.ts)
	let tableColumns = $state<string[]>([]);
	let firstRow = $state<Row | undefined>(undefined);
	let totalRows = $state(0);
	let unfilteredRows = $state(0);
	let tableError = $state<string | null>(null);
	let sort = $state<SortState | null>(null);
	let viewFilters = $state<ViewFilters>(NO_FILTERS);
	let selection = $state<Set<number>>(new Set());
	let activeRow = $state<Row | null>(null);

	// Chart data (all rows, lightweight columns)
	let chartData = $state<{ columns: string[]; data: Record<string, unknown>[]; total_rows: number } | null>(null);
	let chartColumns = $derived(chartData?.columns ?? []);
	let chartRows = $derived(chartData?.data ?? []);

	// CTCF column options (from chart data which has all rows)
	let ctcfColumns = $derived(chartColumns.filter(c => c.endsWith('_CTCF')));
	let activeCtcfCol = $derived(selectedCtcfCol && ctcfColumns.includes(selectedCtcfCol)
		? selectedCtcfCol
		: ctcfColumns[0] || 'CTCF');

	let jc1RedActive = $derived(
		(jc1RedCol && ctcfColumns.includes(jc1RedCol)) ? jc1RedCol
			: ctcfColumns.find(c => JC1_RED_KW.some(k => c.toLowerCase().includes(k)))
				?? ctcfColumns[1] ?? ctcfColumns[0] ?? ''
	);
	let jc1GreenActive = $derived(
		(jc1GreenCol && ctcfColumns.includes(jc1GreenCol)) ? jc1GreenCol
			: ctcfColumns.find(c => JC1_GREEN_KW.some(k => c.toLowerCase().includes(k)))
				?? ctcfColumns[0] ?? ''
	);

	// Fallback: use table columns if chart data not loaded yet
	let ctcfColumnsFromTable = $derived(tableColumns.filter(c => c.endsWith('_CTCF')));
	let effectiveCtcfColumns = $derived(ctcfColumns.length > 0 ? ctcfColumns : ctcfColumnsFromTable);

	// Background columns
	let bgColumns = $derived(chartColumns.filter(c => c.endsWith('_Background')));
	let selectedBgCol = $state('');
	let activeBgCol = $derived(selectedBgCol && bgColumns.includes(selectedBgCol)
		? selectedBgCol
		: bgColumns[0] || '');
	type BgView = 'distribution' | 'spatial';
	let bgView = $state<BgView>('distribution');

	// QC Summary data
	let summaryRows = $derived($qcSummary?.summary ?? []);

	onMount(() => {
		if ($sessionId) {
			if (!chartData) loadChartData();
			loadSummary();
			loadQCSummary();
		}
	});

	let chartLoading = $state(false);
	/** Bumped whenever chart data is (re)loaded; part of the statistics key. */
	let chartGen = $state(0);

	async function loadChartData() {
		if (!$sessionId) return;
		chartLoading = true;
		try {
			chartData = await getChartData($sessionId);
			// New data: statistics fetched for the old data must not be drawn on it.
			chartGen++;
		} catch {}
		chartLoading = false;
	}

	async function loadSummary() {
		if (!$sessionId) return;
		try { $quantSummary = await getResultsSummary($sessionId); } catch {}
	}

	async function loadQCSummary() {
		if (!$sessionId) return;
		try { $qcSummary = await getQCSummary($sessionId); } catch {}
	}

	// ── Conditions: one order, one reference, one colour each, for every chart and the table ──

	const condCol = $derived(chartColumns.includes('Condition') ? 'Condition' : (chartColumns[0] ?? 'Condition'));
	const condNames = $derived([...new Set(chartRows.map((r) => String(r[condCol] ?? '')))].filter(Boolean));
	const condPrefs = $derived($conditionPrefs[conditionSetKey(condNames)]);
	const paletteId = $derived(resolvePalette($figureStyle.palette, viewOf(condNames, condPrefs, 'light').order));
	// The table's swatches sit on the dark app surface: the palette's dark steps.
	const condView = $derived(viewOf(condNames, condPrefs, 'dark', paletteId));

	function setReference(name: string) {
		setConditionPrefs(condNames, (p) => ({
			...p,
			reference: name === '__none__' ? '' : name,
			// A newly chosen reference moves to the front; the rest keep their places.
			order: name === '__none__' ? p.order : [name, ...condView.order.filter((n) => n !== name)]
		}));
	}
	function setOrder(order: string[]) {
		setConditionPrefs(condNames, (p) => ({ ...p, order }));
	}

	/** Cells of each condition for a measurement (zeros dropped when asked): `figure/cells.ts`. */
	function cellsFor(m: Measurement): Map<string, Cell[]> {
		return cellsByCondition(chartRows, condCol, measurementValue(m), excludeZeros);
	}


	const num = (v: unknown) => (v === null || v === undefined || v === '' ? NaN : Number(v));

	// ── Statistics: computed by the engine for exactly the cells the figure draws ──

	/** The measurement the figure shows, or null on views without one. */
	const measurement = $derived.by((): Measurement | null => {
		if (!chartRows.length) return null;
		if (activeTab === 'distribution' || activeTab === 'perfov') return { column: activeCtcfCol };
		if (activeTab === 'jc1') return ctcfColumns.length >= 2 && jc1RedActive !== jc1GreenActive ? { numerator: jc1RedActive, denominator: jc1GreenActive } : null;
		if (activeTab === 'background' && bgView === 'distribution' && activeBgCol) return { column: activeBgCol };
		return null;
	});
	const statsRequest = $derived.by((): StatsRequest | null =>
		measurement
			? {
					measurement,
					exclude_zeros: excludeZeros,
					positive_only: logScale,
					order: condView.order,
					reference: condView.reference,
					field_value: $statsPrefs.fieldValue,
					adjust: $statsPrefs.adjust
				}
			: null
	);
	/** A statistics answer belongs to one request on one load of the data (Refresh reloads it). */
	const statsKeyOf = (req: StatsRequest | null, gen: number) => JSON.stringify([req, gen]);
	let engineStats = $state<{ key: string; result: EngineStats } | null>(null);
	let statsError = $state<string | null>(null);
	let statsLoading = $state(false);
	let statsSeq = 0;
	$effect(() => {
		const req = statsRequest;
		const sid = $sessionId;
		void chartData;
		const seq = ++statsSeq;
		const key = statsKeyOf(req, chartGen);
		if (!req || !sid) {
			engineStats = null;
			statsError = null;
			return;
		}
		statsLoading = true;
		const ctl = new AbortController();
		getStatistics(sid, req, ctl.signal)
			.then((r) => {
				if (seq !== statsSeq) return;
				engineStats = { key, result: r };
				statsError = null;
			})
			.catch((e) => {
				if (seq !== statsSeq || ctl.signal.aborted) return;
				engineStats = null;
				statsError = e instanceof Error ? e.message : String(e);
			})
			.finally(() => {
				if (seq === statsSeq) statsLoading = false;
			});
		return () => ctl.abort();
	});
	/** The engine's answer for the request on screen (an older answer is never drawn on a newer figure). */
	const currentStats = $derived(engineStats && engineStats.key === statsKeyOf(statsRequest, chartGen) ? engineStats.result : null);
	const statsKey = $derived(levelKey($figureStyle.graph, activeTab === 'perfov'));
	const bracketLevel = $derived<StatsLevel>($statsPrefs.level[statsKey]);
	const brackets = $derived<BracketStats | null>(bracketStats(currentStats, bracketLevel, bracketLevel === 'cells' ? $statsPrefs.cellTests : $statsPrefs.fieldTests));
	/** Export waits for the statistics a bracketed figure draws, and says so when they failed. */
	const figureStats = $derived(
		statsExport({
			wanted: statsRequest !== null && $figureStyle.significance !== 'off' && $figureStyle.graph !== 'histogram' && $figureStyle.graph !== 'density',
			loading: statsLoading,
			error: statsError,
			ready: currentStats !== null
		})
	);
	function setStatsPrefs(patch: Partial<StatsPrefs>) {
		statsPrefs.update((s) => ({ ...s, ...patch }));
	}
	function setBracketLevel(level: StatsLevel) {
		statsPrefs.update((s) => ({ ...s, level: { ...s.level, [statsKey]: level } }));
	}

	type MakeFigure = (page: FigureMode, size: FigureSize) => FigureResult;

	/**
	 * A Prism figure of `byCond` in the conditions' order and colours, for any page and size: the
	 * screen and every export call the same function.
	 */
	function sceneMaker(byCond: Map<string, Cell[]>, valueTitle: string, graph: FigureGraph, noun = 'cells', stats: BracketStats | null = null): MakeFigure {
		const order = condView.order.filter((n) => byCond.has(n));
		const allOrder = condView.order;
		const slots = [...condNames].sort(naturalCompare);
		const reference = condView.reference;
		const st = $figureStyle;
		const pal = paletteId;
		const log = logScale;
		const outliers = showOutliers;
		return (page, size) => {
			const col = colourConditions(allOrder, slots, reference, pal, page);
			const groups = order.map((name) => ({ name, fill: col.fill.get(name) ?? '#888888', stroke: col.stroke.get(name) ?? '#555555', cells: byCond.get(name) ?? [] }));
			if (graph === 'histogram' || graph === 'density')
				return buildFrequencyFigure(groups, { kind: graph, valueTitle, log, showOutliers: outliers, mode: page, size, noun });
			return buildColumnFigure(groups, {
				graph,
				error: st.error,
				whiskers: st.whiskers,
				barFill: st.fill,
				points: graph === 'bar' || graph === 'box' || graph === 'violin' ? st.points[graph] : true,
				significance: st.significance,
				showN: st.showN,
				varySymbols: st.varySymbols,
				log,
				showOutliers: outliers,
				reference,
				stats,
				valueTitle,
				noun,
				palette: pal,
				mode: page,
				size
			});
		};
	}

	let selectedField = $state('');
	const field = $derived.by(() => {
		const fields = [...new Set(chartRows.map((r) => `${r[condCol]} / ${r.ImageSet}`))].sort(naturalCompare);
		return { fields, active: fields.includes(selectedField) ? selectedField : (fields[0] ?? '') };
	});

	type FigureSpec =
		| { kind: 'scene'; make: MakeFigure; valueTitle: string; title: string; empty: string }
		| { kind: 'plotly'; build: FigureBuilder | null; title: string; empty: string };

	const figure = $derived.by((): FigureSpec => {
		if (!chartRows.length) return { kind: 'plotly', build: null, title: 'Chart', empty: chartLoading ? '' : 'Run quantification to see the results drawn.' };
		const metric = activeCtcfCol;
		const graph = $figureStyle.graph;
		if (activeTab === 'distribution') {
			const vt = metricTitle(metric);
			return { kind: 'scene', make: sceneMaker(cellsFor({ column: metric }), vt, graph, 'cells', brackets), valueTitle: vt, title: `${metricName(metric)} by condition`, empty: '' };
		}
		if (activeTab === 'perfov') {
			const vt = metricTitle(metric);
			const g: FigureGraph = graph === 'histogram' || graph === 'density' || graph === 'superplot' ? 'scatter' : graph;
			return { kind: 'scene', make: sceneMaker(fieldMedianCells(cellsFor({ column: metric }), logScale), vt, g, 'field medians', brackets), valueTitle: vt, title: `${metricName(metric)}, field medians by condition`, empty: '' };
		}
		if (activeTab === 'jc1') {
			const red = jc1RedActive;
			const green = jc1GreenActive;
			if (ctcfColumns.length < 2) return { kind: 'plotly', build: null, title: 'JC-1 ratio', empty: 'The JC-1 ratio needs two quantified channels.' };
			if (red === green) return { kind: 'plotly', build: null, title: 'JC-1 ratio', empty: 'Choose different channels for red and green.' };
			// Zero or negative CTCF has no meaningful ratio: those cells are left out (figure/cells.ts).
			const byCond = cellsFor({ numerator: red, denominator: green });
			const vt = `${red.replace('_CTCF', '')} / ${green.replace('_CTCF', '')} CTCF ratio`;
			return { kind: 'scene', make: sceneMaker(byCond, vt, graph, 'cells', brackets), valueTitle: vt, title: 'JC-1 red / green ratio by condition', empty: '' };
		}
		if (activeTab === 'background') {
			const bg = activeBgCol;
			if (!bg) return { kind: 'plotly', build: null, title: 'Background', empty: 'No background columns yet. Run quantification first.' };
			if (bgView === 'distribution') {
				const vt = metricTitle(bg);
				return { kind: 'scene', make: sceneMaker(cellsFor({ column: bg }), vt, graph, 'cells', brackets), valueTitle: vt, title: `${metricName(bg)} by condition`, empty: '' };
			}
			return spatialFigure(bg);
		}
		if (activeTab === 'spatial') return spatialFigure(metric);
		if (activeTab === 'scatter') {
			const order = condView.order;
			const reference = condView.reference;
			const rows = chartRows;
			const pal = paletteId;
			return {
				kind: 'plotly',
				build: (o) => {
					const colors = conditionColors(condNames, reference, o.mode, pal, order);
					const groups = order.map((name) => {
						const rs = rows.filter((r) => String(r[condCol]) === name && Number.isFinite(num(r.Area)) && Number.isFinite(num(r[metric])));
						return { name, color: colors.get(name) ?? '#888888', x: rs.map((r) => num(r.Area)), y: rs.map((r) => num(r[metric])) };
					});
					return buildScatter(groups, { ...o, xTitle: metricTitle('Area'), yTitle: metricTitle(metric) });
				},
				title: `Cell area and ${metricName(metric)}`,
				empty: ''
			};
		}
		return { kind: 'plotly', build: null, title: 'QC summary', empty: '' };
	});

	// The screen draws the figure at the export's size on the export's page: what you see is the file.
	const screenFigure = $derived(figure.kind === 'scene' ? figure.make($figureStyle.page, sizeById($figureStyle.size)) : null);
	const exportSource = $derived.by((): FigureSource | null => {
		if (figure.kind === 'scene') {
			const make = figure.make;
			return { kind: 'scene', build: (page, size) => make(page, size).scene };
		}
		return figure.build ? { kind: 'plotly', build: figure.build } : null;
	});

	/** The summary table shows what the graph shows; on other charts, the metric with the current graph's statistic. */
	const summaryInfo = $derived.by((): { table: SummaryTable | null; header: string } => {
		if (screenFigure && figure.kind === 'scene') return { table: screenFigure.summary, header: figure.valueTitle };
		if (!chartRows.length) return { table: null, header: metricTitle(activeCtcfCol) };
		const byCond = cellsFor({ column: activeCtcfCol });
		const g = $figureStyle.graph;
		const stat = g === 'histogram' || g === 'density' ? 'median-iqr' : statisticFor(g, $figureStyle.error);
		const groups = condView.order.filter((n) => byCond.has(n)).map((name) => ({ name, color: condView.colors.get(name) ?? '#888888', cells: byCond.get(name) ?? [] }));
		return { table: summarise(groups, stat), header: metricTitle(activeCtcfCol) };
	});

	function spatialFigure(col: string) {
		if (!chartColumns.includes('x_centroid')) return { kind: 'plotly' as const, build: null, title: 'Spatial map', empty: 'Spatial data not available (centroid columns missing).' };
		const active = field.active;
		const rows = chartRows.filter((r) => `${r[condCol]} / ${r.ImageSet}` === active);
		return {
			kind: 'plotly' as const,
			build: ((o) =>
				buildSpatial(
					rows.map((r) => num(r.x_centroid)),
					rows.map((r) => num(r.y_centroid)),
					rows.map((r) => num(r[col])),
					rows.map((r) => `Cell ${r.CellID}`),
					{ ...o, valueTitle: metricTitle(col) }
				)) as FigureBuilder,
			title: `${metricName(col)}, ${active}`,
			empty: ''
		};
	}

	let caption = $state('');

	const distLike = $derived(activeTab === 'distribution' || activeTab === 'jc1' || (activeTab === 'background' && bgView === 'distribution'));
	const sceneTab = $derived(distLike || activeTab === 'perfov');
	const g = $derived($figureStyle.graph);
	const columnGraph = $derived(g !== 'histogram' && g !== 'density');
	const PALETTE_OPTIONS = $derived([
		{ value: 'auto', label: `Auto (${PALETTES.find((p) => p.id === resolvePalette('auto', condView.order))?.label.replace(/ \(.*\)$/, '')})` },
		...PALETTES.map((p) => ({ value: p.id, label: p.label }))
	]);
	function setStyle(patch: Partial<typeof $figureStyle>) {
		figureStyle.update((s) => ({ ...s, ...patch }));
	}

	// ── Click a cell in the figure: select it in the table ──
	let reveal = $state<{ index: number; seq: number } | null>(null);
	let revealSeq = 0;
	async function pickRow(rowId: number) {
		if (!$sessionId) return;
		view = 'cells';
		const per = 500;
		const pages = Math.max(1, Math.ceil(totalRows / per));
		for (let p = 0; p < pages; p++) {
			try {
				const res = await getResultsPage($sessionId, p, currentQuery, per);
				const k = (res.row_ids ?? []).indexOf(rowId);
				if (k >= 0) {
					reveal = { index: p * per + k, seq: ++revealSeq };
					return;
				}
			} catch {
				break;
			}
		}
		showToast('That cell is not in the table as filtered now', 'info');
	}

	// ── Studio Panels: the table's view, context bar, commands ──

	const conditionNames = $derived(
		($quantSummary?.per_condition ?? []).map((c) => String((c as Record<string, unknown>).condition ?? (c as Record<string, unknown>).Condition ?? '')).filter(Boolean).length
			? ($quantSummary?.per_condition ?? []).map((c) => String((c as Record<string, unknown>).condition ?? (c as Record<string, unknown>).Condition))
			: [...new Set(chartRows.map((r) => String(r.Condition ?? '')))].filter(Boolean)
	);
	const query = $derived(toQuery(sort ? { col: sort.col, desc: sort.desc } : null, showFlagged, viewFilters));
	let currentQuery = toQuery(null, true, NO_FILTERS);

	const source = resultsSource(
		(page, q, perPage, signal) => getResultsPage($sessionId ?? '', page, q, perPage, signal),
		() => currentQuery,
		(cols, total, unfiltered) => {
			if (cols.join('\u0000') !== tableColumns.join('\u0000')) tableColumns = cols;
			totalRows = total;
			unfilteredRows = unfiltered;
			tableError = null;
		}
	);
	const sourceError = source.error;
	$effect(() => {
		tableError = $sourceError;
	});
	const sourceLoaded = source.loaded;
	$effect(() => {
		void $sourceLoaded;
		if (!firstRow) firstRow = source.get(0);
	});
	let view = $state<'cells' | 'video'>('cells');
	const columns = $derived(buildColumns(tableColumns, firstRow));

	// A new sort, filter or Show flagged: the engine re-orders; the table keeps its selection by row id.
	let lastQueryKey = JSON.stringify(currentQuery);
	$effect(() => {
		const key = JSON.stringify(query);
		if (key === lastQueryKey) return;
		lastQueryKey = key;
		currentQuery = query;
		source.invalidate();
	});

	function refresh() {
		source.invalidate();
		loadChartData();
		loadSummary();
		loadQCSummary();
	}

	function onselect(sel: Set<number>, active: number) {
		selection = sel;
		activeRow = active >= 0 ? (source.get(active) ?? null) : null;
	}

	async function copyRow(row: Row) {
		const cols = tableColumns;
		const text = cols.join('\t') + '\n' + cols.map((c) => formatValue(row[c])).join('\t');
		try {
			await navigator.clipboard.writeText(text);
		} catch {
			/* the clipboard is unavailable (browser mode without focus): nothing to copy into */
		}
	}

	function rowMenu(i: number): MenuItem[] {
		const row = source.get(i);
		const link = row ? editorLink(row) : null;
		return [
			{ kind: 'item', id: 'copy', label: 'Copy', keys: 'Ctrl+C', disabled: !row, run: () => row && void copyRow(row) },
			{ kind: 'item', id: 'open-in-edit', label: 'Open in Edit', disabled: !link, run: () => link && void goto(link) }
		];
	}

	const hasResults = $derived(totalRows > 0 || unfilteredRows > 0 || chartRows.length > 0);
	const canExport = $derived(!!$sessionId && hasResults);
	async function doExportCsv(): Promise<void> {
		if ($sessionId) await exportCsv($sessionId, exportIncludeOutliers);
	}
	async function doExportExcel(): Promise<void> {
		if ($sessionId) await exportExcel($sessionId, exportIncludeOutliers, statsRequest);
	}
	async function doExportStatistics(): Promise<void> {
		if ($sessionId && statsRequest) await exportStatistics($sessionId, statsRequest, figure.title);
	}
	async function doExportRois(): Promise<void> {
		const r = activeRow;
		if ($sessionId && r && typeof r.Condition === 'string' && typeof r.ImageSet === 'string')
			await exportRois($sessionId, r.Condition, r.ImageSet);
	}

	const CHART_KINDS = [
		{ value: 'distribution', label: 'Distribution' },
		{ value: 'scatter', label: 'Scatter' },
		{ value: 'spatial', label: 'Spatial' },
		{ value: 'background', label: 'Background' },
		{ value: 'qcsummary', label: 'QC summary' },
		{ value: 'perfov', label: 'Per-FOV' },
		{ value: 'jc1', label: 'JC-1' }
	];

	useContextBar(contextBar);
	useStatusExtra(statusExtra);
	let quantifiedAt = $state<string | null>(null);
	$effect(() => {
		if (chartRows.length && !quantifiedAt) quantifiedAt = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
	});

	onMount(() =>
		registerCommands([
			{ id: 'file.export-csv', title: 'Export results as CSV…', group: 'File', run: () => doExportCsv(), enabled: () => canExport },
			{ id: 'file.export-excel', title: 'Export results as Excel…', group: 'File', run: () => doExportExcel(), enabled: () => canExport },
			{ id: 'file.export-rois', title: 'Export ROIs for this image…', group: 'File', run: () => doExportRois(), enabled: () => !!activeRow },
			{ id: 'results.refresh', title: 'Refresh results', group: 'View', run: () => refresh() }
		])
	);

	useControls({
		'results.export_csv': { activate: () => doExportCsv() },
		'results.export_excel': { activate: () => doExportExcel() },
		'results.export_rois': { activate: () => doExportRois() },
		'results.stats_level': {
			activate: () => (document.querySelector('[data-cq-control="results.stats_level"] [aria-pressed="true"]') as HTMLElement | null)?.focus()
		}
	});
</script>

{#snippet contextBar()}
	{#if effectiveCtcfColumns.length > 1}
		<span class="cq-ctx-label">Metric</span>
		<Select
			label="Metric"
			value={activeCtcfCol}
			options={effectiveCtcfColumns.map((c) => ({ value: c, label: c }))}
			onchange={(v) => (selectedCtcfCol = v)}
		/>
	{/if}
	<Checkbox label="Show flagged" checked={showFlagged} onchange={(v) => (showFlagged = v)} />
	<span class="cq-ctx-sep"></span>
	<span class="cq-ctx-label cq-mono" data-testid="results-count">
		{totalRows.toLocaleString()}{totalRows !== unfilteredRows ? ` of ${unfilteredRows.toLocaleString()}` : ''} rows
	</span>
	<span class="cq-ctx-grow"></span>
	<span data-fold><Checkbox label="Include outliers" checked={exportIncludeOutliers} onchange={(v) => (exportIncludeOutliers = v)} /></span>
	<span data-fold data-cq-control="results.export_csv"><Button icon={Download} disabled={!canExport} onclick={doExportCsv}>CSV…</Button></span>
	<span data-fold data-cq-control="results.export_excel"><Button icon={Download} disabled={!canExport} onclick={doExportExcel}>Excel…</Button></span>
	<span data-fold data-cq-control="results.export_rois">
		<Button icon={Download} disabled={!activeRow} onclick={doExportRois} title={activeRow ? undefined : 'Select a row first'}>ROIs for image…</Button>
	</span>
	<IconButton label="Refresh results" icon={RefreshCw} onclick={refresh} />
{/snippet}

{#snippet statusExtra()}
	{#if quantifiedAt}<span>Quantified {quantifiedAt}</span>{/if}
{/snippet}

{#snippet qcTable()}
	<div class="cq-scroll">
		{#if summaryRows.length > 0}
			<table class="cq-table" aria-label="QC summary">
				<thead>
					<tr>
						<th>Condition</th><th>Marker</th><th class="n">N cells</th><th class="n">N FOVs</th>
						<th class="n">Mean (FOV medians)</th><th class="n">SD</th><th class="n">CV%</th><th class="n">SEM</th>
					</tr>
				</thead>
				<tbody>
					{#each summaryRows as row, i (i)}
						<tr>
							<td>{row['Condition']}</td><td>{row['Marker']}</td>
							<td class="n">{formatValue(row['N_cells'])}</td><td class="n">{formatValue(row['N_FOVs'])}</td>
							<td class="n">{formatValue(row['mean_of_fov_medians'])}</td><td class="n">{formatValue(row['sd_of_fov_medians'])}</td>
							<td class="n">{formatValue(row['cv_percent'])}</td><td class="n">{formatValue(row['sem'])}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		{:else}
			<p class="cq-note">Hierarchical summary (cells → FOVs → conditions). Run quantification to generate it.</p>
		{/if}
	</div>
{/snippet}

<Workspace id="results">
	<WorkspaceDock id="results" sides={['right']} data-testid="results-dock">
		<DockColumn id="centre" fill label="Results table">
			<div class="doc" role="tablist" aria-label="Results views">
				<button type="button" role="tab" class="doc-tab" aria-selected={view === 'cells'} onclick={() => (view = 'cells')}>Cells</button>
				<button type="button" role="tab" class="doc-tab" aria-selected={view === 'video'} onclick={() => (view = 'video')}>Video recordings</button>
			</div>
			<!-- Masks edited since these results were computed: one button updates just those images. -->
			<div class="stale-slot" data-testid="results-stale-slot"><StaleBanner kind="ctcf" sessionId={$sessionId} onupdated={refresh} /></div>
			{#if view === 'cells'}
				<section class="table-region" data-region="panel" aria-label="Cells">
					{#if !$sessionId}
						<PanelState state="empty" art={{ id: PLATES.results, motif: 'static' }} empty={{ title: 'No experiment open', body: 'Open an experiment folder in Setup first.', action: { label: 'Go to Setup', run: () => void goto('/experiment') } }}>
							{#snippet children()}{/snippet}
						</PanelState>
					{:else if tableError && totalRows === 0}
						<PanelState state="error" error={tableError} onretry={() => source.retry()}>
							{#snippet children()}{/snippet}
						</PanelState>
					{:else}
						{#if !hasResults && tableColumns.length === 0 && !chartLoading}
							<div class="empty-over">
								<PanelState state="empty" art={{ id: PLATES.quantify, motif: 'light' }} empty={{ title: 'No results yet', body: 'Run quantification to see results.', action: { label: 'Go to Quantify', run: () => void goto('/quantification') } }}>
									{#snippet children()}{/snippet}
								</PanelState>
							</div>
						{/if}
						<ResultsTablePanel
							{source}
							{columns}
							{sort}
							filters={viewFilters}
							conditions={conditionNames}
							{selection}
							onsort={(s) => (sort = s)}
							onfilters={(f) => (viewFilters = f)}
							{onselect}
							{rowMenu}
							{reveal}
							onexport={doExportCsv}
						/>
					{/if}
				</section>
			{:else}
				<div class="cq-scroll video"><VideoResultsSection /></div>
			{/if}
		</DockColumn>
		<DockColumn id="right" size={460} min={300} max={760} collapsible label="Chart and summary">
			<DockStack id="right">
				<Panel id="chart" title={figure.title} fill data-testid="results-chart">
					{#snippet actions()}
						<Select label="Chart" value={activeTab} options={CHART_KINDS} onchange={(v) => (activeTab = v as TabId)} data-testid="results-chart-kind" />
						{#if activeTab !== 'qcsummary'}
							<FigureExport source={exportSource} title={figure.title} caption={figure.kind === 'scene' ? [screenFigure?.caption ?? '', figureStats.note].filter(Boolean).join(' ') : caption} disabled={!exportSource || !figureStats.exportable} onsavestats={statsRequest ? doExportStatistics : undefined} />
						{/if}
					{/snippet}
					{#if activeTab !== 'qcsummary'}
						<div class="chart-opts cq-chrome" data-testid="figure-options">
							{#if sceneTab}
								<select class="opt" aria-label="Graph" value={activeTab === 'perfov' && (!columnGraph || g === 'superplot') ? 'scatter' : g} onchange={(e) => setStyle({ graph: e.currentTarget.value as FigureGraph })} data-testid="figure-graph">
									{#each GRAPH_OPTIONS as o (o.value)}<option value={o.value} disabled={activeTab === 'perfov' && (o.value === 'histogram' || o.value === 'density' || o.value === 'superplot')}>{o.label}</option>{/each}
								</select>
								{#if g === 'scatter' || g === 'bar' || (activeTab === 'perfov' && g !== 'box' && g !== 'violin')}
									<select class="opt" aria-label="Centre and error bars" value={$figureStyle.error} onchange={(e) => setStyle({ error: e.currentTarget.value as typeof $figureStyle.error })} data-testid="figure-error">
										{#each ERROR_OPTIONS as o (o.value)}<option value={o.value}>{o.label}</option>{/each}
									</select>
								{/if}
								{#if g === 'box'}
									<select class="opt" aria-label="Whiskers" value={$figureStyle.whiskers} onchange={(e) => setStyle({ whiskers: e.currentTarget.value as typeof $figureStyle.whiskers })}>
										{#each WHISKER_OPTIONS as o (o.value)}<option value={o.value}>{o.label}</option>{/each}
									</select>
								{/if}
								{#if g === 'bar' || g === 'box'}
									<span class="seg-group" role="group" aria-label="Fill">
										<button type="button" class="seg-btn" aria-pressed={$figureStyle.fill === 'solid'} onclick={() => setStyle({ fill: 'solid' })}>Solid</button>
										<button type="button" class="seg-btn" aria-pressed={$figureStyle.fill === 'outline'} onclick={() => setStyle({ fill: 'outline' })}>Outline</button>
									</span>
								{/if}
								{#if g === 'bar' || g === 'box' || g === 'violin'}
									{@const pg = g}
									<label class="tog" title="Draw every cell as a symbol"><input type="checkbox" checked={$figureStyle.points[pg]} onchange={(e) => setStyle({ points: { ...$figureStyle.points, [pg]: e.currentTarget.checked } })} />Points</label>
								{/if}
								{#if columnGraph}
									<span class="opt-label">Significance</span>
									<select class="opt" aria-label="Significance" value={$figureStyle.significance} onchange={(e) => setStyle({ significance: e.currentTarget.value as typeof $figureStyle.significance })} data-testid="figure-significance">
										{#each SIG_OPTIONS as o (o.value)}<option value={o.value}>{o.label}</option>{/each}
									</select>
									<label class="tog" title="Show n under each group label"><input type="checkbox" checked={$figureStyle.showN} onchange={(e) => setStyle({ showN: e.currentTarget.checked })} />n</label>
									{#if g !== 'superplot'}<label class="tog" title="A different symbol for each group, as Prism can"><input type="checkbox" checked={$figureStyle.varySymbols} onchange={(e) => setStyle({ varySymbols: e.currentTarget.checked })} />Symbols</label>{/if}
								{/if}
							{/if}
							{#if sceneTab || activeTab === 'scatter'}
								<span class="opt-label">Colours</span>
								<select class="opt" aria-label="Palette" value={$figureStyle.palette} onchange={(e) => setStyle({ palette: e.currentTarget.value as typeof $figureStyle.palette })} data-testid="figure-palette">
									{#each PALETTE_OPTIONS as o (o.value)}<option value={o.value}>{o.label}</option>{/each}
								</select>
							{/if}
							{#if sceneTab}
								<label class="tog" title="Draw cells beyond 1.5 × IQR (statistics always use every cell)"><input type="checkbox" bind:checked={showOutliers} />Outliers</label>
								<label class="tog" title="Logarithmic value axis"><input type="checkbox" bind:checked={logScale} />Log</label>
								<label class="tog" title="Leave out cells whose value is exactly 0"><input type="checkbox" bind:checked={excludeZeros} />No zeros</label>
							{/if}
							{#if (sceneTab || activeTab === 'scatter') && condNames.length > 1}
								<span class="opt-label">Reference</span>
								<select class="opt" aria-label="Reference condition" value={condView.reference ?? '__none__'} onchange={(e) => setReference(e.currentTarget.value)} data-testid="results-reference">
									{#each [...condNames].sort(naturalCompare) as n (n)}<option value={n}>{n}</option>{/each}
									<option value="__none__">None</option>
								</select>
							{/if}
							{#if activeTab === 'background'}
								{#if bgColumns.length > 1}
									<select class="opt" aria-label="Background channel" bind:value={selectedBgCol}>
										{#each bgColumns as col (col)}<option value={col}>{col.replace('_Background', '')}</option>{/each}
									</select>
								{/if}
								<span class="seg-group" role="group" aria-label="Background view">
									<button type="button" class="seg-btn" aria-pressed={bgView === 'distribution'} onclick={() => (bgView = 'distribution')}>By condition</button>
									<button type="button" class="seg-btn" aria-pressed={bgView === 'spatial'} onclick={() => (bgView = 'spatial')}>Spatial</button>
								</span>
							{/if}
							{#if activeTab === 'spatial' || (activeTab === 'background' && bgView === 'spatial')}
								<span class="opt-label">Field</span>
								<select class="opt wide" aria-label="Field of view" value={field.active} onchange={(e) => (selectedField = e.currentTarget.value)}>
									{#each field.fields as f (f)}<option value={f}>{f}</option>{/each}
								</select>
							{/if}
							{#if activeTab === 'jc1'}
								<span class="opt-label">Red</span>
								<select class="opt" aria-label="JC-1 red channel" bind:value={jc1RedCol}>
									{#each ctcfColumns as col (col)}<option value={col} selected={col === jc1RedActive}>{col.replace('_CTCF', '')}</option>{/each}
								</select>
								<span class="opt-label">÷ Green</span>
								<select class="opt" aria-label="JC-1 green channel" bind:value={jc1GreenCol}>
									{#each ctcfColumns as col (col)}<option value={col} selected={col === jc1GreenActive}>{col.replace('_CTCF', '')}</option>{/each}
								</select>
							{/if}
							<span class="grow"></span>
							<ExplainButton target={{ kind: 'result', id: `results.chart.${activeTab}`, label: 'Chart' }} />
						</div>
					{/if}
					<div class="chart-body">
						{#if activeTab === 'qcsummary'}
							{@render qcTable()}
						{:else if chartLoading && !chartRows.length}
							<p class="cq-note">Loading the chart…</p>
						{:else if screenFigure}
							<SceneFigure scene={screenFigure.scene} label={figure.title} onpick={(row) => void pickRow(row)} data-testid="results-figure" />
							<p class="caption" data-testid="results-caption">{screenFigure.caption}</p>
							<StatisticsSection stats={currentStats} loading={statsLoading} error={statsError} prefs={$statsPrefs} level={bracketLevel} onlevel={setBracketLevel} onprefs={setStatsPrefs} />
						{:else if figure.kind === 'plotly' && figure.build}
							<Figure build={figure.build} label={figure.title} bind:caption data-testid="results-figure" />
							{#if caption}<p class="caption" data-testid="results-caption">{caption}</p>{/if}
						{:else}
							<p class="cq-note">{figure.empty}</p>
						{/if}
					</div>
				</Panel>
				<SummaryPanel table={summaryInfo.table} valueTitle={summaryInfo.header} order={condView.order} reference={condView.reference} colors={condView.colors} onorder={setOrder} engine={currentStats} />
				<QualityPanel columns={chartColumns} rows={chartRows} />
			</DockStack>
		</DockColumn>
	</WorkspaceDock>
</Workspace>

<style>
	.doc {
		display: flex;
		align-items: flex-end;
		gap: 1px;
		height: var(--cq-h-doc);
		padding: 0 6px;
		background: var(--cq-p0);
		flex: none;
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
	.seg-btn:focus-visible,
	.opt:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.stale-slot:empty {
		display: none;
	}
	.table-region {
		position: relative;
		display: flex;
		flex-direction: column;
		flex: 1;
		min-height: 0;
		background: var(--cq-bg);
	}
	.empty-over {
		position: absolute;
		inset: 44px 0 0 0;
		z-index: 2;
		background: var(--cq-bg);
	}
	.video {
		padding: var(--cq-s4);
		background: var(--cq-bg);
	}
	.chart-opts {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--cq-s3) var(--cq-s4);
		padding: var(--cq-s3) var(--cq-s4);
		border-bottom: 1px solid var(--cq-line-2);
		flex: none;
	}
	.opt {
		height: 19px;
		max-width: 130px;
		padding: 0 4px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-xs);
		background: var(--cq-p0);
		color: var(--cq-ink);
		font: inherit;
		color-scheme: dark;
	}
	.tog {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		color: var(--cq-muted);
	}
	.tog input {
		margin: 0;
		accent-color: var(--cq-accent);
	}
	.seg-group {
		display: inline-flex;
		padding: 1px;
		border-radius: var(--cq-r-sm);
		background: var(--cq-p0);
	}
	.seg-btn {
		height: 18px;
		padding: 0 6px;
		border: 0;
		border-radius: var(--cq-r-xs);
		background: transparent;
		color: var(--cq-muted);
		font: inherit;
		cursor: default;
	}
	.seg-btn[aria-pressed='true'] {
		background: var(--cq-p3);
		color: var(--cq-ink);
	}
	.chart-body {
		display: flex;
		flex-direction: column;
		flex: 1;
		min-height: 0;
		overflow: auto;
		padding: var(--cq-s3);
	}
	.opt-label {
		color: var(--cq-faint-aa);
	}
	.opt.wide {
		max-width: 200px;
	}
	.grow {
		flex: 1;
	}
	.caption {
		margin: var(--cq-s3) 0 0;
		padding: 0 var(--cq-s2);
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-xs);
		line-height: 1.4;
		flex: none;
	}
</style>
