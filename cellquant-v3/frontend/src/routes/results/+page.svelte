<script lang="ts">
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { Download, Grid3x3, RefreshCw } from 'lucide-svelte';
	import { getResultsPage, getResultsSummary, getQCSummary, getChartData, exportCsv, exportExcel, exportRois } from '$api/client';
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
	import { buildColumns, editorLink, formatValue, NO_FILTERS, resultsSource, ROW_KEY, toQuery, type ViewFilters } from '$lib/components/results/results-query';
	import '$lib/components/studio/studio.css';
	import ChartCard from '$components/charts/ChartCard.svelte';
	import VideoResultsSection from '$lib/components/video/VideoResultsSection.svelte';
	import StaleBanner from '$lib/components/editor/StaleBanner.svelte';
	import {
		type ChartType, COLOR_PALETTES, type PaletteId, getColor,
		getChartTheme, baseLayout, computeKDE, removeOutliersIQR, computeKwPair,
		deterministicJitter, buildDensityScales,
		CLEAN_CONFIG, INTERACTIVE_CONFIG, VIRIDIS,
	} from '$components/charts/chart-theme';

	type TabId = 'table' | 'distribution' | 'scatter' | 'spatial' | 'background' | 'qcsummary' | 'perfov' | 'jc1';
	let activeTab = $state<TabId>('distribution');
	let showFlagged = $state(true);
	let exportIncludeOutliers = $state(false);
	let selectedCtcfCol = $state('');

	// Chart options
	let distType = $state<ChartType>('violin');
	let palette = $state<PaletteId>('default');
	let showOutliers = $state(false);
	let showPoints = $state(false);
	let showGrid = $state(false);
	let logScale = $state(false);
	let excludeZeros = $state(false);

	// JC-1 ratio mode
	let jc1RedCol = $state('');
	let jc1GreenCol = $state('');
	const JC1_RED_KW = ['red','cy3','555','561','mcherry','tritc','rfp'];
	const JC1_GREEN_KW = ['green','gfp','fitc','488','alexa488'];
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

	// Fallback: use table columns if chart data not loaded yet
	let ctcfColumnsFromTable = $derived(tableColumns.filter(c => c.endsWith('_CTCF')));
	let effectiveCtcfColumns = $derived(ctcfColumns.length > 0 ? ctcfColumns : ctcfColumnsFromTable);

	// Background columns
	let bgColumns = $derived(chartColumns.filter(c => c.endsWith('_Background')));
	let selectedBgCol = $state('');
	let activeBgCol = $derived(selectedBgCol && bgColumns.includes(selectedBgCol)
		? selectedBgCol
		: bgColumns[0] || '');
	// Selector for background spatial: which metric to use
	type BgView = 'distribution' | 'spatial';
	let bgView = $state<BgView>('distribution');

	const tabs: { id: TabId; label: string }[] = [
		{ id: 'distribution', label: 'Distribution' },
		{ id: 'scatter', label: 'Scatter' },
		{ id: 'spatial', label: 'Spatial map' },
		{ id: 'background', label: 'Background' },
		{ id: 'qcsummary', label: 'QC Summary' },
		{ id: 'perfov', label: 'Per-FOV' },
		{ id: 'jc1', label: 'JC-1 Ratio' },
	];

	// QC Summary data
	let summaryRows = $derived($qcSummary?.summary ?? []);
	let fovRows = $derived($qcSummary?.fov_data ?? []);

	onMount(() => {
		if ($sessionId) {
			if (!chartData) loadChartData();
			loadSummary();
			loadQCSummary();
		}
	});

	let chartLoading = $state(false);

	async function loadChartData() {
		if (!$sessionId) return;
		chartLoading = true;
		try { chartData = await getChartData($sessionId); } catch {}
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

	type DistributionGroup = { label: string; values: number[]; n: number; xPos: number; color: string };

	function buildDistributionGroups(
		valueForCondition: (cond: string) => number[],
		conditions: string[],
	): DistributionGroup[] {
		return conditions.map((cond, i) => {
			const values = valueForCondition(cond);
			return {
				label: cond,
				values,
				n: values.length,
				xPos: i,
				color: getColor(i, palette),
			};
		}).filter((g) => g.values.length > 0);
	}

	function buildDistributionAnnotations(groups: DistributionGroup[], yLabel: string) {
		if (groups.length !== 2) return [];
		const theme = getChartTheme();
		const pair = computeKwPair(groups[0].values, groups[1].values);
		const nPairs = (groups.length * (groups.length - 1)) / 2;
		const pAdj = Math.min(1, pair.pRaw * nPairs);
		const label = `KW p=${pAdj.toExponential(2)}, ε²=${pair.eps.toFixed(2)}`;
		const maxY = Math.max(...groups.flatMap((g) => g.values));
		const y = maxY * 1.08 || 1;
		return [
			{
				xref: 'x',
				yref: 'y',
				x: (groups[0].xPos + groups[1].xPos) / 2,
				y,
				text: label,
				showarrow: false,
				font: { size: 11, color: theme.textMuted },
			},
		];
	}

	/** The line joining the two compared groups under the KW label. A layout shape, not an annotation:
	 *  an annotation with no text and no arrow gets Plotly's placeholder text ("new text"). */
	function buildDistributionBracket(groups: DistributionGroup[]) {
		if (groups.length !== 2) return [];
		const theme = getChartTheme();
		const maxY = Math.max(...groups.flatMap((g) => g.values));
		const y = maxY * 1.08 || 1;
		return [{
			type: 'line', xref: 'x', yref: 'y',
			x0: groups[0].xPos, x1: groups[1].xPos, y0: y, y1: y,
			line: { color: theme.textMuted, width: 1 },
		}];
	}

	function buildDistributionTraces(groups: DistributionGroup[], chartType: ChartType, yLabel: string) {
		const shapeTraces: any[] = [];
		const pointTraces: any[] = [];

		groups.forEach((g, groupIndex) => {
			const densityScales = buildDensityScales(g.values);
			const isHalfViolin = chartType === 'half-violin';
			const pointOffset = isHalfViolin ? -0.15 : 0;
			const pointSpread = isHalfViolin ? 0.15 : 0.3;

			if (chartType === 'violin' || chartType === 'half-violin') {
				shapeTraces.push({
					type: 'violin',
					name: g.label,
					x: g.values.map(() => g.xPos),
					y: g.values,
					scalegroup: g.label,
					width: isHalfViolin ? 0.55 : 0.6,
					side: isHalfViolin ? 'positive' : undefined,
					box: { visible: true },
					meanline: { visible: true },
					points: false,
					marker: { color: g.color, size: 4, opacity: 0.7 },
					line: { color: g.color },
					fillcolor: `${g.color}33`,
					hovertemplate: `<b>${g.label}</b><br>N: ${g.n}<extra></extra>`,
				});
			} else if (chartType === 'box') {
				shapeTraces.push({
					type: 'box',
					name: g.label,
					x: g.values.map(() => g.xPos),
					y: g.values,
					width: 0.5,
					boxpoints: false,
					marker: { color: g.color, size: 4, opacity: 0.7 },
					line: { color: g.color, width: 1.5 },
					fillcolor: `${g.color}33`,
					hovertemplate: `<b>${g.label}</b><br>N: ${g.n}<extra></extra>`,
				});
			} else if (chartType === 'density') {
				const kde = computeKDE(g.values);
				if (kde.x.length > 0) {
					shapeTraces.push({
						type: 'scatter',
						mode: 'lines',
						name: g.label,
						x: kde.x,
						y: kde.y,
						fill: 'tozeroy',
						line: { color: g.color, width: 2 },
						fillcolor: `${g.color}22`,
						hovertemplate: `<b>${g.label}</b><br>${yLabel}: %{x:.3f}<br>Density: %{y:.4f}<extra></extra>`,
					});
				}
			} else if (chartType === 'histogram') {
				shapeTraces.push({
					type: 'histogram',
					name: g.label,
					x: g.values,
					opacity: 0.7,
					marker: { color: g.color },
					hovertemplate: `<b>${g.label}</b><br>${yLabel}: %{x:.3f}<br>Count: %{y}<extra></extra>`,
				});
			}

			if (showPoints && (chartType === 'violin' || chartType === 'half-violin' || chartType === 'box')) {
				pointTraces.push({
					type: 'scatter',
					mode: 'markers',
					name: `${g.label} points`,
					showlegend: false,
					x: g.values.map((_, pointIndex) =>
						g.xPos + deterministicJitter(pointIndex, groupIndex, pointOffset, pointSpread, densityScales[pointIndex] ?? 1)
					),
					y: g.values,
					marker: {
						color: g.color,
						size: 4,
						opacity: 0.55,
					},
					hovertemplate: `<b>${g.label}</b><br>${yLabel}: %{y:.3f}<extra></extra>`,
				});
			}
		});

		return [...shapeTraces, ...pointTraces];
	}

	// ── Chart rendering ──────────────────────────────────

	async function renderChart(tab: string) {
		if (chartRows.length === 0) return;

		const Plotly = await import('plotly.js-dist-min');
		const theme = getChartTheme();
		const layout = baseLayout(theme);
		layout.xaxis = { ...(layout.xaxis as object), showgrid: showGrid };
		layout.yaxis = { ...(layout.yaxis as object), showgrid: showGrid };

		const allRows = chartRows;
		const allCols = chartColumns;
		const ctcfCol = activeCtcfCol;
		const condCol = allCols.includes('Condition') ? 'Condition' : allCols[0];
		const conditions = [...new Set(allRows.map((r) => String(r[condCol])))];

		if (tab === 'distribution') {
			renderDistribution(Plotly, layout, theme, ctcfCol, condCol, conditions);
		} else if (tab === 'scatter') {
			renderScatter(Plotly, layout, theme, ctcfCol, condCol, conditions);
		} else if (tab === 'spatial') {
			renderSpatial(Plotly, layout, theme, ctcfCol);
		} else if (tab === 'background') {
			renderBackground(Plotly, layout, theme, condCol, conditions);
		} else if (tab === 'perfov') {
			renderPerFov(Plotly, layout, theme);
		} else if (tab === 'jc1') {
			renderJC1(Plotly, layout, theme, condCol, conditions);
		}
	}

	function renderDistribution(Plotly: any, layout: any, theme: any, ctcfCol: string, condCol: string, conditions: string[]) {
		const yLabel = logScale
			? (distType === 'density' || distType === 'histogram' ? `log₁₀(${ctcfCol} + 1)` : `log₁₀(${ctcfCol} + 1)`)
			: ctcfCol;
		const groups = buildDistributionGroups((cond) => {
			let vals = chartRows.filter((r) => String(r[condCol]) === cond).map((r) => Number(r[ctcfCol]) || 0);
			if (!showOutliers) vals = removeOutliersIQR(vals).filtered;
			if (excludeZeros) vals = vals.filter((v) => v > 0);
			if (logScale) vals = vals.map((v) => Math.log10(Math.max(0, v) + 1));
			return vals;
		}, conditions);
		const traces = buildDistributionTraces(groups, distType, yLabel);

		const distLayout = {
			...layout,
			margin: { l: 60, r: 20, t: 20, b: 80 },
			yaxis: {
				...(layout.yaxis as object),
				title: { text: distType === 'density' ? 'Density' : yLabel, font: { size: 12, color: theme.textMuted } },
				rangemode: (distType !== 'density' && distType !== 'histogram' && !logScale) ? 'nonnegative' as const : undefined,
			},
			xaxis: {
				...(layout.xaxis as object),
				title: distType === 'density' || distType === 'histogram'
					? { text: yLabel, font: { size: 12, color: theme.textMuted } }
					: undefined,
				tickvals: groups.map((g) => g.xPos),
				ticktext: groups.map((g) => g.label),
				range: distType === 'density' || distType === 'histogram' ? undefined : [-0.6, groups.length - 0.4],
			},
			barmode: distType === 'histogram' ? 'overlay' : undefined,
			annotations: buildDistributionAnnotations(groups, yLabel),
			shapes: distType === 'density' || distType === 'histogram' ? [] : buildDistributionBracket(groups),
			violingap: 0.35,
			violingroupgap: 0.15,
			boxgap: 0.3,
			boxgroupgap: 0.15,
		};

		Plotly.newPlot('plotly-distribution', traces, distLayout, distType === 'histogram' ? INTERACTIVE_CONFIG : CLEAN_CONFIG);
	}

	function renderScatter(Plotly: any, layout: any, theme: any, ctcfCol: string, condCol: string, conditions: string[]) {
		const traces = conditions.map((cond, i) => {
			const condRows = chartRows.filter((r) => String(r[condCol]) === cond);
			const color = getColor(i, palette);
			return {
				x: condRows.map((r) => Number(r['Area']) || 0),
				y: condRows.map((r) => Number(r[ctcfCol]) || 0),
				mode: 'markers',
				type: 'scattergl',
				name: cond,
				marker: {
					color: color + '80',
					size: 4,
					line: { color, width: 0.5 },
				},
				hovertemplate: `<b>${cond}</b><br>Area: %{x:.0f} px<br>${ctcfCol}: %{y:.1f}<extra></extra>`,
			};
		});

		Plotly.newPlot('plotly-scatter', traces, {
			...layout,
			margin: { l: 60, r: 20, t: 20, b: 80 },
			xaxis: { ...(layout.xaxis as object), title: { text: 'Area (px)', font: { size: 12, color: theme.textMuted } } },
			yaxis: { ...(layout.yaxis as object), title: { text: ctcfCol, font: { size: 12, color: theme.textMuted } }, rangemode: 'nonnegative' },
		}, INTERACTIVE_CONFIG);
	}

	function renderSpatial(Plotly: any, layout: any, theme: any, ctcfCol: string) {
		const hasXY = chartColumns.includes('x_centroid') && chartColumns.includes('y_centroid');
		if (!hasXY) return;

		const ctcfValues = chartRows.map(r => Number(r[ctcfCol]) || 0);
		const trace = {
			x: chartRows.map((r) => Number(r['x_centroid']) || 0),
			y: chartRows.map((r) => Number(r['y_centroid']) || 0),
			mode: 'markers',
			type: 'scattergl',
			marker: {
				color: ctcfValues,
				colorscale: VIRIDIS,
				size: 4,
				opacity: 0.85,
				colorbar: {
					title: { text: ctcfCol, font: { size: 11, color: theme.textMuted } },
					thickness: 14,
					len: 0.6,
					tickfont: { size: 10, color: theme.textMuted },
					outlinewidth: 0,
				},
			},
			text: chartRows.map((r) => `Cell ${r['CellID']}`),
			hovertemplate: `<b>%{text}</b><br>x: %{x:.0f}, y: %{y:.0f}<br>${ctcfCol}: %{marker.color:.1f}<extra></extra>`,
			showlegend: false,
		};

		Plotly.newPlot('plotly-spatial', [trace], {
			...layout,
			margin: { l: 60, r: 20, t: 20, b: 60 },
			xaxis: { ...(layout.xaxis as object), title: { text: 'X (px)', font: { size: 12, color: theme.textMuted } }, scaleanchor: 'y' },
			yaxis: { ...(layout.yaxis as object), title: { text: 'Y (px)', font: { size: 12, color: theme.textMuted } }, autorange: 'reversed' },
			showlegend: false,
		}, INTERACTIVE_CONFIG);
	}

	function renderBackground(Plotly: any, layout: any, theme: any, condCol: string, conditions: string[]) {
		const bgCol = activeBgCol;
		if (!bgCol) return;

		if (bgView === 'distribution') {
			const traces = conditions.map((cond, i) => {
				const vals = chartRows
					.filter(r => String(r[condCol]) === cond)
					.map(r => Number(r[bgCol]) || 0);
				const color = getColor(i, palette);
				return {
					type: 'violin',
					name: cond,
					x: vals.map(() => cond),
					y: vals,
					width: 0.6,
					spanmode: 'soft',
					box: { visible: true },
					meanline: { visible: true },
					points: showPoints ? 'all' : false,
					marker: { color, size: 3, opacity: 0.5 },
					line: { color, width: 1.5 },
					fillcolor: color + '33',
					hovertemplate: `<b>${cond}</b><br>Background: %{y:.2f}<extra></extra>`,
				};
			});

			Plotly.newPlot('plotly-background', traces, {
				...layout,
				margin: { l: 60, r: 20, t: 20, b: 80 },
				yaxis: {
					...(layout.yaxis as object),
					title: { text: bgCol, font: { size: 12, color: theme.textMuted } },
					rangemode: 'nonnegative',
				},
				violingap: 0.35,
				violingroupgap: 0.15,
			}, CLEAN_CONFIG);

		} else {
			// Spatial map colored by background
			const hasXY = chartColumns.includes('x_centroid') && chartColumns.includes('y_centroid');
			if (!hasXY) return;

			const bgValues = chartRows.map(r => Number(r[bgCol]) || 0);
			const trace = {
				x: chartRows.map(r => Number(r['x_centroid']) || 0),
				y: chartRows.map(r => Number(r['y_centroid']) || 0),
				mode: 'markers',
				type: 'scattergl',
				marker: {
					color: bgValues,
					colorscale: 'RdYlBu',
					reversescale: true,
					size: 5,
					opacity: 0.85,
					colorbar: {
						title: { text: 'Background', font: { size: 11, color: theme.textMuted } },
						thickness: 14,
						len: 0.6,
						tickfont: { size: 10, color: theme.textMuted },
						outlinewidth: 0,
					},
				},
				text: chartRows.map(r => `Cell ${r['CellID']}<br>${String(r[condCol] ?? '')}`),
				hovertemplate: `<b>%{text}</b><br>x: %{x:.0f}, y: %{y:.0f}<br>Background: %{marker.color:.2f}<extra></extra>`,
				showlegend: false,
			};

			Plotly.newPlot('plotly-background', [trace], {
				...layout,
				margin: { l: 60, r: 20, t: 20, b: 60 },
				xaxis: { ...(layout.xaxis as object), title: { text: 'X (px)', font: { size: 12, color: theme.textMuted } }, scaleanchor: 'y' },
				yaxis: { ...(layout.yaxis as object), title: { text: 'Y (px)', font: { size: 12, color: theme.textMuted } }, autorange: 'reversed' },
				showlegend: false,
			}, INTERACTIVE_CONFIG);
		}
	}

	function renderPerFov(Plotly: any, layout: any, theme: any) {
		if (fovRows.length === 0) return;

		const medCols = Object.keys(fovRows[0] || {}).filter(k => k.endsWith('_median_CTCF'));
		const medCol = medCols[0];
		if (!medCol) return;

		const fovConditions = [...new Set(fovRows.map(r => String(r['Condition'])))];
		const traces = fovConditions.map((cond, i) => {
			const vals = fovRows.filter(r => String(r['Condition']) === cond).map(r => Number(r[medCol]) || 0);
			const color = getColor(i, palette);
			return {
				type: 'box',
				name: cond,
				x: vals.map(() => cond),
				y: vals,
				width: 0.5,
				marker: { color, size: 6, opacity: 0.7 },
				line: { color, width: 1.5 },
				fillcolor: color + '30',
				boxpoints: 'all',
				jitter: 0.4,
				pointpos: 0,
				hovertemplate: `<b>${cond}</b><br>Median CTCF: %{y:.1f}<extra></extra>`,
			};
		});

		Plotly.newPlot('plotly-perfov', traces, {
			...layout,
			margin: { l: 60, r: 20, t: 20, b: 80 },
			yaxis: { ...(layout.yaxis as object), title: { text: medCol.replace('_median_CTCF', ' Median CTCF'), font: { size: 12, color: theme.textMuted } } },
			boxgap: 0.3,
			boxgroupgap: 0.15,
		}, CLEAN_CONFIG);
	}

	function renderJC1(Plotly: any, layout: any, theme: any, condCol: string, conditions: string[]) {
		const redCol = jc1RedActive;
		const greenCol = jc1GreenActive;
		if (!redCol || !greenCol || redCol === greenCol) return;

		const yLabel = logScale ? 'log₁₀(Red/Green + 1)' : 'Red / Green ratio';
		const groups: DistributionGroup[] = conditions.map((cond, i) => {
			const condRows = chartRows.filter(r => String(r[condCol]) === cond);
			let ratios = condRows
				.filter(r => (Number(r[greenCol]) || 0) > 0)
				.map(r => (Number(r[redCol]) || 0) / (Number(r[greenCol]) || 1));
			if (!showOutliers) ratios = removeOutliersIQR(ratios).filtered;
			if (excludeZeros) ratios = ratios.filter(v => v > 0);
			const vals = logScale ? ratios.map(v => Math.log10(Math.max(0, v) + 1)) : ratios;
			return { label: cond, values: vals, n: vals.length, xPos: i, color: getColor(i, palette) };
		}).filter((g) => g.values.length > 0);
		const distTraces = buildDistributionTraces(groups, distType, yLabel);

		Plotly.newPlot('plotly-jc1', distTraces, {
			...layout,
			margin: { l: 60, r: 20, t: 20, b: 80 },
			yaxis: {
				...(layout.yaxis as object),
				title: { text: distType === 'density' ? 'Density' : yLabel, font: { size: 12, color: theme.textMuted } },
				rangemode: distType !== 'density' && distType !== 'histogram' ? 'nonnegative' as const : undefined,
			},
			xaxis: {
				...(layout.xaxis as object),
				title: distType === 'density' || distType === 'histogram' ? { text: yLabel, font: { size: 12, color: theme.textMuted } } : undefined,
				tickvals: groups.map((g) => g.xPos),
				ticktext: groups.map((g) => g.label),
				range: distType === 'density' || distType === 'histogram' ? undefined : [-0.6, groups.length - 0.4],
			},
			barmode: distType === 'histogram' ? 'overlay' : undefined,
			annotations: buildDistributionAnnotations(groups, yLabel),
			shapes: distType === 'density' || distType === 'histogram' ? [] : buildDistributionBracket(groups),
			violingap: 0.35, violingroupgap: 0.15,
			boxgap: 0.3, boxgroupgap: 0.15,
		}, distType === 'histogram' ? INTERACTIVE_CONFIG : CLEAN_CONFIG);
	}

	// Re-render when tab, data, options, or marker changes
	$effect(() => {
		const _tab = activeTab;
		const _col = activeCtcfCol;
		const _bgCol = activeBgCol;
		const _bgView = bgView;
		const _len = chartRows.length;
		const _dist = distType;
		const _pal = palette;
		const _out = showOutliers;
		const _pts = showPoints;
		const _grid = showGrid;
		const _log = logScale;
		const _zeros = excludeZeros;
		const _jc1r = jc1RedActive;
		const _jc1g = jc1GreenActive;
		if (_tab !== 'table' && _tab !== 'qcsummary' && _len > 0) {
			setTimeout(() => renderChart(_tab), 50);
		}
	});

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
		if ($sessionId) await exportExcel($sessionId, exportIncludeOutliers);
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
		'results.export_rois': { activate: () => doExportRois() }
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
							onexport={doExportCsv}
						/>
					{/if}
				</section>
			{:else}
				<div class="cq-scroll video"><VideoResultsSection /></div>
			{/if}
		</DockColumn>
		<DockColumn id="right" size={380} min={280} max={640} collapsible label="Chart and summary">
			<DockStack id="right">
				<Panel id="chart" title="Chart" fill data-testid="results-chart">
					{#snippet actions()}
						<Select label="Chart" value={activeTab} options={CHART_KINDS} onchange={(v) => (activeTab = v as TabId)} data-testid="results-chart-kind" />
					{/snippet}
					<div class="chart-opts cq-chrome">
						{#if activeTab !== 'qcsummary'}
							<select class="opt" aria-label="Palette" bind:value={palette}>
								{#each Object.entries(COLOR_PALETTES) as [id, p] (id)}<option value={id}>{p.label}</option>{/each}
							</select>
							<label class="tog" title="Show grid lines"><input type="checkbox" bind:checked={showGrid} /><Grid3x3 size={12} aria-hidden="true" /></label>
						{/if}
						{#if activeTab === 'distribution' || activeTab === 'jc1'}
							<span class="seg-group" role="group" aria-label="Plot type">
								{#each [['violin', 'Violin'], ['half-violin', 'Half'], ['box', 'Box'], ['density', 'Density'], ['histogram', 'Hist']] as [k, l] (k)}
									<button type="button" class="seg-btn" aria-pressed={distType === k} onclick={() => (distType = k as ChartType)}>{l}</button>
								{/each}
							</span>
							<label class="tog"><input type="checkbox" bind:checked={showOutliers} />Outliers</label>
							{#if distType !== 'density' && distType !== 'histogram'}<label class="tog"><input type="checkbox" bind:checked={showPoints} />Points</label>{/if}
							<label class="tog" title="Exclude cells with ratio = 0"><input type="checkbox" bind:checked={excludeZeros} />No zeros</label>
							<label class="tog" title="Log₁₀(x+1) transform"><input type="checkbox" bind:checked={logScale} />Log</label>
						{/if}
						{#if activeTab === 'background'}
							{#if bgColumns.length > 1}
								<select class="opt" aria-label="Background channel" bind:value={selectedBgCol}>
									{#each bgColumns as col (col)}<option value={col}>{col.replace('_Background', '')}</option>{/each}
								</select>
							{/if}
							<span class="seg-group" role="group" aria-label="Background view">
								<button type="button" class="seg-btn" aria-pressed={bgView === 'distribution'} onclick={() => (bgView = 'distribution')}>Distribution</button>
								<button type="button" class="seg-btn" aria-pressed={bgView === 'spatial'} onclick={() => (bgView = 'spatial')}>Spatial</button>
							</span>
							{#if bgView === 'distribution'}<label class="tog"><input type="checkbox" bind:checked={showPoints} />Points</label>{/if}
						{/if}
						{#if activeTab === 'jc1'}
							<span class="cq-ctx-label">Red</span>
							<select class="opt" aria-label="JC-1 red channel" bind:value={jc1RedCol}>
								{#each ctcfColumns as col (col)}<option value={col} selected={col === jc1RedActive}>{col.replace('_CTCF', '')}</option>{/each}
							</select>
							<span class="cq-ctx-label">÷ Green</span>
							<select class="opt" aria-label="JC-1 green channel" bind:value={jc1GreenCol}>
								{#each ctcfColumns as col (col)}<option value={col} selected={col === jc1GreenActive}>{col.replace('_CTCF', '')}</option>{/each}
							</select>
						{/if}
						<ExplainButton target={{ kind: 'result', id: `results.chart.${activeTab}`, label: 'Chart' }} />
					</div>
					<div class="chart-body">
				{#if activeTab === 'distribution'}
					<ChartCard
						title="{activeCtcfCol} by condition"
						subtitle="{distType === 'violin' ? 'Violin' : distType === 'box' ? 'Box' : 'Density'} plot{logScale ? ' · log₁₀(x+1)' : ''}{excludeZeros ? ' · zeros excluded' : ''}{!showOutliers ? ' · outliers removed (IQR ×1.5)' : ''}"
						loading={chartLoading}
					empty={chartRows.length === 0 && !chartLoading}
						emptyMessage="Run quantification to see distributions"
					>
						{#snippet children()}
							<div class="chart-plot" id="plotly-distribution"></div>
						{/snippet}
					</ChartCard>

				{:else if activeTab === 'scatter'}
					<ChartCard
						title="Area vs {activeCtcfCol}"
						subtitle="Cell area vs corrected fluorescence"
						loading={chartLoading}
					empty={chartRows.length === 0 && !chartLoading}
						emptyMessage="Run quantification to see scatter plot"
					>
						{#snippet children()}
							<div class="chart-plot" id="plotly-scatter"></div>
						{/snippet}
					</ChartCard>

				{:else if activeTab === 'spatial'}
					<ChartCard
						title="Spatial {activeCtcfCol} Map"
						subtitle="Cell centroids colored by fluorescence intensity"
						loading={chartLoading}
					empty={(chartRows.length === 0 && !chartLoading) || !chartColumns.includes('x_centroid')}
						emptyMessage={!chartColumns.includes('x_centroid') ? 'Spatial data not available (centroid columns missing)' : 'Run quantification to see spatial map'}
					>
						{#snippet children()}
							<div class="chart-plot" id="plotly-spatial"></div>
						{/snippet}
					</ChartCard>

				{:else if activeTab === 'background'}
				<ChartCard
					title="Background: {activeBgCol || 'No background data'}"
					subtitle={bgView === 'distribution'
						? 'Per-cell background values by condition'
						: 'Spatial distribution of background values (RdYlBu: blue = low, red = high)'}
					loading={chartLoading}
					empty={(chartRows.length === 0 && !chartLoading) || bgColumns.length === 0}
					emptyMessage={bgColumns.length === 0 ? 'No background columns yet. Run quantification first.' : 'Run quantification to see background data'}
				>
					{#snippet children()}
						<div class="chart-plot" id="plotly-background"></div>
					{/snippet}
				</ChartCard>

				{:else if activeTab === 'qcsummary'}
					{@render qcTable()}
				{:else if activeTab === 'perfov'}
					<ChartCard
						title="Per-FOV Median CTCF"
						subtitle="Each point is one field of view"
						empty={fovRows.length === 0}
						emptyMessage="Run quantification to see per-FOV data"
					>
						{#snippet children()}
							<div class="chart-plot" id="plotly-perfov"></div>
						{/snippet}
					</ChartCard>

				{:else if activeTab === 'jc1'}
					<ChartCard
						title="JC-1 red / green ratio by condition"
						subtitle="{jc1RedActive.replace('_CTCF','')} ÷ {jc1GreenActive.replace('_CTCF','')} (mitochondrial membrane potential)"
						loading={chartLoading}
						empty={(chartRows.length === 0 && !chartLoading) || ctcfColumns.length < 2 || jc1RedActive === jc1GreenActive}
						emptyMessage={ctcfColumns.length < 2 ? 'Need at least 2 quantified channels for JC-1 ratio' : jc1RedActive === jc1GreenActive ? 'Select different channels for red and green' : 'Run quantification to see JC-1 ratio'}
					>
						{#snippet children()}
							<div class="chart-plot" id="plotly-jc1"></div>
						{/snippet}
					</ChartCard>
				{/if}
					</div>
				</Panel>
				<SummaryPanel rows={summaryRows} />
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
	.chart-body :global(.chart-plot) {
		width: 100%;
		min-height: 260px;
	}
</style>
