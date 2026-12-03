<script lang="ts">
	import { onMount } from 'svelte';
	import { BarChart3, FileSpreadsheet, FileText, AlertTriangle, Grid3x3 } from 'lucide-svelte';
	import { getResultsPage, getResultsSummary, getQCSummary, getChartData, exportCsv, exportExcel } from '$api/client';
	import { sessionId } from '$stores/session';
	import { resultsPage, quantSummary, qcSummary } from '$stores/quantification';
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
	let activeTab = $state<TabId>('table');
	let loading = $state(false);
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

	// Table (paginated)
	let tableColumns = $derived($resultsPage?.columns ?? []);
	let tableRows = $derived($resultsPage?.data ?? []);
	let currentPage = $derived($resultsPage?.page ?? 0);
	let totalPages = $derived($resultsPage?.total_pages ?? 0);
	let totalRows = $derived($resultsPage?.total_rows ?? 0);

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

	// Detect quality flag columns (table view)
	let flagColumns = $derived(tableColumns.filter(c =>
		c.startsWith('is_outlier_') || c === 'is_saturated' || c === 'is_dim' || c === 'low_confidence_background'
	));
	let hasFlaggedRows = $derived(tableRows.some(r =>
		flagColumns.some(c => r[c] === true)
	));

	const tabs: { id: TabId; label: string }[] = [
		{ id: 'table', label: 'Data Table' },
		{ id: 'distribution', label: 'Distribution' },
		{ id: 'scatter', label: 'Scatter' },
		{ id: 'spatial', label: 'Spatial Map' },
		{ id: 'background', label: 'Background' },
		{ id: 'qcsummary', label: 'QC Summary' },
		{ id: 'perfov', label: 'Per-FOV' },
		{ id: 'jc1', label: 'JC-1 Ratio' },
	];

	// QC Summary data
	let summaryRows = $derived($qcSummary?.summary ?? []);
	let fovRows = $derived($qcSummary?.fov_data ?? []);

	// Top scrollbar sync
	let topScrollEl: HTMLDivElement | undefined = $state();
	let topScrollInner: HTMLDivElement | undefined = $state();
	let tableContainerEl: HTMLDivElement | undefined = $state();
	let tableEl: HTMLTableElement | undefined = $state();
	let syncing = false;

	$effect(() => {
		if (tableEl && topScrollInner && tableRows.length > 0) {
			requestAnimationFrame(() => {
				if (tableEl && topScrollInner) {
					topScrollInner.style.width = tableEl.scrollWidth + 'px';
				}
			});
		}
	});

	function syncScrollFromTop() {
		if (syncing || !topScrollEl || !tableContainerEl) return;
		syncing = true;
		tableContainerEl.scrollLeft = topScrollEl.scrollLeft;
		syncing = false;
	}

	function syncScrollFromTable() {
		if (syncing || !topScrollEl || !tableContainerEl) return;
		syncing = true;
		topScrollEl.scrollLeft = tableContainerEl.scrollLeft;
		syncing = false;
	}

	onMount(() => {
		if ($sessionId) {
			if (!$resultsPage) loadPage(0);
			if (!chartData) loadChartData();
			loadSummary();
			loadQCSummary();
		}
	});

	async function loadPage(page: number) {
		if (!$sessionId) return;
		loading = true;
		try {
			$resultsPage = await getResultsPage($sessionId, page);
		} catch {
			// No results yet
		}
		loading = false;
	}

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

	function formatValue(val: unknown): string {
		if (val == null) return '--';
		if (typeof val === 'boolean') return val ? 'Yes' : 'No';
		if (typeof val === 'number') {
			if (Number.isInteger(val)) return val.toLocaleString();
			return val.toFixed(2);
		}
		return String(val);
	}

	function isFlaggedRow(row: Record<string, unknown>): boolean {
		return flagColumns.some(c => row[c] === true);
	}

	function isFlagColumn(col: string): boolean {
		return col.startsWith('is_outlier_') || col === 'is_saturated' || col === 'is_dim';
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
			{
				xref: 'x',
				yref: 'y',
				axref: 'x',
				ayref: 'y',
				x: groups[0].xPos,
				y,
				ax: groups[1].xPos,
				ay: y,
				showarrow: false,
				line: { color: theme.textMuted, width: 1 },
			},
		];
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
</script>

<div class="page-results">
	<!-- Masks edited since these results were computed: one button updates just those images. -->
	<StaleBanner kind="ctcf" sessionId={$sessionId} onupdated={() => { loadPage(0); loadChartData(); loadSummary(); loadQCSummary(); }} />

	<!-- Video recordings, if any were analysed. Renders nothing otherwise. -->
	<VideoResultsSection />

	<!-- Summary Cards -->
	{#if $quantSummary}
		<div class="summary-row">
			<div class="stat-card">
				<div class="stat-value font-mono">{$quantSummary.total_cells.toLocaleString()}</div>
				<div class="stat-label font-ui">Total Cells</div>
			</div>
			<div class="stat-card">
				<div class="stat-value font-mono">{$quantSummary.n_conditions}</div>
				<div class="stat-label font-ui">Conditions</div>
			</div>
			<div class="stat-card">
				<div class="stat-value font-mono">{$quantSummary.n_image_sets}</div>
				<div class="stat-label font-ui">Image Sets</div>
			</div>
			<div class="stat-card">
				<div class="stat-value font-mono">{totalRows.toLocaleString()}</div>
				<div class="stat-label font-ui">Data Rows</div>
			</div>
		</div>
	{/if}

	<!-- Toolbar -->
	<div class="toolbar">
		<div class="toolbar-left">
			<span class="toolbar-label font-ui">Export:</span>
			<button class="toolbar-btn font-ui" onclick={() => $sessionId && exportCsv($sessionId, exportIncludeOutliers)}>
				<FileText size={14} /> CSV
			</button>
			<button class="toolbar-btn font-ui" onclick={() => $sessionId && exportExcel($sessionId, exportIncludeOutliers)}>
				<FileSpreadsheet size={14} /> Excel
			</button>
			<label class="toolbar-check font-ui">
				<input type="checkbox" bind:checked={exportIncludeOutliers} />
				Include outliers
			</label>

			{#if effectiveCtcfColumns.length > 1}
				<span class="toolbar-sep"></span>
				<select class="toolbar-select font-ui" bind:value={selectedCtcfCol}>
					{#each effectiveCtcfColumns as col}
						<option value={col}>{col.replace('_CTCF', '')}</option>
					{/each}
				</select>
			{/if}

			{#if hasFlaggedRows && activeTab === 'table'}
				<span class="toolbar-sep"></span>
				<label class="toolbar-check font-ui">
					<input type="checkbox" bind:checked={showFlagged} />
					Show flagged
				</label>
			{/if}
		</div>

		<div class="toolbar-right">
			{#if activeTab !== 'table' && activeTab !== 'qcsummary'}
				<select class="toolbar-select palette-select font-ui" bind:value={palette}>
					{#each Object.entries(COLOR_PALETTES) as [id, p]}
						<option value={id}>
							{p.label}
						</option>
					{/each}
				</select>

				<label class="toolbar-check font-ui" title="Show grid lines">
					<input type="checkbox" bind:checked={showGrid} />
					<Grid3x3 size={13} />
				</label>
			{/if}

			{#if activeTab === 'background' && bgColumns.length > 1}
				<span class="toolbar-sep"></span>
				<select class="toolbar-select font-ui" bind:value={selectedBgCol}>
					{#each bgColumns as col}
						<option value={col}>{col.replace('_Background', '')}</option>
					{/each}
				</select>
			{/if}

			{#if activeTab === 'background'}
				<span class="toolbar-sep"></span>
				<div class="chart-type-toggle">
					<button class="toggle-btn font-ui" class:active={bgView === 'distribution'} onclick={() => bgView = 'distribution'}>Distribution</button>
					<button class="toggle-btn font-ui" class:active={bgView === 'spatial'} onclick={() => bgView = 'spatial'}>Spatial</button>
				</div>
				{#if bgView === 'distribution'}
					<label class="toolbar-check font-ui">
						<input type="checkbox" bind:checked={showPoints} />
						Points
					</label>
				{/if}
			{/if}

			{#if activeTab === 'distribution' || activeTab === 'jc1'}
				<span class="toolbar-sep"></span>
				<div class="chart-type-toggle">
					<button class="toggle-btn font-ui" class:active={distType === 'violin'} onclick={() => distType = 'violin'}>Violin</button>
					<button class="toggle-btn font-ui" class:active={distType === 'half-violin'} onclick={() => distType = 'half-violin'}>Half</button>
					<button class="toggle-btn font-ui" class:active={distType === 'box'} onclick={() => distType = 'box'}>Box</button>
					<button class="toggle-btn font-ui" class:active={distType === 'density'} onclick={() => distType = 'density'}>Density</button>
					<button class="toggle-btn font-ui" class:active={distType === 'histogram'} onclick={() => distType = 'histogram'}>Hist</button>
				</div>
				<span class="toolbar-sep"></span>
				<label class="toolbar-check font-ui">
					<input type="checkbox" bind:checked={showOutliers} />
					Outliers
				</label>
				{#if distType !== 'density' && distType !== 'histogram'}
					<label class="toolbar-check font-ui">
						<input type="checkbox" bind:checked={showPoints} />
						Points
					</label>
				{/if}
				<label class="toolbar-check font-ui" title="Exclude cells with ratio = 0">
					<input type="checkbox" bind:checked={excludeZeros} />
					No zeros
				</label>
				<label class="toolbar-check font-ui" title="Log₁₀(x+1) transform">
					<input type="checkbox" bind:checked={logScale} />
					Log
				</label>
			{/if}

			{#if activeTab === 'jc1'}
				<span class="toolbar-sep"></span>
				<span class="toolbar-label font-ui" style="color:#FF6600">Red:</span>
				<select class="toolbar-select font-ui" bind:value={jc1RedCol}>
					{#each ctcfColumns as col}
						<option value={col} selected={col === jc1RedActive}>{col.replace('_CTCF','')}</option>
					{/each}
				</select>
				<span class="toolbar-label font-ui" style="color:#00CC44">÷ Green:</span>
				<select class="toolbar-select font-ui" bind:value={jc1GreenCol}>
					{#each ctcfColumns as col}
						<option value={col} selected={col === jc1GreenActive}>{col.replace('_CTCF','')}</option>
					{/each}
				</select>
			{/if}

			{#if totalRows > 0}
				<button class="toolbar-btn font-ui" onclick={() => { loadPage(0); loadChartData(); loadSummary(); loadQCSummary(); }}>
					Refresh
				</button>
			{/if}
		</div>
	</div>

	<!-- Tab Navigation -->
	<div class="tab-bar">
		{#each tabs as tab}
			<button
				class="tab-btn font-ui"
				class:active={activeTab === tab.id}
				onclick={() => activeTab = tab.id}
			>
				{tab.label}
			</button>
		{/each}
	</div>

	<!-- Tab Content -->
	<section class="results-content">
		{#if activeTab === 'table'}
			<div class="table-scroll-top" bind:this={topScrollEl} onscroll={syncScrollFromTop}>
				<div class="table-scroll-top-inner" bind:this={topScrollInner}></div>
			</div>
			<div class="table-container" bind:this={tableContainerEl} onscroll={syncScrollFromTable}>
				{#if tableRows.length > 0}
					<table class="results-table" bind:this={tableEl}>
						<thead>
							<tr>
								{#each tableColumns as col}
									<th class="font-ui" class:flag-col={isFlagColumn(col)}>{col}</th>
								{/each}
							</tr>
						</thead>
						<tbody>
							{#each tableRows as row}
								{#if showFlagged || !isFlaggedRow(row)}
									<tr class:flagged-row={isFlaggedRow(row)}>
										{#each tableColumns as col}
											<td class="font-mono" class:flag-cell={isFlagColumn(col) && row[col] === true}>
												{formatValue(row[col])}
											</td>
										{/each}
									</tr>
								{/if}
							{/each}
						</tbody>
					</table>
					<div class="pagination">
						<button class="page-btn font-ui" disabled={currentPage <= 0 || loading} onclick={() => loadPage(currentPage - 1)}>Previous</button>
						<span class="page-info font-mono">Page {currentPage + 1} of {totalPages}</span>
						<button class="page-btn font-ui" disabled={currentPage >= totalPages - 1 || loading} onclick={() => loadPage(currentPage + 1)}>Next</button>
					</div>
				{:else}
					<div class="placeholder font-ui">
						<BarChart3 size={48} strokeWidth={1} />
						<p>Run quantification to see results</p>
					</div>
				{/if}
			</div>

		{:else if activeTab === 'distribution'}
			<ChartCard
				title="{activeCtcfCol} by Condition"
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
			emptyMessage={bgColumns.length === 0 ? 'No background columns found — run quantification first' : 'Run quantification to see background data'}
		>
			{#snippet children()}
				<div class="chart-plot" id="plotly-background"></div>
			{/snippet}
		</ChartCard>

	{:else if activeTab === 'qcsummary'}
			<div class="table-container">
				{#if summaryRows.length > 0}
					<table class="results-table">
						<thead>
							<tr>
								<th class="font-ui">Condition</th>
								<th class="font-ui">Marker</th>
								<th class="font-ui">N Cells</th>
								<th class="font-ui">N FOVs</th>
								<th class="font-ui">Mean (FOV Medians)</th>
								<th class="font-ui">SD</th>
								<th class="font-ui">CV%</th>
								<th class="font-ui">SEM</th>
							</tr>
						</thead>
						<tbody>
							{#each summaryRows as row}
								<tr>
									<td class="font-mono">{row['Condition']}</td>
									<td class="font-mono">{row['Marker']}</td>
									<td class="font-mono">{formatValue(row['N_cells'])}</td>
									<td class="font-mono">{formatValue(row['N_FOVs'])}</td>
									<td class="font-mono">{formatValue(row['mean_of_fov_medians'])}</td>
									<td class="font-mono">{formatValue(row['sd_of_fov_medians'])}</td>
									<td class="font-mono">{formatValue(row['cv_percent'])}</td>
									<td class="font-mono">{formatValue(row['sem'])}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				{:else}
					<div class="placeholder font-ui">
						<BarChart3 size={48} strokeWidth={1} />
						<p>Hierarchical summary (Cells &rarr; FOVs &rarr; Conditions)</p>
						<p class="hint">Run quantification to generate QC summary</p>
					</div>
				{/if}
			</div>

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
				title="JC-1 Red / Green Ratio by Condition"
				subtitle="{jc1RedActive.replace('_CTCF','')} ÷ {jc1GreenActive.replace('_CTCF','')} — mitochondrial membrane potential indicator"
				loading={chartLoading}
				empty={(chartRows.length === 0 && !chartLoading) || ctcfColumns.length < 2 || jc1RedActive === jc1GreenActive}
				emptyMessage={ctcfColumns.length < 2 ? 'Need at least 2 quantified channels for JC-1 ratio' : jc1RedActive === jc1GreenActive ? 'Select different channels for red and green' : 'Run quantification to see JC-1 ratio'}
			>
				{#snippet children()}
					<div class="chart-plot" id="plotly-jc1"></div>
				{/snippet}
			</ChartCard>
		{/if}
	</section>
</div>

<style>
	.page-results {
		display: flex;
		flex-direction: column;
		gap: 12px;
	}

	/* ── Summary cards ──────────────────────────────── */

	.summary-row {
		display: grid;
		grid-template-columns: repeat(4, 1fr);
		gap: 12px;
	}

	:global(.dark) .summary-row {
		gap: 1px;
		background: var(--border);
		border-radius: var(--radius-lg);
		overflow: hidden;
	}

	:global(.dark) .summary-row .stat-card {
		border: none;
		border-radius: 0;
	}

	.stat-value {
		font-size: 28px;
		font-weight: 500;
		color: var(--accent);
		line-height: 1.2;
	}

	:global(.dark) .stat-value {
		color: var(--text);
		font-size: 26px;
	}

	.stat-label {
		font-size: 11px;
		color: var(--text-muted);
		text-transform: uppercase;
		letter-spacing: 0.04em;
		margin-top: 4px;
	}

	/* ── Toolbar ────────────────────────────────────── */

	.toolbar {
		display: flex;
		align-items: center;
		justify-content: space-between;
		flex-wrap: wrap;
		gap: 8px;
	}

	.toolbar-left,
	.toolbar-right {
		display: flex;
		align-items: center;
		gap: 6px;
		flex-wrap: wrap;
	}

	.toolbar-label {
		font-size: 12px;
		color: var(--text-muted);
		font-weight: 500;
	}

	.toolbar-btn {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		padding: 5px 12px;
		background: var(--bg-elevated);
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		color: var(--text-muted);
		font-size: 12px;
		font-weight: 500;
		cursor: pointer;
		transition: all 0.15s ease;
	}

	.toolbar-btn:hover {
		border-color: var(--accent);
		color: var(--accent);
	}

	.toolbar-select {
		padding: 4px 8px;
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		color: var(--text);
		font-size: 12px;
		cursor: pointer;
	}

	.toolbar-select:focus {
		border-color: var(--accent);
		outline: none;
	}

	.palette-select {
		color: var(--accent);
		font-weight: 600;
	}

	.toolbar-check {
		display: flex;
		align-items: center;
		gap: 4px;
		font-size: 11px;
		color: var(--text-muted);
		cursor: pointer;
		white-space: nowrap;
	}

	.toolbar-check input {
		accent-color: var(--accent);
		width: 13px;
		height: 13px;
	}

	.toolbar-sep {
		width: 1px;
		height: 18px;
		background: var(--border);
		margin: 0 2px;
	}

	.toolbar-check {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		font-size: 12px;
		color: var(--text-muted);
		cursor: pointer;
		user-select: none;
		margin-left: 4px;
	}

	.toolbar-check input {
		cursor: pointer;
		accent-color: var(--accent);
	}

	/* ── Chart type toggle ──────────────────────────── */

	.chart-type-toggle {
		display: flex;
		gap: 1px;
		background: var(--border);
		border-radius: var(--radius-sm);
		overflow: hidden;
	}

	.toggle-btn {
		padding: 4px 12px;
		background: var(--bg-elevated);
		border: none;
		font-size: 11px;
		font-weight: 500;
		color: var(--text-muted);
		cursor: pointer;
		transition: all 0.15s ease;
	}

	.toggle-btn:hover {
		color: var(--text);
	}

	.toggle-btn.active {
		background: var(--accent);
		color: white;
	}

	:global(.dark) .toggle-btn.active {
		color: #000;
	}

	/* ── Tabs ───────────────────────────────────────── */

	.tab-bar {
		display: flex;
		gap: 0;
		border-bottom: 1px solid var(--border);
		overflow-x: auto;
	}

	.tab-btn {
		padding: 10px 18px;
		background: transparent;
		border: none;
		border-bottom: 2px solid transparent;
		color: var(--text-muted);
		font-size: 13px;
		font-weight: 400;
		cursor: pointer;
		transition: all 0.15s ease;
		white-space: nowrap;
	}

	.tab-btn:hover { color: var(--text); }

	.tab-btn.active {
		color: var(--accent);
		font-weight: 600;
		border-bottom-color: var(--accent);
	}

	/* ── Content area ───────────────────────────────── */

	.results-content {
		background: var(--bg-elevated);
		border: 1px solid var(--border);
		border-radius: var(--radius-lg);
		box-shadow: var(--shadow-card);
		transition: var(--transition-theme);
		min-height: 400px;
	}

	:global(.dark) .results-content {
		box-shadow: none;
	}

	/* ── Chart plot area ────────────────────────────── */

	.chart-plot {
		width: 100%;
		min-height: 440px;
	}

	/* Hide plotly modebar by default, show on hover */
	.results-content :global(.modebar) {
		opacity: 0;
		transition: opacity 0.2s ease;
	}

	.results-content:hover :global(.modebar) {
		opacity: 1;
	}

	.results-content :global(.modebar-btn) {
		font-size: 14px !important;
	}

	/* ── Table ──────────────────────────────────────── */

	.table-scroll-top {
		overflow-x: auto;
		overflow-y: hidden;
	}

	.table-scroll-top-inner {
		height: 1px;
	}

	.table-container {
		overflow-x: auto;
	}

	.results-table {
		width: 100%;
		border-collapse: collapse;
	}

	.results-table thead th {
		background: linear-gradient(180deg, var(--accent), #5a4a84);
		color: white;
		font-size: 11px;
		font-weight: 700;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		padding: 10px 12px;
		text-align: left;
		position: sticky;
		top: 0;
		white-space: nowrap;
	}

	.results-table thead th.flag-col {
		background: linear-gradient(180deg, #b44, #844);
	}

	:global(.dark) .results-table thead th {
		background: var(--bg);
		color: var(--text-muted);
		font-weight: 500;
		border-bottom: 1px solid var(--border);
	}

	:global(.dark) .results-table thead th.flag-col {
		background: var(--bg);
		color: #f88;
	}

	.results-table tbody td {
		padding: 8px 12px;
		font-size: 12px;
		border-bottom: 1px solid var(--border);
		color: var(--text);
		white-space: nowrap;
	}

	.results-table tbody td.flag-cell {
		background: rgba(255, 60, 60, 0.15);
		color: #e44;
		font-weight: 600;
	}

	.results-table tbody tr.flagged-row td:first-child {
		border-left: 3px solid #e44;
	}

	.results-table tbody tr:nth-child(even) td {
		background: rgba(0, 0, 0, 0.02);
	}

	:global(.dark) .results-table tbody tr:nth-child(even) td {
		background: rgba(255, 255, 255, 0.02);
	}

	.results-table tbody tr:hover td {
		background: var(--accent-soft);
	}

	/* ── Pagination ─────────────────────────────────── */

	.pagination {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 16px;
		padding: 14px;
		border-top: 1px solid var(--border);
	}

	.page-btn {
		padding: 5px 14px;
		background: var(--bg);
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		color: var(--text);
		font-size: 12px;
		font-weight: 500;
		cursor: pointer;
		transition: all 0.15s ease;
	}

	.page-btn:hover:not(:disabled) {
		border-color: var(--accent);
		color: var(--accent);
	}

	.page-btn:disabled {
		opacity: 0.4;
		cursor: not-allowed;
	}

	.page-info {
		font-size: 12px;
		color: var(--text-muted);
	}

	/* ── Placeholder ────────────────────────────────── */

	.placeholder {
		text-align: center;
		color: var(--text-faint);
		padding: 80px 0;
	}

	.placeholder p {
		margin-top: 12px;
		font-size: 13px;
	}

	.placeholder .hint {
		font-size: 11px;
		margin-top: 4px;
	}
</style>
