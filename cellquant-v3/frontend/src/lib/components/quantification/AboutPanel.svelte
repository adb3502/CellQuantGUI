<script lang="ts">
	/** Quantify's About panel: what the CTCF pipeline does (the old info card's text). */
	import Panel from '$lib/ui/Panel.svelte';
</script>

<Panel id="about" title="About" fill collapsible data-testid="quantify-about">
	<div class="cq-scroll body">
		<h3>How a cell is measured</h3>
		<p class="formula cq-mono">CTCF = IntDen − (Area × BG)</p>
		<p>
			IntDen is the summed intensity inside the cell, Area its size in pixels and BG the background per pixel.
			Background comes from one of 7 methods (Auto picks one per image). Cells more than the outlier MAD from
			their condition's median are flagged, not removed.
		</p>
		<h3>Order of the filters</h3>
		<p>
			Per image: border cells and cells failing a ticked shape filter are removed first; the area filter runs last on
			the cells that remain (skipped when fewer than 4 remain).
		</p>
		<h3>Where results go</h3>
		<p>Results appear in the Results workspace, and as files in the experiment's output folder.</p>
	</div>
</Panel>

<style>
	.body {
		padding: var(--cq-s4) var(--cq-s5);
		color: var(--cq-muted);
		line-height: 1.45;
	}
	h3 {
		margin: var(--cq-s4) 0 var(--cq-s2);
		color: var(--cq-ink);
		font-size: var(--cq-fs-base);
		font-weight: 600;
	}
	h3:first-child {
		margin-top: 0;
	}
	p {
		margin: 0 0 var(--cq-s3);
	}
	.formula {
		padding: var(--cq-s3) var(--cq-s4);
		border-radius: var(--cq-r-sm);
		background: var(--cq-p0);
		color: var(--cq-ink);
	}
</style>
