<!--
  Image credits for About: every bundled micrograph with its author, licence and source, plus
  the typeface. The same list is static/art/CREDITS.md.
-->
<script lang="ts">
	import { ART } from './catalog';
</script>

<section class="credits" aria-labelledby="credits-title" data-testid="image-credits">
	<h3 id="credits-title">Image credits</h3>
	<p class="lead">
		The micrographs on the start, sign-in, empty and tour screens and the sample images are public
		images used under their licences. Outlines on the screens were drawn by Cellpose (cpsam) on
		reduced copies.
	</p>
	<table>
		<thead>
			<tr><th scope="col">Image</th><th scope="col">Author</th><th scope="col">Licence</th></tr>
		</thead>
		<tbody>
			{#each ART as a (a.id)}
				<tr>
					<td><span class="title">{a.title}</span><span class="src">{a.source}</span></td>
					<td>{a.author}</td>
					<td>{a.licence}{#if a.notes}<span class="src">{a.notes}</span>{/if}</td>
				</tr>
			{/each}
			<tr>
				<td>
					<span class="title">Sample images: U2OS cells, DNA, actin and mitochondria (cpg0000-jump-pilot)</span>
					<span class="src">https://registry.opendata.aws/cellpainting-gallery/</span>
				</td>
				<td>Chandrasekaran et al. 2024; JUMP Cell Painting Consortium; Cell Painting Gallery</td>
				<td>CC0 1.0</td>
			</tr>
			<tr>
				<td><span class="title">Source Sans 3 and Source Code Pro</span></td>
				<td>Adobe</td>
				<td>SIL Open Font License 1.1</td>
			</tr>
		</tbody>
	</table>
</section>

<style>
	.credits {
		margin-top: var(--cq-s7);
		padding-top: var(--cq-s6);
		border-top: 1px solid var(--cq-line);
	}
	h3 {
		margin: 0 0 var(--cq-s3);
		color: var(--cq-ink);
		font-size: var(--cq-fs-md);
		font-weight: 600;
	}
	.lead {
		margin: 0 0 var(--cq-s5);
		color: var(--cq-muted);
		line-height: 1.45;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: var(--cq-fs-base);
	}
	th {
		height: var(--cq-h-th);
		padding: 0 var(--cq-s4) 0 0;
		color: var(--cq-muted);
		font-weight: 500;
		text-align: left;
		border-bottom: 1px solid var(--cq-line);
	}
	td {
		padding: var(--cq-s3) var(--cq-s4) var(--cq-s3) 0;
		color: var(--cq-ink);
		vertical-align: top;
		border-bottom: 1px solid var(--cq-line-2);
		user-select: text;
	}
	.title {
		display: block;
	}
	.src {
		display: block;
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-xs);
		overflow-wrap: anywhere;
	}
</style>
