<script lang="ts">
	// Test fixture: a route page with the shell's context bar and status extra rendered above it.
	import type { Component } from 'svelte';
	import { contextBar, statusExtra } from '$lib/shell/context-bar';

	let { page: Page }: { page: Component } = $props();
</script>

<div class="test-context" role="toolbar">{#if $contextBar}{@render $contextBar()}{/if}</div>
<Page />
<div class="test-status">{#if $statusExtra}{@render $statusExtra()}{/if}</div>
