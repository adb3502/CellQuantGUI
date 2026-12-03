<script lang="ts">
	// Tests only: renders the current context-bar snippet the way the shell does.
	import { contextBar } from '$lib/shell/context-bar';
</script>

<div data-testid="context-host">{#if $contextBar}{@render $contextBar()}{/if}</div>
