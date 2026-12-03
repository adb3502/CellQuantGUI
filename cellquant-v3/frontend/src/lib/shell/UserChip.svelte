<script lang="ts">
	// The title bar's user chip: initials plus the login, opening Switch user and Sign out
	// (the Phase 1 UserMenu behaviour, restyled).
	import UserMenu from '$components/layout/UserMenu.svelte';
	import { authUser } from '$stores/auth';
</script>

{#if $authUser}
	<UserMenu />
{/if}
