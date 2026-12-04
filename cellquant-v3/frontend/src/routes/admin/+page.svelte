<script lang="ts">
	import { countOf } from '$lib/ui/number';
	import { onMount } from 'svelte';
	import {
		adminListUsers,
		adminPatchUser,
		adminDeleteUser,
		adminGetActivity,
		apiErrorMessage,
		registerUser,
		type AdminUser
	} from '$api/client';
	import { isAdmin, authUser } from '$stores/auth';
	import { showToast } from '$stores/toast';
	import { goto } from '$app/navigation';
	import { Users, Activity, Plus, Trash2, RefreshCw, Filter } from 'lucide-svelte';
	import Workspace from '$lib/shell/Workspace.svelte';
	import WorkspaceDock from '$lib/shell/WorkspaceDock.svelte';
	import { useContextBar } from '$lib/shell/context-bar';
	import { registerCommands } from '$lib/shell/commands';
	import DockColumn from '$lib/ui/DockColumn.svelte';
	import DockStack from '$lib/ui/DockStack.svelte';
	import AdminAISection from '$lib/components/ai/AdminAISection.svelte';
	import { useControls } from '$lib/shell/controls';
	import Panel from '$lib/ui/Panel.svelte';
	import PanelState from '$lib/ui/PanelState.svelte';
	import KeyValue from '$lib/ui/KeyValue.svelte';
	import KVRow from '$lib/ui/KVRow.svelte';
	import Select from '$lib/ui/Select.svelte';
	import Switch from '$lib/ui/Switch.svelte';
	import Button from '$lib/ui/Button.svelte';
	import IconButton from '$lib/ui/IconButton.svelte';
	import VirtualTable, { type Column } from '$lib/ui/VirtualTable.svelte';
	import { arraySource, pagedSource, type Row } from '$lib/ui/sources';
	import ConfirmDialog from '$lib/components/ui/ConfirmDialog.svelte';
	import CtxItem from '$lib/components/workspace/CtxItem.svelte';
	import TextField from '$lib/components/workspace/TextField.svelte';

	// ── Tab state ────────────────────────────────────────────────────
	let activeTab = $state<'users' | 'activity'>('users');

	// ── Users ────────────────────────────────────────────────────────
	let users = $state<AdminUser[]>([]);
	let usersLoading = $state(true);
	let usersError = $state('');
	let selectedId = $state<number | null>(null);
	const selected = $derived(users.find((u) => u.id === selectedId) ?? null);

	// New user form
	let showNewUser = $state(false);
	let newUsername = $state('');
	let newEmail = $state('');
	let newPassword = $state('');
	let newRole = $state<'user' | 'admin'>('user');
	let newUserError = $state('');
	let newUserSaving = $state(false);

	// Delete confirmation (the safe choice, Cancel, has focus)
	let pendingDelete = $state<AdminUser | null>(null);

	// ── Activity ─────────────────────────────────────────────────────
	const ACTIVITY_PER_PAGE = 50;
	let activityFilter = $state('');
	let activityUser = $state('');
	/** The filter the table shows (applied with Filter or Enter, as before). */
	let applied = $state<{ action: string; user: string; n: number }>({ action: '', user: '', n: 0 });
	let activityTotal = $state<number | null>(null);

	// ── Init ─────────────────────────────────────────────────────────
	onMount(() => {
		if (!$isAdmin) {
			goto('/experiment');
			return;
		}
		void loadUsers();
		return registerCommands([
			{ id: 'admin.new-user', title: 'New user…', group: 'File', run: openNewUser, enabled: () => $isAdmin }
		]);
	});

	// "Take me there" for the assistant's settings (kb control admin.ai): a section, not a value.
	useControls({
		'admin.ai': {
			element: () => document.querySelector<HTMLElement>('[data-slot="admin-ai"] select, [data-slot="admin-ai"] input'),
			focus: () => {
				if (activeTab !== 'users') activeTab = 'users';
				const el = document.querySelector<HTMLElement>('[data-slot="admin-ai"] input, [data-slot="admin-ai"] select');
				el?.scrollIntoView?.({ block: 'center' });
				el?.focus();
			}
		}
	});

	async function loadUsers() {
		usersLoading = true;
		usersError = '';
		try {
			users = await adminListUsers();
		} catch {
			usersError = 'Failed to load users';
		} finally {
			usersLoading = false;
		}
	}

	function applyActivityFilter() {
		applied = { action: activityFilter.trim(), user: activityUser, n: applied.n + 1 };
	}

	async function act(what: string, run: () => Promise<unknown>) {
		try {
			await run();
		} catch (e) {
			showToast(apiErrorMessage(e, `Could not ${what}`), 'error');
		}
		await loadUsers();
	}

	function toggleActive(user: AdminUser) {
		return act('change the account status', () => adminPatchUser(user.id, { is_active: !user.is_active }));
	}

	function setRole(user: AdminUser, role: string) {
		if (role === user.role) return;
		return act('change the role', () => adminPatchUser(user.id, { role }));
	}

	function removeUser(user: AdminUser) {
		pendingDelete = user;
	}

	async function confirmDelete() {
		const user = pendingDelete;
		pendingDelete = null;
		if (!user) return;
		await act('delete the user', () => adminDeleteUser(user.id));
		if (selectedId === user.id) selectedId = null;
	}

	function openNewUser() {
		activeTab = 'users';
		showNewUser = true;
		selectedId = null;
		setTimeout(() => document.getElementById('nu-username')?.focus(), 0);
	}

	async function createUser(e: Event) {
		e.preventDefault();
		newUserError = '';
		newUserSaving = true;
		try {
			await registerUser(newUsername, newEmail, newPassword, newRole);
			newUsername = '';
			newEmail = '';
			newPassword = '';
			newRole = 'user';
			showNewUser = false;
			await loadUsers();
		} catch (err: unknown) {
			newUserError = err instanceof Error ? err.message : 'Failed to create user';
			if (newUserError.includes('409')) newUserError = 'Username already exists';
		} finally {
			newUserSaving = false;
		}
	}

	function fmtDate(iso: unknown) {
		if (!iso || typeof iso !== 'string') return '—';
		return new Date(iso).toLocaleString(undefined, {
			year: 'numeric', month: 'short', day: 'numeric',
			hour: '2-digit', minute: '2-digit'
		});
	}

	function fmtDetail(json: unknown) {
		if (typeof json !== 'string') return '';
		try {
			const obj = JSON.parse(json);
			if (Object.keys(obj).length === 0) return '';
			return Object.entries(obj)
				.map(([k, v]) => `${k}: ${v}`)
				.join(' · ');
		} catch {
			return json;
		}
	}

	// ── Tables ───────────────────────────────────────────────────────
	const userColumns: Column[] = [
		{ id: 'username', label: 'Username', width: 140, mono: true },
		{ id: 'email', label: 'Email', width: 200 },
		{ id: 'role', label: 'Role', width: 70, tag: (v) => ({ tone: v === 'admin' ? 'accent' : 'muted', text: String(v) }) },
		{ id: 'is_active', label: 'Status', width: 76, tag: (v) => (v ? null : { tone: 'bad', text: 'Inactive' }) },
		{ id: 'created_at', label: 'Created', width: 150, mono: true, format: fmtDate },
		{ id: 'last_login', label: 'Last login', width: 150, mono: true, format: fmtDate }
	];
	const userSource = $derived(arraySource(users as unknown as Row[], { keyOf: (r) => r.id as number }));
	const userSelection = $derived(new Set(users.flatMap((u, i) => (u.id === selectedId ? [i] : []))));

	const activityColumns: Column[] = [
		{ id: 'timestamp', label: 'Time', width: 150, mono: true, format: fmtDate },
		{ id: 'username', label: 'User', width: 120, mono: true },
		{ id: 'action', label: 'Action', width: 150, mono: true },
		{ id: 'resource', label: 'Resource', width: 180, mono: true },
		{ id: 'detail_json', label: 'Detail', width: 320, format: fmtDetail },
		{ id: 'ip_address', label: 'IP', width: 110, mono: true, format: (v) => (v ? String(v) : '—') }
	];

	// Every page of the existing endpoint, fetched as the table scrolls (was Prev / Next).
	const activitySource = $derived.by(() => {
		const { action, user, n } = applied;
		return pagedSource(
			async (page, perPage) => {
				const res = await adminGetActivity({
					page: page + 1,
					per_page: perPage,
					action: action || undefined,
					user_id: user ? Number(user) : undefined
				});
				activityTotal = res.total;
				return { rows: res.data as unknown as Row[], total: res.total, version: `${n}|${res.total}` };
			},
			{ perPage: ACTIVITY_PER_PAGE, keyOf: (r) => r.id as number }
		);
	});

	const userOptions = $derived([{ value: '', label: 'All users' }, ...users.map((u) => ({ value: String(u.id), label: u.username }))]);
	const roleOptions = [
		{ value: 'user', label: 'User' },
		{ value: 'admin', label: 'Admin' }
	];

	function tabKey(e: KeyboardEvent) {
		if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
		e.preventDefault();
		activeTab = activeTab === 'users' ? 'activity' : 'users';
		setTimeout(() => document.getElementById(`admin-tab-${activeTab}`)?.focus(), 0);
	}

	useContextBar(contextBar);
</script>

<svelte:head>
	<title>CellQuant — Admin</title>
</svelte:head>

{#snippet contextBar()}
	{#if activeTab === 'users'}
		<span class="ctx-count">{countOf(users.length, 'user')}</span>
		<span class="ctx-spacer"></span>
		<Button icon={RefreshCw} onclick={loadUsers}>Refresh</Button>
		<!-- One primary action: while the new-user form is open, its Create user is the primary. -->
		<Button variant={showNewUser ? 'default' : 'primary'} icon={Plus} onclick={openNewUser} data-testid="admin-new-user">New user…</Button>
	{:else}
		<CtxItem label="User">
			<Select label="Filter by user" value={activityUser} options={userOptions} onchange={(v) => (activityUser = v)} />
		</CtxItem>
		<CtxItem label="Action">
			<TextField
				label="Filter by action"
				placeholder="Filter by action…"
				value={activityFilter}
				oninput={(v) => (activityFilter = v)}
				onkeydown={(e) => e.key === 'Enter' && applyActivityFilter()}
				data-testid="admin-activity-filter"
			/>
		</CtxItem>
		<Button icon={Filter} onclick={applyActivityFilter}>Filter</Button>
		{#if activityTotal !== null}<span class="ctx-count">{activityTotal} entries</span>{/if}
		<span class="ctx-spacer"></span>
		<Button icon={RefreshCw} onclick={applyActivityFilter}>Refresh</Button>
	{/if}
{/snippet}

<Workspace id="admin">
	<div class="doc-tabs" role="tablist" aria-label="Administration">
		<button
			id="admin-tab-users"
			role="tab"
			class="doc-tab"
			aria-selected={activeTab === 'users'}
			aria-controls="admin-panel"
			tabindex={activeTab === 'users' ? 0 : -1}
			onclick={() => (activeTab = 'users')}
			onkeydown={tabKey}
		><Users size={12} aria-hidden="true" />Users</button>
		<button
			id="admin-tab-activity"
			role="tab"
			class="doc-tab"
			aria-selected={activeTab === 'activity'}
			aria-controls="admin-panel"
			tabindex={activeTab === 'activity' ? 0 : -1}
			onclick={() => (activeTab = 'activity')}
			onkeydown={tabKey}
		><Activity size={12} aria-hidden="true" />Activity</button>
	</div>
	<div class="tab-body" id="admin-panel" role="tabpanel" aria-labelledby="admin-tab-{activeTab}">
		{#if activeTab === 'users'}
			<WorkspaceDock id="admin" sides={['inspector']}>
				<DockColumn id="centre" fill label="Users">
					<DockStack id="centre">
					<Panel id="users" title="Users" fill meta={countOf(users.length, 'user')} data-testid="admin-users">
						<PanelState
							state={usersError ? 'error' : usersLoading && users.length === 0 ? 'loading' : 'ready'}
							error={usersError}
							onretry={loadUsers}
						>
							<VirtualTable
								id="admin.users"
								label="Users"
								columns={userColumns}
								source={userSource}
								selection={userSelection}
								onselect={(_s, active) => {
									selectedId = users[active]?.id ?? null;
									showNewUser = false;
								}}
								data-testid="admin-users-table"
							/>
						</PanelState>
					</Panel>
					<Panel id="admin-ai" title="AI assistant" size={320} min={120} collapsible data-testid="admin-ai">
						<div class="slot" data-slot="admin-ai" data-cq-control="admin.ai">
							{#if $isAdmin}<AdminAISection />{/if}
						</div>
					</Panel>
					</DockStack>
				</DockColumn>
				<DockColumn id="inspector" size={300} min={260} max={420} collapsible label="Inspector">
					<Panel id="inspector" title={showNewUser ? 'New user' : 'Inspector'} meta={selected && !showNewUser ? selected.username : undefined} data-testid="admin-inspector">
						<div class="inspector">
							{#if showNewUser}
								<form class="new-user" onsubmit={createUser}>
									{#if newUserError}<p class="form-error" role="alert">{newUserError}</p>{/if}
									<KeyValue>
										<KVRow key="Username"><input id="nu-username" class="field" type="text" bind:value={newUsername} required autocomplete="off" /></KVRow>
										<KVRow key="Email"><input id="nu-email" class="field" type="email" bind:value={newEmail} required autocomplete="off" /></KVRow>
										<KVRow key="Password"><input id="nu-pass" class="field" type="password" bind:value={newPassword} required minlength="6" autocomplete="new-password" /></KVRow>
										<KVRow key="Role">
											<Select id="nu-role" label="Role" value={newRole} options={roleOptions} onchange={(v) => (newRole = v as 'user' | 'admin')} />
										</KVRow>
									</KeyValue>
									<div class="actions">
										<Button type="button" variant="ghost" onclick={() => (showNewUser = false)}>Cancel</Button>
										<Button type="submit" variant="primary" disabled={newUserSaving}>{newUserSaving ? 'Creating…' : 'Create user'}</Button>
									</div>
								</form>
							{:else if selected}
								<KeyValue>
									<KVRow key="Username" mono>{selected.username}</KVRow>
									<KVRow key="Email">{selected.email}</KVRow>
									<KVRow key="Role">
										<Select label="Role of {selected.username}" value={selected.role} options={roleOptions} onchange={(v) => setRole(selected, v)} />
									</KVRow>
									<KVRow key="Active">
										<Switch label={selected.is_active ? 'Active' : 'Inactive'} checked={selected.is_active} onchange={() => toggleActive(selected)} />
									</KVRow>
									<KVRow key="Created" mono>{fmtDate(selected.created_at)}</KVRow>
									<KVRow key="Last login" mono>{fmtDate(selected.last_login)}</KVRow>
								</KeyValue>
								<div class="actions">
									<Button
										variant="danger"
										icon={Trash2}
										onclick={() => removeUser(selected)}
										disabled={selected.username === $authUser?.username}
										title={selected.username === $authUser?.username ? 'You cannot delete your own account' : undefined}
										data-testid="admin-delete-user"
									>Delete user…</Button>
								</div>
							{:else}
								<p class="hint">Select a user to change their role or status, or add a new user.</p>
								<div class="actions start"><Button icon={Plus} onclick={openNewUser}>New user…</Button></div>
							{/if}
						</div>
					</Panel>
				</DockColumn>
			</WorkspaceDock>
		{:else}
			<div class="activity">
				<Panel id="activity" title="Activity" meta={activityTotal !== null ? `${activityTotal} entries` : undefined} data-testid="admin-activity">
					{#key activitySource}
						<VirtualTable id="admin.activity" label="Activity" columns={activityColumns} source={activitySource} data-testid="admin-activity-table">
							{#snippet empty()}<p class="hint">No activity matches this filter.</p>{/snippet}
						</VirtualTable>
					{/key}
				</Panel>
			</div>
		{/if}
	</div>
</Workspace>

<ConfirmDialog
	open={pendingDelete !== null}
	title="Delete user?"
	message={pendingDelete ? `Delete user "${pendingDelete.username}"? This cannot be undone.` : ''}
	actions={[
		{ label: 'Cancel', variant: 'secondary', onclick: () => (pendingDelete = null) },
		{ label: 'Delete user', variant: 'danger', onclick: confirmDelete }
	]}
/>

<style>
	.ctx-count {
		color: var(--cq-faint-aa);
		font-family: var(--cq-font-mono);
		font-size: var(--cq-fs-mono);
		flex: none;
	}
	.ctx-spacer {
		flex: 1;
	}
	.doc-tabs {
		display: flex;
		align-items: flex-end;
		gap: 1px;
		height: var(--cq-h-doc);
		padding: 0 4px;
		background: var(--cq-p0);
		border-bottom: 1px solid var(--cq-gutter);
		flex: none;
	}
	.doc-tab {
		display: inline-flex;
		align-items: center;
		gap: 5px;
		height: 24px;
		padding: 0 12px;
		border: 0;
		border-radius: var(--cq-r-md) var(--cq-r-md) 0 0;
		background: var(--cq-p1);
		color: var(--cq-muted);
		font-size: var(--cq-fs-base);
		cursor: default;
		user-select: none;
	}
	.doc-tab[aria-selected='true'] {
		background: var(--cq-bg);
		color: var(--cq-ink);
		font-weight: 500;
	}
	.doc-tab:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: -2px;
	}
	.tab-body {
		flex: 1;
		min-height: 0;
		display: flex;
		flex-direction: column;
	}
	.activity {
		flex: 1;
		min-height: 0;
		display: flex;
		flex-direction: column;
		background: var(--cq-gutter);
	}
	.inspector {
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
	.field {
		width: 100%;
		height: var(--cq-h-control);
		padding: 0 7px;
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
		background: var(--cq-p0);
		color: var(--cq-ink);
		font-size: var(--cq-fs-base);
		color-scheme: dark;
	}
	.field:focus-visible {
		outline: 2px solid var(--cq-sel);
		outline-offset: 1px;
	}
	.actions {
		display: flex;
		justify-content: flex-end;
		gap: var(--cq-s3);
		padding: var(--cq-s4) 8px;
	}
	.actions.start {
		justify-content: flex-start;
	}
	.hint {
		margin: 0;
		padding: var(--cq-s5) 8px;
		color: var(--cq-faint-aa);
	}
	.form-error {
		margin: var(--cq-s4) 8px 0;
		color: var(--cq-bad);
	}
	/* The panel header already says "AI assistant": keep the section's heading for screen readers only. */
	.slot :global(#ai-admin-title) {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip-path: inset(50%);
		white-space: nowrap;
	}
	.slot {
		display: flex;
		flex-direction: column;
		flex: 1;
		min-height: 0;
		overflow: auto;
	}
</style>
