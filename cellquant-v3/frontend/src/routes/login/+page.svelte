<script lang="ts">
	import { goto } from '$app/navigation';
	import { login, getMe, getSetupStatus, setupAdmin, importDb, apiErrorMessage } from '$api/client';
	import { setToken, clearAuth, authUser } from '$stores/auth';
	import { engine, isDesktop } from '$api/base';
	import { pickFile } from '$lib/desktop';
	import { markShell } from '$lib/shell/perf';

	const MIN_PASSWORD = 8;

	let username = $state('');
	let email = $state('');
	let password = $state('');
	let confirm = $state('');
	let remember = $state(false);
	let error = $state('');
	let notice = $state('');
	let submitting = $state(false);
	let importing = $state(false);
	// Signed in, but "Stay signed in" could not be saved: tell the person before continuing.
	let notRemembered = $state(false);

	// Asked once the engine is Ready; until then the sign-in form is shown with
	// its button disabled.
	let needsSetup = $state(false);
	let statusChecked = $state(false);
	let statusFailed = $state(false);
	let asked = false;

	const desktop = isDesktop();
	let ready = $derived($engine.state === 'Ready');

	// The form is usable once the engine is Ready and the setup check has answered.
	let usableMarked = false;
	$effect(() => {
		if (usableMarked || !ready || !statusChecked) return;
		usableMarked = true;
		markShell('login-usable');
	});

	$effect(() => {
		if (!ready || asked) return;
		asked = true;
		void refreshSetupStatus();
	});

	async function refreshSetupStatus() {
		statusFailed = false;
		try {
			needsSetup = (await getSetupStatus()).needs_setup;
			statusChecked = true;
		} catch {
			// Cannot tell whether accounts exist: keep Sign in disabled and offer a retry.
			statusFailed = true;
		}
	}

	/** Signed in as the person the token belongs to, then into the app. */
	async function enter(token: string, name: string, keep: boolean) {
		const remembered = await setToken(token, { remember: keep, username: name });
		try {
			authUser.set(await getMe());
		} catch (err) {
			await clearAuth().catch(() => {}); // keep the original error
			throw err;
		}
		if (keep && !remembered) {
			notRemembered = true;
			return;
		}
		goto('/experiment');
	}

	async function handleSignIn(e: Event) {
		e.preventDefault();
		error = '';
		notice = '';
		submitting = true;
		try {
			const result = await login(username, password, desktop && remember);
			await enter(result.access_token, result.username ?? username, desktop && remember);
		} catch (err: unknown) {
			error =
				(err as { status?: number })?.status === 401
					? 'Invalid username or password'
					: apiErrorMessage(err, 'Login failed');
		} finally {
			submitting = false;
		}
	}

	async function handleSetup(e: Event) {
		e.preventDefault();
		error = '';
		notice = '';
		if (password.length < MIN_PASSWORD) {
			error = `The password must be at least ${MIN_PASSWORD} characters.`;
			return;
		}
		if (password !== confirm) {
			error = 'The passwords do not match.';
			return;
		}
		submitting = true;
		try {
			const result = await setupAdmin(username, email, password);
			await enter(result.access_token, result.username ?? username, false);
		} catch (err: unknown) {
			error = apiErrorMessage(err, 'Could not create the account');
			// The account may exist now (e.g. sign-in after it failed): show the right form.
			void refreshSetupStatus();
		} finally {
			submitting = false;
		}
	}

	const plural = (n: number, one: string) => `${n} ${one}${n === 1 ? '' : 's'}`;

	async function handleImport() {
		error = '';
		notice = '';
		importing = true;
		try {
			const path = await pickFile({
				title: 'Choose the previous CellQuant database',
				filters: [{ name: 'CellQuant database', extensions: ['db'] }]
			});
			if (!path) return;
			const done = await importDb(path);
			notice = `Imported ${plural(done.users, 'user')}, ${plural(done.projects, 'project')}`;
			password = '';
			confirm = '';
			await refreshSetupStatus();
		} catch (err: unknown) {
			error = apiErrorMessage(err, 'Could not import that file');
		} finally {
			importing = false;
		}
	}
</script>

<svelte:head>
	<title>CellQuant — Sign In</title>
</svelte:head>

<div class="login-page">
	<div class="login-card">
		<div class="login-brand">
			<svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
				<circle cx="12" cy="12" r="9.5" fill="none" stroke="currentColor" stroke-width="2" />
				<ellipse cx="11" cy="12.5" rx="4" ry="3.2" fill="currentColor" />
			</svg>
			<h1 class="brand-title">CellQuant</h1>
		</div>

		{#if needsSetup}
			<form class="login-form" onsubmit={handleSetup}>
				<h2 class="form-title">Create the administrator account</h2>
				{#if notice}
					<div class="login-notice" role="status">{notice}</div>
				{/if}
				{#if error}
					<div class="login-error" role="alert">{error}</div>
				{/if}

				<div class="field">
					<label class="field-label" for="username">Username</label>
					<input
						id="username"
						class="field-input"
						type="text"
						bind:value={username}
						autocomplete="username"
						required
						disabled={submitting}
						placeholder="Choose a username"
					/>
				</div>

				<div class="field">
					<label class="field-label" for="email">Email</label>
					<input
						id="email"
						class="field-input"
						type="email"
						bind:value={email}
						autocomplete="email"
						required
						disabled={submitting}
						placeholder="you@example.org"
					/>
				</div>

				<div class="field">
					<label class="field-label" for="password">Password</label>
					<input
						id="password"
						class="field-input"
						type="password"
						bind:value={password}
						autocomplete="new-password"
						required
						disabled={submitting}
						placeholder="At least {MIN_PASSWORD} characters"
					/>
				</div>

				<div class="field">
					<label class="field-label" for="confirm">Confirm password</label>
					<input
						id="confirm"
						class="field-input"
						type="password"
						bind:value={confirm}
						autocomplete="new-password"
						required
						disabled={submitting}
						placeholder="Repeat the password"
					/>
				</div>

				<button class="login-btn" type="submit" disabled={submitting || !ready}>
					{submitting ? 'Creating…' : 'Create account'}
				</button>

				{#if desktop}
					<button
						class="link-btn"
						type="button"
						onclick={handleImport}
						disabled={submitting || importing || !ready}
					>
						{importing ? 'Importing…' : 'Import accounts from the previous CellQuant…'}
					</button>
				{/if}
			</form>
		{:else}
			{#if notRemembered}
				<div class="login-form">
					<div class="login-error" role="alert">
						You are signed in, but this sign-in could not be remembered on this Windows account.
						You will need to sign in again next time.
					</div>
					<button class="login-btn" type="button" onclick={() => goto('/experiment')}>
						Continue
					</button>
				</div>
			{:else}
			<form class="login-form" onsubmit={handleSignIn} aria-busy={!ready}>
				<h2 class="form-title">Sign in</h2>
				{#if notice}
					<div class="login-notice" role="status">{notice}</div>
				{/if}
				{#if error}
					<div class="login-error" role="alert">{error}</div>
				{/if}

				<div class="field">
					<label class="field-label" for="username">Username</label>
					<input
						id="username"
						class="field-input"
						type="text"
						bind:value={username}
						autocomplete="username"
						required
						disabled={submitting}
						placeholder="Enter username"
					/>
				</div>

				<div class="field">
					<label class="field-label" for="password">Password</label>
					<input
						id="password"
						class="field-input"
						type="password"
						bind:value={password}
						autocomplete="current-password"
						required
						disabled={submitting}
						placeholder="Enter password"
					/>
				</div>

				{#if desktop}
					<div class="remember">
						<label class="remember-row" for="remember">
							<input id="remember" type="checkbox" bind:checked={remember} disabled={submitting} />
							Stay signed in on this Windows account
						</label>
						<p class="remember-help">Leave off if other people use this Windows account.</p>
					</div>
				{/if}

				{#if statusFailed}
					<div class="login-error" role="alert">
						Could not check this installation.
						<button class="link-btn" type="button" onclick={refreshSetupStatus}>Try again</button>
					</div>
				{/if}

				<button
					class="login-btn"
					type="submit"
					disabled={submitting || !ready || !statusChecked}
				>
					{submitting ? 'Signing in…' : 'Sign in'}
				</button>
			</form>
			{/if}
		{/if}

		{#if !ready}
			<p class="starting" aria-hidden="true">Starting engine…</p>
		{/if}
	</div>
</div>

<style>
	/* Studio Panels login (spec §14.1): a 320 px card on --cq-bg. */
	.login-page {
		display: grid;
		place-items: center;
		height: 100%;
		min-height: 0;
		overflow: auto;
		padding: var(--cq-s8);
		background: var(--cq-bg);
	}
	.login-card {
		width: 320px;
		padding: var(--cq-s8) var(--cq-s8) var(--cq-s7);
		background: var(--cq-p1);
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-xl);
		box-shadow: var(--cq-e1);
	}
	.login-brand {
		display: flex;
		align-items: center;
		gap: var(--cq-s4);
		margin-bottom: var(--cq-s7);
		color: var(--cq-accent);
	}
	.brand-title {
		margin: 0;
		font-size: var(--cq-fs-xl);
		font-weight: 600;
		color: var(--cq-ink);
	}
	.login-form {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s5);
	}
	.form-title {
		margin: 0 0 var(--cq-s2);
		font-size: var(--cq-fs-lg);
		font-weight: 600;
		color: var(--cq-ink);
	}
	.login-notice,
	.login-error {
		padding: var(--cq-s4) var(--cq-s5);
		border-radius: var(--cq-r-md);
		font-size: var(--cq-fs-base);
		line-height: 1.4;
	}
	.login-notice {
		background: var(--cq-sel-soft);
		color: var(--cq-ink);
	}
	.login-error {
		background: var(--cq-bad-soft);
		color: var(--cq-bad);
	}
	.field {
		display: flex;
		flex-direction: column;
		gap: var(--cq-s2);
	}
	.field-label {
		color: var(--cq-muted);
		font-size: var(--cq-fs-base);
	}
	.field-input {
		height: 26px;
		padding: 0 var(--cq-s4);
		background: var(--cq-p0);
		border: 1px solid var(--cq-line);
		border-radius: var(--cq-r-sm);
		color: var(--cq-ink);
		font-size: var(--cq-fs-md);
	}
	.field-input::placeholder {
		color: var(--cq-faint);
	}
	.field-input:focus-visible {
		border-color: var(--cq-sel);
		outline-offset: 0;
	}
	.field-input:disabled {
		color: var(--cq-faint);
	}
	.remember {
		display: flex;
		flex-direction: column;
		gap: 2px;
	}
	.remember-row {
		display: flex;
		align-items: center;
		gap: var(--cq-s3);
		color: var(--cq-ink);
		user-select: none;
	}
	.remember-row input {
		accent-color: var(--cq-accent);
	}
	.remember-help {
		margin: 0 0 0 19px;
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-xs);
	}
	.login-btn {
		height: 28px;
		margin-top: var(--cq-s2);
		border: 0;
		border-radius: var(--cq-r-sm);
		background: var(--cq-accent);
		color: var(--cq-on-accent);
		font-weight: 600;
		font-size: var(--cq-fs-md);
		cursor: default;
	}
	.login-btn:hover:not(:disabled) {
		background: color-mix(in srgb, var(--cq-accent), var(--cq-ink) 14%);
	}
	.login-btn:disabled {
		opacity: 0.5;
	}
	.link-btn {
		align-self: flex-start;
		padding: 0;
		border: 0;
		background: none;
		color: var(--cq-sel);
		font-size: var(--cq-fs-base);
		text-decoration: underline;
		cursor: default;
	}
	.link-btn:disabled {
		color: var(--cq-faint);
	}
	.starting {
		margin: var(--cq-s5) 0 0;
		color: var(--cq-faint-aa);
		font-size: var(--cq-fs-base);
	}
</style>
