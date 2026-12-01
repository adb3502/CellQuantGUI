<script lang="ts">
	import { goto } from '$app/navigation';
	import { login, getMe, getSetupStatus, setupAdmin, importDb, apiErrorMessage } from '$api/client';
	import { setToken, clearAuth, authUser } from '$stores/auth';
	import { theme } from '$stores/ui';
	import { engine, isDesktop } from '$api/base';
	import { pickFile } from '$lib/desktop';
	import { Microscope } from 'lucide-svelte';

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
			<div class="brand-icon">
				<Microscope size={32} />
			</div>
			<h1 class="brand-title font-display">CellQuant</h1>
			<p class="brand-sub font-ui">High-throughput cell quantification</p>
		</div>

		{#if needsSetup}
			<form class="login-form" onsubmit={handleSetup}>
				<h2 class="form-title font-ui">Create the administrator account</h2>
				{#if notice}
					<div class="login-notice font-ui" role="status">{notice}</div>
				{/if}
				{#if error}
					<div class="login-error font-ui" role="alert">{error}</div>
				{/if}

				<div class="field">
					<label class="field-label font-ui" for="username">Username</label>
					<input
						id="username"
						class="field-input font-ui"
						type="text"
						bind:value={username}
						autocomplete="username"
						required
						disabled={submitting}
						placeholder="Choose a username"
					/>
				</div>

				<div class="field">
					<label class="field-label font-ui" for="email">Email</label>
					<input
						id="email"
						class="field-input font-ui"
						type="email"
						bind:value={email}
						autocomplete="email"
						required
						disabled={submitting}
						placeholder="you@example.org"
					/>
				</div>

				<div class="field">
					<label class="field-label font-ui" for="password">Password</label>
					<input
						id="password"
						class="field-input font-ui"
						type="password"
						bind:value={password}
						autocomplete="new-password"
						required
						disabled={submitting}
						placeholder="At least {MIN_PASSWORD} characters"
					/>
				</div>

				<div class="field">
					<label class="field-label font-ui" for="confirm">Confirm password</label>
					<input
						id="confirm"
						class="field-input font-ui"
						type="password"
						bind:value={confirm}
						autocomplete="new-password"
						required
						disabled={submitting}
						placeholder="Repeat the password"
					/>
				</div>

				<button class="login-btn font-ui" type="submit" disabled={submitting || !ready}>
					{submitting ? 'Creating…' : 'Create account'}
				</button>

				{#if desktop}
					<button
						class="link-btn font-ui"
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
					<div class="login-error font-ui" role="alert">
						You are signed in, but this sign-in could not be remembered on this Windows account.
						You will need to sign in again next time.
					</div>
					<button class="login-btn font-ui" type="button" onclick={() => goto('/experiment')}>
						Continue
					</button>
				</div>
			{:else}
			<form class="login-form" onsubmit={handleSignIn}>
				{#if notice}
					<div class="login-notice font-ui" role="status">{notice}</div>
				{/if}
				{#if error}
					<div class="login-error font-ui" role="alert">{error}</div>
				{/if}

				<div class="field">
					<label class="field-label font-ui" for="username">Username</label>
					<input
						id="username"
						class="field-input font-ui"
						type="text"
						bind:value={username}
						autocomplete="username"
						required
						disabled={submitting}
						placeholder="Enter username"
					/>
				</div>

				<div class="field">
					<label class="field-label font-ui" for="password">Password</label>
					<input
						id="password"
						class="field-input font-ui"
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
						<label class="remember-row font-ui" for="remember">
							<input id="remember" type="checkbox" bind:checked={remember} disabled={submitting} />
							Stay signed in on this Windows account
						</label>
						<p class="remember-help font-ui">Leave off if other people use this Windows account.</p>
					</div>
				{/if}

				{#if statusFailed}
					<div class="login-error font-ui" role="alert">
						Could not check this installation.
						<button class="link-btn font-ui" type="button" onclick={refreshSetupStatus}>Try again</button>
					</div>
				{/if}

				<button
					class="login-btn font-ui"
					type="submit"
					disabled={submitting || !ready || !statusChecked}
				>
					{submitting ? 'Signing in…' : 'Sign in'}
				</button>
			</form>
			{/if}
		{/if}

		<div class="login-footer font-mono">v3.0.0</div>
	</div>

	<button
		class="theme-toggle-login"
		onclick={() => theme.toggle()}
		aria-label="Toggle theme"
		title="Toggle light/dark"
	>
		{#if $theme === 'dark'}☀{:else}◑{/if}
	</button>
</div>

<style>
	.login-page {
		min-height: 100vh;
		display: flex;
		align-items: center;
		justify-content: center;
		background: var(--bg);
		padding: 24px;
		position: relative;
	}

	.login-card {
		width: 100%;
		max-width: 380px;
		background: var(--bg-elevated);
		border: 1px solid var(--border);
		border-radius: var(--radius-lg);
		box-shadow: var(--shadow-card);
		padding: 40px 36px 28px;
		display: flex;
		flex-direction: column;
		gap: 28px;
	}

	:global(.dark) .login-card {
		box-shadow: none;
		border-color: var(--border-strong);
	}

	.login-brand {
		text-align: center;
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 8px;
	}

	.brand-icon {
		color: var(--accent);
		margin-bottom: 4px;
	}

	.brand-title {
		font-size: 26px;
		font-weight: 700;
		color: var(--accent);
		margin: 0;
	}

	:global(.dark) .brand-title {
		font-weight: 400;
		font-size: 22px;
	}

	.brand-sub {
		font-size: 12px;
		color: var(--text-muted);
		margin: 0;
		font-style: italic;
	}

	:global(.dark) .brand-sub {
		font-style: normal;
	}

	.login-form {
		display: flex;
		flex-direction: column;
		gap: 16px;
	}

	.form-title {
		color: var(--text);
		font-size: 15px;
		font-weight: 600;
		margin: 0;
	}

	.login-notice {
		background: var(--success-soft);
		border: 1px solid var(--success);
		border-radius: var(--radius-sm);
		color: var(--text);
		font-size: 13px;
		padding: 10px 14px;
	}

	.remember {
		display: flex;
		flex-direction: column;
		gap: 2px;
	}

	.remember-row {
		align-items: center;
		color: var(--text);
		cursor: pointer;
		display: flex;
		font-size: 13px;
		gap: 8px;
	}

	.remember-help {
		color: var(--text-muted);
		font-size: 12px;
		margin: 0 0 0 24px;
	}

	.link-btn {
		background: none;
		border: none;
		color: var(--accent);
		cursor: pointer;
		font-size: 13px;
		padding: 4px 0;
		text-decoration: underline;
	}

	.link-btn:disabled {
		cursor: not-allowed;
		opacity: 0.55;
	}

	.login-error {
		background: var(--error-soft);
		border: 1px solid var(--error);
		border-radius: var(--radius-sm);
		color: var(--error);
		font-size: 13px;
		padding: 10px 14px;
	}

	.field {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}

	.field-label {
		font-size: 12px;
		font-weight: 600;
		color: var(--text-muted);
		letter-spacing: 0.04em;
		text-transform: uppercase;
	}

	.field-input {
		background: var(--bg-sunken);
		border: 1px solid var(--border);
		border-radius: var(--radius-sm);
		color: var(--text);
		font-size: 14px;
		padding: 10px 12px;
		transition: border-color var(--transition-fast), box-shadow var(--transition-fast);
		outline: none;
		width: 100%;
	}

	.field-input:focus {
		border-color: var(--accent);
		box-shadow: 0 0 0 3px var(--accent-soft);
	}

	.field-input::placeholder {
		color: var(--text-faint);
	}

	.field-input:disabled {
		opacity: 0.6;
		cursor: not-allowed;
	}

	.login-btn {
		background: var(--accent);
		border: none;
		border-radius: var(--radius-sm);
		color: #fff;
		cursor: pointer;
		font-size: 14px;
		font-weight: 600;
		letter-spacing: 0.02em;
		margin-top: 4px;
		padding: 11px 0;
		transition: background var(--transition-fast), opacity var(--transition-fast);
		width: 100%;
	}

	.login-btn:hover:not(:disabled) {
		background: var(--accent-hover);
	}

	.login-btn:disabled {
		opacity: 0.55;
		cursor: not-allowed;
	}

	.login-footer {
		text-align: center;
		font-size: 10px;
		color: var(--text-faint);
	}

	.theme-toggle-login {
		position: fixed;
		top: 16px;
		right: 20px;
		background: var(--bg-elevated);
		border: 1px solid var(--border);
		border-radius: var(--radius-pill);
		color: var(--text-muted);
		cursor: pointer;
		font-size: 16px;
		height: 34px;
		width: 34px;
		display: flex;
		align-items: center;
		justify-content: center;
		transition: all var(--transition-fast);
	}

	.theme-toggle-login:hover {
		background: var(--accent-soft);
		color: var(--accent);
	}
</style>
