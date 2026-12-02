import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vitest/config';

export default defineConfig({
	plugins: [sveltekit()],
	// Page components are mounted by some tests; their existing compile-time a11y warnings are not test output.
	logLevel: 'error',
	// Resolve Svelte's client runtime so components can be mounted in jsdom.
	resolve: { conditions: ['browser'] },
	// Binary fixtures shared with the Rust tests (imported with `?inline`).
	assetsInclude: ['**/*.bin'],
	test: {
		environment: 'jsdom',
		// An unhandled error or rejection fails the run, even when every test passed (this is
		// vitest's default; it is pinned here so it cannot be switched off quietly).
		dangerouslyIgnoreUnhandledErrors: false,
		// Component styles are irrelevant to behaviour tests (and a +page.svelte style module cannot be loaded by id).
		css: false,
		include: ['src/**/*.test.ts']
	}
});
