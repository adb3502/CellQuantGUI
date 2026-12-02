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
		// Component styles are irrelevant to behaviour tests (and a +page.svelte style module cannot be loaded by id).
		css: false,
		include: ['src/**/*.test.ts']
	}
});
