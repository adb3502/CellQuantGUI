import { sveltekit } from '@sveltejs/kit/vite';
import { defineConfig } from 'vitest/config';

export default defineConfig({
	plugins: [sveltekit()],
	// Resolve Svelte's client runtime so components can be mounted in jsdom.
	resolve: { conditions: ['browser'] },
	test: {
		environment: 'jsdom',
		// Component styles are irrelevant to behaviour tests (and a +page.svelte style module cannot be loaded by id).
		css: false,
		include: ['src/**/*.test.ts']
	}
});
