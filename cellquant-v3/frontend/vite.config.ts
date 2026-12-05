import { sveltekit } from '@sveltejs/kit/vite';
import tailwindcss from '@tailwindcss/vite';
import { defineConfig } from 'vite';
import { noNetwork } from './vite-plugin-no-network';

export default defineConfig({
	plugins: [tailwindcss(), sveltekit(), noNetwork()],
	optimizeDeps: {
		include: ['imjoy-core']
	},
	server: {
		port: 5173,
		proxy: {
			'/api': {
				target: 'http://localhost:7860',
				changeOrigin: true,
				ws: true
			}
		}
	}
});
