import { defineConfig } from 'vite';
// Relative base, so that the build works from any folder. The bridge serves it from dist/.
export default defineConfig({ base: './', build: { target: 'es2022', chunkSizeWarningLimit: 6000 } });
