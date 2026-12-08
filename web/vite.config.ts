import { defineConfig } from "vite";

// The Python server serves the build from src/loupe/static; in development Vite proxies the API to it.
export default defineConfig({
  build: { outDir: "../src/loupe/static", emptyOutDir: true, chunkSizeWarningLimit: 1000 },
  server: { proxy: { "/api": "http://127.0.0.1:7860" } },
});
