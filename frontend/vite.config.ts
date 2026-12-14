import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Where /api/* is forwarded. Inside Docker this MUST be the Compose service
// name (http://api:8000): "localhost" there means the web container itself.
const apiTarget = process.env.API_PROXY_TARGET ?? 'http://localhost:8000'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: true, // listen on 0.0.0.0 so the port is reachable from outside the container
    port: 5173,
    strictPort: true,
    proxy: {
      // Same-origin from the browser's view => no CORS setup needed in dev.
      '/api': { target: apiTarget, changeOrigin: true },
    },
    // Set VITE_USE_POLLING=true if hot reload doesn't fire through the Docker bind mount.
    watch: { usePolling: process.env.VITE_USE_POLLING === 'true' },
  },
})
