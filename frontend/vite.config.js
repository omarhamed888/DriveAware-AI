import { defineConfig } from 'vite'
export default defineConfig({
  build: { assetsDir: "bundle" }, server: { port: 5173, strictPort: true, proxy: {
    '/api': 'http://127.0.0.1:8000',
    '/plots': 'http://127.0.0.1:8000',
    '/assets': 'http://127.0.0.1:8000',
    '/static': 'http://127.0.0.1:8000',
    '/ws': { target: 'ws://127.0.0.1:8000', ws: true }
  }}
})
