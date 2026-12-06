import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig(({ mode }) => ({
  base: mode === 'production' ? '/app/' : '/',
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/query': 'http://127.0.0.1:8000',
      '/similarity': 'http://127.0.0.1:8000',
      '/retrieve': 'http://127.0.0.1:8000',
      '/health': 'http://127.0.0.1:8000',
      '/sources': 'http://127.0.0.1:8000',
      '/chunks': 'http://127.0.0.1:8000',
      '/ingest': 'http://127.0.0.1:8000',
      '/techniques': 'http://127.0.0.1:8000',
      '/documents': 'http://127.0.0.1:8000',
      '/metrics': 'http://127.0.0.1:8000',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
}))
