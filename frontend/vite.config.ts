import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// `npm run dev` serves the app on :5173 and forwards /api to the Python server on :8600.
// `npm run build` writes the finished app into the Python package, which serves it in normal use.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { proxy: { '/api': 'http://127.0.0.1:8600' } },
  build: { outDir: '../src/gradeai/api/static', emptyOutDir: true },
})
