import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';

// The backend has no CORS middleware. In development and in `vite preview`, requests to `/api/*` are proxied to the
// FastAPI server so the browser sees one origin. Override the target with VITE_BACKEND_PROXY_TARGET.
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const proxy = {
    '/api': {
      target: env.VITE_BACKEND_PROXY_TARGET || 'http://127.0.0.1:8000',
      changeOrigin: true,
      rewrite: (p: string) => p.replace(/^\/api/, ''),
    },
  };
  return {
    plugins: [react()],
    server: { host: '0.0.0.0', port: 3000, strictPort: true, proxy },
    preview: { host: '0.0.0.0', port: 3000, strictPort: true, proxy },
    build: { chunkSizeWarningLimit: 2500 },
  };
});
