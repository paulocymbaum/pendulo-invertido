import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Proxy local: /api -> API da simulação ao vivo (sim/servidor, porta 8765).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': { target: 'http://127.0.0.1:8765', changeOrigin: true },
    },
  },
});
