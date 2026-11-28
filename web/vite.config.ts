import { defineConfig } from 'vite';

// Proxy local: /api -> API da simulação ao vivo (sim/servidor, porta 8765).
// Sem CORS: o navegador vê tudo como mesma origem durante o dev.
export default defineConfig({
  server: {
    proxy: {
      '/api': { target: 'http://127.0.0.1:8765', changeOrigin: true },
    },
  },
});
