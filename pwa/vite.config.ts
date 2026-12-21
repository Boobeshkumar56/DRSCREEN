import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { VitePWA } from 'vite-plugin-pwa';

export default defineConfig({
  plugins: [
    react(),
    VitePWA({
      strategies: 'injectManifest',
      srcDir: 'src',
      filename: 'sw.ts',
      registerType: 'autoUpdate',
      injectRegister: 'auto',
      includeAssets: ['icons/*.png', 'models/*', 'ort/*'],
      injectManifest: {
        // Allow ONNX model (~11-12 MB) and core ORT WASM runtime (~15 MB) to precache offline.
        maximumFileSizeToCacheInBytes: 30 * 1024 * 1024,
        globPatterns: ['**/*.{js,css,html,ico,png,svg,json,wasm,mjs,onnx}'],
        globIgnores: [
          '**/ort/*.asyncify.*',
          '**/ort/*.jsep.*',
          '**/ort/*.jspi.*',
          '**/ort/ort.all*.mjs',
          '**/ort/ort.webgpu*.mjs',
          '**/ort/ort.webgl*.mjs',
          '**/ort/ort.node*.mjs',
        ],
      },
      manifest: {
        name: 'DRScreen — Offline Diabetic Retinopathy Triage',
        short_name: 'DRScreen',
        description:
          'Offline-first retinal screening & triage support powered by distilled edge AI and zero-backprop Grad-CAM.',
        theme_color: '#0f766e',
        background_color: '#f8fafc',
        display: 'standalone',
        orientation: 'portrait',
        start_url: '/',
        scope: '/',
        icons: [
          {
            src: '/icons/icon-192.png',
            sizes: '192x192',
            type: 'image/png',
            purpose: 'any maskable',
          },
          {
            src: '/icons/icon-512.png',
            sizes: '512x512',
            type: 'image/png',
            purpose: 'any maskable',
          },
        ],
      },
      devOptions: {
        enabled: true,
        type: 'module',
      },
    }),
  ],
  resolve: {
    conditions: ['onnxruntime-web-use-extern-wasm', 'import', 'module', 'browser', 'default'],
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  server: {
    port: 5173,
    headers: {
      'Cache-Control': 'no-cache',
    },
  },
  preview: {
    port: 4173,
  },
});
