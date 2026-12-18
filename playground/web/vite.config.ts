import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  plugins: [react(), {name:'lifelm-build-identity',generateBundle(){this.emitFile({type:'asset',fileName:'build-info.json',source:JSON.stringify({format:'lifelm-build-info/1',VITE_BROWSER_APP:process.env.VITE_BROWSER_APP==='false'?'false':'true',VITE_PRIVATE_BROWSER:process.env.VITE_PRIVATE_BROWSER==='true'?'true':'false'})+'\n'})}}],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          vendor: ['react', 'react-dom', 'react-router-dom', 'zustand'],
        },
      },
    },
    chunkSizeWarningLimit: 500,
  },
  server: {
    port: 5173,
    proxy: {
      '/v1': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
  define: {
    'import.meta.env.VITE_BROWSER_APP': JSON.stringify(process.env.VITE_BROWSER_APP==='false'?'false':'true'),
    'import.meta.env.VITE_PRIVATE_BROWSER': JSON.stringify(process.env.VITE_PRIVATE_BROWSER==='true'?'true':'false'),
    'import.meta.env.VITE_STATIC_ONLY': JSON.stringify(process.env.VITE_STATIC_ONLY || 'false'),
    'import.meta.env.VITE_MOCK': JSON.stringify(process.env.VITE_MOCK || 'false'),
  },
})