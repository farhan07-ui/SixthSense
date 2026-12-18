import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { existsSync, readFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = dirname(fileURLToPath(import.meta.url))

const keyPath = resolve(__dirname, '../certs/lan-key.pem')
const certPath = resolve(__dirname, '../certs/lan-cert.pem')
const hasHttpsCertificates = existsSync(keyPath) && existsSync(certPath)

export default defineConfig({
  plugins: [react()],

  server: {
    host: '0.0.0.0',
    port: 5173,

    // Use the locally generated LAN certificate when it exists.
    // The app still starts in HTTP mode on machines without local certificates.
    https: hasHttpsCertificates
      ? {
          key: readFileSync(keyPath),
          cert: readFileSync(certPath),
        }
      : undefined,

    proxy: {
      // Keep browser API calls same-origin and forward them to FastAPI.
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },

      // Forward both dashboard WebSockets through the HTTPS Vite origin.
      '/ws': {
        target: 'ws://127.0.0.1:8000',
        changeOrigin: true,
        ws: true,
      },
    },
  },
})
