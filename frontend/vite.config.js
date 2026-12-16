import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { readFileSync } from 'node:fs'
import { resolve, dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const __dirname = dirname(fileURLToPath(import.meta.url))

export default defineConfig({
  plugins: [react()],

  server: {
    host: '0.0.0.0',
    port: 5173,

    https: {
      key: readFileSync(resolve(__dirname, '../certs/lan-key.pem')),
      cert: readFileSync(resolve(__dirname, '../certs/lan-cert.pem')),
    },
  },
})