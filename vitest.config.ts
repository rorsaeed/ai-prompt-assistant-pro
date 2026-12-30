import { resolve } from 'node:path'
import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'

const alias = {
  '@': resolve('src/renderer/src'),
  '@shared': resolve('src/shared')
}

export default defineConfig({
  test: {
    /**
     * A quarter of the cores. Each fork loads jsdom and `better-sqlite3`; a wider pool on a busy machine makes a
     * worker wait past vitest's fixed 60 s for the main process, which fails the run with every test passing.
     */
    maxWorkers: '25%',
    projects: [
      {
        plugins: [react()],
        resolve: { alias },
        test: {
          name: 'unit',
          globals: true,
          environment: 'node',
          include: ['tests/unit/**/*.test.ts'],
          /** The renderer-wide scans take a few seconds alone, and longer while the other forks compete for the CPU. */
          testTimeout: 15_000,
          hookTimeout: 20_000,
          setupFiles: ['tests/setup.ts']
        }
      },
      {
        plugins: [react()],
        resolve: { alias },
        test: {
          name: 'component',
          globals: true,
          environment: 'jsdom',
          include: ['tests/component/**/*.test.tsx'],
          /** A jsdom render driven by user-event takes about a second alone, and several times that under load. */
          testTimeout: 15_000,
          setupFiles: ['tests/setup.ts', 'tests/setup-component.ts']
        }
      }
    ]
  }
})
