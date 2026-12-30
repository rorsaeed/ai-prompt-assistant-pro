import { availableParallelism } from 'node:os'
import { defineConfig } from '@playwright/test'

// Every launch the suites make opens its windows parked off every display and
// never activated (src/main/background-window.ts), so a run does not take over
// the developer's desktop. The specs pass process.env through to Electron.
// APA_BACKGROUND_WINDOW=0 runs them on screen, to watch.
process.env['APA_BACKGROUND_WINDOW'] ??= '1'

/**
 * Every test launches its own Electron against its own `mkdtemp` data root
 * (`APA_APP_DATA_ROOT`), and app.spec's mock provider binds a fresh port per
 * worker, so no two tests share a window, a database or a socket. That is what
 * makes `fullyParallel` safe.
 *
 * Each worker is a whole Electron app, so the pool is capped at 40% of the cores
 * (at least 1, at most 10). `APA_E2E_WORKERS` overrides it: `APA_E2E_WORKERS=1`
 * runs the suite one test at a time, to rule out load.
 */
function e2eWorkers(): number {
  const override = Number(process.env['APA_E2E_WORKERS'])
  if (Number.isInteger(override) && override > 0) return override
  return Math.min(10, Math.max(1, Math.floor(availableParallelism() * 0.4)))
}

export default defineConfig({
  testDir: './tests/e2e',
  // Playwright deletes its output folder at the start of every run. Keeping it
  // in its own subfolder lets the screenshots specs write beside it survive the next run.
  outputDir: './test-results/playwright',
  timeout: 60_000,
  expect: { timeout: 15_000 },
  fullyParallel: true,
  workers: e2eWorkers(),
  reporter: [['list']],
  use: {
    trace: 'off'
  }
})
