import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { _electron as electron, expect, test } from '@playwright/test'

/**
 * Packaged-launch smoke test. Runs against `dist/win-unpacked`, so it catches
 * the class of failure that only appears once the app is bundled — a missing
 * `extraResources` entry, an asar-packed native module, a preload path that
 * only resolves in dev.
 *
 * Skipped when the packaged output is absent so `npm test` stays useful without
 * a packaging step.
 */

const EXECUTABLE = join('dist', 'win-unpacked', 'ai-prompt-writer.exe')

test.describe('packaged app', () => {
  test.skip(
    !existsSync(EXECUTABLE),
    'run `npm run package` first to produce dist/win-unpacked'
  )

  test('launches, renders the shell and finds its bundled prompt catalog', async () => {
    const dataRoot = mkdtempSync(join(tmpdir(), 'apa-packaged-'))
    const runtimeEnv = { ...process.env }
    delete runtimeEnv.ELECTRON_RUN_AS_NODE
    const app = await electron.launch({
      executablePath: EXECUTABLE,
      args: [],
      env: {
        ...runtimeEnv,
        APA_APP_DATA_ROOT: dataRoot,
        APA_DISABLE_STARTUP_TASKS: '1',
        TZ: 'UTC'
      }
    })

    try {
      // The collection's pictures are on the web: no test fetches them.
      await app.context().route(/^https:/, (route) => route.abort())
      const page = await app.firstWindow()
      await page.waitForSelector('[data-testid="nav-pane"]', { timeout: 60_000 })

      await expect(page.getByTestId('nav-pane').getByRole('tab')).toHaveCount(9)

      // The predefined catalog only resolves if extraResources shipped it.
      const predefinedCount = await page.evaluate(async () => {
        const api = (window as unknown as { api: Window['api'] }).api
        const { predefined } = await api.prompts.load()
        return Object.keys(predefined).length
      })
      expect(predefinedCount).toBeGreaterThan(0)

      // better-sqlite3 has to load from outside the asar.
      await page.getByTestId('nav-tab-1').click()
      await expect(page.getByTestId('chat-screen')).toBeVisible()
      const conversations = await page.evaluate(async () => {
        const api = (window as unknown as { api: Window['api'] }).api
        return (await api.conversations.list()).length
      })
      expect(conversations).toBe(0)

      // Home's 2 MB universal prompt catalog is a second extraResources entry,
      // and it only parses if it shipped: without it the dashboard silently
      // falls back to its three built-in examples.
      await page.getByTestId('nav-tab-0').click()
      await expect(page.getByTestId('home-dashboard')).toBeVisible()
      const catalog = await page.evaluate(async () => {
        const api = (window as unknown as { api: Window['api'] }).api
        const data = await api.universalPrompts.load()
        return { groups: Object.keys(data.groups).length, total: data.totalPrompts }
      })
      expect(catalog).toEqual({ groups: 15, total: 1526 })
      await expect(page.getByTestId('home-example-card')).toHaveCount(10, {
        timeout: 30_000
      })

      // A tab of the release version says so.
      await page.getByTestId('nav-tab-2').click()
      await expect(page.getByTestId('release-only')).toBeVisible()

      // SVG Studio mounts, and its sandboxed preview frame really resolves from
      // the packaged `file://` renderer — the one thing about it that a dev
      // server could hide.
      await page.getByTestId('nav-tab-5').click()
      await expect(page.getByTestId('svg-studio')).toBeVisible()
      const frameProbe = await page.evaluate(async () => {
        const frame = document.createElement('iframe')
        frame.setAttribute('sandbox', 'allow-scripts')
        frame.src = './svg-frame.html'
        const booted = new Promise<boolean>((resolve) => {
          const timer = window.setTimeout(() => resolve(false), 10_000)
          window.addEventListener('message', function onMessage(event) {
            const data = event.data as { type?: string } | null
            if (event.source !== frame.contentWindow) return
            if (data?.type !== 'apa-svg:boot') return
            window.clearTimeout(timer)
            window.removeEventListener('message', onMessage)
            resolve(true)
          })
        })
        document.body.appendChild(frame)
        const result = await booted
        frame.remove()
        return result
      })
      expect(frameProbe).toBe(true)
    } finally {
      await app.close().catch(() => undefined)
      rmSync(dataRoot, { recursive: true, force: true })
    }
  })
})
