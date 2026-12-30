import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { _electron as electron, type ElectronApplication, type Page } from '@playwright/test'

/** Resizes the window's content to exactly `width` x `height` CSS pixels. */
export async function setViewport(app: ElectronApplication, page: Page, width: number, height: number): Promise<void> {
  // MAIN's inspector now and then drops the promise of an evaluate under load ("Resulting promise
  // was garbage collected"), whether or not the resize ran. The resize is idempotent and checked
  // below, so that one error is retried; any other is thrown.
  for (let attempt = 1; ; attempt++) {
    try {
      await app.evaluate(
        ({ BrowserWindow }, size) => {
          const win = BrowserWindow.getAllWindows()[0]
          if (!win) return
          if (win.isMaximized()) win.unmaximize()
          if (win.isFullScreen()) win.setFullScreen(false)
          win.setContentSize(size.width, size.height)
        },
        { width, height }
      )
      break
    } catch (error) {
      if (attempt >= 3 || !(error instanceof Error) || !error.message.includes('Resulting promise was garbage collected')) {
        throw error
      }
    }
  }
  await page.waitForFunction(
    (size) => window.innerWidth === size.width && window.innerHeight === size.height,
    { width, height },
    // Seen to pass 10 s, in every look, while another program kept the GPU busy.
    { timeout: 30_000 }
  )
}

export interface AuditLaunch {
  readonly app: ElectronApplication
  readonly page: Page
  readonly dataRoot: string
}

/**
 * Launches the built app (out/) against a fresh data root seeded with the design and mode
 * asked for, the signature theme, and the collection's web pictures blocked so nothing reaches
 * the network. `config` is merged over the seeded config.json key by key (a `providers`
 * given replaces the seeded one). `extraEnv` is added to the app's environment.
 */
export async function launchApp(
  design: string,
  mode: 'light' | 'dark',
  config: Record<string, unknown> = {},
  extraEnv: Record<string, string> = {}
): Promise<AuditLaunch> {
  const dataRoot = mkdtempSync(join(tmpdir(), 'apa-design-audit-'))
  const dataDir = join(dataRoot, 'data')
  mkdirSync(dataDir, { recursive: true })
  writeFileSync(
    join(dataDir, 'config.json'),
    JSON.stringify(
      {
        api_provider: 'Free',
        auto_system_prompt: false,
        theme_mode: mode,
        theme_name: 'signature',
        design_style: design,
        last_system_prompt_name: 'Default Image-to-Prompt',
        providers: { Free: { api_base_url: 'http://127.0.0.1:9', selected_models: ['audit-model'], free_route: 'pollinations' } },
        ...config
      },
      null,
      2
    ),
    'utf8'
  )

  const env = { ...process.env }
  delete env.ELECTRON_RUN_AS_NODE
  const app = await electron.launch({
    args: ['.'],
    env: { ...env, ...extraEnv, APA_APP_DATA_ROOT: dataRoot, APA_DISABLE_STARTUP_TASKS: '1', TZ: 'UTC' }
  })
  await app.context().route(/^https:/, (route) => route.abort())
  const page = await app.firstWindow()
  await page.waitForSelector('[data-testid="nav-pane"]', { timeout: 30_000 })
  return { app, page, dataRoot }
}
