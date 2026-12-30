import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync
} from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { _electron as electron, expect, test, type ElectronApplication, type Page } from '@playwright/test'
import { listenOnFetchablePort } from '../../src/main/fetchable-port'
import { measure } from './design/measure'
import { expectSelectValue, optionRows, selectOption } from './select-helpers'

/**
 * Electron end-to-end coverage: launch, tab navigation, Chat persistence across
 * a restart, system prompt CRUD, provider/model selection, mocked streaming and
 * cancellation, attachments and theme persistence.
 *
 * `APA_APP_DATA_ROOT` points the app at a throwaway data directory — the same
 * `appDataRootOverride` hook names — so no test can touch real
 * user data. Provider traffic is intercepted in the main process via a mock
 * server, so no test needs an API key.
 */

let dataRoot: string
let app: ElectronApplication
let page: Page

/** A tiny SSE endpoint standing in for an OpenAI-compatible provider. */
async function startMockProvider(): Promise<{ url: string; close: () => Promise<void> }> {
  const { createServer } = await import('node:http')
  const server = createServer((req, res) => {
    if (req.url?.endsWith('/models') === true) {
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({ data: [{ id: 'mock-model' }, { id: 'other-model' }] }))
      return
    }
    // SVG Studio's OpenAI-compatible path. It always carries the `/v1` segment
    // `_openAICompatBaseUrl` appends, which is what keeps it apart from the
    // Free chat route below — that one posts to `<base>/chat/completions`.
    if (req.url === '/v1/chat/completions') {
      const reply = svgReply
      const send = (): void => {
        res.writeHead(reply.status, { 'Content-Type': 'application/json' })
        res.end(JSON.stringify({ choices: [{ message: { content: reply.content } }] }))
      }
      if (reply.delayMs > 0) setTimeout(send, reply.delayMs)
      else send()
      return
    }
    if (req.url?.endsWith('/chat/completions') === true) {
      // The body is not read, but it has to be drained: `end` does not fire on
      // a request stream nothing is consuming.
      req.on('data', () => undefined)
      req.on('end', () => {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' })
        const send = (text: string): void => {
          res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`)
        }

        // A slow drip so the cancellation test has time to press Stop.
        //
        // 400 ms was not enough: Playwright's actionability check waits for the
        // Stop button to stop moving, and the stream finished underneath it
        // while it waited, detaching the element mid-click. That made
        // `cancels an in-flight run` fail about half the time — verified
        // against a clean tree, The interval is a
        // test-harness constant with no product behaviour behind it, so
        // lengthening it is what makes the gate deterministic.
        send('<think>hidden</think>')
        send('Hello ')
        setTimeout(() => {
          send('from the mock provider')
          res.write('data: [DONE]\n\n')
          res.end()
        }, 2_000)
      })
      return
    }
    res.writeHead(404)
    res.end()
  })

  // Not a bare listen(0): on a machine whose ephemeral range starts low, the OS can
  // pick a port the app's fetch refuses outright.
  const port = await listenOnFetchablePort(server)
  return {
    url: `http://127.0.0.1:${port}`,
    close: () =>
      new Promise<void>((resolve) => {
        server.close(() => resolve())
      })
  }
}

/**
 * What the mock answers SVG Studio with. Mutable so a test can script hostile
 * markup, a slow reply for the cancellation case, or an API error.
 */
let svgReply = {
  status: 200,
  delayMs: 0,
  content: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10" fill="#6C5CE7"/></svg>'
}

let mock: Awaited<ReturnType<typeof startMockProvider>>

function seedConfig(root: string, baseUrl: string): void {
  const dataDir = join(root, 'data')
  mkdirSync(dataDir, { recursive: true })
  // The Free provider posts to <base>/chat/completions with no /v1 segment,
  // which is exactly what the mock serves.
  writeFileSync(
    join(dataDir, 'config.json'),
    JSON.stringify(
      {
        api_provider: 'Free',
        auto_system_prompt: false,
        theme_mode: 'system',
        last_system_prompt_name: 'Default Image-to-Prompt',
        providers: {
          Free: {
            api_base_url: baseUrl,
            selected_models: ['mock-model'],
            free_route: 'pollinations'
          },
          // SVG Studio's OpenAI provider, pointed at the same mock server so no test needs a real key.
          OpenAI: {
            api_base_url: baseUrl,
            api_key: 'test-openai-key',
            selected_models: []
          }
        }
      },
      null,
      2
    ),
    'utf8'
  )

}

async function launch(extraArgs: readonly string[] = []): Promise<void> {
  const runtimeEnv = { ...process.env }
  delete runtimeEnv.ELECTRON_RUN_AS_NODE
  app = await electron.launch({
    args: ['.', ...extraArgs],
    env: {
      ...runtimeEnv,
      // Codex and some CI shells export this for their own Electron helpers.
      // Playwright launches the real desktop runtime and must not inherit it.
      APA_APP_DATA_ROOT: dataRoot,
      // The daily clean-up of the temporary files stays off.
      APA_DISABLE_STARTUP_TASKS: '1',
      // the pinned timezone is test-only.
      TZ: 'UTC'
    }
  })
  // The collection's pictures are on the web: no test fetches them.
  await app.context().route(/^https:/, (route) => route.abort())
  page = await app.firstWindow()
  await page.waitForSelector('[data-testid="nav-pane"]', { timeout: 30_000 })
}

test.beforeAll(async () => {
  mock = await startMockProvider()
})

test.afterAll(async () => {
  await mock.close()
})

test.beforeEach(async () => {
  svgReply = {
    status: 200,
    delayMs: 0,
    content: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10" fill="#6C5CE7"/></svg>'
  }
  dataRoot = mkdtempSync(join(tmpdir(), 'apa-e2e-'))
  seedConfig(dataRoot, mock.url)
  await launch()
})

test.afterEach(async () => {
  await app?.close().catch(() => undefined)
  rmSync(dataRoot, { recursive: true, force: true })
})

test('launches with the shell and nine navigable tabs', async () => {
  await expect(page.getByTestId('title-bar')).toBeVisible()
  const tabs = page.getByTestId('nav-pane').getByRole('tab')
  await expect(tabs).toHaveCount(9)

  const labels = await tabs.evaluateAll((nodes) =>
    nodes.map((n) => n.getAttribute('data-tab-label'))
  )
  expect(labels).toEqual([
    'Home',
    'Chat',
    'Studio',
    'Song Storyboard',
    'Video Storyboard',
    'SVG Studio',
    'PromptFill',
    'Prompts',
    'Bulk Analysis'
  ])
})

test('every tab renders its screen, or says it is only in the release version', async () => {
  const screens: ReadonlyArray<readonly [number, string]> = [
    [0, 'home-dashboard'],
    [1, 'chat-screen'],
    [2, 'release-only'],
    [3, 'release-only'],
    [4, 'release-only'],
    [5, 'svg-studio'],
    [6, 'release-only'],
    [7, 'libraries-screen'],
    [8, 'bulk-analysis-screen']
  ]
  for (const [index, testId] of screens) {
    await page.getByTestId(`nav-tab-${index}`).click()
    await expect(page.getByTestId(testId)).toBeVisible({ timeout: 30_000 })
    await expect(page.getByTestId('tab-placeholder')).toHaveCount(0)
  }
})

test('the shortcuts cheatsheet advertises a chord for all nine tabs', async () => {
  await page.getByTestId('nav-shortcuts').click()
  const dialog = page.getByTestId('shortcuts-dialog')
  await expect(dialog).toBeVisible()
  await expect(dialog.getByText('Ctrl+5', { exact: true })).toBeVisible()
  await expect(dialog.getByText('Video Storyboard', { exact: true })).toBeVisible()
  await expect(dialog.getByText('Ctrl+4', { exact: true })).toBeVisible()
  await expect(dialog.getByText('Song Storyboard', { exact: true })).toBeVisible()
  // Nine tabs, nine chords: the last tab is reachable and advertised.
  await expect(dialog.getByText('Ctrl+9', { exact: true })).toBeVisible()
  await expect(dialog.getByText('Bulk Analysis', { exact: true })).toBeVisible()
  // There is no Ctrl+10, and Ctrl+0 is the interface size's reset, not a tab.
  await expect(dialog.getByText('Ctrl+10', { exact: true })).toHaveCount(0)
  await expect(
    dialog.locator('.gd-key-row').filter({ has: page.getByText('Ctrl+0', { exact: true }) })
  ).toHaveText(/Back to 100%/)
  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden()
})

test('Prompts opens the bundled collection', async () => {
  await page.getByTestId('nav-tab-7').click()
  await expect(page.getByTestId('libraries-screen')).toBeVisible({ timeout: 30_000 })
  await expect(page.getByTestId('tab-placeholder')).toHaveCount(0)
  await expect(page.getByTestId('library-card').first()).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText('1526 of 1526')).toBeVisible()
})

test('captures the Prompts tab and detail screenshots', async ({}, testInfo) => {
  mkdirSync(join('test-results', 'screenshots'), { recursive: true })
  await app.evaluate(async ({ BrowserWindow }) => {
    const win = BrowserWindow.getAllWindows()[0]
    win?.unmaximize()
    win?.setContentSize(1280, 800)
  })

  for (const theme of ['light', 'dark'] as const) {
    await page.evaluate(async (mode) => {
      await window.api.config.patch({ theme_mode: mode })
    }, theme)
    await page.getByTestId('nav-tab-7').click()
    await expect(page.getByTestId('library-card').first()).toBeVisible({ timeout: 30_000 })
    const file = join('test-results', 'screenshots', `libraries-${theme}-1280x800.png`)
    await testInfo.attach(`libraries-${theme}-1280x800`, {
      body: await page.screenshot({ path: file }),
      contentType: 'image/png'
    })
  }

  await page.getByTestId('library-card').first().click()
  await expect(page.getByTestId('prompt-library-detail')).toBeVisible()
  const detail = join('test-results', 'screenshots', 'libraries-dark-detail.png')
  await testInfo.attach('libraries-dark-detail', {
    body: await page.screenshot({ path: detail }),
    contentType: 'image/png'
  })
})

test('window controls are wired to the BrowserWindow', async () => {
  const isMaximized = async (): Promise<boolean | undefined> =>
    app.evaluate(async ({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]?.isMaximized())
  const before = await isMaximized()
  await page.getByTestId('window-maximize').click()
  await expect.poll(isMaximized).toBe(!before)
  // And back: the one button toggles both ways, and the window leaves the test
  // as it found it — a parked e2e window must not stay maximized on screen.
  await page.getByTestId('window-maximize').click()
  await expect.poll(isMaximized).toBe(before)
})

/**
 * "First tab: Last used" reopens the tab used last, and "Remember window size and
 * place" makes MAIN read the saved bounds at launch. A parked e2e window stays parked: it only
 * takes the saved size, off every display, and is not maximized.
 */
test('opens on the tab used last, and reads the saved window place at launch', async () => {
  // Several launches of the app: more than the default minute on a loaded machine.
  test.setTimeout(180_000)
  const configFile = join(dataRoot, 'data', 'config.json')
  const stored = (): Record<string, unknown> => JSON.parse(readFileSync(configFile, 'utf8')) as Record<string, unknown>

  await page.evaluate(async () => {
    await window.api.config.patch({ startup_tab: 'last' })
  })
  await page.getByTestId('nav-tab-2').click()
  await expect(page.getByTestId('release-only')).toBeVisible()
  await expect.poll(() => stored()['last_tab_route']).toBe('/studio')
  await page.getByTestId('nav-tab-7').click()
  await expect(page.getByTestId('libraries-screen')).toBeVisible()
  await expect.poll(() => stored()['last_tab_route']).toBe('/prompts')

  await app.close()
  await launch()
  await expect(page.getByTestId('libraries-screen')).toBeVisible()
  await expect(page.getByTestId('home-dashboard')).toHaveCount(0)
  expect(new URL(page.url()).hash).toBe('#/prompts')

  await app.close()
  const saved = { x: 120, y: 90, width: 1024, height: 720, maximized: false }
  writeFileSync(
    configFile,
    JSON.stringify({ ...stored(), window_restore_bounds: true, window_bounds: saved }, null, 2),
    'utf8'
  )
  await launch()
  const placed = await app.evaluate(({ BrowserWindow, screen }) => {
    const win = BrowserWindow.getAllWindows()[0]
    return {
      bounds: win?.getBounds() ?? null,
      maximized: win?.isMaximized() ?? null,
      leftmost: Math.min(...screen.getAllDisplays().map((display) => display.bounds.x))
    }
  })
  expect(placed.bounds).not.toBeNull()
  // MAIN read the saved size…
  expect(Math.abs(placed.bounds!.width - saved.width)).toBeLessThanOrEqual(2)
  expect(Math.abs(placed.bounds!.height - saved.height)).toBeLessThanOrEqual(2)
  // …and the window is still parked beyond every display, never maximized onto one.
  expect(placed.bounds!.x + placed.bounds!.width).toBeLessThanOrEqual(placed.leftmost)
  expect(placed.maximized).toBe(false)
  // A parked window's place is never saved over the user's.
  await app.close()
  expect(stored()['window_bounds']).toEqual(saved)
  await launch()
})

test('streams a chat response, filters think tags and persists across restart', async () => {
  await page.getByTestId('nav-tab-1').click()
  await expect(page.getByTestId('chat-screen')).toBeVisible()

  await page.getByTestId('chat-composer').fill('hello there')
  await page.getByTestId('chat-send').click()

  await expect(page.getByText('Hello from the mock provider')).toBeVisible({
    timeout: 20_000
  })
  // The reasoning is collapsed rather than inlined.
  await expect(page.getByTestId('thinking-section')).toBeVisible()
  await expect(page.getByText('hidden', { exact: true })).toHaveCount(0)

  // The conversation reaches the history panel.
  await expect(page.getByTestId('conversation-tree')).toContainText('hello there')

  await app.close()
  await launch()

  await page.getByTestId('nav-tab-1').click()
  await expect(page.getByTestId('conversation-tree')).toContainText('hello there', {
    timeout: 20_000
  })
  await page.getByTestId('conversation-tree').getByText('hello there').click()
  await expect(page.getByText('Hello from the mock provider')).toBeVisible()
})

test('cancels an in-flight run', async () => {
  await page.getByTestId('nav-tab-1').click()
  await page.getByTestId('chat-composer').fill('slow answer please')
  await page.getByTestId('chat-send').click()

  await page.getByTestId('chat-stop').click()
  await expect(page.getByTestId('chat-composer')).toBeVisible()
  // The partial text stays; the run just stops.
  await expect(page.getByTestId('chat-generating')).toHaveCount(0)
})

test('a run in flight: Stop wears its orbiting ring and the busy dots are the accent, in both designs', async () => {
  //. composer.md §3 (Generating): Stop has an orbiting ring in Signal and an
  // orbiting arc in Workbench, drawn 3px outside the 36px button. The shared hover host
  // clips its content, which hid the ring completely; the composer now lets it out. The
  // proof is in the pixels: accent-coloured pixels in the band just outside the button.
  // The three status dots are each prototype's own: Signal's 4px in the accent's text
  // strength (S composer.css:86), Workbench's 5px in the accent (W app.css:826). Workbench's
  // violet-to-rose pair is for controls that rewrite the prompt, not for a status.
  // Reduced motion holds the ring still and the press scale neutral, so the button's box is
  // not measured mid-scale; the ring is drawn either way.
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.getByTestId('nav-tab-1').click()
  for (const design of ['signal', 'workbench'] as const) {
    await page.getByTestId('theme-palette').click()
    await page.getByTestId(`design-option-${design}`).click()
    await expect
      .poll(() => page.evaluate(() => document.documentElement.dataset['design']))
      .toBe(design)
    if (await page.getByTestId('theme-menu').isVisible()) await page.keyboard.press('Escape')

    await page.getByTestId('chat-composer').fill(`slow answer please, in ${design}`)
    await page.getByTestId('chat-send').click()
    const stop = page.getByTestId('chat-stop')
    await expect(stop).toBeVisible()
    await page.mouse.move(2, 2)
    // The box must hold still across two frames before it is measured.
    await expect
      .poll(() =>
        stop.evaluate(
          (el) =>
            new Promise<string>((resolve) => {
              const first = JSON.stringify(el.getBoundingClientRect())
              requestAnimationFrame(() =>
                requestAnimationFrame(() =>
                  resolve(first === JSON.stringify(el.getBoundingClientRect()) ? 'still' : 'moving')
                )
              )
            })
        )
      )
      .toBe('still')
    const box = await stop.boundingBox()
    expect(box).not.toBeNull()
    if (box === null) return
    const margin = 8
    const shot = await page.screenshot({
      clip: { x: box.x - margin, y: box.y - margin, width: box.width + 2 * margin, height: box.height + 2 * margin }
    })
    const ringPixels = await page.evaluate(
      async ({ png, radius, margin: pad }) => {
        const img = new Image()
        img.src = `data:image/png;base64,${png}`
        await img.decode()
        const canvas = document.createElement('canvas')
        canvas.width = img.width
        canvas.height = img.height
        const ctx = canvas.getContext('2d')
        if (ctx === null) return -1
        ctx.drawImage(img, 0, 0)
        const accent = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim()
        const want = [1, 3, 5].map((i) => parseInt(accent.slice(i, i + 2), 16))
        const scale = img.width / (2 * (radius + pad))
        const centre = img.width / 2
        const data = ctx.getImageData(0, 0, img.width, img.height).data
        let count = 0
        for (let y = 0; y < img.height; y++) {
          for (let x = 0; x < img.width; x++) {
            const r = Math.hypot(x + 0.5 - centre, y + 0.5 - centre) / scale
            if (r < radius + 0.5 || r > radius + 3.5) continue
            const at = (y * img.width + x) * 4
            const near = want.every((v, i) => Math.abs((data[at + i] ?? 0) - v) < 48)
            if (near) count++
          }
        }
        return count
      },
      { png: shot.toString('base64'), radius: box.width / 2, margin }
    )
    expect(ringPixels, `${design}: accent pixels just outside Stop`).toBeGreaterThan(20)
    // The run was still in flight when the picture was taken.
    await expect(stop).toBeVisible()

    const dots = await page
      .getByTestId('chat-generating')
      .locator('.composer-dots > span')
      .evaluateAll((spans) =>
        spans.map((span) => `${getComputedStyle(span).backgroundColor} ${getComputedStyle(span).width}`)
      )
    // Signal's dots in every design: 4px, the accent's text strength.
    const token = '--accent-text'
    const colour = await page.evaluate((name) => {
      const probe = document.createElement('span')
      probe.style.backgroundColor = `var(${name})`
      document.body.append(probe)
      const resolved = getComputedStyle(probe).backgroundColor
      probe.remove()
      return resolved
    }, token)
    const dot = `${colour} 4px`
    expect(dots).toEqual([dot, dot, dot])

    // The mock's reply ends after two seconds; stop it if it is still running.
    await stop.click({ timeout: 2_000 }).catch(() => undefined)
    await expect(page.getByTestId('chat-generating')).toHaveCount(0)
  }
})

test('selects providers and models without an API key', async () => {
  await page.getByTestId('nav-tab-1').click()

  const providerSelect = page.getByTestId('provider-select')
  const rows = await optionRows(providerSelect)
  const options = rows.map((row) => row.value)
  // The Local Enhancer is on. This assertion used to prove `Wan2GP` was
  // absent; it now proves the opposite, in the position
  // `ConfigProvider._builtInProviders` gives it, under its user-facing label.
  expect(options).toContain('local_enhancer')
  expect(options[1]).toBe('local_enhancer')
  expect(rows[1]?.label).toBe('Built-in AI · Text')
  expect(options).toContain('OmniRoute')
  // Unsloth Studio, the seventeenth built-in; MiniMax, the eighteenth, offered last.
  expect(options[16]).toBe('Unsloth')
  expect(options[17]).toBe('MiniMax')
  expect(options).toHaveLength(18)

  await page.getByTestId('fetch-models').click()
  await expect(page.getByTestId('sidebar-model-other-model')).toBeVisible({
    timeout: 20_000
  })
  await page.getByTestId('sidebar-model-other-model').click()
  await expect(page.getByTestId('sidebar-model-other-model')).toHaveAttribute(
    'aria-checked',
    'true'
  )
})

/**
 * The Local Enhancer card and its settings dialog in the real app,
 * against a real `config.json`. Proves the provider survives the round trip
 * from defaults to disk to the redacted config, and that saving the advanced
 * settings writes the Flutter key names back into the file.
 */
test('opens the Local Enhancer settings from its API Settings card and saves', async () => {
  await page.getByTestId('nav-tab-1').click()
  await page.getByTestId('open-api-settings').click()
  await expect(page.getByTestId('api-settings')).toBeVisible()

  const card = page.getByTestId('api-card-local_enhancer')
  await expect(card).toBeVisible()
  await expect(card).toContainText('Built-in AI · Text')
  await card.getByRole('button').first().click()

  // the models' storage location is on the card itself, not in the advanced dialog,
  // and a choice is written to config.json at once, with no Save.
  for (const id of ['le-storage-appdata', 'le-storage-app_dir', 'le-storage-custom', 'le-storage-current']) {
    await expect(card.getByTestId(id)).toBeVisible()
  }
  await card.getByTestId('le-storage-app_dir').check()
  await expect
    .poll(
      () => {
        const config = JSON.parse(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')) as {
          providers: Record<string, Record<string, unknown>>
        }
        return config.providers['local_enhancer']?.['local_enhancer_storage_mode']
      },
      { timeout: 10_000 }
    )
    .toBe('app_dir')
  await card.getByTestId('le-storage-appdata').check()

  // A modal stacked on a modal (the measurements).
  await page.getByTestId('open-local-enhancer-settings').click()
  await expect(page.getByTestId('local-enhancer-config')).toBeVisible()

  // Every control the Flutter screen exposes is present.
  for (const id of [
    'le-model',
    'le-max-tokens',
    'le-temperature',
    'le-top-p',
    'le-seed',
    'le-build',
    'le-fetch-latest',
    'le-thinking-wrap'
  ]) {
    await expect(page.getByTestId(id)).toBeVisible()
  }
  await expect(page.getByTestId('local-enhancer-config').getByTestId('le-storage-appdata')).toHaveCount(0)

  await selectOption(page.getByTestId('le-model'), 'qwen35_9b_abliterated')
  await page.getByTestId('le-seed').fill('321')
  await page.getByTestId('le-fps-4').click()

  // The sliders are kit sliders, operable from the keyboard: one arrow press
  // is one step, and the value beside the slider follows.
  const tokens = page.getByTestId('le-max-tokens')
  const tokensBefore = Number(await tokens.inputValue())
  const tokensAfter = tokensBefore >= 4096 ? tokensBefore - 64 : tokensBefore + 64
  await tokens.focus()
  await page.keyboard.press(tokensBefore >= 4096 ? 'ArrowLeft' : 'ArrowRight')
  await expect(page.getByTestId('le-max-tokens-value')).toHaveText(String(tokensAfter))

  await page.getByTestId('le-save').click()
  await expect(page.getByTestId('local-enhancer-config')).toHaveCount(0)

  await expect
    .poll(
      () => {
        const config = JSON.parse(
          readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')
        ) as { providers: Record<string, Record<string, unknown>> }
        return config.providers['local_enhancer']
      },
      { timeout: 10_000 }
    )
    .toMatchObject({
      selected_models: ['qwen35_9b_abliterated'],
      local_enhancer_seed: 321,
      local_enhancer_video_fps: 4
    })

  await page.keyboard.press('Escape')
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('api-settings')).toHaveCount(0)
})

/**
 * The OmniRoute card in the real app, against a real `config.json` that
 * the ConfigStore just migrated. Proves the provider survives the round trip
 * from defaults to disk to the redacted config the renderer sees.
 */
test('shows the OmniRoute API Settings card with an optional key', async () => {
  await page.getByTestId('nav-tab-1').click()
  await page.getByTestId('open-api-settings').click()

  const card = page.getByTestId('api-card-OmniRoute')
  await expect(card).toBeVisible()
  await expect(card).toContainText('Local AI gateway')
  await expect(card).toContainText('API key optional')

  await card.getByText('OmniRoute', { exact: true }).click()
  await expect(page.getByTestId('base-url-OmniRoute')).toHaveValue(
    'http://localhost:20128'
  )
  await expect(page.getByTestId('api-key-OmniRoute')).toHaveAttribute(
    'placeholder',
    'Leave empty unless OmniRoute requires a key'
  )

  await page.keyboard.press('Escape')
})

test('creates and deletes a custom system prompt', async () => {
  await page.getByTestId('nav-tab-1').click()

  await page.getByRole('button', { name: 'Open Prompt Builder' }).click()
  const builder = page.getByTestId('prompt-builder')
  await builder.getByTestId('builder-content').fill('an e2e prompt body')
  await builder.getByTestId('builder-prompt-name').fill('E2E Prompt')
  await builder.getByTestId('builder-save').click()
  await page.keyboard.press('Escape')

  // It reaches disk.
  await expect
    .poll(() =>
      JSON.parse(
        readFileSync(join(dataRoot, 'data', 'system_prompts.json'), 'utf8')
      ) as Record<string, unknown>
    )
    .toHaveProperty('E2E Prompt')

  await page.getByRole('button', { name: 'Browse all system prompts' }).click()
  const browser = page.getByTestId('system-prompt-browser')
  await browser.getByTestId('browser-prompt-E2E Prompt').click()
  await browser.getByTestId('browser-delete-prompt').click()
  await page.getByTestId('browser-delete-confirm').click()

  await expect
    .poll(() =>
      Object.keys(
        JSON.parse(
          readFileSync(join(dataRoot, 'data', 'system_prompts.json'), 'utf8')
        ) as Record<string, unknown>
      )
    )
    .not.toContain('E2E Prompt')
})

test('persists the theme across a restart', async () => {
  await page.getByTestId('cycle-theme').click()
  await expect
    .poll(() =>
      (
        JSON.parse(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')) as {
          theme_mode: string
        }
      ).theme_mode
    )
    .toBe('light')

  await app.close()
  await launch()

  await expect
    .poll(() => page.evaluate(() => document.documentElement.dataset['theme']))
    .toBe('light')
})

test('persists the design across a restart', async () => {
  // a fresh install starts in Signal, from the first paint.
  await expect
    .poll(() => page.evaluate(() => document.documentElement.dataset['design']))
    .toBe('signal')

  await page.getByTestId('theme-palette').click()
  const workbench = page.getByTestId('design-option-workbench')
  await expect(workbench).toHaveAttribute('aria-checked', 'false')
  await workbench.click()

  await expect
    .poll(() => page.evaluate(() => document.documentElement.dataset['design']))
    .toBe('workbench')
  await expect
    .poll(
      () =>
        (
          JSON.parse(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')) as {
            design_style?: string
          }
        ).design_style
    )
    .toBe('workbench')

  await app.close()
  await launch()

  await expect
    .poll(() => page.evaluate(() => document.documentElement.dataset['design']))
    .toBe('workbench')
  await page.getByTestId('theme-palette').click()
  await expect(page.getByTestId('design-option-workbench')).toHaveAttribute('aria-checked', 'true')
})

test('picks a theme from its thumbnail card with the reveal, keeping unsent text', async () => {
  const storedTheme = (): string | undefined =>
    (JSON.parse(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')) as { theme_name?: string })
      .theme_name
  const accent = (): Promise<string> =>
    page.evaluate(() => document.documentElement.style.getPropertyValue('--accent'))
  const transition = (): Promise<string | null> =>
    page.evaluate(() => document.documentElement.dataset['themeTransition'] ?? null)
  // Counts every time a transition marks <html>, so "it ran" and "it did not" are both provable.
  const watchTransitions = (): Promise<void> =>
    page.evaluate(() => {
      const marks = window as unknown as Record<string, unknown>
      const root = document.documentElement
      marks['__themeTransitions'] = 0
      new MutationObserver(() => {
        if (root.dataset['themeTransition'] !== undefined) {
          marks['__themeTransitions'] = (marks['__themeTransitions'] as number) + 1
        }
      }).observe(root, { attributes: true, attributeFilter: ['data-theme-transition'] })
    })
  const transitionsSeen = (): Promise<number> =>
    page.evaluate(() => (window as unknown as Record<string, number>)['__themeTransitions'] ?? 0)

  await page.getByTestId('nav-tab-1').click()
  const editor = page.getByTestId('chat-composer')
  await editor.fill('typed, not sent')
  await page.evaluate(() => {
    ;(window as unknown as Record<string, unknown>)['__themeBody'] = document.querySelector(
      '[data-testid="page-body"]'
    )
  })
  const before = await accent()

  await page.getByTestId('theme-palette').click()
  const ocean = page.getByTestId('theme-option-ocean')
  await expect(ocean).toHaveAttribute('aria-checked', 'false')
  await watchTransitions()
  await ocean.click()

  await expect.poll(accent).not.toBe(before)
  await expect.poll(storedTheme).toBe('ocean')
  await expect(ocean).toHaveAttribute('aria-checked', 'true')
  // The transition ran, and it always lets go of <html> when it is done.
  expect(await transitionsSeen()).toBeGreaterThan(0)
  await expect.poll(transition).toBeNull()
  // Nothing remounted under it.
  await expect(editor).toHaveValue('typed, not sent')
  expect(
    await page.evaluate(
      () =>
        (window as unknown as Record<string, unknown>)['__themeBody'] ===
        document.querySelector('[data-testid="page-body"]')
    )
  ).toBe(true)

  // With reduced motion the theme changes with no transition at all.
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await watchTransitions()
  await page.getByTestId('theme-option-rose').click()
  await expect.poll(storedTheme).toBe('rose')
  expect(await transitionsSeen()).toBe(0)
  await page.emulateMedia({ reducedMotion: 'no-preference' })

  // The custom theme: a colour typed as hex repaints the window and is stored.
  await page.getByTestId('theme-option-custom').click()
  await expect.poll(storedTheme).toBe('custom')
  await expect.poll(transition).toBeNull()
  await page.getByTestId('theme-custom-hex').fill('#d6336c')
  await expect
    .poll(
      () =>
        (
          JSON.parse(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')) as {
            custom_accent_color?: string
          }
        ).custom_accent_color
    )
    .toBe('#d6336c')
  const custom = await accent()

  await app.close()
  await launch()
  await expect.poll(accent).toBe(custom)
})

test('Workbench paints its own body type and accent the moment it is picked', async () => {
  const read = (): Promise<{
    design: string | undefined
    fontSize: string
    accent: string
    accentText: string
    slowest: string
  }> =>
    page.evaluate(() => {
      const root = getComputedStyle(document.documentElement)
      return {
        design: document.documentElement.dataset['design'],
        fontSize: getComputedStyle(document.body).fontSize,
        accent: root.getPropertyValue('--accent').trim(),
        accentText: root.getPropertyValue('--accent-text').trim(),
        slowest: root.getPropertyValue('--dur-4').trim()
      }
    })

  await expect.poll(async () => (await read()).design).toBe('signal')
  const signal = await read()
  expect(signal.fontSize).toBe('13px')
  expect(signal.accent).toMatch(/^#[0-9a-f]{6}$/)
  // Motion is Workbench's in every design, so the slowest step does not change.
  expect(signal.slowest).toBe('380ms')

  // A marker on the window proves the switch is not a reload.
  await page.evaluate(() => {
    ;(window as unknown as { __designSwitchMarker?: boolean }).__designSwitchMarker = true
  })
  await page.getByTestId('theme-palette').click()
  await page.getByTestId('design-option-workbench').click()

  await expect.poll(async () => (await read()).design).toBe('workbench')
  const workbench = await read()
  expect(workbench.fontSize).toBe('14px')
  expect(workbench.fontSize).not.toBe(signal.fontSize)
  expect(workbench.accent).toMatch(/^#[0-9a-f]{6}$/)
  expect(workbench.accent).not.toBe(signal.accent)
  expect(workbench.accentText).not.toBe(signal.accentText)
  expect(workbench.slowest).toBe('380ms')
  expect(
    await page.evaluate(
      () => (window as unknown as { __designSwitchMarker?: boolean }).__designSwitchMarker
    )
  ).toBe(true)
})

test('a grown composer takes the new design’s height the moment the design changes', async () => {
  //. The composer measures its text in a layout effect. The design's
  // static type (font size, padding) must already be on <html> when it does, or the
  // composer keeps the height the old design's type gave it until the text changes.
  await page.getByTestId('nav-tab-1').click()
  const editor = page.getByTestId('chat-composer')
  await expect(editor).toBeVisible()
  const draft = Array.from({ length: 5 }, (_, i) => `Line ${i + 1} of a draft that makes the composer grow.`).join('\n')
  const height = (): Promise<number> => editor.evaluate((el) => el.getBoundingClientRect().height)
  await editor.fill(draft)
  for (const design of ['workbench', 'signal'] as const) {
    await page.getByTestId('theme-palette').click()
    await page.getByTestId(`design-option-${design}`).click()
    await expect
      .poll(() => page.evaluate(() => document.documentElement.dataset['design']))
      .toBe(design)
    if (await page.getByTestId('theme-menu').isVisible()) await page.keyboard.press('Escape')
    const afterSwitch = await height()
    // Changing the text and changing it back measures it again, in the design on screen.
    await editor.fill(`${draft}.`)
    await editor.fill(draft)
    const remeasured = await height()
    expect(Math.abs(afterSwitch - remeasured)).toBeLessThan(0.5)
    // the painted lines are the ones the auto-grow computes with (15px at 1.55)
    // in every design, so the arithmetic and the drawing cannot drift apart.
    const painted = await editor.evaluate((el) => {
      const style = getComputedStyle(el)
      return { fontSize: style.fontSize, lineHeight: style.lineHeight }
    })
    expect(painted, design).toEqual({ fontSize: '15px', lineHeight: '23.25px' })
  }
})

test('persists panel layout across a restart', async () => {
  await page.keyboard.press('Control+b')
  await expect(page.getByTestId('collapsed-settings-rail')).toBeVisible()

  await expect
    .poll(
      () =>
        (
          JSON.parse(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')) as {
            settings_sidebar_collapsed: boolean
          }
        ).settings_sidebar_collapsed,
      { timeout: 10_000 }
    )
    .toBe(true)

  await app.close()
  await launch()
  await expect(page.getByTestId('collapsed-settings-rail')).toBeVisible()
})

test('remembers a collapsed navigation across a restart', async () => {
  // the title bar's navigation toggle writes `nav_pane_collapsed`.
  const nav = page.getByTestId('nav-pane')
  await expect(nav).not.toHaveAttribute('data-rail', 'true')
  await page.getByTestId('toggle-nav').click()
  await expect(nav).toHaveAttribute('data-rail', 'true')
  await expect
    .poll(
      () =>
        (
          JSON.parse(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')) as {
            nav_pane_collapsed?: boolean
          }
        ).nav_pane_collapsed,
      { timeout: 10_000 }
    )
    .toBe(true)

  await app.close()
  await launch()
  await expect(page.getByTestId('nav-pane')).toHaveAttribute('data-rail', 'true')
  await expect(page.getByTestId('toggle-nav')).toHaveAttribute('aria-expanded', 'false')
  // Every tab is still reachable from the rail.
  await page.getByTestId('nav-tab-1').click()
  await expect(page.getByTestId('chat-screen')).toBeVisible()
})

test('stores an attachment under the temp images root and previews it', async () => {
  const source = join(dataRoot, 'sample.png')
  writeFileSync(
    source,
    Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
      'base64'
    )
  )

  await page.getByTestId('nav-tab-1').click()
  // Drive the store directly: the OS file picker cannot be automated, and the
  // path under test is the store → IPC → main copy, not the dialog itself.
  await page.evaluate(async (path) => {
    const api = (window as unknown as { api: Window['api'] }).api
    await api.files.storeImage(path, 'sample.png')
  }, source)

  const stored = await page.evaluate(async (path) => {
    const api = (window as unknown as { api: Window['api'] }).api
    const [attachment] = await api.files.storeImage(path, 'sample.png')
    return attachment ?? null
  }, source)

  expect(stored?.path).toContain('temp_images')
  expect(stored?.name).toBe('sample.png')

  const dataUrl = await page.evaluate(async (path) => {
    const api = (window as unknown as { api: Window['api'] }).api
    return api.files.readAsDataUrl(path)
  }, stored!.path)
  expect(dataUrl).toContain('data:image/png;base64,')
})

test('refuses to delete a file outside the temp roots', async () => {
  const outside = join(dataRoot, 'not-a-temp-file.txt')
  writeFileSync(outside, 'keep me', 'utf8')

  const rejected = await page.evaluate(async (path) => {
    const api = (window as unknown as { api: Window['api'] }).api
    try {
      await api.files.deleteUploaded(path)
      return false
    } catch {
      return true
    }
  }, outside)

  expect(rejected).toBe(true)
  expect(readFileSync(outside, 'utf8')).toBe('keep me')
})

test('opens Recommended Models and About from the nav footer', async () => {
  await page.getByTestId('nav-recommended-models').click()
  const models = page.getByTestId('recommended-models-dialog')
  await expect(models).toBeVisible()
  await expect(models).toContainText('Recommended Vision Models')
  await expect(models).toContainText('ollama pull gemma3:27b')
  await expect(models).toContainText('gemini-2.5-flash-lite')
  await page.keyboard.press('Escape')
  await expect(models).toHaveCount(0)

  await page.getByTestId('nav-about').click()
  const about = page.getByTestId('about-dialog')
  await expect(about).toBeVisible()
  // The version pill is filled from MAIN, so it is the version the app reports.
  const version = await page.evaluate(() => window.api.app.version())
  await expect(about.getByTestId('about-version')).toHaveText(`v${version}`)
  await expect(about).toContainText('PolyForm Noncommercial')
  await about.getByTestId('about-close').click()
  await expect(about).toHaveCount(0)
})

test('the nav footer theme item cycles through all three modes', async () => {
  const item = page.getByTestId('nav-theme')
  const themeMode = (): string =>
    (
      JSON.parse(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')) as {
        theme_mode: string
      }
    ).theme_mode

  const LABELS: Record<string, string> = {
    system: 'Theme: System',
    light: 'Theme: Light',
    dark: 'Theme: Dark'
  }
  const ORDER = ['system', 'light', 'dark'] as const

  // Start from whatever this run has left behind rather than assuming, and end
  // one full cycle later on the same mode, so nothing downstream inherits a
  // changed theme.
  const start = themeMode()
  let mode = start
  for (let step = 0; step < ORDER.length; step += 1) {
    await expect(item).toHaveAttribute('aria-label', LABELS[mode]!)
    // the kit tooltip names the item now, so its accessible name is the label.
    await expect(item).toHaveAccessibleName(LABELS[mode]!)
    const next = ORDER[(ORDER.indexOf(mode as (typeof ORDER)[number]) + 1) % ORDER.length]!
    await item.click()
    await expect.poll(themeMode, { timeout: 10_000 }).toBe(next)
    mode = next
  }

  expect(mode).toBe(start)
  await expect(item).toHaveAttribute('aria-label', LABELS[start]!)
})

/**
 * The 800×600 minimum, in both designs. The
 * window is narrower than either design's rail breakpoint, so the navigation is its rail:
 * every tab and every footer trigger is fully on screen without scrolling, and every action
 * a design tucks into a menu is one click away and fully visible once the menu is open.
 */
for (const design of ['signal', 'workbench'] as const) {
  test(`every nav rail item stays on screen at the minimum window size (${design})`, async () => {
    if (design === 'workbench') {
      await page.getByTestId('theme-palette').click()
      await page.getByTestId('design-option-workbench').click()
      await expect
        .poll(() => page.evaluate(() => document.documentElement.dataset['design']))
        .toBe('workbench')
      await page.keyboard.press('Escape')
    }
    await app.evaluate(async ({ BrowserWindow }) => {
      const win = BrowserWindow.getAllWindows()[0]
      win?.unmaximize()
      win?.setSize(800, 600)
    })
    await expect
      .poll(() => page.evaluate(() => window.innerHeight))
      .toBeLessThanOrEqual(600)

    const nav = page.getByTestId('nav-pane')
    await expect(nav).toHaveAttribute('data-rail', 'true')
    expect(await nav.evaluate((node) => node.scrollHeight <= node.clientHeight)).toBe(true)
    // The first and the last of the nine tabs, then the footer's triggers.
    const footer = design === 'signal' ? ['nav-more'] : ['nav-recommended-models', 'nav-help', 'nav-theme']
    for (const id of ['nav-tab-0', 'nav-tab-8', ...footer]) {
      await expect(page.getByTestId(id)).toBeInViewport({ ratio: 1 })
    }

    // The grouped actions: Signal's "More" holds all four, Workbench's "Help" two.
    const menu = design === 'signal' ? 'nav-more' : 'nav-help'
    const grouped =
      design === 'signal'
        ? ['nav-recommended-models', 'nav-shortcuts', 'nav-about', 'nav-theme']
        : ['nav-shortcuts', 'nav-about']
    await page.getByTestId(menu).click()
    for (const id of grouped) {
      await expect(page.getByTestId(id)).toBeInViewport({ ratio: 1 })
    }

    await page.getByTestId('nav-about').click()
    await expect(page.getByTestId('about-dialog')).toBeVisible()
    await page.getByTestId('about-close').click()
    await expect(page.getByTestId('about-dialog')).toHaveCount(0)
  })
}

test('exposes no privileged Node APIs to the renderer', async () => {
  const surface = await page.evaluate(() => {
    const w = window as unknown as Record<string, unknown>
    return {
      hasRequire: typeof w['require'] !== 'undefined',
      hasProcess: typeof w['process'] !== 'undefined',
      hasIpcRenderer: typeof w['ipcRenderer'] !== 'undefined',
      hasModule: typeof w['module'] !== 'undefined',
      apiKeys: Object.keys((w['api'] ?? {}) as Record<string, unknown>).sort()
    }
  })

  expect(surface.hasRequire).toBe(false)
  expect(surface.hasProcess).toBe(false)
  expect(surface.hasIpcRenderer).toBe(false)
  expect(surface.hasModule).toBe(false)
  // The full allow-list, and nothing beyond it.
  expect(surface.apiKeys).toEqual([
    'app',
    'bulkAnalysis',
    'config',
    'conversations',
    'files',
    'folders',
    'localEnhancer',
    'promptLibrary',
    'prompts',
    'providers',
    'shell',
    'storage',
    'svgGeneration',
    'universalPrompts',
    'window'
  ])
})

test('never sends an API key to the renderer', async () => {
  await page.evaluate(async () => {
    const api = (window as unknown as { api: Window['api'] }).api
    await api.config.setProviderApiKey('OpenAI', 'sk-super-secret')
  })

  const serialised = await page.evaluate(async () => {
    const api = (window as unknown as { api: Window['api'] }).api
    return JSON.stringify(await api.config.get())
  })

  expect(serialised).not.toContain('sk-super-secret')
  expect(serialised).toContain('"has_api_key":true')
  // …while the key really did reach disk.
  expect(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')).toContain(
    'sk-super-secret'
  )
})

/**
 * Home end to end: it loads the real 2 MB bundled catalog through MAIN, renders
 * every section, and its links reach the routes that exist.
 */
test('Home loads against the real catalog and links to the existing routes', async () => {
  await expect(page.getByTestId('home-dashboard')).toBeVisible()
  await expect(page.getByTestId('tab-placeholder')).toHaveCount(0)

  await expect(page.getByRole('heading', { name: 'AI Prompt Writer' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Recent Sessions' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Capabilities' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Creative Examples' })).toBeVisible()
  await expect(page.getByTestId('home-launch-tile')).toHaveCount(8)
  await expect(page.getByTestId('home-capability-card')).toHaveCount(5)

  // The bundled catalog really parsed: the carousel is full rather than showing
  // the three fallback examples.
  await expect(page.getByTestId('home-example-card')).toHaveCount(10, { timeout: 20_000 })

  // A fresh profile has no sessions at all.
  await expect(page.getByTestId('home-recent-empty')).toContainText(
    'Your recent conversations will appear here.'
  )

  // Hero CTA → the real Chat screen.
  await page.getByTestId('home-new-conversation').click()
  await expect(page.getByTestId('chat-screen')).toBeVisible()

  // A conversation made in Chat comes back as a Recent Sessions entry, and
  // opening it loads that conversation.
  await page.getByTestId('chat-composer').fill('home e2e conversation')
  await page.getByTestId('chat-send').click()
  await expect(page.getByText('Hello from the mock provider')).toBeVisible({
    timeout: 20_000
  })

  await page.getByTestId('nav-tab-0').click()
  const tile = page.getByTestId('home-recent-tile').first()
  await expect(tile).toContainText('home e2e conversation', { timeout: 20_000 })
  await expect(tile).toContainText('Chat · just now')
  await tile.click()
  await expect(page.getByTestId('chat-screen')).toBeVisible()
  await expect(page.getByText('Hello from the mock provider')).toBeVisible()

  // Every quick-launch tile reaches its tab.
  await page.getByTestId('nav-tab-0').click()
  // the tile also says what its tool rests on, so it is found by its title.
  await page.getByTestId('home-launch-tile').filter({ has: page.getByText('Studio', { exact: true }) }).click()
  await expect(page.getByTestId('release-only')).toBeVisible()

  await page.getByTestId('nav-tab-0').click()
  await page.getByTestId('home-launch-tile').filter({ hasText: 'SVG Studio' }).click()
  await expect(page.getByTestId('svg-studio')).toBeVisible()

  await page.getByTestId('nav-tab-0').click()
  await page.getByTestId('home-launch-tile').filter({ hasText: 'PromptFill' }).click()
  await expect(page.getByTestId('release-only')).toBeVisible()

  // "View All" and the Local Enhancer capability card both land on Chat.
  await page.getByTestId('nav-tab-0').click()
  await page.getByTestId('home-view-all').click()
  await expect(page.getByTestId('chat-screen')).toBeVisible()

  await page.getByTestId('nav-tab-0').click()
  await page.getByTestId('home-capability-card').filter({ hasText: 'Built-in AI · Text' }).click()
  await expect(page.getByTestId('chat-screen')).toBeVisible()
})

test('captures Home screenshots at the reference sizes and themes', async ({}, testInfo) => {
  for (const theme of ['light', 'dark'] as const) {
    await page.evaluate(async (mode) => {
      const api = (window as unknown as { api: Window['api'] }).api
      await api.config.patch({ theme_mode: mode })
    }, theme)

    for (const [label, size] of [
      ['1600x1000', { width: 1600, height: 1000 }],
      ['1280x800', { width: 1280, height: 800 }],
      ['900x800', { width: 900, height: 800 }]
    ] as const) {
      await app.evaluate(async ({ BrowserWindow }, bounds) => {
        const win = BrowserWindow.getAllWindows()[0]
        win?.unmaximize()
        win?.setContentSize(bounds.width, bounds.height)
      }, size)

      await page.getByTestId('nav-tab-0').click()
      await expect(page.getByTestId('home-dashboard')).toBeVisible()
      await expect(page.getByTestId('home-example-card').first()).toBeVisible({
        timeout: 20_000
      })
      // Written to a stable path as well as attached: the `list` reporter keeps
      // no attachment store, and these are the workflow's visual evidence.
      const file = join('test-results', 'screenshots', `home-${theme}-${label}.png`)
      mkdirSync(join('test-results', 'screenshots'), { recursive: true })
      await testInfo.attach(`home-${theme}-${label}`, {
        body: await page.screenshot({ path: file }),
        contentType: 'image/png'
      })
    }
  }

  // The lower half — Capabilities and the Creative Examples carousel — needs a
  // scrolled capture to appear at all.
  await page.getByTestId('home-scroll').evaluate((node) => {
    node.scrollTop = node.scrollHeight
  })
  await expect(page.getByRole('heading', { name: 'Creative Examples' })).toBeInViewport()
  const scrolled = join('test-results', 'screenshots', 'home-dark-scrolled.png')
  await testInfo.attach('home-dark-scrolled', {
    body: await page.screenshot({ path: scrolled }),
    contentType: 'image/png'
  })
})

test('captures shell and chat screenshots', async ({}, testInfo) => {
  await page.getByTestId('nav-tab-1').click()
  await expect(page.getByTestId('chat-screen')).toBeVisible()
  await testInfo.attach('shell-chat-empty', {
    body: await page.screenshot(),
    contentType: 'image/png'
  })

  await page.getByTestId('chat-composer').fill('screenshot me')
  await page.getByTestId('chat-send').click()
  await expect(page.getByText('Hello from the mock provider')).toBeVisible({
    timeout: 20_000
  })
  await testInfo.attach('shell-chat-response', {
    body: await page.screenshot(),
    contentType: 'image/png'
  })
})

/**
 * SVG Studio end to end. The screen uses the **chat** provider, which the seeded
 * config points at the mock server, so this drives the real main-side pipeline:
 * request shaping, `_extractSvg`, the sanitising pass, and the export path down
 * to the bytes on disk.
 */
async function openSvgStudio(): Promise<void> {
  await page.getByTestId('nav-tab-5').click()
  await expect(page.getByTestId('svg-studio')).toBeVisible()
}

const ONE_PIXEL_PNG =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='

/** The preview frame has to have rendered before it can be captured. */
async function waitForPreview(): Promise<void> {
  await expect
    .poll(
      async () => page.frameLocator('[data-testid="svg-preview-frame"]').locator('svg').count(),
      { timeout: 20_000 }
    )
    .toBe(1)
}

test('generates an SVG through the real provider path and renders it in a sandboxed frame', async () => {
  await openSvgStudio()
  await expect(page.getByTestId('svg-provider-model')).toHaveText('Free: mock-model')

  await page.getByTestId('svg-prompt-input').fill('a violet planet')
  await page.getByTestId('svg-send').click()

  await expect(page.getByTestId('svg-result-card')).toBeVisible({ timeout: 20_000 })
  await expect(page.getByTestId('svg-result-prompt')).toHaveText('a violet planet')
  // The preview is a cross-origin sandbox, not inline markup in the app document.
  const frame = page.getByTestId('svg-preview-frame')
  await expect(frame).toHaveAttribute('sandbox', 'allow-scripts')
  await expect(frame).toHaveAttribute('src', './svg-frame.html')
  // And it really rendered: the frame's own document holds the circle.
  await expect
    .poll(
      async () =>
        page.frameLocator('[data-testid="svg-preview-frame"]').locator('svg circle').count(),
      { timeout: 20_000 }
    )
    .toBe(1)

  // Nothing was persisted — `_results` lives only in the screen, and the tab has
  // no history panel of its own.
  await expect(page.getByTestId('session-tree')).toHaveCount(0)
})

test('sanitises hostile SVG before it reaches the preview or the disk', async () => {
  svgReply = {
    status: 200,
    delayMs: 0,
    content: [
      '<svg viewBox="0 0 24 24" onload="window.__pwned = true">',
      '<script>window.__pwned = true</script>',
      '<image href="https://evil.test/pixel.png"/>',
      '<foreignObject><iframe src="https://evil.test"></iframe></foreignObject>',
      '<circle cx="12" cy="12" r="10" fill="#0f0"/>',
      '</svg>'
    ].join('')
  }

  await openSvgStudio()
  await page.getByTestId('svg-prompt-input').fill('trust me')
  await page.getByTestId('svg-send').click()
  await expect(page.getByTestId('svg-result-card')).toBeVisible({ timeout: 20_000 })

  const destination = join(dataRoot, 'sanitised.svg')
  await app.evaluate(async ({ dialog }, filePath) => {
    dialog.showSaveDialog = async () => ({ canceled: false, filePath })
  }, destination)
  await page.getByTestId('svg-download').click()
  await expect(page.getByTestId('snackbar')).toContainText('SVG saved successfully.')
  await expect.poll(() => existsSync(destination)).toBe(true)

  // What the user saves is what the app rendered, and neither carries script, an
  // inline handler, or a reference that leaves the document.
  const saved = readFileSync(destination, 'utf8')
  expect(saved).not.toContain('script')
  expect(saved.toLowerCase()).not.toContain('onload')
  expect(saved).not.toContain('evil.test')
  expect(saved.toLowerCase()).not.toContain('foreignobject')
  expect(saved).toContain('<circle')

  // The handler never ran in the app document either.
  expect(await page.evaluate(() => '__pwned' in window)).toBe(false)
})

test('reports a failed SVG request without adding a card', async () => {
  await openSvgStudio()
  await page.evaluate(async (url: string) => {
    const api = (window as unknown as { api: Window['api'] }).api
    await api.config.patch({ providerBaseUrl: { provider: 'Free', url } })
  }, 'http://127.0.0.1:1')

  await page.getByTestId('svg-prompt-input').fill('this will fail')
  await page.getByTestId('svg-send').click()

  await expect(page.getByTestId('snackbar')).toContainText('Failed to generate SVG:', {
    timeout: 20_000
  })
  // Same unwrapping contract as the image and video cards.
  await expect(page.getByTestId('snackbar')).not.toContainText('invoking remote method')
  await expect(page.getByTestId('svg-result-card')).toHaveCount(0)
  // The prompt survives a failure — the clears at `:186-189` are skipped.
  await expect(page.getByTestId('svg-prompt-input')).toHaveValue('this will fail')
})

test('Stop aborts an in-flight SVG run and reports nothing', async () => {
  svgReply = { status: 200, delayMs: 5_000, content: '<svg viewBox="0 0 1 1"><rect/></svg>' }
  await openSvgStudio()
  await page.getByTestId('svg-prompt-input').fill('slow one')
  await page.getByTestId('svg-send').click()

  await expect(page.getByTestId('svg-send')).toHaveAttribute('aria-label', 'Stop generation')
  await page.getByTestId('svg-send').click()
  await expect(page.getByTestId('svg-send')).toHaveAttribute('aria-label', 'Generate SVG')

  await page.waitForTimeout(6_000)
  await expect(page.getByTestId('svg-result-card')).toHaveCount(0)
  await expect(page.getByTestId('snackbar')).toHaveCount(0)
})

test('exports a PNG captured from the preview frame to a chosen destination', async () => {
  await openSvgStudio()
  await page.getByTestId('svg-prompt-input').fill('Retro Camera')
  await page.getByTestId('svg-send').click()
  await expect(page.getByTestId('svg-result-card')).toBeVisible({ timeout: 20_000 })
  await waitForPreview()

  const destination = join(dataRoot, 'export.png')
  await app.evaluate(async ({ dialog }, filePath) => {
    dialog.showSaveDialog = async () => ({ canceled: false, filePath })
  }, destination)

  await page.getByTestId('svg-export-menu').click()
  await page.getByTestId('svg-export-png').click()
  await expect(page.getByTestId('snackbar')).toContainText('PNG saved successfully.', {
    timeout: 20_000
  })
  await expect.poll(() => existsSync(destination)).toBe(true)
  // Real PNG bytes, captured inside the frame and written by MAIN.
  expect(readFileSync(destination).subarray(1, 4).toString()).toBe('PNG')
})

test('attaches a reference image and sends it with the request', async () => {
  await openSvgStudio()
  const reference = join(dataRoot, 'reference.png')
  writeFileSync(reference, Buffer.from(ONE_PIXEL_PNG, 'base64'))

  await app.evaluate(async ({ dialog }, filePath) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [filePath] })
  }, reference)

  await page.getByTestId('svg-attach').click()
  await expect(page.getByTestId('svg-reference-tile')).toBeVisible({ timeout: 20_000 })
  await expect(page.getByTestId('svg-reference-tile')).toContainText('Reference')

  // With no typed prompt the model is asked to recreate the image, and the card
  // is labelled `Image reference` — two different fallbacks, both reproduced.
  await page.getByTestId('svg-send').click()
  await expect(page.getByTestId('svg-result-card')).toBeVisible({ timeout: 20_000 })
  await expect(page.getByTestId('svg-result-prompt')).toHaveText('Image reference')
  await expect(page.getByTestId('svg-reference-tile')).toHaveCount(0)
})

test('captures SVG Studio screenshots', async ({}, testInfo) => {
  mkdirSync(join('test-results', 'screenshots'), { recursive: true })

  for (const theme of ['light', 'dark'] as const) {
    await page.evaluate(async (mode) => {
      const api = (window as unknown as { api: Window['api'] }).api
      await api.config.patch({ theme_mode: mode })
    }, theme)

    await page.getByTestId('nav-tab-5').click()
    await expect(page.getByTestId('svg-studio')).toBeVisible()
    const empty = join('test-results', 'screenshots', `svg-studio-${theme}-empty.png`)
    await testInfo.attach(`svg-studio-${theme}-empty`, {
      body: await page.screenshot({ path: empty }),
      contentType: 'image/png'
    })
  }

  await openSvgStudio()
  await page.getByTestId('svg-prompt-input').fill('a violet planet')
  await page.getByTestId('svg-send').click()
  await expect(page.getByTestId('svg-result-card')).toBeVisible({ timeout: 20_000 })
  await waitForPreview()
  const result = join('test-results', 'screenshots', 'svg-studio-dark-result.png')
  await testInfo.attach('svg-studio-dark-result', {
    body: await page.screenshot({ path: result }),
    contentType: 'image/png'
  })
})

// ---------------------------------------------------------------------------
// the interface size: one zoom for the whole window, stored as `ui_zoom`
// ---------------------------------------------------------------------------
//
// Ctrl + wheel and the zoom chords are heard in MAIN, on `zoom-changed` and
// `before-input-event`. Chromium raises neither for the synthetic input Playwright
// sends (a devtools key event skips the browser's pre-handling, and a devtools wheel
// carries no zoom action), so these tests raise the two events on the window
// themselves and prove everything from there on: the stored value, the window's zoom,
// the toast and the restart. That real keys and a real wheel raise them, and that a
// wheel the page claims does not, was checked against this build with operating-system
// input when the feature landed.

/**
 * `ui_zoom` as MAIN last stored it. MAIN replaces config.json by renaming a temporary copy over
 * it (`writeFileAtomicallySync`), and on Windows, when the rename is refused because a reader
 * holds the file, it deletes the old file and renames again. A read that lands in that moment
 * finds no file, or one being deleted: it is read again a little later, never taken for the
 * stored value. A file that stays unreadable still fails the test.
 */
const storedUiZoom = async (): Promise<number | undefined> => {
  let lastError: unknown
  for (let attempt = 0; attempt < 20; attempt += 1) {
    try {
      return (
        JSON.parse(readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')) as {
          ui_zoom?: number
        }
      ).ui_zoom
    } catch (error) {
      lastError = error
      await new Promise((resolve) => setTimeout(resolve, 50))
    }
  }
  throw lastError
}

const windowZoomFactor = (): Promise<number> =>
  app.evaluate(
    ({ BrowserWindow }) => BrowserWindow.getAllWindows()[0]?.webContents.getZoomFactor() ?? 0
  )

/** A Ctrl chord as MAIN sees it arrive. Answers whether MAIN kept it from the page. */
const pressZoomChord = (key: string, code: string): Promise<boolean> =>
  app.evaluate(
    ({ BrowserWindow }, input) => {
      let prevented = false
      BrowserWindow.getAllWindows()[0]?.webContents.emit(
        'before-input-event',
        {
          preventDefault: () => {
            prevented = true
          }
        },
        { type: 'keyDown', control: true, alt: false, meta: false, shift: false, ...input }
      )
      return prevented
    },
    { key, code }
  )

/** One notch of the wheel with Ctrl held, as Chromium reports it when no part claims it. */
const turnZoomWheel = (direction: 'in' | 'out'): Promise<void> =>
  app.evaluate(({ BrowserWindow }, zoomDirection) => {
    BrowserWindow.getAllWindows()[0]?.webContents.emit('zoom-changed', {}, zoomDirection)
  }, direction)

test('the zoom chords move the interface size, and it survives a restart', async () => {
  expect(await windowZoomFactor()).toBeCloseTo(1, 5)
  const widthAtDefault = await page.evaluate(() => window.innerWidth)

  // MAIN keeps the chord, so the default menu's own unsaved zoom never runs beside it.
  expect(await pressZoomChord('=', 'Equal')).toBe(true)
  await expect.poll(storedUiZoom).toBe(110)
  await expect.poll(windowZoomFactor).toBeCloseTo(1.1, 5)
  // The same window holds fewer CSS pixels: everything in it grew together.
  await expect
    .poll(() => page.evaluate(() => window.innerWidth))
    .toBe(Math.round(widthAtDefault / 1.1))
  // A change made without a control says what it did.
  await expect(page.getByTestId('snackbar').filter({ hasText: '110%' })).toBeVisible()

  await pressZoomChord('+', 'NumpadAdd')
  await expect.poll(storedUiZoom).toBe(120)
  // The second step rewrites the first step's toast rather than stacking under it.
  await expect(page.getByTestId('snackbar')).toHaveCount(1)
  await expect(page.getByTestId('snackbar')).toContainText('120%')

  await pressZoomChord('-', 'Minus')
  await expect.poll(storedUiZoom).toBe(110)

  // Any other chord is the page's: Ctrl+1 still switches tab.
  expect(await pressZoomChord('1', 'Digit1')).toBe(false)
  expect(await storedUiZoom()).toBe(110)

  await app.close()
  await launch()

  expect(await windowZoomFactor()).toBeCloseTo(1.1, 5)
  // Chromium keeps zoom per URL and every tab is its own URL, so the size has to be
  // carried across a tab switch: without that the window falls back to 100% here.
  const widthAtStoredSize = await page.evaluate(() => window.innerWidth)
  for (const [chord, tab] of [
    ['Control+Digit2', 1],
    ['Control+Digit8', 7],
    ['Control+Digit1', 0]
  ] as const) {
    await page.keyboard.press(chord)
    await expect(page.getByTestId(`nav-tab-${tab}`)).toHaveAttribute('aria-selected', 'true')
    await expect.poll(windowZoomFactor).toBeCloseTo(1.1, 5)
    expect(await page.evaluate(() => window.innerWidth)).toBe(widthAtStoredSize)
  }
  await page.getByTestId('theme-palette').click()
  await expect(page.getByTestId('ui-zoom-option-110')).toHaveAttribute('aria-checked', 'true')
  await page.keyboard.press('Escape')

  await pressZoomChord('0', 'Digit0')
  await expect.poll(storedUiZoom).toBe(100)
  await expect.poll(windowZoomFactor).toBeCloseTo(1, 5)
})

test('Ctrl + wheel sizes the interface a step at a time, and stops at the limits', async () => {
  await turnZoomWheel('in')
  await expect.poll(storedUiZoom).toBe(110)
  await expect.poll(windowZoomFactor).toBeCloseTo(1.1, 5)
  await expect(page.getByTestId('snackbar').filter({ hasText: '110%' })).toBeVisible()

  await turnZoomWheel('out')
  await turnZoomWheel('out')
  await turnZoomWheel('out')
  await expect.poll(storedUiZoom).toBe(80)
  // 80% is the floor: another notch changes nothing.
  await turnZoomWheel('out')
  await expect.poll(windowZoomFactor).toBeCloseTo(0.8, 5)
  expect(await storedUiZoom()).toBe(80)

  // A size between two presets: the menu names it and marks none of them.
  await page.getByTestId('theme-palette').click()
  await expect(page.getByTestId('ui-zoom-hint')).toContainText('80%')
  await expect(page.getByTestId('ui-zoom').getByRole('radio', { checked: true })).toHaveCount(0)
})

test('the interface size is picked from the theme menu, and every tab still fits at 150%', async ({}, testInfo) => {
  await app.evaluate(({ BrowserWindow }) => {
    const win = BrowserWindow.getAllWindows()[0]
    win?.unmaximize()
    win?.setContentSize(1440, 900)
  })
  await expect.poll(() => page.evaluate(() => window.innerWidth)).toBe(1440)

  await page.getByTestId('theme-palette').click()
  await expect(page.getByTestId('ui-zoom-option-100')).toHaveAttribute('aria-checked', 'true')
  await page.getByTestId('ui-zoom-option-150').click()
  await expect.poll(storedUiZoom).toBe(150)
  await expect.poll(() => page.evaluate(() => window.innerWidth)).toBe(960)
  // Picked from a control, so the control is the confirmation: no toast.
  await expect(page.getByTestId('snackbar')).toHaveCount(0)
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('theme-menu')).toHaveCount(0)

  // The window's own capture, not `page.screenshot`: Playwright overrides the device
  // metrics to take one, which lays the page out again at 100% and would leave every
  // later tab measured at the wrong size.
  const captureWindow = async (): Promise<Buffer> =>
    Buffer.from(
      await app.evaluate(async ({ BrowserWindow }) => {
        const win = BrowserWindow.getAllWindows()[0]
        return win === undefined ? '' : (await win.webContents.capturePage()).toPNG().toString('base64')
      }),
      'base64'
    )

  mkdirSync(join('test-results', 'screenshots'), { recursive: true })
  for (let index = 0; index < 9; index++) {
    // By its chord, not a click: Playwright aims the mouse without the window's zoom.
    await page.keyboard.press(`Control+Digit${index + 1}`)
    await expect(page.getByTestId(`nav-tab-${index}`)).toHaveAttribute('aria-selected', 'true')
    await page.evaluate(
      () => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
    )
    expect(await page.evaluate(() => window.innerWidth), `tab ${index} is measured at 150%`).toBe(960)
    expect(await windowZoomFactor(), `tab ${index} keeps the window's zoom`).toBeCloseTo(1.5, 5)
    const measured = await page.evaluate(measure, {})
    expect(measured.overflowX, `tab ${index} overflows sideways at 150%`).toBeLessThanOrEqual(0)
    expect(measured.offscreen, `tab ${index} puts something outside the window at 150%`).toEqual([])
    const shot = await captureWindow()
    writeFileSync(join('test-results', 'screenshots', `ui-zoom-150-tab-${index}.png`), shot)
    await testInfo.attach(`ui-zoom-150-tab-${index}`, { body: shot, contentType: 'image/png' })
  }
})

test('the Storage & data section shows the data root and a seeded temporary image', async () => {
  // One file in the temporary images folder, written beside the running app.
  const images = join(dataRoot, 'temp_images')
  mkdirSync(images, { recursive: true })
  writeFileSync(join(images, 'seeded.png'), Buffer.alloc(2048, 1))

  await page.evaluate(() => {
    window.location.hash = '#/settings/storage'
  })
  // The data root is the test's own temp root, never the real Documents folder.
  await expect(page.getByTestId('settings-page-data-root')).toHaveText(dataRoot)
  const table = page.getByTestId('settings-page-storage-table')
  await expect(table).toBeVisible()
  await expect(page.getByTestId('settings-page-storage-size-temp_images')).toHaveText(/KB$/u)
  await expect(page.getByTestId('settings-page-storage-files-temp_images')).not.toHaveText('0')
  // A folder the app never wrote to reads as nothing.
  await expect(page.getByTestId('settings-page-storage-size-temp_videos')).toHaveText(/^0 B$|^٠ B$/u)
  // The automatic clean-up starts at Never: an updated installation deletes nothing on its own.
  await expectSelectValue(page.getByTestId('settings-page-temp-auto-clean'), '0')
})

/** The config.json the running app has written, as stored on disk. */
const storedConfigText = (): string => readFileSync(join(dataRoot, 'data', 'config.json'), 'utf8')
const storedConfig = (): Record<string, unknown> => JSON.parse(storedConfigText()) as Record<string, unknown>

/** Opens a Settings section by its deep link, as any control elsewhere does. */
async function openSettingsSection(section: string): Promise<void> {
  await page.evaluate((id) => {
    window.location.hash = `#/settings/${id}`
  }, section)
  await expect(page.getByTestId('settings-page-panel')).toHaveAttribute('data-section', section)
}

/**
 * the Settings page composed, in the real app. It is a route and not a tab: Ctrl+,
 * opens it from every tab and selects none, the history and Workspace panels step aside while it
 * is open and come back as they were, a dialog on top keeps the chord to itself, the chord on the
 * page goes to its search, and the navigation's gear opens it too.
 */
test('Ctrl+, opens the Settings page from every tab, never under a dialog, and so does the nav gear', async () => {
  const settingsPage = page.getByTestId('settings-page')
  const selectedTabs = page.getByTestId('nav-pane').locator('[role="tab"][aria-selected="true"]')
  for (let index = 0; index < 9; index++) {
    await page.keyboard.press(`Control+Digit${index + 1}`)
    await expect(page.getByTestId(`nav-tab-${index}`)).toHaveAttribute('aria-selected', 'true')
    await expect(settingsPage).toHaveCount(0)
    const history = await page.getByTestId('history-panel').isVisible()
    const workspace = await page.getByTestId('sidebar').isVisible()

    await page.keyboard.press('Control+Comma')
    await expect(settingsPage).toBeVisible()
    await expect(page.getByTestId('settings-page-panel')).toHaveAttribute('data-section', 'general')
    expect(await page.evaluate(() => window.location.hash)).toBe('#/settings/general')
    await expect(selectedTabs).toHaveCount(0)
    // The panels are put away: their slots stay in the shell's grid, holding nothing.
    await expect(page.getByTestId('history-panel')).toHaveCount(0)
    await expect(page.getByTestId('sidebar')).toHaveCount(0)
    await expect(page.getByTestId('history-slot').locator('button')).toHaveCount(0)
    await expect(page.getByTestId('settings-slot').locator('button')).toHaveCount(0)

    // Back on the tab, the panels are as they were.
    await page.keyboard.press(`Control+Digit${index + 1}`)
    await expect(page.getByTestId(`nav-tab-${index}`)).toHaveAttribute('aria-selected', 'true')
    await expect(page.getByTestId('history-panel')).toBeVisible({ visible: history })
    await expect(page.getByTestId('sidebar')).toBeVisible({ visible: workspace })
  }
  // Visiting the page wrote none of the panels' own keys, and never remembered itself as a tab.
  const layout = storedConfig()
  expect(layout['history_panel_visible'] ?? true).toBe(true)
  expect(layout['settings_sidebar_collapsed'] ?? false).toBe(false)
  expect(String(layout['last_tab_route'] ?? '')).not.toContain('settings')

  // A dialog on top owns the keyboard: the chord does nothing behind it.
  await page.keyboard.press('Control+Digit2')
  await page.keyboard.press('Control+Slash')
  const sheet = page.getByRole('dialog')
  await expect(sheet).toBeVisible()
  await page.keyboard.press('Control+Comma')
  await expect(sheet).toBeVisible()
  await expect(settingsPage).toHaveCount(0)
  await expect(page.getByTestId('nav-tab-1')).toHaveAttribute('aria-selected', 'true')
  await page.keyboard.press('Escape')
  await expect(sheet).toBeHidden()

  // The gear in the navigation's footer, marked as the current page while it is open.
  const gear = page.getByTestId('nav-settings')
  await gear.click()
  await expect(settingsPage).toBeVisible()
  await expect(gear).toHaveAttribute('aria-current', 'page')
  // On the page, the chord takes the user to its search.
  await page.keyboard.press('Control+Comma')
  await expect(page.getByTestId('settings-page-search')).toBeFocused()
})

test('a change on the Settings page shows in its old place, and one there shows on the page', async () => {
  // The theme, picked on the page: the title bar's theme menu agrees.
  await openSettingsSection('appearance')
  const pageOcean = page.getByTestId('settings-page-theme-option-ocean')
  await expect(pageOcean).toHaveAttribute('aria-checked', 'false')
  await pageOcean.click()
  await expect(pageOcean).toHaveAttribute('aria-checked', 'true')
  await expect.poll(() => storedConfig()['theme_name']).toBe('ocean')
  await page.getByTestId('theme-palette').click()
  await expect(page.getByTestId('theme-option-ocean')).toHaveAttribute('aria-checked', 'true')
  // ... and one picked in the menu shows on the page.
  await page.getByTestId('theme-option-rose').click()
  if (await page.getByTestId('theme-menu').isVisible()) await page.keyboard.press('Escape')
  await expect(page.getByTestId('theme-menu')).toHaveCount(0)
  await expect(page.getByTestId('settings-page-theme-option-rose')).toHaveAttribute('aria-checked', 'true')
  await expect(pageOcean).toHaveAttribute('aria-checked', 'false')

  // The automatic system prompt, turned on on the page: the Workspace panel agrees.
  await openSettingsSection('chat')
  const pageSwitch = page.getByTestId('settings-page-auto-system-prompt')
  await expect(pageSwitch).toHaveAttribute('aria-checked', 'false')
  await pageSwitch.click()
  await expect(pageSwitch).toHaveAttribute('aria-checked', 'true')
  await expect.poll(() => storedConfig()['auto_system_prompt']).toBe(true)

  await page.getByTestId('nav-tab-1').click()
  const panelSwitch = page.getByRole('switch', { name: 'Auto System Prompt' })
  await expect(panelSwitch).toHaveAttribute('aria-checked', 'true')
  // ... and turned back off there, the page agrees.
  await panelSwitch.click()
  await expect(panelSwitch).toHaveAttribute('aria-checked', 'false')
  await openSettingsSection('chat')
  await expect(pageSwitch).toHaveAttribute('aria-checked', 'false')
  await expect.poll(() => storedConfig()['auto_system_prompt']).toBe(false)
})

test('searching "temp" finds the Storage rows, in English and Arabic, and lands on Storage', async () => {
  await page.keyboard.press('Control+Comma')
  await expect(page.getByTestId('settings-page-panel')).toHaveAttribute('data-section', 'general')
  const search = page.getByTestId('settings-page-search')
  const groups = page.locator('[data-testid^="settings-page-results-"]')
  for (const query of ['temp', 'مؤقتة']) {
    await search.fill(query)
    await expect(page.getByTestId('settings-page-results')).toBeVisible()
    await expect(groups).toHaveCount(1)
    await expect(page.getByTestId('settings-page-results-storage')).toBeVisible()
    await expect(page.getByTestId('settings-page-row-temp-auto-clean')).toBeVisible()
    await expect(page.getByTestId('settings-page-row-delete-temp-files')).toBeVisible()
  }
  // The section the results sit under: the search clears and the page is on Storage.
  await page.getByTestId('settings-page-section-storage').click()
  await expect(search).toHaveValue('')
  await expect(page.getByTestId('settings-page-panel')).toHaveAttribute('data-section', 'storage')
  expect(await page.evaluate(() => window.location.hash)).toBe('#/settings/storage')
  await expect(page.getByTestId('settings-page-row-temp-auto-clean')).toBeVisible()

  // "Open" on a folder: under the test's data root it is recorded, never shown in Explorer.
  mkdirSync(join(dataRoot, 'temp_images'), { recursive: true })
  await page.getByTestId('settings-page-storage-open-temp_images').click()
  const record = join(dataRoot, 'open-folder-requests.jsonl')
  await expect.poll(() => existsSync(record)).toBe(true)
  expect(readFileSync(record, 'utf8').trim()).toBe(JSON.stringify({ path: join(dataRoot, 'temp_images') }))
})

test('exports the settings with no key in the file, and imports them back', async () => {
  // The seeded config holds an OpenAI key.
  expect(storedConfigText()).toContain('test-openai-key')
  const file = join(dataRoot, 'exported-settings.json')
  await app.evaluate(({ dialog }, filePath) => {
    dialog.showSaveDialog = async () => ({ canceled: false, filePath })
  }, file)
  await openSettingsSection('storage')
  await page.getByTestId('settings-page-export-settings').click()
  await expect.poll(() => existsSync(file)).toBe(true)
  const text = readFileSync(file, 'utf8')
  expect(text).not.toContain('test-openai-key')
  expect(text).not.toMatch(/api_key/u)
  const exported = JSON.parse(text) as { format: string; settings: Record<string, unknown> }
  expect(exported.format).toBe('ai-prompt-writer-settings')
  expect(exported.settings['auto_system_prompt']).toBe(false)

  // A setting changed after the export ...
  await openSettingsSection('chat')
  const auto = page.getByTestId('settings-page-auto-system-prompt')
  await auto.click()
  await expect.poll(() => storedConfig()['auto_system_prompt']).toBe(true)

  // ... is brought back by importing the file, after a preview of what changes.
  await app.evaluate(({ dialog }, filePath) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [filePath] })
  }, file)
  await openSettingsSection('storage')
  await page.getByTestId('settings-page-import-settings').click()
  const preview = page.getByTestId('settings-page-import-dialog')
  await expect(preview).toBeVisible()
  await expect(page.getByTestId('settings-page-import-total')).toHaveText('1 setting will change:')
  await expect(page.getByTestId('settings-page-import-section-chat')).toBeVisible()
  await page.getByTestId('settings-page-import-dialog-confirm').click()
  await expect(preview).toBeHidden()
  await expect.poll(() => storedConfig()['auto_system_prompt']).toBe(false)
  await openSettingsSection('chat')
  await expect(auto).toHaveAttribute('aria-checked', 'false')
  // The key on this computer is untouched by the round trip.
  expect(storedConfigText()).toContain('test-openai-key')
})
