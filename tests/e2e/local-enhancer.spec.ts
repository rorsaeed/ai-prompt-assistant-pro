import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join, relative, isAbsolute } from 'node:path'
import { _electron as electron, expect, test, type ElectronApplication, type Page } from '@playwright/test'
import { readFakeLlamaRecording, startFakeLlama, type FakeLlama } from '../fixtures/local-enhancer/fake-llama'
import { writeOwnModel, writeOwnProjector } from '../fixtures/local-enhancer/own-gguf'

/**
 * Built-in AI · Text in the real app under its isolation hook. With a test's fake llama-server
 * (`APA_LLAMA_FAKE_ORIGIN`), a model of the seven already on disk in the test's own storage root is loaded and a Chat
 * message is answered by the fake: no llama-server is started (the `llama-server.exe` the test puts there is a stub
 * that is not a program, so a start would fail), and every folder the app names is inside the test's data root, never
 * this computer's `%LOCALAPPDATA%\ai_prompt_writer\local_enhancer`. With the data root alone, llama.cpp reads "not
 * installed" whatever is on the disk, and nothing loads.
 */

const MODEL = 'qwen35_4b_abliterated' as const
const MODEL_FOLDER = 'Qwen3_5_4B_Vision_GGUF'
const MODEL_FILES = ['Qwen3.5-4B.Q4_K_M.gguf', 'Qwen3.5-4B.BF16-mmproj.gguf'] as const
const MARKER = 'LLAMA_CPP_BUILD.txt'

let app: ElectronApplication
let page: Page
let dataRoot: string
let fake: FakeLlama | null = null

function inside(root: string, path: string): boolean {
  const rel = relative(root, path)
  return rel.length > 0 && !rel.startsWith('..') && !isAbsolute(rel)
}

async function launchApp(extraEnv: Record<string, string>, seedData: (dataDir: string) => void = () => undefined): Promise<void> {
  dataRoot = mkdtempSync(join(tmpdir(), 'apa-e2e-llama-'))
  mkdirSync(join(dataRoot, 'data'), { recursive: true })
  writeFileSync(join(dataRoot, 'data', 'config.json'), JSON.stringify({ }, null, 2), 'utf8')
  seedData(join(dataRoot, 'data'))
  const env = { ...process.env }
  delete env.ELECTRON_RUN_AS_NODE
  // LOCALAPPDATA and any developer override are inherited on purpose: the hook must keep the app off them.
  app = await electron.launch({
    args: ['.'],
    env: { ...env, APA_APP_DATA_ROOT: dataRoot, APA_DISABLE_STARTUP_TASKS: '1', TZ: 'UTC', ...extraEnv }
  })
  // The collection's pictures are on the web: no test fetches them.
  await app.context().route(/^https:/, (route) => route.abort())
  page = await app.firstWindow()
  await page.waitForSelector('[data-testid="nav-pane"]', { timeout: 30_000 })
}

/** What an install leaves: the build's marker and its `llama-server.exe` (here a stub), and the model's files. */
function seedInstalled(storageRoot: string, build: string): void {
  const llama = join(storageRoot, 'runtime', 'llama_cpp')
  mkdirSync(llama, { recursive: true })
  writeFileSync(join(llama, MARKER), `${build}\n`)
  writeFileSync(join(llama, 'llama-server.exe'), 'a stub, not a program')
  const folder = join(storageRoot, 'models', MODEL_FOLDER)
  mkdirSync(folder, { recursive: true })
  for (const file of MODEL_FILES) writeFileSync(join(folder, file), `weights of ${file}`)
}

test.afterEach(async () => {
  await app.close()
  const refused = fake?.refused ?? []
  await fake?.close()
  fake = null
  rmSync(dataRoot, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
  // whatever the test did, no request of the app's reached llama-server without the key of its launch.
  expect(refused).toEqual([])
})

test('under a fake llama-server, a model on disk loads with no process started and a Chat message is answered', async () => {
  test.setTimeout(120_000)
  fake = await startFakeLlama({ model: 'qwen35-4b' })
  await launchApp({ APA_LLAMA_FAKE_ORIGIN: fake.url })

  // The storage root is the test's own.
  const before = await page.evaluate(() => window.api.localEnhancer.installState())
  expect(inside(dataRoot, before.storageRoot)).toBe(true)
  expect(before.llamaCppInstalled).toBe(false)
  expect(before.downloadedModelIds).toEqual([])

  seedInstalled(before.storageRoot, before.llamaBuild)
  const after = await page.evaluate(() => window.api.localEnhancer.installState())
  expect(after.llamaCppInstalled).toBe(true)
  expect(after.downloadedModelIds).toEqual([MODEL])

  await page.evaluate(async (model) => {
    await window.api.config.patch({
      api_provider: 'local_enhancer',
      providerSelectedModels: { provider: 'local_enhancer', models: [model] }
    })
  }, MODEL)
  await page.getByTestId('nav-tab-1').click()
  await expect(page.getByTestId('chat-screen')).toBeVisible()
  await page.getByTestId('chat-composer').fill('A lighthouse at dusk')
  await page.getByTestId('chat-send').click()

  // The fake's recorded answer (thinking off, as the app sends it by default) reaches the Chat.
  const text = readFakeLlamaRecording('qwen35-4b').recordings.find((item) => item.name === 'text')
  const answer = String(text?.response['answer'] ?? '')
  expect(answer.length).toBeGreaterThan(0)
  await expect(page.getByTestId('chat-messages')).toContainText(answer, { timeout: 60_000 })

  // The app launched the model it holds, from the test's own root, at the entry's window, on the fake's port.
  expect(fake.launches).toHaveLength(1)
  const args = fake.launches[0]?.args ?? []
  const arg = (flag: string): string => args[args.indexOf(flag) + 1] ?? ''
  expect(basename(arg('-m'))).toBe(MODEL_FILES[0])
  expect(inside(before.storageRoot, arg('-m'))).toBe(true)
  expect(basename(arg('--mmproj'))).toBe(MODEL_FILES[1])
  expect(arg('-c')).toBe('32768')
  expect(arg('--port')).toBe(new URL(fake.url).port)

  // the launch had a key of its own, handed over by a file. It is in no argument and never reaches the page,
  // and the server refuses whoever does not send it, a web page included.
  const key = fake.apiKey ?? ''
  expect(key).toMatch(/^[A-Za-z0-9_-]{43}-apa$/u)
  expect(arg('--api-key-file')).toBe('key.txt')
  expect(args.join(' ')).not.toContain(key)
  const seen = await page.evaluate(async () =>
    JSON.stringify([await window.api.localEnhancer.status(), await window.api.localEnhancer.installState()])
  )
  expect(seen).toContain(MODEL)
  expect(seen).not.toContain(key)
  expect(fake.requests.at(-1)?.headers['authorization']).toBe(`Bearer ${key}`)

  // The request went to the fake, with the typed text and the switch the app sends for this model.
  const chat = fake.lastChat()
  expect(chat).not.toBeNull()
  expect(JSON.stringify(chat?.['messages'])).toContain('A lighthouse at dusk')
  expect(chat).toMatchObject({ stream: false, chat_template_kwargs: { enable_thinking: false }, reasoning_budget: 0 })
  // Nothing was asked of GitHub or Hugging Face: the model and the build were on disk.
  expect(fake.requests.some((request) => request.path.startsWith('/repos/') || request.path.includes('/resolve/'))).toBe(false)
})

test('under a test data root alone, llama.cpp reads not installed whatever is on disk, and nothing loads', async () => {
  test.setTimeout(90_000)
  await launchApp({})

  const state = await page.evaluate(() => window.api.localEnhancer.installState())
  expect(inside(dataRoot, state.storageRoot)).toBe(true)
  seedInstalled(state.storageRoot, state.llamaBuild)
  const seeded = await page.evaluate(() => window.api.localEnhancer.installState())
  expect(seeded.llamaCppInstalled).toBe(false)
  expect(seeded.downloadedModelIds).toEqual([MODEL])

  // A load is refused in the app's words, before any download or process.
  await expect(page.evaluate((model) => window.api.localEnhancer.load(model), MODEL)).rejects.toThrow()
  const loaded = await page.evaluate(() => window.api.localEnhancer.status())
  expect(loaded.state).toBe('error')
  expect(loaded.statusText).toContain('is not available in this test environment')
  expect(loaded.serverBaseUrl).toBeNull()
  await expect(page.evaluate(() => window.api.localEnhancer.latestBuild())).rejects.toThrow()

  // The default storage chosen again (`setStorageRoot(null)`) stays inside.
  const applied = await page.evaluate(() => window.api.localEnhancer.applySettings())
  expect(inside(dataRoot, applied.storageRoot)).toBe(true)
})

/** Every entry under a folder by relative path, size and time: what the app must never change in a folder of the user's. */
function folderSnapshot(folder: string): string[] {
  const out: string[] = []
  const walk = (dir: string, prefix: string): void => {
    for (const name of readdirSync(dir).sort()) {
      const full = join(dir, name)
      const info = statSync(full)
      out.push(`${prefix}${name}|${info.isDirectory() ? 'dir' : info.size}|${info.mtimeMs}`)
      if (info.isDirectory()) walk(full, `${prefix}${name}/`)
    }
  }
  walk(folder, '')
  return out
}

/**
 * a folder of the user's own GGUF files, added through MAIN's own dialog (answered here), holding a small
 * synthetic model and its projector: listed under *Your files* (*On this computer*) with its *Not checked* badge, chosen with *Use this
 * model*, and a Chat message answered by the fake as that file, launched where it is (`-m` the file, `--mmproj` its
 * projector, the measured, no chat template file), its `/props` read back. Nothing in the folder changes, and LM
 * Studio is not looked for under the test's data root.
 */
test('a folder of your own GGUF files is added through the dialog, its model listed, chosen and answering a Chat message', async () => {
  test.setTimeout(180_000)
  const answer = 'A paper lantern drifts over a still lake.'
  fake = await startFakeLlama({ model: 'own-gemma3-vision', answer })
  await launchApp({ APA_LLAMA_FAKE_ORIGIN: fake.url })
  const before = await page.evaluate(() => window.api.localEnhancer.installState())
  seedInstalled(before.storageRoot, before.llamaBuild)
  const folder = join(dataRoot, 'my-gguf-files')
  mkdirSync(folder, { recursive: true })
  await writeOwnModel(join(folder, 'lantern-4b.Q4_K_M.gguf'))
  await writeOwnProjector(join(folder, 'lantern-4b.BF16-mmproj.gguf'))
  const untouched = folderSnapshot(folder)
  await app.evaluate(({ dialog }, filePaths) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths })
  }, [folder])

  await page.evaluate(() => {
    window.location.hash = '#/settings/providers'
  })
  // The Settings page draws itself once the route changes; on a machine crowded by parallel launches that can take
  // longer than an action's default wait, so the page and its button are waited for first.
  await expect(page.getByTestId('settings-page-local-enhancer-models-open')).toBeVisible({ timeout: 60_000 })
  await page.getByTestId('settings-page-local-enhancer-models-open').click({ timeout: 60_000 })
  const dialog = page.getByTestId('local-enhancer-models')
  // From the list, *Add your own files…* leads to the folders.
  await dialog.getByTestId('local-enhancer-models-own-folders').click({ timeout: 30_000 })
  const group = dialog.getByTestId('local-enhancer-models-group-own')
  await expect(group).toBeVisible({ timeout: 30_000 })
  await expect(group.getByTestId('local-enhancer-own-empty')).toBeVisible({ timeout: 30_000 })
  // Under the test's data root, LM Studio is never looked for.
  await expect(group.getByTestId('local-enhancer-own-folder-lmstudio')).toContainText('LM Studio was not found on this computer.')

  await group.getByTestId('local-enhancer-own-add').click()
  const row = group.locator('[data-testid^="local-enhancer-own-file-own:"]')
  await expect(row).toHaveCount(1, { timeout: 30_000 })
  await expect(row).toContainText('Test Lantern 4B')
  await expect(row).toContainText('Not checked')
  await expect(row).toContainText('Images')
  await expect(group.getByTestId('local-enhancer-own-folder-added')).toContainText(folder)
  const id = ((await row.getAttribute('data-testid')) ?? '').replace('local-enhancer-own-file-', '')
  expect(id).toMatch(/^own:[0-9a-f]{16}$/u)
  // The folder is this computer's: kept as a machine-only field.
  const stored = await page.evaluate(async () => (await window.api.config.get()).providers['local_enhancer'])
  expect(stored?.local_enhancer_own_folders).toEqual([folder])

  await group.getByTestId(`local-enhancer-own-use-${id}`).click()
  await expect(group.getByTestId(`local-enhancer-own-chosen-${id}`)).toBeVisible()
  const selected = await page.evaluate(async () => (await window.api.config.get()).providers['local_enhancer']?.selected_models)
  expect(selected).toEqual([id])
  await dialog.getByTestId('local-enhancer-models-close').click()
  await expect(dialog).toBeHidden()

  await page.evaluate(async () => {
    await window.api.config.patch({ api_provider: 'local_enhancer', localEnhancer: { autoUnload: false } })
  })
  await page.getByTestId('nav-tab-1').click()
  await expect(page.getByTestId('chat-screen')).toBeVisible()
  await page.getByTestId('chat-composer').fill('A lighthouse at dusk')
  await page.getByTestId('chat-send').click()
  await expect(page.getByTestId('chat-messages')).toContainText(answer, { timeout: 60_000 })
  // the answer is headed by the file's display name, never its opaque id.
  await expect(page.getByTestId('chat-messages')).not.toContainText(id)
  await expectNoOwnIdShown('Chat')
  await expectNamedAcrossTheApp('Test Lantern 4B')

  // Launched in place: the file and its projector where they are, the measured, the file's own template.
  expect(fake.launches).toHaveLength(1)
  const args = fake.launches[0]?.args ?? []
  const arg = (flag: string): string => args[args.indexOf(flag) + 1] ?? ''
  expect(arg('-m')).toBe(join(folder, 'lantern-4b.Q4_K_M.gguf'))
  expect(arg('--mmproj')).toBe(join(folder, 'lantern-4b.BF16-mmproj.gguf'))
  expect(arg('-c')).toBe('32768')
  expect(args).not.toContain('--chat-template-file')
  expect(args).not.toContain('-ngl')
  expect(fake.requests.some((request) => request.method === 'GET' && request.path === '/props')).toBe(true)
  expect(JSON.stringify(fake.lastChat()?.['messages'])).toContain('A lighthouse at dusk')
  // Nothing was downloaded for it, and nothing in the folder changed.
  expect(fake.requests.some((request) => request.path.includes('/resolve/'))).toBe(false)
  expect(folderSnapshot(folder)).toEqual(untouched)

  // The list now says what the server confirmed, and that it is in use.
  await page.evaluate(() => {
    window.location.hash = '#/settings/providers'
  })
  await page.getByTestId('settings-page-local-enhancer-models-open').click()
  const loaded = dialog.getByTestId(`local-enhancer-own-file-${id}`)
  await expect(loaded).toContainText('In use', { timeout: 30_000 })
  await expect(loaded).toContainText('Loaded with a 32,768-token context.')
})

/**
 * nothing the user reads names an own file by its opaque id — no text on the page, and no accessible
 * name, tooltip or placeholder.
 */
async function expectNoOwnIdShown(where: string): Promise<void> {
  const shown = await page.evaluate(() => {
    const pattern = /own:[0-9a-f]{16}/u
    const found: string[] = []
    const text = document.body.innerText
    const at = text.search(pattern)
    if (at >= 0) found.push(`text: …${text.slice(Math.max(0, at - 60), at + 40)}…`)
    for (const element of Array.from(document.querySelectorAll('[aria-label], [title], [placeholder], [aria-description]'))) {
      for (const name of ['aria-label', 'title', 'placeholder', 'aria-description']) {
        const value = element.getAttribute(name)
        if (value !== null && pattern.test(value)) found.push(`${name}: ${value}`)
      }
    }
    return found
  })
  expect(shown, where).toEqual([])
}

/**
 * the other places that name the chosen model, or the one that answered a stored conversation, from Chat with
 * that conversation open: its line in the command palette, its badge in the Recent history list, and SVG Studio's model. Each shows the file's name first, so the check is never of a screen still loading.
 */
async function expectNamedAcrossTheApp(name: string): Promise<void> {
  await page.keyboard.press('Control+k')
  const palette = page.getByTestId('command-palette')
  await expect(palette).toBeVisible()
  const line = palette.locator('[data-testid^="palette-row-chat:"]')
  await expect(line).toHaveCount(1, { timeout: 30_000 })
  await expect(line).toContainText(name, { timeout: 30_000 })
  await expectNoOwnIdShown('Command palette')
  await page.keyboard.press('Escape')
  await expect(palette).toBeHidden()

  const history = page.getByTestId('history-slot')
  await history.getByTestId('history-options').click()
  await page.getByTestId('history-option-view.recent').click()
  const row = history.locator('[data-testid^="history-row-"]')
  await expect(row).toHaveCount(1, { timeout: 30_000 })
  await expect(row).toContainText(name, { timeout: 30_000 })
  await expectNoOwnIdShown('Recent history')

  await page.getByTestId('nav-tab-5').click()
  await expect(page.getByTestId('svg-studio')).toBeVisible()
  await expect(page.getByTestId('svg-provider-model')).toContainText(name)
  await expectNoOwnIdShown('SVG Studio')
}

const TINY_PNG =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=='

/**
 * a folder of the user's own GGUF files added through MAIN's own dialog (answered here), its model chosen
 * as Built-in AI · Text's for Chat, Bulk Analysis and the agent's lead, as the pickers choose it. Answers its id.
 */
async function chooseOwnFile(
  answer: string,
  template?: string
): Promise<{ readonly id: string; readonly folder: string }> {
  fake = await startFakeLlama({ model: 'own-gemma3-vision', answer })
  await launchApp({ APA_LLAMA_FAKE_ORIGIN: fake.url })
  const before = await page.evaluate(() => window.api.localEnhancer.installState())
  seedInstalled(before.storageRoot, before.llamaBuild)
  const folder = join(dataRoot, 'my-gguf-files')
  mkdirSync(folder, { recursive: true })
  await writeOwnModel(join(folder, 'lantern-4b.Q4_K_M.gguf'), template === undefined ? {} : { template })
  await writeOwnProjector(join(folder, 'lantern-4b.BF16-mmproj.gguf'))
  await app.evaluate(({ dialog }, filePaths) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths })
  }, [folder])
  await page.evaluate(() => window.api.localEnhancer.addOwnFolder())
  // MAIN's list for the pickers: the catalogue's entries, then the file, by its display name.
  const listed = await page.evaluate(() => window.api.providers.listModels('local_enhancer'))
  const own = listed.filter((model) => model.id.startsWith('own:'))
  expect(own.map((model) => model.name)).toEqual(['Test Lantern 4B'])
  expect(listed.at(-1)?.id).toBe(own[0]?.id)
  const id = own[0]?.id ?? ''
  await page.evaluate(async (model) => {
    await window.api.config.patch({
      api_provider: 'local_enhancer',
      providerSelectedModels: { provider: 'local_enhancer', models: [model] },
      localEnhancer: { autoUnload: false }
    })
  }, id)
  return { id, folder }
}

test('a file of your own analyses pictures in Bulk Analysis, started where it is with no download', async () => {
  test.setTimeout(180_000)
  const answer = 'A paper lantern over a still lake, soft dusk light.'
  const { folder } = await chooseOwnFile(answer)
  const pictures = join(dataRoot, 'bulk-folder')
  mkdirSync(pictures, { recursive: true })
  for (const name of ['still_001.png', 'still_002.png']) writeFileSync(join(pictures, name), Buffer.from(TINY_PNG, 'base64'))
  await app.evaluate(({ dialog }, filePaths) => {
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths })
  }, [pictures])

  await page.getByTestId('nav-tab-8').click()
  await expect(page.getByTestId('bulk-analysis-screen')).toBeVisible()
  await page.getByTestId('bulk-analysis-browse').click()
  await expect(page.getByTestId('bulk-analysis-count')).toHaveText('2 images found', { timeout: 20_000 })
  await page.getByTestId('bulk-analysis-analyze').click()
  // No download is offered: the file is started at once, then each picture is answered by it.
  await expect(page.getByTestId('download-start')).toHaveCount(0)
  const cards = page.getByTestId('bulk-analysis-result-card')
  await expect(cards).toHaveCount(2, { timeout: 60_000 })
  await expect(cards.first()).toContainText(answer, { timeout: 60_000 })
  await expectNoOwnIdShown('Bulk Analysis')
  await page.evaluate(() => {
    window.location.hash = '#/settings/studios'
  })
  await expect(page.getByTestId('settings-page')).toBeVisible()
  await expectNoOwnIdShown('Settings › Studios')
  await page.evaluate(() => {
    window.location.hash = '#/settings/chat'
  })
  await expectNoOwnIdShown('Settings › Chat')

  expect(fake?.launches).toHaveLength(1)
  const args = fake?.launches[0]?.args ?? []
  expect(args[args.indexOf('-m') + 1]).toBe(join(folder, 'lantern-4b.Q4_K_M.gguf'))
  // The server confirmed its pictures, so each went to it as one; its template names enable_thinking (the measured rule), so
  // the switch is sent, off as the settings have it.
  const chat = fake?.lastChat() ?? {}
  expect(JSON.stringify(chat['messages'])).toContain('image_url')
  expect(chat['chat_template_kwargs']).toEqual({ enable_thinking: false })
  expect(chat['reasoning_budget']).toBe(0)
  expect(fake?.requests.some((request) => request.path.includes('/resolve/'))).toBe(false)
})

/**
 * the search of Hugging Face, against the fake: nothing asked before the user searches; a repository found, its
 * versions with their sizes; one chosen, checked and downloaded with its projector, used by a Chat message, and deleted.
 */
async function openModelList(): Promise<void> {
  await page.evaluate(() => {
    window.location.hash = '#/settings/providers'
  })
  await page.getByTestId('settings-page-local-enhancer-models-open').click()
  await expect(page.getByTestId('local-enhancer-models')).toBeVisible()
}

test('a model found on Hugging Face is chosen, downloaded, answers a Chat message and is deleted', async () => {
  test.setTimeout(180_000)
  const answer = 'A lantern on a quiet pier.'
  const REPOSITORY = 'lamps/Lantern-9B-GGUF'
  const REVISION = 'c4'.repeat(20)
  const made = mkdtempSync(join(tmpdir(), 'apa-e2e-hub-'))
  const body = async (write: (path: string) => Promise<unknown>): Promise<Buffer> => {
    const path = join(made, 'made.gguf')
    await write(path)
    return readFileSync(path)
  }
  const files = [
    { path: 'Lantern-9B-Q4_K_M.gguf', body: await body((path) => writeOwnModel(path, { name: 'Lantern 9B' })) },
    { path: 'Lantern-9B-Q8_0.gguf', body: await body((path) => writeOwnModel(path, { name: 'Lantern 9B', padBytes: 4096 })) },
    { path: 'mmproj-F16.gguf', body: await body((path) => writeOwnProjector(path)) }
  ].map((file) => ({ repository: REPOSITORY, revision: REVISION, ...file }))
  rmSync(made, { recursive: true, force: true })
  fake = await startFakeLlama({
    model: 'qwen35-4b',
    answer,
    files,
    repositories: [
      { id: REPOSITORY, revision: REVISION, downloads: 1200, tags: ['license:apache-2.0'] },
      { id: 'lamps/Lantern-Speech-GGUF', revision: REVISION, pipelineTag: 'text-to-speech' }
    ]
  })
  await launchApp({ APA_LLAMA_FAKE_ORIGIN: fake.url })
  const before = await page.evaluate(() => window.api.localEnhancer.installState())
  seedInstalled(before.storageRoot, before.llamaBuild)

  await openModelList()
  const asked = (): string[] => (fake?.requests ?? []).map((request) => request.path).filter((path) => path.startsWith('/api/models'))
  await page.getByTestId('local-enhancer-models-view-search').click()
  await page.getByTestId('local-enhancer-hub-words').fill('lantern')
  expect(asked()).toEqual([])
  await page.getByTestId('local-enhancer-hub-words').press('Enter')
  await expect(page.getByTestId('local-enhancer-hub-result')).toHaveCount(1)
  await expect(page.getByTestId('local-enhancer-hub-count')).toContainText('1 more left out')
  await page.getByRole('button', { name: 'See the versions of Lantern-9B-GGUF by lamps' }).click()
  await expect(page.getByTestId('local-enhancer-hub-choice')).toHaveCount(2)
  const choice = page.locator('[data-testid="local-enhancer-hub-choice"][data-choice="Q4_K_M"]')
  await expect(choice).toContainText('Card memory not known')
  await choice.getByRole('button', { name: 'Download Lantern-9B-Q4_K_M' }).click()
  await expect(choice).toContainText('Downloaded', { timeout: 30_000 })
  await choice.getByRole('button', { name: 'Show Lantern-9B-Q4_K_M under Models' }).click()

  // The model's page: the same card *On this computer* lists it with.
  const group = page.locator('[data-testid^="local-enhancer-hub-model-own:"]')
  await expect(page.getByTestId('local-enhancer-models-page').locator('[data-testid^="local-enhancer-hub-model-own:"]')).toHaveCount(1)
  await expect(group).toContainText('File checked · model not tested')
  await group.getByRole('button', { name: 'Use Lantern-9B-Q4_K_M' }).click()
  await expect(group).toContainText('Chosen')
  // Both files are the repository's own, at the commit it stood at, inside the test's storage root.
  const root = join(before.storageRoot, 'models', 'hugging_face')
  const [folder] = readdirSync(root)
  expect(readdirSync(join(root, folder ?? '')).sort()).toEqual(['Lantern-9B-Q4_K_M.gguf', 'apa-download.json', 'mmproj-F16.gguf'])
  expect(readFileSync(join(root, folder ?? '', 'Lantern-9B-Q4_K_M.gguf')).equals(files[0]!.body)).toBe(true)
  expect(fake.requests.filter((request) => request.path.includes('/resolve/')).every((request) => request.path.includes(`/resolve/${REVISION}/`))).toBe(true)
  await page.getByTestId('local-enhancer-models-close').click()

  await page.evaluate(() => window.api.config.patch({ api_provider: 'local_enhancer', localEnhancer: { autoUnload: false } }))
  await page.getByTestId('nav-tab-1').click()
  await page.getByTestId('chat-composer').fill('A lighthouse at dusk')
  await page.getByTestId('chat-send').click()
  await expect(page.getByTestId('chat-messages')).toContainText(answer, { timeout: 60_000 })
  const args = fake.launches[0]?.args ?? []
  expect(basename(args[args.indexOf('-m') + 1] ?? '')).toBe('Lantern-9B-Q4_K_M.gguf')
  expect(basename(args[args.indexOf('--mmproj') + 1] ?? '')).toBe('mmproj-F16.gguf')
  // Its name, never its id, on the page.
  expect(await page.locator('body').innerText()).not.toMatch(/own:[0-9a-f]{16}/u)

  await openModelList()
  // Loaded, it is not deleted; unloaded, it is.
  await expect(group.getByRole('button', { name: 'Delete Lantern-9B-Q4_K_M' })).toBeDisabled()
  await page.evaluate(() => window.api.localEnhancer.unload())
  await group.getByRole('button', { name: 'Delete Lantern-9B-Q4_K_M' }).click()
  await group.getByRole('button', { name: 'Delete', exact: true }).click()
  await expect(group).toHaveCount(0)
  expect(readdirSync(root)).toEqual([])
})
