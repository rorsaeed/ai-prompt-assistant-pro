import { spawn, type ChildProcess } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * The Local Enhancer with "Auto-unload model after enhance" on, through the real IPC
 * handlers.
 *
 * `ensureServerReady` and the unload in
 * `_generateWan2GP`'s `finally`. Before this, the model was
 * freed after the first answer and nothing brought it back: the second chat message, and
 * every Bulk Analysis image after the first (one `provider:chatStart` per image), failed
 * with "Local Enhancer is not running".
 *
 * The runtime, the config store and the handlers are the real ones; the server is the fake
 * `llama-server` fixture, started as a real child process.
 */

const ipcHandlers = new Map<string, (event: unknown, arg: unknown) => unknown>()

vi.mock('electron', () => ({
  app: { getAppPath: () => process.cwd(), on: () => undefined },
  ipcMain: {
    handle: (channel: string, listener: (event: unknown, arg: unknown) => unknown): void => {
      ipcHandlers.set(channel, listener)
    }
  },
  BrowserWindow: { fromWebContents: () => null, getAllWindows: () => [] },
  shell: {}
}))

const { IPC } = await import('@shared/ipc')
const { DEFAULT_LLAMA_CPP_BUILD } = await import('@shared/local-enhancer')
const { getLocalEnhancerAssets } = await import('./local-enhancer-test-catalog')
const { ConfigStore } = await import('../../src/main/config-store')
const { registerProviders } = await import('../../src/main/ipc/providers')
const { LLAMA_BUILD_MARKER, LocalEnhancerRuntime } = await import('../../src/main/local-enhancer')

type IpcContext = Parameters<typeof registerProviders>[0]
type Runtime = InstanceType<typeof LocalEnhancerRuntime>
type Store = InstanceType<typeof ConfigStore>

vi.setConfig({ testTimeout: 60_000, hookTimeout: 60_000 })

const FAKE_SERVER = fileURLToPath(new URL('../fixtures/fake-llama-server.mjs', import.meta.url))
const MODEL = 'qwen35_4b_abliterated'

let root: string
let storageRoot: string
let children: ChildProcess[]
let spawns: number
let runtime: Runtime
let config: Store
/** Every request the runtime made that was not to the local server: there must be none. */
let downloads: string[]

function seedInstalledRuntime(): void {
  const binDir = join(storageRoot, 'runtime', 'llama_cpp', 'build', 'bin')
  mkdirSync(binDir, { recursive: true })
  writeFileSync(join(binDir, 'llama-server.exe'), 'MZ')
  writeFileSync(
    join(storageRoot, 'runtime', 'llama_cpp', LLAMA_BUILD_MARKER),
    `${DEFAULT_LLAMA_CPP_BUILD}\n`
  )
}

function seedLocalModel(): void {
  for (const spec of getLocalEnhancerAssets(MODEL)) {
    const dir = join(storageRoot, 'models', spec.targetFolder)
    mkdirSync(dir, { recursive: true })
    for (const file of spec.files) writeFileSync(join(dir, file), `local ${file}`)
  }
}

function start(options: { autoUnload: boolean; serverEnv?: Record<string, string> }): void {
  const dataDir = join(root, 'data')
  mkdirSync(dataDir, { recursive: true })
  config = new ConfigStore({ configFile: join(dataDir, 'config.json') } as never)
  const provider = config.get().providers['local_enhancer']!
  provider.selected_models = [MODEL]
  provider.local_enhancer_auto_unload = options.autoUnload
  config.save()

  runtime = new LocalEnhancerRuntime({
    defaultStorageRoot: storageRoot,
    workDir: join(root, 'work'),
    tempRoot: join(root, 'temp'),
    env: {},
    readyTimeoutMs: 30_000,
    readyPollIntervalMs: 25,
    fetchImpl: (input, init) => {
      const url = String(input)
      if (!url.startsWith('http://127.0.0.1:')) downloads.push(url)
      return fetch(input, init)
    },
    spawnImpl: (_file, args, cwd) => {
      spawns += 1
      const child = spawn(process.execPath, [FAKE_SERVER, ...args], {
        cwd,
        shell: false,
        env: { ...process.env, ...(options.serverEnv ?? {}) }
      })
      children.push(child)
      return child
    }
  })

  ipcHandlers.clear()
  registerProviders({
    config,
    localEnhancer: runtime,
    ffmpeg: {},
    whisper: {}
  } as unknown as IpcContext)
}

interface Run {
  events: Array<Record<string, unknown>>
  done: Promise<Record<string, unknown>>
}

/** One `provider:chatStart`, as the renderer sends it, and the events it gets back. */
async function chat(runId: string, content = 'describe this', more: Record<string, unknown> = {}): Promise<Run> {
  const events: Array<Record<string, unknown>> = []
  let finish: (event: Record<string, unknown>) => void = () => undefined
  const done = new Promise<Record<string, unknown>>((resolve) => {
    finish = resolve
  })
  const sender = {
    isDestroyed: () => false,
    send: (_channel: string, payload: Record<string, unknown>) => {
      events.push(payload)
      if (payload['kind'] === 'done' || payload['kind'] === 'error' || payload['kind'] === 'cancelled') {
        finish(payload)
      }
    }
  }
  await ipcHandlers.get(IPC.providerChatStart)!(
    { sender },
    {
      runId,
      provider: 'local_enhancer',
      model: MODEL,
      messages: [{ id: 'u1', role: 'user', content, displayContent: content }],
      imagePaths: null,
      videoPaths: null,
      ...more
    }
  )
  return { events, done }
}

const answerOf = (run: Run): string =>
  run.events
    .filter((event) => event['kind'] === 'chunk')
    .map((event) => String(event['text']))
    .join('')

async function settled(predicate: () => boolean, timeoutMs = 15_000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error('Timed out waiting for a condition.')
    await new Promise((resolve) => setTimeout(resolve, 20))
  }
}

/**
 * The model has been freed: the process is gone and the status says so. `isRunning` turns
 * false as soon as the stop begins; the status follows once the process has exited.
 */
async function freed(): Promise<void> {
  await settled(() => !runtime.isRunning && runtime.status().state === 'idle')
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-le-reload-'))
  storageRoot = join(root, 'store')
  mkdirSync(join(root, 'work'), { recursive: true })
  children = []
  spawns = 0
  downloads = []
})

afterEach(async () => {
  await runtime.dispose()
  for (const child of children) {
    try {
      child.kill('SIGKILL')
    } catch {
      // Already gone.
    }
  }
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

describe('Local Enhancer: auto-unload, then the next request', () => {
  it('answers three requests in a row, starting the model again for each', async () => {
    seedInstalledRuntime()
    seedLocalModel()
    start({ autoUnload: true })

    // Nothing was loaded by hand: the first request starts the model too.
    for (const id of ['one', 'two', 'three']) {
      const run = await chat(id)
      expect(await run.done).toMatchObject({ kind: 'done', runId: id })
      expect(answerOf(run).length).toBeGreaterThan(0)
      // Freed after the answer, as the setting says.
      await freed()
    }

    expect(spawns).toBe(3)
    expect(runtime.status()).toMatchObject({ state: 'idle', statusText: 'No model loaded.' })
    expect(downloads).toEqual([])
  })

  it('keeps the model loaded between requests when the setting is off', async () => {
    seedInstalledRuntime()
    seedLocalModel()
    start({ autoUnload: false })

    for (const id of ['one', 'two']) {
      const run = await chat(id)
      expect(await run.done).toMatchObject({ kind: 'done' })
    }
    expect(spawns).toBe(1)
    expect(runtime.isRunning).toBe(true)
  })

  it('reads the setting when the request ends, so turning it on mid-session frees the model', async () => {
    seedInstalledRuntime()
    seedLocalModel()
    start({ autoUnload: false })
    await (await chat('one')).done
    expect(runtime.isRunning).toBe(true)

    config.get().providers['local_enhancer']!.local_enhancer_auto_unload = true
    await (await chat('two')).done
    await freed()
    expect(spawns).toBe(1)
  })

  it('frees the model after a request the server answered with an error', async () => {
    seedInstalledRuntime()
    seedLocalModel()
    start({ autoUnload: true, serverEnv: { FAKE_LLAMA_CHAT_STATUS: '503' } })

    const run = await chat('fails')
    const end = await run.done
    expect(end).toMatchObject({ kind: 'error' })
    expect(String(end['message'])).toMatch(/Local inference error 503/u)
    // It used to stay loaded here: the unload ran only after a good answer.
    await freed()

    // And the next request starts it again rather than finding it gone.
    const again = await chat('fails again')
    expect(await again.done).toMatchObject({ kind: 'error' })
    expect(spawns).toBe(2)
  })

  it('frees the model after a request the user stopped', async () => {
    seedInstalledRuntime()
    seedLocalModel()
    start({ autoUnload: true })
    await runtime.loadModel(MODEL)

    const run = await chat('stopped')
    // Stop arrives before the handler's first await has yielded an answer.
    await ipcHandlers.get(IPC.providerChatCancel)!({ sender: {} }, 'stopped')
    expect(await run.done).toMatchObject({ kind: 'cancelled' })
    await freed()
  })

  it('never downloads: with the weights missing the request fails as "not running"', async () => {
    seedInstalledRuntime()
    start({ autoUnload: true })

    const run = await chat('no weights')
    const end = await run.done
    expect(end).toMatchObject({ kind: 'error' })
    expect(String(end['message'])).toContain('Built-in AI · Text is not running. Load a model first.')
    expect(spawns).toBe(0)
    expect(downloads).toEqual([])
    expect(runtime.status().state).toBe('idle')
  })

  it('serves two requests at once from one server and frees it after the second', async () => {
    seedInstalledRuntime()
    seedLocalModel()
    start({ autoUnload: true })

    const [first, second] = await Promise.all([chat('a'), chat('b')])
    expect(await first.done).toMatchObject({ kind: 'done', runId: 'a' })
    expect(await second.done).toMatchObject({ kind: 'done', runId: 'b' })
    await freed()
    // One start for the pair: neither was refused, and neither pulled it from the other.
    expect(spawns).toBe(1)
  })
})
