import { mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * what Built-in AI · Text's model window asks MAIN for beside the list: the graphics card's memory, which comes
 * with the list once it was read and never holds it back, and the models' drive with what they take of it.
 */

const GB = 1024 ** 3
const ipc = vi.hoisted(() => ({
  handlers: new Map<string, (event: unknown, raw?: unknown) => Promise<unknown>>(),
  pushed: [] as { channel: string; payload: unknown }[]
}))
vi.mock('electron', () => ({
  app: { getAppPath: () => process.cwd(), getPath: () => process.cwd(), on: () => undefined },
  ipcMain: {
    handle: (channel: string, fn: (event: unknown, raw?: unknown) => Promise<unknown>): void => {
      ipc.handlers.set(channel, fn)
    }
  },
  BrowserWindow: {
    getAllWindows: () => [
      { isDestroyed: () => false, webContents: { send: (channel: string, payload: unknown) => ipc.pushed.push({ channel, payload }) } }
    ],
    fromWebContents: () => null
  },
  nativeTheme: { shouldUseDarkColors: false },
  screen: {},
  shell: {},
  dialog: {}
}))

/** Stands in for the card's reading: a test launch is never given this computer's (`readGraphicsMemory` is not called). */
const card = vi.hoisted(() => ({ answer: null as ((bytes: number | null) => void) | null, reads: 0, machine: 0 }))
vi.mock('../../src/main/graphics-memory', async (original) => {
  const real = await original<typeof import('../../src/main/graphics-memory')>()
  return {
    ...real,
    GraphicsMemory: class extends real.GraphicsMemory {
      constructor(read?: () => Promise<number | null>) {
        if (read === undefined) card.machine += 1
        super(() => {
          card.reads += 1
          return new Promise((resolve) => (card.answer = resolve))
        })
      }
    }
  }
})

const { IPC } = await import('@shared/ipc')
const { LocalEnhancerRuntime } = await import('../../src/main/local-enhancer')
const { registerLocalEnhancer } = await import('../../src/main/ipc/local-enhancer')
const { ConfigStore } = await import('../../src/main/config-store')
type IpcContext = import('../../src/main/ipc/context').IpcContext
type AppPaths = import('../../src/main/paths').AppPaths
type ModelList = import('@shared/ipc').LocalEnhancerModelList
type Options = ConstructorParameters<typeof LocalEnhancerRuntime>[0]

let root: string
const runtimes: InstanceType<typeof LocalEnhancerRuntime>[] = []

function setup(isolation: 'fake' | 'off' | 'outside', backend: 'cuda' | 'cpu' = 'cuda'): InstanceType<typeof LocalEnhancerRuntime> {
  const dataDir = join(root, 'data')
  mkdirSync(dataDir, { recursive: true })
  const policy: NonNullable<Options>['isolation'] =
    isolation === 'off'
      ? { mode: 'off', dataRoot: root }
      : { mode: 'fake', origin: 'http://127.0.0.1:9', dataRoot: isolation === 'outside' ? join(root, 'elsewhere') : root }
  const runtime = new LocalEnhancerRuntime({
    isolation: policy,
    env: {},
    storageRoot: join(root, 'storage'),
    workDir: join(root, 'work'),
    tempRoot: join(root, 'temp'),
    detectBackendImpl: () => backend
  })
  runtimes.push(runtime)
  const config = new ConfigStore({ configFile: join(dataDir, 'config.json') } as AppPaths)
  const paths = { root: join(root, 'app'), dataDir } as AppPaths
  registerLocalEnhancer({ localEnhancer: runtime, paths, config } as unknown as IpcContext)
  return runtime
}
async function call<T>(channel: string, input?: unknown): Promise<T> {
  const handler = ipc.handlers.get(channel)
  if (handler === undefined) throw new Error(`no handler for ${channel}`)
  return (await handler({ sender: {} }, input)) as T
}
const pushedCards = (): (ModelList['card'] | undefined)[] =>
  ipc.pushed.filter(({ channel }) => channel === IPC.localEnhancerModelsChanged).map(({ payload }) => (payload as ModelList).card)

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-lem-window-'))
  ipc.handlers.clear()
  ipc.pushed.length = 0
  Object.assign(card, { answer: null, reads: 0, machine: 0 })
})
afterEach(async () => {
  for (const runtime of runtimes.splice(0)) await runtime.dispose()
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

describe('the graphics card in the model list', () => {
  it('never holds the list back: it is left out until read, then pushed once, and read once', async () => {
    setup('fake')
    expect(card.reads).toBe(0)
    const first = await call<ModelList>(IPC.localEnhancerModelList)
    expect(first.entries.length).toBeGreaterThan(0)
    expect(first.card).toBeUndefined()
    expect((await call<ModelList>(IPC.localEnhancerModelList)).card).toBeUndefined()

    card.answer?.(12 * GB)
    await vi.waitFor(() => expect(pushedCards()).toContainEqual({ processor: false, bytes: 12 * GB }))
    expect((await call<ModelList>(IPC.localEnhancerModelList)).card).toEqual({ processor: false, bytes: 12 * GB })
    expect(card.reads).toBe(1)
  })

  it('is told apart from a card whose memory could not be read, and from llama.cpp on the processor', async () => {
    setup('fake')
    await call(IPC.localEnhancerModelList)
    card.answer?.(null)
    await vi.waitFor(async () => expect((await call<ModelList>(IPC.localEnhancerModelList)).card).toEqual({ processor: false, bytes: null }))

    setup('fake', 'cpu')
    expect((await call<ModelList>(IPC.localEnhancerModelList)).card).toEqual({ processor: true, bytes: null })
  })

  it('is never this computer’s in a test launch', async () => {
    for (const isolation of ['off', 'fake'] as const) {
      setup(isolation)
      await call(IPC.localEnhancerModelList)
    }
    expect(card.machine).toBe(0)
  })
})

describe('the models’ drive', () => {
  it('is read again when the storage folder moves, so what has room is the new drive’s', async () => {
    const runtime = setup('fake')
    const before = runtime.storageRoot
    const readDrive = vi.spyOn(runtime, 'modelsDriveFree').mockImplementation(async () => (runtime.storageRoot === before ? 1_000_000 : 900 * GB))
    // By its free space: an earlier test's runtime may still push a list of its own.
    const moved = (): ModelList | undefined =>
      ipc.pushed
        .filter(({ channel }) => channel === IPC.localEnhancerModelsChanged)
        .map(({ payload }) => payload as ModelList)
        .find((list) => list.freeBytes === 900 * GB)

    // At launch nobody has read the list yet, and the root the settings name reads no drive.
    await call(IPC.localEnhancerApplySettings)
    expect(runtime.storageRoot).not.toBe(before)
    expect(readDrive).not.toHaveBeenCalled()
    runtime.setStorageRoot(before)

    const first = await call<ModelList>(IPC.localEnhancerModelList)
    expect(first.freeBytes).toBe(1_000_000)
    expect(first.entries.some((entry) => entry.fits)).toBe(false)
    await call(IPC.localEnhancerApplySettings)
    await vi.waitFor(() => expect(moved()).toBeDefined())
    expect(moved()?.entries.every((entry) => entry.fits)).toBe(true)
  })
})
