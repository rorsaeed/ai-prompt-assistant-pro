import { spawn, type ChildProcess } from 'node:child_process'
import { mkdirSync, mkdtempSync, readdirSync, rmSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LLAMA_CPP_BUILD } from '../../src/shared/local-enhancer'
import { LOCAL_ENHANCER_OWN_FILE_SENTENCES } from '../../src/shared/local-enhancer-own-files'
import { LLAMA_BUILD_MARKER, LocalEnhancerRuntime, type LocalEnhancerRuntimeOptions } from '../../src/main/local-enhancer'
import type { LocalEnhancerIsolation } from '../../src/main/local-enhancer-isolation'
import { LocalEnhancerOwnFiles } from '../../src/main/local-enhancer-own-files'
import { isCancel } from '../../src/main/providers/errors'
import { startFakeLlama, type FakeLlama } from '../fixtures/local-enhancer/fake-llama'
import { writeOwnModel, writeOwnProjector } from '../fixtures/local-enhancer/own-gguf'
import { bookOf, bundledLocalEnhancerCatalog } from './local-enhancer-test-catalog'

/**
 * an own GGUF file launched by the runtime, in place, against the fake llama-server: `-m` the file and
 * `--mmproj` its paired projector where they are, the measured, no chat template file and no layer count; the
 * server's `/props` read back as the file's confirmed facts; a projector the server refuses dropped (pictures off)
 * rather than failing the load; a file that changed or vanished since it was listed refused in the app's words; the
 * request path and the auto-unload as for any model. One test spawns the unit fake as a real process to check the
 * folder it runs in and the name of its log.
 */

const FAKE_SERVER = fileURLToPath(new URL('../fixtures/fake-llama-server.mjs', import.meta.url))
const BOOK = bookOf(bundledLocalEnhancerCatalog())

let root: string
let dataRoot: string
let folder: string
let fake: FakeLlama
const runtimes: LocalEnhancerRuntime[] = []
const children: ChildProcess[] = []

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), 'apa-own-launch-'))
  dataRoot = join(root, 'data-root')
  folder = join(dataRoot, 'my-models')
  mkdirSync(folder, { recursive: true })
  fake = await startFakeLlama({ model: 'own-gemma3-vision' })
})

afterEach(async () => {
  for (const runtime of runtimes.splice(0)) await runtime.dispose()
  for (const child of children.splice(0)) child.kill()
  await fake.close()
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function seedLlama(storageRoot: string): void {
  const llama = join(storageRoot, 'runtime', 'llama_cpp')
  mkdirSync(llama, { recursive: true })
  writeFileSync(join(llama, LLAMA_BUILD_MARKER), `${DEFAULT_LLAMA_CPP_BUILD}\n`)
  writeFileSync(join(llama, 'llama-server.exe'), 'a stub, not a program')
}

function make(
  isolation: LocalEnhancerIsolation,
  overrides: Partial<LocalEnhancerRuntimeOptions> = {}
): { runtime: LocalEnhancerRuntime; own: LocalEnhancerOwnFiles } {
  const runtime = new LocalEnhancerRuntime({
    isolation,
    env: {},
    workDir: join(dataRoot, 'media_tools'),
    tempRoot: join(dataRoot, 'temp'),
    readyTimeoutMs: 10_000,
    readyPollIntervalMs: 25,
    downloadAttempts: 1,
    models: () => BOOK,
    driveSpaceImpl: () => Promise.resolve(null),
    detectBackendImpl: () => 'cuda',
    spawnImpl: () => {
      throw new Error('a test hook started a process')
    },
    ...overrides
  })
  runtimes.push(runtime)
  const own = new LocalEnhancerOwnFiles({
    policy: isolation,
    storageRoot: () => runtime.storageRoot,
    dataRoot: () => join(dataRoot, 'app'),
    dataFolders: () => [],
    settings: () => ({ folders: [folder], lmStudio: true }),
    home: join(root, 'home')
  })
  runtime.setOwnFiles(own)
  seedLlama(runtime.storageRoot)
  return { runtime, own }
}

function fakePolicy(): LocalEnhancerIsolation {
  return { mode: 'fake', origin: fake.url, dataRoot }
}

async function listedId(own: LocalEnhancerOwnFiles): Promise<string> {
  await own.current()
  const id = own.view().files[0]?.id
  if (id === undefined) throw new Error('no own file listed')
  return id
}

function arg(args: readonly string[], flag: string): string | null {
  const index = args.indexOf(flag)
  return index < 0 ? null : (args[index + 1] ?? null)
}

describe('an own file loaded in place', () => {
  it('starts llama-server on the file and its projector where they are, at the measured context, and keeps what /props said', async () => {
    await writeOwnModel(join(folder, 'lantern-4b.Q4_K_M.gguf'))
    await writeOwnProjector(join(folder, 'lantern.BF16-mmproj.gguf'))
    const { runtime, own } = make(fakePolicy())
    const id = await listedId(own)
    expect(runtime.isModelDownloaded(id)).toBe(true)

    await runtime.loadModel(id)
    expect(runtime.status()).toMatchObject({ state: 'running', loadedModelId: id, statusText: 'Loaded: Test Lantern 4B' })
    expect(fake.launches).toHaveLength(1)
    const args = fake.launches[0]!.args
    expect(arg(args, '-m')).toBe(join(folder, 'lantern-4b.Q4_K_M.gguf'))
    expect(arg(args, '--mmproj')).toBe(join(folder, 'lantern.BF16-mmproj.gguf'))
    expect(arg(args, '-c')).toBe('32768')
    expect(args).not.toContain('--chat-template-file')
    expect(args).not.toContain('--jinja')
    expect(args).not.toContain('-ngl')
    expect(args.slice(0, 4)).toEqual(['-m', join(folder, 'lantern-4b.Q4_K_M.gguf'), '--mmproj', join(folder, 'lantern.BF16-mmproj.gguf')])
    expect(fake.requests.some((request) => request.method === 'GET' && request.path === '/props')).toBe(true)
    // Nothing was fetched for it: no model download, no release read.
    expect(fake.requests.some((request) => request.path.includes('/resolve/') || request.path.startsWith('/repos/'))).toBe(false)
    expect(own.view().files[0]!.confirmed).toEqual({ contextLength: 32_768, vision: true, audio: false, picturesOff: false })
    expect(runtime.holdsModel(id)).toBe(true)
  })

  it('starts a file with no projector text-only, its window from the server', async () => {
    await writeOwnModel(join(folder, 'plain.gguf'), { contextLength: 8192, template: '{{ messages }}' })
    const { runtime, own } = make(fakePolicy())
    const id = await listedId(own)
    await runtime.loadModel(id)
    const args = fake.launches[0]!.args
    expect(args).not.toContain('--mmproj')
    expect(arg(args, '-c')).toBe('8192')
    expect(own.view().files[0]).toMatchObject({ thinkingSwitch: false, confirmed: { contextLength: 8192, vision: false, picturesOff: false } })
  })

  it('drops a projector the server refuses and loads the file with its pictures off', async () => {
    await writeOwnModel(join(folder, 'lantern.gguf'))
    await writeOwnProjector(join(folder, 'mmproj-lantern.gguf'))
    fake.set({ fail: { launch: 'mmproj' } })
    const { runtime, own } = make(fakePolicy())
    const id = await listedId(own)
    await runtime.loadModel(id)
    expect(fake.launches.map((launch) => launch.args.includes('--mmproj'))).toEqual([true, false])
    expect(runtime.status()).toMatchObject({ state: 'running', loadedModelId: id, statusText: 'Loaded: Test Lantern 4B (pictures off)' })
    expect(own.view().files[0]!.confirmed).toMatchObject({ vision: false, picturesOff: true })
  })

  it('claims no pictures off when /props does not answer: the header’s pairing stands, the window unconfirmed', async () => {
    await writeOwnModel(join(folder, 'lantern.gguf'))
    await writeOwnProjector(join(folder, 'mmproj-lantern.gguf'))
    fake.set({ fail: { props: 'error' } })
    const { runtime, own } = make(fakePolicy())
    const id = await listedId(own)
    await runtime.loadModel(id)
    expect(fake.launches).toHaveLength(1)
    expect(runtime.status()).toMatchObject({ state: 'running', statusText: 'Loaded: Test Lantern 4B' })
    expect(own.view().files[0]!.confirmed).toEqual({ contextLength: null, vision: true, audio: false, picturesOff: false })
  })

  it('says pictures off when the server took the projector but answers that it takes no pictures', async () => {
    await writeOwnModel(join(folder, 'lantern.gguf'))
    await writeOwnProjector(join(folder, 'mmproj-lantern.gguf'))
    fake.set({ modalities: { vision: false, video: false, audio: false } })
    const { runtime, own } = make(fakePolicy())
    const id = await listedId(own)
    await runtime.loadModel(id)
    expect(fake.launches).toHaveLength(1)
    expect(own.view().files[0]!.confirmed).toMatchObject({ vision: false, picturesOff: true })
  })

  it('refuses an id MAIN does not list, and a file that changed or vanished since it was listed, starting nothing', async () => {
    const model = join(folder, 'lantern.gguf')
    await writeOwnModel(model)
    const { runtime, own } = make(fakePolicy())
    await expect(runtime.loadModel('own:0123456789abcdef')).rejects.toThrow(LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone)
    const id = await listedId(own)
    utimesSync(model, new Date(), new Date(Date.now() + 120_000))
    await expect(runtime.loadModel(id)).rejects.toThrow(LOCAL_ENHANCER_OWN_FILE_SENTENCES.changed('Test Lantern 4B'))
    rmSync(model)
    await expect(runtime.loadModel(id)).rejects.toThrow(LOCAL_ENHANCER_OWN_FILE_SENTENCES.vanished('Test Lantern 4B'))
    expect(fake.launches).toEqual([])
    expect(runtime.status().state).toBe('idle')
  })

  it('is started by a request while listed and unchanged, freed by the auto-unload, and never started once changed', async () => {
    const model = join(folder, 'lantern.gguf')
    await writeOwnModel(model)
    const { runtime, own } = make(fakePolicy())
    const id = await listedId(own)
    const end = runtime.beginRequest()
    expect(await runtime.ensureServerReady(id)).toEqual({ baseUrl: fake.url, apiKey: fake.apiKey })
    expect(runtime.status().loadedModelId).toBe(id)
    await end({ cancelled: false, autoUnload: true })
    expect(runtime.isRunning).toBe(false)
    expect(fake.stops).toBeGreaterThan(0)

    // swap frees it as it frees any model.
    expect(await runtime.ensureServerReady(id)).toEqual({ baseUrl: fake.url, apiKey: fake.apiKey })
    expect(await runtime.unloadIfOnlyHolder()).toBe(true)
    expect(runtime.isRunning).toBe(false)

    utimesSync(model, new Date(), new Date(Date.now() + 120_000))
    expect(await runtime.ensureServerReady(id)).toBeNull()
    expect(fake.launches).toHaveLength(2)
  })
})

/** Holds an own file's look at its files (`prepare`) as a slow or unreachable drive does, until it is let go. */
function holdPrepare(own: LocalEnhancerOwnFiles): { readonly begun: Promise<void>; readonly letGo: () => void } {
  const real = own.prepare.bind(own)
  let letGo: () => void = () => undefined
  let started: () => void = () => undefined
  const held = new Promise<void>((resolve) => (letGo = resolve))
  const begun = new Promise<void>((resolve) => (started = resolve))
  vi.spyOn(own, 'prepare').mockImplementation(async (id) => {
    started()
    await held
    return real(id)
  })
  return { begun, letGo }
}

/** Long enough for a start that should not happen to happen. */
const settled = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 150))

describe('an own file whose drive is slow', () => {
  it('ends the dialog’s load at once when it is cancelled, and never starts the server afterwards', async () => {
    await writeOwnModel(join(folder, 'lantern.gguf'))
    const { runtime, own } = make(fakePolicy())
    const id = await listedId(own)
    const { begun, letGo } = holdPrepare(own)
    const outcome = runtime.loadModel(id).then(
      () => 'loaded',
      (error: unknown) => (isCancel(error) ? 'cancelled' : 'failed')
    )
    await begun
    runtime.cancel()
    // At once: a drive that never answers must not hold the dialog.
    expect(await Promise.race([outcome, settled().then(() => 'still waiting')])).toBe('cancelled')
    letGo()
    await settled()
    expect(fake.launches).toEqual([])
    expect(runtime.isRunning).toBe(false)
    expect(runtime.status()).toMatchObject({ state: 'idle', loadedModelId: null })
  })

  it('leaves the model already running as it was when the next one is cancelled before anything was stopped', async () => {
    await writeOwnModel(join(folder, 'lantern.gguf'))
    await writeOwnModel(join(folder, 'second.gguf'), { name: 'Test Second 4B' })
    const { runtime, own } = make(fakePolicy())
    await own.current()
    const ids = own.view().files.map((file) => file.id)
    await runtime.loadModel(ids[0]!)
    const before = runtime.status()
    const { begun, letGo } = holdPrepare(own)
    const second = runtime.loadModel(ids[1]!).catch((error: unknown) => isCancel(error))
    await begun
    runtime.cancel()
    expect(await second).toBe(true)
    letGo()
    await settled()
    expect(runtime.status()).toMatchObject({ state: 'running', loadedModelId: ids[0], statusText: before.statusText })
    expect(fake.launches).toHaveLength(1)
  })

  it('starts no server for a request that was stopped while the file was looked at', async () => {
    await writeOwnModel(join(folder, 'lantern.gguf'))
    const { runtime, own } = make(fakePolicy())
    const id = await listedId(own)
    const { begun, letGo } = holdPrepare(own)
    const end = runtime.beginRequest()
    const ready = runtime.ensureServerReady(id)
    await begun
    await end({ cancelled: true, autoUnload: true })
    letGo()
    expect(await ready).toBeNull()
    await settled()
    expect(fake.launches).toEqual([])
    expect(runtime.isRunning).toBe(false)
  })

  it('starts no server once the app is quitting, and starts again when it is asked later', async () => {
    await writeOwnModel(join(folder, 'lantern.gguf'))
    const { runtime, own } = make(fakePolicy())
    const id = await listedId(own)
    const { begun, letGo } = holdPrepare(own)
    const ready = runtime.ensureServerReady(id)
    await begun
    await runtime.dispose()
    letGo()
    expect(await ready).toBeNull()
    await settled()
    expect(fake.launches).toEqual([])
    // An update that did not install leaves the app running: a dispose is no permanent end.
    vi.restoreAllMocks()
    expect(await runtime.ensureServerReady(id)).toEqual({ baseUrl: fake.url, apiKey: fake.apiKey })
  })

  it('starts no process when it is cancelled as the server’s folder is made', async () => {
    await writeOwnModel(join(folder, 'lantern.gguf'))
    const spawned: string[] = []
    const { runtime, own } = make(
      { mode: 'real' },
      {
        defaultStorageRoot: join(dataRoot, 'storage'),
        workDir: join(dataRoot, 'work'),
        findFreePortImpl: () => {
          // The last thing before the folder is made and the process started.
          queueMicrotask(() => queueMicrotask(() => runtime.cancel()))
          return Promise.resolve(45_123)
        },
        spawnImpl: (file) => {
          spawned.push(file)
          throw new Error('a cancelled load started a process')
        }
      }
    )
    const id = await listedId(own)
    await expect(runtime.loadModel(id)).rejects.toSatisfy(isCancel)
    expect(spawned).toEqual([])
    expect(runtime.status().state).toBe('idle')
    // and the folder made for it, with its key, is gone.
    expect(readdirSync(join(dataRoot, 'temp'))).toEqual([])
  })
})

describe('an own file started as a process', () => {
  it('runs in a folder of the app’s, never the user’s, and writes its log under a name with no colon', async () => {
    await writeOwnModel(join(folder, 'lantern.gguf'))
    const calls: { args: string[]; cwd: string }[] = []
    const workDir = join(dataRoot, 'work')
    const { runtime, own } = make(
      { mode: 'real' },
      {
        defaultStorageRoot: join(dataRoot, 'storage'),
        workDir,
        spawnImpl: (_file, args, cwd) => {
          calls.push({ args, cwd })
          const child = spawn(process.execPath, [FAKE_SERVER, ...args], { cwd, shell: false })
          children.push(child)
          return child
        }
      }
    )
    const id = await listedId(own)
    await runtime.loadModel(id)
    expect(calls).toHaveLength(1)
    // the launch's own folder, in the system's temp folder.
    expect(dirname(calls[0]!.cwd)).toBe(join(dataRoot, 'temp'))
    expect(basename(arg(calls[0]!.args, '-m') ?? '')).toBe('lantern.gguf')
    const logs = readdirSync(workDir).filter((name) => name.endsWith('.log'))
    expect(logs).toHaveLength(1)
    expect(logs[0]).toMatch(/^local_enhancer_own_[0-9a-f]{16}_\d+\.log$/u)
    // The unit fake answers no /props: the file loads, and its window stays unconfirmed.
    expect(own.view().files[0]!.confirmed).toMatchObject({ contextLength: null })
    expect(readdirSync(folder)).toEqual(['lantern.gguf'])
  })
})
