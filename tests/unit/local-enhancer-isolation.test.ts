import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  DEFAULT_LLAMA_CPP_BUILD,
  LOCAL_ENHANCER_ASSET_CATALOG,
  LOCAL_ENHANCER_RUNTIME_SPECS,
  knownLlamaCppCuda,
  llamaCppArchiveNames
} from '@shared/local-enhancer'
import {
  LLAMA_BUILD_MARKER,
  LOCAL_ENHANCER_DOWNLOAD_SENTENCES,
  LocalEnhancerRuntime,
  type LocalEnhancerRuntimeOptions
} from '../../src/main/local-enhancer'
import { localEnhancerAuthHeaders } from '../../src/main/local-enhancer-server'
import {
  LLAMA_FAKE_LAUNCH_PATH,
  LLAMA_FAKE_RELEASES_PATH,
  LLAMA_FAKE_STOP_PATH,
  LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL,
  LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL,
  llamaFakeOrigin,
  localEnhancerFakeEndpoints,
  localEnhancerHonoursDeveloperServer,
  localEnhancerIsolationPolicy,
  localEnhancerNetworkProblem,
  localEnhancerReadsOtherApps,
  localEnhancerTestStorageRoot,
  localEnhancerWriteProblem,
  type LocalEnhancerIsolation
} from '../../src/main/local-enhancer-isolation'
import { fakeLlamaFile, startFakeLlama, type FakeLlama } from '../fixtures/local-enhancer/fake-llama'
import { bookOf, repinnedLocalEnhancerCatalog } from './local-enhancer-test-catalog'

/**
 * Built-in AI · Text's isolation policy, and the runtime under each of its three modes. Every runtime
 * here is given a `spawnImpl` that fails the test if it is ever called: under a test hook no llama-server starts.
 */

const FAKE = 'APA_LLAMA_FAKE_ORIGIN'
const DATA = 'APA_APP_DATA_ROOT'

describe('llamaFakeOrigin', () => {
  it.each([
    ['http://127.0.0.1:4100', 'http://127.0.0.1:4100'],
    ['http://127.0.0.1:4100/', 'http://127.0.0.1:4100'],
    ['  http://127.0.0.1:4100  ', 'http://127.0.0.1:4100'],
    ['http://localhost:4100', 'http://localhost:4100'],
    ['http://LOCALHOST:4100', 'http://localhost:4100'],
    ['http://[::1]:4100', 'http://[::1]:4100'],
    ['http://127.0.0.1', 'http://127.0.0.1']
  ])('honours %s as %s', (value, origin) => {
    expect(llamaFakeOrigin(value)).toBe(origin)
  })

  it.each([
    [undefined],
    [''],
    ['   '],
    ['not a url'],
    ['https://127.0.0.1:4100'],
    ['ftp://127.0.0.1:4100'],
    ['file:///C:/fake'],
    ['http://example.com:4100'],
    ['http://huggingface.co'],
    ['http://10.0.0.5:4100'],
    ['http://192.168.1.2:4100'],
    ['http://127.0.0.2:4100'],
    ['http://0.0.0.0:4100'],
    ['http://localhost.example.com:4100'],
    ['http://user@127.0.0.1:4100'],
    ['http://user:secret@127.0.0.1:4100'],
    ['http://127.0.0.1:4100/path'],
    ['http://127.0.0.1:4100/v1'],
    ['http://127.0.0.1:4100?q=1'],
    ['http://127.0.0.1:4100#part']
  ])('ignores %s', (value) => {
    expect(llamaFakeOrigin(value)).toBeNull()
  })
})

describe('localEnhancerIsolationPolicy', () => {
  it('is the real thing with neither variable set, or with only blanks', () => {
    expect(localEnhancerIsolationPolicy({})).toEqual({ mode: 'real' })
    expect(localEnhancerIsolationPolicy({ [FAKE]: '  ', [DATA]: '' })).toEqual({ mode: 'real' })
  })

  it('reads a test data root alone as off', () => {
    expect(localEnhancerIsolationPolicy({ [DATA]: ' C:\\data ' })).toEqual({ mode: 'off', dataRoot: 'C:\\data' })
  })

  it('puts the fake origin ahead of the test data root, and keeps the data root beside it', () => {
    expect(localEnhancerIsolationPolicy({ [FAKE]: 'http://127.0.0.1:4100', [DATA]: 'C:\\data' })).toEqual({
      mode: 'fake',
      origin: 'http://127.0.0.1:4100',
      dataRoot: 'C:\\data'
    })
    expect(localEnhancerIsolationPolicy({ [FAKE]: 'http://127.0.0.1:4100' })).toEqual({
      mode: 'fake',
      origin: 'http://127.0.0.1:4100',
      dataRoot: null
    })
  })

  it('ignores a fake origin that is not loopback http: the data root alone decides then', () => {
    expect(localEnhancerIsolationPolicy({ [FAKE]: 'https://huggingface.co', [DATA]: 'C:\\data' })).toEqual({
      mode: 'off',
      dataRoot: 'C:\\data'
    })
    expect(localEnhancerIsolationPolicy({ [FAKE]: 'http://10.0.0.5:4100' })).toEqual({ mode: 'real' })
  })

  it('reads no other variable: sd.cpp’s own fake origin is not llama.cpp’s', () => {
    expect(localEnhancerIsolationPolicy({ APA_SDCPP_FAKE_ORIGIN: 'http://127.0.0.1:4100' })).toEqual({ mode: 'real' })
  })
})

describe('what each mode allows', () => {
  const real: LocalEnhancerIsolation = { mode: 'real' }
  const off: LocalEnhancerIsolation = { mode: 'off', dataRoot: join('C:', 'data') }
  const fake: LocalEnhancerIsolation = { mode: 'fake', origin: 'http://127.0.0.1:4100', dataRoot: join('C:', 'data') }
  const fakeAlone: LocalEnhancerIsolation = { mode: 'fake', origin: 'http://127.0.0.1:4100', dataRoot: null }

  it('keeps the default storage root inside a test data root, and leaves a real launch’s alone', () => {
    expect(localEnhancerTestStorageRoot(real)).toBeNull()
    expect(localEnhancerTestStorageRoot(off)).toBe(join('C:', 'data', 'localappdata', 'ai_prompt_writer', 'local_enhancer'))
    expect(localEnhancerTestStorageRoot(fake)).toBe(join('C:', 'data', 'localappdata', 'ai_prompt_writer', 'local_enhancer'))
    expect(localEnhancerTestStorageRoot(fakeAlone)).toBeNull()
  })

  it('writes in a real launch, never under a data root alone, and under a fake only inside the data root', () => {
    const inside = join('C:', 'data', 'localappdata', 'x.gguf')
    const outside = join('C:', 'elsewhere', 'x.gguf')
    expect(localEnhancerWriteProblem(real, outside)).toBeNull()
    expect(localEnhancerWriteProblem(off, inside)).toBe(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    expect(localEnhancerWriteProblem(fake, inside)).toBeNull()
    expect(localEnhancerWriteProblem(fake, join('C:', 'data'))).toBeNull()
    expect(localEnhancerWriteProblem(fake, outside)).toBe(LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL)
    expect(localEnhancerWriteProblem(fake, join('C:', 'data-other', 'x.gguf'))).toBe(LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL)
    expect(localEnhancerWriteProblem(fake, join('C:', 'data', '..', 'x.gguf'))).toBe(LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL)
    expect(localEnhancerWriteProblem(fakeAlone, inside)).toBe(LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL)
  })

  it('reads the network only outside a data root alone, every host from the fake under one', () => {
    expect(localEnhancerNetworkProblem(real)).toBeNull()
    expect(localEnhancerNetworkProblem(fake)).toBeNull()
    expect(localEnhancerNetworkProblem(off)).toBe(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    expect(localEnhancerFakeEndpoints(real)).toBeNull()
    expect(localEnhancerFakeEndpoints(off)).toBeNull()
    expect(localEnhancerFakeEndpoints(fake)).toEqual({
      huggingFace: 'http://127.0.0.1:4100',
      llamaReleases: `http://127.0.0.1:4100${LLAMA_FAKE_RELEASES_PATH}`,
      githubApi: 'http://127.0.0.1:4100'
    })
  })

  it('reads another app’s folder and honours the developer’s llama-server only in a real launch', () => {
    expect(localEnhancerReadsOtherApps(real)).toBe(true)
    expect(localEnhancerReadsOtherApps(off)).toBe(false)
    expect(localEnhancerReadsOtherApps(fake)).toBe(false)
    expect(localEnhancerHonoursDeveloperServer(real)).toBe(true)
    expect(localEnhancerHonoursDeveloperServer(off)).toBe(false)
    expect(localEnhancerHonoursDeveloperServer(fake)).toBe(false)
  })

  it('names the fake-only paths outside llama-server’s own', () => {
    expect(LLAMA_FAKE_LAUNCH_PATH.startsWith('/__apa/')).toBe(true)
    expect(LLAMA_FAKE_STOP_PATH.startsWith('/__apa/')).toBe(true)
  })
})

describe('the runtime’s storage root', () => {
  it('is this computer’s own in a real launch, as before', () => {
    const runtime = new LocalEnhancerRuntime({ env: { LOCALAPPDATA: 'C:\\local' } })
    expect(runtime.isolation).toEqual({ mode: 'real' })
    expect(runtime.storageRoot).toBe(join('C:\\local', 'ai_prompt_writer', 'local_enhancer'))
    expect(runtime.defaultRoot).toBe(runtime.storageRoot)
  })

  it('is inside the test data root under one, whatever LOCALAPPDATA says', () => {
    const dataRoot = join(tmpdir(), 'apa-isolation-root')
    for (const env of [
      { LOCALAPPDATA: 'C:\\local', [DATA]: dataRoot },
      { LOCALAPPDATA: 'C:\\local', [DATA]: dataRoot, [FAKE]: 'http://127.0.0.1:4100' }
    ]) {
      const runtime = new LocalEnhancerRuntime({ env })
      expect(runtime.defaultRoot).toBe(join(dataRoot, 'localappdata', 'ai_prompt_writer', 'local_enhancer'))
      expect(runtime.modelsRoot.startsWith(dataRoot)).toBe(true)
      expect(runtime.llamaRoot.startsWith(dataRoot)).toBe(true)
    }
  })

  it('keeps a root the user chose, and an injected default', () => {
    const runtime = new LocalEnhancerRuntime({ env: { [DATA]: 'C:\\data' }, storageRoot: 'D:\\models' })
    expect(runtime.storageRoot).toBe('D:\\models')
    expect(new LocalEnhancerRuntime({ env: { [DATA]: 'C:\\data' }, defaultStorageRoot: 'E:\\x' }).storageRoot).toBe('E:\\x')
  })
})

// ── The runtime against the fake ─────────────────────────

const MODEL = 'qwen35_4b_abliterated'
const SPEC = LOCAL_ENHANCER_RUNTIME_SPECS[MODEL]
const ASSETS = LOCAL_ENHANCER_ASSET_CATALOG[MODEL]

let root: string
let dataRoot: string
let fake: FakeLlama
let spawned: string[]
let fetched: string[]
const runtimes: LocalEnhancerRuntime[] = []

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), 'apa-le-isolation-'))
  dataRoot = join(root, 'data-root')
  mkdirSync(dataRoot, { recursive: true })
  fake = await startFakeLlama({ model: 'qwen35-4b' })
  spawned = []
  fetched = []
})

afterEach(async () => {
  for (const runtime of runtimes.splice(0)) await runtime.dispose()
  await fake.close()
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function makeRuntime(isolation: LocalEnhancerIsolation, overrides: Partial<LocalEnhancerRuntimeOptions> = {}): LocalEnhancerRuntime {
  const runtime = new LocalEnhancerRuntime({
    isolation,
    env: {},
    workDir: join(dataRoot, 'media_tools'),
    readyTimeoutMs: 10_000,
    readyPollIntervalMs: 25,
    downloadAttempts: 1,
    fetchImpl: (input, init) => {
      fetched.push(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url)
      return globalThis.fetch(input, init)
    },
    spawnImpl: (file) => {
      spawned.push(file)
      throw new Error(`a test hook started a process: ${file}`)
    },
    findFreePortImpl: () => Promise.reject(new Error('a test hook asked for a port')),
    ...overrides
  })
  runtimes.push(runtime)
  return runtime
}

function fakePolicy(data: string | null = dataRoot): LocalEnhancerIsolation {
  return { mode: 'fake', origin: fake.url, dataRoot: data }
}

/** The model's files, the build's marker and a stub `llama-server.exe`, as an install leaves them. */
function seedInstalled(storage: string, build = DEFAULT_LLAMA_CPP_BUILD): void {
  for (const spec of ASSETS) {
    for (const file of spec.files) {
      mkdirSync(join(storage, 'models', spec.targetFolder), { recursive: true })
      writeFileSync(join(storage, 'models', spec.targetFolder, file), `weights of ${file}`)
    }
  }
  const llama = join(storage, 'runtime', 'llama_cpp')
  mkdirSync(llama, { recursive: true })
  writeFileSync(join(llama, LLAMA_BUILD_MARKER), `${build}\n`)
  writeFileSync(join(llama, 'llama-server.exe'), 'a stub, not a program')
}

describe('under a test data root alone', () => {
  it('reads llama.cpp as not installed whatever is on the disk, and starts, fetches and writes nothing', async () => {
    const runtime = makeRuntime({ mode: 'off', dataRoot })
    seedInstalled(runtime.storageRoot)
    expect(runtime.isLlamaCppInstalled()).toBe(false)
    expect(runtime.isModelDownloaded(MODEL)).toBe(true)

    await expect(runtime.loadModel(MODEL)).rejects.toThrow(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    expect(runtime.status().state).toBe('error')
    await expect(runtime.ensureLlamaCppRuntime()).rejects.toThrow(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    await expect(runtime.fetchLatestLlamaBuild()).rejects.toThrow(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    await expect(runtime.ensureServerReady(MODEL)).resolves.toBeNull()
    expect(runtime.serverBaseUrl).toBeNull()
    expect(spawned).toEqual([])
    expect(fetched).toEqual([])
    expect(fake.requests).toEqual([])
  })

  it('ignores the developer’s own llama-server', async () => {
    const developer = join(root, 'dev', 'llama-server.exe')
    mkdirSync(join(root, 'dev'), { recursive: true })
    writeFileSync(developer, 'stub')
    const runtime = makeRuntime({ mode: 'off', dataRoot }, { env: { GGUF_CHAT_STUDIO_LLAMA_SERVER_PATH: developer } })
    seedInstalled(runtime.storageRoot)
    await expect(runtime.ensureServerReady(MODEL)).resolves.toBeNull()
    await expect(runtime.loadModel(MODEL)).rejects.toThrow(LOCAL_ENHANCER_TEST_ENVIRONMENT_REFUSAL)
    expect(spawned).toEqual([])
  })
})

describe('under a fake origin', () => {
  it('starts no process: the fake is told the launch and answers as the running llama-server', async () => {
    const runtime = makeRuntime(fakePolicy())
    seedInstalled(runtime.storageRoot)
    expect(runtime.isLlamaCppInstalled()).toBe(true)

    await runtime.loadModel(MODEL)
    expect(spawned).toEqual([])
    expect(runtime.isRunning).toBe(true)
    expect(runtime.serverBaseUrl).toBe(fake.url)
    expect(runtime.status()).toMatchObject({ state: 'running', loadedModelId: MODEL, serverBaseUrl: fake.url })

    expect(fake.launches).toHaveLength(1)
    const launch = fake.launches[0]!
    expect(launch.build).toBe(DEFAULT_LLAMA_CPP_BUILD)
    const arg = (flag: string): string | undefined => launch.args[launch.args.indexOf(flag) + 1]
    expect(basename(arg('-m') ?? '')).toBe(SPEC.modelFile)
    expect(arg('-m')?.startsWith(dataRoot)).toBe(true)
    expect(basename(arg('--mmproj') ?? '')).toBe(SPEC.mmprojFile)
    expect(arg('-c')).toBe(String(SPEC.contextLength))
    expect(arg('--port')).toBe(new URL(fake.url).port)
    expect(arg('--host')).toBe('127.0.0.1')

    // The server answers what the launch made it: the entry's window, a projector, the launched file.
    const props = (await (await fetch(`${fake.url}/props`, { headers: localEnhancerAuthHeaders(runtime.server!) })).json()) as Record<string, unknown>
    expect((props['default_generation_settings'] as Record<string, unknown>)['n_ctx']).toBe(SPEC.contextLength)
    expect(props['modalities']).toEqual({ vision: true, video: true, audio: false })
    expect(props['model_path']).toBe(arg('-m'))

    // Unloading tells the fake, which then answers nothing, as a stopped server.
    await runtime.unloadModel()
    expect(runtime.isRunning).toBe(false)
    expect(runtime.serverBaseUrl).toBeNull()
    expect(fake.stops).toBe(1)
    expect(fake.serving).toBe(false)
    await expect(fetch(`${fake.url}/v1/models`)).rejects.toThrow()
  })

  it('a request brings the fake back after an unload, and the last request’s end unloads it (auto-unload)', async () => {
    const runtime = makeRuntime(fakePolicy())
    seedInstalled(runtime.storageRoot)
    expect(await runtime.ensureServerReady(MODEL)).toEqual({ baseUrl: fake.url, apiKey: fake.apiKey })
    const end = runtime.beginRequest()
    await end({ cancelled: false, autoUnload: true })
    expect(runtime.isRunning).toBe(false)
    expect(fake.stops).toBe(1)
    expect(await runtime.ensureServerReady(MODEL)).toEqual({ baseUrl: fake.url, apiKey: fake.apiKey })
    expect(fake.launches).toHaveLength(2)
    // the only holder unloads it for a local generation.
    await expect(runtime.unloadIfOnlyHolder()).resolves.toBe(true)
    expect(fake.stops).toBe(2)
    expect(spawned).toEqual([])
  })

  it('a launch the fake refuses is a server that exits while starting', async () => {
    fake.set({ fail: { launch: 'exit' } })
    const runtime = makeRuntime(fakePolicy())
    seedInstalled(runtime.storageRoot)
    await expect(runtime.loadModel(MODEL)).rejects.toThrow('llama-server exited unexpectedly while starting (code 1).')
    expect(runtime.isRunning).toBe(false)
    expect(runtime.serverBaseUrl).toBeNull()
    expect(spawned).toEqual([])
  })

  it('never uses the developer’s own llama-server', async () => {
    const developer = join(root, 'dev', 'llama-server.exe')
    mkdirSync(join(root, 'dev'), { recursive: true })
    writeFileSync(developer, 'stub')
    const runtime = makeRuntime(fakePolicy(), { env: { WAN2GP_LLAMA_SERVER_PATH: developer } })
    seedInstalled(runtime.storageRoot)
    await runtime.loadModel(MODEL)
    expect(runtime.status().statusText).not.toContain('from environment')
    expect(spawned).toEqual([])
    expect(fake.launches).toHaveLength(1)
  })

  it('installs llama.cpp from the fake’s release archives into the test’s own root', async () => {
    const runtime = makeRuntime(fakePolicy())
    expect(runtime.isLlamaCppInstalled()).toBe(false)
    await runtime.ensureLlamaCppRuntime()
    expect(runtime.isLlamaCppInstalled()).toBe(true)
    // the marker names the backend too (CUDA under a test's isolation).
    expect(readFileSync(join(runtime.llamaRoot, LLAMA_BUILD_MARKER), 'utf8').trim()).toBe(`${DEFAULT_LLAMA_CPP_BUILD} cuda`)
    expect(existsSync(join(runtime.llamaRoot, 'llama-server.exe'))).toBe(true)
    const names = llamaCppArchiveNames(DEFAULT_LLAMA_CPP_BUILD, knownLlamaCppCuda(DEFAULT_LLAMA_CPP_BUILD) ?? '')
    // under the fake its own release is read for the archives and their digests (they are its own).
    expect(fake.requests.map((request) => request.path)).toEqual([
      `/repos/ggml-org/llama.cpp/releases/tags/${DEFAULT_LLAMA_CPP_BUILD}`,
      `${LLAMA_FAKE_RELEASES_PATH}/${DEFAULT_LLAMA_CPP_BUILD}/${names.server}`,
      `${LLAMA_FAKE_RELEASES_PATH}/${DEFAULT_LLAMA_CPP_BUILD}/${names.cudaRuntime}`
    ])
    expect(fetched.every((url) => url.startsWith(fake.url))).toBe(true)
    expect(spawned).toEqual([])
  })

  it('reads the newest build from the fake’s release list, at the GitHub API’s path', async () => {
    const runtime = makeRuntime(fakePolicy())
    await expect(runtime.fetchLatestLlamaBuild()).resolves.toBe('b13677')
    expect(fake.requests.map((request) => request.path)).toEqual(['/repos/ggml-org/llama.cpp/releases?per_page=30'])
  })

  it('downloads a missing model file from the fake into the test’s own root', async () => {
    const [spec] = ASSETS
    const fileName = spec?.files[0] ?? ''
    // at the pinned revision, held to the pinned size and sha256 (the fake's file, pinned here).
    const revision = 'c0ffee'.repeat(6) + 'c0ff'
    const served = fakeLlamaFile(spec?.repoId ?? '', revision, fileName, 70_000)
    fake.set({ files: [served] })
    const book = bookOf(repinnedLocalEnhancerCatalog(MODEL, (name) => (name === fileName ? { body: served.body, repository: served.repository, revision, path: fileName } : null)))
    const runtime = makeRuntime(fakePolicy(), { models: () => book })
    seedInstalled(runtime.storageRoot)
    const target = join(runtime.modelsRoot, spec?.targetFolder ?? '', fileName)
    rmSync(target)
    await runtime.loadModel(MODEL)
    expect(readFileSync(target)).toEqual(fake.file(spec?.repoId ?? '', revision, fileName)?.body)
    expect(fake.requests.some((request) => request.path.includes(`/resolve/${revision}/`))).toBe(true)
    expect(fake.requests.some((request) => request.path.includes('/resolve/main/'))).toBe(false)
    expect(spawned).toEqual([])
  })

  /** One of qwen's files missing, served by the fake at a pinned revision, and a book pinned to `pinned` bytes for it. */
  function missingFileFromFake(pinned: (served: Buffer) => Buffer): { fileName: string; target: string; options: Partial<LocalEnhancerRuntimeOptions> } {
    const [spec] = ASSETS
    const fileName = spec?.files[0] ?? ''
    const revision = 'ba5eba11'.repeat(5)
    const served = fakeLlamaFile(spec?.repoId ?? '', revision, fileName, 70_000)
    fake.set({ files: [served] })
    const book = bookOf(
      repinnedLocalEnhancerCatalog(MODEL, (name) =>
        name === fileName ? { body: pinned(served.body), repository: served.repository, revision, path: fileName } : null
      )
    )
    return { fileName, target: join(spec?.targetFolder ?? '', fileName), options: { models: () => book } }
  }

  it('removes a file the fake serves whose sha256 is not the pinned one, and asks for it once', async () => {
    // The same size, other bytes: only the hash can tell.
    const { fileName, target, options } = missingFileFromFake((served) => Buffer.alloc(served.length, 7))
    const runtime = makeRuntime(fakePolicy(), options)
    seedInstalled(runtime.storageRoot)
    const path = join(runtime.modelsRoot, target)
    rmSync(path)
    await expect(runtime.loadModel(MODEL)).rejects.toThrow(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.wrongHash(fileName))
    expect(existsSync(path)).toBe(false)
    expect(existsSync(`${path}.part`)).toBe(false)
    expect(fake.requests.filter((request) => request.path.includes('/resolve/'))).toHaveLength(1)
    expect(fake.launches).toEqual([])
    expect(spawned).toEqual([])
  })

  it('refuses a model the drive has no room for before asking the fake for anything', async () => {
    const { target, options } = missingFileFromFake((served) => served)
    const runtime = makeRuntime(fakePolicy(), { ...options, driveSpaceImpl: () => Promise.resolve({ free: 0 }) })
    seedInstalled(runtime.storageRoot)
    rmSync(join(runtime.modelsRoot, target))
    await expect(runtime.loadModel(MODEL)).rejects.toThrow(
      LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noRoom('Qwen3.5-4B Abliterated', 70_000, 0)
    )
    expect(fake.requests.some((request) => request.path.includes('/resolve/'))).toBe(false)
    expect(fake.launches).toEqual([])
    expect(spawned).toEqual([])
  })

  it('writes nothing outside the test data root: a model or a build there is refused before any request', async () => {
    const outside = join(root, 'elsewhere')
    const runtime = makeRuntime(fakePolicy(), { storageRoot: outside })
    await expect(runtime.loadModel(MODEL)).rejects.toThrow(LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL)
    await expect(runtime.ensureLlamaCppRuntime()).rejects.toThrow(LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL)
    expect(existsSync(outside)).toBe(false)
    expect(fake.requests).toEqual([])

    // With no data root at all, nothing is written anywhere.
    const alone = makeRuntime(fakePolicy(null), { storageRoot: join(dataRoot, 'storage') })
    await expect(alone.ensureLlamaCppRuntime()).rejects.toThrow(LOCAL_ENHANCER_FAKE_OUTSIDE_REFUSAL)
    expect(existsSync(join(dataRoot, 'storage'))).toBe(false)
    expect(spawned).toEqual([])
  })
})
