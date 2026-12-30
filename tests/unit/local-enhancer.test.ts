import { spawn, type ChildProcess } from 'node:child_process'
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http'
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  renameSync,
  rmSync,
  writeFileSync
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  DEFAULT_DOWNLOAD_ORIGINS,
  LLAMA_BUILD_MARKER,
  LOCAL_ENHANCER_DOWNLOAD_SENTENCES,
  LLAMA_RETIRED_SUFFIX,
  LLAMA_STAGING_SUFFIX,
  LocalEnhancerRuntime,
  assertAllowedDownloadUrl,
  defaultKillTree,
  findLlamaServer,
  huggingFaceFileUrl,
  killTreeArgs,
  swapInDirectory,
  type LocalEnhancerRuntimeOptions,
  type LocalEnhancerStatus
} from '../../src/main/local-enhancer'
import { localEnhancerAuthHeaders } from '../../src/main/local-enhancer-server'
import { ZipError, extractZip, readZipEntries, safeEntryPath } from '../../src/main/zip'
import { getLocalEnhancerAssets } from './local-enhancer-test-catalog'
import { listenOnFetchablePort } from '../../src/main/fetchable-port'
import { FfmpegService, type ExecFile, type ProcessResult } from '../../src/main/ffmpeg'
import { ConfigStore } from '../../src/main/config-store'
import type { AppPaths } from '../../src/main/paths'
import { LOCAL_ENHANCER_PROVIDER_ID, configSchema } from '@shared/config'
import {
  DEFAULT_LLAMA_CPP_BUILD,
  DEFAULT_LOCAL_ENHANCER_STORAGE_MODE,
  effectiveLlamaCppBuild,
  knownLlamaCppCuda,
  llamaCppArchiveNames,
  LOCAL_ENHANCER_ASSET_CATALOG,
  LOCAL_ENHANCER_MODELS,
  LOCAL_ENHANCER_MODEL_IDS,
  LOCAL_ENHANCER_RUNTIME_SPECS,
  findLocalEnhancerModel,
  resolveLocalEnhancerStorageRoot
} from '@shared/local-enhancer'

/**
 * Several of these tests start `tests/fixtures/fake-llama-server.mjs` as a REAL
 * Node child process and then poll it for readiness. Under the load of the whole
 * suite running in parallel forks that cold start is far slower than when the file
 * runs alone, and the run was failed on it rather than on behaviour. The budgets
 * below are ceilings, not costs: a healthy server is ready in milliseconds.
 */
vi.setConfig({ testTimeout: 60_000, hookTimeout: 60_000 })
import { makeZip } from '../fixtures/make-zip'
import type { LocalEnhancerModelBook } from '@shared/local-enhancer-models'
import { LOCAL_ENHANCER_UNLISTED_MODEL, localEnhancerModels } from '../../src/main/local-enhancer-models'
import {
  TEST_LANTERN_ENTRY,
  TEST_LANTERN_REPOSITORY,
  TEST_LANTERN_REVISION,
  bookOf,
  bundledLocalEnhancerCatalog,
  repinnedLocalEnhancerCatalog
} from './local-enhancer-test-catalog'

/**
 * The Local Enhancer runtime, driven end to end.
 *
 * Two things are real here on purpose: the **fixture HTTP server** every
 * download goes through, and the **fake `llama-server`** the runtime spawns as
 * an actual child process and probes over an actual socket. Nothing downloads a
 * real model or a real llama.cpp build; the endpoints and the spawned binary
 * are injected, not the logic under test.
 */

const FAKE_SERVER = fileURLToPath(new URL('../fixtures/fake-llama-server.mjs', import.meta.url))
const BUILD = DEFAULT_LLAMA_CPP_BUILD
const { server: SERVER_ARCHIVE, cudaRuntime: CUDA_ARCHIVE } = llamaCppArchiveNames(
  BUILD,
  knownLlamaCppCuda(BUILD) ?? 'missing'
)

// ── Fixture HTTP server ─────────────────────────────────────

interface FixtureServer {
  origin: string
  requests: { path: string; range: string | null }[]
  files: Map<string, Buffer>
  archives: Map<string, Buffer>
  /** Answer 200 for a ranged request, as some CDNs do. */
  ignoreRange: boolean
  close: () => Promise<void>
}

function serveBuffer(req: IncomingMessage, res: ServerResponse, body: Buffer, honourRange: boolean): void {
  const range = honourRange ? req.headers.range : undefined
  const match = typeof range === 'string' ? /^bytes=(\d+)-/.exec(range) : null
  if (match) {
    const start = Number(match[1])
    const slice = body.subarray(start)
    res.writeHead(206, {
      'content-length': String(slice.length),
      'content-range': `bytes ${start}-${body.length - 1}/${body.length}`
    })
    res.end(slice)
    return
  }
  res.writeHead(200, { 'content-length': String(body.length) })
  res.end(body)
}

async function startFixture(): Promise<FixtureServer> {
  const server = createServer((req, res) => {
    const url = new URL(req.url ?? '/', 'http://fixture.invalid')
    api.requests.push({
      path: url.pathname,
      range: typeof req.headers.range === 'string' ? req.headers.range : null
    })
    const name = decodeURIComponent(url.pathname.split('/').pop() ?? '')
    const body = url.pathname.startsWith('/releases/download/')
      ? api.archives.get(name)
      : api.files.get(name)
    if (body === undefined) {
      res.writeHead(404, { 'content-type': 'text/plain' })
      res.end(`no fixture for ${url.pathname}`)
      return
    }
    serveBuffer(req, res, body, !api.ignoreRange)
  })
  const api: FixtureServer = {
    origin: '',
    requests: [],
    files: new Map<string, Buffer>(),
    archives: new Map<string, Buffer>(),
    ignoreRange: false,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections()
        server.close(() => resolve())
      })
  }
  // Not a bare listen(0): on a machine whose ephemeral range starts low, the OS can
  // pick a port fetch refuses outright, and the test fails with "bad port".
  api.origin = `http://127.0.0.1:${await listenOnFetchablePort(server)}`
  return api
}

// ── Shared state ────────────────────────────────────────────

let root: string
let storageRoot: string
let workDir: string
let tempRoot: string
let fixture: FixtureServer
let statuses: LocalEnhancerStatus[]
let runtimes: LocalEnhancerRuntime[]
let children: ChildProcess[]

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), 'apa-le-'))
  storageRoot = join(root, 'store')
  workDir = join(root, 'work')
  tempRoot = join(root, 'temp')
  mkdirSync(workDir, { recursive: true })
  fixture = await startFixture()
  fixture.archives.set(
    SERVER_ARCHIVE,
    makeZip([
      { name: 'build/bin/llama-server.exe', data: 'MZ fake server' },
      { name: 'build/bin/ggml.dll', data: 'ggml' }
    ])
  )
  fixture.archives.set(
    CUDA_ARCHIVE,
    makeZip([{ name: 'build/bin/cudart64_13.dll', data: 'cudart' }])
  )
  statuses = []
  runtimes = []
  children = []
})

afterEach(async () => {
  for (const runtime of runtimes) await runtime.dispose()
  for (const child of children) {
    try {
      child.kill('SIGKILL')
    } catch {
      // Already gone.
    }
  }
  await fixture.close()
  // A child killed just above can still hold a file under root for a moment on Windows, where the
  // removal then fails with EPERM (seen once in a full run on 2026-12-04): retry it, as Node allows.
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function makeRuntime(overrides: Partial<LocalEnhancerRuntimeOptions> = {}): LocalEnhancerRuntime {
  const runtime = new LocalEnhancerRuntime({
    defaultStorageRoot: storageRoot,
    workDir,
    tempRoot,
    env: {},
    readyTimeoutMs: 30_000,
    readyPollIntervalMs: 25,
    downloadAttempts: 1,
    downloadOrigins: [...DEFAULT_DOWNLOAD_ORIGINS, fixture.origin],
    endpoints: {
      huggingFace: fixture.origin,
      llamaReleases: `${fixture.origin}/releases/download`,
      githubApi: fixture.origin
    },
    onStatus: (status) => statuses.push(status),
    // the bundled catalogue's pins (a test that downloads pins its own bytes), and a drive that does not
    // answer, so no test reads this computer's free space or depends on it.
    models: () => BUNDLED_BOOK,
    driveSpaceImpl: () => Promise.resolve(null),
    // the CUDA backend whatever this computer has, and the default build's archives by name alone, as
    // before: the fixture's zips are not the release's, so a test that checks digests pins its own.
    detectBackendImpl: () => 'cuda',
    knownArchives: (build, backend) =>
      build === BUILD && backend === 'cuda'
        ? [SERVER_ARCHIVE, CUDA_ARCHIVE].map((name) => ({ name, size: null, sha256: null }))
        : null,
    ...overrides
  })
  runtimes.push(runtime)
  return runtime
}

const BUNDLED_BOOK = bookOf(bundledLocalEnhancerCatalog())

interface SpawnCall {
  file: string
  args: string[]
  cwd: string
  child: ChildProcess
}

function fakeSpawn(
  calls: SpawnCall[],
  extraEnv: Record<string, string> = {}
): (file: string, args: string[], cwd: string) => ChildProcess {
  return (file, args, cwd) => {
    const child = spawn(process.execPath, [FAKE_SERVER, ...args], {
      cwd,
      shell: false,
      env: { ...process.env, ...extraEnv }
    })
    children.push(child)
    calls.push({ file, args, cwd, child })
    return child
  }
}

function seedRemoteModel(modelId: string): void {
  for (const spec of getLocalEnhancerAssets(modelId)) {
    for (const file of spec.files) {
      fixture.files.set(file, Buffer.from(`contents of ${file}`.repeat(4)))
    }
  }
}

function seedLocalModel(modelId: string): void {
  for (const spec of getLocalEnhancerAssets(modelId)) {
    const dir = join(storageRoot, 'models', spec.targetFolder)
    mkdirSync(dir, { recursive: true })
    for (const file of spec.files) writeFileSync(join(dir, file), `local ${file}`)
  }
}

/** A pre-installed llama.cpp tree whose marker matches the pinned build. */
function seedInstalledRuntime(build = BUILD): string {
  const binDir = join(storageRoot, 'runtime', 'llama_cpp', 'build', 'bin')
  mkdirSync(binDir, { recursive: true })
  const exe = join(binDir, 'llama-server.exe')
  writeFileSync(exe, 'MZ')
  writeFileSync(join(storageRoot, 'runtime', 'llama_cpp', LLAMA_BUILD_MARKER), `${build}\n`)
  return exe
}

async function waitFor(predicate: () => boolean, timeoutMs = 8_000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (predicate()) return
    await new Promise((resolve) => setTimeout(resolve, 20))
  }
  throw new Error('Timed out waiting for a condition.')
}

/** A fetch that never settles until the caller's signal is aborted. */
const hangingFetch: typeof fetch = (_input, init) =>
  new Promise((_resolve, reject) => {
    const signal = init?.signal ?? null
    if (signal === null) return
    signal.addEventListener('abort', () => {
      reject(signal.reason instanceof Error ? signal.reason : new Error('aborted'))
    })
  })

// ══════════════════════════════════════════════════════════
// Catalogue
// ══════════════════════════════════════════════════════════

describe('the Local Enhancer catalogue', () => {
  it('carries all seven Flutter model ids, in catalogue order', () => {
    // These strings index `local_enhancer_model_no` in a persisted config.json. A typo
    // here silently repoints an existing user's saved selection.
    expect(LOCAL_ENHANCER_MODELS.map((m) => m.id)).toEqual([
      'llama_joycaption_beta_one',
      'qwen35_4b_abliterated',
      'qwen35_9b_abliterated',
      'gemma4_e4b',
      'gemma4_26b_a4b',
      'gemma4_e4b_uncensored',
      'gemma4_26b_a4b_uncensored'
    ])
    expect(LOCAL_ENHANCER_MODEL_IDS).toEqual(LOCAL_ENHANCER_MODELS.map((m) => m.id))
  })

  it('keeps the labels, context lengths and capability flags', () => {
    expect(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'llama_joycaption_beta_one')).toEqual({
      id: 'llama_joycaption_beta_one',
      label: 'Llama JoyCaption Beta One',
      supportsImage: true,
      supportsVideo: false,
      supportsThinking: false,
      supportsThinkingToggle: false,
      contextLength: 8192
    })
    expect(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'qwen35_4b_abliterated')?.contextLength).toBe(32768)
    expect(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'qwen35_9b_abliterated')?.supportsThinkingToggle).toBe(true)
    expect(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'gemma4_e4b')?.contextLength).toBe(131072)
    expect(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'gemma4_26b_a4b')?.contextLength).toBe(262144)
    expect(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'gemma4_e4b_uncensored')?.label).toBe('Gemma 4 E4B Uncensored')
    expect(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'gemma4_26b_a4b_uncensored')?.contextLength).toBe(262144)
    expect(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'nope')).toBeNull()
  })

  it('pulls the Gemma chat template from Google and the weights from a quant repo', () => {
    const specs = LOCAL_ENHANCER_ASSET_CATALOG.gemma4_e4b
    expect(specs[0]?.repoId).toBe('google/gemma-4-E4B-it')
    expect(specs[0]?.files).toContain('chat_template.jinja')
    expect(specs[1]?.repoId).toBe('lmstudio-community/gemma-4-E4B-it-GGUF')
    expect(specs[1]?.files).toEqual([
      'gemma-4-E4B-it-Q4_K_M.gguf',
      'mmproj-gemma-4-E4B-it-BF16.gguf'
    ])
    // The uncensored variants take the mmproj from the community quant and the
    // weights from a third repo.
    const uncensored = LOCAL_ENHANCER_ASSET_CATALOG.gemma4_e4b_uncensored
    expect(uncensored).toHaveLength(3)
    expect(uncensored[2]?.repoId).toBe('TrevorJS/gemma-4-E4B-it-uncensored-GGUF')
  })

  it('gives every model a runtime spec whose files come from its asset specs', () => {
    for (const id of LOCAL_ENHANCER_MODEL_IDS) {
      const spec = LOCAL_ENHANCER_RUNTIME_SPECS[id]
      const assets = LOCAL_ENHANCER_ASSET_CATALOG[id]
      const files = assets.flatMap((a) => [...a.files])
      const folders = new Set(assets.map((a) => a.targetFolder))
      expect(folders).toEqual(new Set([spec.assetsFolder]))
      expect(files).toContain(spec.modelFile)
      if (spec.mmprojFile !== null) expect(files).toContain(spec.mmprojFile)
      if (spec.chatTemplateFile !== null) expect(files).toContain(spec.chatTemplateFile)
      expect(spec.contextLength).toBe(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, id)?.contextLength)
    }
  })

  // at the file's pinned revision, never `resolve/main` (whose bytes may move under the sha256).
  it('builds Hugging Face resolve URLs at the pinned revision', () => {
    const revision = 'a'.repeat(40)
    expect(huggingFaceFileUrl('https://huggingface.co', { repository: 'a/b', revision, path: 'x.gguf' })).toBe(
      `https://huggingface.co/a/b/resolve/${revision}/x.gguf`
    )
    expect(
      huggingFaceFileUrl('https://huggingface.co/', { repository: 'a/b', revision, path: 'sub/dir/x y.gguf' })
    ).toBe(`https://huggingface.co/a/b/resolve/${revision}/sub/dir/x%20y.gguf`)
  })
})

// ══════════════════════════════════════════════════════════
// Storage root
// ══════════════════════════════════════════════════════════

describe('storage root selection', () => {
  it('falls back LOCALAPPDATA → APPDATA → temp under ai_prompt_writer/local_enhancer', () => {
    const local = new LocalEnhancerRuntime({ env: { LOCALAPPDATA: 'C:\\local', APPDATA: 'C:\\app' } })
    expect(local.storageRoot).toBe(join('C:\\local', 'ai_prompt_writer', 'local_enhancer'))
    const roaming = new LocalEnhancerRuntime({ env: { APPDATA: 'C:\\app' } })
    expect(roaming.storageRoot).toBe(join('C:\\app', 'ai_prompt_writer', 'local_enhancer'))
    const temp = new LocalEnhancerRuntime({ env: {} })
    expect(temp.storageRoot).toBe(join(tmpdir(), 'ai_prompt_writer', 'local_enhancer'))
  })

  it('splits the root into models/ and runtime/', () => {
    const runtime = makeRuntime()
    expect(runtime.modelsRoot).toBe(join(storageRoot, 'models'))
    expect(runtime.runtimeRoot).toBe(join(storageRoot, 'runtime'))
    expect(runtime.llamaRoot).toBe(join(storageRoot, 'runtime', 'llama_cpp'))
  })

  it('honours the custom-path mode and treats an empty path as "use the default"', () => {
    expect(resolveLocalEnhancerStorageRoot('custom', 'D:\\models', 'C:\\app')).toBe('D:\\models')
    expect(resolveLocalEnhancerStorageRoot('custom', '   ', 'C:\\app')).toBeNull()
    expect(resolveLocalEnhancerStorageRoot('app_dir', '', 'C:\\app')).toBe('C:\\app')
    expect(resolveLocalEnhancerStorageRoot('appdata', 'D:\\ignored', 'C:\\app')).toBeNull()
    expect(resolveLocalEnhancerStorageRoot('nonsense', '', 'C:\\app')).toBeNull()
    expect(DEFAULT_LOCAL_ENHANCER_STORAGE_MODE).toBe('appdata')
  })

  it('setStorageRoot with a custom path moves both roots, and clearing it moves them back', () => {
    const runtime = makeRuntime()
    runtime.setStorageRoot('D:\\models\\local')
    expect(runtime.storageRoot).toBe('D:\\models\\local')
    expect(runtime.modelsRoot).toBe(join('D:\\models\\local', 'models'))
    runtime.setStorageRoot('   ')
    expect(runtime.storageRoot).toBe(storageRoot)
  })

  it('setLlamaCppBuild falls back to the pinned default on an empty value', () => {
    const runtime = makeRuntime()
    expect(runtime.llamaBuild).toBe(DEFAULT_LLAMA_CPP_BUILD)
    runtime.setLlamaCppBuild('b9999')
    expect(runtime.llamaBuild).toBe('b9999')
    runtime.setLlamaCppBuild('  ')
    expect(runtime.llamaBuild).toBe(DEFAULT_LLAMA_CPP_BUILD)
  })

  it('reports a model as downloaded only when every asset file is present and non-empty', () => {
    const runtime = makeRuntime()
    expect(runtime.isModelDownloaded('llama_joycaption_beta_one')).toBe(false)
    seedLocalModel('llama_joycaption_beta_one')
    expect(runtime.isModelDownloaded('llama_joycaption_beta_one')).toBe(true)
    const dir = join(storageRoot, 'models', 'Llama_Joycaption_Beta_One_Hf_Llava_GGUF')
    writeFileSync(join(dir, 'Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf'), '')
    expect(runtime.isModelDownloaded('llama_joycaption_beta_one')).toBe(false)
    expect(runtime.isModelDownloaded('not_a_model')).toBe(false)
  })
})

// ══════════════════════════════════════════════════════════
// llama.cpp install
// ══════════════════════════════════════════════════════════

describe('the llama.cpp runtime install', () => {
  it('downloads both archives, extracts them in Node and writes the build marker', async () => {
    const runtime = makeRuntime()
    await runtime.ensureLlamaCppRuntime()

    const paths = fixture.requests.map((r) => r.path)
    expect(paths).toContain(`/releases/download/${BUILD}/${SERVER_ARCHIVE}`)
    expect(paths).toContain(`/releases/download/${BUILD}/${CUDA_ARCHIVE}`)
    expect(existsSync(join(storageRoot, 'runtime', 'llama_cpp', 'build', 'bin', 'llama-server.exe'))).toBe(true)
    expect(existsSync(join(storageRoot, 'runtime', 'llama_cpp', 'build', 'bin', 'cudart64_13.dll'))).toBe(true)
    // the marker names the backend too.
    expect(readFileSync(join(storageRoot, 'runtime', 'llama_cpp', LLAMA_BUILD_MARKER), 'utf8')).toBe(
      `${BUILD} cuda\n`
    )
    expect(runtime.isLlamaCppInstalled()).toBe(true)
    expect(runtime.status().state).toBe('idle')
    // The archives are cleaned up, and never were in the scratch directory: nothing is left beside the build.
    expect(readdirSync(workDir).filter((n) => n.endsWith('.zip'))).toEqual([])
    expect(readdirSync(join(storageRoot, 'runtime'))).toEqual(['llama_cpp'])
  })

  it('skips the download entirely when the marker matches the requested build', async () => {
    seedInstalledRuntime()
    const runtime = makeRuntime()
    await runtime.ensureLlamaCppRuntime()
    expect(fixture.requests).toHaveLength(0)
  })

  it('deletes and re-downloads when the marker names a different build', async () => {
    const stale = seedInstalledRuntime('b0001')
    writeFileSync(join(storageRoot, 'runtime', 'llama_cpp', 'stale-marker.txt'), 'x')
    const runtime = makeRuntime()
    expect(runtime.isLlamaCppInstalled()).toBe(false)

    await runtime.ensureLlamaCppRuntime()
    expect(fixture.requests.map((r) => r.path)).toContain(
      `/releases/download/${BUILD}/${SERVER_ARCHIVE}`
    )
    // The whole tree was rebuilt, so the stale sibling file is gone.
    expect(existsSync(join(storageRoot, 'runtime', 'llama_cpp', 'stale-marker.txt'))).toBe(false)
    expect(existsSync(stale)).toBe(true)
    expect(runtime.isLlamaCppInstalled()).toBe(true)
  })

  it('honours the environment override before any download', async () => {
    const exe = join(root, 'dev-build', 'llama-server.exe')
    mkdirSync(join(root, 'dev-build'), { recursive: true })
    writeFileSync(exe, 'MZ')
    const runtime = makeRuntime({ env: { AI_PROMPT_WRITER_LLAMA_SERVER_PATH: exe } })
    await runtime.ensureLlamaCppRuntime()
    expect(fixture.requests).toHaveLength(0)
    expect(statuses.some((s) => s.statusText.includes('from environment'))).toBe(true)
  })

  it('searches an override that names a directory', async () => {
    const dir = join(root, 'dev-tree')
    mkdirSync(join(dir, 'bin'), { recursive: true })
    writeFileSync(join(dir, 'bin', 'llama-server.exe'), 'MZ')
    const runtime = makeRuntime({ env: { AI_PROMPT_WRITER_LLAMA_SERVER_PATH: dir } })
    await runtime.ensureLlamaCppRuntime()
    expect(fixture.requests).toHaveLength(0)
    expect(statuses.some((s) => s.statusText.includes(join(dir, 'bin', 'llama-server.exe')))).toBe(
      true
    )
  })

  it('fails with the documented message when the archives hold no server', async () => {
    fixture.archives.set(SERVER_ARCHIVE, makeZip([{ name: 'build/bin/ggml.dll', data: 'x' }]))
    const runtime = makeRuntime()
    await expect(runtime.ensureLlamaCppRuntime()).rejects.toThrow(
      'llama-server not found after extracting llama.cpp.'
    )
    expect(runtime.status().state).toBe('error')
    expect(runtime.status().statusText).toContain('Failed:')
  })

  it('surfaces an HTTP failure on the archive', async () => {
    fixture.archives.delete(CUDA_ARCHIVE)
    const runtime = makeRuntime()
    await expect(runtime.ensureLlamaCppRuntime()).rejects.toThrow(
      /Failed to download CUDA runtime \(404\)/
    )
  })

  // a tag the app never shipped is installed from its own release's file list.
  it('installs a pinned tag from the archives its release lists, newest CUDA first', async () => {
    const pinned = 'b9100'
    const cuda124 = llamaCppArchiveNames(pinned, '12.4')
    const cuda135 = llamaCppArchiveNames(pinned, '13.5')
    fixture.files.set(
      pinned,
      Buffer.from(
        JSON.stringify({
          tag_name: pinned,
          assets: [cuda124.server, cuda124.cudaRuntime, cuda135.server, cuda135.cudaRuntime].map(
            (name) => ({ name })
          )
        })
      )
    )
    fixture.archives.set(cuda135.server, fixture.archives.get(SERVER_ARCHIVE) ?? Buffer.alloc(0))
    fixture.archives.set(cuda135.cudaRuntime, fixture.archives.get(CUDA_ARCHIVE) ?? Buffer.alloc(0))
    const runtime = makeRuntime({ llamaBuild: pinned })
    await runtime.ensureLlamaCppRuntime()
    const paths = fixture.requests.map((r) => r.path)
    expect(paths).toContain(`/releases/download/${pinned}/${cuda135.server}`)
    expect(paths).toContain(`/releases/download/${pinned}/${cuda135.cudaRuntime}`)
    expect(paths.some((path) => path.includes('12.4'))).toBe(false)
    expect(runtime.isLlamaCppInstalled()).toBe(true)
  })

  it('refuses a pinned release with no Windows CUDA build, keeping the installed one', async () => {
    const exe = seedInstalledRuntime('b0001')
    fixture.files.set(
      'b9101',
      Buffer.from(JSON.stringify({ tag_name: 'b9101', assets: [{ name: 'nightly-tag.txt' }] }))
    )
    const runtime = makeRuntime({ llamaBuild: 'b9101' })
    await expect(runtime.ensureLlamaCppRuntime()).rejects.toThrow(
      'llama.cpp release b9101 has no Windows CUDA build.'
    )
    expect(existsSync(exe)).toBe(true)
  })

  it('refuses a pinned tag that is not a build tag before any request', async () => {
    const runtime = makeRuntime({ llamaBuild: 'v1.1.0' })
    await expect(runtime.ensureLlamaCppRuntime()).rejects.toThrow('is not a llama.cpp build tag')
    expect(fixture.requests).toHaveLength(0)
  })

  // a new build is assembled beside the installed one and swapped in only when complete.
  describe('keeps the installed build until the new one is ready', () => {
    const llamaRoot = (): string => join(storageRoot, 'runtime', 'llama_cpp')
    const staging = (): string => `${llamaRoot()}${LLAMA_STAGING_SUFFIX}`
    const retired = (): string => `${llamaRoot()}${LLAMA_RETIRED_SUFFIX}`
    const expectOldBuildIntact = (exe: string): void => {
      expect(existsSync(exe)).toBe(true)
      expect(readFileSync(join(llamaRoot(), LLAMA_BUILD_MARKER), 'utf8')).toBe('b0001\n')
      expect(existsSync(staging())).toBe(false)
      expect(existsSync(retired())).toBe(false)
    }

    it('leaves the old build in place when a download fails', async () => {
      const exe = seedInstalledRuntime('b0001')
      fixture.archives.delete(CUDA_ARCHIVE)
      const runtime = makeRuntime()
      await expect(runtime.ensureLlamaCppRuntime()).rejects.toThrow(/CUDA runtime \(404\)/)
      expectOldBuildIntact(exe)
    })

    it('leaves the old build in place when the archives hold no server', async () => {
      const exe = seedInstalledRuntime('b0001')
      fixture.archives.set(SERVER_ARCHIVE, makeZip([{ name: 'build/bin/ggml.dll', data: 'x' }]))
      const runtime = makeRuntime()
      await expect(runtime.ensureLlamaCppRuntime()).rejects.toThrow('llama-server not found')
      expectOldBuildIntact(exe)
    })

    it('leaves the old build in place when the install is cancelled', async () => {
      const exe = seedInstalledRuntime('b0001')
      const runtime = makeRuntime({ fetchImpl: hangingFetch })
      const install = runtime.ensureLlamaCppRuntime()
      await waitFor(() => statuses.some((s) => s.statusText.includes('Installing llama.cpp runtime (')))
      runtime.cancel()
      await expect(install).rejects.toThrow()
      expect(runtime.status().state).toBe('idle')
      expectOldBuildIntact(exe)
    })

    it('swaps the new build in and removes the old one and the staging folder', async () => {
      seedInstalledRuntime('b0001')
      const runtime = makeRuntime()
      await runtime.ensureLlamaCppRuntime()
      expect(readFileSync(join(llamaRoot(), LLAMA_BUILD_MARKER), 'utf8')).toBe(`${BUILD} cuda\n`)
      expect(existsSync(join(llamaRoot(), 'build', 'bin', 'cudart64_13.dll'))).toBe(true)
      expect(existsSync(staging())).toBe(false)
      expect(existsSync(retired())).toBe(false)
    })

    it('clears a staging folder a crash left behind', async () => {
      mkdirSync(join(staging(), 'build', 'bin'), { recursive: true })
      writeFileSync(join(staging(), 'build', 'bin', 'half-written.dll'), 'x')
      const runtime = makeRuntime()
      await runtime.ensureLlamaCppRuntime()
      expect(existsSync(staging())).toBe(false)
      expect(existsSync(join(llamaRoot(), 'build', 'bin', 'half-written.dll'))).toBe(false)
      expect(runtime.isLlamaCppInstalled()).toBe(true)
    })

    it('puts back an installed build a crash left aside mid-swap, with no download', async () => {
      seedInstalledRuntime()
      renameSync(llamaRoot(), retired())
      const runtime = makeRuntime()
      await runtime.ensureLlamaCppRuntime()
      expect(fixture.requests).toHaveLength(0)
      expect(existsSync(retired())).toBe(false)
      expect(runtime.isLlamaCppInstalled()).toBe(true)
    })

    it('swapInDirectory moves the old folder back when the new one cannot be moved in', async () => {
      const target = join(root, 'target')
      mkdirSync(target)
      writeFileSync(join(target, 'keep.txt'), 'old')
      await expect(
        swapInDirectory(join(root, 'missing'), target, join(root, 'target.old'))
      ).rejects.toThrow()
      expect(readFileSync(join(target, 'keep.txt'), 'utf8')).toBe('old')
      expect(existsSync(join(root, 'target.old'))).toBe(false)
    })
  })

  it('finds llama-server recursively, and reports null for a tree without one', async () => {
    const exe = seedInstalledRuntime()
    await expect(findLlamaServer(join(storageRoot, 'runtime', 'llama_cpp'))).resolves.toBe(exe)
    await expect(findLlamaServer(join(root, 'missing'))).resolves.toBeNull()
  })
})

// ══════════════════════════════════════════════════════════
// Downloads
// ══════════════════════════════════════════════════════════

describe('model downloads', () => {
  // every download is held to the catalogue's pins, so each test serves bytes it pinned itself.
  const JOY = 'llama_joycaption_beta_one'
  const JOY_FILES = ['Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf', 'llama-joycaption-beta-one-llava-mmproj-model-f16.gguf']

  /** The bundled catalogue with JoyCaption's two files pinned to `body` (one body for both, or one each). */
  function joyBook(body: Buffer | ((name: string) => Buffer)): LocalEnhancerModelBook {
    return bookOf(repinnedLocalEnhancerCatalog(JOY, (name) => ({ body: typeof body === 'function' ? body(name) : body })))
  }

  function joyPin(name: string): { revision: string } {
    const file = bundledLocalEnhancerCatalog()
      .entries.find((entry) => entry.id === JOY)
      ?.files.find((one) => one.name === name)
    if (file === undefined) throw new Error(`no ${name}`)
    return file
  }

  it('fetches every asset file at its pinned revision and skips the ones already on disk', async () => {
    seedRemoteModel(JOY)
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({
      spawnImpl: fakeSpawn(calls),
      models: () => joyBook((name) => fixture.files.get(name) ?? Buffer.alloc(0))
    })

    await runtime.loadModel(JOY)
    expect(runtime.isModelDownloaded(JOY)).toBe(true)
    const downloaded = fixture.requests.filter((r) => r.path.includes('/resolve/'))
    expect(downloaded).toHaveLength(2)
    // Never `resolve/main`: the revision the catalogue pins, whose bytes cannot move under the sha256.
    for (const name of JOY_FILES) {
      expect(downloaded.some((r) => r.path.endsWith(`/resolve/${joyPin(name).revision}/${encodeURIComponent(name)}`))).toBe(true)
    }
    expect(downloaded.some((r) => r.path.includes('/resolve/main/'))).toBe(false)

    // A second load with everything cached fetches nothing further.
    fixture.requests.length = 0
    await runtime.unloadModel()
    await runtime.loadModel(JOY)
    expect(fixture.requests.filter((r) => r.path.includes('/resolve/'))).toHaveLength(0)
    expect(statuses.some((s) => s.statusText.startsWith('Already present:'))).toBe(true)
  }, 60_000)

  it('resumes from a partial .part file with a Range request', async () => {
    const body = Buffer.from('0123456789abcdefghijklmnopqrstuvwxyz')
    fixture.files.set(JOY_FILES[0]!, body)
    fixture.files.set(JOY_FILES[1]!, body)
    const dir = join(storageRoot, 'models', 'Llama_Joycaption_Beta_One_Hf_Llava_GGUF')
    mkdirSync(dir, { recursive: true })
    const target = join(dir, JOY_FILES[0]!)
    writeFileSync(`${target}.part`, body.subarray(0, 10))

    seedInstalledRuntime()
    const runtime = makeRuntime({ spawnImpl: fakeSpawn([]), models: () => joyBook(body) })
    await runtime.loadModel(JOY)

    expect(readFileSync(target)).toEqual(body)
    const ranged = fixture.requests.find((r) => r.range !== null)
    expect(ranged?.range).toBe('bytes=10-')
    expect(statuses.some((s) => s.statusText.includes('Resuming'))).toBe(true)
  }, 60_000)

  it('restarts from zero when the server ignores the Range header', async () => {
    const body = Buffer.from('0123456789abcdefghijklmnopqrstuvwxyz')
    fixture.files.set(JOY_FILES[0]!, body)
    fixture.files.set(JOY_FILES[1]!, body)
    fixture.ignoreRange = true
    const dir = join(storageRoot, 'models', 'Llama_Joycaption_Beta_One_Hf_Llava_GGUF')
    mkdirSync(dir, { recursive: true })
    const target = join(dir, JOY_FILES[0]!)
    writeFileSync(`${target}.part`, body.subarray(0, 10))

    seedInstalledRuntime()
    const runtime = makeRuntime({ spawnImpl: fakeSpawn([]), models: () => joyBook(body) })
    await runtime.loadModel(JOY)

    // Not 10 bytes longer than it should be: the partial was discarded.
    expect(readFileSync(target)).toEqual(body)
    expect(statuses.some((s) => s.statusText.includes('cannot be resumed'))).toBe(true)
  }, 60_000)

  it('refuses a body shorter than content-length and discards the partial', async () => {
    seedInstalledRuntime()
    const shortFetch: typeof fetch = () =>
      Promise.resolve(
        new Response(new Uint8Array([1, 2, 3]), {
          status: 200,
          headers: { 'content-length': '4096' }
        })
      )
    const runtime = makeRuntime({
      fetchImpl: shortFetch,
      spawnImpl: fakeSpawn([]),
      models: () => joyBook(Buffer.alloc(4096, 7))
    })

    await expect(runtime.loadModel(JOY)).rejects.toThrow(
      /ended at 3 bytes, expected 4096/
    )
    const part = join(
      storageRoot,
      'models',
      'Llama_Joycaption_Beta_One_Hf_Llava_GGUF',
      'Llama-Joycaption-Beta-One-Hf-Llava-Q4_K.gguf.part'
    )
    expect(existsSync(part)).toBe(false)
    expect(runtime.status().state).toBe('error')
  })

  it('retries a failed attempt before giving up', async () => {
    seedInstalledRuntime()
    let downloads = 0
    const flakyFetch: typeof fetch = (input) => {
      // The readiness probe shares this seam; only the model downloads
      // are the ones being made to fail.
      if (String(input).includes('/v1/models')) {
        return Promise.resolve(new Response('{}', { status: 200 }))
      }
      downloads++
      if (downloads < 3) return Promise.resolve(new Response('boom', { status: 500 }))
      return Promise.resolve(
        new Response(new Uint8Array([1, 2, 3]), {
          status: 200,
          headers: { 'content-length': '3' }
        })
      )
    }
    const runtime = makeRuntime({
      fetchImpl: flakyFetch,
      downloadAttempts: 3,
      spawnImpl: fakeSpawn([]),
      models: () => joyBook(Buffer.from([1, 2, 3]))
    })
    await runtime.loadModel(JOY)
    // Two failures, one success, then the second asset file.
    expect(downloads).toBe(4)
    expect(runtime.isModelDownloaded(JOY)).toBe(true)
    expect(statuses.some((s) => s.statusText.startsWith('Retrying'))).toBe(true)
  }, 60_000)

  it('says why a load’s download failed in the app’s words alone: never a folder, an address or a system’s message', async () => {
    seedInstalledRuntime()
    const failureOf = async (options: Partial<LocalEnhancerRuntimeOptions>): Promise<{ message: string; lines: string[]; last: string }> => {
      statuses.length = 0
      const runtime = makeRuntime({ spawnImpl: fakeSpawn([]), models: () => joyBook(Buffer.from([1, 2, 3])), ...options })
      const error: unknown = await runtime.loadModel(JOY).then(
        () => null,
        (cause: unknown) => cause
      )
      expect(runtime.status().state).toBe('error')
      const lines = statuses.map((status) => status.statusText)
      return { message: error instanceof Error ? error.message : '', lines, last: runtime.status().statusText }
    }
    // A model folder that cannot be made: a file stands where the storage root would be.
    writeFileSync(join(root, 'a-file'), 'x')
    const unwritable = await failureOf({ defaultStorageRoot: join(root, 'a-file', 'storage') })
    expect(unwritable.message).toBe(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.notWritten)
    expect(unwritable.last).toBe(`Error: ${LOCAL_ENHANCER_DOWNLOAD_SENTENCES.notWritten}`)
    expect(unwritable.lines.join('\n')).not.toMatch(/a-file|ENOTDIR|ENOENT|mkdir/u)
    // A connection that fails, on every try.
    const dropped = await failureOf({
      downloadAttempts: 2,
      fetchImpl: () => Promise.reject(new TypeError('fetch failed', { cause: new Error('getaddrinfo ENOTFOUND cdn.example.test') }))
    })
    expect(dropped.message).toBe(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noConnection)
    expect(dropped.last).toBe(`Error: ${LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noConnection}`)
    expect(dropped.lines.some((line) => line.startsWith('Retrying'))).toBe(true)
    expect(dropped.lines.join('\n')).not.toMatch(/fetch failed|cdn\.example/u)
    // The app's own sentence stays: a refusal's status is said, on the retry's line too.
    const refused = await failureOf({ downloadAttempts: 2, fetchImpl: () => Promise.resolve(new Response('page', { status: 503 })) })
    expect(refused.message).toContain('(503)')
    expect(refused.lines.find((line) => line.startsWith('Retrying'))).toContain('(503)')
  }, 60_000)

  it('removes a file whose sha256 is not the pinned one, and does not retry it', async () => {
    const pinned = Buffer.from('the bytes the catalogue names, exactly')
    const served = Buffer.from('other bytes of the very same length!!!')
    expect(served.length).toBe(pinned.length)
    fixture.files.set(JOY_FILES[0]!, served)
    fixture.files.set(JOY_FILES[1]!, served)
    seedInstalledRuntime()
    const runtime = makeRuntime({ spawnImpl: fakeSpawn([]), downloadAttempts: 3, models: () => joyBook(pinned) })

    await expect(runtime.loadModel(JOY)).rejects.toThrow(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.wrongHash(JOY_FILES[0]!))
    const dir = join(storageRoot, 'models', 'Llama_Joycaption_Beta_One_Hf_Llava_GGUF')
    expect(existsSync(join(dir, JOY_FILES[0]!))).toBe(false)
    expect(existsSync(join(dir, `${JOY_FILES[0]!}.part`))).toBe(false)
    // One request: the same address gives the same bytes, so a wrong file is not fetched again.
    expect(fixture.requests.filter((r) => r.path.includes('/resolve/'))).toHaveLength(1)
    expect(runtime.isModelDownloaded(JOY)).toBe(false)
  }, 60_000)

  it('refuses a model the drive has no room for, before anything is fetched', async () => {
    seedRemoteModel(JOY)
    seedInstalledRuntime()
    const asked: string[] = []
    const runtime = makeRuntime({
      spawnImpl: fakeSpawn([]),
      models: () => joyBook((name) => fixture.files.get(name) ?? Buffer.alloc(0)),
      driveSpaceImpl: (folder) => {
        asked.push(folder)
        return Promise.resolve({ free: 1024 })
      }
    })
    const needed = JOY_FILES.reduce((sum, name) => sum + (fixture.files.get(name)?.length ?? 0), 0)

    await expect(runtime.loadModel(JOY)).rejects.toThrow(
      LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noRoom('Llama JoyCaption Beta One', needed, 1024)
    )
    expect(asked).toEqual([join(storageRoot, 'models')])
    expect(fixture.requests).toHaveLength(0)
    expect(existsSync(join(storageRoot, 'models', 'Llama_Joycaption_Beta_One_Hf_Llava_GGUF'))).toBe(false)
  })

  it('keeps a file of the seven already on disk, present and non-empty, without hashing or sizing it', async () => {
    // Downloaded from `resolve/main` by an older build: neither the pinned size nor the sha256 is today's.
    seedLocalModel(JOY)
    seedInstalledRuntime()
    let hashed = 0
    const runtime = makeRuntime({
      spawnImpl: fakeSpawn([]),
      models: () => joyBook(Buffer.alloc(9999, 1)),
      hashFileImpl: () => {
        hashed++
        return Promise.resolve('0'.repeat(64))
      }
    })
    expect(runtime.isModelDownloaded(JOY)).toBe(true)
    await runtime.loadModel(JOY)
    expect(runtime.status().state).toBe('running')
    expect(hashed).toBe(0)
    expect(fixture.requests.filter((r) => r.path.includes('/resolve/'))).toHaveLength(0)
  }, 60_000)

  it('counts a new entry’s file only at its pinned size, and downloads the rest of it', async () => {
    const body = Buffer.from('lantern weights '.repeat(20))
    const template = Buffer.from('{{ messages }}')
    const book = bookOf(
      repinnedLocalEnhancerCatalog(
        'test_lantern_9b',
        (name) => ({ body: name.endsWith('.gguf') ? body : template }),
        [TEST_LANTERN_ENTRY]
      )
    )
    const dir = join(storageRoot, 'models', 'Test_Lantern_9B')
    mkdirSync(dir, { recursive: true })
    // A file of the right name at the wrong size is not the model's.
    writeFileSync(join(dir, 'lantern-9b-Q4_K_M.gguf'), 'truncated')
    writeFileSync(join(dir, 'chat_template.jinja'), template)
    fixture.files.set('lantern-9b-Q4_K_M.gguf', body)
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({ spawnImpl: fakeSpawn(calls), models: () => book })
    expect(runtime.isModelDownloaded('test_lantern_9b')).toBe(false)

    await runtime.loadModel('test_lantern_9b')
    expect(readFileSync(join(dir, 'lantern-9b-Q4_K_M.gguf'))).toEqual(body)
    const fetched = fixture.requests.filter((r) => r.path.includes('/resolve/')).map((r) => r.path)
    expect(fetched).toEqual([`/${TEST_LANTERN_REPOSITORY}/resolve/${TEST_LANTERN_REVISION}/lantern-9b-Q4_K_M.gguf`])
    expect(runtime.isModelDownloaded('test_lantern_9b')).toBe(true)
    // Launched from its own files, with its own context and template, in its own folder.
    expect(calls[0]?.args).toEqual([
      '-m',
      join(dir, 'lantern-9b-Q4_K_M.gguf'),
      '--host',
      '127.0.0.1',
      '--port',
      calls[0]?.args[5],
      '-c',
      '49152',
      '--api-key-file',
      'key.txt',
      '--jinja',
      '--chat-template-file',
      join(dir, 'chat_template.jinja')
    ])
    expect(dirname(calls[0]?.cwd ?? '')).toBe(tempRoot)
    expect(runtime.status().statusText).toBe('Loaded: Test Lantern 9B')
  }, 60_000)

  it('refuses an entry that can no longer be downloaded, and still loads its files on disk', async () => {
    const json = repinnedLocalEnhancerCatalog(JOY, () => null)
    const closed = bookOf({
      ...json,
      entries: json.entries.map((entry) => (entry.id === JOY ? { ...entry, downloadable: false } : entry))
    })
    seedInstalledRuntime()
    const runtime = makeRuntime({ spawnImpl: fakeSpawn([]), models: () => closed })
    await expect(runtime.loadModel(JOY)).rejects.toThrow(
      LOCAL_ENHANCER_DOWNLOAD_SENTENCES.notDownloadable('Llama JoyCaption Beta One')
    )
    expect(fixture.requests).toHaveLength(0)

    seedLocalModel(JOY)
    await runtime.loadModel(JOY)
    expect(runtime.status().state).toBe('running')
  }, 60_000)

  it('downloads nothing before MAIN has read a catalogue: the seven’s book knows no pins', async () => {
    seedInstalledRuntime()
    const runtime = makeRuntime({ spawnImpl: fakeSpawn([]), models: localEnhancerModels })
    await expect(runtime.loadModel(JOY)).rejects.toThrow(LOCAL_ENHANCER_DOWNLOAD_SENTENCES.noPins('Llama JoyCaption Beta One'))
    expect(fixture.requests).toHaveLength(0)
    // Its files on disk still load, as they always did.
    seedLocalModel(JOY)
    await runtime.loadModel(JOY)
    expect(runtime.status().state).toBe('running')
  }, 60_000)

  it('refuses a URL outside the allow-list before any request is made', () => {
    expect(() =>
      assertAllowedDownloadUrl('https://evil.example/x.gguf', DEFAULT_DOWNLOAD_ORIGINS)
    ).toThrow(/unexpected host/)
    expect(() => assertAllowedDownloadUrl('file:///C:/windows', DEFAULT_DOWNLOAD_ORIGINS)).toThrow(
      /non-HTTP/
    )
    expect(() => assertAllowedDownloadUrl('not a url', DEFAULT_DOWNLOAD_ORIGINS)).toThrow(
      /malformed/
    )
    expect(
      assertAllowedDownloadUrl('https://huggingface.co/a/b', DEFAULT_DOWNLOAD_ORIGINS).host
    ).toBe('huggingface.co')
  })

  // GitHub's latest release (v1.1.0) holds no binaries; builds are pre-releases.
  it('reads the newest build that has Windows CUDA archives from the releases list', async () => {
    const win = (build: string, cuda: string): { name: string }[] => {
      const names = llamaCppArchiveNames(build, cuda)
      return [{ name: names.server }, { name: names.cudaRuntime }]
    }
    fixture.files.set(
      'releases',
      Buffer.from(
        JSON.stringify([
          { tag_name: 'v1.1.0', assets: [{ name: 'nightly-tag.txt' }] },
          { tag_name: 'b9003', draft: true, assets: win('b9003', '13.5') },
          { tag_name: 'b9002', assets: [{ name: 'llama-b9002-bin-macos-arm64.tar.gz' }] },
          { tag_name: 'b9001', assets: win('b9001', '13.5') },
          { tag_name: 'b9000', assets: win('b9000', '13.5') }
        ])
      )
    )
    const runtime = makeRuntime()
    await expect(runtime.fetchLatestLlamaBuild()).resolves.toBe('b9001')
  })

  it('says so when no listed release has a Windows CUDA build', async () => {
    fixture.files.set(
      'releases',
      Buffer.from(JSON.stringify([{ tag_name: 'v1.1.0', assets: [{ name: 'nightly-tag.txt' }] }]))
    )
    const runtime = makeRuntime()
    await expect(runtime.fetchLatestLlamaBuild()).rejects.toThrow('No recent llama.cpp release')
  })

  it('reports a GitHub API failure rather than silently keeping the old tag', async () => {
    const runtime = makeRuntime()
    await expect(runtime.fetchLatestLlamaBuild()).rejects.toThrow('GitHub API error 404')
  })
})

// ══════════════════════════════════════════════════════════
// Zip extraction
// ══════════════════════════════════════════════════════════

describe('in-Node zip extraction', () => {
  it('extracts stored and deflated entries into nested directories', async () => {
    const zipPath = join(root, 'ok.zip')
    writeFileSync(
      zipPath,
      makeZip([
        { name: 'top.txt', data: 'top', method: 'store' },
        { name: 'nested/deep/file.bin', data: 'x'.repeat(5000) },
        { name: 'nested/', data: '' }
      ])
    )
    const target = join(root, 'out')
    const written = await extractZip(zipPath, target)
    expect(readFileSync(join(target, 'top.txt'), 'utf8')).toBe('top')
    expect(readFileSync(join(target, 'nested', 'deep', 'file.bin'), 'utf8')).toBe('x'.repeat(5000))
    expect(written).toHaveLength(2)
  })

  it('refuses a ../ entry and writes nothing at all', async () => {
    const zipPath = join(root, 'evil.zip')
    writeFileSync(
      zipPath,
      makeZip([
        { name: 'safe.txt', data: 'fine' },
        { name: '../escaped.txt', data: 'pwned' }
      ])
    )
    const target = join(root, 'out')
    await expect(extractZip(zipPath, target)).rejects.toThrow(ZipError)
    // The refusal happens before the first byte is written, so the innocent
    // sibling entry does not land either.
    expect(existsSync(join(target, 'safe.txt'))).toBe(false)
    expect(existsSync(join(root, 'escaped.txt'))).toBe(false)
  })

  it('refuses backslash traversal, absolute paths and drive letters', () => {
    const target = join(root, 'out')
    expect(() => safeEntryPath(target, '..\\..\\windows\\system32\\evil.dll')).toThrow(ZipError)
    expect(() => safeEntryPath(target, '/etc/passwd')).toThrow(/absolute/)
    expect(() => safeEntryPath(target, 'C:\\windows\\evil.dll')).toThrow(/absolute/)
    expect(() => safeEntryPath(target, 'a/../../b')).toThrow(/escapes/)
    expect(() => safeEntryPath(target, '')).toThrow(ZipError)
    // A name that only *looks* alarming is fine.
    expect(safeEntryPath(target, './build/bin/llama-server.exe')).toBe(
      join(target, 'build', 'bin', 'llama-server.exe')
    )
  })

  it('refuses an encrypted entry', async () => {
    const zipPath = join(root, 'enc.zip')
    writeFileSync(zipPath, makeZip([{ name: 'secret.bin', data: 'x', encrypted: true }]))
    await expect(extractZip(zipPath, join(root, 'out'))).rejects.toThrow(/encrypted/)
  })

  it('refuses a file that is not a zip at all', async () => {
    const notZip = join(root, 'not.zip')
    writeFileSync(notZip, 'this is not an archive, it is a sentence')
    await expect(readZipEntries(notZip)).rejects.toThrow(/no end-of-central-directory/)
  })

  it('reports entry metadata from the central directory', async () => {
    const zipPath = join(root, 'meta.zip')
    writeFileSync(zipPath, makeZip([{ name: 'a/b.txt', data: 'hello' }, { name: 'a/', data: '' }]))
    const entries = await readZipEntries(zipPath)
    expect(entries.map((e) => e.name)).toEqual(['a/b.txt', 'a/'])
    expect(entries[0]?.uncompressedSize).toBe(5)
    expect(entries[0]?.compressionMethod).toBe(8)
    expect(entries[1]?.isDirectory).toBe(true)
  })
})

// ══════════════════════════════════════════════════════════
// Server lifecycle
// ══════════════════════════════════════════════════════════

describe('the llama-server lifecycle', () => {
  it('starts on a free port with the documented argv and becomes ready', async () => {
    seedLocalModel('gemma4_e4b')
    const exe = seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({ spawnImpl: fakeSpawn(calls) })

    await runtime.loadModel('gemma4_e4b')

    expect(runtime.status().state).toBe('running')
    expect(runtime.status().loadedModelId).toBe('gemma4_e4b')
    expect(runtime.status().statusText).toBe('Loaded: Gemma 4 E4B')
    expect(runtime.isRunning).toBe(true)

    const call = calls[0]
    expect(call?.file).toBe(exe)
    const assets = join(storageRoot, 'models', 'Gemma4_E4B')
    // a folder of the launch's own, which holds its key; never the model's.
    expect(dirname(call?.cwd ?? '')).toBe(tempRoot)
    expect(call?.args.slice(0, 4)).toEqual([
      '-m',
      join(assets, 'gemma-4-E4B-it-Q4_K_M.gguf'),
      '--mmproj',
      join(assets, 'mmproj-gemma-4-E4B-it-BF16.gguf')
    ])
    expect(call?.args.slice(4, 6)).toEqual(['--host', '127.0.0.1'])
    expect(call?.args[6]).toBe('--port')
    expect(Number(call?.args[7])).toBeGreaterThan(0)
    expect(call?.args.slice(8)).toEqual([
      '-c',
      '131072',
      '--api-key-file',
      'key.txt',
      '--jinja',
      '--chat-template-file',
      join(assets, 'chat_template.jinja')
    ])

    // The base URL is a live server, not a formatted string.
    const base = runtime.status().serverBaseUrl
    expect(base).toBe(`http://127.0.0.1:${String(call?.args[7])}`)
    const completion = await fetch(`${base ?? ''}/v1/chat/completions`, {
      method: 'POST',
      headers: localEnhancerAuthHeaders(runtime.server!)
    })
    expect(await completion.text()).toContain('Hello')
  }, 60_000)

  it('omits --mmproj and the chat template for a model that has neither', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({ spawnImpl: fakeSpawn(calls) })
    await runtime.loadModel('qwen35_4b_abliterated')
    expect(calls[0]?.args).not.toContain('--jinja')
    expect(calls[0]?.args).toContain('--mmproj')
    // no GPU layer count after the entry's context: llama-server's --fit places the layers.
    expect(calls[0]?.args.slice(-4)).toEqual(['-c', '32768', '--api-key-file', 'key.txt'])
    expect(calls[0]?.args).not.toContain('-ngl')
  }, 60_000)

  it('writes the server log into the work directory', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const runtime = makeRuntime({ spawnImpl: fakeSpawn([]), now: () => 1234 })
    await runtime.loadModel('qwen35_4b_abliterated')
    await waitFor(() => existsSync(join(workDir, 'local_enhancer_qwen35_4b_abliterated_1234.log')))
    const log = readFileSync(
      join(workDir, 'local_enhancer_qwen35_4b_abliterated_1234.log'),
      'utf8'
    )
    expect(log).toContain('fake-llama-server argv=')
  }, 60_000)

  it('fails fast when the server exits during the readiness wait', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const runtime = makeRuntime({
      spawnImpl: fakeSpawn([], { FAKE_LLAMA_EXIT_AFTER_MS: '50', FAKE_LLAMA_EXIT_CODE: '7' })
    })
    await expect(runtime.loadModel('qwen35_4b_abliterated')).rejects.toThrow(
      /exited unexpectedly while starting \(code 7\)/
    )
    expect(runtime.status().state).toBe('error')
    expect(runtime.status().serverBaseUrl).toBeNull()
  }, 60_000)

  it('times out with the last probe error attached', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const runtime = makeRuntime({
      readyTimeoutMs: 200,
      readyPollIntervalMs: 20,
      spawnImpl: fakeSpawn([], { FAKE_LLAMA_READY_DELAY_MS: '60000' })
    })
    await expect(runtime.loadModel('qwen35_4b_abliterated')).rejects.toThrow(
      /Timed out waiting for llama-server\./
    )
    expect(runtime.status().state).toBe('error')
  }, 60_000)

  it('surfaces a crash that happens after the server was ready', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const runtime = makeRuntime({ spawnImpl: fakeSpawn([], { FAKE_LLAMA_EXIT_CODE: '3' }) })
    await runtime.loadModel('qwen35_4b_abliterated')
    expect(runtime.status().state).toBe('running')

    await fetch(`${runtime.status().serverBaseUrl ?? ''}/__exit`)
    await waitFor(() => runtime.status().state === 'error')
    expect(runtime.status().statusText).toMatch(/exited unexpectedly \(code 3\)/)
    expect(runtime.status().serverBaseUrl).toBeNull()
    expect(runtime.status().loadedModelId).toBeNull()
    expect(runtime.isRunning).toBe(false)
  }, 60_000)

  it('unloads to a clean idle state', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({ spawnImpl: fakeSpawn(calls) })
    await runtime.loadModel('qwen35_4b_abliterated')
    await runtime.unloadModel()
    expect(runtime.status()).toMatchObject({
      state: 'idle',
      statusText: 'No model loaded.',
      loadedModelId: null,
      serverBaseUrl: null
    })
    await waitFor(() => calls[0]?.child.exitCode !== null || calls[0]?.child.signalCode !== null)
    // Unloading twice is a no-op, not a second kill.
    await runtime.unloadModel()
    expect(runtime.status().state).toBe('idle')
  }, 60_000)

  it('short-circuits a reload of the model already running', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({ spawnImpl: fakeSpawn(calls) })
    await runtime.loadModel('qwen35_4b_abliterated')
    await runtime.loadModel('qwen35_4b_abliterated')
    expect(calls).toHaveLength(1)
    expect(statuses.some((s) => s.statusText === 'Model already loaded and ready.')).toBe(true)
  }, 60_000)

  it('rejects an id the catalogue in use does not list before touching the disk', async () => {
    const runtime = makeRuntime()
    // the app's sentence, which names no id.
    await expect(runtime.loadModel('gemma9_ultra')).rejects.toThrow(LOCAL_ENHANCER_UNLISTED_MODEL)
    expect(fixture.requests).toHaveLength(0)
  })

  it('kills the whole process tree on dispose', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const killed: number[] = []
    const runtime = makeRuntime({
      spawnImpl: fakeSpawn(calls),
      killTreeImpl: (child) => {
        if (child.pid !== undefined) killed.push(child.pid)
        child.kill('SIGKILL')
      }
    })
    await runtime.loadModel('qwen35_4b_abliterated')
    const child = calls[0]?.child
    expect(child?.pid).toBeDefined()

    await runtime.dispose()
    expect(killed).toEqual([child?.pid])
    expect(child?.exitCode !== null || child?.signalCode !== null).toBe(true)
    expect(runtime.status().serverBaseUrl).toBeNull()
  }, 60_000)

  it('asks taskkill for the tree, not just the parent', () => {
    expect(killTreeArgs(4242)).toEqual(['/pid', '4242', '/T', '/F'])
    // A child with no pid degrades to a plain kill rather than throwing.
    let plainKills = 0
    const pidless = {
      pid: undefined,
      kill: (): boolean => {
        plainKills += 1
        return true
      }
    }
    defaultKillTree(pidless as unknown as ChildProcess)
    expect(plainKills).toBe(1)
  })
})

// ══════════════════════════════════════════════════════════
// Concurrency and cancellation
// ══════════════════════════════════════════════════════════

describe('concurrency and cancellation', () => {
  it('rejects a second concurrent start rather than spawning two servers', async () => {
    seedInstalledRuntime()
    const runtime = makeRuntime({ fetchImpl: hangingFetch })
    const first = runtime.loadModel('llama_joycaption_beta_one')

    await expect(runtime.loadModel('gemma4_e4b')).rejects.toThrow(/already preparing/)

    runtime.cancel()
    await expect(first).rejects.toThrow()
    expect(runtime.status().state).toBe('idle')
  })

  it('cancels mid-download and settles on idle', async () => {
    seedInstalledRuntime()
    const runtime = makeRuntime({ fetchImpl: hangingFetch })
    const load = runtime.loadModel('llama_joycaption_beta_one')
    await waitFor(() => statuses.some((s) => s.statusText.includes('Downloading')))

    runtime.cancel()
    await expect(load).rejects.toThrow()
    expect(runtime.status()).toMatchObject({
      state: 'idle',
      statusText: 'Cancelled.',
      loadedModelId: null,
      serverBaseUrl: null,
      progress: null
    })

    // Idempotent: cancelling again with nothing in flight changes nothing.
    runtime.cancel()
    expect(runtime.status().state).toBe('idle')
  }, 60_000)

  it('cancels mid-start, kills the child and settles on idle', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const killed: number[] = []
    const runtime = makeRuntime({
      // Assets are on disk and the runtime is installed, so the only fetch is
      // the readiness probe — which never answers.
      fetchImpl: hangingFetch,
      spawnImpl: fakeSpawn(calls, { FAKE_LLAMA_READY_DELAY_MS: '60000' }),
      killTreeImpl: (child) => {
        if (child.pid !== undefined) killed.push(child.pid)
        child.kill('SIGKILL')
      }
    })
    const load = runtime.loadModel('qwen35_4b_abliterated')
    await waitFor(() => calls.length === 1)

    runtime.cancel()
    await expect(load).rejects.toThrow()
    expect(runtime.status()).toMatchObject({ state: 'idle', statusText: 'Cancelled.' })
    expect(killed).toEqual([calls[0]?.child.pid])
    await waitFor(
      () => calls[0]?.child.exitCode !== null || calls[0]?.child.signalCode !== null
    )
  }, 60_000)

  it('releases the exclusivity latch so a cancelled runtime can start again', async () => {
    seedLocalModel('qwen35_4b_abliterated')
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({
      fetchImpl: hangingFetch,
      spawnImpl: fakeSpawn(calls, { FAKE_LLAMA_READY_DELAY_MS: '60000' })
    })

    const first = runtime.loadModel('qwen35_4b_abliterated')
    await waitFor(() => calls.length === 1)
    runtime.cancel()
    await expect(first).rejects.toThrow()

    // Not "already preparing": the second attempt gets as far as its own spawn.
    const second = runtime.loadModel('qwen35_4b_abliterated')
    await waitFor(() => calls.length === 2)
    runtime.cancel()
    await expect(second).rejects.toThrow()
    expect(runtime.status().state).toBe('idle')
  }, 60_000)
})

// ══════════════════════════════════════════════════════════
// Starting for a request, and freeing after the last one
// ══════════════════════════════════════════════════════════

/**
 * `ensureServerReady` and the auto-unload in
 * `_generateWan2GP`'s `finally`. With "Auto-unload model after
 * enhance" on, the model is freed after every request, so the next one has to be able to
 * bring it back.
 */
describe('starting the server for a request', () => {
  const MODEL = 'qwen35_4b_abliterated'

  function installed(
    extraEnv: Record<string, string> = {},
    overrides: Partial<LocalEnhancerRuntimeOptions> = {}
  ): { runtime: LocalEnhancerRuntime; calls: SpawnCall[] } {
    seedLocalModel(MODEL)
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({ spawnImpl: fakeSpawn(calls, extraEnv), ...overrides })
    return { runtime, calls }
  }

  const gone = (call: SpawnCall | undefined): boolean =>
    call !== undefined && (call.child.exitCode !== null || call.child.signalCode !== null)

  it('starts the configured model when nothing is running, and answers its URL', async () => {
    const { runtime, calls } = installed()
    expect(runtime.isRunning).toBe(false)

    const server = await runtime.ensureServerReady(MODEL)

    expect(server?.baseUrl).toMatch(/^http:\/\/127\.0\.0\.1:\d+$/)
    expect(server?.baseUrl).toBe(runtime.serverBaseUrl)
    expect(server).toBe(runtime.server)
    expect(calls).toHaveLength(1)
    expect(runtime.status()).toMatchObject({ state: 'running', loadedModelId: MODEL })
  })

  it('answers the running server at once, without starting another', async () => {
    const { runtime, calls } = installed()
    await runtime.loadModel(MODEL)
    const server = runtime.server

    // Whatever model was asked for: a server that is up is used, as in the Dart.
    expect(server).not.toBeNull()
    expect(await runtime.ensureServerReady(MODEL)).toBe(server)
    expect(await runtime.ensureServerReady('gemma4_e4b')).toBe(server)
    expect(calls).toHaveLength(1)
  })

  it('answers null for an empty or unknown model id and starts nothing', async () => {
    const { runtime, calls } = installed()
    expect(await runtime.ensureServerReady('')).toBeNull()
    expect(await runtime.ensureServerReady('gemma9_ultra')).toBeNull()
    expect(calls).toEqual([])
    expect(runtime.status().state).toBe('idle')
  })

  it('answers null when the load fails, leaving the error in the status', async () => {
    // The server process dies before it ever answers the readiness probe.
    const { runtime } = installed({ FAKE_LLAMA_EXIT_AFTER_MS: '50', FAKE_LLAMA_EXIT_CODE: '7' })
    expect(await runtime.ensureServerReady(MODEL)).toBeNull()
    expect(runtime.status().state).toBe('error')
    expect(runtime.isRunning).toBe(false)
  })

  it('gives several requests asking at once the one server', async () => {
    const { runtime, calls } = installed()
    const servers = await Promise.all([
      runtime.ensureServerReady(MODEL),
      runtime.ensureServerReady(MODEL),
      runtime.ensureServerReady(MODEL)
    ])
    // A second `loadModel` would have been refused as "already preparing".
    expect(new Set(servers).size).toBe(1)
    expect(servers[0]).toBe(runtime.server)
    expect(calls).toHaveLength(1)
  })

  it('joins a load the dialog started instead of being refused', async () => {
    const { runtime, calls } = installed()
    const load = runtime.loadModel(MODEL)
    const server = await runtime.ensureServerReady(MODEL)
    await load
    expect(server).toBe(runtime.server)
    expect(calls).toHaveLength(1)
  })

  it('waits for the old process to be gone before starting again after an unload', async () => {
    seedLocalModel(MODEL)
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    let firstGoneAtSecondSpawn: boolean | null = null
    const spawnFake = fakeSpawn(calls)
    const runtime = makeRuntime({
      spawnImpl: (file, args, cwd) => {
        if (calls.length === 1) firstGoneAtSecondSpawn = gone(calls[0])
        return spawnFake(file, args, cwd)
      }
    })
    await runtime.loadModel(MODEL)

    // Not awaited: the next request arrives while the unload is still stopping it.
    const unload = runtime.unloadModel()
    const server = await runtime.ensureServerReady(MODEL)
    await unload

    expect(calls).toHaveLength(2)
    expect(firstGoneAtSecondSpawn).toBe(true)
    expect(server).toBe(runtime.server)
    expect(runtime.isRunning).toBe(true)
  })

  // A request never fetches anything. The Dart's `loadModel` would.
  it('does not download: missing weights answer null with no request made', async () => {
    seedInstalledRuntime()
    seedRemoteModel(MODEL)
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({ spawnImpl: fakeSpawn(calls) })

    expect(await runtime.ensureServerReady(MODEL)).toBeNull()
    expect(fixture.requests).toEqual([])
    expect(calls).toEqual([])
    expect(runtime.status().state).toBe('idle')
    expect(runtime.isModelDownloaded(MODEL)).toBe(false)
  })

  it('does not install: a missing llama.cpp answers null with no request made', async () => {
    seedLocalModel(MODEL)
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({ spawnImpl: fakeSpawn(calls) })

    expect(await runtime.ensureServerReady(MODEL)).toBeNull()
    expect(fixture.requests).toEqual([])
    expect(calls).toEqual([])
    expect(runtime.isLlamaCppInstalled()).toBe(false)
  })
})

describe('freeing the model after the last request', () => {
  const MODEL = 'qwen35_4b_abliterated'

  async function loaded(): Promise<{ runtime: LocalEnhancerRuntime; calls: SpawnCall[] }> {
    seedLocalModel(MODEL)
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({ spawnImpl: fakeSpawn(calls) })
    await runtime.loadModel(MODEL)
    return { runtime, calls }
  }

  it('unloads when the last request ends, and not while another is still running', async () => {
    const { runtime } = await loaded()
    const endFirst = runtime.beginRequest()
    const endSecond = runtime.beginRequest()

    await endFirst({ cancelled: false, autoUnload: true })
    expect(runtime.isRunning).toBe(true)

    await endSecond({ cancelled: false, autoUnload: true })
    expect(runtime.isRunning).toBe(false)
    expect(runtime.status()).toMatchObject({ state: 'idle', statusText: 'No model loaded.' })
  })

  it.each([
    ['answered', false],
    ['stopped or failed', true]
  ])('unloads after a request that was %s', async (_label, cancelled) => {
    const { runtime } = await loaded()
    await runtime.beginRequest()({ cancelled, autoUnload: true })
    expect(runtime.isRunning).toBe(false)
  })

  it('keeps the model when the setting is off', async () => {
    const { runtime } = await loaded()
    await runtime.beginRequest()({ cancelled: false, autoUnload: false })
    await runtime.beginRequest()({ cancelled: true, autoUnload: false })
    expect(runtime.isRunning).toBe(true)
  })

  it('counts each request once, however often it is ended', async () => {
    const { runtime } = await loaded()
    const endFirst = runtime.beginRequest()
    const endSecond = runtime.beginRequest()

    await endFirst({ cancelled: false, autoUnload: true })
    await endFirst({ cancelled: false, autoUnload: true })
    await endFirst({ cancelled: false, autoUnload: true })
    // The second request is still open, so the repeats must not have freed the model.
    expect(runtime.isRunning).toBe(true)

    await endSecond({ cancelled: false, autoUnload: true })
    expect(runtime.isRunning).toBe(false)
  })

  it('brings the model back for the next request after an auto-unload', async () => {
    const { runtime, calls } = await loaded()
    // Request one: answered, then freed.
    await runtime.beginRequest()({ cancelled: false, autoUnload: true })
    expect(runtime.isRunning).toBe(false)

    // Request two: what used to fail with "Local Enhancer is not running".
    const end = runtime.beginRequest()
    const server = await runtime.ensureServerReady(MODEL)
    expect(server).toBe(runtime.server)
    expect(runtime.isRunning).toBe(true)
    expect(calls).toHaveLength(2)

    await end({ cancelled: false, autoUnload: true })
    expect(runtime.isRunning).toBe(false)
  })

  it('abandons a load the request itself started when that request is stopped', async () => {
    seedLocalModel(MODEL)
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({
      fetchImpl: hangingFetch,
      spawnImpl: fakeSpawn(calls, { FAKE_LLAMA_READY_DELAY_MS: '60000' })
    })
    const end = runtime.beginRequest()
    const starting = runtime.ensureServerReady(MODEL)
    await waitFor(() => calls.length === 1)

    await end({ cancelled: true, autoUnload: false })

    expect(await starting).toBeNull()
    expect(runtime.status()).toMatchObject({ state: 'idle', statusText: 'Cancelled.' })
    await waitFor(
      () => calls[0]?.child.exitCode !== null || calls[0]?.child.signalCode !== null
    )
  }, 60_000)

  it('leaves a load the dialog started alone when a request is stopped', async () => {
    seedLocalModel(MODEL)
    seedInstalledRuntime()
    const calls: SpawnCall[] = []
    const runtime = makeRuntime({
      fetchImpl: hangingFetch,
      spawnImpl: fakeSpawn(calls, { FAKE_LLAMA_READY_DELAY_MS: '60000' })
    })
    const load = runtime.loadModel(MODEL)
    await waitFor(() => calls.length === 1)

    await runtime.beginRequest()({ cancelled: true, autoUnload: true })
    // Still preparing: the user's own load was neither cancelled nor unloaded.
    expect(runtime.status().state).toBe('preparing')

    runtime.cancel()
    await expect(load).rejects.toThrow()
  }, 60_000)
})

// ══════════════════════════════════════════════════════════
// FFmpeg helpers restored for this feature
// ══════════════════════════════════════════════════════════

function recordingExec(
  handler: (call: { file: string; args: string[] }, index: number) => ProcessResult
): { execFileImpl: ExecFile; calls: { file: string; args: string[] }[] } {
  const calls: { file: string; args: string[] }[] = []
  const execFileImpl: ExecFile = async (file, args) => {
    calls.push({ file, args })
    return handler({ file, args }, calls.length - 1)
  }
  return { execFileImpl, calls }
}

describe('FfmpegService.extractFramesEvenly', () => {
  it('samples at the requested fps and returns the frames in order', async () => {
    const video = join(root, 'clip.mp4')
    writeFileSync(video, 'VIDEO')
    let outDir = ''
    const { execFileImpl, calls } = recordingExec((call) => {
      if (call.args[0] === '-version') return { exitCode: 0, stdout: '', stderr: '' }
      const pattern = call.args[call.args.length - 1] ?? ''
      outDir = pattern.slice(0, pattern.lastIndexOf('frame_'))
      writeFileSync(join(outDir, 'frame_0002.jpg'), 'b')
      writeFileSync(join(outDir, 'frame_0001.jpg'), 'a')
      writeFileSync(join(outDir, 'notes.txt'), 'ignored')
      return { exitCode: 0, stdout: '', stderr: '' }
    })
    const service = new FfmpegService({
      supportDir: join(root, 'support'),
      workDir,
      execFileImpl,
      now: () => 99
    })

    const frames = await service.extractFramesEvenly(video, { maxFrames: 4, fps: 0.5 })
    expect(calls[1]?.args).toEqual([
      '-y',
      '-i',
      video,
      '-vf',
      'fps=0.5',
      '-frames:v',
      '4',
      '-q:v',
      '3',
      join(workDir, 'llama_video_frames_99', 'frame_%04d.jpg')
    ])
    expect(frames).toEqual([
      join(workDir, 'llama_video_frames_99', 'frame_0001.jpg'),
      join(workDir, 'llama_video_frames_99', 'frame_0002.jpg')
    ])
  })

  it('scales the frames down to a longest edge only when asked (audit I4b)', async () => {
    const video = join(root, 'clip.mp4')
    writeFileSync(video, 'VIDEO')
    const { execFileImpl, calls } = recordingExec(() => ({ exitCode: 0, stdout: '', stderr: '' }))
    const service = new FfmpegService({ supportDir: join(root, 'support'), workDir, execFileImpl, now: () => 7 })
    const outDir = join(root, 'frames-scaled')
    await service.extractFramesEvenly(video, { maxFrames: 4, fps: 0.5, outDir, maxEdge: 1280 })
    // FFmpeg's own filtergraph quoting keeps `min(…,…)`'s comma from splitting the chain; no shell is involved.
    expect(calls[1]?.args).toEqual([
      '-y',
      '-i',
      video,
      '-vf',
      "fps=0.5,scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease",
      '-frames:v',
      '4',
      '-q:v',
      '3',
      join(outDir, 'frame_%04d.jpg')
    ])
  })

  it('defaults to eight frames at 1 fps and surfaces a failure', async () => {
    const video = join(root, 'clip.mp4')
    writeFileSync(video, 'VIDEO')
    const { execFileImpl, calls } = recordingExec((call) =>
      call.args[0] === '-version'
        ? { exitCode: 0, stdout: '', stderr: '' }
        : { exitCode: 1, stdout: '', stderr: 'no such filter' }
    )
    const service = new FfmpegService({ supportDir: join(root, 'support'), workDir, execFileImpl })
    await expect(service.extractFramesEvenly(video)).rejects.toThrow(
      'Failed to extract video frames: no such filter'
    )
    expect(calls[1]?.args).toContain('fps=1')
    expect(calls[1]?.args[6]).toBe('8')
  })

  it('refuses a video that does not exist', async () => {
    const { execFileImpl } = recordingExec(() => ({ exitCode: 0, stdout: '', stderr: '' }))
    const service = new FfmpegService({ supportDir: join(root, 'support'), workDir, execFileImpl })
    await expect(service.extractFramesEvenly(join(root, 'gone.mp4'))).rejects.toThrow(
      /Video file not found/
    )
  })

})

// ══════════════════════════════════════════════════════════
// Config compatibility
// ══════════════════════════════════════════════════════════

function makePaths(dir: string): AppPaths {
  return {
    root: dir,
    dataDir: dir,
    tempImagesDir: join(dir, 'temp_images'),
    tempVideosDir: join(dir, 'temp_videos'),
    mediaToolsDir: join(dir, 'media_tools'),
    appSupportDir: join(dir, 'support'),
    databaseFile: join(dir, 'conversations.db'),
    configFile: join(dir, 'config.json'),
    systemPromptsFile: join(dir, 'system_prompts.json'),
    systemPromptUsageFile: join(dir, 'system_prompt_usage.json'),
    promptFavoritesFile: join(dir, 'prompt_favorites.json')
  }
}

describe('a config.json written before these fields existed', () => {
  const LEGACY = {
    api_provider: 'Ollama',
    theme_mode: 'dark',
    theme_name: 'stitch',
    providers: {
      Ollama: {
        api_base_url: 'http://localhost:11434',
        api_key: 'ollama-secret',
        selected_models: ['llama3'],
        keep_alive: -1
      },
      local_enhancer: {
        api_base_url: 'http://127.0.0.1:7860',
        selected_models: [],
        local_enhancer_seed: -1
      }
    }
  }

  it('loads without loss', () => {
    const dir = join(root, 'cfg')
    mkdirSync(dir, { recursive: true })
    const paths = makePaths(dir)
    writeFileSync(paths.configFile, JSON.stringify(LEGACY, null, 2), 'utf8')

    const store = new ConfigStore(paths)
    const wan = store.providerConfig(LOCAL_ENHANCER_PROVIDER_ID)
    expect(wan.api_base_url).toBe('http://127.0.0.1:7860')
    expect(wan.local_enhancer_seed).toBe(-1)

    const ollama = store.providerConfig('Ollama')
    expect(ollama.api_key).toBe('ollama-secret')
    expect(ollama.selected_models).toEqual(['llama3'])
    expect(ollama.keep_alive).toBe(-1)
    expect(store.get().api_provider).toBe('Ollama')
    expect(store.get().theme_mode).toBe('dark')
  })

  it('leaves every new key absent, so each resolves to its documented default', () => {
    const raw: unknown = structuredClone(LEGACY)
    const parsed = configSchema.parse(raw)
    const wan = parsed.providers[LOCAL_ENHANCER_PROVIDER_ID]
    expect(wan?.llama_cpp_build).toBeUndefined()
    expect(wan?.local_enhancer_storage_mode).toBeUndefined()
    expect(wan?.local_enhancer_custom_path).toBeUndefined()
    expect(wan?.local_enhancer_auto_unload).toBeUndefined()
    expect(wan?.local_enhancer_video_fps).toBeUndefined()
    expect(wan?.local_enhancer_thinking).toBeUndefined()

    // The documented fallbacks.
    expect(effectiveLlamaCppBuild(wan?.llama_cpp_build)).toBe(DEFAULT_LLAMA_CPP_BUILD)
    expect(wan?.local_enhancer_storage_mode ?? DEFAULT_LOCAL_ENHANCER_STORAGE_MODE).toBe('appdata')
    expect(wan?.local_enhancer_custom_path ?? '').toBe('')
    expect(wan?.local_enhancer_auto_unload ?? false).toBe(false)
    expect(wan?.local_enhancer_video_fps ?? 1.0).toBe(1.0)
    expect(wan?.local_enhancer_thinking ?? false).toBe(false)

    // A runtime built from that config lands on the pinned build and the
    // default storage root, exactly as a fresh install would.
    const runtime = new LocalEnhancerRuntime({
      env: { LOCALAPPDATA: 'C:\\local' },
      llamaBuild: wan?.llama_cpp_build ?? DEFAULT_LLAMA_CPP_BUILD,
      storageRoot: resolveLocalEnhancerStorageRoot(
        wan?.local_enhancer_storage_mode ?? DEFAULT_LOCAL_ENHANCER_STORAGE_MODE,
        wan?.local_enhancer_custom_path ?? '',
        'C:\\program'
      )
    })
    expect(runtime.llamaBuild).toBe(DEFAULT_LLAMA_CPP_BUILD)
    expect(runtime.storageRoot).toBe(join('C:\\local', 'ai_prompt_writer', 'local_enhancer'))
  })
})

