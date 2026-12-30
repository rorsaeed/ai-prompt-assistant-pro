import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  APP_DEFAULT_LLAMA_CPP_RELEASES,
  DEFAULT_LLAMA_CPP_BUILD,
  LLAMA_CPP_BACKENDS,
  LLAMA_CPP_PINNED_ARCHIVES,
  LOCAL_ENHANCER_ASSET_CATALOG,
  LOCAL_ENHANCER_MODEL_IDS,
  LOCAL_ENHANCER_RUNTIME_SPECS,
  knownLlamaCppArchives,
  llamaCppBuildOlderThan,
  llamaCppMarkerText,
  parseLlamaCppMarker,
  pickLlamaCppArchives,
  storedLlamaCppBackend,
  type LlamaCppBackend,
  type LlamaCppReleaseAsset
} from '@shared/local-enhancer'
import {
  LLAMA_BUILD_MARKER,
  LLAMA_STAGING_SUFFIX,
  LOCAL_ENHANCER_LAUNCH_SENTENCES,
  LocalEnhancerRuntime,
  type LocalEnhancerRuntimeOptions
} from '../../src/main/local-enhancer'
import { LLAMA_FAKE_RELEASES_PATH, type LocalEnhancerIsolation } from '../../src/main/local-enhancer-isolation'
import { startFakeLlama, type FakeLlama } from '../fixtures/local-enhancer/fake-llama'
import { bookOf, bundledLocalEnhancerCatalog } from './local-enhancer-test-catalog'

/**
 * the launch and the builds. llama-server runs without a GPU layer count (its `--fit` places the
 * layers), with the entry's context; llama.cpp is installed for a backend (CUDA, Vulkan or CPU), every archive held to
 * the digest its release lists; the marker names the backend, and one written before reads as CUDA; b13677, the build
 * tested, is the default; and an entry's oldest build is held to before a load. Every runtime here runs against
 * the fake llama-server (`startFakeLlama`) under a fake origin: no process starts and nothing leaves this computer.
 */

interface RecordedRelease {
  readonly tag: string
  readonly assets: readonly { readonly name: string; readonly size: number; readonly digest: string }[]
}

const RECORDING = JSON.parse(
  readFileSync(join(process.cwd(), 'tests', 'fixtures', 'local-enhancer', 'release-list.json'), 'utf8')
) as { readonly newest: RecordedRelease; readonly installed: RecordedRelease }

const BOOK = bookOf(bundledLocalEnhancerCatalog())

// ── The pure rules ─────────────────────────────────────────

describe('the default builds (append-only)', () => {
  it('keeps its first two entries and appends b13677, the build tested, as the default', () => {
    expect(APP_DEFAULT_LLAMA_CPP_RELEASES.slice(0, 2)).toEqual([
      { build: 'b8683', cuda: '13.1' },
      { build: 'b12921', cuda: '13.5' }
    ])
    expect(APP_DEFAULT_LLAMA_CPP_RELEASES.at(-1)).toEqual({ build: 'b13677', cuda: '13.5' })
    expect(DEFAULT_LLAMA_CPP_BUILD).toBe('b13677')
  })

  it('every entry of the catalogue runs on the default build', () => {
    for (const model of BOOK.models) expect(llamaCppBuildOlderThan(DEFAULT_LLAMA_CPP_BUILD, model.minBuild)).toBe(false)
  })

  it('pins b12921’s and b13677’s archives exactly as their releases list them (sizes and sha256)', () => {
    for (const release of [RECORDING.newest, RECORDING.installed]) {
      const pinned = LLAMA_CPP_PINNED_ARCHIVES[release.tag]
      expect(pinned).toBeDefined()
      for (const backend of LLAMA_CPP_BACKENDS) {
        expect(pinned?.[backend]).toEqual(pickLlamaCppArchives(release.tag, backend, release.assets))
      }
    }
  })
})

describe('the archives a backend needs', () => {
  const assets = RECORDING.newest.assets

  it('CUDA: the newest CUDA version with both its archives, each with its size and digest', () => {
    expect(pickLlamaCppArchives('b13677', 'cuda', assets)).toEqual([
      {
        name: 'llama-b13677-bin-win-cuda-13.5-x64.zip',
        size: 241_025_686,
        sha256: 'd058c05af51fd06ec9470d4c29f5067f0b2170093ca62d0ad71981e7e7b2b85e'
      },
      {
        name: 'cudart-llama-bin-win-cuda-13.5-x64.zip',
        size: 426_314_199,
        sha256: 'c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba'
      }
    ])
  })

  it('Vulkan and CPU: one archive each, and no CUDA runtime', () => {
    expect(pickLlamaCppArchives('b13677', 'vulkan', assets)?.map((archive) => archive.name)).toEqual([
      'llama-b13677-bin-win-vulkan-x64.zip'
    ])
    expect(pickLlamaCppArchives('b13677', 'cpu', assets)?.map((archive) => archive.name)).toEqual([
      'llama-b13677-bin-win-cpu-x64.zip'
    ])
  })

  it('matches names exactly: none for another tag, a missing archive, or a name that only looks like one', () => {
    expect(pickLlamaCppArchives('b13676', 'vulkan', assets)).toBeNull()
    const noVulkan = assets.filter((asset) => !asset.name.includes('vulkan'))
    expect(pickLlamaCppArchives('b13677', 'vulkan', noVulkan)).toBeNull()
    const lookalike: LlamaCppReleaseAsset[] = [{ name: 'llama-b13677-bin-win-cpu-x64.zip.sig', size: 10 }]
    expect(pickLlamaCppArchives('b13677', 'cpu', lookalike)).toBeNull()
    expect(pickLlamaCppArchives('v1.1.0', 'cpu', assets)).toBeNull()
  })

  it('an asset whose list gives no digest has no sha256 (installed as before, held to its length)', () => {
    expect(pickLlamaCppArchives('b9100', 'cpu', [{ name: 'llama-b9100-bin-win-cpu-x64.zip' }])).toEqual([
      { name: 'llama-b9100-bin-win-cpu-x64.zip', size: null, sha256: null }
    ])
  })

  it('knows the default builds without a release read; b8683 by its CUDA names alone; nothing else', () => {
    expect(knownLlamaCppArchives('b13677', 'vulkan')).toBe(LLAMA_CPP_PINNED_ARCHIVES['b13677']?.vulkan)
    expect(knownLlamaCppArchives('b8683', 'cuda')).toEqual([
      { name: 'llama-b8683-bin-win-cuda-13.1-x64.zip', size: null, sha256: null },
      { name: 'cudart-llama-bin-win-cuda-13.1-x64.zip', size: null, sha256: null }
    ])
    expect(knownLlamaCppArchives('b8683', 'vulkan')).toBeNull()
    expect(knownLlamaCppArchives('b9100', 'cuda')).toBeNull()
  })
})

describe('the marker and the stored backend', () => {
  it('names the build and the backend, and reads one written before the pin as CUDA', () => {
    expect(llamaCppMarkerText('b13677', 'vulkan')).toBe('b13677 vulkan\n')
    for (const backend of LLAMA_CPP_BACKENDS) {
      expect(parseLlamaCppMarker(llamaCppMarkerText('b13677', backend))).toEqual({ build: 'b13677', backend })
    }
    expect(parseLlamaCppMarker('b12921\n')).toEqual({ build: 'b12921', backend: 'cuda' })
    expect(parseLlamaCppMarker('b12921 rocm\n')).toBeNull()
    expect(parseLlamaCppMarker('b12921 cuda extra')).toBeNull()
    expect(parseLlamaCppMarker('   ')).toBeNull()
  })

  it('a stored backend is one of the three, anything else is null (detected)', () => {
    expect(storedLlamaCppBackend('cpu')).toBe('cpu')
    expect(storedLlamaCppBackend('gguf')).toBeNull()
    expect(storedLlamaCppBackend(null)).toBeNull()
    expect(storedLlamaCppBackend(undefined)).toBeNull()
  })

  it('compares build numbers, never a tag that is not a build tag', () => {
    expect(llamaCppBuildOlderThan('b12921', 'b13677')).toBe(true)
    expect(llamaCppBuildOlderThan('b13677', 'b13677')).toBe(false)
    expect(llamaCppBuildOlderThan('b99999', 'b13677')).toBe(false)
    expect(llamaCppBuildOlderThan('custom', 'b13677')).toBe(false)
  })
})

// ── The runtime against the fake ───────────────────────────

let root: string
let dataRoot: string
let fake: FakeLlama
const runtimes: LocalEnhancerRuntime[] = []

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), 'apa-le-builds-'))
  dataRoot = join(root, 'data-root')
  mkdirSync(dataRoot, { recursive: true })
  fake = await startFakeLlama({ model: 'qwen35-4b' })
})

afterEach(async () => {
  for (const runtime of runtimes.splice(0)) await runtime.dispose()
  await fake.close()
  rmSync(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

function makeRuntime(overrides: Partial<LocalEnhancerRuntimeOptions> = {}): LocalEnhancerRuntime {
  const isolation: LocalEnhancerIsolation = { mode: 'fake', origin: fake.url, dataRoot }
  const runtime = new LocalEnhancerRuntime({
    isolation,
    env: {},
    workDir: join(dataRoot, 'media_tools'),
    readyTimeoutMs: 10_000,
    readyPollIntervalMs: 25,
    downloadAttempts: 1,
    models: () => BOOK,
    driveSpaceImpl: () => Promise.resolve(null),
    spawnImpl: (file) => {
      throw new Error(`a test hook started a process: ${file}`)
    },
    ...overrides
  })
  runtimes.push(runtime)
  return runtime
}

/** One of the seven's files, as an install leaves them. */
function seedModel(storage: string, modelId: string): void {
  for (const spec of LOCAL_ENHANCER_ASSET_CATALOG[modelId as keyof typeof LOCAL_ENHANCER_ASSET_CATALOG] ?? []) {
    mkdirSync(join(storage, 'models', spec.targetFolder), { recursive: true })
    for (const file of spec.files) writeFileSync(join(storage, 'models', spec.targetFolder, file), `weights of ${file}`)
  }
}

/** An installed runtime whose marker holds `marker` exactly. */
function seedRuntime(storage: string, marker: string): string {
  const llama = join(storage, 'runtime', 'llama_cpp')
  mkdirSync(llama, { recursive: true })
  writeFileSync(join(llama, LLAMA_BUILD_MARKER), marker)
  const exe = join(llama, 'llama-server.exe')
  writeFileSync(exe, 'a stub, not a program')
  return exe
}

function marker(runtime: LocalEnhancerRuntime): string {
  return readFileSync(join(runtime.llamaRoot, LLAMA_BUILD_MARKER), 'utf8')
}

describe('the launch (drop the GPU layer count, so --fit places the layers)', () => {
  it.each(LOCAL_ENHANCER_MODEL_IDS)('%s: today’s argv without -ngl, its own context', async (modelId) => {
    const runtime = makeRuntime()
    seedModel(runtime.storageRoot, modelId)
    seedRuntime(runtime.storageRoot, `${DEFAULT_LLAMA_CPP_BUILD}\n`)
    await runtime.loadModel(modelId)

    const spec = LOCAL_ENHANCER_RUNTIME_SPECS[modelId]
    const folder = join(runtime.modelsRoot, spec.assetsFolder)
    const expected = ['-m', join(folder, spec.modelFile)]
    if (spec.mmprojFile !== null) expected.push('--mmproj', join(folder, spec.mmprojFile))
    expected.push('--host', '127.0.0.1', '--port', new URL(fake.url).port, '-c', String(spec.contextLength))
    // the launch's own key, by its file's name in the launch folder; never the key.
    expected.push('--api-key-file', 'key.txt')
    if (spec.chatTemplateFile !== null) expected.push('--jinja', '--chat-template-file', join(folder, spec.chatTemplateFile))
    const launch = fake.launches.at(-1)
    expect(launch?.args).toEqual(expected)
    expect(launch?.args).not.toContain('-ngl')
    expect(launch?.build).toBe(DEFAULT_LLAMA_CPP_BUILD)
    expect(launch?.backend).toBe('cuda')
  })

  it('a launch that exits while starting ends in the app’s sentence naming the model, never a hung load', async () => {
    fake.set({ fail: { launch: 'exit' } })
    const runtime = makeRuntime()
    seedModel(runtime.storageRoot, 'gemma4_26b_a4b')
    seedRuntime(runtime.storageRoot, `${DEFAULT_LLAMA_CPP_BUILD}\n`)
    await expect(runtime.loadModel('gemma4_26b_a4b')).rejects.toThrow(
      LOCAL_ENHANCER_LAUNCH_SENTENCES.exitedWhileStarting('Gemma 4 26B A4B', 1)
    )
    expect(runtime.status().state).toBe('error')
    expect(runtime.status().statusText).toContain('choose a smaller model')
    expect(runtime.serverBaseUrl).toBeNull()
  })
})

describe('an entry’s oldest build', () => {
  it('refuses a pinned build older than the entry needs, naming both, before anything is fetched or started', async () => {
    const entry = BOOK.models.find((model) => model.minBuild === 'b13677')
    expect(entry).toBeDefined()
    const runtime = makeRuntime({ llamaBuild: 'b12921' })
    await expect(runtime.loadModel(entry?.id ?? '')).rejects.toThrow(
      LOCAL_ENHANCER_LAUNCH_SENTENCES.needsNewerBuild(entry?.label ?? '', 'b13677', 'b12921')
    )
    expect(fake.requests).toEqual([])
    expect(fake.launches).toEqual([])
  })

  it('loads one of the seven on that older build, which they run on', async () => {
    const runtime = makeRuntime({ llamaBuild: 'b12921' })
    seedModel(runtime.storageRoot, 'qwen35_4b_abliterated')
    seedRuntime(runtime.storageRoot, 'b12921\n')
    await runtime.loadModel('qwen35_4b_abliterated')
    expect(fake.launches.at(-1)?.build).toBe('b12921')
  })
})

describe('the backends', () => {
  it('detects the backend once, and a stored choice wins over it', () => {
    let asked = 0
    const runtime = makeRuntime({
      detectBackendImpl: () => {
        asked += 1
        return 'vulkan'
      }
    })
    expect(runtime.detectedBackend).toBe('vulkan')
    expect(runtime.llamaBackend).toBe('vulkan')
    runtime.setLlamaCppBackend('cpu')
    expect(runtime.llamaBackend).toBe('cpu')
    expect(runtime.detectedBackend).toBe('vulkan')
    runtime.setLlamaCppBackend(null)
    expect(runtime.llamaBackend).toBe('vulkan')
    expect(asked).toBe(1)
    expect(makeRuntime({ llamaBackend: 'cpu' }).llamaBackend).toBe('cpu')
  })

  it('under a test’s isolation the detected backend is CUDA, whatever this computer has', () => {
    expect(makeRuntime().detectedBackend).toBe('cuda')
  })

  it.each<[LlamaCppBackend, readonly string[]]>([
    ['cuda', ['llama-b13677-bin-win-cuda-13.5-x64.zip', 'cudart-llama-bin-win-cuda-13.5-x64.zip']],
    ['vulkan', ['llama-b13677-bin-win-vulkan-x64.zip']],
    ['cpu', ['llama-b13677-bin-win-cpu-x64.zip']]
  ])('installs the %s build from its release’s archives, held to their digests', async (backend, names) => {
    const runtime = makeRuntime({ llamaBackend: backend })
    await runtime.ensureLlamaCppRuntime()
    expect(fake.requests.map((request) => request.path)).toEqual([
      `/repos/ggml-org/llama.cpp/releases/tags/${DEFAULT_LLAMA_CPP_BUILD}`,
      ...names.map((name) => `${LLAMA_FAKE_RELEASES_PATH}/${DEFAULT_LLAMA_CPP_BUILD}/${name}`)
    ])
    expect(marker(runtime)).toBe(`${DEFAULT_LLAMA_CPP_BUILD} ${backend}\n`)
    expect(runtime.isLlamaCppInstalled()).toBe(true)
    expect(existsSync(join(runtime.llamaRoot, 'llama-server.exe'))).toBe(true)
    expect(existsSync(join(runtime.llamaRoot, 'cudart64_13.dll'))).toBe(backend === 'cuda')
  })

  it('reads a marker written before the pin as the CUDA build: no install for anyone who changes nothing', async () => {
    const runtime = makeRuntime()
    seedRuntime(runtime.storageRoot, `${DEFAULT_LLAMA_CPP_BUILD}\n`)
    expect(runtime.isLlamaCppInstalled()).toBe(true)
    await runtime.ensureLlamaCppRuntime()
    expect(fake.requests).toEqual([])
    expect(marker(runtime)).toBe(`${DEFAULT_LLAMA_CPP_BUILD}\n`)
  })

  it.each<LlamaCppBackend>(['vulkan', 'cpu'])(
    'a pinned build’s marker written before the pin still reads installed where %s is detected and nothing is stored',
    async (detected) => {
      const runtime = makeRuntime({ llamaBuild: 'b12921', detectBackendImpl: () => detected })
      seedRuntime(runtime.storageRoot, 'b12921\n')
      expect(runtime.isLlamaCppInstalled()).toBe(true)
      await runtime.ensureLlamaCppRuntime()
      expect(fake.requests).toEqual([])
      expect(marker(runtime)).toBe('b12921\n')
      // A backend the user chose is compared: that one installs again.
      runtime.setLlamaCppBackend(detected)
      expect(runtime.isLlamaCppInstalled()).toBe(false)
    }
  )

  it('a backend change installs again, through the same staging and swap', async () => {
    const runtime = makeRuntime()
    seedRuntime(runtime.storageRoot, `${DEFAULT_LLAMA_CPP_BUILD}\n`)
    runtime.setLlamaCppBackend('vulkan')
    expect(runtime.isLlamaCppInstalled()).toBe(false)
    await runtime.ensureLlamaCppRuntime()
    expect(marker(runtime)).toBe(`${DEFAULT_LLAMA_CPP_BUILD} vulkan\n`)
    expect(fake.requests.at(-1)?.path).toBe(
      `${LLAMA_FAKE_RELEASES_PATH}/${DEFAULT_LLAMA_CPP_BUILD}/llama-${DEFAULT_LLAMA_CPP_BUILD}-bin-win-vulkan-x64.zip`
    )
    expect(existsSync(`${runtime.llamaRoot}${LLAMA_STAGING_SUFFIX}`)).toBe(false)
    // And back: CUDA's marker is now the new form, which reads installed again only after its own install.
    runtime.setLlamaCppBackend(null)
    expect(runtime.isLlamaCppInstalled()).toBe(false)
  })

  it('refuses an archive whose sha256 is not the one its release lists, keeping the installed build', async () => {
    const name = `llama-${DEFAULT_LLAMA_CPP_BUILD}-bin-win-cpu-x64.zip`
    const served = fake.asset(DEFAULT_LLAMA_CPP_BUILD, name)
    expect(served).not.toBeNull()
    const runtime = makeRuntime({
      llamaBackend: 'cpu',
      knownArchives: () => [{ name, size: served?.size ?? 0, sha256: '0'.repeat(64) }]
    })
    const exe = seedRuntime(runtime.storageRoot, 'b12921\n')
    await expect(runtime.ensureLlamaCppRuntime()).rejects.toThrow(
      LOCAL_ENHANCER_LAUNCH_SENTENCES.archiveWrongHash('llama.cpp server')
    )
    expect(existsSync(exe)).toBe(true)
    expect(marker(runtime)).toBe('b12921\n')
    expect(existsSync(`${runtime.llamaRoot}${LLAMA_STAGING_SUFFIX}`)).toBe(false)
  })

  it('takes a known archive held to the digest it names', async () => {
    const name = `llama-${DEFAULT_LLAMA_CPP_BUILD}-bin-win-cpu-x64.zip`
    const served = fake.asset(DEFAULT_LLAMA_CPP_BUILD, name)
    const runtime = makeRuntime({
      llamaBackend: 'cpu',
      knownArchives: () => [{ name, size: served?.size ?? 0, sha256: (served?.digest ?? '').replace('sha256:', '') }]
    })
    await runtime.ensureLlamaCppRuntime()
    // No release read: the archive was known.
    expect(fake.requests.map((request) => request.path)).toEqual([`${LLAMA_FAKE_RELEASES_PATH}/${DEFAULT_LLAMA_CPP_BUILD}/${name}`])
    expect(marker(runtime)).toBe(`${DEFAULT_LLAMA_CPP_BUILD} cpu\n`)
  })
})
