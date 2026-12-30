import { spawn, type ChildProcess } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * `src/main/ipc/config.ts` and `./handle.ts` import `electron`, which does not
 * exist under vitest. The stub captures the handler each `handle()` registers so
 * the **real** `applyConfigPatch` can be invoked, rather than a copy of it.
 */
const ipcHandlers = new Map<
  string,
  (event: unknown, raw: unknown) => Promise<unknown>
>()
vi.mock('electron', () => ({
  ipcMain: {
    handle: (
      channel: string,
      fn: (event: unknown, raw: unknown) => Promise<unknown>
    ): void => {
      ipcHandlers.set(channel, fn)
    }
  },
  BrowserWindow: {
    getAllWindows: (): unknown[] => [],
    fromWebContents: (): null => null
  },
  app: { getPath: (): string => 'C:/app/apa.exe' }
}))
import {
  BUILT_IN_PROVIDERS,
  EXCLUDED_PROVIDERS,
  configSchema,
  defaultConfig,
  providerLabel,
  type AppConfig
} from '@shared/config'
import {
  APP_DEFAULT_LLAMA_CPP_BUILDS,
  DEFAULT_LLAMA_CPP_BUILD,
  effectiveLlamaCppBuild,
  knownLlamaCppCuda,
  llamaCppArchiveNames,
  pickLlamaCppCuda,
  pinnedLlamaCppBuild,
  LOCAL_ENHANCER_FPS_OPTIONS,
  LOCAL_ENHANCER_MODELS,
  LOCAL_ENHANCER_MODEL_IDS,
  findLocalEnhancerModel,
  legacyModelNoToId,
  localEnhancerModelId,
  localEnhancerModelIdOrDefault,
  localEnhancerSettings,
  alwaysThinks,
  supportsThinkingControl
} from '@shared/local-enhancer'
import type { LocalEnhancerServer } from '../../src/main/local-enhancer-server'
import { IPC, configPatchSchema } from '@shared/ipc'
import { ApiClient } from '../../src/main/providers/api-client'
import {
  autoDetectMode,
  contentToText,
  finishReasonLabel,
  generationStatsFromLlamaCpp,
  maxVideoFrames,
  systemPromptForMode,
  systemPromptForVideoAnalysis
} from '../../src/main/providers/local-enhancer-request'
import { ConfigStore } from '../../src/main/config-store'
import { registerConfig } from '../../src/main/ipc/config'
import type { IpcContext } from '../../src/main/ipc/context'
import type { AppPaths } from '../../src/main/paths'

/**
 * The Local Enhancer as a first-class provider.
 *
 * The chat path is driven against the **real** fake `llama-server` 
 * spawned as an actual child process and reached over an actual socket. Nothing
 * here downloads a model or a llama.cpp build: the binary is the fixture and the
 * catalogue is static data.
 */

const FAKE_SERVER = fileURLToPath(new URL('../fixtures/fake-llama-server.mjs', import.meta.url))

// ── The fake llama-server, as a plain child process ──────────

interface FakeServer {
  /** Its address and its key, as `LocalEnhancerRuntime.server` gives them. */
  server: LocalEnhancerServer
  lastBody: () => Promise<Record<string, unknown>>
  close: () => void
}

async function startFakeServer(env: NodeJS.ProcessEnv = {}): Promise<FakeServer> {
  const port = 21000 + Math.floor(Math.random() * 3000)
  // The key file is read as the server starts, from its working folder, as the runtime's launch gives it.
  const folder = mkdtempSync(join(tmpdir(), 'apa-key-'))
  const apiKey = `key-${port}`
  writeFileSync(join(folder, 'key.txt'), `${apiKey}\n`)
  const child: ChildProcess = spawn(
    process.execPath,
    [FAKE_SERVER, '--host', '127.0.0.1', '--port', String(port), '-m', 'model.gguf', '--api-key-file', 'key.txt'],
    { cwd: folder, stdio: 'ignore', env: { ...process.env, ...env } }
  )
  child.once('exit', () => rmSync(folder, { recursive: true, force: true }))
  const baseUrl = `http://127.0.0.1:${port}`

  const deadline = Date.now() + 10_000
  for (;;) {
    try {
      const probe = await fetch(`${baseUrl}/v1/models`, { headers: { Authorization: `Bearer ${apiKey}` } })
      if (probe.ok) break
    } catch {
      // Not listening yet.
    }
    if (Date.now() > deadline) throw new Error('fake llama-server never came up')
    await new Promise((resolve) => setTimeout(resolve, 50))
  }

  return {
    server: { baseUrl, apiKey },
    lastBody: async () => {
      const response = await fetch(`${baseUrl}/__last`)
      return (await response.json()) as Record<string, unknown>
    },
    close: () => child.kill()
  }
}

function providerConfigFor(overrides: Record<string, unknown> = {}): AppConfig['providers'][string] {
  return { ...defaultConfig().providers['local_enhancer']!, ...overrides }
}

function userMessage(content: string, extra: Record<string, unknown> = {}) {
  return {
    id: 'u1',
    role: 'user',
    content,
    displayContent: content,
    ...extra
  }
}

// ═════════════════════════════════════════════════════════════
// The provider is on
// ═════════════════════════════════════════════════════════════

describe('the Local Enhancer provider is offered', () => {
  it('lists the Local Enhancer as the second built-in, where the Dart puts it', () => {
    expect(BUILT_IN_PROVIDERS[1]).toBe('local_enhancer')
    // appended Unsloth Studio and MiniMax, so nothing before them moved.
    expect(BUILT_IN_PROVIDERS).toHaveLength(18)
    expect(BUILT_IN_PROVIDERS[16]).toBe('Unsloth')
    expect(BUILT_IN_PROVIDERS[17]).toBe('MiniMax')
  })

  it('excludes nothing, so the picker filter has nothing left to drop', () => {
    expect(EXCLUDED_PROVIDERS).toHaveLength(0)
  })

  it('shows the provider under its Local Enhancer label while persisting the id', () => {
    expect(providerLabel('local_enhancer')).toBe('Built-in AI · Text')
    expect(defaultConfig().providers['local_enhancer']?.api_base_url).toBe('http://127.0.0.1:7860')
  })

  it('answers the model list from the catalogue with no server running', async () => {
    const client = new ApiClient({
      provider: 'local_enhancer',
      baseUrl: 'http://127.0.0.1:7860',
      providerConfig: providerConfigFor(),
      fetchImpl: () => {
        throw new Error('the catalogue must not issue an HTTP request')
      }
    })
    const models = await client.listModels()
    expect(models.map((m) => m.id)).toEqual(LOCAL_ENHANCER_MODELS.map((m) => m.id))
    expect(models.every((m) => m.defaultBackend === 'gguf')).toBe(true)
    expect(models.find((m) => m.id === 'llama_joycaption_beta_one')?.supportsVideo).toBe(false)
    expect(models.find((m) => m.id === 'gemma4_e4b')?.supportsThinking).toBe(true)
  })
})

// ═════════════════════════════════════════════════════════════
// Settings resolution
// ═════════════════════════════════════════════════════════════

describe('Local Enhancer settings resolve from config.json', () => {
  it('falls back to every documented ConfigProvider default', () => {
    const settings = localEnhancerSettings(null, LOCAL_ENHANCER_MODEL_IDS)
    expect(settings).toEqual({
      modelId: 'gemma4_e4b',
      autoUnload: false,
      mode: 'T2V',
      maxNewTokens: 1024,
      temperature: 0.6,
      topP: 0.9,
      seed: -1,
      thinking: false,
      videoFps: 1.0,
      llamaCppBuild: DEFAULT_LLAMA_CPP_BUILD,
      llamaCppBuildPinned: '',
      llamaCppBackend: null,
      storageMode: 'appdata',
      customPath: ''
    })
  })

  // the build follows the app's tested default unless the user pinned another tag.
  it("treats an empty tag or one of the app's own defaults as following the app", () => {
    expect(APP_DEFAULT_LLAMA_CPP_BUILDS.at(-1)).toBe(DEFAULT_LLAMA_CPP_BUILD)
    for (const stored of [null, undefined, '', '   ', ...APP_DEFAULT_LLAMA_CPP_BUILDS]) {
      expect(pinnedLlamaCppBuild(stored)).toBeNull()
      expect(effectiveLlamaCppBuild(stored)).toBe(DEFAULT_LLAMA_CPP_BUILD)
    }
    expect(pinnedLlamaCppBuild('  b9001 ')).toBe('b9001')
    expect(effectiveLlamaCppBuild('  b9001 ')).toBe('b9001')
    // A Flutter config or a pre- save froze the default into the file.
    const frozen = localEnhancerSettings({ llama_cpp_build: 'b8683' }, LOCAL_ENHANCER_MODEL_IDS)
    expect(frozen.llamaCppBuildPinned).toBe('')
    expect(frozen.llamaCppBuild).toBe(DEFAULT_LLAMA_CPP_BUILD)
    const pinned = localEnhancerSettings({ llama_cpp_build: 'b9001' }, LOCAL_ENHANCER_MODEL_IDS)
    expect(pinned.llamaCppBuildPinned).toBe('b9001')
    expect(pinned.llamaCppBuild).toBe('b9001')
  })

  it("names every shipped default's archives, and picks a pinned release's newest CUDA pair", () => {
    expect(knownLlamaCppCuda('b8683')).toBe('13.1')
    expect(knownLlamaCppCuda(DEFAULT_LLAMA_CPP_BUILD)).toBe('13.5')
    expect(knownLlamaCppCuda('b9999')).toBeNull()
    expect(llamaCppArchiveNames('b12921', '13.5')).toEqual({
      server: 'llama-b12921-bin-win-cuda-13.5-x64.zip',
      cudaRuntime: 'cudart-llama-bin-win-cuda-13.5-x64.zip'
    })
    const listed = [
      'llama-b9100-bin-win-cuda-12.4-x64.zip',
      'cudart-llama-bin-win-cuda-12.4-x64.zip',
      'llama-b9100-bin-win-cuda-13.10-x64.zip',
      'llama-b9100-bin-win-cuda-13.5-x64.zip',
      'cudart-llama-bin-win-cuda-13.5-x64.zip',
      'llama-b9100-bin-win-cuda-13.9-arm64.zip'
    ]
    // 13.10 has no runtime partner, arm64 is not x64: 13.5 is the newest complete pair.
    expect(pickLlamaCppCuda('b9100', listed)).toBe('13.5')
    expect(pickLlamaCppCuda('b9101', listed)).toBeNull()
    expect(pickLlamaCppCuda('v1.1.0', ['nightly-tag.txt'])).toBeNull()
  })

  it('reads the model id out of selected_models, where the picker writes it', () => {
    const seven = LOCAL_ENHANCER_MODEL_IDS
    expect(localEnhancerModelId(['qwen35_9b_abliterated'], seven)).toBe('qwen35_9b_abliterated')
    expect(localEnhancerModelId([], seven)).toBe('gemma4_e4b')
    expect(localEnhancerModelId(null, seven)).toBe('gemma4_e4b')
    // an id the caller's catalogue does not list is unknown, and reads as the default where it must.
    expect(localEnhancerModelId(['not-a-model'], seven)).toBeNull()
    expect(localEnhancerModelIdOrDefault(['not-a-model'], seven)).toBe('gemma4_e4b')
    // One the catalogue lists is kept as it is, whatever the seven are.
    expect(localEnhancerModelId(['gemma4_12b_qat'], [...seven, 'gemma4_12b_qat'])).toBe('gemma4_12b_qat')
    expect(localEnhancerModelId(['gemma4_12b_qat'], seven)).toBeNull()
  })

  it('migrates a legacy numeric id the way _legacyModelNoToId does', () => {
    expect(localEnhancerModelId(['wan2gp-1'], [])).toBe('llama_joycaption_beta_one')
    expect(localEnhancerModelId(['wan2gp-3'], [])).toBe('qwen35_4b_abliterated')
    expect(localEnhancerModelId(['wan2gp-6'], [])).toBe('gemma4_26b_a4b')
    expect(legacyModelNoToId(2)).toBe('llama_joycaption_beta_one')
    expect(legacyModelNoToId(99)).toBe('gemma4_e4b')
  })

  it('coerces an unknown storage mode back to appdata', () => {
    expect(localEnhancerSettings({ local_enhancer_storage_mode: 'nonsense' }, LOCAL_ENHANCER_MODEL_IDS).storageMode).toBe(
      'appdata'
    )
    expect(localEnhancerSettings({ local_enhancer_storage_mode: 'app_dir' }, LOCAL_ENHANCER_MODEL_IDS).storageMode).toBe(
      'app_dir'
    )
  })

  it('offers the thinking toggle only where the model accepts it', () => {
    // Qwen3.5 does not think natively but accepts the toggle.
    expect(supportsThinkingControl(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'qwen35_4b_abliterated'))).toBe(true)
    // Gemma 4 does both.
    expect(supportsThinkingControl(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'gemma4_e4b'))).toBe(true)
    // JoyCaption does neither — the toggle is dead for it.
    expect(supportsThinkingControl(findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'llama_joycaption_beta_one'))).toBe(
      false
    )
    expect(supportsThinkingControl(null)).toBe(false)
  })

  it('offers no toggle for a model that always thinks and has no switch, and says which one that is', () => {
    const gemma = findLocalEnhancerModel(LOCAL_ENHANCER_MODELS, 'gemma4_e4b')!
    const alwaysOn = { ...gemma, supportsThinking: true, supportsThinkingToggle: false }
    expect(supportsThinkingControl(alwaysOn)).toBe(false)
    expect(alwaysThinks(alwaysOn)).toBe(true)
    expect(alwaysThinks(gemma)).toBe(false)
    expect(alwaysThinks(null)).toBe(false)
  })

  it('offers the five FPS steps the screen renders', () => {
    expect([...LOCAL_ENHANCER_FPS_OPTIONS]).toEqual([0.5, 1.0, 2.0, 4.0, 8.0])
  })
})

// ═════════════════════════════════════════════════════════════
// The config patch
// ═════════════════════════════════════════════════════════════

describe('the localEnhancer config patch', () => {
  let root: string

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'apa-'))
    ipcHandlers.clear()
  })
  afterEach(() => rmSync(root, { recursive: true, force: true }))

  function storeIn(dir: string): { store: ConfigStore; configFile: string } {
    const data = join(dir, 'data')
    mkdirSync(data, { recursive: true })
    const paths = { configFile: join(data, 'config.json') } as AppPaths
    return { store: new ConfigStore(paths), configFile: paths.configFile }
  }

  async function applyPatch(store: ConfigStore, patch: unknown): Promise<void> {
    // A storage-root patch asks the user's own model folders whether the root would meet one (isolated: no LM Studio is looked for).
    registerConfig({
      config: store,
      localEnhancer: { storageRoot: join(root, 'storage'), defaultRoot: join(root, 'storage'), isolation: { mode: 'off', dataRoot: root } },
      paths: { root, dataDir: join(root, 'data') }
    } as unknown as IpcContext)
    const handler = ipcHandlers.get(IPC.configPatch)
    expect(handler).toBeDefined()
    await handler!({ sender: { isDestroyed: () => true } }, patch)
  }

  it('accepts a partial patch and refuses an unknown model id', () => {
    expect(configPatchSchema.safeParse({ localEnhancer: { temperature: 0.8 } }).success).toBe(
      true
    )
    expect(configPatchSchema.safeParse({ localEnhancer: { modelId: 'gemma4_e4b' } }).success).toBe(
      true
    )
    expect(
      configPatchSchema.safeParse({ localEnhancer: { modelId: 'not-a-model' } }).success
    ).toBe(false)
    expect(
      configPatchSchema.safeParse({ localEnhancer: { storageMode: 'elsewhere' } }).success
    ).toBe(false)
  })

  it('writes every field onto providers.local_enhancer with the right key names', async () => {
    const { store, configFile } = storeIn(join(root, 'cfg'))
    await applyPatch(store, {
      localEnhancer: {
        modelId: 'qwen35_9b_abliterated',
        autoUnload: true,
        maxNewTokens: 2048,
        temperature: 0.35,
        topP: 0.75,
        seed: 7,
        thinking: true,
        videoFps: 4,
        llamaCppBuild: '  b9001  ',
        storageMode: 'custom',
        customPath: '  D:/models  '
      }
    })

    const written = configSchema.parse(JSON.parse(readFileSync(configFile, 'utf8')))
    const wan = written.providers['local_enhancer']!
    expect(wan.selected_models).toEqual(['qwen35_9b_abliterated'])
    expect(wan.local_enhancer_auto_unload).toBe(true)
    expect(wan.local_enhancer_max_new_tokens).toBe(2048)
    expect(wan.local_enhancer_temperature).toBe(0.35)
    expect(wan.local_enhancer_top_p).toBe(0.75)
    expect(wan.local_enhancer_seed).toBe(7)
    expect(wan.local_enhancer_thinking).toBe(true)
    expect(wan.local_enhancer_video_fps).toBe(4)
    // Trimmed, as `updateLlamaCppBuild` / `updateLocalEnhancerCustomPath` do.
    expect(wan.llama_cpp_build).toBe('b9001')
    expect(wan.local_enhancer_storage_mode).toBe('custom')
    expect(wan.local_enhancer_custom_path).toBe('D:/models')

    // The round trip reproduces exactly what the settings screen would show.
    expect(localEnhancerSettings(wan, LOCAL_ENHANCER_MODEL_IDS).modelId).toBe('qwen35_9b_abliterated')
    expect(localEnhancerSettings(wan, LOCAL_ENHANCER_MODEL_IDS).storageMode).toBe('custom')
  })

  it("stores an empty tag or the app's default as null, so the build follows the app", async () => {
    const { store, configFile } = storeIn(join(root, 'cfg-follow'))
    const stored = (): string | null | undefined =>
      configSchema.parse(JSON.parse(readFileSync(configFile, 'utf8'))).providers['local_enhancer']
        ?.llama_cpp_build
    await applyPatch(store, { localEnhancer: { llamaCppBuild: 'b9001' } })
    expect(stored()).toBe('b9001')
    await applyPatch(store, { localEnhancer: { llamaCppBuild: '   ' } })
    expect(stored() ?? null).toBeNull()
    await applyPatch(store, { localEnhancer: { llamaCppBuild: ` ${DEFAULT_LLAMA_CPP_BUILD} ` } })
    expect(stored() ?? null).toBeNull()
  })

  it('leaves every unmentioned field untouched', async () => {
    const { store } = storeIn(join(root, 'cfg2'))
    await applyPatch(store, { localEnhancer: { temperature: 0.11 } })
    const wan = store.get().providers['local_enhancer']!
    expect(wan.local_enhancer_temperature).toBe(0.11)
    expect(wan.local_enhancer_max_new_tokens).toBe(1024)
    expect(wan.local_enhancer_seed).toBe(-1)
    expect(wan.api_base_url).toBe('http://127.0.0.1:7860')
  })
})

// ═════════════════════════════════════════════════════════════
// Request shaping — the pure half
// ═════════════════════════════════════════════════════════════

describe('mode detection and the mode system prompts', () => {
  it('reproduces _autoDetectMode, including the "analyze" literal', () => {
    const video = { generationOutputType: 'video' }
    const image = { generationOutputType: 'image' }
    expect(autoDetectMode({ hasImage: false, hasVideo: false, prompt: '', ...video })).toBe('T2V')
    expect(autoDetectMode({ hasImage: false, hasVideo: false, prompt: '', ...image })).toBe('T2I')
    expect(autoDetectMode({ hasImage: true, hasVideo: false, prompt: 'a cat', ...video })).toBe(
      'IT2V'
    )
    expect(autoDetectMode({ hasImage: true, hasVideo: false, prompt: '', ...image })).toBe('I2I')
    expect(autoDetectMode({ hasImage: false, hasVideo: true, prompt: 'go', ...video })).toBe('VT2V')
    expect(autoDetectMode({ hasImage: false, hasVideo: true, prompt: '', ...image })).toBe('V2I')
    // The Analyze button's placeholder is not text.
    expect(autoDetectMode({ hasImage: true, hasVideo: false, prompt: 'Analyze', ...video })).toBe(
      'I2V'
    )
  })

  it('splits the mode key on an em dash and lowercases it', () => {
    expect(systemPromptForMode('I2I — image to image')).toContain('expert visual artist')
    expect(systemPromptForMode('t2t')).toContain('expert speechwriter')
    expect(systemPromptForMode('anything else')).toContain('expert cinematic director')
  })

  it('uses the frame-synthesis prompts when a video is attached', () => {
    expect(systemPromptForVideoAnalysis('V2I')).toContain('sequence of video frames')
    const video = systemPromptForVideoAnalysis('V2V')
    expect(video).toContain('cinematic director and screenwriter')
    expect(video).toContain('Do NOT describe each frame individually')
  })

  it('caps frames by context length', () => {
    expect(maxVideoFrames(32768)).toBe(30)
    expect(maxVideoFrames(131072)).toBe(60)
    expect(maxVideoFrames(262144)).toBe(60)
  })
})

describe('llama.cpp generation statistics', () => {
  it('maps finish_reason to the label the bubble shows', () => {
    expect(finishReasonLabel('stop')).toBe('EOS Token Found')
    expect(finishReasonLabel('length')).toBe('Max Tokens')
    expect(finishReasonLabel('tool_calls')).toBe('Tool Calls')
    expect(finishReasonLabel('other')).toBe('other')
    expect(finishReasonLabel(null)).toBeNull()
  })

  it('reads timings and usage, converting predicted_ms to seconds', () => {
    expect(
      generationStatsFromLlamaCpp({
        choices: [{ finish_reason: 'length' }],
        usage: { completion_tokens: 128 },
        timings: { predicted_per_second: 33.25, predicted_ms: 3850 }
      })
    ).toEqual({
      tokensPerSecond: 33.25,
      completionTokens: 128,
      durationSeconds: 3.85,
      stopReason: 'Max Tokens'
    })
  })

  it('degrades to nulls rather than throwing on a shape it did not expect', () => {
    expect(generationStatsFromLlamaCpp({})).toEqual({
      tokensPerSecond: null,
      completionTokens: null,
      durationSeconds: null,
      stopReason: null
    })
    expect(generationStatsFromLlamaCpp('nonsense').stopReason).toBeNull()
  })

  it('flattens an array content payload the way _generateWan2GP does', () => {
    expect(contentToText('plain')).toBe('plain')
    expect(contentToText([{ text: 'one' }, { text: '' }, { text: 'two' }])).toBe('one\ntwo')
    expect(contentToText(null)).toBe('')
  })
})

// ═════════════════════════════════════════════════════════════
// The chat path, against the fake llama-server
// ═════════════════════════════════════════════════════════════

describe('the Local Enhancer chat path', () => {
  let server: FakeServer

  beforeAll(async () => {
    server = await startFakeServer()
  })
  afterAll(() => server.close())

  function clientFor(
    overrides: Record<string, unknown> = {},
    runtime: Record<string, unknown> = {}
  ): ApiClient {
    return new ApiClient({
      provider: 'local_enhancer',
      baseUrl: 'http://127.0.0.1:7860',
      providerConfig: providerConfigFor(overrides),
      localEnhancer: {
        server: server.server,
        generationOutputType: 'video',
        autoMode: true,
        customSystemPrompt: '',
        ...runtime
      }
    })
  }

  async function collect(client: ApiClient, request: Parameters<ApiClient['streamChat']>[0]) {
    const chunks: string[] = []
    for await (const chunk of client.streamChat(request)) chunks.push(chunk)
    return chunks
  }

  // api_client.dart:37-46, :1676-1685. The URL captured when the client was built
  // is stale the moment an auto-unload has run; the request asks for the server instead.
  it('asks ensureServer for the server and ignores the stale captured URL', async () => {
    let asked = 0
    const client = clientFor(
      {},
      {
        // Nothing listens here any more: the model was unloaded after the last answer.
        server: { baseUrl: 'http://127.0.0.1:9', apiKey: 'stale' },
        ensureServer: async () => {
          asked += 1
          return server.server
        }
      }
    )
    const chunks = await collect(client, { model: 'gemma4_e4b', messages: [userMessage('hi')] })
    expect(chunks.join('').length).toBeGreaterThan(0)
    expect(asked).toBe(1)
  })

  it('reports the usual message when ensureServer cannot start the model', async () => {
    const client = clientFor({}, { server: server.server, ensureServer: async () => null })
    await expect(
      collect(client, { model: 'gemma4_e4b', messages: [userMessage('hi')] })
    ).rejects.toThrow('Built-in AI · Text is not running. Load a model first.')
  })

  it('ends the run at once when Stop is pressed while the model is still starting', async () => {
    // A load that would take a minute. Stop must not wait for it.
    let release: (server: LocalEnhancerServer) => void = () => undefined
    const starting = new Promise<LocalEnhancerServer>((resolve) => {
      release = resolve
    })
    const client = clientFor({}, { ensureServer: () => starting })
    const run = collect(client, { model: 'gemma4_e4b', messages: [userMessage('hi')] })
    await new Promise((resolve) => setTimeout(resolve, 20))

    client.cancel()
    // `streamChat` swallows a user cancellation and ends the stream silently.
    await expect(run).resolves.toEqual([])
    expect(client.isCancelled).toBe(true)
    release(server.server)
  })

  it('refuses to send when no server is running', async () => {
    const client = new ApiClient({
      provider: 'local_enhancer',
      baseUrl: 'http://127.0.0.1:7860',
      providerConfig: providerConfigFor(),
      localEnhancer: {
        server: null,
        generationOutputType: 'video',
        autoMode: true,
        customSystemPrompt: ''
      }
    })
    await expect(
      collect(client, { model: 'gemma4_e4b', messages: [userMessage('hi')] })
    ).rejects.toThrow('Built-in AI · Text is not running. Load a model first.')
  })

  it('streams one stripped answer and reports the statistics', async () => {
    const client = clientFor()
    const chunks = await collect(client, {
      model: 'gemma4_e4b',
      messages: [userMessage('a lighthouse at dusk')]
    })
    // `_stripHiddenReasoning` removes the `<think>` block before it is yielded.
    expect(chunks).toEqual(['A cinematic prompt.'])
    expect(client.lastGenerationStats).toEqual({
      tokensPerSecond: 21.5,
      completionTokens: 42,
      durationSeconds: 1.95,
      stopReason: 'EOS Token Found'
    })
  })

  it('shapes the body from the per-model generation settings', async () => {
    const client = clientFor({
      local_enhancer_max_new_tokens: 777,
      local_enhancer_temperature: 0.42,
      local_enhancer_top_p: 0.66,
      local_enhancer_seed: 1234,
      local_enhancer_thinking: true
    })
    await collect(client, {
      model: 'gemma4_e4b',
      messages: [userMessage('a lighthouse at dusk')]
    })
    const body = await server.lastBody()
    expect(body['model']).toBe('gemma4_e4b')
    expect(body['stream']).toBe(false)
    expect(body['max_tokens']).toBe(777)
    expect(body['temperature']).toBe(0.42)
    expect(body['top_p']).toBe(0.66)
    expect(body['cache_prompt']).toBe(true)
    expect(body['seed']).toBe(1234)
    // Gemma 4 accepts the toggle, and thinking is on.
    expect(body['chat_template_kwargs']).toEqual({ enable_thinking: true })
    expect(body['reasoning_budget']).toBeUndefined()
  })

  it('omits a negative seed and floors a zero temperature at 0.2', async () => {
    await collect(clientFor({ local_enhancer_seed: -1, local_enhancer_temperature: 0 }), {
      model: 'gemma4_e4b',
      messages: [userMessage('hello')]
    })
    const body = await server.lastBody()
    expect(body['seed']).toBeUndefined()
    expect(body['temperature']).toBe(0.2)
  })

  it('sends reasoning_budget: 0 when a toggle-capable model has thinking off', async () => {
    await collect(clientFor({ local_enhancer_thinking: false }), {
      model: 'qwen35_4b_abliterated',
      messages: [userMessage('hello')]
    })
    const body = await server.lastBody()
    expect(body['chat_template_kwargs']).toEqual({ enable_thinking: false })
    expect(body['reasoning_budget']).toBe(0)
  })

  it('sends no thinking keys at all for a model without the toggle', async () => {
    await collect(clientFor({ local_enhancer_thinking: true }), {
      model: 'llama_joycaption_beta_one',
      messages: [userMessage('hello')]
    })
    const body = await server.lastBody()
    expect(body['chat_template_kwargs']).toBeUndefined()
    expect(body['reasoning_budget']).toBeUndefined()
  })

  it('auto-detects the mode and uses its system prompt', async () => {
    await collect(clientFor(), {
      model: 'gemma4_e4b',
      messages: [userMessage('a lighthouse')]
    })
    const messages = (await server.lastBody())['messages'] as { role: string; content: string }[]
    expect(messages[0]?.role).toBe('system')
    // Text in, video out → T2V → the cinematic prompt.
    expect(messages[0]?.content).toContain('expert cinematic director')

    await collect(
      clientFor({}, { generationOutputType: 'image' }),
      { model: 'gemma4_e4b', messages: [userMessage('a lighthouse')] }
    )
    const imageMessages = (await server.lastBody())['messages'] as { content: string }[]
    expect(imageMessages[0]?.content).toContain('expert visual artist and photographer')
  })

  it('sends the custom system prompt verbatim when Auto System Prompt is off', async () => {
    await collect(clientFor({}, { autoMode: true, customSystemPrompt: 'BE TERSE.' }), {
      model: 'gemma4_e4b',
      messages: [userMessage('a lighthouse')]
    })
    const messages = (await server.lastBody())['messages'] as { content: string }[]
    expect(messages[0]?.content).toBe('BE TERSE.')
  })

  it('substitutes the placeholder prompt for an Analyze-only send', async () => {
    await collect(clientFor(), {
      model: 'gemma4_e4b',
      messages: [userMessage('Analyze')]
    })
    const messages = (await server.lastBody())['messages'] as { content: string }[]
    expect(messages[1]?.content).toBe('Generate a prompt.')
  })

  it('refuses a video attachment on a model that cannot take one', async () => {
    await expect(
      collect(clientFor(), {
        model: 'llama_joycaption_beta_one',
        messages: [userMessage('describe')],
        videoPaths: ['C:/clip.mp4']
      })
    ).rejects.toThrow('This model does not support video input.')
  })

  it('sends extracted frames plus the video instruction, and cleans them up', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'apa-frames-'))
    const frames = ['frame_0001.jpg', 'frame_0002.jpg'].map((name) => {
      const path = join(dir, name)
      writeFileSync(path, Buffer.from([0xff, 0xd8, 0xff, 0xd9]))
      return path
    })
    const asked: { maxFrames: number; fps: number }[] = []

    const client = clientFor(
      { local_enhancer_video_fps: 2 },
      {
        extractFrames: (
          _path: string,
          options: { maxFrames: number; fps: number }
        ): Promise<string[]> => {
          asked.push(options)
          return Promise.resolve(frames)
        }
      }
    )
    await collect(client, {
      model: 'gemma4_e4b',
      messages: [userMessage('')],
      videoPaths: ['C:/clip.mp4']
    })

    // Gemma 4 E4B is a 131072-token context, so 60 frames and the chosen FPS.
    expect(asked).toEqual([{ maxFrames: 60, fps: 2 }])

    const body = await server.lastBody()
    const messages = body['messages'] as { role: string; content: unknown }[]
    expect(messages[0]?.content).toContain('sequence of evenly-spaced frames')
    const parts = messages[1]?.content as { type: string; text?: string }[]
    expect(parts.filter((p) => p.type === 'image_url')).toHaveLength(2)
    expect(parts.at(-1)?.text).toContain('evenly-spaced frames from a video clip')

    // The temp frames are removed after the request settles.
    expect(existsSync(frames[0]!)).toBe(false)
    rmSync(dir, { recursive: true, force: true })
  })

  it('falls back to the last user message attachments when no paths are passed', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'apa-img-'))
    const image = join(dir, 'shot.png')
    writeFileSync(image, Buffer.from([0x89, 0x50, 0x4e, 0x47]))

    await collect(clientFor(), {
      model: 'gemma4_e4b',
      messages: [userMessage('describe it', { images: [{ path: image, name: 'shot.png' }] })]
    })
    const messages = (await server.lastBody())['messages'] as { content: unknown }[]
    const parts = messages[1]?.content as { type: string; image_url?: { url: string } }[]
    expect(parts[0]).toEqual({ type: 'text', text: 'describe it' })
    expect(parts[1]?.image_url?.url.startsWith('data:image/png;base64,')).toBe(true)
    rmSync(dir, { recursive: true, force: true })
  })

  it('cancelling aborts the in-flight request rather than waiting it out', async () => {
    let seen: AbortSignal | null = null
    const client = new ApiClient({
      provider: 'local_enhancer',
      baseUrl: 'http://127.0.0.1:7860',
      providerConfig: providerConfigFor(),
      localEnhancer: {
        server: server.server,
        generationOutputType: 'video',
        autoMode: true,
        customSystemPrompt: ''
      },
      // A server that never answers, so the only way the run ends is the abort.
      fetchImpl: (_url, init) =>
        new Promise<Response>((_resolve, reject) => {
          seen = init?.signal ?? null
          init?.signal?.addEventListener('abort', () => {
            const error = new Error('aborted')
            error.name = 'AbortError'
            reject(error)
          })
        })
    })

    const run = collect(client, { model: 'gemma4_e4b', messages: [userMessage('hello')] })
    for (let i = 0; seen === null && i < 200; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 5))
    }
    expect(seen).not.toBeNull()

    client.cancel()
    // The signal handed to `fetch` is aborted — Stop halts the request itself,
    // not merely the rendering.
    expect((seen as unknown as AbortSignal).aborted).toBe(true)
    // `streamChat` swallows a user cancellation and ends the stream silently.
    await expect(run).resolves.toEqual([])
    expect(client.isCancelled).toBe(true)
  })
})

describe('a Local Enhancer server that answers with an error', () => {
  let server: FakeServer

  beforeAll(async () => {
    server = await startFakeServer({ FAKE_LLAMA_CHAT_STATUS: '503' })
  })
  afterAll(() => server.close())

  it('surfaces the status and the body instead of hanging', async () => {
    const client = new ApiClient({
      provider: 'local_enhancer',
      baseUrl: 'http://127.0.0.1:7860',
      providerConfig: providerConfigFor(),
      localEnhancer: {
        server: server.server,
        generationOutputType: 'video',
        autoMode: true,
        customSystemPrompt: ''
      }
    })
    const run = async (): Promise<void> => {
      for await (const _ of client.streamChat({
        model: 'gemma4_e4b',
        messages: [userMessage('hello')]
      })) {
        // drain
      }
    }
    await expect(run()).rejects.toThrow(/Local inference error 503/u)
  })
})
