import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

/**
 * Unsloth Studio as a built-in provider. Everything is held against the wire request or the
 * real config store and `config:patch` handler: no test reaches a real Studio.
 */

const ipcHandlers = new Map<string, (event: unknown, raw: unknown) => Promise<unknown>>()

vi.mock('electron', () => ({
  app: { getAppPath: () => process.cwd(), on: () => undefined },
  ipcMain: {
    handle: (channel: string, fn: (event: unknown, raw: unknown) => Promise<unknown>): void => {
      ipcHandlers.set(channel, fn)
    }
  },
  BrowserWindow: { getAllWindows: (): unknown[] => [], fromWebContents: (): null => null },
  nativeTheme: { shouldUseDarkColors: false },
  screen: {},
  shell: {}
}))

import {
  BUILT_IN_PROVIDERS,
  UNSLOTH_DEFAULT_BASE_URL,
  UNSLOTH_PROVIDER_ID,
  defaultConfig,
  providerConfigSchema,
  type AppConfig,
  type ProviderConfig
} from '@shared/config'
import { IPC } from '@shared/ipc'
import type { Message } from '@shared/models'
import { PROVIDER_FIELD_RULES, settingsImportWarnings } from '@shared/settings-file'
import { ConfigStore } from '../../src/main/config-store'
import { registerConfig } from '../../src/main/ipc/config'
import type { IpcContext } from '../../src/main/ipc/context'
import type { AppPaths } from '../../src/main/paths'
import { ApiClient } from '../../src/main/providers/api-client'
import { openAiChatBodyDefaults, unslothUnloadEndpoint, type ProviderCredentials } from '../../src/main/providers/endpoints'
import { formatConnectionError } from '../../src/main/providers/errors'
import { unloadUnslothModel } from '../../src/main/providers/unsloth'

let scratch: string

beforeEach(() => {
  scratch = mkdtempSync(join(tmpdir(), 'apa-unsloth-'))
  ipcHandlers.clear()
})

afterEach(() => {
  rmSync(scratch, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
})

interface Captured {
  url: string
  init: RequestInit
  body: unknown
}

/** Records every request; a chat gets an SSE stream with one word, anything else `{}` or `models`. */
function recordingFetch(captured: Captured[], options: { chatStatus?: number } = {}): typeof fetch {
  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const body = typeof init?.body === 'string' ? (JSON.parse(init.body) as unknown) : init?.body
    const url = String(input)
    captured.push({ url, init: init ?? {}, body })
    if (url.endsWith('/chat/completions')) {
      const status = options.chatStatus ?? 200
      if (status !== 200) return new Response('{"detail":"nope"}', { status })
      const sse = 'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
      return new Response(
        new ReadableStream<Uint8Array>({
          start: (c) => {
            c.enqueue(new TextEncoder().encode(sse))
            c.close()
          }
        }),
        { status: 200 }
      )
    }
    if (url.endsWith('/models')) {
      return Response.json({ object: 'list', data: [{ id: 'unsloth/gemma-4-E4B-it-GGUF:UD-Q4_K_XL' }] })
    }
    return Response.json({ status: 'unloaded' })
  }) as typeof fetch
}

function cfg(overrides: Partial<ProviderConfig> = {}): ProviderConfig {
  return providerConfigSchema.parse({ api_base_url: UNSLOTH_DEFAULT_BASE_URL, selected_models: [], ...overrides })
}

function client(captured: Captured[], overrides: Partial<ProviderConfig> = {}, chatStatus?: number): ApiClient {
  return new ApiClient({
    provider: UNSLOTH_PROVIDER_ID,
    baseUrl: UNSLOTH_DEFAULT_BASE_URL,
    providerConfig: cfg(overrides),
    fetchImpl: recordingFetch(captured, chatStatus === undefined ? {} : { chatStatus })
  })
}

const messages: Message[] = [{ id: 'u', role: 'user', content: 'hello', displayContent: 'hello' }]

async function collect(stream: AsyncGenerator<string>): Promise<string> {
  let text = ''
  for await (const chunk of stream) text += chunk
  return text
}

/** Lets a request started without waiting (the unload) reach the recording fetch. */
async function settle(): Promise<void> {
  for (let i = 0; i < 5; i += 1) await new Promise((resolve) => setTimeout(resolve, 0))
}

function credentials(overrides: Partial<ProviderConfig> = {}): ProviderCredentials {
  return { provider: UNSLOTH_PROVIDER_ID, baseUrl: UNSLOTH_DEFAULT_BASE_URL, providerConfig: cfg(overrides) }
}

describe('the provider', () => {
  it('is the seventeenth built-in, after OmniRoute, on Studio’s own port with both choices off', () => {
    expect(BUILT_IN_PROVIDERS[16]).toBe(UNSLOTH_PROVIDER_ID)
    expect(BUILT_IN_PROVIDERS.indexOf('OmniRoute')).toBe(15)
    const entry = defaultConfig().providers[UNSLOTH_PROVIDER_ID]
    expect(entry).toMatchObject({ api_base_url: 'http://localhost:8888', unload_after_response: false, unsloth_server_tools: false })
  })

  it('reaches an existing config and its visible list on load, keeping everything else', () => {
    const dir = join(scratch, 'old')
    mkdirSync(dir, { recursive: true })
    const old = defaultConfig() as AppConfig
    delete (old.providers as Record<string, unknown>)[UNSLOTH_PROVIDER_ID]
    const seed = { ...old, visible_providers: ['OpenAI', 'Ollama'], api_provider: 'Ollama' }
    writeFileSync(join(dir, 'config.json'), JSON.stringify(seed))
    const store = new ConfigStore({ configFile: join(dir, 'config.json') } as AppPaths)
    expect(store.get().providers[UNSLOTH_PROVIDER_ID]?.api_base_url).toBe(UNSLOTH_DEFAULT_BASE_URL)
    expect(store.get().visible_providers).toEqual(['OpenAI', 'Ollama', UNSLOTH_PROVIDER_ID])
    expect(store.get().api_provider).toBe('Ollama')
  })

  it('exports its two choices and keeps its key out of a settings file', () => {
    expect(PROVIDER_FIELD_RULES.unsloth_server_tools).toBe('export')
    expect(PROVIDER_FIELD_RULES.unload_after_response).toBe('export')
    expect(PROVIDER_FIELD_RULES.api_key).toBe('secret')
  })

  it('names an import that switches its server tools on, and only that', () => {
    const before = defaultConfig()
    const after = structuredClone(before)
    const entry = after.providers[UNSLOTH_PROVIDER_ID]
    if (entry === undefined) throw new Error('no Unsloth entry')
    entry.unsloth_server_tools = true
    expect(settingsImportWarnings(before, after)).toContainEqual({ kind: 'unsloth-server-tools-on' })
    expect(settingsImportWarnings(after, before)).not.toContainEqual({ kind: 'unsloth-server-tools-on' })
    expect(settingsImportWarnings(after, after)).not.toContainEqual({ kind: 'unsloth-server-tools-on' })
  })
})

describe('the config patch', () => {
  async function patch(store: ConfigStore, body: unknown): Promise<void> {
    registerConfig({ config: store } as unknown as IpcContext)
    const handler = ipcHandlers.get(IPC.configPatch)
    if (handler === undefined) throw new Error('config:patch was not registered')
    await handler({ sender: { isDestroyed: () => true } }, body)
  }

  it('writes both choices to Unsloth’s entry alone', async () => {
    const dir = join(scratch, 'patch')
    mkdirSync(dir, { recursive: true })
    const store = new ConfigStore({ configFile: join(dir, 'config.json') } as AppPaths)
    await patch(store, { unslothServerTools: true, unslothUnloadAfterResponse: true })
    const saved = JSON.parse(readFileSync(join(dir, 'config.json'), 'utf8')) as AppConfig
    expect(saved.providers[UNSLOTH_PROVIDER_ID]).toMatchObject({ unsloth_server_tools: true, unload_after_response: true })
    expect(saved.providers['LM Studio']?.unload_after_response).toBe(false)
    await patch(store, { unslothServerTools: false })
    expect(store.get().providers[UNSLOTH_PROVIDER_ID]?.unsloth_server_tools).toBe(false)
    expect(store.get().providers[UNSLOTH_PROVIDER_ID]?.unload_after_response).toBe(true)
  })
})

describe('a chat request', () => {
  it('posts OpenAI chat under /v1 with the key and enable_tools: false by default', async () => {
    const captured: Captured[] = []
    const text = await collect(client(captured, { api_key: 'sk-unsloth-test' }).streamChat({ model: 'm', messages }))
    expect(text).toBe('hi')
    expect(captured).toHaveLength(1)
    expect(captured[0]?.url).toBe('http://localhost:8888/v1/chat/completions')
    expect((captured[0]?.init.headers as Record<string, string>)['Authorization']).toBe('Bearer sk-unsloth-test')
    expect(captured[0]?.body).toMatchObject({ model: 'm', stream: true, enable_tools: false })
  })

  it('sends no Authorization header without a key (Studio’s keyless access)', async () => {
    const captured: Captured[] = []
    await collect(client(captured).streamChat({ model: 'm', messages }))
    expect((captured[0]?.init.headers as Record<string, string>)['Authorization']).toBeUndefined()
  })

  it('says enable_tools: true only while the user switched the server tools on', async () => {
    const captured: Captured[] = []
    await collect(client(captured, { unsloth_server_tools: true }).streamChat({ model: 'm', messages }))
    expect(captured[0]?.body).toMatchObject({ enable_tools: true, permission_mode: 'off' })
    expect(captured[0]?.body).not.toHaveProperty('sandbox_level')
    expect(captured[0]?.body).not.toHaveProperty('bypass_permissions')
    expect(openAiChatBodyDefaults(UNSLOTH_PROVIDER_ID, 'm', cfg({ unsloth_server_tools: null }))).toEqual({ enable_tools: false })
    expect(openAiChatBodyDefaults(UNSLOTH_PROVIDER_ID, 'm')).toEqual({ enable_tools: false })
    expect(openAiChatBodyDefaults(UNSLOTH_PROVIDER_ID, 'm', cfg({ unsloth_server_tools: true }))).toEqual({
      enable_tools: true,
      permission_mode: 'off'
    })
    // No other provider carries the field.
    expect(openAiChatBodyDefaults('LM Studio', 'm', cfg({ unsloth_server_tools: true }))).toEqual({ temperature: 0.7 })
    expect(openAiChatBodyDefaults('My Gateway', 'm', cfg({ unsloth_server_tools: true }))).toEqual({})
  })

  it('unloads the reply’s model after it finished, only while the choice is on', async () => {
    const off: Captured[] = []
    await collect(client(off).streamChat({ model: 'm', messages }))
    await settle()
    expect(off.map((c) => c.url)).toEqual(['http://localhost:8888/v1/chat/completions'])

    const on: Captured[] = []
    await collect(client(on, { unload_after_response: true, api_key: 'sk-unsloth-full' }).streamChat({ model: 'gemma', messages }))
    await settle()
    expect(on.map((c) => c.url)).toEqual(['http://localhost:8888/v1/chat/completions', 'http://localhost:8888/v1/unload'])
    expect(on[1]?.body).toEqual({ model_path: 'gemma', force_cancel_active: false })
    expect((on[1]?.init.headers as Record<string, string>)['Authorization']).toBe('Bearer sk-unsloth-full')
  })

  it('does not unload after a reply that failed', async () => {
    const captured: Captured[] = []
    await expect(collect(client(captured, { unload_after_response: true }, 404).streamChat({ model: 'm', messages }))).rejects.toThrow(
      'Unsloth API error 404'
    )
    await settle()
    expect(captured.map((c) => c.url)).toEqual(['http://localhost:8888/v1/chat/completions'])
  })

  it('lists the models Studio reports, with the key', async () => {
    const captured: Captured[] = []
    const models = await client(captured, { api_key: 'sk-unsloth-test' }).listModels()
    expect(models.map((m) => m.id)).toEqual(['unsloth/gemma-4-E4B-it-GGUF:UD-Q4_K_XL'])
    expect(captured[0]?.url).toBe('http://localhost:8888/v1/models')
    expect((captured[0]?.init.headers as Record<string, string>)['Authorization']).toBe('Bearer sk-unsloth-test')
  })

  it('says how to start Studio when nothing listens', () => {
    const message = formatConnectionError(new Error('connect ECONNREFUSED 127.0.0.1:8888'), UNSLOTH_PROVIDER_ID, 'http://localhost:8888')
    expect(message).toContain('Could not connect to Unsloth Studio.')
    expect(message).toContain('unsloth.ai')
    expect(message).toContain('Current URL: http://localhost:8888')
  })
})

describe('the unload', () => {
  it('goes to <base>/v1/unload whether or not the address carries /v1', () => {
    expect(unslothUnloadEndpoint(credentials()).url).toBe('http://localhost:8888/v1/unload')
    expect(unslothUnloadEndpoint({ ...credentials(), baseUrl: 'http://127.0.0.1:9000/v1/' }).url).toBe('http://127.0.0.1:9000/v1/unload')
  })

  it('is silent when Studio refuses it or is gone', async () => {
    const refused = (async () => new Response('{"detail":"forbidden"}', { status: 403 })) as unknown as typeof fetch
    expect(await unloadUnslothModel(credentials(), 'm', refused)).toBe(false)
    const gone = (async () => {
      throw new TypeError('fetch failed')
    }) as unknown as typeof fetch
    expect(await unloadUnslothModel(credentials(), 'm', gone)).toBe(false)
    expect(await unloadUnslothModel(credentials(), '  ', recordingFetch([]))).toBe(false)
  })
})
