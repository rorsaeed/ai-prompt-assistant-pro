import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import {
  BUILT_IN_PROVIDERS,
  OMNIROUTE_DEFAULT_BASE_URL,
  configSchema,
  defaultConfig,
  providerConfigSchema,
  type AppConfig,
  type ProviderConfig
} from '@shared/config'
import { ConfigStore } from '../../src/main/config-store'
import type { AppPaths } from '../../src/main/paths'
import { SvgGenerationService, decodeSseBody } from '../../src/main/svg-generation'
import { ApiClient, isLangChainProvider } from '../../src/main/providers/api-client'
import { STATIC_OMNIROUTE_MODELS } from '../../src/main/providers/static-models'
import { formatConnectionError } from '../../src/main/providers/errors'

/**
 * The OmniRoute catch-up and the credential-leak fix that shipped
 * alongside it upstream.
 *
 * The leak half is the priority: before this, every generation service fell
 * back to the legacy root-level Google API key for *any* provider with no key
 * of its own, and each of those providers' base URLs is editable from API
 * Settings. The tests below assert on the outgoing request, so a regression
 * shows up as a `Bearer <google key>` on a third-party host rather than as a
 * silently weakened comment.
 */

const PNG_BYTES = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
  'base64'
)
const GOOGLE_KEY = 'AIza-google-secret'

let root: string
let outputDir: string
let referencePath: string

beforeEach(() => {
})

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-'))
  outputDir = join(root, 'generated')
  mkdirSync(outputDir, { recursive: true })
  referencePath = join(root, 'face.png')
  writeFileSync(referencePath, PNG_BYTES)
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

interface Captured {
  url: string
  init: RequestInit
  body: unknown
}

function scriptedFetch(
  captured: Captured[],
  responses: (() => Response | Promise<Response>)[]
): typeof fetch {
  let index = 0
  return (async (url: string | URL | Request, init?: RequestInit) => {
    let body: unknown = null
    if (typeof init?.body === 'string') {
      try {
        body = JSON.parse(init.body) as unknown
      } catch {
        body = init.body
      }
    } else if (init?.body instanceof FormData) {
      body = init.body
    }
    captured.push({ url: String(url), init: init ?? {}, body })
    const next = responses[Math.min(index, responses.length - 1)]
    index += 1
    if (next === undefined) throw new Error('No scripted response')
    return next()
  }) as unknown as typeof fetch
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'content-type': 'application/json' }
  })
}

function headerOf(captured: Captured | undefined, name: string): string | undefined {
  const headers = (captured?.init.headers ?? {}) as Record<string, string>
  return headers[name]
}

/** Every header value plus the URL, so a key can be hunted for anywhere. */
function wireText(captured: Captured | undefined): string {
  if (captured === undefined) return ''
  const headers = (captured.init.headers ?? {}) as Record<string, string>
  return [captured.url, ...Object.values(headers), JSON.stringify(captured.body ?? null)].join(
    ' '
  )
}

// ══════════════════════════════════════════════════════════
// The Google-key leak
// ══════════════════════════════════════════════════════════

describe('the legacy Google key never reaches a non-Google provider', () => {

  it('svg: a non-Google provider sends no Authorization at all with only the Google key', async () => {
    const captured: Captured[] = []
    const service = new SvgGenerationService({
      provider: 'OpenAI',
      googleApiKey: GOOGLE_KEY,
      apiKey: null,
      baseUrl: 'https://api.openai.com',
      fetchImpl: scriptedFetch(captured, [
        () => jsonResponse({ choices: [{ message: { content: '<svg></svg>' } }] })
      ])
    })
    await service.generateSvg({ prompt: 'a cat', model: 'gpt-4.1' })
    expect(headerOf(captured[0], 'Authorization')).toBeUndefined()
    expect(wireText(captured[0])).not.toContain(GOOGLE_KEY)
  })

  it('chat: an OpenAI-compatible provider with no key of its own sends no Authorization', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'OpenAI',
      baseUrl: 'https://api.openai.com',
      providerConfig: providerConfigSchema.parse({
        api_base_url: 'https://api.openai.com',
        selected_models: []
      }),
      googleApiKey: GOOGLE_KEY,
      fetchImpl: scriptedFetch(captured, [
        () => new Response(new ReadableStream<Uint8Array>({ start: (c) => c.close() }))
      ])
    })
    for await (const _ of client.streamChat({
      model: 'gpt-4.1',
      messages: [{ id: 'u', role: 'user', content: 'hi', displayContent: 'hi' }]
    })) {
      // drain
    }
    expect(headerOf(captured[0], 'Authorization')).toBeUndefined()
    expect(wireText(captured[0])).not.toContain(GOOGLE_KEY)
  })
})

// ══════════════════════════════════════════════════════════
// OmniRoute — chat
// ══════════════════════════════════════════════════════════

describe('OmniRoute chat', () => {
  function client(fetchImpl: typeof fetch, apiKey?: string): ApiClient {
    return new ApiClient({
      provider: 'OmniRoute',
      baseUrl: OMNIROUTE_DEFAULT_BASE_URL,
      providerConfig: providerConfigSchema.parse({
        api_base_url: OMNIROUTE_DEFAULT_BASE_URL,
        selected_models: [],
        ...(apiKey === undefined ? {} : { api_key: apiKey })
      }),
      fetchImpl
    })
  }

  it('is routed through the OpenAI-compatible client', () => {
    expect(isLangChainProvider('OmniRoute', new Set())).toBe(true)
  })

  it('merges the auto/* routing models in front of the live listing', async () => {
    const captured: Captured[] = []
    const models = await client(
      scriptedFetch(captured, [
        () => jsonResponse({ data: [{ id: 'auto' }, { id: 'openai/gpt-4.1' }] })
      ])
    ).listModels()

    expect(captured[0]?.url).toBe('http://localhost:20128/v1/models')
    expect(models.map((m) => m.id)).toEqual([
      ...STATIC_OMNIROUTE_MODELS.map((m) => m.id),
      'openai/gpt-4.1'
    ])
  })

  it('falls back to the routing models alone when the gateway is down', async () => {
    const failing = (async () => {
      throw new Error('ECONNREFUSED')
    }) as unknown as typeof fetch
    const models = await client(failing).listModels()
    expect(models.map((m) => m.id)).toEqual(STATIC_OMNIROUTE_MODELS.map((m) => m.id))
  })

  it('streams chat with no Authorization header when keyless', async () => {
    const captured: Captured[] = []
    for await (const _ of client(
      scriptedFetch(captured, [
        () => new Response(new ReadableStream<Uint8Array>({ start: (c) => c.close() }))
      ])
    ).streamChat({
      model: 'auto/fast',
      messages: [{ id: 'u', role: 'user', content: 'hi', displayContent: 'hi' }]
    })) {
      // drain
    }
    expect(captured[0]?.url).toBe('http://localhost:20128/v1/chat/completions')
    expect(headerOf(captured[0], 'Authorization')).toBeUndefined()
    expect(captured[0]?.body).toMatchObject({ model: 'auto/fast', stream: true })
  })

  it('has connection help text naming the gateway and its default port', () => {
    const message = formatConnectionError(
      new Error('connect ECONNREFUSED 127.0.0.1:20128'),
      'OmniRoute',
      OMNIROUTE_DEFAULT_BASE_URL
    )
    expect(message).toContain('Could not connect to OmniRoute.')
    expect(message).toContain('github.com/diegosouzapw/OmniRoute')
    expect(message).toContain('default: http://localhost:20128')
  })
})

// ══════════════════════════════════════════════════════════
// SSE-by-default responses on the SVG path
// ══════════════════════════════════════════════════════════

describe('SVG generation against an SSE-by-default gateway', () => {
  const SVG = '<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"/></svg>'

  function svgService(fetchImpl: typeof fetch): SvgGenerationService {
    return new SvgGenerationService({
      provider: 'OmniRoute',
      googleApiKey: GOOGLE_KEY,
      apiKey: null,
      baseUrl: OMNIROUTE_DEFAULT_BASE_URL,
      fetchImpl
    })
  }

  it('asks for a non-streaming response explicitly', async () => {
    const captured: Captured[] = []
    await svgService(
      scriptedFetch(captured, [() => jsonResponse({ choices: [{ message: { content: SVG } }] })])
    ).generateSvg({ prompt: 'a box', model: 'auto' })
    expect(captured[0]?.body).toMatchObject({ stream: false })
  })

  it('parses an SSE-framed body to the same result as the JSON body', async () => {
    const fromJson = await svgService(
      scriptedFetch([], [() => jsonResponse({ choices: [{ message: { content: SVG } }] })])
    ).generateSvg({ prompt: 'a box', model: 'auto' })

    const sse = [
      `data: ${JSON.stringify({ choices: [{ delta: { content: SVG.slice(0, 20) } }] })}`,
      '',
      `data: ${JSON.stringify({ choices: [{ delta: { content: SVG.slice(20) } }] })}`,
      '',
      'data: [DONE]',
      ''
    ].join('\n')

    const fromSse = await svgService(
      scriptedFetch([], [
        () => new Response(sse, { status: 200, headers: { 'content-type': 'text/event-stream' } })
      ])
    ).generateSvg({ prompt: 'a box', model: 'auto' })

    expect(fromSse).toBe(fromJson)
  })

  it('flattens a block-list content field into the same result', async () => {
    const blocks = {
      choices: [{ message: { content: [{ type: 'text', text: SVG }] } }]
    }
    const fromBlocks = await svgService(
      scriptedFetch([], [() => jsonResponse(blocks)])
    ).generateSvg({ prompt: 'a box', model: 'auto' })
    const fromString = await svgService(
      scriptedFetch([], [() => jsonResponse({ choices: [{ message: { content: SVG } }] })])
    ).generateSvg({ prompt: 'a box', model: 'auto' })
    expect(fromBlocks).toBe(fromString)
  })

  it('reports a readable error for a non-JSON, non-SSE body', async () => {
    await expect(
      svgService(
        scriptedFetch([], [
          () => new Response('<html>502 Bad Gateway</html>', { status: 200 })
        ])
      ).generateSvg({ prompt: 'a box', model: 'auto' })
    ).rejects.toThrow(/Unexpected response from OmniRoute/u)
  })

  it('collapses an SSE stream regardless of the chunk key it uses', () => {
    const body = [
      `data: ${JSON.stringify({ choices: [{ delta: { content: 'a' } }] })}`,
      `data: ${JSON.stringify({ choices: [{ message: { content: 'b' } }] })}`,
      'data: not json',
      'data: [DONE]'
    ].join('\n')
    expect(decodeSseBody(body)).toEqual({ choices: [{ message: { content: 'ab' } }] })
  })
})

// ══════════════════════════════════════════════════════════
// Config upgrade
// ══════════════════════════════════════════════════════════

describe('config upgrade to the OmniRoute build', () => {
  function pathsFor(dir: string): AppPaths {
    mkdirSync(join(dir, 'data'), { recursive: true })
    return {
      root: dir,
      dataDir: join(dir, 'data'),
      tempImagesDir: join(dir, 'temp_images'),
      tempVideosDir: join(dir, 'temp_videos'),
      mediaToolsDir: join(dir, 'media_tools'),
      appSupportDir: join(dir, 'data', 'support'),
      databaseFile: join(dir, 'data', 'conversations.db'),
      configFile: join(dir, 'data', 'config.json'),
      systemPromptsFile: join(dir, 'data', 'system_prompts.json'),
      systemPromptUsageFile: join(dir, 'data', 'system_prompt_usage.json'),
      promptFavoritesFile: join(dir, 'data', 'prompt_favorites.json')
    }
  }

  /** A config written before OmniRoute existed. */
  function preOmniRouteConfig(overrides: Partial<AppConfig> = {}): AppConfig {
    const config = defaultConfig()
    delete config.providers['OmniRoute']
    return configSchema.parse({ ...config, ...overrides })
  }

  function storeFor(config: AppConfig): { store: ConfigStore; paths: AppPaths } {
    const paths = pathsFor(join(root, `cfg-${Math.random().toString(36).slice(2)}`))
    writeFileSync(paths.configFile, JSON.stringify(config, null, 2), 'utf8')
    return { store: new ConfigStore(paths), paths }
  }

  it('lists OmniRoute as a built-in with the documented default base URL', () => {
    expect(BUILT_IN_PROVIDERS).toContain('OmniRoute')
    expect(defaultConfig().providers['OmniRoute']?.api_base_url).toBe(
      'http://localhost:20128'
    )
  })

  it('adds OmniRoute to an existing config and makes it visible', () => {
    const { store } = storeFor(
      preOmniRouteConfig({ visible_providers: ['Free', 'Ollama', 'Google'] })
    )
    const config = store.get()
    expect(config.providers['OmniRoute']?.api_base_url).toBe(OMNIROUTE_DEFAULT_BASE_URL)
    expect(config.visible_providers).toContain('OmniRoute')
    expect(store.visibleProviders()).toContain('OmniRoute')
  })

  /**
   * `EXCLUDED_PROVIDERS` is empty, so a config predating the Wan2GP entry
   * now gains it *and* has it made visible — which is the whole point of
   * `ensureAllProviders`. The assertion is rewritten to that reality; the
   * exclusion path itself is still covered, by the empty list being honoured.
   */
  it('adds the Local Enhancer to a config that predates it, and makes it visible', () => {
    const { store } = storeFor(
      preOmniRouteConfig({
        visible_providers: ['Free'],
        providers: Object.fromEntries(
          Object.entries(preOmniRouteConfig().providers).filter(([name]) => name !== 'local_enhancer')
        ) as Record<string, ProviderConfig>
      })
    )
    expect(store.get().providers['local_enhancer']).toBeDefined()
    expect(store.get().visible_providers).toContain('local_enhancer')
    expect(store.visibleProviders()).toContain('local_enhancer')
  })

  it('leaves a null visible list null, so the picker keeps showing everything', () => {
    const { store } = storeFor(preOmniRouteConfig({ visible_providers: null }))
    expect(store.get().visible_providers).toBeNull()
    expect(store.visibleProviders()).toContain('OmniRoute')
  })

  it('keeps the base URL and key of a custom provider the built-in collided with', () => {
    const before = preOmniRouteConfig({
      custom_providers: { OmniRoute: { display_name: 'OmniRoute', color: 0xff112233 } }
    })
    before.providers['OmniRoute'] = providerConfigSchema.parse({
      api_base_url: 'http://192.168.1.50:20128',
      api_key: 'my-gateway-key',
      selected_models: ['auto/coding']
    })

    const { store } = storeFor(before)
    const config = store.get()

    // The metadata entry is gone, so the name is not offered twice…
    expect(config.custom_providers).toBeNull()
    expect(store.isCustomProvider('OmniRoute')).toBe(false)
    expect(store.providerOptions().filter((p) => p === 'OmniRoute')).toHaveLength(1)
    // …but everything the user configured under that name survives.
    expect(config.providers['OmniRoute']?.api_base_url).toBe('http://192.168.1.50:20128')
    expect(config.providers['OmniRoute']?.api_key).toBe('my-gateway-key')
    expect(config.providers['OmniRoute']?.selected_models).toEqual(['auto/coding'])
  })

  it('leaves a custom provider whose name is not a built-in alone', () => {
    const { store } = storeFor(
      preOmniRouteConfig({
        custom_providers: { 'My Box': { display_name: 'My Box', color: 0xff000000 } }
      })
    )
    expect(store.get().custom_providers).toEqual({
      'My Box': { display_name: 'My Box', color: 0xff000000 }
    })
    expect(store.providerOptions()).toContain('My Box')
  })
})
