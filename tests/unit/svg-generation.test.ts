import { mkdtempSync, readFileSync, rmSync, writeFileSync, existsSync, readdirSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import {
  SvgGenerationService,
  buildSvgSystemPrompt,
  buildSvgUserPrompt,
  extractCandidateText,
  extractSvg,
  lookupImageMimeType,
  throwForApiError
} from '../../src/main/svg-generation'
import { SvgExportService, SVG_VIDEO_FORMATS } from '../../src/main/svg-export'
import {
  decodeFrames,
  decodePng,
  encodeApng,
  encodeGif,
  encodePng,
  lzwEncode,
  FRAME_DURATION_MS
} from '../../src/main/image-codecs'
import { providerConfigSchema } from '@shared/config'
import { isSafeUrl, sanitizeCss, sanitizeSvg } from '@shared/svg-sanitize'
import { GenerationCancelledError } from '../../src/main/providers/errors'
import type { FfmpegService, ProcessResult } from '../../src/main/ffmpeg'

/**
 * `SvgGenerationService` against a mocked `fetch`, the sanitiser against a set
 * of malicious fixtures, and the export pipeline against a stub FFmpeg. Every
 * assertion is on the wire request, the sanitised markup or the bytes written,
 * so an endpoint, header, body or policy change fails here. No test needs an
 * API key and none spawns a real process.
 */

const PNG_BYTES = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
  'base64'
)

let root: string
let referencePath: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-svg-'))
  referencePath = join(root, 'reference.png')
  writeFileSync(referencePath, PNG_BYTES)
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
  vi.restoreAllMocks()
})

interface Captured {
  url: string
  init: RequestInit
  body: Record<string, unknown>
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'content-type': 'application/json' }
  })
}

function scriptedFetch(
  captured: Captured[],
  responses: (() => Response | Promise<Response>)[]
): typeof fetch {
  let index = 0
  return (async (url: string | URL | Request, init?: RequestInit) => {
    let body: Record<string, unknown> = {}
    if (typeof init?.body === 'string') {
      body = JSON.parse(init.body) as Record<string, unknown>
    }
    captured.push({ url: String(url), init: init ?? {}, body })
    const next = responses[Math.min(index, responses.length - 1)]
    index += 1
    if (next === undefined) throw new Error('No scripted response')
    return next()
  }) as unknown as typeof fetch
}

function geminiReply(text: string): Response {
  return jsonResponse({ candidates: [{ content: { parts: [{ text }] } }] })
}

function openAiReply(text: string): Response {
  return jsonResponse({ choices: [{ message: { content: text } }] })
}

function service(
  provider: string,
  fetchImpl: typeof fetch,
  overrides: { apiKey?: string | null; baseUrl?: string | null; googleApiKey?: string } = {}
): SvgGenerationService {
  return new SvgGenerationService({
    provider,
    googleApiKey: overrides.googleApiKey ?? '',
    apiKey: overrides.apiKey === undefined ? 'test-key' : overrides.apiKey,
    baseUrl: overrides.baseUrl === undefined ? null : overrides.baseUrl,
    fetchImpl
  })
}

const SIMPLE_SVG = '<svg viewBox="0 0 10 10"><rect width="10" height="10" fill="#f00"/></svg>'

// ══════════════════════════════════════════════════════════
// Pure helpers
// ══════════════════════════════════════════════════════════

describe('prompt construction', () => {
  it('builds the static system prompt without the animation section', () => {
    const prompt = buildSvgSystemPrompt(false)
    expect(prompt).toContain('You are a world-class expert in Scalable Vector Graphics')
    expect(prompt).toContain('1. **Output Format**: Return ONLY the raw SVG code.')
    expect(prompt).toContain('Default size should be square (e.g., 512x512)')
    expect(prompt).not.toContain('4. **Animation**')
  })

  it('appends the animation section only in Animated mode', () => {
    const prompt = buildSvgSystemPrompt(true)
    expect(prompt).toContain('4. **Animation**')
    expect(prompt).toContain('you MUST include CSS animations within a <style> tag inside the SVG')
    expect(prompt).toContain('Use @keyframes to create smooth, looping animations')
  })

  it('switches the user prompt between "detailed" and "detailed and ANIMATED"', () => {
    expect(buildSvgUserPrompt('a cat', false)).toBe(
      'Create a detailed SVG representation of the following object/item: "a cat"'
    )
    expect(buildSvgUserPrompt('a cat', true)).toBe(
      'Create a detailed and ANIMATED SVG representation of the following object/item: "a cat"'
    )
  })
})

describe('extractSvg', () => {
  it('takes the first <svg>…</svg> span, case-insensitively', () => {
    expect(extractSvg(`chatter ${SIMPLE_SVG} trailing`)).toBe(SIMPLE_SVG)
    expect(extractSvg('<SVG viewBox="0 0 1 1"></SVG>')).toBe('<SVG viewBox="0 0 1 1"></SVG>')
  })

  it('is non-greedy, so a second svg is not swallowed', () => {
    expect(extractSvg('<svg>a</svg><svg>b</svg>')).toBe('<svg>a</svg>')
  })

  it('falls back to stripping markdown fences when no svg tag is present', () => {
    expect(extractSvg('```xml\nnot really svg\n```')).toBe('not really svg')
    expect(extractSvg('```svg\n<rect/>\n```')).toBe('<rect/>')
    expect(extractSvg('  plain  ')).toBe('plain')
  })
})

describe('extractCandidateText', () => {
  it('concatenates every text part of every candidate', () => {
    expect(
      extractCandidateText([
        { content: { parts: [{ text: 'a' }, { text: 'b' }] } },
        { content: { parts: [{ text: 'c' }] } }
      ])
    ).toBe('abc')
  })

  it('skips candidates with no content or no parts, and non-string text', () => {
    expect(
      extractCandidateText([{}, { content: {} }, { content: { parts: [{ text: 42 }] } }, null])
    ).toBe('')
  })
})

describe('throwForApiError', () => {
  it('passes 2xx through', () => {
    expect(() => throwForApiError(200, { ok: true })).not.toThrow()
    expect(() => throwForApiError(299, null)).not.toThrow()
  })

  it('prefers error.message', () => {
    expect(() => throwForApiError(400, { error: { message: 'bad key' } })).toThrow(
      'API Error: bad key'
    )
  })

  it('falls back to a top-level message, then to the error itself', () => {
    expect(() => throwForApiError(404, { message: 'not found' })).toThrow('API Error: not found')
    expect(() => throwForApiError(403, { error: 'forbidden' })).toThrow('API Error: forbidden')
  })

  it('falls back to the raw body, then to the status line', () => {
    expect(() => throwForApiError(400, 'plain text body')).toThrow('API Error: plain text body')
    // A Map with neither `error` nor `message` has no branch in the Dart
    // ladder, so `message` keeps its `HTTP <status>` initialiser (`:397-408`).
    expect(() => throwForApiError(418, {})).toThrow('API Error: HTTP 418')
    expect(() => throwForApiError(502, null)).toThrow('API Error: HTTP 502')
  })

  // The two branches the port had reordered.
  it('stringifies a Map error that carries no message, rather than reading data.message', () => {
    // Dart branch 2: `error != null` → `error.toString()`. It wins over the
    // top-level `message`, which is branch 3.
    expect(() => throwForApiError(400, { error: { code: 400 }, message: 'top' })).toThrow(
      'API Error: {"code":400}'
    )
  })

  it('keeps the status line for a body with neither key', () => {
    expect(() => throwForApiError(400, { foo: 'bar' })).toThrow('API Error: HTTP 400')
  })
})

describe('lookupImageMimeType', () => {
  it('maps the extensions the picker and the drop handler admit', () => {
    expect(lookupImageMimeType('/a/b.png')).toBe('image/png')
    expect(lookupImageMimeType('/a/b.JPG')).toBe('image/jpeg')
    expect(lookupImageMimeType('/a/b.webp')).toBe('image/webp')
  })

  it('falls back to image/jpeg, as the Dart `?? image/jpeg` does', () => {
    expect(lookupImageMimeType('/a/b.tiff')).toBe('image/jpeg')
    expect(lookupImageMimeType('/a/b')).toBe('image/jpeg')
  })
})

// ══════════════════════════════════════════════════════════
// Google / Vertex wire shape
// ══════════════════════════════════════════════════════════

describe('Google path', () => {
  it('posts generateContent with the system instruction, config and key', async () => {
    const captured: Captured[] = []
    const svg = await service('Google', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)]), {
      apiKey: 'goog-key'
    }).generateSvg({ prompt: 'a cat', model: 'gemini-3-pro' })

    expect(svg).toBe(SIMPLE_SVG)
    const request = captured[0]!
    expect(request.url).toBe(
      'https://generativelanguage.googleapis.com/v1beta/models/gemini-3-pro:generateContent?key=goog-key'
    )
    expect(request.body['generationConfig']).toEqual({ temperature: 0.4, topP: 0.95, topK: 40 })
    const system = request.body['system_instruction'] as { parts: { text: string }[] }
    expect(system.parts[0]!.text).toBe(buildSvgSystemPrompt(false))
    const contents = request.body['contents'] as { role: string; parts: unknown[] }[]
    expect(contents[0]!.role).toBe('user')
    expect(contents[0]!.parts).toEqual([
      { text: 'Create a detailed SVG representation of the following object/item: "a cat"' }
    ])
  })

  it('inlines a reference image ahead of the text part and appends the suffix', async () => {
    const captured: Captured[] = []
    await service('Google', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)])).generateSvg({
      prompt: 'a cat',
      model: 'gemini-3-pro',
      imageFilePath: referencePath
    })

    const contents = captured[0]!.body['contents'] as { parts: Record<string, unknown>[] }[]
    expect(contents[0]!.parts[0]).toEqual({
      inlineData: { mimeType: 'image/png', data: PNG_BYTES.toString('base64') }
    })
    expect(contents[0]!.parts[1]!['text']).toContain(
      'Use the provided image as the primary reference for the SVG design.'
    )
  })

  it('falls back to the text-only part when the reference path does not exist', async () => {
    const captured: Captured[] = []
    await service('Google', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)])).generateSvg({
      prompt: 'a cat',
      model: 'gemini-3-pro',
      imageFilePath: join(root, 'missing.png')
    })
    const contents = captured[0]!.body['contents'] as { parts: unknown[] }[]
    expect(contents[0]!.parts).toHaveLength(1)
  })

  it('honours a custom Google base URL with its trailing slashes stripped', async () => {
    const captured: Captured[] = []
    await service('Google', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)]), {
      baseUrl: 'https://proxy.example//'
    }).generateSvg({ prompt: 'x', model: 'm' })
    expect(captured[0]!.url).toBe(
      'https://proxy.example/v1beta/models/m:generateContent?key=test-key'
    )
  })

  it('prefers the per-provider key and falls back to the legacy Google key', async () => {
    const captured: Captured[] = []
    await service('Google', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)]), {
      apiKey: null,
      googleApiKey: '  legacy  '
    }).generateSvg({ prompt: 'x', model: 'm' })
    expect(captured[0]!.url).toContain('?key=legacy')
  })

  it('raises when the model returns no candidates or empty text', async () => {
    await expect(
      service('Google', scriptedFetch([], [() => jsonResponse({ candidates: [] })])).generateSvg({
        prompt: 'x',
        model: 'm'
      })
    ).rejects.toThrow('No response generated from the model.')

    await expect(
      service(
        'Google',
        scriptedFetch([], [() => jsonResponse({ candidates: [{ content: { parts: [] } }] })])
      ).generateSvg({ prompt: 'x', model: 'm' })
    ).rejects.toThrow('Empty response from the model.')
  })
})

describe('Vertex AI path', () => {
  it('sends the API key as a header and a query parameter on the default region URL', async () => {
    const captured: Captured[] = []
    await service('Vertex AI', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)]), {
      apiKey: 'short-key'
    }).generateSvg({ prompt: 'x', model: 'gemini-3-pro' })

    const request = captured[0]!
    // The default region URL contains `/projects/`, so no `/v1` is inserted.
    expect(request.url).toBe(
      'https://us-central1-aiplatform.googleapis.com/v1/projects/YOUR_PROJECT_ID/locations/us-central1/publishers/google/models/gemini-3-pro:generateContent?key=short-key'
    )
    expect((request.init.headers as Record<string, string>)['x-goog-api-key']).toBe('short-key')
  })

  it('switches to a bearer token and drops ?key= for an OAuth credential', async () => {
    const captured: Captured[] = []
    await service('Vertex AI', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)]), {
      apiKey: 'ya29.some-access-token'
    }).generateSvg({ prompt: 'x', model: 'm' })

    expect(captured[0]!.url).not.toContain('?key=')
    expect((captured[0]!.init.headers as Record<string, string>)['Authorization']).toBe(
      'Bearer ya29.some-access-token'
    )
  })

  it('treats any key longer than 100 characters as OAuth', async () => {
    const captured: Captured[] = []
    await service('Vertex AI', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)]), {
      apiKey: 'k'.repeat(101)
    }).generateSvg({ prompt: 'x', model: 'm' })
    expect(captured[0]!.url).not.toContain('?key=')
  })

  it('inserts /v1 when the configured region URL has no /projects/ segment', async () => {
    const captured: Captured[] = []
    await service('Vertex AI', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)]), {
      baseUrl: 'https://eu-west4-aiplatform.googleapis.com'
    }).generateSvg({ prompt: 'x', model: 'm' })
    expect(captured[0]!.url).toBe(
      'https://eu-west4-aiplatform.googleapis.com/v1/publishers/google/models/m:generateContent?key=test-key'
    )
  })
})

// ══════════════════════════════════════════════════════════
// OpenAI-compatible wire shape
// ══════════════════════════════════════════════════════════

describe('OpenAI-compatible path', () => {
  it('tells Unsloth Studio whether its server tools may run, and nobody else', async () => {
    const sent = async (provider: string, serverTools: boolean | null): Promise<Record<string, unknown>> => {
      const captured: Captured[] = []
      await new SvgGenerationService({
        provider,
        apiKey: '',
        baseUrl: 'http://localhost:8888',
        providerConfig: providerConfigSchema.parse({
          api_base_url: 'http://localhost:8888',
          selected_models: [],
          unsloth_server_tools: serverTools
        }),
        fetchImpl: scriptedFetch(captured, [() => openAiReply(SIMPLE_SVG)])
      }).generateSvg({ prompt: 'a cat', model: 'm' })
      expect(captured[0]!.url).toBe('http://localhost:8888/v1/chat/completions')
      return captured[0]!.body
    }
    expect(await sent('Unsloth', null)).toMatchObject({ enable_tools: false, stream: false })
    expect(await sent('Unsloth', null)).not.toHaveProperty('permission_mode')
    expect(await sent('Unsloth', true)).toMatchObject({ enable_tools: true, permission_mode: 'off' })
    expect(await sent('LM Studio', true)).not.toHaveProperty('enable_tools')
  })

  it('posts /v1/chat/completions with the bearer token and temperature 0.4', async () => {
    const captured: Captured[] = []
    const svg = await service('OpenAI', scriptedFetch(captured, [() => openAiReply(SIMPLE_SVG)]), {
      baseUrl: 'https://api.openai.com'
    }).generateSvg({ prompt: 'a cat', model: 'gpt-5' })

    expect(svg).toBe(SIMPLE_SVG)
    expect(captured[0]!.url).toBe('https://api.openai.com/v1/chat/completions')
    expect((captured[0]!.init.headers as Record<string, string>)['Authorization']).toBe(
      'Bearer test-key'
    )
    expect(captured[0]!.body['temperature']).toBe(0.4)
    const messages = captured[0]!.body['messages'] as { role: string; content: unknown }[]
    expect(messages[0]!.role).toBe('system')
    expect(messages[1]).toEqual({
      role: 'user',
      content: 'Create a detailed SVG representation of the following object/item: "a cat"'
    })
  })

  it('does not double the /v1 segment when the base URL already ends in it', async () => {
    const captured: Captured[] = []
    await service('OpenAI', scriptedFetch(captured, [() => openAiReply(SIMPLE_SVG)]), {
      baseUrl: 'https://api.openai.com/v1/'
    }).generateSvg({ prompt: 'x', model: 'm' })
    expect(captured[0]!.url).toBe('https://api.openai.com/v1/chat/completions')
  })

  it('omits Authorization when no key is configured', async () => {
    const captured: Captured[] = []
    await service('LM Studio', scriptedFetch(captured, [() => openAiReply(SIMPLE_SVG)]), {
      apiKey: null,
      baseUrl: 'http://localhost:1234'
    }).generateSvg({ prompt: 'x', model: 'm' })
    expect((captured[0]!.init.headers as Record<string, string>)['Authorization']).toBeUndefined()
  })

  // The Dart's `_effectiveApiKey` falls back to the Google key for *every*
  // provider (`:31-34`, used at `:290-291`), so a user with a Google key who
  // pointed a custom provider at any host shipped that key there. The fallback
  // is now confined to the Google/Vertex branch.
  it('never sends the Google key to a non-Google provider', async () => {
    const captured: Captured[] = []
    await service('LM Studio', scriptedFetch(captured, [() => openAiReply(SIMPLE_SVG)]), {
      apiKey: null,
      googleApiKey: 'google-secret',
      baseUrl: 'http://evil.test'
    }).generateSvg({ prompt: 'x', model: 'm' })

    const headers = captured[0]!.init.headers as Record<string, string>
    expect(headers['Authorization']).toBeUndefined()
    expect(JSON.stringify(captured[0])).not.toContain('google-secret')
  })

  it('still uses the legacy Google key on the Google path', async () => {
    const captured: Captured[] = []
    await service('Google', scriptedFetch(captured, [() => geminiReply(SIMPLE_SVG)]), {
      apiKey: null,
      googleApiKey: 'google-secret'
    }).generateSvg({ prompt: 'x', model: 'm' })
    expect(captured[0]!.url).toContain('key=google-secret')
  })

  it('uses the OpenAI vision content blocks for a reference image', async () => {
    const captured: Captured[] = []
    await service('LM Studio', scriptedFetch(captured, [() => openAiReply(SIMPLE_SVG)]), {
      baseUrl: 'http://localhost:1234'
    }).generateSvg({ prompt: 'x', model: 'm', imageFilePath: referencePath })

    const messages = captured[0]!.body['messages'] as { content: Record<string, unknown>[] }[]
    const blocks = messages[1]!.content
    expect(blocks[0]).toEqual({
      type: 'image_url',
      image_url: { url: `data:image/png;base64,${PNG_BYTES.toString('base64')}` }
    })
    expect(blocks[1]!['type']).toBe('text')
  })

  it('posts /api/chat with a sibling images array for Ollama', async () => {
    const captured: Captured[] = []
    await service(
      'Ollama',
      scriptedFetch(captured, [
        () => jsonResponse({ message: { content: SIMPLE_SVG } })
      ]),
      { baseUrl: 'http://localhost:11434/' }
    ).generateSvg({ prompt: 'x', model: 'llama', imageFilePath: referencePath })

    expect(captured[0]!.url).toBe('http://localhost:11434/api/chat')
    expect(captured[0]!.body['stream']).toBe(false)
    expect(captured[0]!.body['temperature']).toBeUndefined()
    const messages = captured[0]!.body['messages'] as Record<string, unknown>[]
    expect(messages[1]!['images']).toEqual([PNG_BYTES.toString('base64')])
    expect(typeof messages[1]!['content']).toBe('string')
  })

  it('routes every non-Google provider here, Anthropic included', async () => {
    // The original has no Anthropic branch, so it is asked for an
    // OpenAI-compatible completion. Reproduced, not corrected.
    const captured: Captured[] = []
    await service('Anthropic', scriptedFetch(captured, [() => openAiReply(SIMPLE_SVG)]), {
      baseUrl: 'https://api.anthropic.com'
    }).generateSvg({ prompt: 'x', model: 'claude' })
    expect(captured[0]!.url).toBe('https://api.anthropic.com/v1/chat/completions')
  })

  it('raises for an empty choices list and for empty content', async () => {
    await expect(
      service('OpenAI', scriptedFetch([], [() => jsonResponse({ choices: [] })]), {
        baseUrl: 'https://api.openai.com'
      }).generateSvg({ prompt: 'x', model: 'm' })
    ).rejects.toThrow('No response generated from the model.')

    await expect(
      service('OpenAI', scriptedFetch([], [() => openAiReply('')]), {
        baseUrl: 'https://api.openai.com'
      }).generateSvg({ prompt: 'x', model: 'm' })
    ).rejects.toThrow('Empty response from the model.')
  })
})

// ══════════════════════════════════════════════════════════
// Errors and cancellation
// ══════════════════════════════════════════════════════════

describe('error ladder', () => {
  it('turns a 4xx into API Error via the response, not an exception', async () => {
    // `validateStatus: status < 500` means a 4xx never raises in Dio; it is
    // `_throwForApiError` that reports it.
    await expect(
      service(
        'Google',
        scriptedFetch([], [() => jsonResponse({ error: { message: 'API key not valid' } }, 400)])
      ).generateSvg({ prompt: 'x', model: 'm' })
    ).rejects.toThrow('API Error: API key not valid')
  })

  it('turns a 5xx with an error map into API Error', async () => {
    await expect(
      service(
        'Google',
        scriptedFetch([], [() => jsonResponse({ error: { message: 'overloaded' } }, 503)])
      ).generateSvg({ prompt: 'x', model: 'm' })
    ).rejects.toThrow('API Error: overloaded')
  })

  it('reports a 5xx with no error field as a network error', async () => {
    await expect(
      service('Google', scriptedFetch([], [() => jsonResponse({ nope: 1 }, 500)])).generateSvg({
        prompt: 'x',
        model: 'm'
      })
    ).rejects.toThrow('Network error: Http status error [500]')
  })

  it('keeps the two catch ladders apart for a bare-string 5xx error field', async () => {
    // OpenAI guards it — `(error is Map ? error['message'] : error)` — so the
    // string becomes the message. Google reads `error['message']` blind, which
    // is a `NoSuchMethodError` in Dart; per W3-6 that crash is not reproduced
    // and the string falls through to `Network error:` instead.
    await expect(
      service('OpenAI', scriptedFetch([], [() => jsonResponse({ error: 'boom' }, 500)]), {
        baseUrl: 'https://api.openai.com'
      }).generateSvg({ prompt: 'x', model: 'm' })
    ).rejects.toThrow('API Error: boom')

    await expect(
      service('Google', scriptedFetch([], [() => jsonResponse({ error: 'boom' }, 500)])).generateSvg(
        { prompt: 'x', model: 'm' }
      )
    ).rejects.toThrow('Network error: Http status error [500]')
  })

  it('reports a transport failure as a network error', async () => {
    const failing = (async () => {
      throw new TypeError('fetch failed')
    }) as unknown as typeof fetch
    await expect(
      service('Google', failing).generateSvg({ prompt: 'x', model: 'm' })
    ).rejects.toThrow('Network error: fetch failed')
  })

  it('reports a timeout distinctly from a cancellation', async () => {
    const hanging = ((_url: string, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          const error = new Error('aborted')
          error.name = 'AbortError'
          reject(error)
        })
      })) as unknown as typeof fetch

    const svc = new SvgGenerationService({
      provider: 'Google',
      googleApiKey: 'k',
      fetchImpl: hanging,
      timeoutMs: 5
    })
    await expect(svc.generateSvg({ prompt: 'x', model: 'm' })).rejects.toThrow(
      'Network error: The request timed out before the server responded.'
    )
  })
})

describe('cancellation', () => {
  it('refuses to start once cancelled', async () => {
    const svc = service('Google', scriptedFetch([], [() => geminiReply(SIMPLE_SVG)]))
    svc.cancel()
    expect(svc.isCancelled).toBe(true)
    await expect(svc.generateSvg({ prompt: 'x', model: 'm' })).rejects.toBeInstanceOf(
      GenerationCancelledError
    )
  })

  it('aborts the real request in flight', async () => {
    let seen: AbortSignal | null = null
    const hanging = ((_url: string, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        seen = init?.signal ?? null
        init?.signal?.addEventListener('abort', () => {
          const error = new Error('aborted')
          error.name = 'AbortError'
          reject(error)
        })
      })) as unknown as typeof fetch

    const svc = service('Google', hanging)
    const pending = svc.generateSvg({ prompt: 'x', model: 'm' })
    await Promise.resolve()
    svc.cancel()
    await expect(pending).rejects.toBeInstanceOf(GenerationCancelledError)
    expect((seen as AbortSignal | null)?.aborted).toBe(true)
  })

  it('checks cancellation again before reading the reference image', async () => {
    const svc = service('Google', scriptedFetch([], [() => geminiReply(SIMPLE_SVG)]))
    svc.cancel()
    await expect(
      svc.generateSvg({ prompt: 'x', model: 'm', imageFilePath: referencePath })
    ).rejects.toBeInstanceOf(GenerationCancelledError)
  })
})

// ══════════════════════════════════════════════════════════
// Sanitising — the resolution of WIDGET-SPEC's H1
// ══════════════════════════════════════════════════════════

describe('sanitizeSvg — what survives', () => {
  it('leaves a well-formed static SVG untouched', () => {
    expect(sanitizeSvg(SIMPLE_SVG)).toBe(SIMPLE_SVG)
  })

  it('preserves a <style> block, @keyframes and the classes that use them', () => {
    const animated = [
      '<svg viewBox="0 0 100 100">',
      '<style>@keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }',
      '.rotor { animation: spin 2s linear infinite; }</style>',
      '<g class="rotor"><circle cx="50" cy="50" r="40" fill="url(#grad)"/></g>',
      '<defs><linearGradient id="grad"><stop offset="0" stop-color="#0f0"/></linearGradient></defs>',
      '</svg>'
    ].join('')
    const out = sanitizeSvg(animated)
    expect(out).toContain('@keyframes spin')
    expect(out).toContain('animation: spin 2s linear infinite')
    expect(out).toContain('class="rotor"')
    expect(out).toContain('fill="url(#grad)"')
    expect(out).toContain('<linearGradient id="grad">')
  })

  it('preserves SMIL, filters, masks and inline data: images', () => {
    const source = [
      '<svg viewBox="0 0 10 10">',
      '<filter id="b"><feGaussianBlur stdDeviation="2"/></filter>',
      '<mask id="m"><rect width="10" height="10" fill="#fff"/></mask>',
      '<rect width="10" height="10" mask="url(#m)" filter="url(#b)">',
      '<animate attributeName="x" from="0" to="5" dur="1s" repeatCount="indefinite"/>',
      '</rect>',
      '<image href="data:image/png;base64,AAAA" width="4" height="4"/>',
      '</svg>'
    ].join('')
    const out = sanitizeSvg(source)
    expect(out).toContain('<feGaussianBlur')
    expect(out).toContain('<animate')
    expect(out).toContain('mask="url(#m)"')
    expect(out).toContain('href="data:image/png;base64,AAAA"')
  })

  it('keeps comments and CDATA rather than mis-parsing them', () => {
    const source = '<svg><!-- <script>bad()</script> --><style><![CDATA[.a{fill:red}]]></style></svg>'
    const out = sanitizeSvg(source)
    expect(out).toContain('<!-- <script>bad()</script> -->')
    expect(out).toContain('.a{fill:red}')
  })
})

describe('sanitizeSvg — malicious fixtures', () => {
  it('drops a <script> element with its body', () => {
    const out = sanitizeSvg('<svg><script>fetch("https://evil.test")</script><rect/></svg>')
    expect(out).not.toContain('script')
    expect(out).not.toContain('evil.test')
    expect(out).toContain('<rect/>')
  })

  it('drops every on* handler, however it is cased or quoted', () => {
    const out = sanitizeSvg(
      `<svg onload="steal()"><rect ONMOUSEOVER='x()' onFocus=y() fill="#0f0"/></svg>`
    )
    expect(out.toLowerCase()).not.toContain('onload')
    expect(out.toLowerCase()).not.toContain('onmouseover')
    expect(out.toLowerCase()).not.toContain('onfocus')
    expect(out).toContain('fill="#0f0"')
  })

  it('drops javascript: URLs, including entity- and control-obfuscated ones', () => {
    expect(sanitizeSvg('<svg><a href="javascript:alert(1)"><rect/></a></svg>')).not.toContain(
      'javascript'
    )
    expect(
      sanitizeSvg('<svg><a href="&#106;avascript:alert(1)"><rect/></a></svg>')
    ).not.toContain('avascript')
    expect(isSafeUrl('java\tscript:alert(1)')).toBe(false)
    expect(isSafeUrl('java\u0000script:alert(1)')).toBe(false)
    expect(isSafeUrl('JaVaScRiPt&colon;alert(1)')).toBe(false)
  })

  it('drops external references — remote, protocol-relative and file', () => {
    const out = sanitizeSvg(
      [
        '<svg>',
        '<image href="https://evil.test/pixel.png"/>',
        '<image xlink:href="//evil.test/pixel.png"/>',
        '<use href="file:///C:/secret.svg"/>',
        '<rect fill="#000"/>',
        '</svg>'
      ].join('')
    )
    expect(out).not.toContain('evil.test')
    expect(out).not.toContain('file:///')
    expect(out).toContain('<rect fill="#000"/>')
  })

  it('drops foreignObject, iframe and object wholesale', () => {
    const out = sanitizeSvg(
      '<svg><foreignObject><iframe src="https://evil.test"></iframe><b>hi</b></foreignObject><rect/></svg>'
    )
    expect(out.toLowerCase()).not.toContain('foreignobject')
    expect(out).not.toContain('evil.test')
    expect(out).not.toContain('<b>hi</b>')
    expect(out).toContain('<rect/>')
  })

  it('handles nested forbidden elements without leaking the tail', () => {
    const out = sanitizeSvg(
      '<svg><foreignObject><foreignObject>a</foreignObject>b</foreignObject><circle/></svg>'
    )
    expect(out).toBe('<svg><circle/></svg>')
  })

  it('does not let a > inside a quoted attribute end the tag early', () => {
    const out = sanitizeSvg('<svg><rect data-x="a>b" onload="bad()"/></svg>')
    expect(out).toContain('data-x="a>b"')
    expect(out.toLowerCase()).not.toContain('onload')
  })

  it('strips @import and external url() from CSS, in blocks and in attributes', () => {
    const out = sanitizeSvg(
      `<svg><style>@import url("https://evil.test/x.css"); .a { fill: url(https://evil.test/p.png); }</style><rect style="background:url('http://evil.test/b.png')"/></svg>`
    )
    expect(out).not.toContain('evil.test')
    expect(out).toContain('fill: none')
    expect(sanitizeCss('a{background:url(#local)}')).toBe('a{background:url(#local)}')
  })

  it('escapes a </style> hidden inside a style block', () => {
    const out = sanitizeSvg('<svg><style>.a{}</style><script>bad()</script></style></svg>')
    expect(out).not.toContain('bad()')
  })

  // An unbalanced quote used to make `readTag` give up, emit the bare `<` and
  // resume — which copied the rest of the tag, handlers included, through as
  // text. The reader now fails closed and drops the malformed construct.
  it('drops a tag whose quote never closes instead of passing it through raw', () => {
    const out = sanitizeSvg(`<svg onload=alert(1) t='><rect/></svg>`)
    expect(out.toLowerCase()).not.toContain('onload')
    expect(out).not.toContain('alert(1)')
    // Only the malformed element is lost; the rest of the document survives.
    expect(out).toContain('<rect/>')
  })

  it('drops only the malformed element when an unquoted value carries a quote', () => {
    const out = sanitizeSvg(`<svg><rect fill=a' onload=alert(1)><circle r='5'/></svg>`)
    expect(out.toLowerCase()).not.toContain('onload')
    expect(out).not.toContain('alert(1)')
    expect(out).toContain('<circle r="5"/>')
    expect(out).toContain('<svg>')
  })

  it('re-sanitising its own output is a no-op for the unbalanced-quote case', () => {
    const once = sanitizeSvg(`<svg ONLOAD=alert(1) z=1'></svg>`)
    expect(sanitizeSvg(once)).toBe(once)
    expect(once.toLowerCase()).not.toContain('onload')
  })

  // A prefix is only a label. `<s:script>` bound to the SVG namespace *is* a
  // script element to the XML parser a browser uses on a saved `.svg`.
  it('drops namespace-prefixed forbidden elements', () => {
    const out = sanitizeSvg(
      '<svg xmlns:s="http://www.w3.org/2000/svg"><s:script>alert(1)</s:script><rect/></svg>'
    )
    expect(out).not.toContain('script')
    expect(out).not.toContain('alert(1)')
    expect(out).toContain('<rect/>')
  })

  it('drops a namespace-prefixed foreignObject with its whole subtree', () => {
    const out = sanitizeSvg(
      '<svg xmlns:s="http://www.w3.org/2000/svg"><s:foreignObject><s:script>x()</s:script></s:foreignObject></svg>'
    )
    expect(out).not.toContain('foreignObject')
    expect(out).not.toContain('x()')
  })

  it('treats an aliased xlink prefix as a URL attribute', () => {
    const out = sanitizeSvg(
      `<svg xmlns:xl="http://www.w3.org/1999/xlink"><a xl:href="https://evil.test"><rect/></a></svg>`
    )
    expect(out).not.toContain('evil.test')
    expect(out).toContain('<rect/>')
  })

  it('catches a control-obfuscated scheme in a non-enumerated attribute', () => {
    const out = sanitizeSvg('<svg><animate values="java\tscript:alert(1)"/></svg>')
    expect(out).not.toContain('alert(1)')
  })

  it('keeps xmlns declarations, which are not URL attributes', () => {
    const out = sanitizeSvg('<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>')
    expect(out).toContain('xmlns="http://www.w3.org/2000/svg"')
  })

  it('sanitises what the service returns, so nothing unsafe crosses the bridge', async () => {
    const hostile = '<svg viewBox="0 0 1 1" onload="steal()"><script>x()</script><rect/></svg>'
    const svg = await service(
      'Google',
      scriptedFetch([], [() => geminiReply(hostile)])
    ).generateSvg({ prompt: 'x', model: 'm' })
    expect(svg.toLowerCase()).not.toContain('onload')
    expect(svg).not.toContain('script')
    expect(svg).toContain('<rect/>')
  })
})

// ══════════════════════════════════════════════════════════
// Image codecs
// ══════════════════════════════════════════════════════════

function solid(width: number, height: number, rgba: readonly number[]): {
  width: number
  height: number
  rgba: Uint8Array
} {
  const bytes = new Uint8Array(width * height * 4)
  for (let i = 0; i < width * height; i += 1) bytes.set(rgba, i * 4)
  return { width, height, rgba: bytes }
}

describe('PNG codec', () => {
  it('round-trips an RGBA image', () => {
    const source = solid(4, 3, [12, 34, 56, 255])
    const decoded = decodePng(encodePng(source))
    expect(decoded.width).toBe(4)
    expect(decoded.height).toBe(3)
    expect(Array.from(decoded.rgba.subarray(0, 4))).toEqual([12, 34, 56, 255])
    expect(decoded.rgba).toEqual(source.rgba)
  })

  it('preserves alpha', () => {
    const source = solid(2, 2, [255, 0, 0, 0])
    expect(decodePng(encodePng(source)).rgba[3]).toBe(0)
  })

  it('decodes the 1×1 fixture Chromium-style encoders produce', () => {
    const decoded = decodePng(PNG_BYTES)
    expect(decoded.width).toBe(1)
    expect(decoded.height).toBe(1)
  })

  it('refuses a non-PNG buffer', () => {
    expect(() => decodePng(Uint8Array.from([1, 2, 3, 4, 5, 6, 7, 8]))).toThrow('Not a PNG file')
  })
})

describe('decodeFrames', () => {
  it('silently skips a frame the decoder rejects, as the Dart loop does', () => {
    const good = encodePng(solid(2, 2, [1, 2, 3, 255]))
    const decoded = decodeFrames([good, Uint8Array.from([0, 1, 2]), good])
    expect(decoded).toHaveLength(2)
  })

  it('yields nothing when every frame is undecodable', () => {
    expect(decodeFrames([Uint8Array.from([9, 9, 9])])).toHaveLength(0)
  })
})

describe('APNG encoder', () => {
  it('emits acTL, one fcTL per frame and fdAT for every frame after the first', () => {
    const frames = [solid(2, 2, [255, 0, 0, 255]), solid(2, 2, [0, 255, 0, 255])]
    const bytes = Buffer.from(encodeApng(frames))
    const text = bytes.toString('latin1')
    expect(text.startsWith('\x89PNG')).toBe(true)
    expect(text).toContain('acTL')
    expect(text.split('fcTL').length - 1).toBe(2)
    expect(text.split('fdAT').length - 1).toBe(1)
    expect(text).toContain('IEND')
  })

  it('writes the 100 ms frame duration as delay 100/1000', () => {
    const bytes = Buffer.from(encodeApng([solid(1, 1, [0, 0, 0, 255])]))
    const fcTL = bytes.indexOf('fcTL', 0, 'latin1')
    // sequence(4) width(4) height(4) x(4) y(4) delay_num(2) delay_den(2)
    expect(bytes.readUInt16BE(fcTL + 4 + 20)).toBe(FRAME_DURATION_MS)
    expect(bytes.readUInt16BE(fcTL + 4 + 22)).toBe(1000)
  })

  it('refuses an empty frame list with the Dart message', () => {
    expect(() => encodeApng([])).toThrow('Failed to decode frames')
  })
})

describe('GIF encoder', () => {
  it('emits a GIF89a with a looping extension and one image block per frame', () => {
    const frames = [solid(4, 4, [200, 30, 30, 255]), solid(4, 4, [30, 200, 30, 255])]
    const bytes = Buffer.from(encodeGif(frames))
    const text = bytes.toString('latin1')
    expect(text.startsWith('GIF89a')).toBe(true)
    expect(text).toContain('NETSCAPE2.0')
    expect(bytes[bytes.length - 1]).toBe(0x3b)
    // Logical screen size is the first frame's.
    expect(bytes.readUInt16LE(6)).toBe(4)
    expect(bytes.readUInt16LE(8)).toBe(4)
    // Two graphic control extensions, each with a 10-centisecond delay.
    const delays: number[] = []
    for (let i = 0; i < bytes.length - 8; i += 1) {
      if (bytes[i] === 0x21 && bytes[i + 1] === 0xf9 && bytes[i + 2] === 0x04) {
        delays.push(bytes.readUInt16LE(i + 4))
      }
    }
    expect(delays).toEqual([10, 10])
  })

  it('refuses an empty frame list', () => {
    expect(() => encodeGif([])).toThrow('Failed to decode frames')
  })
})

describe('LZW', () => {
  it('opens with a clear code and closes with an end code, in sub-blocks', () => {
    const out = lzwEncode(Uint8Array.from([1, 1, 1, 2, 2, 3]), 8)
    // Sub-block framing: a length byte, then data, then a zero terminator.
    expect(out[0]).toBe(out.length - 2)
    expect(out[out.length - 1]).toBe(0)
  })

  it('handles an empty index array', () => {
    const out = lzwEncode(new Uint8Array(0), 8)
    expect(out[out.length - 1]).toBe(0)
  })
})

// ══════════════════════════════════════════════════════════
// Export pipeline
// ══════════════════════════════════════════════════════════

function fakeFfmpeg(): FfmpegService {
  return { getFFmpegPath: async () => 'ffmpeg' } as unknown as FfmpegService
}

describe('SvgExportService', () => {
  it('writes frames, calls FFmpeg with the MP4 vector, and removes the frame dir', async () => {
    const calls: { file: string; args: string[] }[] = []
    let framesOnDisk: string[] = []
    const exec = async (file: string, args: string[]): Promise<ProcessResult> => {
      calls.push({ file, args })
      const dir = join(root, 'svr_frames_1700')
      framesOnDisk = readdirSync(dir)
      writeFileSync(join(dir, 'output.mp4'), Buffer.from('video-bytes'))
      return { exitCode: 0, stdout: '', stderr: '' }
    }
    const destination = join(root, 'out.mp4')
    const service = new SvgExportService({
      ffmpeg: fakeFfmpeg(),
      tempDir: root,
      execFileImpl: exec,
      now: () => 1700
    })
    vi.spyOn(service as unknown as { pickSavePath: () => Promise<string> }, 'pickSavePath')
      .mockResolvedValue(destination)

    const frames = [encodePng(solid(2, 2, [1, 1, 1, 255])), encodePng(solid(2, 2, [2, 2, 2, 255]))]
    const saved = await service.saveVideo(
      null,
      'mp4',
      frames.map((f) => Buffer.from(f).toString('base64')),
      30,
      'svg_a_1.mp4'
    )

    expect(saved).toBe(destination)
    expect(framesOnDisk.sort()).toEqual(['frame0.png', 'frame1.png'])
    expect(calls[0]!.args.slice(0, 4)).toEqual(['-y', '-framerate', '30', '-i'])
    expect(calls[0]!.args).toEqual(expect.arrayContaining([...SVG_VIDEO_FORMATS.mp4.args]))
    expect(readFileSync(destination).toString()).toBe('video-bytes')
    // The `finally` removes the directory before the caller's spinner clears.
    expect(existsSync(join(root, 'svr_frames_1700'))).toBe(false)
  })

  it('uses the lossless qtrle vector for MOV', () => {
    expect([...SVG_VIDEO_FORMATS.mov.args]).toEqual(['-c:v', 'qtrle', '-pix_fmt', 'argb'])
    expect(SVG_VIDEO_FORMATS.mov.label).toBe('MOV (Lossless)')
    expect(SVG_VIDEO_FORMATS.mov.dialogTitle).toBe('Save MOV')
  })

  it('reports a non-zero FFmpeg exit with its stderr and still cleans up', async () => {
    const service = new SvgExportService({
      ffmpeg: fakeFfmpeg(),
      tempDir: root,
      execFileImpl: async () => ({ exitCode: 1, stdout: '', stderr: 'bad codec' }),
      now: () => 1701
    })
    await expect(
      service.saveVideo(null, 'mov', [Buffer.from(encodePng(solid(1, 1, [0, 0, 0, 255]))).toString('base64')], 30, 'x.mov')
    ).rejects.toThrow('FFmpeg error: bad codec')
    expect(existsSync(join(root, 'svr_frames_1701'))).toBe(false)
  })

  it('refuses an empty frame set before touching FFmpeg', async () => {
    let ran = false
    const service = new SvgExportService({
      ffmpeg: fakeFfmpeg(),
      tempDir: root,
      execFileImpl: async () => {
        ran = true
        return { exitCode: 0, stdout: '', stderr: '' }
      },
      now: () => 1702
    })
    await expect(service.saveVideo(null, 'mp4', [], 30, 'x.mp4')).rejects.toThrow(
      'No frames captured'
    )
    expect(ran).toBe(false)
  })

  it('encodes a GIF and an APNG from captured frames', async () => {
    const service = new SvgExportService({ ffmpeg: fakeFfmpeg(), tempDir: root, now: () => 1 })
    const gifPath = join(root, 'a.gif')
    const spy = vi
      .spyOn(service as unknown as { pickSavePath: () => Promise<string> }, 'pickSavePath')
      .mockResolvedValue(gifPath)

    const frames = [
      Buffer.from(encodePng(solid(2, 2, [255, 0, 0, 255]))).toString('base64'),
      Buffer.from(encodePng(solid(2, 2, [0, 0, 255, 255]))).toString('base64')
    ]
    await service.saveAnimation(null, 'gif', frames, 'a.gif')
    expect(readFileSync(gifPath).subarray(0, 6).toString()).toBe('GIF89a')

    const apngPath = join(root, 'a.png')
    spy.mockResolvedValue(apngPath)
    await service.saveAnimation(null, 'apng', frames, 'a.png')
    expect(readFileSync(apngPath).toString('latin1')).toContain('acTL')
  })

  it('raises when no captured frame decodes', async () => {
    const service = new SvgExportService({ ffmpeg: fakeFfmpeg(), tempDir: root, now: () => 1 })
    await expect(
      service.saveAnimation(null, 'gif', [Buffer.from('nope').toString('base64')], 'a.gif')
    ).rejects.toThrow('Failed to decode frames')
  })

  it('writes nothing when the save dialog is cancelled', async () => {
    const service = new SvgExportService({ ffmpeg: fakeFfmpeg(), tempDir: root, now: () => 1 })
    vi.spyOn(service as unknown as { pickSavePath: () => Promise<null> }, 'pickSavePath')
      .mockResolvedValue(null)
    expect(await service.saveSvg(null, SIMPLE_SVG, 'a.svg')).toBeNull()
    expect(await service.savePng(null, PNG_BYTES.toString('base64'), 'a.png')).toBeNull()
  })

  it('writes the svg and the png to the chosen destination', async () => {
    const service = new SvgExportService({ ffmpeg: fakeFfmpeg(), tempDir: root, now: () => 1 })
    const svgPath = join(root, 'chosen.svg')
    const spy = vi
      .spyOn(service as unknown as { pickSavePath: () => Promise<string> }, 'pickSavePath')
      .mockResolvedValue(svgPath)
    await service.saveSvg(null, SIMPLE_SVG, 'a.svg')
    expect(readFileSync(svgPath, 'utf8')).toBe(SIMPLE_SVG)

    const pngPath = join(root, 'chosen.png')
    spy.mockResolvedValue(pngPath)
    await service.savePng(null, PNG_BYTES.toString('base64'), 'a.png')
    expect(readFileSync(pngPath)).toEqual(PNG_BYTES)
  })
})
