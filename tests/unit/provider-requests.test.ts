import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { defaultConfig, providerConfigSchema, type ProviderConfig } from '@shared/config'
import type { Message } from '@shared/models'
import { ApiClient, isLangChainProvider } from '../../src/main/providers/api-client'
import {
  isVertexEndpoint,
  googleContentUrl,
  openAiCompatBaseUrl,
  stripTrailingSlashes,
  vertexContentUrl
} from '../../src/main/providers/urls'
import { formatConnectionError } from '../../src/main/providers/errors'

/**
 * Request shaping and provider dispatch. Every assertion is against the wire
 * request, so a change in endpoint, header or body shape fails here rather than
 * silently in production. No test needs a real API key.
 */

let root: string
let imagePath: string

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-req-'))
  imagePath = join(root, 'shot.png')
  // 1×1 transparent PNG.
  writeFileSync(
    imagePath,
    Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==',
      'base64'
    )
  )
})

afterEach(() => {
  rmSync(root, { recursive: true, force: true })
})

interface Captured {
  url: string
  init: RequestInit
  body: unknown
}

/** A fetch stand-in that records the request and returns an empty SSE stream. */
function recordingFetch(captured: Captured[]): typeof fetch {
  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const body =
      typeof init?.body === 'string' ? (JSON.parse(init.body) as unknown) : init?.body
    captured.push({ url: String(input), init: init ?? {}, body })
    return new Response(new ReadableStream<Uint8Array>({ start: (c) => c.close() }), {
      status: 200
    })
  }) as typeof fetch
}

function cfg(overrides: Partial<ProviderConfig> = {}): ProviderConfig {
  return providerConfigSchema.parse({
    api_base_url: 'https://example.test',
    selected_models: [],
    ...overrides
  })
}

const messages: Message[] = [
  { id: 's', role: 'system', content: 'be terse', displayContent: 'be terse' },
  { id: 'u', role: 'user', content: 'hello', displayContent: 'hello' },
  { id: 'a', role: 'assistant', content: 'raw<think>x</think>', displayContent: 'clean' }
]

async function drain(generator: AsyncGenerator<string>): Promise<void> {
  for await (const _ of generator) {
    // no-op
  }
}

describe('base URL normalisation', () => {
  it('strips every trailing slash', () => {
    expect(stripTrailingSlashes('http://localhost:11434///')).toBe('http://localhost:11434')
    expect(stripTrailingSlashes('  http://x/  ')).toBe('http://x')
  })

  it('appends /v1 only when it is missing', () => {
    expect(openAiCompatBaseUrl('https://api.openai.com')).toBe('https://api.openai.com/v1')
    expect(openAiCompatBaseUrl('https://api.openai.com/v1')).toBe('https://api.openai.com/v1')
    expect(openAiCompatBaseUrl('https://api.openai.com/v1/')).toBe('https://api.openai.com/v1')
  })
})

describe('Google/Vertex URL construction', () => {
  it('uses v1beta for the Gemini Developer API', () => {
    expect(
      googleContentUrl(
        'https://generativelanguage.googleapis.com',
        'gemini-2.5-pro',
        'streamGenerateContent',
        'K'
      )
    ).toBe(
      'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?key=K&alt=sse'
    )
  })

  it('detects the Vertex endpoint', () => {
    expect(isVertexEndpoint('https://us-central1-aiplatform.googleapis.com/v1')).toBe(true)
    expect(isVertexEndpoint('https://generativelanguage.googleapis.com')).toBe(false)
  })

  it('omits the key query param for an OAuth token', () => {
    const oauth = `ya29.${'x'.repeat(10)}`
    const url = vertexContentUrl(
      'https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l',
      'gemini-2.5-pro',
      'streamGenerateContent',
      oauth
    )
    expect(url).toBe(
      'https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/l/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse'
    )
  })
})

describe('LangChain routing', () => {
  it('routes exactly the nine providers the adapter names, and MiniMax', () => {
    const custom = new Set(['My Server'])
    for (const p of [
      'Google',
      'OpenAI',
      'Anthropic',
      'Mistral',
      'OpenRouter',
      'Groq',
      'Together',
      'SwiftRouter',
      'NVIDIA',
      'MiniMax'
    ]) {
      expect(isLangChainProvider(p, custom)).toBe(true)
    }
    for (const p of ['Ollama', 'LM Studio', 'Koboldcpp', 'Free', 'Vertex AI']) {
      expect(isLangChainProvider(p, custom)).toBe(false)
    }
    expect(isLangChainProvider('My Server', custom)).toBe(true)
  })
})

describe('request shaping', () => {
  it('Ollama posts NDJSON chat with keep_alive and raw base64 images', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'Ollama',
      baseUrl: 'http://localhost:11434/',
      providerConfig: cfg({ api_base_url: 'http://localhost:11434' }),
      ollamaKeepAlive: -1,
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'llama3', messages, imagePaths: [imagePath] }))

    const request = captured[0]!
    expect(request.url).toBe('http://localhost:11434/api/chat')
    const body = request.body as Record<string, unknown>
    expect(body['model']).toBe('llama3')
    expect(body['stream']).toBe(true)
    expect(body['keep_alive']).toBe(-1)
    // (idea B4): the agent's context size is the agent's alone; the prompt writer sends none.
    expect(body).not.toHaveProperty('options')
    const sent = body['messages'] as { role: string; content: string; images?: string[] }[]
    // Assistant turns send displayContent, everything else sends content.
    expect(sent.map((m) => m.content)).toEqual(['be terse', 'hello', 'clean'])
    expect(sent[1]?.images).toHaveLength(1)
    expect(sent[1]?.images?.[0]).not.toContain('data:')
  })

  it('LM Studio posts OpenAI chat at /v1 with temperature 0.7', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'LM Studio',
      baseUrl: 'http://localhost:1234',
      providerConfig: cfg(),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'local', messages }))

    expect(captured[0]!.url).toBe('http://localhost:1234/v1/chat/completions')
    expect((captured[0]!.body as Record<string, unknown>)['temperature']).toBe(0.7)
  })

  it('Koboldcpp sends max_tokens -1', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'Koboldcpp',
      baseUrl: 'http://localhost:5001',
      providerConfig: cfg(),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'k', messages }))
    expect((captured[0]!.body as Record<string, unknown>)['max_tokens']).toBe(-1)
  })

  it('Free posts to <base>/chat/completions with no /v1', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'Free',
      baseUrl: 'https://text.pollinations.ai/openai',
      providerConfig: cfg(),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'openai', messages }))
    expect(captured[0]!.url).toBe('https://text.pollinations.ai/openai/chat/completions')
  })

  it('NVIDIA sends its fixed sampling parameters and bearer auth', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'NVIDIA',
      baseUrl: 'https://integrate.api.nvidia.com',
      providerConfig: cfg({ api_key: 'nv-key' }),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'nvidia/x', messages }))

    const request = captured[0]!
    expect(request.url).toBe('https://integrate.api.nvidia.com/v1/chat/completions')
    const body = request.body as Record<string, unknown>
    expect(body['max_tokens']).toBe(8192)
    expect(body['temperature']).toBe(1)
    expect(body['top_p']).toBe(0.95)
    expect(body['chat_template_kwargs']).toBeUndefined()
    const headers = request.init.headers as Record<string, string>
    expect(headers['Authorization']).toBe('Bearer nv-key')
    expect(headers['Accept']).toBe('text/event-stream')
  })

  it('NVIDIA disables thinking mode only for minimax-m3', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'NVIDIA',
      baseUrl: 'https://integrate.api.nvidia.com',
      providerConfig: cfg({ api_key: 'k' }),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'MiniMaxAI/MiniMax-M3', messages }))
    expect((captured[0]!.body as Record<string, unknown>)['chat_template_kwargs']).toEqual({
      thinking_mode: 'disabled'
    })
  })

  it('NVIDIA refuses to send without a key', async () => {
    const client = new ApiClient({
      provider: 'NVIDIA',
      baseUrl: 'https://integrate.api.nvidia.com',
      providerConfig: cfg(),
      fetchImpl: recordingFetch([])
    })
    await expect(drain(client.streamChat({ model: 'x', messages }))).rejects.toThrow(
      'NVIDIA API key is missing. Add it in API Settings.'
    )
  })

  it('OpenAI takes the LangChain-equivalent path with only model + stream', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'OpenAI',
      baseUrl: 'https://api.openai.com',
      providerConfig: cfg({ api_key: 'sk-x' }),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'gpt-4.1', messages }))

    const request = captured[0]!
    expect(request.url).toBe('https://api.openai.com/v1/chat/completions')
    const body = request.body as Record<string, unknown>
    expect(Object.keys(body).sort()).toEqual(['messages', 'model', 'stream'])
    expect((request.init.headers as Record<string, string>)['Authorization']).toBe(
      'Bearer sk-x'
    )
  })

  it('MiniMax chats through its OpenAI-compatible API at its default host', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'MiniMax',
      baseUrl: defaultConfig().providers['MiniMax']?.api_base_url ?? '',
      providerConfig: cfg({ api_key: 'mm-x' }),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'MiniMax-M3', messages }))

    const request = captured[0]!
    expect(request.url).toBe('https://api.minimax.io/v1/chat/completions')
    expect(request.body).toMatchObject({ model: 'MiniMax-M3', stream: true })
    expect((request.init.headers as Record<string, string>)['Authorization']).toBe('Bearer mm-x')
  })

  it('Anthropic uses the Messages API with a hoisted system prompt', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'Anthropic',
      baseUrl: 'https://api.anthropic.com',
      providerConfig: cfg({ api_key: 'ak' }),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'claude-sonnet-4-20250514', messages }))

    const request = captured[0]!
    expect(request.url).toBe('https://api.anthropic.com/v1/messages')
    const headers = request.init.headers as Record<string, string>
    expect(headers['x-api-key']).toBe('ak')
    expect(headers['anthropic-version']).toBe('2023-06-01')
    const body = request.body as Record<string, unknown>
    expect(body['max_tokens']).toBe(4096)
    expect(body['system']).toBe('be terse')
    const sent = body['messages'] as { role: string }[]
    expect(sent.map((m) => m.role)).toEqual(['user', 'assistant'])
  })

  it('Google takes the custom path when safety-off is set, and sends OFF thresholds', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'Google',
      baseUrl: 'https://generativelanguage.googleapis.com',
      providerConfig: cfg({ api_key: 'gk', google_safety_off: true }),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'gemini-2.5-pro', messages }))

    const request = captured[0]!
    expect(request.url).toContain('/v1beta/models/gemini-2.5-pro:streamGenerateContent')
    expect(request.url).toContain('key=gk')
    const body = request.body as Record<string, unknown>
    const safety = body['safetySettings'] as { threshold: string }[]
    expect(safety.every((s) => s.threshold === 'OFF')).toBe(true)
    // The custom path prepends the system text into the first user block.
    const contents = body['contents'] as { role: string; parts: Record<string, unknown>[] }[]
    expect(contents[0]?.parts[0]).toEqual({ text: 'be terse' })
  })

  it('Google takes the LangChain path with systemInstruction when no options are set', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'Google',
      baseUrl: 'https://generativelanguage.googleapis.com',
      providerConfig: cfg({ api_key: 'gk' }),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'gemini-2.5-pro', messages }))

    const request = captured[0]!
    expect((request.init.headers as Record<string, string>)['x-goog-api-key']).toBe('gk')
    const body = request.body as Record<string, unknown>
    expect(body['systemInstruction']).toEqual({ parts: [{ text: 'be terse' }] })
    expect(body['generationConfig']).toEqual({
      temperature: 0.9,
      topK: 1,
      topP: 1,
      maxOutputTokens: 65535
    })
  })

  it('Vertex AI uses BLOCK_NONE rather than OFF', async () => {
    const captured: Captured[] = []
    const client = new ApiClient({
      provider: 'Vertex AI',
      baseUrl:
        'https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1',
      providerConfig: cfg({ api_key: 'vk', google_safety_off: true }),
      fetchImpl: recordingFetch(captured)
    })
    await drain(client.streamChat({ model: 'gemini-2.5-pro', messages }))

    const safety = (captured[0]!.body as Record<string, unknown>)['safetySettings'] as {
      threshold: string
    }[]
    expect(safety.every((s) => s.threshold === 'BLOCK_NONE')).toBe(true)
  })
})

describe('media validation', () => {
  it('rejects video on providers other than Google', async () => {
    const client = new ApiClient({
      provider: 'OpenAI',
      baseUrl: 'https://api.openai.com',
      providerConfig: cfg({ api_key: 'k' }),
      fetchImpl: recordingFetch([])
    })
    await expect(
      drain(client.streamChat({ model: 'gpt-4.1', messages, videoPaths: ['/x.mp4'] }))
    ).rejects.toThrow(/Video input is currently supported only by Google Gemini/)
  })

  it('rejects documents on providers other than Google', async () => {
    const client = new ApiClient({
      provider: 'Groq',
      baseUrl: 'https://api.groq.com/openai',
      providerConfig: cfg({ api_key: 'k' }),
      fetchImpl: recordingFetch([])
    })
    await expect(
      drain(client.streamChat({ model: 'x', messages, documentPaths: ['/x.pdf'] }))
    ).rejects.toThrow(/PDF\/document input is currently supported only by Google/)
  })
})

describe('cancellation', () => {
  it('aborts the in-flight request, not just the rendering', async () => {
    let receivedSignal: AbortSignal | null = null
    const client = new ApiClient({
      provider: 'Free',
      baseUrl: 'https://text.pollinations.ai/openai',
      providerConfig: cfg(),
      fetchImpl: (async (_input: RequestInfo | URL, init?: RequestInit) => {
        receivedSignal = init?.signal ?? null
        return new Response(
          new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(
                new TextEncoder().encode(
                  'data: {"choices":[{"delta":{"content":"a"}}]}\n'
                )
              )
              // Never closes; only the abort ends it.
            }
          }),
          { status: 200 }
        )
      }) as typeof fetch
    })

    const generator = client.streamChat({ model: 'm', messages })
    const first = await generator.next()
    expect(first.value).toBe('a')

    client.cancel()
    expect(client.isCancelled).toBe(true)
    expect(receivedSignal).not.toBeNull()
    expect((receivedSignal as unknown as AbortSignal).aborted).toBe(true)

    // The stream terminates silently rather than surfacing an error.
    const next = await generator.next()
    expect(next.done).toBe(true)
  })
})

describe('connection error mapping', () => {
  it('produces the Ollama fix-steps text with the live URL', () => {
    const message = formatConnectionError(
      new Error('connect ECONNREFUSED 127.0.0.1:11434'),
      'Ollama',
      'http://localhost:11434'
    )
    expect(message).toContain('Could not connect to Ollama.')
    expect(message).toContain('ollama.com')
    expect(message).toContain('Current URL: http://localhost:11434')
  })

  it('leaves unknown providers untouched', () => {
    expect(formatConnectionError(new Error('boom'), 'OpenAI', 'https://x')).toBe('boom')
  })
})

describe('timeout vs cancellation', () => {
  /**
   * Dio keeps `connectTimeout`/`receiveTimeout`
   * separate from `cancelToken`, and `_isConnectionError` (:117-119) counts a
   * timeout as a connection failure so the fix-steps text is shown. Sharing one
   * `AbortController` reported a timed-out request as a user cancellation, and
   * `streamChat` swallows cancellations — so the user got an empty bubble and
   * no error at all.
   */
  function hangingFetch(): typeof fetch {
    return ((_input: RequestInfo | URL, init?: RequestInit) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => {
          reject(Object.assign(new Error('This operation was aborted'), { name: 'AbortError' }))
        })
      })) as typeof fetch
  }

  it('surfaces a connect timeout as a connection error', async () => {
    const client = new ApiClient({
      provider: 'Ollama',
      baseUrl: 'http://localhost:11434',
      providerConfig: cfg({ api_base_url: 'http://localhost:11434' }),
      fetchImpl: hangingFetch(),
      requestTimeoutMs: 10
    })

    await expect(drain(client.streamChat({ model: 'm', messages }))).rejects.toThrow(
      /Could not connect to Ollama\./
    )
    // Not marked cancelled — the user never pressed Stop, so the UI must not
    // fall into its silent cancelled branch.
    expect(client.isCancelled).toBe(false)
  })

  it('still ends silently on a user Stop', async () => {
    const client = new ApiClient({
      provider: 'Ollama',
      baseUrl: 'http://localhost:11434',
      providerConfig: cfg({ api_base_url: 'http://localhost:11434' }),
      fetchImpl: hangingFetch()
    })

    setTimeout(() => client.cancel(), 5)
    await drain(client.streamChat({ model: 'm', messages }))

    expect(client.isCancelled).toBe(true)
  })
})

describe('Google retry ladder', () => {
  /**
   * Dio's `validateStatus: status < 500` let a 4xx
   * resolve as a normal response, so the 3-attempt ladder only ever caught
   * transport failures and 5xx. Retrying a rejected key spends three more
   * credentialed calls and ~6s of dead UI to reach the same answer.
   */
  function countingFetch(status: number, calls: { n: number }): typeof fetch {
    return (async () => {
      calls.n += 1
      return new Response('{"error":{"message":"bad key"}}', { status })
    }) as typeof fetch
  }

  function googleClient(status: number, calls: { n: number }): ApiClient {
    return new ApiClient({
      provider: 'Google',
      baseUrl: 'https://generativelanguage.googleapis.com',
      providerConfig: cfg({
        api_base_url: 'https://generativelanguage.googleapis.com',
        api_key: 'k',
        // Forces the custom Google path, which is the one that retries.
        google_safety_off: true
      }),
      fetchImpl: countingFetch(status, calls)
    })
  }

  it('makes exactly one request for a 4xx', async () => {
    const calls = { n: 0 }
    await expect(
      drain(googleClient(401, calls).streamChat({ model: 'gemini-2.0-flash', messages }))
    ).rejects.toThrow(/401/)
    expect(calls.n).toBe(1)
  })

  it('still retries a 5xx three times', async () => {
    const calls = { n: 0 }
    await expect(
      drain(googleClient(503, calls).streamChat({ model: 'gemini-2.0-flash', messages }))
    ).rejects.toThrow(/503/)
    expect(calls.n).toBe(3)
  }, 20_000)
})
