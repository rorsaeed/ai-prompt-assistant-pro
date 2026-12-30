import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterAll, describe, expect, it } from 'vitest'
import { providerConfigSchema } from '@shared/config'
import { ApiClient } from '../../src/main/providers/api-client'
import { redactQueryCredentials, withoutQueryCredentials } from '../../src/main/providers/errors'
import { SvgGenerationService } from '../../src/main/svg-generation'

/**
 * Google's and Vertex AI's requests carry the key in the URL (`?key=…`). A base URL saved without
 * its scheme makes `fetch` throw `TypeError: Failed to parse URL from <the whole URL>`, and the
 * error ladders turn that into `Network error: …`, which reaches the renderer (an IPC answer, a
 * chat event), a storyboard manifest, or a model. The fetch wrappers take the key out first.
 */

const SECRET = 'google-key-redaction-probe-0123456789abcdef'
const BARE_BASE = 'generativelanguage.googleapis.com'

/** The fetch Node gives a URL with no scheme: it throws, quoting the URL. */
const unparsableUrlFetch = (async (input: RequestInfo | URL) => {
  throw new TypeError(`Failed to parse URL from ${String(input)}`)
}) as unknown as typeof fetch

const outputDir = mkdtempSync(join(tmpdir(), 'apa-redaction-'))
afterAll(() => rmSync(outputDir, { recursive: true, force: true }))

async function rejection(promise: Promise<unknown>): Promise<Error> {
  try {
    await promise
  } catch (error) {
    if (error instanceof Error) return error
    throw new Error(`rejected with a non-Error: ${String(error)}`)
  }
  throw new Error('expected a rejection')
}

describe('withoutQueryCredentials', () => {
  it('takes every query-string credential out of the message and keeps the name', () => {
    const error = withoutQueryCredentials(
      new TypeError(`Failed to parse URL from host/v1beta/m:gen?key=${SECRET}&alt=sse`)
    )
    expect(error).toBeInstanceOf(TypeError)
    expect((error as Error).name).toBe('TypeError')
    expect((error as Error).message).toBe('Failed to parse URL from host/v1beta/m:gen?key=[redacted]&alt=sse')
  })

  it('returns an error with nothing to take out as it is, so a cancel stays a cancel', () => {
    const abort = new Error('This operation was aborted')
    abort.name = 'AbortError'
    expect(withoutQueryCredentials(abort)).toBe(abort)
    const plain = new TypeError('fetch failed')
    expect(withoutQueryCredentials(plain)).toBe(plain)
    expect(withoutQueryCredentials('not an error')).toBe('not an error')
  })

  it('redacts the other names a key or a signature travels under', () => {
    expect(redactQueryCredentials('u?api_key=a1&x=1&access_token=b2#f')).toBe(
      'u?api_key=[redacted]&x=1&access_token=[redacted]#f'
    )
    expect(redactQueryCredentials('nothing here')).toBe('nothing here')
  })
})

describe('a provider error never quotes the key from its URL', () => {

  it('SVG Studio (Gemini)', async () => {
    const service = new SvgGenerationService({
      provider: 'Google',
      googleApiKey: SECRET,
      apiKey: SECRET,
      baseUrl: BARE_BASE,
      fetchImpl: unparsableUrlFetch
    })
    const error = await rejection(service.generateSvg({ prompt: 'a red square', model: 'gemini-3-flash' }))
    expect(error.message).toContain('[redacted]')
    expect(error.message).not.toContain(SECRET)
  })

  it('chat streaming (Vertex AI with an API key), which Chat, Bulk Analysis and the pipelines share', async () => {
    const client = new ApiClient({
      provider: 'Vertex AI',
      baseUrl: 'us-central1-aiplatform.googleapis.com',
      providerConfig: providerConfigSchema.parse({
        api_base_url: 'us-central1-aiplatform.googleapis.com',
        api_key: SECRET,
        selected_models: []
      }),
      fetchImpl: unparsableUrlFetch
    })
    const error = await rejection(
      (async () => {
        for await (const _ of client.streamChat({
          model: 'gemini-3-flash',
          messages: [{ id: 'u', role: 'user', content: 'hello', displayContent: 'hello' }]
        })) {
          // drained
        }
      })()
    )
    expect(error.message).toContain('[redacted]')
    expect(error.message).not.toContain(SECRET)
    // The Gemini ladder retries a transport failure twice (after 2 s and 4 s) before it reports.
  }, 20_000)
})
