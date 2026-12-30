import { mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { configSchema, providerConfigSchema } from '@shared/config'
import { configPatchSchema } from '@shared/ipc'
import type { Message } from '@shared/models'
import {
  configuredTimeoutMs,
  DEFAULT_REQUEST_TIMEOUT_SECONDS,
  type RequestTimeoutKind,
  type RequestTimeoutSeconds
} from '@shared/request-limits'
import { ApiClient } from '../../src/main/providers/api-client'
import { SvgGenerationService } from '../../src/main/svg-generation'

/**
 * the request timeouts MAIN reads from `request_timeout_seconds` as each request
 * starts. Every path keeps its ported constant while its field is `null`, waits exactly the
 * configured time when one is set, and follows a change made between two requests. Fake timers
 * stand in for the minutes: a fetch that never answers records how long after it began its
 * signal was aborted.
 */

let outputDir: string

beforeEach(() => {
  outputDir = mkdtempSync(join(tmpdir(), 'apa-timeouts-'))
  vi.useFakeTimers()
})

afterEach(() => {
  vi.useRealTimers()
  rmSync(outputDir, { recursive: true, force: true })
})

/** A fetch that never answers; each call records the milliseconds until its signal aborted. */
function hangingFetch(abortedAfter: number[]): typeof fetch {
  return ((_input: RequestInfo | URL, init?: RequestInit) =>
    new Promise((_resolve, reject) => {
      const started = Date.now()
      init?.signal?.addEventListener('abort', () => {
        abortedAfter.push(Date.now() - started)
        reject(Object.assign(new Error('This operation was aborted'), { name: 'AbortError' }))
      })
    })) as typeof fetch
}

/** A live config the test edits between requests, read the way MAIN's factories read it. */
function liveTimeouts(initial: Partial<RequestTimeoutSeconds> = {}): {
  settings: RequestTimeoutSeconds
  read: (kind: RequestTimeoutKind) => () => number | null
} {
  const settings: RequestTimeoutSeconds = { chat: null, svg: null, ...initial }
  return { settings, read: (kind) => () => configuredTimeoutMs(settings, kind) }
}

/** Runs `work` until its first request has been aborted, and returns how long it waited. */
async function firstAbortAfter(work: () => Promise<unknown>, log: number[], horizonMs: number): Promise<number> {
  const before = log.length
  const running = work().catch(() => undefined)
  await vi.advanceTimersByTimeAsync(horizonMs)
  expect(log.length).toBeGreaterThan(before)
  // Let any retry ladder run out so nothing is left pending into the next test.
  await vi.advanceTimersByTimeAsync(horizonMs * 4)
  void running
  return log[before] as number
}

const messages: Message[] = [{ id: 'u', role: 'user', content: 'hello', displayContent: 'hello' }]

async function drain(generator: AsyncGenerator<string>): Promise<void> {
  for await (const _ of generator) {
    // no-op
  }
}

function ollamaClient(fetchImpl: typeof fetch, configured?: () => number | null): ApiClient {
  return new ApiClient({
    provider: 'Ollama',
    baseUrl: 'http://localhost:11434',
    providerConfig: providerConfigSchema.parse({ api_base_url: 'http://localhost:11434', selected_models: [] }),
    fetchImpl,
    ...(configured === undefined ? {} : { configuredTimeoutMs: configured })
  })
}

describe('the chat timeout', () => {
  it('keeps the ported 300 s while the setting is null', async () => {
    const log: number[] = []
    const live = liveTimeouts()
    const client = ollamaClient(hangingFetch(log), live.read('chat'))
    expect(await firstAbortAfter(() => drain(client.streamChat({ model: 'm', messages })), log, 300_000)).toBe(300_000)
    expect(DEFAULT_REQUEST_TIMEOUT_SECONDS.chat).toBe(300)
  })

  it('keeps 300 s for a client given no config at all', async () => {
    const log: number[] = []
    const client = ollamaClient(hangingFetch(log))
    expect(await firstAbortAfter(() => drain(client.streamChat({ model: 'm', messages })), log, 300_000)).toBe(300_000)
  })

  it('aborts at the configured time, and a change between two requests applies to the second', async () => {
    const log: number[] = []
    const live = liveTimeouts({ chat: 45 })
    const client = ollamaClient(hangingFetch(log), live.read('chat'))
    expect(await firstAbortAfter(() => drain(client.streamChat({ model: 'm', messages })), log, 45_000)).toBe(45_000)

    live.settings.chat = 1200
    expect(await firstAbortAfter(() => drain(client.streamChat({ model: 'm', messages })), log, 1_200_000)).toBe(
      1_200_000
    )
  })

  it('also bounds the idle gap between two chunks of a streamed answer', async () => {
    const live = liveTimeouts({ chat: 600 })
    let cancelledAt: number | null = null
    let firstChunkAt = 0
    const fetchImpl = (async () =>
      new Response(
        new ReadableStream<Uint8Array>({
          start(controller) {
            firstChunkAt = Date.now()
            controller.enqueue(new TextEncoder().encode('{"message":{"content":"hi"}}\n'))
            // …and never another byte.
          },
          cancel() {
            cancelledAt = Date.now()
          }
        }),
        { status: 200, headers: { 'content-type': 'application/x-ndjson' } }
      )) as typeof fetch
    const client = ollamaClient(fetchImpl, live.read('chat'))
    let settled = false
    const chunks: string[] = []
    const running = (async () => {
      for await (const chunk of client.streamChat({ model: 'm', messages })) chunks.push(chunk)
    })()
      .catch(() => undefined)
      .finally(() => {
        settled = true
      })

    // The 300 s default would have ended it by now; the configured 600 s has not.
    await vi.advanceTimersByTimeAsync(300_000)
    expect(chunks).toEqual(['hi'])
    expect(settled).toBe(false)
    expect(cancelledAt).toBeNull()

    await vi.advanceTimersByTimeAsync(300_000)
    await running
    expect(settled).toBe(true)
    expect(cancelledAt).not.toBeNull()
    expect((cancelledAt ?? 0) - firstChunkAt).toBe(600_000)
  })

  it('lets a caller’s fixed budget win over the setting, whatever it says', async () => {
    const log: number[] = []
    const client = new ApiClient({
      provider: 'Ollama',
      baseUrl: 'http://localhost:11434',
      providerConfig: providerConfigSchema.parse({ api_base_url: 'http://localhost:11434', selected_models: [] }),
      fetchImpl: hangingFetch(log),
      requestTimeoutMs: 20_000,
      configuredTimeoutMs: () => 900_000
    })
    expect(await firstAbortAfter(() => drain(client.streamChat({ model: 'm', messages })), log, 20_000)).toBe(20_000)
  })
})

describe('the SVG timeout', () => {
  function svgService(log: number[], configured: () => number | null): SvgGenerationService {
    return new SvgGenerationService({
      provider: 'Google',
      googleApiKey: 'goog-key',
      apiKey: 'goog-key',
      baseUrl: null,
      fetchImpl: hangingFetch(log),
      configuredTimeoutMs: configured
    })
  }

  it('keeps 300 s while the setting is null, and follows a change on the next request', async () => {
    const log: number[] = []
    const live = liveTimeouts()
    const service = svgService(log, live.read('svg'))
    const request = { prompt: 'a cat', model: 'gemini-3-pro', isAnimated: false }
    expect(await firstAbortAfter(() => service.generateSvg(request), log, 300_000)).toBe(300_000)

    live.settings.svg = 30
    expect(await firstAbortAfter(() => service.generateSvg(request), log, 30_000)).toBe(30_000)
  })
})

describe('request_timeout_seconds in config.json', () => {
  it('default to null from an empty object and from a config written before them', () => {
    const empty = configSchema.parse({})
    expect(empty.request_timeout_seconds).toEqual({ chat: null, svg: null })

    const fixture = JSON.parse(
      readFileSync(join(__dirname, '..', 'fixtures', 'older-config', 'config.json'), 'utf8')
    ) as Record<string, unknown>
    expect(fixture).not.toHaveProperty('request_timeout_seconds')
    const loaded = configSchema.parse(fixture)
    expect(loaded.request_timeout_seconds).toEqual({ chat: null, svg: null })
  })

  it('keeps a value in range, and reads an out-of-range or non-integer field as null', () => {
    const parsed = configSchema.parse({
      request_timeout_seconds: { chat: 1800, svg: '120' }
    })
    expect(parsed.request_timeout_seconds).toEqual({ chat: 1800, svg: null })

    for (const bad of [null, 'slow', 42, [300]]) {
      expect(configSchema.parse({ request_timeout_seconds: bad }).request_timeout_seconds).toEqual({
        chat: null,
        svg: null
      })
    }
    expect(configSchema.parse({ request_timeout_seconds: { chat: 29, svg: 30 } }).request_timeout_seconds).toEqual({
      chat: null,
      svg: 30
    })
  })

  it('patches only whole seconds inside each range, or null', () => {
    expect(configPatchSchema.safeParse({ request_timeout_seconds: { chat: 600 } }).success).toBe(true)
    expect(configPatchSchema.safeParse({ request_timeout_seconds: { chat: null, svg: 30 } }).success).toBe(true)
    expect(configPatchSchema.safeParse({ request_timeout_seconds: { chat: 1801 } }).success).toBe(false)
    expect(configPatchSchema.safeParse({ request_timeout_seconds: { svg: 29 } }).success).toBe(false)
    expect(configPatchSchema.safeParse({ request_timeout_seconds: { chat: 60.5 } }).success).toBe(false)
    expect(configPatchSchema.safeParse({ request_timeout_seconds: { proxy: 60 } }).success).toBe(false)
  })

  it('treats a hand-edited value outside the range as no setting at all', () => {
    expect(configuredTimeoutMs({ chat: 5 }, 'chat')).toBeNull()
    expect(configuredTimeoutMs({ chat: 60 }, 'chat')).toBe(60_000)
    expect(configuredTimeoutMs(null, 'chat')).toBeNull()
  })
})
