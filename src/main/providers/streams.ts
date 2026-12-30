import { DEFAULT_REQUEST_TIMEOUT_SECONDS } from '@shared/request-limits'
import { GenerationCancelledError, RequestTimeoutError } from './errors'

/**
 * `receiveTimeout`: the budget between two data events,
 * not for the response as a whole. A provider that opens a stream and then
 * stalls would otherwise hold the UI in its generating state forever, because
 * the connect timeout has already been cleared by the time headers arrive.
 *
 * The user's chat timeout (`request_timeout_seconds.chat`) replaces it when
 * set: the chat client passes it to each parser, read as the request starts. The agent's
 * readers keep this default.
 */
export const RESPONSE_IDLE_TIMEOUT_MS = DEFAULT_REQUEST_TIMEOUT_SECONDS.chat * 1000

/**
 * Streaming framing is per-provider. OpenAI-style SSE, Ollama
 * NDJSON, and Google/Vertex SSE each have their own parser, and **only the
 * Google parser buffers partial chunks** — so a token split across a chunk
 * boundary behaves differently per provider. That divergence is existing
 * behavior and is preserved here rather than unified.
 */

/**
 * A response body as decoded text chunks, each read bounded by the idle budget and checked
 * against Stop. Exported for the agent's model-turn readers, which buffer lines
 * across these chunks where the parsers below deliberately do not.
 */
export async function* decodeChunks(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
  idleTimeoutMs: number = RESPONSE_IDLE_TIMEOUT_MS
): AsyncGenerator<string> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  try {
    for (;;) {
      if (signal.aborted) throw new GenerationCancelledError()
      const { done, value } = await readWithIdleTimeout(reader, idleTimeoutMs)
      if (done) return
      if (value) yield decoder.decode(value, { stream: true })
    }
  } finally {
    // Cancel before releasing: a consumer that breaks out early (or throws)
    // would otherwise leave the socket open until GC.
    await reader.cancel().catch(() => undefined)
    reader.releaseLock()
  }
}

type ChunkReader = ReadableStreamDefaultReader<Uint8Array>

/** One `read`, bounded by the idle budget. */
async function readWithIdleTimeout(
  reader: ChunkReader,
  idleTimeoutMs: number
): Promise<Awaited<ReturnType<ChunkReader['read']>>> {
  let timer: ReturnType<typeof setTimeout> | undefined
  const idle = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => reject(new RequestTimeoutError('receive')), idleTimeoutMs)
  })
  try {
    return await Promise.race([reader.read(), idle])
  } finally {
    clearTimeout(timer)
  }
}

/**
 * `APIClient._parseOpenAIStream`. Deliberately
 * splits each network chunk on its own — no cross-chunk buffering, matching the
 * original.
 */
export async function* parseOpenAiStream(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
  idleTimeoutMs: number = RESPONSE_IDLE_TIMEOUT_MS
): AsyncGenerator<string> {
  for await (const text of decodeChunks(body, signal, idleTimeoutMs)) {
    for (const line of text.split('\n')) {
      if (line.trim().length === 0) continue
      if (!line.startsWith('data: ')) continue
      const data = line.slice(6).trim()
      if (data === '[DONE]') continue
      let json: unknown
      try {
        json = JSON.parse(data)
      } catch {
        continue
      }
      const content = openAiDelta(json)
      if (content !== null) yield content
    }
  }
}

function openAiDelta(json: unknown): string | null {
  if (typeof json !== 'object' || json === null) return null
  const choices = (json as { choices?: unknown }).choices
  if (!Array.isArray(choices) || choices.length === 0) return null
  // `Array.isArray` narrows `unknown` to `any[]`, which would let every
  // property access below through unchecked. The annotation keeps the guards
  // meaningful.
  const first: unknown = choices[0]
  if (typeof first !== 'object' || first === null) return null
  const delta = (first as { delta?: unknown }).delta
  if (typeof delta !== 'object' || delta === null) return null
  const content = (delta as { content?: unknown }).content
  return typeof content === 'string' ? content : null
}

/**
 * `APIClient._generateOllama`'s inline NDJSON reader.
 * Also chunk-local, again matching the original.
 */
export async function* parseOllamaStream(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
  idleTimeoutMs: number = RESPONSE_IDLE_TIMEOUT_MS
): AsyncGenerator<string> {
  for await (const text of decodeChunks(body, signal, idleTimeoutMs)) {
    for (const line of text.split('\n')) {
      if (line.trim().length === 0) continue
      let json: unknown
      try {
        json = JSON.parse(line)
      } catch {
        continue
      }
      if (typeof json !== 'object' || json === null) continue
      const message = (json as { message?: unknown }).message
      if (typeof message !== 'object' || message === null) continue
      const content = (message as { content?: unknown }).content
      if (typeof content === 'string') yield content
    }
  }
}

export interface GooglePart {
  text?: unknown
  thought?: unknown
}

/**
 * `APIClient._generateGoogle`'s SSE reader. This is
 * the one parser that keeps the trailing partial line in a buffer across
 * chunks.
 *
 * `onBlocked` fires for a `promptFeedback.blockReason`, which the original
 * turns into an APIError that escapes the per-line try/catch.
 */
export async function* parseGoogleStream(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
  onBlocked: (reason: string) => never,
  idleTimeoutMs: number = RESPONSE_IDLE_TIMEOUT_MS
): AsyncGenerator<string> {
  let buffer = ''
  for await (const text of decodeChunks(body, signal, idleTimeoutMs)) {
    buffer += text
    const lines = buffer.split('\n')
    // Keep the last potentially incomplete line in the buffer.
    buffer = lines.pop() ?? ''

    for (const line of lines) {
      const trimmed = line.trim()
      if (trimmed.length === 0 || !trimmed.startsWith('data: ')) continue
      const data = trimmed.slice(6).trim()
      if (data.length === 0) continue

      let json: unknown
      try {
        json = JSON.parse(data)
      } catch {
        continue
      }
      if (typeof json !== 'object' || json === null) continue

      const feedback = (json as { promptFeedback?: unknown }).promptFeedback
      if (typeof feedback === 'object' && feedback !== null) {
        const reason = (feedback as { blockReason?: unknown }).blockReason
        if (typeof reason === 'string') onBlocked(reason)
      }

      const candidates = (json as { candidates?: unknown }).candidates
      if (!Array.isArray(candidates) || candidates.length === 0) continue
      // See `openAiDelta`: `Array.isArray` would otherwise leave this `any`.
      const candidate: unknown = candidates[0]
      if (typeof candidate !== 'object' || candidate === null) continue
      const content = (candidate as { content?: unknown }).content
      if (typeof content !== 'object' || content === null) continue
      const parts = (content as { parts?: unknown }).parts
      if (!Array.isArray(parts)) continue

      for (const part of parts as GooglePart[]) {
        if (typeof part.text !== 'string') continue
        // Google thought models return thought parts with `thought: true`.
        yield part.thought === true ? `<think>${part.text}</think>` : part.text
      }
    }
  }
}

/**
 * Anthropic Messages API SSE. LangChain's `ChatAnthropic` streams
 * `content_block_delta` events; only `text_delta` carries visible output.
 */
export async function* parseAnthropicStream(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
  idleTimeoutMs: number = RESPONSE_IDLE_TIMEOUT_MS
): AsyncGenerator<string> {
  let buffer = ''
  for await (const text of decodeChunks(body, signal, idleTimeoutMs)) {
    buffer += text
    const lines = buffer.split('\n')
    buffer = lines.pop() ?? ''
    for (const line of lines) {
      const trimmed = line.trim()
      if (!trimmed.startsWith('data: ')) continue
      const data = trimmed.slice(6).trim()
      if (data.length === 0) continue
      let json: unknown
      try {
        json = JSON.parse(data)
      } catch {
        continue
      }
      if (typeof json !== 'object' || json === null) continue
      const type = (json as { type?: unknown }).type
      if (type !== 'content_block_delta') continue
      const delta = (json as { delta?: unknown }).delta
      if (typeof delta !== 'object' || delta === null) continue
      if ((delta as { type?: unknown }).type !== 'text_delta') continue
      const chunkText = (delta as { text?: unknown }).text
      if (typeof chunkText === 'string') yield chunkText
    }
  }
}

/** Drains a stream into a string, used for error bodies. */
export async function readStreamBody(body: ReadableStream<Uint8Array> | null): Promise<string> {
  if (body === null) return ''
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let out = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    if (value) out += decoder.decode(value, { stream: true })
  }
  return out
}
