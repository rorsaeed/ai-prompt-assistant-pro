import { readFile } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { extname } from 'node:path'

import { UNSLOTH_PROVIDER_ID, type ProviderConfig } from '@shared/config'
import { DEFAULT_REQUEST_TIMEOUT_SECONDS } from '@shared/request-limits'
import { sanitizeSvg } from '@shared/svg-sanitize'

import {
  GenerationCancelledError,
  RequestTimeoutError,
  isCancel,
  withoutQueryCredentials
} from './providers/errors'
import { unslothToolFields } from './providers/endpoints'
import { stripTrailingSlashes } from './providers/urls'

/**
 * Runs entirely in MAIN: the renderer's CSP has no network egress and
 * forbids handing it an arbitrary-URL fetch. The renderer
 * sends a provider **name** (the chat provider — this screen reads
 * `ConfigProvider.currentProvider`, not a studio-local provider id), a model and
 * a prompt; MAIN resolves the credential and the base URL from `config.json`.
 *
 * Unlike the image and video services, this one sets
 * `validateStatus: (status) => status != null && status < 500`.
 * So **4xx never raises** — the response comes
 * back and `_throwForApiError` turns it into `API Error: …`; only 5xx and
 * transport failures land in the `DioException` branch of the catch. Both paths
 * are reproduced separately below because they build their messages differently.
 */

/** `Dio.options.connectTimeout` / `receiveTimeout`. */
const SVG_TIMEOUT_MS = DEFAULT_REQUEST_TIMEOUT_SECONDS.svg * 1000

export interface SvgGenerationOptions {
  /** The chat provider name, e.g. `Google`, `Ollama`, `OpenAI`. */
  provider: string
  googleApiKey?: string | null
  apiKey?: string | null
  baseUrl?: string | null
  fetchImpl?: typeof fetch
  timeoutMs?: number
  /**
   * The user's timeout for this kind of request (`request_timeout_seconds`) in
   * milliseconds, or `null` for the default. Called as each request starts, never cached, so a
   * change in the Settings page applies to the next request. `timeoutMs`, when set, wins.
   */
  configuredTimeoutMs?: () => number | null
  providerConfig?: ProviderConfig | null
}

export interface GenerateSvgRequest {
  prompt: string
  model: string
  isAnimated?: boolean
  imageFilePath?: string | null
}

/** A 5xx response — the only status class Dio raises for, given `validateStatus`. */
export class SvgHttpStatusError extends Error {
  constructor(
    readonly status: number,
    readonly data: unknown
  ) {
    super(`Http status error [${status}]`)
    this.name = 'SvgHttpStatusError'
  }
}

/**
 * `lookupMimeType` (package:mime) for the extensions `_isImagePath` and the
 * image picker admit, with the same `?? 'image/jpeg'` fallback the Dart applies
 * at the call site.
 */
const IMAGE_MIME_BY_EXT: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp'
}

export function lookupImageMimeType(path: string): string {
  return IMAGE_MIME_BY_EXT[extname(path).toLowerCase()] ?? 'image/jpeg'
}

/** `_buildSystemPrompt`, byte-for-byte. */
export function buildSvgSystemPrompt(isAnimated: boolean): string {
  let buffer = `You are a world-class expert in Scalable Vector Graphics (SVG) design and coding.
Your task is to generate a high-quality, visually stunning, and detailed SVG based on the user's description of an object or item.

Guidelines:
1. **Output Format**: Return ONLY the raw SVG code. Do not wrap it in markdown code blocks. Do not add any conversational text before or after.
2. **Quality**: Use gradients, proper pathing, and distinct colors to create depth and visual appeal. Avoid simple stroked lines unless requested. The style should be "flat art" or "material design" unless specified otherwise.
3. **Technical**:
    - Always include a \`viewBox\` attribute.
    - Ensure the SVG is self-contained (no external references).
    - Use semantic IDs or classes if helpful, but inline styles are preferred for portability.
    - Default size should be square (e.g., 512x512) unless the aspect ratio suggests otherwise.
`
  if (isAnimated) {
    buffer += `4. **Animation**:
    - Since the user requested an ANIMATED SVG, you MUST include CSS animations within a <style> tag inside the SVG.
    - Use @keyframes to create smooth, looping animations (e.g., floating, rotating, pulsing, or moving parts).
    - Apply these animations to relevant elements using classes or IDs.
    - Ensure the animations are elegant and enhance the visual without being distracting.
`
  }
  return buffer
}

/** The one prompt line both provider paths build (`:96-97`, `:223-224`). */
export function buildSvgUserPrompt(prompt: string, isAnimated: boolean): string {
  return `Create a ${
    isAnimated ? 'detailed and ANIMATED' : 'detailed'
  } SVG representation of the following object/item: "${prompt}"`
}

/** The suffix appended when a reference image is attached (`:117`, `:245`). */
export const SVG_IMAGE_REFERENCE_SUFFIX =
  ' Use the provided image as the primary reference for the SVG design. Recreate it as accurately as possible in vector format.'

/**
 * `_extractSvg`: the first `<svg>…</svg>`
 * span, else the raw text with markdown fences stripped.
 */
export function extractSvg(rawText: string): string {
  const match = /<svg[\s\S]*?<\/svg>/i.exec(rawText)
  if (match !== null) return match[0]
  return rawText
    .replace(/```xml/g, '')
    .replace(/```svg/g, '')
    .replace(/```/g, '')
    .trim()
}

/** `_extractText`. */
export function extractCandidateText(candidates: readonly unknown[]): string {
  let buffer = ''
  for (const candidate of candidates) {
    if (typeof candidate !== 'object' || candidate === null) continue
    const content = (candidate as Record<string, unknown>)['content']
    if (typeof content !== 'object' || content === null) continue
    const parts = (content as Record<string, unknown>)['parts']
    if (!Array.isArray(parts)) continue
    for (const part of parts) {
      if (typeof part !== 'object' || part === null) continue
      const text = (part as Record<string, unknown>)['text']
      // Dart writes `part['text']` through `StringBuffer.write`, which calls
      // `toString`; V-26's rule keeps a non-string from becoming
      // `[object Object]` in a prompt result.
      if (typeof text === 'string') buffer += text
    }
  }
  return buffer
}

/** Dart's `Object.toString` for a decoded body, without V-26's `[object Object]`. */
function describe(value: unknown): string {
  if (typeof value === 'string') return value
  if (typeof value === 'number' || typeof value === 'boolean') return String(value)
  if (value === null || value === undefined) return String(value)
  // V-26's rule: a structured body is serialised rather than degraded to the
  // literal `[object Object]` the way a bare `String(...)` would.
  return JSON.stringify(value) ?? ''
}

/**
 * `_throwForApiError`. Reached for every
 * non-2xx below 500, because `validateStatus` lets those through as a normal
 * response.
 */
export function throwForApiError(status: number, data: unknown): void {
  if (status >= 200 && status < 300) return

  // The Dart ladder, in its order:
  //   1. `error is Map && error['message'] != null` → that message
  //   2. `else if (error != null)`                  → `error.toString`
  //   3. `else if (data['message'] != null)`        → that message
  //   4. no else — `message` stays `HTTP <status>`
  // Branches 2 and 4 are the ones worth naming: a Map `error` carrying no
  // `message` is stringified whole rather than falling through to `data`'s
  // `message`, and a body with neither key keeps the bare status.
  let message = `HTTP ${status}`
  const isMap = (value: unknown): value is Record<string, unknown> =>
    typeof value === 'object' && value !== null && !Array.isArray(value)

  if (isMap(data)) {
    const error = data['error']
    const inner = isMap(error) ? error['message'] : undefined
    if (inner !== undefined && inner !== null) {
      message = describe(inner)
    } else if (error !== undefined && error !== null) {
      message = describe(error)
    } else if (data['message'] !== undefined && data['message'] !== null) {
      message = describe(data['message'])
    }
  } else if (data !== undefined && data !== null) {
    message = describe(data)
  }

  throw new Error(`API Error: ${message}`)
}

export class SvgGenerationService {
  private readonly controller = new AbortController()
  private readonly provider: string
  private readonly googleApiKey: string | null
  private readonly rawApiKey: string | null
  private readonly rawBaseUrl: string | null
  private readonly fetchImpl: typeof fetch
  /** The caller's fixed budget (`timeoutMs`), or null to follow the config. */
  private readonly fixedTimeoutMs: number | null
  private readonly configuredTimeoutMs: () => number | null
  private readonly providerConfig: ProviderConfig | null

  /** The budget for a request starting now: the caller's, the user's, or 300 s. */
  private get timeoutMs(): number {
    return this.fixedTimeoutMs ?? this.configuredTimeoutMs() ?? SVG_TIMEOUT_MS
  }

  constructor(options: SvgGenerationOptions) {
    this.provider = options.provider
    this.googleApiKey = options.googleApiKey ?? null
    this.rawApiKey = options.apiKey ?? null
    this.rawBaseUrl = options.baseUrl ?? null
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch
    this.fixedTimeoutMs = options.timeoutMs ?? null
    this.configuredTimeoutMs = options.configuredTimeoutMs ?? ((): null => null)
    this.providerConfig = options.providerConfig ?? null
  }

  get isCancelled(): boolean {
    return this.controller.signal.aborted
  }

  /** `cancel`. */
  cancel(reason = 'Cancelled by user'): void {
    if (!this.controller.signal.aborted) this.controller.abort(reason)
  }

  private throwIfCancelled(): void {
    if (this.controller.signal.aborted) throw new GenerationCancelledError()
  }

  /** `_baseUrl` — null stays null. */
  private get normalizedBaseUrl(): string | null {
    if (this.rawBaseUrl === null) return null
    return stripTrailingSlashes(this.rawBaseUrl.trim())
  }

  /** `_openAICompatBaseUrl` (`:25-29`). */
  private get openAiCompatBaseUrl(): string | null {
    const normalized = this.normalizedBaseUrl
    if (normalized === null) return null
    return normalized.endsWith('/v1') ? normalized : `${normalized}/v1`
  }

  /**
   * `_effectiveApiKey` (`:31-34`) — the Google-key fallback, **confined to the
   * Google and Vertex AI branches**.
   *
   * The Dart getter is used by both branches (`:146`, `:290-291`), so a user
   * who has a Google key and selects any other provider sends that key as a
   * `Bearer` token to that provider's base URL — which the renderer may point
   * anywhere via `config:patch providerBaseUrl`. That is a cross-tenant
   * credential disclosure, and it is not a behaviour worth reproducing; the
   * same rule W3-6 applied to Dart's `NoSuchMethodError` applies here.
   *
   * This also brings SVG Studio in line with the app's own established
   * pattern: `ApiClient.apiKey` is the selected provider's own key, and its
   * Google fallback lives in a separate `effectiveGoogleApiKey`. A provider
   * configured with its own key is unaffected; one with no key now simply
   * sends no `Authorization` header, which is the correct request to make.
   */
  private get googleEffectiveApiKey(): string {
    if (this.rawApiKey !== null && this.rawApiKey.length > 0) return this.rawApiKey.trim()
    return (this.googleApiKey ?? '').trim()
  }

  /** The selected provider's own key. Never another provider's. */
  private get providerApiKey(): string {
    return (this.rawApiKey ?? '').trim()
  }

  /**
   * `generateSvg` (`:63-85`), plus the sanitising pass this app adds
   * (see `@shared/svg-sanitize`). Sanitising here rather than in the renderer
   * means the unsafe string never crosses the bridge at all.
   */
  async generateSvg(request: GenerateSvgRequest): Promise<string> {
    this.throwIfCancelled()
    let raw: string
    if (this.provider === 'Google' || this.provider === 'Vertex AI') {
      raw = await this.generateSvgGoogle(request)
    } else raw = await this.generateSvgOpenAi(request)
    return sanitizeSvg(raw)
  }

  // ══════════════════════════════════════════════════════════
  // Google / Vertex AI — `_generateSvgGoogle`
  // ══════════════════════════════════════════════════════════

  private async generateSvgGoogle(request: GenerateSvgRequest): Promise<string> {
    const isAnimated = request.isAnimated ?? false
    try {
      const systemPrompt = buildSvgSystemPrompt(isAnimated)
      const fullPrompt = buildSvgUserPrompt(request.prompt, isAnimated)

      const parts: Record<string, unknown>[] = []
      const inline = await this.readReferenceImage(request.imageFilePath)
      if (inline === null) {
        parts.push({ text: fullPrompt })
      } else {
        parts.push({
          inlineData: { mimeType: inline.mimeType, data: inline.base64 }
        })
        parts.push({ text: `${fullPrompt}${SVG_IMAGE_REFERENCE_SUFFIX}` })
      }

      const payload = {
        system_instruction: { parts: [{ text: systemPrompt }] },
        contents: [{ role: 'user', parts }],
        generationConfig: { temperature: 0.4, topP: 0.95, topK: 40 }
      }

      // This is the Google / Vertex AI branch, so the legacy Google-key
      // fallback belongs here — and only here.
      const apiKey = this.googleEffectiveApiKey
      // `_isOAuth` heuristic (`:147`): an access token, or something far longer
      // than any API key.
      const isOAuth = apiKey.startsWith('ya29.') || apiKey.length > 100
      const headers: Record<string, string> = { 'Content-Type': 'application/json' }

      let url: string
      if (this.provider === 'Vertex AI') {
        if (isOAuth) headers['Authorization'] = `Bearer ${apiKey}`
        else headers['x-goog-api-key'] = apiKey

        // Note the asymmetry the Dart has and this keeps: the *raw* base URL is
        // what decides whether a custom region is configured, the *normalised*
        // one is what gets used (`:159-161`).
        const regionUrl =
          this.rawBaseUrl !== null && this.rawBaseUrl.length > 0
            ? (this.normalizedBaseUrl as string)
            : 'https://us-central1-aiplatform.googleapis.com/v1/projects/YOUR_PROJECT_ID/locations/us-central1'
        const suffix = isOAuth ? '' : `?key=${apiKey}`
        url = regionUrl.includes('/projects/')
          ? `${regionUrl}/publishers/google/models/${request.model}:generateContent${suffix}`
          : `${regionUrl}/v1/publishers/google/models/${request.model}:generateContent${suffix}`
      } else {
        const base =
          this.rawBaseUrl !== null && this.rawBaseUrl.length > 0
            ? (this.normalizedBaseUrl as string)
            : 'https://generativelanguage.googleapis.com'
        url = `${base}/v1beta/models/${request.model}:generateContent?key=${apiKey}`
      }

      const { status, data } = await this.post(url, payload, headers)
      throwForApiError(status, data)

      const candidates = this.decodeResponse(data)['candidates']
      if (!Array.isArray(candidates) || candidates.length === 0) {
        throw new Error('No response generated from the model.')
      }

      const rawText = extractCandidateText(candidates)
      if (rawText.length === 0) throw new Error('Empty response from the model.')
      return extractSvg(rawText)
    } catch (cause) {
      throw this.mapError(cause, 'google')
    }
  }

  // ══════════════════════════════════════════════════════════
  // OpenAI-compatible — `_generateSvgOpenAI`
  //
  // Everything that is not Google or Vertex AI comes here, including
  // Anthropic, which has no OpenAI-compatible chat endpoint. That is the
  // original's behaviour and it is reproduced, not corrected.
  // ══════════════════════════════════════════════════════════

  private async generateSvgOpenAi(request: GenerateSvgRequest): Promise<string> {
    const isAnimated = request.isAnimated ?? false
    try {
      const systemPrompt = buildSvgSystemPrompt(isAnimated)
      const fullPrompt = buildSvgUserPrompt(request.prompt, isAnimated)

      const messages: Record<string, unknown>[] = [
        { role: 'system', content: systemPrompt }
      ]

      const inline = await this.readReferenceImage(request.imageFilePath)
      if (inline === null) {
        messages.push({ role: 'user', content: fullPrompt })
      } else if (this.provider === 'Ollama') {
        // Ollama takes images in a sibling field rather than in the content
        // blocks (`:240-247`).
        messages.push({
          role: 'user',
          content: `${fullPrompt}${SVG_IMAGE_REFERENCE_SUFFIX}`,
          images: [inline.base64]
        })
      } else {
        messages.push({
          role: 'user',
          content: [
            {
              type: 'image_url',
              image_url: { url: `data:${inline.mimeType};base64,${inline.base64}` }
            },
            { type: 'text', text: `${fullPrompt}${SVG_IMAGE_REFERENCE_SUFFIX}` }
          ]
        })
      }

      const headers: Record<string, string> = { 'Content-Type': 'application/json' }
      let apiUrl: string
      let payload: Record<string, unknown>

      if (this.provider === 'Ollama') {
        apiUrl = `${String(this.normalizedBaseUrl)}/api/chat`
        payload = { model: request.model, messages, stream: false }
      } else {
        apiUrl = `${String(this.openAiCompatBaseUrl)}/chat/completions`
        if (this.providerApiKey.length > 0) {
          headers['Authorization'] = `Bearer ${this.providerApiKey}`
        }
        payload = {
          model: request.model,
          messages,
          temperature: 0.4,
          // Explicit: some gateways (OmniRoute) stream by default, which
          // answers with an SSE body instead of a JSON object
          //.
          stream: false,
          // Unsloth Studio is told whether its own tools may run, here as on every path.
          ...(this.provider === UNSLOTH_PROVIDER_ID ? unslothToolFields(this.providerConfig) : {})
        }
      }

      const { status, data } = await this.post(apiUrl, payload, headers)
      throwForApiError(status, data)

      let rawText: string
      const body = this.decodeResponse(data)
      if (this.provider === 'Ollama') {
        rawText = readContent(body['message'])
      } else {
        const choices = body['choices']
        if (!Array.isArray(choices) || choices.length === 0) {
          throw new Error('No response generated from the model.')
        }
        rawText = readContent(
          typeof choices[0] === 'object' && choices[0] !== null
            ? (choices[0] as Record<string, unknown>)['message']
            : undefined
        )
      }

      if (rawText.length === 0) throw new Error('Empty response from the model.')
      return extractSvg(rawText)
    } catch (cause) {
      throw this.mapError(cause, 'openai')
    }
  }

  // ══════════════════════════════════════════════════════════
  // Shared plumbing
  // ══════════════════════════════════════════════════════════

  /**
   * The image half of both prompt builders (`:102-121`, `:232-269`). A path that
   * does not exist falls back to the text-only part, exactly as the Dart's
   * `else` branch does.
   */
  private async readReferenceImage(
    imageFilePath: string | null | undefined
  ): Promise<{ base64: string; mimeType: string } | null> {
    if (imageFilePath === null || imageFilePath === undefined || imageFilePath.length === 0) {
      return null
    }
    if (!existsSync(imageFilePath)) return null
    this.throwIfCancelled()
    const bytes = await readFile(imageFilePath)
    return {
      base64: bytes.toString('base64'),
      mimeType: lookupImageMimeType(imageFilePath)
    }
  }

  /**
   * `validateStatus: status < 500` means a 4xx is a *response*, not a throw —
   * so this returns the status alongside the decoded body and only raises for
   * 5xx, which is what Dio does here.
   */
  private async post(
    url: string,
    body: unknown,
    headers: Record<string, string>
  ): Promise<{ status: number; data: unknown }> {
    this.throwIfCancelled()
    const expiry = new AbortController()
    let timedOut = false
    const timer = setTimeout(() => {
      timedOut = true
      expiry.abort('timeout')
    }, this.timeoutMs)
    const signal = AbortSignal.any([this.controller.signal, expiry.signal])

    let response: Response
    try {
      response = await this.fetchImpl(url, {
        method: 'POST',
        headers,
        body: JSON.stringify(body),
        signal
      })
    } catch (cause) {
      if (timedOut && !this.controller.signal.aborted) throw new RequestTimeoutError('connect')
      // The URL can carry the key (`?key=`): never let a message quote it.
      throw withoutQueryCredentials(cause)
    } finally {
      clearTimeout(timer)
    }

    const text = await response.text()
    let data: unknown = null
    if (text.length > 0) {
      try {
        data = JSON.parse(text)
      } catch {
        // Dio leaves a non-JSON body as the raw string; the ladders above and
        // below both have a branch for that.
        data = text
      }
    }
    if (response.status >= 500) throw new SvgHttpStatusError(response.status, data)
    return { status: response.status, data }
  }

  /**
   * `_decodeResponse`: normalises a
   * response body into a JSON object.
   *
   * `post` already parses a JSON body regardless of the advertised content
   * type, so the string branch here is reached by exactly the two shapes JSON
   * parsing cannot handle: an SSE stream — which OmniRoute answers with unless
   * `stream: false` is sent, and which `stream: false` does not guarantee a
   * gateway honours — and a non-JSON error page. The first is collapsed into
   * the non-streaming shape; the second becomes a readable message instead of
   * the "No response generated from the model." the empty-object fallback used
   * to produce.
   */
  private decodeResponse(data: unknown): Record<string, unknown> {
    if (typeof data === 'object' && data !== null && !Array.isArray(data)) {
      return data as Record<string, unknown>
    }
    if (typeof data === 'string') {
      const text = data.trim()
      if (text.length === 0) throw new Error('Empty response from the model.')
      if (text.startsWith('data:')) return decodeSseBody(text)
      throw new Error(`Unexpected response from ${this.provider}: ${snippet(text)}`)
    }
    if (data === null || data === undefined) {
      throw new Error('Empty response from the model.')
    }
    throw new Error(`Unexpected response from ${this.provider} (${typeof data}).`)
  }

  /**
   * The catch ladders at `:194-211` (Google) and `:326-344` (OpenAI). They are
   * *not* identical, and the difference is load-bearing:
   *
   * - Google reads `error['message']` unconditionally, which raises a
   *   `NoSuchMethodError` when `error` is a bare string. Per decision W3-6 that
   *   crash is not worth reproducing, so a string body falls through to
   *   `Network error:` here.
   * - OpenAI guards it — `(error is Map ? error['message']: error)` — so a
   *   string body becomes `API Error: <that string>`.
   */
  private mapError(cause: unknown, path: 'google' | 'openai'): Error {
    if (isCancel(cause)) return new GenerationCancelledError()

    if (cause instanceof SvgHttpStatusError) {
      const data = cause.data
      if (typeof data === 'object' && data !== null && !Array.isArray(data)) {
        const error = (data as Record<string, unknown>)['error']
        if (error !== undefined && error !== null) {
          if (typeof error === 'object' && !Array.isArray(error)) {
            const message = (error as Record<string, unknown>)['message']
            return new Error(`API Error: ${message === undefined || message === null ? 'Unknown API error' : describe(message)}`)
          }
          if (path === 'openai') return new Error(`API Error: ${describe(error)}`)
        }
      }
      return new Error(`Network error: ${cause.message}`)
    }

    if (cause instanceof RequestTimeoutError) {
      return new Error(`Network error: ${cause.message}`)
    }
    if (cause instanceof Error && cause.name === 'TypeError') {
      // `fetch` transport failure — Dio's `connectionError`, which lands on the
      // same branch.
      return new Error(`Network error: ${cause.message}`)
    }

    // `if (e is Exception) rethrow;` — every throw above is an Exception in
    // Dart, so the tail only catches Errors, which cannot occur here.
    if (cause instanceof Error) return cause
    return new Error(`Failed to generate SVG: ${String(cause)}`)
  }
}

/** `_contentToText(message['content'])` (`:315`, `:325`). */
function readContent(message: unknown): string {
  if (typeof message !== 'object' || message === null) return ''
  return contentToText((message as Record<string, unknown>)['content'])
}

/**
 * `_contentToText`: flattens a message
 * `content` field, which is a plain string for most models and a list of typed
 * content blocks for others — which is what an OmniRoute route to an
 * Anthropic-shaped upstream returns.
 */
export function contentToText(content: unknown): string {
  if (content === null || content === undefined) return ''
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    let buffer = ''
    for (const part of content) {
      if (typeof part === 'string') {
        buffer += part
        continue
      }
      if (typeof part !== 'object' || part === null) continue
      const block = part as Record<string, unknown>
      // `part['text'] ?? part['content'] ?? ''` — V-26's rule keeps a
      // non-string from being stringified into the prompt result.
      const text = block['text'] ?? block['content']
      if (typeof text === 'string') buffer += text
    }
    return buffer
  }
  return ''
}

/**
 * `_decodeSseBody`: collapses a
 * Server-Sent Events chat stream into the equivalent non-streaming payload, so
 * the caller reads it uniformly. Malformed events are skipped, not fatal.
 */
export function decodeSseBody(body: string): Record<string, unknown> {
  let buffer = ''
  for (const line of body.split(/\r\n|\r|\n/u)) {
    const trimmed = line.trim()
    if (!trimmed.startsWith('data:')) continue
    const payload = trimmed.slice(5).trim()
    if (payload.length === 0 || payload === '[DONE]') continue
    let event: unknown = null
    try {
      // Annotated rather than asserted, so the value stays `unknown`.
      const parsed: unknown = JSON.parse(payload)
      event = parsed
    } catch {
      continue
    }
    if (typeof event !== 'object' || event === null) continue
    const choices = (event as Record<string, unknown>)['choices']
    if (!Array.isArray(choices) || choices.length === 0) continue
    const first: unknown = choices[0]
    if (typeof first !== 'object' || first === null) continue
    const record = first as Record<string, unknown>
    const chunk = record['delta'] ?? record['message']
    if (typeof chunk === 'object' && chunk !== null) {
      buffer += contentToText((chunk as Record<string, unknown>)['content'])
    }
  }
  return { choices: [{ message: { content: buffer } }] }
}

/** `_snippet`. */
function snippet(text: string): string {
  return text.length <= 200 ? text : `${text.slice(0, 200)}…`
}
