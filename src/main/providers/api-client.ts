import { createReadStream } from 'node:fs'
import { readFile, rm, stat } from 'node:fs/promises'
import { Readable } from 'node:stream'
import { basename, dirname } from 'node:path'

import type { ProviderConfig } from '@shared/config'
import { localEnhancerSettings, type LocalEnhancerSettings } from '@shared/local-enhancer'
import type { GenerationStats, Message, ModelInfo } from '@shared/models'
import {
  localEnhancerModelFacts,
  localEnhancerPicturesUnknown,
  localEnhancerModels,
  localEnhancerOwnModelsListed,
  localEnhancerRequestProblem
} from '../local-enhancer-models'
import { stripHiddenReasoning } from '@shared/thinking'
import { localEnhancerAuthHeaders, type LocalEnhancerServer } from '../local-enhancer-server'

import {
  anthropicBodyDefaults,
  anthropicMessagesEndpoint,
  effectiveGoogleApiKey,
  geminiStreamEndpoint,
  ollamaChatEndpoint,
  openAiChatBodyDefaults,
  openAiChatEndpoint,
  providerApiKey,
  vertexStreamEndpoint,
  type ProviderCredentials
} from './endpoints'
import { unloadUnslothModel } from './unsloth'
import {
  ApiError,
  GenerationCancelledError,
  RequestTimeoutError,
  errorToString,
  formatConnectionError,
  isCancel,
  redactQueryCredentials,
  withoutQueryCredentials
} from './errors'
import {
  formatMessagesAnthropic,
  formatMessagesGoogle,
  formatMessagesGoogleLangChain,
  formatMessagesOllama,
  formatMessagesOpenAi,
  langChainMimeForPath,
  mimeTypeForPath
} from './format'
import {
  autoDetectMode,
  contentToText,
  generationStatsFromLlamaCpp,
  localEnhancerSamplingOptions,
  maxVideoFrames,
  systemPromptForMode,
  systemPromptForVideoAnalysis
} from './local-enhancer-request'
import {
  GOOGLE_SAFETY_SETTINGS_OFF,
  STATIC_ANTHROPIC_MODELS,
  STATIC_GOOGLE_MODELS,
  STATIC_MISTRAL_MODELS,
  STATIC_NVIDIA_MODELS,
  STATIC_OMNIROUTE_MODELS,
  STATIC_OPENAI_MODELS,
  STATIC_VERTEX_AI_MODELS,
  VERTEX_SAFETY_SETTINGS_OFF,
  isOpenAiChatModel
} from './static-models'
import {
  parseAnthropicStream,
  parseGoogleStream,
  parseOllamaStream,
  parseOpenAiStream,
  readStreamBody,
  RESPONSE_IDLE_TIMEOUT_MS
} from './streams'
import { isVertexEndpoint, openAiCompatBaseUrl, stripTrailingSlashes } from './urls'

import { LOCAL_ENHANCER_PROVIDER_ID, LOCAL_ENHANCER_LABEL, MINIMAX_PROVIDER_ID, UNSLOTH_PROVIDER_ID } from '@shared/config'
import { DEFAULT_REQUEST_TIMEOUT_SECONDS } from '@shared/request-limits'

/**
 * The chat client: one class for every provider.
 *
 * The original routes nine providers through LangChain.dart and the rest
 * through hand-written Dio calls. LangChain.dart has no equivalent in this
 * stack, so the LangChain-routed providers are implemented as native HTTP calls
 * that reproduce the same wire requests (endpoint, headers, body shape,
 * streaming framing) the Dart LangChain clients emit. Routing, defaults, and
 * fallbacks follow `LangChainAdapter.createModel` exactly.
 *
 * Everything here runs in MAIN.  even the six
 * unauthenticated localhost endpoints are deliberately main-side rather than
 * renderer-eligible.
 */

/**
 * Timeouts from `APIClient`'s `BaseOptions`. The request timeout is
 * the default the user's chat timeout replaces; the model list's is never exposed.
 */
const REQUEST_TIMEOUT_MS = DEFAULT_REQUEST_TIMEOUT_SECONDS.chat * 1000

/**
 * A video sent to a Built-in AI · Text model that does not take one: it names no particular model, since
 * the catalogue and the user's own files decide which do, and points to the model list.
 */
export const LOCAL_ENHANCER_NO_VIDEO = `This model does not support video input. Choose one that takes video in ${LOCAL_ENHANCER_LABEL} models.`

/** A picture sent to a Built-in AI · Text model that does not see one. */
export const LOCAL_ENHANCER_NO_PICTURES = `This model does not take pictures. Choose one that does in ${LOCAL_ENHANCER_LABEL} models.`
const MODEL_LIST_TIMEOUT_MS = 10_000

/**
 * A status the server will answer the same way next time — retrying only
 * repeats the cost. 4xx only: 5xx and transport failures stay retryable, which
 * is what Dio's `validateStatus: status < 500` left the retry ladder catching.
 */
function isPermanentStatus(status: number | undefined): boolean {
  return status !== undefined && status >= 400 && status < 500
}

/**
 * A JSON field as a string, or `''` when it is anything else.
 *
 * `String(value ?? '')` would turn an unexpected object into the literal
 * `"[object Object]"` and hand it on as a model id. Every caller already treats
 * the empty string as "skip this entry", so failing to a blank is the behaviour
 * that degrades correctly.
 */
function asString(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

/** The same idea for an object field: an unexpected shape reads as empty. */
function asRecord(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {}
}

/**
 * `LangChainAdapter.isLangChainProvider`.
 * Ollama, LM Studio, and Koboldcpp are intentionally excluded.
 */
export function isLangChainProvider(
  provider: string,
  customProviders: ReadonlySet<string>
): boolean {
  if (
    provider === 'Google' ||
    provider === 'OpenAI' ||
    provider === 'Anthropic' ||
    provider === 'Mistral' ||
    provider === 'OpenRouter' ||
    provider === 'Groq' ||
    provider === 'Together' ||
    provider === 'SwiftRouter' ||
    provider === 'NVIDIA' ||
    provider === 'OmniRoute' ||
    provider === MINIMAX_PROVIDER_ID
  ) {
    return true
  }
  return customProviders.has(provider)
}

export interface ApiClientOptions {
  provider: string
  baseUrl: string
  providerConfig: ProviderConfig
  googleApiKey?: string | null
  ollamaKeepAlive?: number | null
  unloadAfterResponse?: boolean
  customProviderNames?: ReadonlySet<string>
  /** Injected so tests can drive a mocked provider server without a network. */
  fetchImpl?: typeof fetch
  /**
   * Overrides the 300s connect budget. Same purpose as `fetchImpl`: the timeout
   * path is only reachable in a test by shortening it.
   */
  requestTimeoutMs?: number
  /**
   * The user's chat timeout (`request_timeout_seconds.chat`) in milliseconds, or
   * `null` for the default. Called as each request starts, never cached, so a change in the
   * Settings page applies to the next request. It bounds both the wait for headers and the
   * idle gap between two chunks of a streamed answer: both are 300 s by default, and a slow
   * local model needs both raised. `requestTimeoutMs`, when set, still wins for the first.
   */
  configuredTimeoutMs?: () => number | null
  /**
   * Everything the Local Enhancer branch needs. Absent for every
   * other provider, and absent means "no server is running" — which is the same
   * state `wan2gpServerBaseUrl == null` describes in the Dart.
   */
  localEnhancer?: LocalEnhancerOptions
}

export interface LocalEnhancerOptions {
  /** `LocalEnhancerRuntime.server`, its address and its key — null until a model is loaded. */
  server: LocalEnhancerServer | null
  /**
   * `wan2gpEnsureServerFn`: the server at the moment of
   * the request, starting the configured model first if nothing is running; null when it
   * could not be started. Preferred over `server`, which is a snapshot taken when
   * the client was built and is stale as soon as an auto-unload has run.
   */
  ensureServer?: () => Promise<LocalEnhancerServer | null>
  /** `wan2gpGenerationOutputType` (`'image' | 'video'`). */
  generationOutputType: string
  /**
   * `wan2gpAutoMode` — Chat and Bulk Analysis both pass `true`, so the mode is
   * always derived from the attached media rather than the persisted
   * `local_enhancer_mode`.
   */
  autoMode: boolean
  /** `wan2gpCustomSystemPrompt` — empty when Auto System Prompt is on. */
  customSystemPrompt: string
  /** Evenly-spaced JPEG frames for a video attachment. */
  extractFrames?: (
    videoPath: string,
    options: { maxFrames: number; fps: number },
    signal: AbortSignal
  ) => Promise<string[]>
}

export interface ChatRequest {
  model: string
  messages: readonly Message[]
  imagePaths?: readonly string[] | null
  videoPaths?: readonly string[] | null
  documentPaths?: readonly string[] | null
  /**
   * Whether the caller shows reasoning. Chat start alone sets it; a CLI engine's
   * reasoning then arrives inline as `<think>…</think>`. Without it none is emitted, so the
   * `collect` callers that parse JSON see the answer alone.
   */
  includeReasoning?: boolean
}

export class ApiClient {
  private readonly controller = new AbortController()
  private readonly provider: string
  private readonly rawBaseUrl: string
  private readonly providerConfig: ProviderConfig
  private readonly googleApiKey: string | null
  private readonly ollamaKeepAlive: number | null
  private readonly unloadAfterResponse: boolean
  private readonly customProviderNames: ReadonlySet<string>
  private readonly fetchImpl: typeof fetch
  /** The caller's fixed connect budget (`requestTimeoutMs`), or null to follow the config. */
  private readonly fixedTimeoutMs: number | null
  private readonly configuredTimeoutMs: () => number | null
  private readonly localEnhancer: LocalEnhancerOptions | null
  private readonly localEnhancerSettings: LocalEnhancerSettings

  /**
   * `APIClient.lastGenerationStats` — the llama.cpp
   * timings block from the most recent Local Enhancer answer, or the
   * token usage a CLI engine reported for its last turn. Null for every other
   * provider, which is exactly what the Dart does.
   */
  lastGenerationStats: GenerationStats | null = null

  constructor(options: ApiClientOptions) {
    this.provider = options.provider
    this.rawBaseUrl = options.baseUrl
    this.providerConfig = options.providerConfig
    this.googleApiKey = options.googleApiKey ?? null
    this.ollamaKeepAlive = options.ollamaKeepAlive ?? null
    this.unloadAfterResponse = options.unloadAfterResponse ?? false
    this.customProviderNames = options.customProviderNames ?? new Set<string>()
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch
    this.fixedTimeoutMs = options.requestTimeoutMs ?? null
    this.configuredTimeoutMs = options.configuredTimeoutMs ?? ((): null => null)
    this.localEnhancer = options.localEnhancer ?? null
    // The model is read against the catalogue in use, so one it added is kept as chosen.
    this.localEnhancerSettings = localEnhancerSettings(options.providerConfig, localEnhancerModels().ids)
  }

  /** The connect budget for a request starting now: the caller's, the user's, or 300 s. */
  private get requestTimeoutMs(): number {
    return this.fixedTimeoutMs ?? this.configuredTimeoutMs() ?? REQUEST_TIMEOUT_MS
  }

  /** The idle budget between two chunks of a stream starting now: the user's, or 300 s. */
  private get streamIdleTimeoutMs(): number {
    return this.configuredTimeoutMs() ?? RESPONSE_IDLE_TIMEOUT_MS
  }

  /**
   * Aborts any in-flight request issued by this client. the
   * Stop button must halt the request itself, not merely stop rendering.
   */
  cancel(reason = 'Cancelled by user'): void {
    if (!this.controller.signal.aborted) this.controller.abort(reason)
  }

  get isCancelled(): boolean {
    return this.controller.signal.aborted
  }

  private throwIfCancelled(): void {
    if (this.controller.signal.aborted) throw new GenerationCancelledError()
  }

  /**
   * `work`'s result, or a cancellation as soon as Stop is pressed, whichever comes first.
   * `work` itself is not interrupted; its owner decides what becomes of it.
   */
  private untilCancelled<T>(work: Promise<T>): Promise<T> {
    const signal = this.controller.signal
    if (signal.aborted) return Promise.reject(new GenerationCancelledError())
    return new Promise<T>((resolve, reject) => {
      const onAbort = (): void => reject(new GenerationCancelledError())
      signal.addEventListener('abort', onAbort, { once: true })
      work.then(resolve, reject).finally(() => signal.removeEventListener('abort', onAbort))
    })
  }

  /** The provider an error names. */
  private get errorProvider(): string {
    return this.provider === LOCAL_ENHANCER_PROVIDER_ID ? LOCAL_ENHANCER_LABEL : this.provider
  }

  /** Trailing slashes stripped — see urls.ts and */
  private get baseUrl(): string {
    return stripTrailingSlashes(this.rawBaseUrl)
  }

  private get openAiCompatBaseUrl(): string {
    return openAiCompatBaseUrl(this.baseUrl)
  }

  private get isVertex(): boolean {
    return isVertexEndpoint(this.baseUrl)
  }

  /** The provider, its base URL and its key, for the shared endpoint helpers (endpoints.ts). */
  private get credentials(): ProviderCredentials {
    return {
      provider: this.provider,
      baseUrl: this.rawBaseUrl,
      providerConfig: this.providerConfig,
      googleApiKey: this.googleApiKey
    }
  }

  /** `APIClient._effectiveGoogleApiKey`. */
  private get effectiveGoogleApiKey(): string {
    return effectiveGoogleApiKey(this.credentials)
  }

  private get apiKey(): string {
    return providerApiKey(this.credentials)
  }

  /**
   * `connectTimeout` as a per-request controller chained
   * to the cancellation one.
   *
   * The two must stay distinguishable. Aborting the shared controller on
   * timeout would leave `isCancelled` true, and `streamChat`'s catch would
   * return silently — the user would see an empty bubble and a "cancelled"
   * state for what is really an unreachable server, which is exactly when the
   * fix-steps text matters most.
   */
  private async request(
    url: string,
    init: RequestInit,
    timeoutMs = this.requestTimeoutMs
  ): Promise<Response> {
    this.throwIfCancelled()
    const expiry = new AbortController()
    let timedOut = false
    const timeout = setTimeout(() => {
      timedOut = true
      expiry.abort('timeout')
    }, timeoutMs)

    // A composite signal, so the returned body stays abortable by Stop for as
    // long as it streams — the timeout only bounds the wait for headers, which
    // is where `clearTimeout` below ends it.
    const signal = AbortSignal.any([this.controller.signal, expiry.signal])

    try {
      return await this.fetchImpl(url, { ...init, signal })
    } catch (cause) {
      // A user Stop that lands in the same tick still wins: it is the reason
      // the caller is unwinding, and reporting a timeout would be wrong.
      if (timedOut && !this.controller.signal.aborted) throw new RequestTimeoutError('connect')
      // The URL can carry the key (`?key=`): never let a message quote it.
      throw withoutQueryCredentials(cause)
    } finally {
      clearTimeout(timeout)
    }
  }

  // ══════════════════════════════════════════════════════════
  // Model listing
  // ══════════════════════════════════════════════════════════

  /** `APIClient.getAvailableModels`. */
  async listModels(): Promise<ModelInfo[]> {
    try {
      // LangChain's `fetchModels` returns an empty list for every provider it
      // handles, so the original always falls
      // through to the Dio-based fetchers below. Reproduced by not calling it.
      switch (this.provider) {
        case 'Ollama':
          return await this.listOllamaModels()
        case 'LM Studio':
          return await this.listLmStudioModels()
        case 'Koboldcpp':
          return await this.listKoboldcppModels()
        case 'Google':
          return await this.listGoogleModels()
        case 'Vertex AI':
          return [...STATIC_VERTEX_AI_MODELS]
        case 'OpenAI':
          return await this.listOpenAiModels()
        case 'Anthropic':
          return await this.listAnthropicModels()
        case 'Mistral':
          return await this.listMistralModels()
        case 'NVIDIA':
          return await this.listNvidiaModels()
        case 'OmniRoute':
          return await this.listOmniRouteModels()
        case 'Free':
          return await this.listFreeModels()
        case LOCAL_ENHANCER_PROVIDER_ID:
          // `_getWan2GPModels` answers from the
          // catalogue: its GGUF builds exist whether or not a server is up. Since
          // the catalogue in use, the seven among its entries. Audio
          // stays false: this path sends a video's frames and transcript, never sound.
          // The user's own files MAIN lists come after the catalogue's entries, by their display names
          // (plain text), once the list was walked at least once.
          return [...localEnhancerModels().models, ...(await localEnhancerOwnModelsListed())].map((model) => ({
            id: model.id,
            name: model.label,
            backends: ['gguf'],
            supportsImage: model.supportsImage,
            supportsVideo: model.supportsVideo,
            supportsAudio: false,
            supportsThinking: model.supportsThinking,
            defaultBackend: 'gguf'
          }))
        // OpenAI-compatible providers that use the /v1/models endpoint.
        case 'OpenRouter':
        case 'Groq':
        case 'Together':
        case 'SwiftRouter':
          return await this.listOpenAiCompatModels()
        default:
          return await this.listOpenAiCompatModels()
      }
    } catch (error) {
      if (error instanceof ApiError) throw error
      throw new ApiError(
        formatConnectionError(error, this.provider, this.baseUrl),
        this.provider
      )
    }
  }

  private async json(url: string, headers: Record<string, string> = {}): Promise<unknown> {
    const response = await this.request(url, { method: 'GET', headers }, MODEL_LIST_TIMEOUT_MS)
    if (!response.ok) {
      throw new ApiError(
        `HTTP ${response.status} from ${redactQueryCredentials(url)}`,
        this.provider,
        response.status
      )
    }
    // Annotated rather than asserted, so the value stays `unknown` even if the
    // lib's `json` signature widens to `any`.
    const parsed: unknown = await response.json()
    return parsed
  }

  private static list(value: unknown, key?: string): unknown[] {
    if (Array.isArray(value)) return value
    if (key && typeof value === 'object' && value !== null) {
      const inner = (value as Record<string, unknown>)[key]
      if (Array.isArray(inner)) return inner
    }
    return []
  }

  private static plain(id: string, name?: string): ModelInfo {
    return {
      id,
      name: name ?? id,
      backends: [],
      supportsImage: false,
      supportsVideo: false,
      supportsAudio: false,
      supportsThinking: false,
      defaultBackend: null
    }
  }

  /** The Free relay accepts both list shapes. */
  private async listFreeModels(): Promise<ModelInfo[]> {
    const raw = await this.json(`${this.baseUrl}/models`)
    const list = ApiClient.list(raw, 'data')
    return list.map((entry) => {
      const record = entry as Record<string, unknown>
      const id = (record['id'] ?? record['name'] ?? '') as string
      return ApiClient.plain(id)
    })
  }

  private async listOpenAiCompatModels(): Promise<ModelInfo[]> {
    const headers: Record<string, string> = {}
    if (this.apiKey.length > 0) headers['Authorization'] = `Bearer ${this.apiKey}`
    const raw = await this.json(`${this.openAiCompatBaseUrl}/models`, headers)
    return ApiClient.list(raw, 'data').map((entry) =>
      ApiClient.plain(((entry as Record<string, unknown>)['id'] ?? '') as string)
    )
  }

  private async listOllamaModels(): Promise<ModelInfo[]> {
    const raw = await this.json(`${this.baseUrl}/api/tags`)
    return ApiClient.list(raw, 'models').map((entry) =>
      ApiClient.plain((entry as Record<string, unknown>)['name'] as string)
    )
  }

  /** LM Studio hides koboldcpp-owned models. */
  private async listLmStudioModels(): Promise<ModelInfo[]> {
    const raw = await this.json(`${this.baseUrl}/v1/models`)
    return ApiClient.list(raw, 'data')
      .filter((entry) => !String((entry as Record<string, unknown>)['owned_by']).includes('koboldcpp'))
      .map((entry) => ApiClient.plain((entry as Record<string, unknown>)['id'] as string))
  }

  /** Koboldcpp keeps only its own. */
  private async listKoboldcppModels(): Promise<ModelInfo[]> {
    const raw = await this.json(`${this.baseUrl}/v1/models`)
    return ApiClient.list(raw, 'data')
      .filter((entry) => String((entry as Record<string, unknown>)['owned_by']).includes('koboldcpp'))
      .map((entry) => ApiClient.plain((entry as Record<string, unknown>)['id'] as string))
  }

  private async listGoogleModels(): Promise<ModelInfo[]> {
    // Note the original reads the *legacy* key first here, unlike
    // `_effectiveGoogleApiKey`. Preserved.
    const apiKey = this.googleApiKey ?? this.providerConfig.api_key ?? ''
    if (this.isVertex) {
      // Vertex AI model listing requires OAuth2, not API key auth.
      return [...STATIC_VERTEX_AI_MODELS]
    }
    if (apiKey.length === 0) return [...STATIC_GOOGLE_MODELS]
    try {
      const raw = await this.json(
        `${this.baseUrl}/v1beta/models?key=${encodeURIComponent(apiKey)}`
      )
      const result: ModelInfo[] = []
      for (const entry of ApiClient.list(raw, 'models')) {
        const record = entry as Record<string, unknown>
        const methods = Array.isArray(record['supportedGenerationMethods'])
          ? (record['supportedGenerationMethods'] as string[])
          : []
        if (!methods.includes('generateContent')) continue
        const name = asString(record['name']).replace(/^models\//, '')
        const displayName = (record['displayName'] as string | undefined) ?? name
        result.push(ApiClient.plain(name, displayName))
      }
      return result.length > 0 ? result : [...STATIC_GOOGLE_MODELS]
    } catch {
      return [...STATIC_GOOGLE_MODELS]
    }
  }

  private async listOpenAiModels(): Promise<ModelInfo[]> {
    if (this.apiKey.length === 0) return [...STATIC_OPENAI_MODELS]
    try {
      const raw = await this.json(`${this.openAiCompatBaseUrl}/models`, {
        Authorization: `Bearer ${this.apiKey}`
      })
      const result: ModelInfo[] = []
      for (const entry of ApiClient.list(raw, 'data')) {
        const id = asString((entry as Record<string, unknown>)['id'])
        if (isOpenAiChatModel(id)) result.push(ApiClient.plain(id))
      }
      result.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
      return result.length > 0 ? result : [...STATIC_OPENAI_MODELS]
    } catch {
      return [...STATIC_OPENAI_MODELS]
    }
  }

  private async listAnthropicModels(): Promise<ModelInfo[]> {
    if (this.apiKey.length === 0) return [...STATIC_ANTHROPIC_MODELS]
    try {
      const raw = await this.json(`${this.openAiCompatBaseUrl}/models`, {
        'x-api-key': this.apiKey,
        'anthropic-version': '2023-06-01'
      })
      const result = ApiClient.list(raw, 'data').map((entry) => {
        const record = entry as Record<string, unknown>
        const id = asString(record['id'])
        return ApiClient.plain(id, (record['display_name'] as string | undefined) ?? id)
      })
      return result.length > 0 ? result : [...STATIC_ANTHROPIC_MODELS]
    } catch {
      return [...STATIC_ANTHROPIC_MODELS]
    }
  }

  private async listMistralModels(): Promise<ModelInfo[]> {
    if (this.apiKey.length === 0) return [...STATIC_MISTRAL_MODELS]
    try {
      const raw = await this.json(`${this.openAiCompatBaseUrl}/models`, {
        Authorization: `Bearer ${this.apiKey}`
      })
      const result: ModelInfo[] = []
      for (const entry of ApiClient.list(raw, 'data')) {
        const record = entry as Record<string, unknown>
        const id = asString(record['id'])
        const caps = record['capabilities']
        if (
          typeof caps === 'object' &&
          caps !== null &&
          (caps as Record<string, unknown>)['completion_chat'] !== true
        ) {
          continue
        }
        result.push(ApiClient.plain(id))
      }
      return result.length > 0 ? result : [...STATIC_MISTRAL_MODELS]
    } catch {
      return [...STATIC_MISTRAL_MODELS]
    }
  }

  private async listNvidiaModels(): Promise<ModelInfo[]> {
    if (this.apiKey.length === 0) return [...STATIC_NVIDIA_MODELS]
    try {
      const raw = await this.json(`${this.openAiCompatBaseUrl}/models`, {
        Authorization: `Bearer ${this.apiKey}`
      })
      const seen = new Set<string>()
      const result: ModelInfo[] = []
      for (const entry of ApiClient.list(raw, 'data')) {
        const id = asString((entry as Record<string, unknown>)['id'])
        if (id.length === 0 || seen.has(id)) continue
        seen.add(id)
        result.push(ApiClient.plain(id))
      }
      result.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
      return result.length > 0 ? result : [...STATIC_NVIDIA_MODELS]
    } catch {
      return [...STATIC_NVIDIA_MODELS]
    }
  }

  /**
   * `APIClient._getOmniRouteModels`: the `auto/*`
   * routing entries first, then whatever the local gateway advertises,
   * de-duplicated by id. Falls back to the routing entries alone when the
   * gateway is not running, so the picker is never empty.
   */
  private async listOmniRouteModels(): Promise<ModelInfo[]> {
    try {
      const live = await this.listOpenAiCompatModels()
      const seen = new Set<string>()
      const result: ModelInfo[] = []
      for (const model of [...STATIC_OMNIROUTE_MODELS, ...live]) {
        if (model.id.length === 0 || seen.has(model.id)) continue
        seen.add(model.id)
        result.push(model)
      }
      return result
    } catch {
      return [...STATIC_OMNIROUTE_MODELS]
    }
  }

  // ══════════════════════════════════════════════════════════
  // Chat
  // ══════════════════════════════════════════════════════════

  /** `APIClient.generateChatResponse`. */
  async *streamChat(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    try {
      this.validateMediaSupport(request)

      const videoPaths = request.videoPaths ?? null
      const documentPaths = request.documentPaths ?? null

      // Bypass LangChain for Google when video/document is attached, Vertex is
      // configured, or any custom Google option is active — LangChain ignores
      // those and uses the standard endpoint.
      const googleNeedsCustomPath =
        this.provider === 'Google' &&
        ((videoPaths !== null && videoPaths.length > 0) ||
          (documentPaths !== null && documentPaths.length > 0) ||
          this.isVertex ||
          this.providerConfig.google_thinking_level != null ||
          (this.providerConfig.google_search_grounding ?? false) ||
          (this.providerConfig.google_safety_off ?? false))

      if (
        isLangChainProvider(this.provider, this.customProviderNames) &&
        !googleNeedsCustomPath &&
        this.provider !== 'NVIDIA'
      ) {
        yield* this.streamLangChainEquivalent(request)
        return
      }

      switch (this.provider) {
        case 'Google':
          yield* this.streamGoogle(request)
          return
        case 'Vertex AI':
          yield* this.streamVertex(request)
          return
        case 'Ollama':
          yield* this.streamOllama(request)
          return
        case 'LM Studio':
          yield* this.streamLmStudio(request)
          if (this.unloadAfterResponse) await this.unloadLmStudioModel()
          return
        case 'Koboldcpp':
          yield* this.streamKoboldcpp(request)
          return
        case UNSLOTH_PROVIDER_ID:
          yield* this.streamUnsloth(request)
          // After a reply that finished, never one stopped or failed; not awaited, so the
          // answer ends as soon as its last chunk does.
          if (this.providerConfig.unload_after_response === true) this.unloadUnslothModel(request.model)
          return
        case 'Free':
          yield* this.streamFree(request)
          return
        case LOCAL_ENHANCER_PROVIDER_ID:
          yield* this.streamLocalEnhancer(request)
          return
        case 'NVIDIA':
          yield* this.streamNvidia(request)
          return
        default:
          throw new ApiError(`Unknown provider: ${this.provider}`)
      }
    } catch (error) {
      // User-initiated cancellation terminates the stream silently — the UI
      // already reflects the cancelled state; surfacing an error is noise.
      if (isCancel(error)) return
      if (this.isCancelled) return
      if (error instanceof ApiError) throw error
      throw new ApiError(
        formatConnectionError(error, this.provider, this.baseUrl),
        this.provider
      )
    }
  }

  /**
   * `APIClient._validateMediaSupport`.
   */
  private validateMediaSupport(request: ChatRequest): void {
    const hasVideo = (request.videoPaths?.length ?? 0) > 0
    const hasDocument = (request.documentPaths?.length ?? 0) > 0

    if (hasDocument && this.provider !== 'Google') {
      throw new ApiError(
        'PDF/document input is currently supported only by Google ' +
          'Gemini models in this app. Switch to a Google Gemini model or use ' +
          'a text extraction workflow.',
        this.errorProvider
      )
    }

    if (hasVideo && this.provider !== 'Google' && this.provider !== LOCAL_ENHANCER_PROVIDER_ID) {
      throw new ApiError(
        'Video input is currently supported only by Google Gemini ' +
          `or ${LOCAL_ENHANCER_LABEL}'s video-capable models in this app.`,
        this.errorProvider
      )
    }
  }

  private async streamingResponse(
    url: string,
    headers: Readonly<Record<string, string>>,
    body: unknown,
    label: string
  ): Promise<Response> {
    const response = await this.request(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...headers },
      body: JSON.stringify(body)
    })
    if (response.status >= 400) {
      const errorBody = await readStreamBody(response.body)
      throw new ApiError(
        `${label} API error ${response.status}: ${errorBody}`,
        this.provider,
        response.status
      )
    }
    if (response.body === null) {
      throw new ApiError(`${label} returned an empty response body`, this.provider)
    }
    return response
  }

  // ══════════════════════════════════════════════════════════
  // Local Enhancer
  // ══════════════════════════════════════════════════════════

  /**
   * `_resolveWan2GPImagePaths` / `_resolveWan2GPVideoPaths`:
   * an explicit list wins, otherwise the last user
   * message's own attachments are used.
   */
  private static resolveAttachments(
    messages: readonly Message[],
    explicit: readonly string[] | null | undefined,
    pick: (message: Message) => readonly { path: string }[] | null | undefined
  ): string[] {
    if (explicit && explicit.length > 0) return [...explicit]
    const lastUser = [...messages].reverse().find((m) => m.role === 'user') ?? messages.at(-1)
    const fallback = (lastUser === undefined ? null : pick(lastUser)) ?? []
    return fallback.map((item) => item.path)
  }

  /**
   * `_generateWan2GP`.
   *
   * One non-streaming `POST /v1/chat/completions` against the llama-server the
   * runtime started, whose whole answer is stripped of hidden reasoning and
   * yielded as a single chunk — the Dart shape, kept because the llama.cpp
   * statistics block only exists on a non-streamed response.
   */
  private async *streamLocalEnhancer(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    const runtime = this.localEnhancer
    // `wan2gpEnsureServerFn` wins over the captured URL. The
    // wait is cut short by Stop: starting a model can take a while, and the run should end
    // when the user says so, not when the server is finally up.
    const server =
      runtime === null
        ? null
        : runtime.ensureServer === undefined
          ? runtime.server
          : await this.untilCancelled(runtime.ensureServer())
    if (runtime === null || server === null) {
      // An own file that is gone or changed since it was listed is said to be, in the app's words.
      const problem = await localEnhancerRequestProblem(request.model)
      throw new ApiError(problem ?? `${LOCAL_ENHANCER_LABEL} is not running. Load a model first.`, LOCAL_ENHANCER_LABEL)
    }
    const settings = this.localEnhancerSettings

    const imagePaths = ApiClient.resolveAttachments(
      request.messages,
      request.imagePaths,
      (m) => m.images
    )
    const videoPaths = ApiClient.resolveAttachments(
      request.messages,
      request.videoPaths,
      (m) => m.videos
    )

    // The catalogue in use's entry, a model it added as much as one of the seven. Or a
    // listed own file, read once its server is up, so its pictures and window are what the server confirmed.
    const spec = localEnhancerModelFacts(request.model)

    const hasVideo = videoPaths.length > 0
    const hasImage = imagePaths.length > 0
    if (hasVideo && !(spec?.supportsVideo ?? false)) {
      throw new ApiError(LOCAL_ENHANCER_NO_VIDEO, LOCAL_ENHANCER_LABEL)
    }
    // A picture to a model known not to see one (an own file whose server confirmed no vision, or with no
    // projector) is refused in the app's words, never sent for the server to fail on. One whose projector no server has
    // tried yet is not known not to: another model's server is the one running, and it is used as it is.
    if (hasImage && !hasVideo && spec !== null && !spec.supportsImage && !localEnhancerPicturesUnknown(request.model)) {
      throw new ApiError(LOCAL_ENHANCER_NO_PICTURES, LOCAL_ENHANCER_LABEL)
    }

    const lastUser =
      [...request.messages].reverse().find((m) => m.role === 'user') ??
      request.messages.at(-1)
    const rawPrompt = (lastUser?.content ?? '').trim()
    const prompt = rawPrompt.toLowerCase() === 'analyze' ? '' : rawPrompt

    const modeKey = runtime.autoMode
      ? autoDetectMode({
          hasImage,
          // The Dart passes `null` for the video list here, so an attached video
          // never reaches the `V*` arms. Preserved:
          // the video system prompt is chosen by `hasVideo` a few lines below.
          hasVideo: false,
          prompt,
          generationOutputType: runtime.generationOutputType
        })
      : settings.mode

    const systemPrompt =
      runtime.customSystemPrompt.length > 0
        ? runtime.customSystemPrompt
        : hasVideo
          ? systemPromptForVideoAnalysis(modeKey)
          : systemPromptForMode(modeKey)

    const chatMessages: Record<string, unknown>[] = [
      { role: 'system', content: systemPrompt }
    ]

    let framePaths: string[] | null = null
    try {
      if (hasVideo) {
        this.throwIfCancelled()
        const source = videoPaths[0]!
        if (runtime.extractFrames === undefined) {
          throw new ApiError('Could not extract frames from the video file.', LOCAL_ENHANCER_LABEL)
        }
        framePaths = await runtime.extractFrames(
          source,
          {
            maxFrames: maxVideoFrames(spec?.contextLength ?? 32768),
            fps: settings.videoFps
          },
          this.controller.signal
        )
        if (framePaths.length === 0) {
          throw new ApiError('Could not extract frames from the video file.', LOCAL_ENHANCER_LABEL)
        }

        const parts: Record<string, unknown>[] = []
        for (const framePath of framePaths) {
          this.throwIfCancelled()
          const bytes = await readFile(framePath)
          parts.push({
            type: 'image_url',
            image_url: { url: `data:image/jpeg;base64,${bytes.toString('base64')}` }
          })
        }
        parts.push({
          type: 'text',
          text:
            prompt.length === 0
              ? 'These are evenly-spaced frames from a video clip. ' +
                'Study them as a continuous Scene , ' +
                'Do NOT describe each frame individually.'
              : prompt
        })
        chatMessages.push({ role: 'user', content: parts })
      } else if (hasImage) {
        this.throwIfCancelled()
        const source = imagePaths[0]!
        const bytes = await readFile(source)
        const dataUrl = `data:${langChainMimeForPath(source)};base64,${bytes.toString('base64')}`
        chatMessages.push({
          role: 'user',
          content: [
            { type: 'text', text: prompt.length === 0 ? 'Describe this image.' : prompt },
            { type: 'image_url', image_url: { url: dataUrl } }
          ]
        })
      } else {
        chatMessages.push({
          role: 'user',
          content: prompt.length === 0 ? 'Generate a prompt.' : prompt
        })
      }

      const body: Record<string, unknown> = {
        model: request.model,
        messages: chatMessages,
        stream: false,
        ...localEnhancerSamplingOptions(settings, spec)
      }

      const response = await this.request(
        `${stripTrailingSlashes(server.baseUrl)}/v1/chat/completions`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', ...localEnhancerAuthHeaders(server) },
          body: JSON.stringify(body)
        }
      )
      if (response.status >= 400) {
        const errorBody = await readStreamBody(response.body)
        throw new ApiError(
          `Local inference error ${response.status}: ${errorBody}`,
          LOCAL_ENHANCER_LABEL,
          response.status
        )
      }

      const payload: unknown = await response.json()
      const rawChoices = asRecord(payload)['choices']
      const choices: unknown[] = Array.isArray(rawChoices) ? (rawChoices as unknown[]) : []
      const first = choices[0]
      if (first === undefined) return

      this.lastGenerationStats = generationStatsFromLlamaCpp(payload)
      yield stripHiddenReasoning(
        contentToText(asRecord(asRecord(first)['message'])['content']).trim()
      )
    } finally {
      // Best effort: a leftover frame is a wasted megabyte, never a failed run.
      if (framePaths !== null && framePaths.length > 0) {
        for (const framePath of framePaths) {
          await rm(framePath, { force: true }).catch(() => undefined)
        }
        await rm(dirname(framePaths[0]!), { recursive: true, force: true }).catch(
          () => undefined
        )
      }
    }
  }

  private async *streamFree(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    const endpoint = openAiChatEndpoint(this.credentials)
    const messages = await formatMessagesOpenAi(request.messages, request.imagePaths ?? null)
    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      { model: request.model, messages, stream: true },
      endpoint.label
    )
    yield* parseOpenAiStream(response.body!, this.controller.signal, this.streamIdleTimeoutMs)
  }

  private async *streamNvidia(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    // Refuses a missing key before any image is read.
    const endpoint = openAiChatEndpoint(this.credentials)
    const messages = await formatMessagesOpenAi(request.messages, request.imagePaths ?? null)
    const payload: Record<string, unknown> = {
      model: request.model,
      messages,
      stream: true,
      ...openAiChatBodyDefaults(this.provider, request.model, this.providerConfig)
    }

    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      payload,
      endpoint.label
    )
    yield* parseOpenAiStream(response.body!, this.controller.signal, this.streamIdleTimeoutMs)
  }

  private async *streamOllama(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    const messages = await formatMessagesOllama(request.messages, request.imagePaths ?? null)
    const payload: Record<string, unknown> = {
      model: request.model,
      messages,
      stream: true
    }
    if (this.ollamaKeepAlive !== null) payload['keep_alive'] = this.ollamaKeepAlive

    const endpoint = ollamaChatEndpoint(this.credentials)
    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      payload,
      endpoint.label
    )
    yield* parseOllamaStream(response.body!, this.controller.signal, this.streamIdleTimeoutMs)
  }

  private async *streamLmStudio(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    const messages = await formatMessagesOpenAi(request.messages, request.imagePaths ?? null)
    const endpoint = openAiChatEndpoint(this.credentials)
    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      {
        model: request.model,
        messages,
        stream: true,
        ...openAiChatBodyDefaults(this.provider, request.model, this.providerConfig)
      },
      endpoint.label
    )
    yield* parseOpenAiStream(response.body!, this.controller.signal, this.streamIdleTimeoutMs)
  }

  /**
   * Unsloth Studio: its OpenAI-compatible chat under the stored key, with `enable_tools`
   * from the card's switch (`openAiChatBodyDefaults`).
   */
  private async *streamUnsloth(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    const messages = await formatMessagesOpenAi(request.messages, request.imagePaths ?? null)
    const endpoint = openAiChatEndpoint(this.credentials)
    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      {
        model: request.model,
        messages,
        stream: true,
        ...openAiChatBodyDefaults(this.provider, request.model, this.providerConfig)
      },
      endpoint.label
    )
    yield* parseOpenAiStream(response.body!, this.controller.signal, this.streamIdleTimeoutMs)
  }

  private async *streamKoboldcpp(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    const messages = await formatMessagesOpenAi(request.messages, request.imagePaths ?? null)
    const endpoint = openAiChatEndpoint(this.credentials)
    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      {
        model: request.model,
        messages,
        stream: true,
        ...openAiChatBodyDefaults(this.provider, request.model, this.providerConfig)
      },
      endpoint.label
    )
    yield* parseOpenAiStream(response.body!, this.controller.signal, this.streamIdleTimeoutMs)
  }

  /** Including the three-attempt retry ladder. */
  private async *streamGoogle(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    const uploadedFiles: { uri: string; mimeType: string }[] = []
    for (const path of request.videoPaths ?? []) {
      uploadedFiles.push({ uri: await this.uploadFileToGoogle(path), mimeType: mimeTypeForPath(path) })
    }
    for (const path of request.documentPaths ?? []) {
      uploadedFiles.push({ uri: await this.uploadFileToGoogle(path), mimeType: mimeTypeForPath(path) })
    }

    const contents = await formatMessagesGoogle(
      request.messages,
      request.imagePaths ?? null,
      uploadedFiles.length > 0 ? uploadedFiles : null
    )

    const endpoint = geminiStreamEndpoint(this.credentials, request.model, 'custom')
    yield* this.streamGeminiWithRetry({
      url: () => endpoint.url,
      headers: endpoint.headers,
      contents,
      safetySettings: GOOGLE_SAFETY_SETTINGS_OFF,
      label: endpoint.label
    })
  }

  /** No uploaded-file support on Vertex. */
  private async *streamVertex(request: ChatRequest): AsyncGenerator<string> {
    this.throwIfCancelled()
    const contents = await formatMessagesGoogle(
      request.messages,
      request.imagePaths ?? null,
      null
    )
    const endpoint = vertexStreamEndpoint(this.credentials, request.model)
    yield* this.streamGeminiWithRetry({
      url: () => endpoint.url,
      headers: endpoint.headers,
      contents,
      safetySettings: VERTEX_SAFETY_SETTINGS_OFF,
      label: endpoint.label
    })
  }

  private async *streamGeminiWithRetry(spec: {
    url: () => string
    headers: Readonly<Record<string, string>>
    contents: unknown
    safetySettings: readonly { category: string; threshold: string }[]
    label: string
  }): AsyncGenerator<string> {
    const thinkingLevel = this.providerConfig.google_thinking_level
    const searchGrounding = this.providerConfig.google_search_grounding ?? false
    const safetyOff = this.providerConfig.google_safety_off ?? false

    let retries = 0
    while (retries < 3) {
      try {
        const generationConfig: Record<string, unknown> = {
          temperature: 0.9,
          topK: 1,
          topP: 1,
          maxOutputTokens: 65535
        }
        if (thinkingLevel != null) {
          generationConfig['thinkingConfig'] = { thinkingLevel }
        }

        const payload: Record<string, unknown> = {
          contents: spec.contents,
          generationConfig
        }
        if (safetyOff) payload['safetySettings'] = spec.safetySettings
        if (searchGrounding) payload['tools'] = [{ googleSearch: {} }]

        const response = await this.streamingResponse(
          spec.url(),
          spec.headers,
          payload,
          spec.label
        )
        yield* parseGoogleStream(
          response.body!,
          this.controller.signal,
          (reason) => {
            throw new ApiError(`Content blocked: ${reason}`, spec.label)
          },
          this.streamIdleTimeoutMs
        )
        return
      } catch (error) {
        // Don't retry if the user cancelled mid-request.
        if (this.isCancelled || isCancel(error)) throw error
        // Nor on a 4xx. Dart's `validateStatus: status < 500`
        // let a 4xx resolve as a normal response, so the
        // ladder only ever caught transport failures and 5xx. Retrying a bad
        // key or a malformed request three times just spends three more
        // credentialed calls and ~6s of dead UI to reach the same error.
        if (error instanceof ApiError && isPermanentStatus(error.statusCode)) throw error
        retries += 1
        if (retries >= 3) throw error
        await this.delay(retries * 2000)
      }
    }
  }

  private async delay(ms: number): Promise<void> {
    this.throwIfCancelled()
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.controller.signal.removeEventListener('abort', onAbort)
        resolve()
      }, ms)
      const onAbort = (): void => {
        clearTimeout(timer)
        reject(new GenerationCancelledError())
      }
      this.controller.signal.addEventListener('abort', onAbort, { once: true })
    })
    this.throwIfCancelled()
  }

  // ── LangChain-equivalent native clients ────────────────────────────────

  private async *streamLangChainEquivalent(request: ChatRequest): AsyncGenerator<string> {
    switch (this.provider) {
      case 'Google':
        yield* this.streamGoogleLangChain(request)
        return
      case 'Anthropic':
        yield* this.streamAnthropic(request)
        return
      case 'Mistral':
        yield* this.streamMistral(request)
        return
      default:
        // OpenAI, OpenRouter, Groq, Together, SwiftRouter, MiniMax and every custom
        // provider — all `ChatOpenAI` in `LangChainAdapter.createModel`.
        yield* this.streamOpenAiCompatible(request)
    }
  }

  /**
   * `ChatOpenAI` with `baseUrl: '<base>/v1'` and only `model` in the default
   * options.
   */
  private async *streamOpenAiCompatible(request: ChatRequest): AsyncGenerator<string> {
    const messages = await formatMessagesOpenAi(request.messages, request.imagePaths ?? null)
    const endpoint = openAiChatEndpoint(this.credentials)
    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      { model: request.model, messages, stream: true },
      endpoint.label
    )
    yield* parseOpenAiStream(response.body!, this.controller.signal, this.streamIdleTimeoutMs)
  }

  /** `ChatAnthropic(maxTokens: 4096)`. */
  private async *streamAnthropic(request: ChatRequest): AsyncGenerator<string> {
    const { system, messages } = await formatMessagesAnthropic(
      request.messages,
      request.imagePaths ?? null
    )
    const payload: Record<string, unknown> = {
      model: request.model,
      ...anthropicBodyDefaults(),
      messages,
      stream: true
    }
    if (system !== null) payload['system'] = system

    const endpoint = anthropicMessagesEndpoint(this.credentials)
    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      payload,
      endpoint.label
    )
    yield* parseAnthropicStream(response.body!, this.controller.signal, this.streamIdleTimeoutMs)
  }

  /** `ChatMistralAI` — OpenAI-shaped wire. */
  private async *streamMistral(request: ChatRequest): AsyncGenerator<string> {
    const messages = await formatMessagesOpenAi(request.messages, request.imagePaths ?? null)
    const endpoint = openAiChatEndpoint(this.credentials)
    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      { model: request.model, messages, stream: true },
      endpoint.label
    )
    yield* parseOpenAiStream(response.body!, this.controller.signal, this.streamIdleTimeoutMs)
  }

  /**
   * `ChatGoogleGenerativeAI`: temperature 0.9,
   * topK 1, topP 1, maxOutputTokens 65535, system text as `systemInstruction`.
   */
  private async *streamGoogleLangChain(request: ChatRequest): AsyncGenerator<string> {
    const { systemInstruction, contents } = await formatMessagesGoogleLangChain(
      request.messages,
      request.imagePaths ?? null
    )
    const payload: Record<string, unknown> = {
      contents,
      generationConfig: {
        temperature: 0.9,
        topK: 1,
        topP: 1,
        maxOutputTokens: 65535
      }
    }
    if (systemInstruction !== null) payload['systemInstruction'] = systemInstruction

    const endpoint = geminiStreamEndpoint(this.credentials, request.model, 'langchain')
    const response = await this.streamingResponse(
      endpoint.url,
      endpoint.headers,
      payload,
      endpoint.label
    )
    yield* parseGoogleStream(
      response.body!,
      this.controller.signal,
      (reason) => {
        throw new ApiError(`Content blocked: ${reason}`, 'Google')
      },
      this.streamIdleTimeoutMs
    )
  }

  // ── Google Files resumable upload ──────────

  /**
   * `mimeType` defaults to `mimeTypeForPath`, what the prompt-writer Chat has always uploaded with.
   * The chat agent passes the type of an audio clip or a PDF, which that table does not name
   * (`inputMimeTypeForPath`).
   */
  async uploadFileToGoogle(filePath: string, mimeType: string = mimeTypeForPath(filePath)): Promise<string> {
    this.throwIfCancelled()
    const fileName = basename(filePath)
    const apiKey = this.effectiveGoogleApiKey
    if (apiKey.length === 0) {
      throw new ApiError('Google API key is required for file analysis.', 'Google')
    }
    if (this.isVertex) {
      throw new ApiError(
        'File upload is not supported with the Vertex AI endpoint. ' +
          'Use the Gemini Developer API (generativelanguage.googleapis.com) for file input.',
        'Google'
      )
    }

    const startResponse = await this.request(
      `${this.baseUrl}/upload/v1beta/files?key=${encodeURIComponent(apiKey)}`,
      {
        method: 'POST',
        headers: {
          'X-Goog-Upload-Protocol': 'resumable',
          'X-Goog-Upload-Command': 'start',
          'X-Goog-Upload-Header-Content-Type': mimeType,
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ file: { display_name: fileName } })
      }
    )
    const uploadUrl = startResponse.headers.get('x-goog-upload-url')
    if (uploadUrl === null) {
      throw new ApiError('Google did not return an upload URL', 'Google')
    }

    this.throwIfCancelled()
    // Streamed from disk, never read whole: a video may be up to 2 GB, past what readFile takes.
    const { size } = await stat(filePath)
    const source = createReadStream(filePath)
    const uploadInit: RequestInit & { duplex: 'half' } = {
      method: 'PUT',
      headers: {
        'X-Goog-Upload-Offset': '0',
        'X-Goog-Upload-Command': 'upload, finalize',
        'Content-Length': String(size)
      },
      body: Readable.toWeb(source) as ReadableStream<Uint8Array>,
      duplex: 'half'
    }
    let uploadResponse: Response
    try {
      uploadResponse = await this.request(uploadUrl, uploadInit)
    } finally {
      // A request that failed before reading it all must not keep the file open.
      source.destroy()
    }
    const uploadJson = (await uploadResponse.json()) as {
      file?: { name?: string; uri?: string }
    }
    const resourceName = uploadJson.file?.name
    const fileUri = uploadJson.file?.uri
    if (!resourceName || !fileUri) {
      throw new ApiError('Google upload response was malformed', 'Google')
    }

    for (let i = 0; i < 150; i += 1) {
      this.throwIfCancelled()
      await this.delay(2000)
      const statusResponse = await this.request(
        `${this.baseUrl}/v1beta/${resourceName}?key=${encodeURIComponent(apiKey)}`,
        { method: 'GET' }
      )
      const status = (await statusResponse.json()) as { state?: string }
      if (status.state === 'ACTIVE') return fileUri
      if (status.state === 'FAILED') {
        throw new ApiError('Video processing failed', 'Google')
      }
    }

    throw new ApiError('Video processing timeout', 'Google')
  }

  /**
   * `APIClient._unloadLMStudioModel`. Spawns the
   * `lms` CLI; failures are swallowed exactly as the original does.
   */
  private async unloadLmStudioModel(): Promise<void> {
    try {
      const { execFile } = await import('node:child_process')
      const command = process.platform === 'win32' ? 'lms' : '/usr/local/bin/lms'
      await new Promise<void>((resolve) => {
        execFile(command, ['unload', '--all'], () => resolve())
      })
    } catch {
      // Silent fail - not critical
    }
  }

  /** Unsloth Studio unloads the reply's model; best effort and silent, like LM Studio's. */
  private unloadUnslothModel(model: string): void {
    void unloadUnslothModel(this.credentials, model, this.fetchImpl)
  }

  /** Collects the whole stream, for the non-streaming pipeline helpers. */
  async collect(request: ChatRequest): Promise<string> {
    let buffer = ''
    for await (const chunk of this.streamChat(request)) buffer += chunk
    return buffer
  }
}

export { errorToString }
