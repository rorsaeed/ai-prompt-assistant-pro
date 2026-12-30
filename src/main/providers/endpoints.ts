import { UNSLOTH_PROVIDER_ID, type ProviderConfig } from '@shared/config'
import { ApiError } from './errors'
import { usesNvidiaThinkingMode } from './static-models'
import {
  googleContentUrl,
  openAiCompatBaseUrl,
  stripTrailingSlashes,
  vertexContentUrl,
  vertexIsOAuth
} from './urls'

/**
 * Where a chat request goes and how it is authorised, per provider.
 *
 * Extracted from `ApiClient` so the prompt-writer Chat and the agent's model turns
 * (`src/main/agent/`) resolve the key, the base URL, the headers and the endpoint in one
 * place instead of two copies that could drift apart. Every function here returns exactly
 * what `ApiClient`'s stream methods sent before the extraction; `provider-requests.test.ts`
 * holds the wire shape.
 *
 * Everything here runs in MAIN, and the credentials it reads never leave it: an endpoint is
 * consumed by `fetch`, never put in an event, an error or a log. `credentialSecrets` names
 * the values a caller must scrub from any text it surfaces.
 */

/** What a provider's chat request needs to be addressed and authorised. */
export interface ProviderCredentials {
  readonly provider: string
  /** The configured base URL as typed; trailing slashes are stripped here. */
  readonly baseUrl: string
  readonly providerConfig: ProviderConfig
  /** The global Google key, the fallback when the provider has none of its own. */
  readonly googleApiKey?: string | null
}

/** A resolved HTTP endpoint: the URL, the headers that authorise it, and the error label. */
export interface ChatEndpoint {
  readonly url: string
  readonly headers: Readonly<Record<string, string>>
  /** The name an error message gives the provider ("Free API error 500: …"). */
  readonly label: string
}

function base(credentials: ProviderCredentials): string {
  return stripTrailingSlashes(credentials.baseUrl)
}

/** `ApiClient.apiKey`: the provider's own key as stored, untrimmed. */
export function providerApiKey(credentials: ProviderCredentials): string {
  return credentials.providerConfig.api_key ?? ''
}

/** `APIClient._effectiveGoogleApiKey`. */
export function effectiveGoogleApiKey(credentials: ProviderCredentials): string {
  const specific = credentials.providerConfig.api_key
  if (specific && specific.length > 0) return specific.trim()
  return (credentials.googleApiKey ?? '').trim()
}

/**
 * The OpenAI chat-completions endpoint of a provider that speaks that shape: Free, NVIDIA,
 * LM Studio, Koboldcpp, Mistral, and the `ChatOpenAI` family (OpenAI, OpenRouter, Groq,
 * Together, SwiftRouter, OmniRoute and every custom provider).
 *
 * NVIDIA refuses a missing key here, before anything is read or sent, as
 * `_generateNvidia` does.
 */
export function openAiChatEndpoint(credentials: ProviderCredentials): ChatEndpoint {
  const { provider } = credentials
  switch (provider) {
    case 'Free':
      // No auth header.
      return { url: `${base(credentials)}/chat/completions`, headers: {}, label: 'Free' }
    case 'NVIDIA': {
      const apiKey = providerApiKey(credentials).trim()
      if (apiKey.length === 0) {
        throw new ApiError('NVIDIA API key is missing. Add it in API Settings.', provider)
      }
      return {
        url: `${openAiCompatBaseUrl(base(credentials))}/chat/completions`,
        headers: { Authorization: `Bearer ${apiKey}`, Accept: 'text/event-stream' },
        label: 'NVIDIA'
      }
    }
    case 'LM Studio':
    case 'Koboldcpp':
      return { url: `${base(credentials)}/v1/chat/completions`, headers: {}, label: provider }
    case 'Mistral':
      // `ChatMistralAI` sends the header even when the key is blank.
      return {
        url: `${openAiCompatBaseUrl(base(credentials))}/chat/completions`,
        headers: { Authorization: `Bearer ${providerApiKey(credentials)}` },
        label: 'Mistral'
      }
    default: {
      // `ChatOpenAI` with `baseUrl: '<base>/v1'`.
      const apiKey = providerApiKey(credentials)
      const headers: Record<string, string> = {}
      if (apiKey.length > 0) headers['Authorization'] = `Bearer ${apiKey}`
      return {
        url: `${openAiCompatBaseUrl(base(credentials))}/chat/completions`,
        headers,
        label: provider
      }
    }
  }
}

/**
 * The fixed sampling fields a provider's chat-completions body carries beside `model`,
 * `messages` and `stream`, in the order the original sent them (NVIDIA api_client.dart:782-836,
 * LM Studio:886-912, Koboldcpp:914-941). Empty for every other provider.
 *
 * Unsloth Studio is told in every request whether its own server-side tools (web search,
 * code execution) may run: `enable_tools: true` only while the user switched them on in its card
 * (`unsloth_server_tools`), `false` otherwise, so Studio's own default (on) never decides. Client
 * `tools` sent beside `false` are the ordinary OpenAI function calling the agent runs. On, the request also
 * says `permission_mode: 'off'`: measured on Studio 2026.12.6, `enable_tools: true` alone is refused (400,
 * its confirmation gate needs its own event channel, which the app does not speak), and `'off'` runs the
 * tools without asking while keeping Studio's sandbox at its default (`sandbox_level` `high`); only `'full'`
 * would drop it (the measurements).
 */
/**
 * What every request to Unsloth Studio says about its own server-side tools, whatever path sends it:
 * the streams through `openAiChatBodyDefaults` and SVG Studio's one non-streaming request, which Studio would
 * otherwise answer with its tools on (an unset mode on a non-stream "runs the loop").
 */
export function unslothToolFields(providerConfig?: ProviderConfig | null): Record<string, unknown> {
  return providerConfig?.unsloth_server_tools === true
    ? { enable_tools: true, permission_mode: 'off' }
    : { enable_tools: false }
}

export function openAiChatBodyDefaults(
  provider: string,
  model: string,
  providerConfig?: ProviderConfig
): Record<string, unknown> {
  switch (provider) {
    case UNSLOTH_PROVIDER_ID:
      return unslothToolFields(providerConfig)
    case 'NVIDIA': {
      const defaults: Record<string, unknown> = { max_tokens: 8192, temperature: 1.0, top_p: 0.95 }
      if (usesNvidiaThinkingMode(model)) {
        defaults['chat_template_kwargs'] = { thinking_mode: 'disabled' }
      }
      return defaults
    }
    case 'LM Studio':
      return { temperature: 0.7 }
    case 'Koboldcpp':
      return { temperature: 0.7, max_tokens: -1 }
    default:
      return {}
  }
}

/**
 * Unsloth Studio's unload: `POST <base>/v1/unload` with `{ model_path }`, under the same key
 * as its chat. Studio admits it only from a full-access key (an inference-only key is refused), and
 * reloads the model on the next request only while its *Switch model by request* is on.
 */
export function unslothUnloadEndpoint(credentials: ProviderCredentials): ChatEndpoint {
  const apiKey = providerApiKey(credentials).trim()
  const headers: Record<string, string> = {}
  if (apiKey.length > 0) headers['Authorization'] = `Bearer ${apiKey}`
  return { url: `${openAiCompatBaseUrl(base(credentials))}/unload`, headers, label: 'Unsloth' }
}

/** `ChatAnthropic`: the Messages endpoint and its headers. */
export function anthropicMessagesEndpoint(credentials: ProviderCredentials): ChatEndpoint {
  return {
    url: `${openAiCompatBaseUrl(base(credentials))}/messages`,
    headers: { 'x-api-key': providerApiKey(credentials), 'anthropic-version': '2023-06-01' },
    label: 'Anthropic'
  }
}

/** `ChatAnthropic(maxTokens: 4096)`: the fixed fields beside `model` in a Messages body. */
export function anthropicBodyDefaults(): Record<string, unknown> {
  return { max_tokens: 4096 }
}

/** Ollama's native `/api/chat`. */
export function ollamaChatEndpoint(credentials: ProviderCredentials): ChatEndpoint {
  return { url: `${base(credentials)}/api/chat`, headers: {}, label: 'Ollama' }
}

/**
 * The Gemini `streamGenerateContent` endpoint of the Google provider.
 *
 * `route: 'langchain'` is `ChatGoogleGenerativeAI`'s: the
 * key in an `x-goog-api-key` header. `route: 'custom'` is `_generateGoogle`'s:
 * the key in the query string, and a Vertex base URL honoured.
 */
export function geminiStreamEndpoint(
  credentials: ProviderCredentials,
  model: string,
  route: 'langchain' | 'custom'
): ChatEndpoint {
  const apiKey = effectiveGoogleApiKey(credentials)
  if (route === 'langchain') {
    return {
      url: `${base(credentials)}/v1beta/models/${model}:streamGenerateContent?alt=sse`,
      headers: { 'x-goog-api-key': apiKey },
      label: 'Google'
    }
  }
  return {
    url: googleContentUrl(base(credentials), model, 'streamGenerateContent', apiKey),
    headers: {},
    label: 'Google'
  }
}

/**
 * The Vertex AI provider's `streamGenerateContent` endpoint: an
 * OAuth token as a bearer, an API key in `x-goog-api-key` (and the query, as the original).
 */
export function vertexStreamEndpoint(credentials: ProviderCredentials, model: string): ChatEndpoint {
  const key = effectiveGoogleApiKey(credentials)
  return {
    url: vertexContentUrl(base(credentials), model, 'streamGenerateContent', key),
    headers: vertexIsOAuth(key) ? { Authorization: `Bearer ${key}` } : { 'x-goog-api-key': key },
    label: 'Vertex AI'
  }
}
