import { UNSLOTH_PROVIDER_ID } from '@shared/config'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly provider?: string,
    readonly statusCode?: number
  ) {
    super(message)
    this.name = 'ApiError'
  }

  override toString(): string {
    return this.provider ? `${this.provider} error: ${this.message}` : this.message
  }
}

/** Thrown when the user presses Stop. Terminates the stream silently. */
export class GenerationCancelledError extends Error {
  constructor(reason = 'Generation cancelled') {
    super(reason)
    this.name = 'GenerationCancelledError'
  }
}

/**
 * A request that ran out of time rather than one the user stopped.
 *
 * Dio keeps these apart — `connectTimeout`/`receiveTimeout` raise a
 * `DioException` that `_isConnectionError` recognises 
 * (:117-119), while `cancelToken` raises a cancellation. Sharing one
 * `AbortController` for both would report a timed-out request as "cancelled by
 * the user" and show no error at all, which is precisely the case the
 * fix-steps text exists for.
 */
export class RequestTimeoutError extends Error {
  constructor(readonly phase: 'connect' | 'receive') {
    super(
      phase === 'connect'
        ? 'The request timed out before the server responded.'
        : 'The response stalled and timed out.'
    )
    this.name = 'RequestTimeoutError'
  }
}

export function isCancel(error: unknown): boolean {
  if (error instanceof RequestTimeoutError) return false
  if (error instanceof GenerationCancelledError) return true
  if (error instanceof Error && error.name === 'AbortError') return true
  return false
}

/**
 * `APIClient._isConnectionError`: true for local
 * server connectivity failures.
 */
export function isConnectionError(error: unknown): boolean {
  if (error instanceof ApiError) return false
  // `DioExceptionType.connectionTimeout` / `receiveTimeout`.
  if (error instanceof RequestTimeoutError) return true
  const msg = String(error instanceof Error ? error.message : error).toLowerCase()
  return (
    msg.includes('connection refused') ||
    msg.includes('refused the network connection') ||
    msg.includes('socketexception') ||
    msg.includes('os error') ||
    msg.includes('econnrefused') ||
    msg.includes('enotfound') ||
    msg.includes('ehostunreach') ||
    msg.includes('etimedout') ||
    msg.includes('fetch failed') ||
    msg.includes('terminated')
  )
}

/**
 * `APIClient._formatConnectionError`. Strings are
 * copied byte-for-byte; the sidebar's error card parses the download URLs back
 * out of them.
 */
export function formatConnectionError(
  error: unknown,
  provider: string,
  baseUrl: string
): string {
  if (!isConnectionError(error)) return errorToString(error)
  const urlNote = `Current URL: ${baseUrl}`
  switch (provider) {
    case 'Ollama':
      return (
        'Could not connect to Ollama.\n\n' +
        'Steps to fix:\n' +
        '1. Download and install Ollama from ollama.com\n' +
        '2. Make sure Ollama is running (check the system tray)\n' +
        `3. ${urlNote} (default: http://localhost:11434)\n` +
        '4. Verify the host and port are correct in Settings'
      )
    case 'LM Studio':
      return (
        'Could not connect to LM Studio.\n\n' +
        'Steps to fix:\n' +
        '1. Download and install LM Studio from lmstudio.ai\n' +
        '2. Open LM Studio → Developer tab → Start the local server\n' +
        `3. ${urlNote} (default: http://localhost:1234)\n` +
        '4. Verify the host and port are correct in Settings'
      )
    case 'Koboldcpp':
      return (
        'Could not connect to KoboldCPP.\n\n' +
        'Steps to fix:\n' +
        '1. Download KoboldCPP from github.com/LostRuins/koboldcpp\n' +
        '2. Launch KoboldCPP and load a model\n' +
        `3. ${urlNote} (default: http://localhost:5001)\n` +
        '4. Verify the host and port are correct in Settings'
      )
    case UNSLOTH_PROVIDER_ID:
      return (
        'Could not connect to Unsloth Studio.\n\n' +
        'Steps to fix:\n' +
        '1. Install Unsloth Studio from unsloth.ai\n' +
        '2. Open Unsloth Studio and load a model, or run: unsloth run --model <model>\n' +
        `3. ${urlNote} (default: http://localhost:8888)\n` +
        '4. Verify the host and port are correct in Settings'
      )
    case 'OmniRoute':
      return (
        'Could not connect to OmniRoute.\n\n' +
        'Steps to fix:\n' +
        '1. Install OmniRoute from github.com/diegosouzapw/OmniRoute\n' +
        '2. Start the gateway by running: omniroute\n' +
        `3. ${urlNote} (default: http://localhost:20128)\n` +
        '4. Verify the host and port are correct in Settings'
      )
    default:
      return errorToString(error)
  }
}

export function errorToString(error: unknown): string {
  if (error instanceof ApiError) return error.toString()
  if (error instanceof Error) return error.message
  return String(error)
}

/**
 * A credential carried in a request URL's query string: `?key=…`, Google's and Vertex AI's form,
 * and the other names a key or a signed URL travels under.
 */
export const QUERY_CREDENTIAL = /([?&](?:key|api[_-]?key|access[_-]?token|token|sig|signature)=)[^&\s"'#]+/giu

/** `text` with the value of every query-string credential replaced by `[redacted]`. */
export function redactQueryCredentials(text: string): string {
  return text.replace(QUERY_CREDENTIAL, '$1[redacted]')
}

/**
 * A transport failure made safe to show. `fetch` quotes the whole request URL when it cannot
 * parse it (a base URL saved without its scheme), and Google's and Vertex AI's requests carry the
 * key in that URL. Every message built from the error (`Network error: …`) can reach the renderer
 * (an IPC answer, a chat event), a storyboard manifest on disk, or a model, so the fetch wrappers
 * take the key out here, once, before any of them sees it.
 *
 * The error keeps its `name`, because the error ladders test `name === 'TypeError'` and
 * `isCancel` tests `AbortError`. An error with nothing to take out is returned as it is. Its
 * `cause` is not carried over, since nothing reads it and it can quote the same URL.
 */
export function withoutQueryCredentials(error: unknown): unknown {
  if (!(error instanceof Error)) return error
  const message = redactQueryCredentials(error.message)
  if (message === error.message) return error
  const clean = error instanceof TypeError ? new TypeError(message) : new Error(message)
  clean.name = error.name
  return clean
}
