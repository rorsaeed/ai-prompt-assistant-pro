import { unslothUnloadEndpoint, type ProviderCredentials } from './endpoints'

/**
 * How long an unload may take before the app stops waiting for Studio's answer. Studio's
 * own teardown of a large model takes minutes and is padded so a proxy does not cut it, but the
 * app needs no answer: the request has done its work once Studio has it.
 */
export const UNSLOTH_UNLOAD_TIMEOUT_MS = 120_000

/**
 * Asks Unsloth Studio to unload `model` from memory, the "Unload model after response"
 * choice on its card. Best effort and silent, as LM Studio's unload is: a refusal (an
 * inference-only key, 403; another chat still decoding on the model, 409; a server that is gone)
 * changes nothing the user did. `force_cancel_active` stays false, so a chat another program is
 * running on the same model is never cut short. Resolves to whether Studio answered 2xx, which only
 * the tests read.
 */
export async function unloadUnslothModel(
  credentials: ProviderCredentials,
  model: string,
  fetchImpl: typeof fetch = globalThis.fetch
): Promise<boolean> {
  if (model.trim().length === 0) return false
  try {
    const endpoint = unslothUnloadEndpoint(credentials)
    const response = await fetchImpl(endpoint.url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...endpoint.headers },
      body: JSON.stringify({ model_path: model, force_cancel_active: false }),
      signal: AbortSignal.timeout(UNSLOTH_UNLOAD_TIMEOUT_MS)
    })
    // The body is drained so the connection is released; its words are never read or shown.
    await response.arrayBuffer().catch(() => undefined)
    return response.ok
  } catch {
    return false
  }
}
