
import type { RedactedConfig } from '@shared/config'
import { isCustomProvider, providerConfigOf } from '../../stores/config'
import { LOCAL_ENHANCER_PROVIDER_ID, UNSLOTH_PROVIDER_ID } from '@shared/config'

/**
 * What the Chat composer derives from state the app already has (spec
 * composer.md §3). Nothing here reaches a secret: the no-key state reads only the redacted
 * config's `has_api_key` flags, which the renderer always receives.
 */

/**
 * Chat providers that run without a key: the Free route, the local servers, the Local
 * Enhancer, OmniRoute, which is keyless by default, and Unsloth Studio, whose key is optional
 * (Studio can admit keyless callers, and refuses with its own words when not). The API Settings dialog asks none of
 * them for one (ApiSettingsDialog's `ProviderFields` and `KEY_OPTIONAL_PROVIDERS`).
 */
const KEYLESS_PROVIDERS: ReadonlySet<string> = new Set(['Free', LOCAL_ENHANCER_PROVIDER_ID, 'Ollama', 'LM Studio', 'Koboldcpp', 'OmniRoute', UNSLOTH_PROVIDER_ID])

/**
 * Whether `provider` asks for an API key that has not been saved. Gateways the user added
 * (custom providers), the keyless providers above are never in this state.
 */
export function providerMissingKey(config: RedactedConfig | null, provider: string): boolean {
  if (config === null) return false
  if (KEYLESS_PROVIDERS.has(provider)) return false
  if (isCustomProvider(config, provider)) return false
  if (providerConfigOf(config, provider)?.has_api_key === true) return false
  if (provider === 'Google' && config.has_google_api_key) return false
  return true
}

/** The busy line: "Generating with ‹model›…", or "‹model› + N more" for several models. */
export function generatingText(models: readonly string[]): string {
  const first = models[0]
  if (first === undefined) return 'Generating…'
  if (models.length === 1) return `Generating with ${first}…`
  return `Generating with ${first} + ${models.length - 1} more…`
}

/** A failed send as the composer shows it: the app's own message, and what Retry re-runs. */
export interface ComposerSendError {
  /** Grows with every new failure, so the frame's error motion plays once per failure. */
  readonly id: number
  /** The same text the snackbar reports. */
  readonly message: string
  /**
   * The failed answer's message id, which Retry regenerates; `null` when nothing was sent. An
   * id, not an index: deleting an earlier message shifts every index after it.
   */
  readonly retryMessageId: string | null
}
