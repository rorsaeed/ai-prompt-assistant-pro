import { MINIMAX_PROVIDER_ID, UNSLOTH_PROVIDER_ID } from '@shared/config'

/**
 * Where a provider's key, or its program, comes from: the vendor's own page. One table, read by API Settings' rows and
 * by the setup page's keys, so a moved page is corrected once.
 */

export interface ProviderLink {
  readonly url: string
  /** The words of the button that opens it. */
  readonly label: string
}

const KEY_PAGE = 'Get API Key'

export const PROVIDER_LINKS: Readonly<Record<string, ProviderLink>> = {
  Ollama: { url: 'https://ollama.com/download', label: 'Download Ollama' },
  'LM Studio': { url: 'https://lmstudio.ai', label: 'Download LM Studio' },
  Koboldcpp: { url: 'https://github.com/LostRuins/koboldcpp/releases', label: 'Download KoboldCpp' },
  Google: { url: 'https://aistudio.google.com/apikey', label: KEY_PAGE },
  'Vertex AI': { url: 'https://console.cloud.google.com/vertex-ai', label: 'Open Vertex AI Console' },
  OpenAI: { url: 'https://platform.openai.com/api-keys', label: KEY_PAGE },
  Anthropic: { url: 'https://console.anthropic.com/settings/keys', label: KEY_PAGE },
  Mistral: { url: 'https://console.mistral.ai/api-keys', label: KEY_PAGE },
  OpenRouter: { url: 'https://openrouter.ai/keys', label: KEY_PAGE },
  Groq: { url: 'https://console.groq.com/keys', label: KEY_PAGE },
  Together: { url: 'https://api.together.ai/settings/api-keys', label: KEY_PAGE },
  SwiftRouter: { url: 'https://swiftrouter.com/?auth=signup&ref=GYHFCEEJ9E', label: KEY_PAGE },
  NVIDIA: { url: 'https://build.nvidia.com/explore/discover', label: KEY_PAGE },
  OmniRoute: { url: 'https://github.com/diegosouzapw/OmniRoute', label: 'Get OmniRoute' },
  [UNSLOTH_PROVIDER_ID]: { url: 'https://unsloth.ai', label: 'Get Unsloth Studio' },
  [MINIMAX_PROVIDER_ID]: { url: 'https://platform.minimax.io', label: KEY_PAGE }
}

/** The vendor's page for a provider; null for one that has none (Free, Built-in AI, a custom provider). */
export function providerLinkOf(provider: string): ProviderLink | null {
  return Object.hasOwn(PROVIDER_LINKS, provider) ? (PROVIDER_LINKS[provider] ?? null) : null
}
