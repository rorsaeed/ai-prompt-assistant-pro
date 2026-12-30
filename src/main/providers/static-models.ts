import type { ModelInfo } from '@shared/models'

/**
 * Static fallback model lists. They are
 * returned verbatim whenever the corresponding API key is missing or the live
 * listing call fails.
 */

function m(id: string, name: string): ModelInfo {
  return {
    id,
    name,
    backends: [],
    supportsImage: false,
    supportsVideo: false,
    supportsAudio: false,
    supportsThinking: false,
    defaultBackend: null
  }
}

export const STATIC_GOOGLE_MODELS: readonly ModelInfo[] = [
  m('gemini-2.5-pro', 'Gemini 2.5 Pro'),
  m('gemini-2.5-flash', 'Gemini 2.5 Flash'),
  m('gemini-2.5-flash-lite', 'Gemini 2.5 Flash Lite'),
  m('gemini-2.0-flash', 'Gemini 2.0 Flash')
]

export const STATIC_VERTEX_AI_MODELS: readonly ModelInfo[] = [
  m('gemini-3.5-flash', 'Gemini 3.5 Flash'),
  m('gemini-3.1-pro-preview', 'Gemini 3.1 Pro Preview'),
  m('gemini-3-flash-preview', 'Gemini 3 Flash Preview'),
  m('gemini-3.0-ultra', 'Gemini 3.0 Ultra'),
  m('gemini-2.5-pro-preview-05-06', 'Gemini 2.5 Pro Preview'),
  m('gemini-2.5-pro', 'Gemini 2.5 Pro'),
  m('gemini-2.5-flash', 'Gemini 2.5 Flash'),
  m('gemini-2.0-flash', 'Gemini 2.0 Flash')
]

export const STATIC_OPENAI_MODELS: readonly ModelInfo[] = [
  m('gpt-4.1', 'GPT-4.1'),
  m('gpt-4.1-mini', 'GPT-4.1 Mini'),
  m('gpt-4.1-nano', 'GPT-4.1 Nano'),
  m('gpt-4o', 'GPT-4o'),
  m('gpt-4o-mini', 'GPT-4o Mini'),
  m('o3', 'o3'),
  m('o3-mini', 'o3-mini'),
  m('o4-mini', 'o4-mini')
]

export const STATIC_ANTHROPIC_MODELS: readonly ModelInfo[] = [
  m('claude-sonnet-4-20250514', 'Claude Sonnet 4'),
  m('claude-3-7-sonnet-20250219', 'Claude 3.7 Sonnet'),
  m('claude-3-5-haiku-20241022', 'Claude 3.5 Haiku'),
  m('claude-3-opus-20240229', 'Claude 3 Opus')
]

export const STATIC_MISTRAL_MODELS: readonly ModelInfo[] = [
  m('mistral-large-latest', 'Mistral Large'),
  m('mistral-medium-latest', 'Mistral Medium'),
  m('mistral-small-latest', 'Mistral Small'),
  m('open-mistral-nemo', 'Mistral Nemo'),
  m('codestral-latest', 'Codestral')
]

export const STATIC_NVIDIA_MODELS: readonly ModelInfo[] = [
  m('nvidia/llama-3.1-nemotron-ultra-253b-v1', 'Nemotron Ultra 253B'),
  m('nvidia/llama-3.3-nemotron-super-49b-v1.5', 'Nemotron Super 49B v1.5'),
  m('nvidia/nemotron-3-super-120b-a12b', 'Nemotron 3 Super 120B'),
  m('nvidia/nemotron-3-nano-30b-a3b', 'Nemotron 3 Nano 30B')
]

/**
 * OmniRoute's `auto/*` smart-routing pseudo-models.
 *
 * They are the gateway's headline feature but are not always advertised by
 * `/v1/models`, so they are merged in front of the live list and used as the
 * offline fallback — the picker is never empty even with the gateway down.
 */
export const STATIC_OMNIROUTE_MODELS: readonly ModelInfo[] = [
  m('auto', 'Auto — Balanced'),
  m('auto/coding', 'Auto — Coding (quality first)'),
  m('auto/fast', 'Auto — Fast (lowest latency)'),
  m('auto/cheap', 'Auto — Cheap (cost optimized)'),
  m('auto/smart', 'Auto — Smart (quality + exploration)'),
  m('auto/offline', 'Auto — Offline (quota headroom)')
]

/** Safety-off payloads differ between the two APIs. */
export const GOOGLE_SAFETY_SETTINGS_OFF = [
  { category: 'HARM_CATEGORY_HATE_SPEECH', threshold: 'OFF' },
  { category: 'HARM_CATEGORY_DANGEROUS_CONTENT', threshold: 'OFF' },
  { category: 'HARM_CATEGORY_SEXUALLY_EXPLICIT', threshold: 'OFF' },
  { category: 'HARM_CATEGORY_HARASSMENT', threshold: 'OFF' }
] as const

export const VERTEX_SAFETY_SETTINGS_OFF = [
  { category: 'HARM_CATEGORY_HATE_SPEECH', threshold: 'BLOCK_NONE' },
  { category: 'HARM_CATEGORY_DANGEROUS_CONTENT', threshold: 'BLOCK_NONE' },
  { category: 'HARM_CATEGORY_SEXUALLY_EXPLICIT', threshold: 'BLOCK_NONE' },
  { category: 'HARM_CATEGORY_HARASSMENT', threshold: 'BLOCK_NONE' }
] as const

/** `APIClient._isOpenAIChatModel`. */
export function isOpenAiChatModel(id: string): boolean {
  if (id.startsWith('gpt-')) return true
  if (id.startsWith('o1') || id.startsWith('o3') || id.startsWith('o4')) return true
  if (id.startsWith('chatgpt-')) return true
  return false
}

/** `APIClient._usesNvidiaThinkingMode`. */
export function usesNvidiaThinkingMode(model: string): boolean {
  return model.toLowerCase() === 'minimaxai/minimax-m3'
}
