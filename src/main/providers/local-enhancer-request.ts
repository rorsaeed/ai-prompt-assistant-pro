import type { LocalEnhancerModelSpec, LocalEnhancerSettings } from '@shared/local-enhancer'
import type { GenerationStats } from '@shared/models'

/**
 * The pure half of the Local Enhancer chat request — mode detection, the system
 * prompts each mode implies, and the llama.cpp statistics block.
 *
 * Split out of `api-client.ts` because none of it touches the network: it is
 * string-in / string-out and is pinned directly by tests, which is what the
 * Dart's `static` helpers on `APIClient` never
 * were.
 */

/**
 * The sampling fields of a llama-server `/v1/chat/completions` body, in the order
 * `_generateWan2GP` sends them. Shared by the prompt-writer
 * Chat and the agent's model turns, so both ask the server for the same
 * tokens, temperature and thinking the user set.
 */
export function localEnhancerSamplingOptions(
  settings: LocalEnhancerSettings,
  spec: LocalEnhancerModelSpec | null | undefined
): Record<string, unknown> {
  const supportsThinkingToggle = spec?.supportsThinkingToggle ?? false
  // Qwen exposes the toggle without thinking natively; Gemma does both.
  const effectiveThinking =
    settings.thinking && ((spec?.supportsThinking ?? false) || supportsThinkingToggle)
  const options: Record<string, unknown> = {
    max_tokens: settings.maxNewTokens,
    temperature: settings.temperature <= 0.0 ? 0.2 : settings.temperature,
    top_p: settings.topP,
    cache_prompt: true
  }
  if (settings.seed >= 0) options['seed'] = settings.seed
  if (supportsThinkingToggle) {
    options['chat_template_kwargs'] = { enable_thinking: effectiveThinking }
    if (!effectiveThinking) options['reasoning_budget'] = 0
  }
  return options
}

/**
 * `_autoDetectMode`. The prompt literal `analyze`
 * is the Analyze button's placeholder text and deliberately does not count as
 * text.
 */
export function autoDetectMode(spec: {
  hasImage: boolean
  hasVideo: boolean
  prompt: string
  generationOutputType: string
}): string {
  const trimmed = spec.prompt.trim()
  const hasText = trimmed.length > 0 && trimmed.toLowerCase() !== 'analyze'
  const toVideo = spec.generationOutputType === 'video'
  if (spec.hasVideo && hasText && toVideo) return 'VT2V'
  if (spec.hasVideo && toVideo) return 'V2V'
  if (spec.hasVideo && hasText) return 'VT2I'
  if (spec.hasVideo) return 'V2I'
  if (spec.hasImage && hasText && toVideo) return 'IT2V'
  if (spec.hasImage && toVideo) return 'I2V'
  if (spec.hasImage && hasText) return 'IT2I'
  if (spec.hasImage) return 'I2I'
  return toVideo ? 'T2V' : 'T2I'
}

/** The image-producing mode keys, shared by both system-prompt builders. */
const IMAGE_MODE_KEYS: ReadonlySet<string> = new Set([
  't2i',
  'it2i',
  'i2i',
  'vt2i',
  'v2i'
])

/** `modeKey.toLowerCase.split('—').first.trim` — an em dash, not a hyphen. */
function normaliseModeKey(modeKey: string): string {
  return (modeKey.toLowerCase().split('—')[0] ?? '').trim()
}

/** `_systemPromptForVideoAnalysis`. */
export function systemPromptForVideoAnalysis(modeKey: string): string {
  if (IMAGE_MODE_KEYS.has(normaliseModeKey(modeKey))) {
    return (
      'You are an expert visual artist. ' +
      'You will receive a sequence of video frames. ' +
      'Synthesize them into one precise, visually rich ' +
      'image-generation prompt that captures the dominant scene, ' +
      'lighting, style, and mood of the clip as a whole. ' +
      'Do NOT list or describe individual frames. ' +
      'Keep it under 150 words and return only the enhanced prompt.'
    )
  }
  return (
    'You are an expert cinematic director and screenwriter. ' +
    'You will receive a sequence of evenly-spaced frames from a video clip. ' +
    'Your task is to synthesize them into one detailed, chronological ' +
    'video-generation prompt that describes the full scene as a continuous ' +
    'sequence — subject, action, camera movement, lighting, and mood. ' +
    'Do NOT describe each frame individually or use phrases like ' +
    '"Frame 1", "Image 2", "Scene 3", etc. ' +
    'Write as if directing the entire video in one take. ' +
    'Keep it under 200 words and return only the final prompt.'
  )
}

/** `_systemPromptForMode`. */
export function systemPromptForMode(modeKey: string): string {
  const key = normaliseModeKey(modeKey)
  if (IMAGE_MODE_KEYS.has(key)) {
    return (
      'You are an expert visual artist and photographer. ' +
      'Enhance the user request into one precise, visually rich ' +
      'image-generation prompt. Keep it under 150 words and return only ' +
      'the enhanced prompt.'
    )
  }
  if (key === 't2t') {
    return (
      'You are an expert speechwriter. ' +
      'Enhance the user request into concise, natural speech or narration ' +
      'text. Keep it under 150 words and return only the enhanced text.'
    )
  }
  return (
    'You are an expert cinematic director. ' +
    'Enhance the user request into one detailed, chronological ' +
    'video-generation prompt. Keep it under 150 words and return only ' +
    'the enhanced prompt.'
  )
}

/** `GenerationStats._finishReasonLabel`. */
export function finishReasonLabel(reason: string | null): string | null {
  switch (reason) {
    case 'stop':
      return 'EOS Token Found'
    case 'length':
      return 'Max Tokens'
    case 'tool_calls':
      return 'Tool Calls'
    default:
      return reason
  }
}

function record(value: unknown): Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {}
}

function num(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

/** `GenerationStats.fromLlamaCppResponse`. */
export function generationStatsFromLlamaCpp(payload: unknown): GenerationStats {
  const body = record(payload)
  const timings = record(body['timings'])
  const usage = record(body['usage'])
  const choices = Array.isArray(body['choices']) ? body['choices'] : []
  const firstChoice = record(choices[0])
  const rawReason = firstChoice['finish_reason']

  const ms = num(timings['predicted_ms'])
  const tokens = num(usage['completion_tokens'])

  return {
    tokensPerSecond: num(timings['predicted_per_second']),
    completionTokens: tokens === null ? null : Math.trunc(tokens),
    durationSeconds: ms === null ? null : ms / 1000.0,
    stopReason: finishReasonLabel(typeof rawReason === 'string' ? rawReason : null)
  }
}

/**
 * The text of a `/v1/chat/completions` answer, which llama.cpp returns either as
 * a plain string or as an array of content parts.
 */
export function contentToText(content: unknown): string {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    return (content as unknown[])
      .map((item) => {
        const text = record(item)['text']
        return typeof text === 'string' ? text : ''
      })
      .filter((text) => text.length > 0)
      .join('\n')
  }
  // `content?.toString ?? ''` — every remaining case is a primitive or an
  // unexpected object, and only the primitives have a meaningful rendering.
  if (typeof content === 'number' || typeof content === 'boolean') return String(content)
  return ''
}

/**
 * The frame cap `_generateWan2GP` applies before extraction:
 * a 128K-or-larger context takes 60 frames, the
 * 32K models 30.
 */
export function maxVideoFrames(contextLength: number): number {
  return contextLength >= 131072 ? 60 : 30
}
