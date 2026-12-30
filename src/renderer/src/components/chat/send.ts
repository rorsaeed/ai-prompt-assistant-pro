import type { GenerationStats, UiMessage } from '@shared/models'
import { streamingView } from '@shared/thinking'
import type { ChatEvent } from '@shared/ipc'

/**
 * The Chat send pipeline, split out of the component so the parts that decide
 * *what* is sent are testable without React.
 */

// ── Type-compatibility helpers ──

/** Returns the input side of a type code (the part before '2'). */
export function inputSide(typeCode: string): string {
  const idx = typeCode.indexOf('2')
  return idx === -1 ? typeCode : typeCode.slice(0, idx)
}

/** True if any type accepts `letter` as part of the input (I → I2*, IT2*). */
export function typesAcceptMedia(types: readonly string[], letter: string): boolean {
  return types.some((t) => inputSide(t).includes(letter))
}

/**
 * Builds a warning string when attachments are incompatible with the selected
 * prompt's declared types, or null if everything is fine.
 */
export function buildCompatibilityWarning(spec: {
  promptName: string
  types: readonly string[]
  hasImages: boolean
  hasVideos: boolean
  hasText: boolean
}): string | null {
  const { promptName, types, hasImages, hasVideos, hasText } = spec

  if (hasVideos && !typesAcceptMedia(types, 'V')) {
    return (
      `⚠ The selected prompt "${promptName}" is not designed for video ` +
      'attachments. Results may be unexpected.'
    )
  }
  if (hasImages && !hasVideos && !typesAcceptMedia(types, 'I')) {
    return (
      `⚠ The selected prompt "${promptName}" is not designed for image ` +
      'attachments. Results may be unexpected.'
    )
  }
  // Warn when all media-accepting types require companion text but none was given.
  if ((hasImages || hasVideos) && !hasText) {
    const mediaLetter = hasVideos ? 'V' : 'I'
    const mediaTypes = types.filter((t) => inputSide(t).includes(mediaLetter))
    if (
      mediaTypes.length > 0 &&
      mediaTypes.every((t) => inputSide(t) === `${mediaLetter}T`)
    ) {
      return (
        `⚠ The selected prompt "${promptName}" works best with both an ` +
        'attachment and a text instruction. Consider adding a description.'
      )
    }
  }
  return null
}

/**
 * `_resolveSystemPrompt`.
 *
 * Picks the system prompt from the "Prompt Modes" category based on attached
 * media and generation output type, for every provider.
 *
 *   video attached + video out → V2V     image attached + video out → I2V
 *   video attached + image out → V2I     image attached + image out → I2I
 *   no media       + video out → T2V     no media       + image out → T2I
 */
export function resolveSystemPrompt(spec: {
  autoSystemPrompt: boolean
  currentPromptContent: string
  promptsByCategory: Record<string, Record<string, string>>
  generationOutputType: string
  hasImage: boolean
  hasVideo: boolean
}): string {
  if (!spec.autoSystemPrompt) return spec.currentPromptContent

  const modes = spec.promptsByCategory['Prompt Modes'] ?? {}
  const toVideo = spec.generationOutputType === 'video'

  let modeKey: string
  if (spec.hasVideo && toVideo) modeKey = 'V2V'
  else if (spec.hasVideo) modeKey = 'V2I'
  else if (spec.hasImage && toVideo) modeKey = 'I2V'
  else if (spec.hasImage) modeKey = 'I2I'
  else if (toVideo) modeKey = 'T2V'
  else modeKey = 'T2I'

  return modes[modeKey] ?? spec.currentPromptContent
}

/**
 * Messages sent to the provider exclude the inline `⚠ Warning` bubbles the
 * compatibility check inserts.
 */
export function messagesForRequest(
  messages: readonly UiMessage[],
  systemPrompt: string,
  makeSystemMessage: (content: string) => UiMessage
): UiMessage[] {
  const filtered = messages.filter(
    (m) => !(m.role === 'assistant' && (m.model?.startsWith('⚠') ?? false))
  )
  const hasSystemPrompt = systemPrompt.trim().length > 0
  return hasSystemPrompt ? [makeSystemMessage(systemPrompt), ...filtered] : filtered
}

/**
 * Runs one streaming request end to end, applying the same incremental
 * `<think>` view the Flutter screen computes on every chunk.
 */
export async function runStreamingRequest(spec: {
  runId: string
  provider: string
  model: string
  messages: UiMessage[]
  imagePaths: string[] | null
  videoPaths: string[] | null
  onUpdate: (view: { content: string; displayContent: string; thinking: string | null }) => void
  /**
   * The llama.cpp timings block, which only the Local Enhancer emits and only
   * after a completed answer.
   */
  onStats?: (stats: GenerationStats) => void
  isCancelled: () => boolean
  /** See `chatStartSchema.generationOutputType`. Omitted, Chat's call is unchanged. */
  generationOutputType?: string
  /** See `chatStartSchema.localEnhancerModel`. Omitted, Chat's call is unchanged. */
  localEnhancerModel?: string
}): Promise<{ ok: true } | { ok: false; error: string } | { ok: 'cancelled' }> {
  return new Promise((resolve) => {
    let buffer = ''
    const unsubscribe = window.api.providers.onChatEvent((event: ChatEvent) => {
      if (event.runId !== spec.runId) return
      switch (event.kind) {
        case 'chunk': {
          if (spec.isCancelled()) return
          buffer += event.text
          const view = streamingView(buffer)
          spec.onUpdate({
            content: buffer,
            displayContent: view.displayContent,
            thinking: view.thinking
          })
          return
        }
        case 'stats':
          if (spec.isCancelled()) return
          spec.onStats?.(event.stats)
          return
        case 'done':
          unsubscribe()
          resolve({ ok: true })
          return
        case 'cancelled':
          unsubscribe()
          resolve({ ok: 'cancelled' })
          return
        case 'error':
          unsubscribe()
          resolve({ ok: false, error: event.message })
          return
      }
    })

    void window.api.providers
      .startChat({
        runId: spec.runId,
        provider: spec.provider,
        model: spec.model,
        messages: spec.messages.map(({ generationStats: _g, ...rest }) => rest),
        imagePaths: spec.imagePaths,
        videoPaths: spec.videoPaths,
        ...(spec.generationOutputType === undefined
          ? {}
          : { generationOutputType: spec.generationOutputType }),
        ...(spec.localEnhancerModel === undefined ? {} : { localEnhancerModel: spec.localEnhancerModel })
      })
      .catch((cause: unknown) => {
        unsubscribe()
        resolve({ ok: false, error: cause instanceof Error ? cause.message : String(cause) })
      })
  })
}

/** Trimmed one-line preview used by the example prompt chips. */
export function examplePreviewText(text: string, maxChars = 56): string {
  const normalized = text.replace(/\s+/g, ' ').trim()
  if (normalized.length <= maxChars) return normalized
  return `${normalized.slice(0, maxChars - 1)}…`
}
