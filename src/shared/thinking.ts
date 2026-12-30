/**
 * `<think>` filtering.  the original has **three
 * divergent implementations** and that they must be ported separately,
 * including their divergences — unifying them changes output.
 *
 * The port ships two of them:
 *   1. `parseThinkingContent` / `isCurrentlyThinking` — streaming assembly,
 * used by the Chat bubble.
 *   2. `stripHiddenReasoning` (Wan2GP helper section) — used by
 *      the local-inference helper path.
 * The third (`_stripThinkingPayload`) belonged
 * to the Skills tab and left with it. The two that remain stay separate
 * on purpose: they disagree, and the disagreements are load-bearing (see
 * `tests/unit/thinking.test.ts`).
 */

const THINK_BLOCK = /<think>([\s\S]*?)<\/think>/g

/**
 * Extracts thinking content from text containing `<think>...</think>` tags.
 * Returns the thinking and content separated.
 */
export function parseThinkingContent(rawText: string): {
  thinking: string
  content: string
} {
  const matches = [...rawText.matchAll(THINK_BLOCK)]
  if (matches.length === 0) {
    return { thinking: '', content: rawText }
  }

  const thinkingParts = matches.map((m) => (m[1] ?? '').trim())
  // Also handle unclosed <think> tag (still streaming thinking)
  const content = rawText.replace(THINK_BLOCK, '').trim()
  const thinking = thinkingParts.join('\n')

  return { thinking, content }
}

/** True while the text sits inside an unclosed `<think>` tag. */
export function isCurrentlyThinking(rawText: string): boolean {
  const openCount = countOccurrences(rawText, '<think>')
  const closeCount = countOccurrences(rawText, '</think>')
  return openCount > closeCount
}

function countOccurrences(haystack: string, needle: string): number {
  let count = 0
  let index = haystack.indexOf(needle)
  while (index !== -1) {
    count += 1
    index = haystack.indexOf(needle, index + needle.length)
  }
  return count
}

/**
 * The second, divergent stripper. Note it also removes an OpenAI-harmony
 * `<|channel|>thought…<|end|>` block and a leading `assistant:` prefix, which
 * `parseThinkingContent` does not.
 */
export function stripHiddenReasoning(text: string): string {
  return text
    .replace(/<think>[\s\S]*?<\/think>/gi, '')
    .replace(/<\|channel\|>thought[\s\S]*?<\|end\|>/gi, '')
    .replace(/^\s*assistant\s*:?\s*/i, '')
    .trim()
}

/**
 * The streaming view the Chat bubble renders: what the original computes inline
 * in `_generateResponses`. Kept here so it is
 * testable independently of React.
 */
export function streamingView(rawText: string): {
  thinking: string | null
  displayContent: string
} {
  const parsed = parseThinkingContent(rawText)
  let thinkingText = parsed.thinking
  const displayText = parsed.content

  if (isCurrentlyThinking(rawText)) {
    const lastOpenIdx = rawText.lastIndexOf('<think>')
    if (lastOpenIdx !== -1) {
      const partialThinking = rawText.slice(lastOpenIdx + 7).trim()
      thinkingText = thinkingText.length > 0
        ? `${thinkingText}\n${partialThinking}`
        : partialThinking
    }
  }

  return {
    thinking: thinkingText.length > 0 ? thinkingText : null,
    displayContent: displayText
  }
}
