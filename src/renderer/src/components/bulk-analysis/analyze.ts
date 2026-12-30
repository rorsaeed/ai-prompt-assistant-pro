import type { RedactedConfig } from '@shared/config'
import type { UiMessage } from '@shared/models'
import { selectedModels } from '../../stores/config'

/**
 * The pure parts of `_analyzeImage`, split
 * out of the store the same way `chat/send.ts` split Chat's — so the request
 * shape is testable without React or a mocked bridge.
 */

/** `_userMessage` — fixed for every image. */
export const BULK_ANALYSIS_USER_PROMPT = 'Describe this image in detail.'

/**
 * `var model = selectedModels.first` (`:116`) — even when several models are
 * selected for the current provider, Bulk Analysis is single-model. `null`
 * when nothing is selected, matching the "Please select at least one model"
 * guard (`:97-100`).
 */
export function firstSelectedModel(config: RedactedConfig | null, provider: string): string | null {
  return selectedModels(config, provider)[0] ?? null
}

/**
 * The system/user pair `_analyzeImage` builds per image (`:198-201`). Unlike
 * Chat's `resolveSystemPrompt`, Bulk Analysis never branches on
 * `autoSystemPrompt` here — it always sends `currentPromptContent` as-is. The
 * Local Enhancer's own auto-mode override (`localEnhancerOptionsFor` in
 * `src/main/ipc/providers.ts`) still applies for the Local Enhancer, exactly as it does for
 * Chat, because it derives from `config.auto_system_prompt` rather than from
 * anything the renderer decides at this layer.
 */
export function buildAnalysisMessages(
  imagePath: string,
  currentPromptContent: string
): UiMessage[] {
  const name = imagePath.split(/[/\\]/).pop() ?? imagePath
  return [
    {
      id: crypto.randomUUID(),
      role: 'system',
      content: currentPromptContent,
      displayContent: currentPromptContent
    },
    {
      id: crypto.randomUUID(),
      role: 'user',
      content: BULK_ANALYSIS_USER_PROMPT,
      displayContent: BULK_ANALYSIS_USER_PROMPT,
      images: [{ path: imagePath, name }]
    }
  ]
}
