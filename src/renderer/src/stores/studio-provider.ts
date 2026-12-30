import { providerLabel, type RedactedConfig, type StudioProviderOverride } from '@shared/config'
import { currentProvider, selectedModels, visibleProviders } from './config'

/**
 * Which provider and model SVG Studio or Bulk Analysis runs with.
 *
 * With no override (`null`, the default) it is the chat provider and its first selected model,
 * exactly as both studios always did. With one whose provider is still shown in the provider list
 * (a built-in or custom provider the user lists), it is the
 * override's provider and model. One whose provider has gone falls back to the chat provider, and
 * `notice` says so in one line for the studio to show. Every guard the studio runs (Built-in AI,
 * a key) then runs on the provider chosen here.
 */
export interface StudioProviderChoice {
  readonly provider: string
  /** The model a run uses; `null` when the chat provider has none selected. */
  readonly model: string | null
  /** True when the override is in force, so the model is the override's, not the chat's. */
  readonly overridden: boolean
  readonly notice: string | null
}

export function resolveStudioProvider(
  config: RedactedConfig | null,
  override: StudioProviderOverride | null | undefined,
  studio: string
): StudioProviderChoice {
  const chat = currentProvider(config)
  const chatChoice = { provider: chat, model: selectedModels(config, chat)[0] ?? null, overridden: false }
  if (override === null || override === undefined) return { ...chatChoice, notice: null }
  if (visibleProviders(config).includes(override.provider)) {
    return { provider: override.provider, model: override.model, overridden: true, notice: null }
  }
  const name = providerLabel(override.provider, config?.custom_providers)
  return {
    ...chatChoice,
    notice: `${name}, chosen for ${studio} in Settings, is not available, so the chat provider is used.`
  }
}
