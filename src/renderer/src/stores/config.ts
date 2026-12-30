import { create } from 'zustand'
import {
  BUILT_IN_PROVIDERS,
  defaultVisibleProviders,
  resolveFreeRoute,
  visibleProviderIds,
  type RedactedConfig,
  type RedactedProviderConfig
} from '@shared/config'
import type { ConfigPatch } from '@shared/ipc'

/**
 * Renderer mirror of ConfigProvider.
 *
 * The store never holds a key: MAIN sends a redacted copy, so `has_api_key` is
 * all the renderer knows. Every mutation is an IPC
 * round-trip that returns the new redacted config, which keeps this store and
 * `config.json` from drifting.
 */

/**
 * The keys that decide how the window is painted. They are the only ones the store may
 * apply before main confirms them (`patchOptimistic`): the `theme-change` motion
 * (`theme/theme-transition.ts`) has to swap the look inside the callback the
 * browser snapshots around, and the IPC reply arrives after it.
 */
export type AppearancePatch = Pick<
  ConfigPatch,
  'theme_mode' | 'theme_name' | 'design_style' | 'custom_accent_color'
>

/** Shows an optimistic change: runs `apply` (the local commit), at once or inside a transition. */
export type AppearancePresenter = (apply: () => void) => Promise<void>

interface ConfigState {
  config: RedactedConfig | null
  load: () => Promise<void>
  patch: (patch: ConfigPatch) => Promise<void>
  /**
   * Applies an appearance change locally first, then persists it. `present` decides how
   * the local commit is shown; by default it is applied at once. If main rejects the
   * patch, the stored config is read back and the rejection is rethrown.
   */
  patchOptimistic: (patch: AppearancePatch, present?: AppearancePresenter) => Promise<void>
  /**
   * Shows an appearance change without persisting it: a colour being dragged. It holds
   * against configs arriving from main until a `patchOptimistic` persists it.
   */
  previewAppearance: (patch: AppearancePatch) => void
  setProviderApiKey: (provider: string, key: string | null) => Promise<void>
  replace: (config: RedactedConfig) => void
}

/**
 * The appearance values applied locally and not yet confirmed by main, and how many
 * patches carrying them are in flight. While any is, a config arriving from main (a reply
 * to an earlier patch, or its broadcast) is shown with these laid over it: otherwise two
 * quick changes would flash the first one back between the second one's commit and its reply.
 */
let pendingAppearance: AppearancePatch = {}
let appearanceInFlight = 0
/** A preview is showing that no patch has persisted yet. */
let appearancePreviewed = false

function withPendingAppearance(config: RedactedConfig): RedactedConfig {
  return appearanceInFlight > 0 || appearancePreviewed ? { ...config, ...pendingAppearance } : config
}

function settleAppearance(): void {
  appearanceInFlight -= 1
  if (appearanceInFlight === 0 && !appearancePreviewed) pendingAppearance = {}
}

/** The patch without its absent keys, so a spread never writes `undefined` over a value. */
function definedKeys(patch: AppearancePatch): AppearancePatch {
  const out: AppearancePatch = {}
  if (patch.theme_mode !== undefined) out.theme_mode = patch.theme_mode
  if (patch.theme_name !== undefined) out.theme_name = patch.theme_name
  if (patch.design_style !== undefined) out.design_style = patch.design_style
  if (patch.custom_accent_color !== undefined) out.custom_accent_color = patch.custom_accent_color
  return out
}

const applyAtOnce: AppearancePresenter = (apply) => {
  apply()
  return Promise.resolve()
}

export const useConfigStore = create<ConfigState>((set, get) => ({
  config: null,
  load: async () => {
    set({ config: await window.api.config.get() })
  },
  patch: async (patch) => {
    set({ config: withPendingAppearance(await window.api.config.patch(patch)) })
  },
  patchOptimistic: async (patch, present = applyAtOnce) => {
    const change = definedKeys(patch)
    appearanceInFlight += 1
    // This patch persists whatever was being previewed.
    appearancePreviewed = false
    pendingAppearance = { ...pendingAppearance, ...change }
    try {
      await present(() => {
        const config = get().config
        if (config !== null) set({ config: { ...config, ...change } })
      })
      const next = await window.api.config.patch(change)
      settleAppearance()
      set({ config: withPendingAppearance(next) })
    } catch (error) {
      settleAppearance()
      set({ config: withPendingAppearance(await window.api.config.get()) })
      throw error
    }
  },
  previewAppearance: (patch) => {
    const change = definedKeys(patch)
    appearancePreviewed = true
    pendingAppearance = { ...pendingAppearance, ...change }
    const config = get().config
    if (config !== null) set({ config: { ...config, ...change } })
  },
  setProviderApiKey: async (provider, key) => {
    set({ config: await window.api.config.setProviderApiKey(provider, key) })
  },
  replace: (config) => set({ config: withPendingAppearance(config) })
}))

// ─── Selectors mirroring ConfigProvider's getters ───

/**
 * The built-ins and the custom providers: what shows when nothing is persisted.
 * A CLI engine is never in it; `defaultVisibleProviders` is the same
 * helper MAIN's `ConfigStore.providerOptions` uses.
 */
export function providerOptions(config: RedactedConfig | null): string[] {
  return defaultVisibleProviders(Object.keys(config?.custom_providers ?? {}))
}

/**
 * `ConfigProvider.visibleProviders`, through the
 * shared `visibleProviderIds` that MAIN's `ConfigStore.visibleProviders` uses
 * too: a CLI engine shows only when its id is literally persisted, and
 * `EXCLUDED_PROVIDERS` (empty) never shows.
 */
export function visibleProviders(config: RedactedConfig | null): string[] {
  return visibleProviderIds(config?.visible_providers, Object.keys(config?.custom_providers ?? {}))
}

export function currentProvider(config: RedactedConfig | null): string {
  const visible = visibleProviders(config)
  const current = config?.api_provider ?? BUILT_IN_PROVIDERS[0]!
  return visible.includes(current) ? current : (visible[0] ?? BUILT_IN_PROVIDERS[0]!)
}

export function providerConfigOf(
  config: RedactedConfig | null,
  provider: string
): RedactedProviderConfig | null {
  return config?.providers[provider] ?? null
}

export function selectedModels(config: RedactedConfig | null, provider: string): string[] {
  return config?.providers[provider]?.selected_models ?? []
}

/**
 * `ConfigProvider.getFreeRoute`. A missing or
 * removed route reads as the default one.
 */
export function freeRoute(config: RedactedConfig | null): string {
  return resolveFreeRoute(config?.providers['Free']?.free_route).id
}

export function isCustomProvider(config: RedactedConfig | null, name: string): boolean {
  return Object.hasOwn(config?.custom_providers ?? {}, name)
}

/**
 * `ConfigProvider.expandedSettingsSections`:
 * falls back to Configuration so a fresh install opens on the section that
 * matters most.
 */
export function expandedSettingsSections(config: RedactedConfig | null): string[] {
  return config?.expanded_settings_sections ?? ['configuration']
}
