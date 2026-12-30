import { useEffect, useRef, useState } from 'react'

import type { RedactedConfig } from '@shared/config'
import type { LocalEnhancerOwnFilesState } from '@shared/ipc'
import type { ModelInfo } from '@shared/models'

import type { LocalModelState } from '../local-enhancer/local-enhancer-model-list'
import { LocalModelStateGlyph } from '../local-enhancer/LocalModelStateGlyph'
import { providerConfigOf } from '../../stores/config'
import { followLocalEnhancerOwnModels, useLocalEnhancerModelsStore } from '../../stores/local-enhancer-models'
import { providerMissingKey } from '../chat/composer-state'
import { RippleButton } from '../Ripple'
import { Button } from '../ui/controls'
import { CheckIcon, ErrorIcon, OpenInNewIcon } from '../icons'
import { LOCAL_ENHANCER_PROVIDER_ID, UNSLOTH_PROVIDER_ID } from '@shared/config'
import { isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'

/**
 * Pieces the settings panel, the pickers and API Settings share. Paint is
 * sidebar/sidebar.css; nothing here computes a colour or a size.
 */

/** Providers that run on this machine: the pickers mark them "local". */
const LOCAL_PROVIDERS: ReadonlySet<string> = new Set([LOCAL_ENHANCER_PROVIDER_ID, 'Ollama', 'LM Studio', 'Koboldcpp', 'OmniRoute', UNSLOTH_PROVIDER_ID])

/**
 * Whether a built-in provider runs on this machine. API Settings lists these in its Local group.
 * A custom provider is never local here: the app cannot tell a local server from a billed one.
 */
export function isLocalProvider(provider: string): boolean {
  return LOCAL_PROVIDERS.has(provider)
}

/**
 * `saved`: a key is stored. `keyless`: a remote provider that needs none (Free, a custom
 * gateway). `local`: runs on this machine. `nokey`: needs a key that is not stored.
 */
export type ProviderStatus = 'saved' | 'keyless' | 'local' | 'nokey'

/**
 * Whether a provider can be used as it stands. Reads only the redacted config's `has_api_key`
 * flags (through `providerMissingKey`); a key never reaches the renderer.
 */
export function providerStatus(config: RedactedConfig | null, provider: string): ProviderStatus {
  if (providerMissingKey(config, provider)) return 'nokey'
  if (LOCAL_PROVIDERS.has(provider)) return 'local'
  const saved =
    providerConfigOf(config, provider)?.has_api_key === true || (provider === 'Google' && config?.has_google_api_key === true)
  return saved ? 'saved' : 'keyless'
}

/** What a picker notes beside a provider. */
const STATUS_TEXT: Record<ProviderStatus, string> = {
  saved: '',
  keyless: '',
  local: 'local',
  nokey: 'set key'
}

/**
 * The selection without the models `available` no longer offers, or null when nothing changes.
 * Built-in AI · Text's own-file model (`own:<16 hex>`) is
 * never pruned: a file of the user's that is gone is said to be gone where it loads, never dropped
 * from the choice in silence (and never replaced by the default).
 */
export function prunedSelection(
  provider: string,
  available: readonly ModelInfo[],
  selected: readonly string[]
): string[] | null {
  const ids = new Set(available.map((model) => model.id))
  const kept = selected.filter(
    (id) => ids.has(id) || (provider === LOCAL_ENHANCER_PROVIDER_ID && isLocalEnhancerOwnFileId(id))
  )
  return kept.length === selected.length ? null : kept
}

/** The chosen own files MAIN's list says are gone; none until the user's folders were read. */
export function goneOwnFilesIn(selected: readonly string[], own: LocalEnhancerOwnFilesState | null): string[] {
  if (own === null || own.walkedAt === null) return []
  return selected.filter((id) => isLocalEnhancerOwnFileId(id) && !own.files.some((file) => file.id === id))
}

/**
 * The chosen files of the user's that Built-in AI · Text no longer lists (`gone`). They are never dropped
 * in silence (`prunedSelection`); the user's own pick of a model replaces them, because no row or chip is drawn for them
 * and one left first would go on stopping every send.
 *
 * A file is gone only when the user's folders were read. MAIN lists the models without them when a drive
 * takes too long, so a file missing from `available` is held against MAIN's own list: `unread` while its first walk has
 * still to end, and `reread` is called when that list has a file `available` lacks. The list is read and followed while
 * a chosen file is missing, and by the picker and the panel themselves (`useLocalModelKnowledge`).
 */
export function useGoneOwnFiles(
  provider: string,
  available: readonly ModelInfo[] | null,
  selected: readonly string[],
  reread: () => void
): { gone: string[]; unread: boolean } {
  const view = useLocalEnhancerModelsStore((s) => s.view)
  const own = view?.own ?? null
  const lists = (id: string): boolean => available?.some((model) => model.id === id) === true
  const applies = provider === LOCAL_ENHANCER_PROVIDER_ID && available !== null
  const missing = applies ? selected.filter((id) => isLocalEnhancerOwnFileId(id) && !lists(id)) : []
  const walked = own !== null && own.walkedAt !== null
  // Or when a newer catalogue added a model since the list was fetched, or a file it still has is gone. A list
  // that holds none of the catalogue is another provider's, still shown while this one's is asked for.
  const ours = applies && view?.entries.some((entry) => lists(entry.id)) === true
  const listed = walked ? new Set(own.files.map((file) => file.id)) : null
  const behind =
    ours &&
    (view.entries.some((entry) => !lists(entry.id)) ||
      (listed !== null &&
        ([...listed].some((id) => !lists(id)) || available.some((model) => isLocalEnhancerOwnFileId(model.id) && !listed.has(model.id)))))

  const following = missing.length > 0
  useEffect(() => (following ? followLocalEnhancerOwnModels() : undefined), [following])

  const latestReread = useRef(reread)
  useEffect(() => {
    latestReread.current = reread
  })
  // Once each time the list falls behind, never again for one that stays so.
  useEffect(() => {
    if (behind) latestReread.current()
  }, [behind])

  return {
    gone: goneOwnFilesIn(missing, own),
    unread: missing.length > 0 && own !== null && !walked
  }
}

/** The 7px status dot. */
export function ProviderStatusDot({ status }: { status: ProviderStatus }): React.JSX.Element {
  return <span className="settings-dot" data-status={status} aria-hidden="true" />
}

/**
 * The trailing note: "set key" in the warning ink, "local" subtle, nothing otherwise. With
 * `noteSavedKey` a saved key reads "key ok" (the model picker's column, which took over what
 * Workbench's provider badge showed —).
 */
export function ProviderStatusNote({
  status,
  noteSavedKey = false
}: {
  status: ProviderStatus
  noteSavedKey?: boolean
}): React.JSX.Element | null {
  const text = noteSavedKey && status === 'saved' ? 'key ok' : STATUS_TEXT[status]
  if (text === '') return null
  return (
    <span className="settings-status-note" data-status={status} aria-hidden="true">
      {text}
    </span>
  )
}

/** The accessible wording of a provider's status, for a row's name. */
export function providerStatusLabel(status: ProviderStatus): string {
  if (status === 'nokey') return 'API key not set'
  if (status === 'local') return 'runs locally'
  if (status === 'saved') return 'API key saved'
  return 'ready'
}

/** Case-insensitive match on a model's name or id; the field keeps the typed casing. */
export function filterModels(models: readonly ModelInfo[], search: string): ModelInfo[] {
  const query = search.toLowerCase()
  return models.filter(
    (m) => query.length === 0 || m.name.toLowerCase().includes(query) || m.id.toLowerCase().includes(query)
  )
}

/**
 * One model the user can tick: a `role="checkbox"` button carrying `aria-checked`. Signal
 * draws it as a chip in the panel and as a checklist row in the picker; Workbench draws a
 * checklist row everywhere (sidebar.css, `.settings-model`). The box glyph is drawn in both
 * and shown where the design's row has one.
 */
export function ModelOption({
  model,
  checked,
  primary = false,
  onToggle,
  testId,
  layout,
  role = 'checkbox',
  note,
  state = null
}: {
  model: ModelInfo
  checked: boolean
  /** The first selected model, which answers first. */
  primary?: boolean
  onToggle: (next: boolean) => void
  testId: string
  /** `chips` wraps (the panel); `list` stacks (the picker). */
  layout: 'chips' | 'list'
  /** `radio` where exactly one model is chosen (the agent's lead); its box is drawn round. */
  role?: 'checkbox' | 'radio'
  /** A short fact under the name, such as a Local Enhancer model's context size; plain text. */
  note?: string
  /**
   * Where a Built-in AI · Text model stands on this computer, a glyph and its words after the name; null for
   * every other provider, and while the app does not know. A Signal chip shows the glyph and keeps the words for a
   * screen reader.
   */
  state?: LocalModelState | null
}): React.JSX.Element {
  return (
    <RippleButton
      role={role}
      aria-checked={checked}
      data-testid={testId}
      data-layout={layout}
      className="settings-model kit-focus motion-press-chip"
      onClick={() => onToggle(!checked)}
    >
      <span className="settings-model-box" aria-hidden="true">
        <CheckIcon size={12} strokeWidth={3} />
      </span>
      {/* The name has its own line: a note beside it left it no room in the picker's column. */}
      <span className="settings-model-text">
        <span className="settings-model-name" dir="auto">
          {model.name}
        </span>
        {note !== undefined ? <span className="settings-model-note">{note}</span> : null}
      </span>
      {state === null ? null : (
        <span className="settings-model-state" data-kind={state.kind}>
          <span className="settings-model-state-glyph" aria-hidden="true">
            <LocalModelStateGlyph kind={state.kind} />
          </span>
          <span className="settings-model-state-text">
            {state.text}
            {state.more === null ? null : <span className="sr-only"> {state.more}</span>}
          </span>
        </span>
      )}
      {primary ? <span className="settings-model-primary">primary</span> : null}
    </RippleButton>
  )
}

/** The models after selection: selected first in selection order, then the provider's order. */
export function orderModels(models: readonly ModelInfo[], selected: readonly string[]): ModelInfo[] {
  const selectedOrder = new Map(selected.map((id, i) => [id, i]))
  const originalOrder = new Map(models.map((m, i) => [m.id, i]))
  return [...models].sort((a, b) => {
    const aSel = selectedOrder.get(a.id)
    const bSel = selectedOrder.get(b.id)
    if (aSel !== undefined && bSel !== undefined) return aSel - bSel
    if (aSel !== undefined) return -1
    if (bSel !== undefined) return 1
    return (originalOrder.get(a.id) ?? 0) - (originalOrder.get(b.id) ?? 0)
  })
}

const DOWNLOAD_LINKS: readonly (readonly [string, string])[] = [
  ['ollama.com', 'https://ollama.com/download'],
  ['lmstudio.ai', 'https://lmstudio.ai/'],
  ['unsloth.ai', 'https://unsloth.ai/'],
  ['github.com/LostRuins/koboldcpp', 'https://github.com/LostRuins/koboldcpp/releases']
]

/**
 * `_buildModelErrorWidget`: the connection error, and a known download
 * URL parsed back out of it, offered as a button. Signal's `.errcard`;
 * Workbench drew no such card, so it takes its banner manner (a soft danger fill inside a
 * 1px danger line).
 */
export function ModelErrorCard({
  error,
  testId = 'model-error'
}: {
  error: string
  testId?: string
}): React.JSX.Element {
  const found = DOWNLOAD_LINKS.find(([key]) => error.includes(key))
  return (
    <div className="settings-error" role="alert" data-testid={testId}>
      <div className="settings-error-title">
        <ErrorIcon size={14} aria-hidden="true" />
        <span>Connection failed</span>
      </div>
      <p className="settings-error-text selectable" dir="auto">
        {error}
      </p>
      {found ? (
        <Button
          variant="outlined"
          size="sm"
          className="settings-error-action"
          onClick={() => void window.api.shell.openExternal(found[1])}
        >
          <OpenInNewIcon size={14} />
          Download from {found[0]}
        </Button>
      ) : null}
    </div>
  )
}

/**
 * The element that opened a picker, captured when it opens, so the popover can anchor to it
 * and hand focus back to it. Every opener (the composer's controls, the quick strip, the
 * collapsed rail, the composer's "Switch model") is a button that holds focus when it is
 * pressed, by pointer or by keyboard.
 */
export function useOpener(open: boolean): HTMLElement | null {
  const [state, setState] = useState<{ open: boolean; opener: HTMLElement | null }>({ open: false, opener: null })
  if (state.open !== open) {
    const active = typeof document === 'undefined' ? null : document.activeElement
    setState({
      open,
      opener: open ? (active instanceof HTMLElement && active !== document.body ? active : null) : state.opener
    })
  }
  return state.opener
}
