import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'

import { LOCAL_ENHANCER_PROVIDER_ID, providerLabel, type RedactedConfig } from '@shared/config'
import { findLocalEnhancerModel } from '@shared/local-enhancer'
import { LOCAL_ENHANCER_OWN_FILE_SENTENCES, isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'
import type { ModelInfo } from '@shared/models'

import { currentProvider, selectedModels, useConfigStore, visibleProviders } from '../../stores/config'
import { useChatStore } from '../../stores/chat'
import { useLocalEnhancerStore } from '../../stores/local-enhancer'
import { useLocalEnhancerModelsStore, useLocalEnhancerOwnModels, useLocalEnhancerOwnNames, useLocalModelKnowledge } from '../../stores/local-enhancer-models'
import { promptCategories, promptsByCategory, usePromptStore } from '../../stores/prompts'
import { Button, IconButton, TextField, useButtonTooltip } from '../ui/controls'
import { Popover, PopoverPopup } from '../ui/Popover'
import { ArticleIcon, CloudIcon, ErrorIcon, ExpandMoreIcon, LibraryIcon, MemoryIcon, RefreshIcon, SearchIcon } from '../icons'
import { RippleButton } from '../Ripple'
import type { LocalModelState } from '../local-enhancer/local-enhancer-model-list'
import { LOCAL_ENHANCER_HUB_GROUP_LABEL } from '../local-enhancer/local-enhancer-own-file-list'
import type { TextModelsTab } from '../local-enhancer/LocalEnhancerModelList'
import { LocalEnhancerModelsDialog, LOCAL_ENHANCER_MODELS_TITLE } from '../local-enhancer/LocalEnhancerModelsDialog'
import { LocalModelRuns } from '../local-enhancer/LocalModelRuns'
import {
  ModelErrorCard,
  ModelOption,
  ProviderStatusDot,
  ProviderStatusNote,
  filterModels,
  goneOwnFilesIn,
  useGoneOwnFiles,
  providerStatus,
  providerStatusLabel,
  useOpener
} from './parts'

/**
 * The provider, model and system prompt, the three
 * settings worth reaching in one click from anywhere. Shared by the pinned strip at the top
 * of the settings panel, by the collapsed rail and by the Chat composer, so all of them open
 * the same pickers and none depends on the panel's internal state.
 *
 * Each picker is a kit `Popover`, anchored to the control that opened it and
 * handing focus back to it on close. The model picker is Signal's in every design,
 * two panes — the providers with a status dot and note beside a searchable checklist.
 * Paint is sidebar.css.
 */

/**
 * Short label for the model chip: the first selected model plus a `+N` badge.
 */
export function modelChipLabel(config: RedactedConfig | null): string {
  const selected = selectedModels(config, currentProvider(config))
  if (selected.length === 0) return 'No model'
  if (selected.length === 1) return selected[0]!
  return `${selected[0]!}  +${selected.length - 1}`
}

export function systemPromptChipLabel(config: RedactedConfig | null, currentPromptName: string): string {
  return config?.auto_system_prompt === true ? 'Auto' : currentPromptName
}

/** The count line under the model checklist. */
export function modelCountText(count: number): string {
  if (count === 0) return 'No model selected'
  if (count === 1) return '1 model selected'
  return `${count} models answer side by side`
}

/** The line under a detached picker's list. */
export function chosenModelText(model: string | undefined): string {
  return model === undefined ? 'No model chosen' : `${model} is chosen`
}

/** The selection with `id` moved to the front; the rest stay selected for the side-by-side answers. */
export function withLeadModel(selected: readonly string[], id: string): string[] {
  return [id, ...selected.filter((m) => m !== id)]
}

// ═══════════════════════════════════════════════════
// POPOVER SHELL
// ═══════════════════════════════════════════════════

type PickerKind = 'provider' | 'model' | 'prompt'

/** Where a picker sits when nothing focusable opened it: centred under the title bar. */
function fallbackAnchor(): { getBoundingClientRect: () => DOMRect } {
  return {
    getBoundingClientRect: () => new DOMRect(window.innerWidth / 2, Math.round(window.innerHeight * 0.18), 0, 0)
  }
}

function PickerPopover({
  open,
  onClose,
  label,
  title,
  testId,
  kind,
  initialFocus,
  children
}: {
  open: boolean
  onClose: () => void
  label: string
  title?: string
  testId: string
  kind: PickerKind
  /** The element focused on open; by default Base UI's first tabbable one. */
  initialFocus?: () => HTMLElement | null
  children: ReactNode
}): React.JSX.Element {
  const opener = useOpener(open)
  const anchor = useCallback(() => (opener?.isConnected === true ? opener : fallbackAnchor()), [opener])
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        if (!next) onClose()
      }}
    >
      <PopoverPopup
        label={label}
        title={title}
        testId={testId}
        anchor={anchor}
        className={`settings-picker settings-pop-${kind}`}
        initialFocus={initialFocus === undefined ? undefined : () => initialFocus() ?? true}
        finalFocus={() => (opener?.isConnected === true ? opener : true)}
      >
        {children}
      </PopoverPopup>
    </Popover>
  )
}

// ═══════════════════════════════════════════════════
// PICKERS
// ═══════════════════════════════════════════════════

export function ProviderPickerDialog({ open, onClose }: { open: boolean; onClose: () => void }): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const selected = currentProvider(config)

  return (
    <PickerPopover open={open} onClose={onClose} label="API Provider" title="API Provider" testId="provider-picker" kind="provider">
      <ProviderRows
        label="API Provider"
        selected={selected}
        picker="provider"
        onPick={(provider) => {
          void patch({ api_provider: provider })
          onClose()
        }}
      />
    </PickerPopover>
  )
}

/**
 * The visible providers as radio rows with a status dot and note, for both pickers.
 */
function ProviderRows({
  label,
  selected,
  picker,
  testId,
  disabled = false,
  onPick
}: {
  label: string
  selected: string
  /** Which picker the rows are in: the model picker also notes a saved key. */
  picker: 'provider' | 'model'
  testId?: string
  disabled?: boolean
  onPick: (provider: string) => void
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const providers = visibleProviders(config)

  const row = (provider: string): React.JSX.Element => {
    const status = providerStatus(config, provider)
    return (
      <RippleButton
        key={provider}
        role="radio"
        aria-checked={provider === selected}
        aria-label={`${providerLabel(provider, config?.custom_providers)}, ${providerStatusLabel(status)}`}
        disabled={disabled}
        data-testid={picker === 'model' ? `model-picker-provider-${provider}` : `provider-option-${provider}`}
        className="settings-provider-row kit-focus"
        onClick={() => onPick(provider)}
      >
        <ProviderStatusDot status={status} />
        <span className="settings-provider-name">{providerLabel(provider, config?.custom_providers)}</span>
        <ProviderStatusNote status={status} noteSavedKey={picker === 'model'} />
      </RippleButton>
    )
  }

  return (
    <div role="radiogroup" aria-label={label} data-testid={testId} className="settings-picker-rows">
      {providers.map(row)}
    </div>
  )
}

/** One radio row of a system prompt list: the design's radio, the name, optional trailing. */
export function PromptRadioRow({
  name,
  checked,
  onPick,
  testId,
  trailing
}: {
  name: string
  checked: boolean
  onPick: () => void
  testId: string
  trailing?: ReactNode
}): React.JSX.Element {
  return (
    <RippleButton
      role="radio"
      aria-checked={checked}
      data-testid={testId}
      className="settings-prompt-row kit-focus"
      onClick={onPick}
    >
      <span className="settings-radio" aria-hidden="true" />
      <span className="settings-prompt-name" dir="auto">
        {name}
      </span>
      {trailing}
    </RippleButton>
  )
}

export function SystemPromptPickerDialog({ open, onClose }: { open: boolean; onClose: () => void }): React.JSX.Element {
  const patch = useConfigStore((s) => s.patch)
  const promptState = usePromptStore()
  const [query, setQuery] = useState('')

  // `_SearchableListDialogState` is rebuilt by `showDialog`, so
  // the box is empty on every open. This component stays mounted, so it clears the term itself.
  useEffect(() => {
    if (open) setQuery('')
  }, [open])

  const groups = useMemo(() => {
    const byCategory = promptsByCategory(promptState)
    return promptCategories(promptState).map((category) => ({
      label: category,
      values: Object.keys(byCategory[category] ?? {})
    }))
  }, [promptState])

  // `quick_settings.dart:193` lowercases the query variable, not the field, so the typed
  // casing stays visible.
  const needle = query.toLowerCase()
  const matches = (value: string): boolean => needle.length === 0 || value.toLowerCase().includes(needle)
  const shown = groups.filter((group) => group.values.some(matches))

  return (
    <PickerPopover open={open} onClose={onClose} label="System Prompt" title="System Prompt" testId="system-prompt-picker" kind="prompt">
      <TextField
        autoFocus
        aria-label="Search prompts"
        placeholder="Search prompts…"
        value={query}
        leading={<SearchIcon size={16} />}
        onChange={(event) => setQuery(event.target.value)}
      />
      <div className="settings-prompt-list" role="radiogroup" aria-label="System Prompt">
        {shown.length === 0 ? <p className="settings-empty">No prompts match</p> : null}
        {shown.map((group) => (
          <div key={group.label} role="group" aria-label={group.label}>
            <div className="settings-prompt-category" aria-hidden="true">
              {group.label}
            </div>
            {group.values.filter(matches).map((value) => (
              <PromptRadioRow
                key={value}
                name={value}
                checked={value === promptState.currentPromptName}
                testId={`prompt-option-${value}`}
                onPick={() => {
                  void promptState.selectPrompt(value)
                  void patch({ last_system_prompt_name: value })
                  onClose()
                }}
              />
            ))}
          </div>
        ))}
      </div>
      <div className="settings-picker-foot">
        <Button variant="text" size="sm" onClick={onClose}>
          Cancel
        </Button>
      </div>
    </PickerPopover>
  )
}

/**
 * The model picker. Fetches on open so it works identically from the pinned strip, the
 * collapsed rail and the composer, none of which holds model state.
 *
 * By default it is the prompt writer's checklist: every ticked model answers side by side.
 *
 * `choice` detaches it from the chat: a provider and one model are picked for
 * something else (SVG Studio's or Bulk Analysis's own provider, on the Settings page). The list
 * is single-choice, the provider column moves only the picker, and nothing is written to the
 * chat's provider or models: the pick goes to `onPick`.
 */
export interface ModelPickerChoice {
  readonly provider: string
  readonly model: string | null
  /** Nothing of its own is chosen yet, and `model` is the chat's, which it follows. */
  readonly follows?: boolean
  readonly onPick: (provider: string, model: string) => void
}

/**
 * A Local Enhancer model's context size under its name in the picker, so the agent's small-window
 * notice can send the user here to choose one with a larger window. The catalogue is the app's own; other providers'
 * models carry no note. `localModels` is the catalogue in use (the store's), so a model it added has one
 * too. Where its files are is its mark's to say (`localModelState`).
 */
export function modelContextNote(
  provider: string,
  modelId: string,
  localModels: readonly { readonly id: string; readonly contextLength: number; readonly status?: 'current' | 'older' }[],
  ownModels: readonly { readonly id: string; readonly contextLength: number; readonly fromHub?: true }[] = []
): string | undefined {
  if (provider !== LOCAL_ENHANCER_PROVIDER_ID) return undefined
  // One of the user's own files says so, with the window it runs with (the server's once it was loaded).
  if (isLocalEnhancerOwnFileId(modelId)) {
    const own = findLocalEnhancerModel(ownModels, modelId)
    // Or that it was chosen on Hugging Face.
    if (own === null) return 'A model file'
    const what = own.fromHub === true ? LOCAL_ENHANCER_HUB_GROUP_LABEL : 'Your file'
    return `${what} · ${own.contextLength.toLocaleString('en-US')}-token context`
  }
  const model = findLocalEnhancerModel(localModels, modelId)
  if (model === null) return undefined
  const context = `${model.contextLength.toLocaleString('en-US')}-token context`
  return model.status === 'older' ? `${context} · Older model` : context
}

/**
 * *Use this model* in the window a chat picker or the Workspace panel opened: it takes the place of the one ticked
 * model, and joins several, so that none the user ticked is dropped in silence. An own file that is gone is let go of,
 * as by any pick. Read at the press: the choice may have changed since the window opened.
 */
export async function chooseManagedModel(id: string): Promise<undefined> {
  const selected = selectedModels(useConfigStore.getState().config, LOCAL_ENHANCER_PROVIDER_ID)
  const gone = goneOwnFilesIn(selected, useLocalEnhancerModelsStore.getState().view?.own ?? null)
  const kept = selected.filter((model) => !gone.includes(model))
  // By what was ticked, the gone file included: it stood beside a model that is still wanted.
  const models = selected.length > 1 ? withLeadModel(kept, id) : [id]
  await useConfigStore.getState().patch({ providerSelectedModels: { provider: LOCAL_ENHANCER_PROVIDER_ID, models } })
}

export function ModelPickerDialog({
  open,
  onClose,
  choice
}: {
  open: boolean
  onClose: () => void
  choice?: ModelPickerChoice
}): React.JSX.Element {
  const single = choice !== undefined
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const isGenerating = useChatStore((s) => s.isGenerating)
  const localModels = useLocalEnhancerStore((s) => s.catalog)
  // The user's own files, for their notes (MAIN's list names them among the rows).
  const ownModels = useLocalEnhancerOwnModels()
  const [modelsOpen, setModelsOpen] = useState(false)
  // Opened from a gone file's notice, the window starts on the folders the file was read from.
  const [modelsTab, setModelsTab] = useState<TextModelsTab>('models')
  const [choiceProvider, setChoiceProvider] = useState(choice?.provider ?? '')
  const choiceStart = choice?.provider
  // Each opening starts on the chosen provider.
  useEffect(() => {
    if (open && choiceStart !== undefined) setChoiceProvider(choiceStart)
  }, [open, choiceStart])
  const provider = choice === undefined ? currentProvider(config) : choiceProvider
  const selected =
    choice === undefined
      ? selectedModels(config, provider)
      : choice.model !== null && choice.provider === provider
        ? [choice.model]
        : []
  const local = provider === LOCAL_ENHANCER_PROVIDER_ID
  // Which Built-in AI · Text models are on this computer, read and followed while its list is shown.
  const known = useLocalModelKnowledge(open && local)

  const [models, setModels] = useState<ModelInfo[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [search, setSearch] = useState('')
  // Bumped by every request and by the open effect's cleanup: a reply whose ticket is no
  // longer the latest belongs to a provider no longer shown, or to a closed picker.
  const loadTicket = useRef(0)

  const load = useMemo(
    // `keepList` leaves the list on screen until the new one is here.
    () => async (keepList = false): Promise<void> => {
      const ticket = ++loadTicket.current
      setError(null)
      if (!keepList) setModels(null)
      try {
        const result = await window.api.providers.listModels(provider)
        if (ticket === loadTicket.current) setModels(result)
      } catch (cause) {
        if (ticket === loadTicket.current) setError(cause instanceof Error ? cause.message : String(cause))
      }
    },
    [provider]
  )

  useEffect(() => {
    if (!open) return
    // `_ModelPickerDialogState` is rebuilt per `showDialog`, so
    // the term does not survive a close.
    setSearch('')
    void load()
    return () => {
      loadTicket.current += 1
    }
  }, [open, load])

  const filtered = filterModels(models ?? [], search)
  // A file of the user's that was chosen and that MAIN no longer lists is said to be gone, with the way to
  // the model list, never shown as another model. Only once the user's folders were read.
  const { gone: goneOwn, unread: ownUnread } = useGoneOwnFiles(provider, open ? models : null, selected, () => void load(true))
  // What the user's own pick of a model keeps: a gone file has no row to untick, so the pick lets go of it.
  const keptOnPick = selected.filter((id) => !goneOwn.includes(id))
  // An own file is named by its display name below the list, never by its id.
  // And a catalogue model by its name.
  const shown = (id: string | undefined): string | undefined =>
    id === undefined || !local
      ? id
      : (models?.find((model) => model.id === id)?.name ??
        findLocalEnhancerModel([...ownModels, ...localModels], id)?.label ??
        (goneOwn.includes(id) ? 'A model that is gone' : isLocalEnhancerOwnFileId(id) ? 'A model file' : id))
  const openModelList = (tab: TextModelsTab): void => {
    onClose()
    setModelsTab(tab)
    setModelsOpen(true)
  }
  const toggle = (id: string, next: boolean): void => {
    const models_ = next ? [...keptOnPick, id] : selected.filter((m) => m !== id)
    void patch({ providerSelectedModels: { provider, models: models_ } })
  }
  const pickOne = (id: string): void => {
    choice?.onPick(provider, id)
    onClose()
  }
  const pickProvider = (next: string): void => {
    if (choice !== undefined) setChoiceProvider(next)
    else if (next !== provider) void patch({ api_provider: next })
  }

  const option = (model: ModelInfo, state: LocalModelState | null = null): React.JSX.Element => {
    const note = modelContextNote(provider, model.id, localModels, ownModels)
    return single ? (
      <ModelOption
        key={model.id}
        model={model}
        layout="list"
        note={note}
        state={state}
        role="radio"
        checked={selected[0] === model.id}
        testId={`model-chip-${model.id}`}
        onToggle={() => pickOne(model.id)}
      />
    ) : (
      <ModelOption
        key={model.id}
        model={model}
        layout="list"
        note={note}
        state={state}
        checked={selected.includes(model.id)}
        primary={selected.length > 1 && selected[0] === model.id}
        testId={`model-chip-${model.id}`}
        onToggle={(next) => toggle(model.id, next)}
      />
    )
  }
  // The providers as a column of rows with status dots and notes. A saved
  // key is noted too, so the column says what Workbench's "Key OK" badge used to.
  const providerPane = (
    <div className="settings-picker-side">
      <div className="settings-eyebrow" aria-hidden="true">
        Provider
      </div>
      <ProviderRows
        label="Provider"
        selected={provider}
        testId="model-picker-provider"
        picker="model"
        disabled={choice === undefined && isGenerating}
        onPick={pickProvider}
      />
    </div>
  )

  return (
    <>
      <PickerPopover
        open={open}
        onClose={onClose}
        label="Models"
        testId="model-picker"
        kind="model"
        // The search field once the list is loaded; before that, the chosen provider row.
        initialFocus={() =>
          document.querySelector<HTMLElement>('[data-testid="model-picker"] .kit-field') ??
          document.querySelector<HTMLElement>('[data-testid="model-picker"] [aria-checked="true"]')
        }
      >
        <div className="settings-picker-grid">
          {providerPane}
          <div className="settings-picker-main">
            <div className="settings-picker-head">
              <h2 className="settings-picker-title">Models — {providerLabel(provider, config?.custom_providers)}</h2>
              <IconButton label="Refetch" size="sm" onClick={() => void load()}>
                <RefreshIcon size={16} />
              </IconButton>
            </div>
            {error !== null ? (
              <ModelErrorCard error={error} testId="model-picker-error" />
            ) : models === null ? (
              <p className="settings-empty" role="status">
                Loading…
              </p>
            ) : (
              <>
                {goneOwn.length > 0 ? (
                  <div className="settings-error" role="status" data-testid="model-picker-own-gone">
                    <div className="settings-error-title">
                      <ErrorIcon size={14} aria-hidden="true" />
                      <span>The chosen model is gone</span>
                    </div>
                    <p className="settings-error-text">{LOCAL_ENHANCER_OWN_FILE_SENTENCES.gone}</p>
                    <Button
                      variant="outlined"
                      size="sm"
                      className="settings-error-action"
                      aria-haspopup="dialog"
                      data-testid="model-picker-own-gone-open"
                      onClick={() => openModelList('computer')}
                    >
                      {LOCAL_ENHANCER_MODELS_TITLE}
                    </Button>
                  </div>
                ) : null}
                {ownUnread ? (
                  <p className="settings-hint" role="status" data-testid="model-picker-own-unread">
                    Your folders have not been read yet. Your file stays chosen.
                  </p>
                ) : null}
                <TextField
                  autoFocus
                  aria-label="Search models"
                  placeholder="Search models…"
                  value={search}
                  leading={<SearchIcon size={16} />}
                  onChange={(event) => setSearch(event.target.value)}
                />
                <div
                  className="settings-picker-list"
                  role={single ? 'radiogroup' : 'group'}
                  aria-label={single ? 'Model' : 'Models'}
                >
                  {filtered.length === 0 ? (
                    <p className="settings-empty">
                      No models found
                    </p>
                  ) : (
                    local ? (
                      // What is on this computer first.
                      <LocalModelRuns
                        rows={filtered}
                        catalog={localModels}
                        known={known}
                        chosen={single ? selected.slice(0, 1) : selected}
                        searching={search.length > 0}
                        testId="model-picker"
                      >
                        {({ row, state }) => option(row, state)}
                      </LocalModelRuns>
                    ) : (
                      filtered.map((model) => option(model))
                    )
                  )}
                </div>
              </>
            )}
            {local ? (
              <Button
                variant="text"
                size="sm"
                className="settings-models-manage"
                aria-haspopup="dialog"
                data-testid="model-picker-manage"
                onClick={() => openModelList('models')}
              >
                <LibraryIcon size={14} />
                Manage models…
              </Button>
            ) : null}
            <div className="settings-picker-foot">
              <span className="settings-picker-count" role="status" dir="auto">
                {choice !== undefined ? chosenModelText(shown(selected[0])) : modelCountText(selected.length)}
              </span>
              <Button variant="text" size="sm" onClick={onClose}>
                Done
              </Button>
            </div>
          </div>
        </div>
      </PickerPopover>
      {/* The model list, opened from the gone file's notice or *Manage models…* once the picker has closed. */}
      <LocalEnhancerModelsDialog
        open={modelsOpen}
        onClose={() => setModelsOpen(false)}
        startOn={modelsTab}
        // A picker with a choice of its own (a studio's, the summaries') chooses for itself, never for Chat.
        // A chat picker's choice keeps the other models it ticked.
        {...(choice === undefined
          ? { chosenIds: selectedModels(config, LOCAL_ENHANCER_PROVIDER_ID), onChoose: chooseManagedModel }
          : {
              chosenId: choice.provider === LOCAL_ENHANCER_PROVIDER_ID && choice.follows !== true ? (choice.model ?? '') : '',
              onChoose: (id: string) => {
                choice.onPick(LOCAL_ENHANCER_PROVIDER_ID, id)
                return undefined
              }
            })}
      />
    </>
  )
}

// ═══════════════════════════════════════════════════
// PINNED STRIP
// ═══════════════════════════════════════════════════

/**
 * Always-visible row of provider / model / system-prompt pills. Deliberately rendered outside
 * the panel's scrolling list so it survives any scroll position and every section being
 * collapsed. Neither prototype draws it; it takes each design's pill.
 */
export function QuickSettingsStrip({ modelsLoading = false }: { modelsLoading?: boolean }): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const currentPromptName = usePromptStore((s) => s.currentPromptName)
  const [providerOpen, setProviderOpen] = useState(false)
  const [modelOpen, setModelOpen] = useState(false)
  const [promptOpen, setPromptOpen] = useState(false)

  const provider = providerLabel(currentProvider(config), config?.custom_providers)
  // One of the user's own files by its display name, never its opaque id.
  const ownNames = useLocalEnhancerOwnNames()
  const modelLabel = ownNames(modelChipLabel(config))
  const promptLabel = systemPromptChipLabel(config, currentPromptName)

  return (
    <div className="settings-quick" role="group" aria-label="Quick settings">
      <QuickChip
        icon={<CloudIcon size={14} />}
        label={provider}
        tooltip={`Provider: ${provider}`}
        onClick={() => setProviderOpen(true)}
        testId="quick-provider"
      />
      <QuickChip
        icon={<MemoryIcon size={14} />}
        label={modelLabel}
        tooltip={modelsLoading ? 'Fetching models…' : `Model: ${modelLabel}`}
        muted={modelsLoading}
        onClick={() => setModelOpen(true)}
        testId="quick-model"
      />
      <QuickChip
        icon={<ArticleIcon size={14} />}
        label={promptLabel}
        tooltip={`System prompt: ${promptLabel}`}
        onClick={() => setPromptOpen(true)}
        testId="quick-prompt"
      />

      <ProviderPickerDialog open={providerOpen} onClose={() => setProviderOpen(false)} />
      <ModelPickerDialog open={modelOpen} onClose={() => setModelOpen(false)} />
      <SystemPromptPickerDialog open={promptOpen} onClose={() => setPromptOpen(false)} />
    </div>
  )
}

function QuickChip({
  icon,
  label,
  tooltip,
  onClick,
  muted = false,
  testId
}: {
  icon: ReactNode
  label: string
  tooltip: string
  onClick: () => void
  muted?: boolean
  testId?: string
}): React.JSX.Element {
  const tip = useButtonTooltip(tooltip, undefined, false, {})
  return (
    <>
      <RippleButton
        aria-label={tooltip}
        aria-haspopup="dialog"
        data-testid={testId}
        data-muted={muted ? 'true' : undefined}
        onClick={onClick}
        className="settings-quick-pill kit-focus motion-press-chip"
        {...tip.handlers}
      >
        {icon}
        <span className="settings-quick-label" dir="auto">
          {label}
        </span>
        <ExpandMoreIcon size={14} className="settings-quick-caret" />
      </RippleButton>
      {tip.tooltip}
    </>
  )
}
