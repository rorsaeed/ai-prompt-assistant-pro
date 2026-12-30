import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { FREE_ROUTES, LOCAL_ENHANCER_PROVIDER_ID, providerLabel } from '@shared/config'
import type { LocalEnhancerModelList } from '@shared/ipc'
import type { ModelInfo } from '@shared/models'
import {
  currentProvider,
  expandedSettingsSections,
  freeRoute,
  selectedModels,
  useConfigStore,
  visibleProviders
} from '../../stores/config'

import { useChatStore } from '../../stores/chat'
import {
  localEnhancerOwnModelsOf,
  localEnhancerOwnNamesIn,
  readLocalEnhancerOwnModelsWalked,
  useLocalEnhancerModelsStore,
  useLocalEnhancerOwnNames,
  useLocalModelKnowledge
} from '../../stores/local-enhancer-models'
import { useGlobalDialogStore } from '../../stores/global-dialogs'
import { useLocalEnhancerStore } from '../../stores/local-enhancer'
import type { LocalModelKnowledge, LocalModelState } from '../local-enhancer/local-enhancer-model-list'
import { LocalModelRuns } from '../local-enhancer/LocalModelRuns'

import { promptCategories, promptsByCategory, typesForPrompt, usePromptStore } from '../../stores/prompts'
import { useDesign } from '../../theme/design'
import { SOURCE_PAGE_URL } from '../../links'
import { InterfaceSizeControl } from '../shell/InterfaceSize'
import { DesignGrid, ThemeGrid } from '../shell/ThemePicker'
import { settingsRoute } from '../settings/settings-registry'
import { Badge, Button, IconButton, TextField, TypeChip } from '../ui/controls'
import { Select } from '../ui/Select'
import { showSnackbar } from '../ui/Snackbar'
import {
  ArticleIcon,
  BuildIcon,
  ChevronRightIcon,
  CloseIcon,
  DataObjectIcon,
  DeleteSweepIcon,
  LibraryIcon,
  MemoryIcon,
  MosaicIcon,
  OpenInFullIcon,
  PaletteIcon,
  RefreshIcon,
  RouteIcon,
  SearchIcon,
  SettingsIcon,
  UploadFileIcon
} from '../icons'
import {
  PromptRadioRow,
  QuickSettingsStrip,
  systemPromptChipLabel
} from './QuickSettings'
import { ApiSettingsDialog } from './ApiSettingsDialog'
import { LabelRow, SettingsSection, SettingsSwitchRow } from './settings-chrome'
import {
  AutoSystemPromptSwitch,
  DeleteAllDataAction,
  DeleteTempFilesAction,
  OutputTypeControl,
  SendWithEnterSwitch,
  ThemeModeControl
} from './settings-controls'

import {
  ModelErrorCard,
  ModelOption,
  filterModels,
  useGoneOwnFiles,
  orderModels,
  prunedSelection
} from './parts'
import { SystemPromptBrowser } from '../prompts/SystemPromptBrowser'
import { PromptBuilderDialog } from '../prompts/PromptBuilder'

/**
 * The settings panel ("Workspace"), its pinned quick
 * settings strip, and foldable sections.
 *
 * One tree, two paints (sidebar.css). Signal draws Workspace as its inspector:
 * a 44px head and the sections as rounded cards whose header carries a summary of the
 * section's value. Workbench draws its settings card: a 48px head and
 * flat sections divided by lines, the model count as a badge,
 * plus an "Appearance & input" section holding the appearance settings the app has.
 *
 * Which sections are open is persisted in `expanded_settings_sections`. The prototypes split
 * the old "Configuration" section into Model and System prompt; Model keeps the stored id
 * `configuration`, System prompt is `prompt`. A list written before that split carries no
 * marker, and there the prompt section follows `configuration`, so a panel that showed the
 * prompt list before still shows it.
 */

/** Written with the open sections, so a list from before the split can be told apart. */
const SECTIONS_MARKER = 'split-prompt-section'

export function seedExpandedSections(stored: readonly string[]): Set<string> {
  const open = new Set(stored)
  if (!open.has(SECTIONS_MARKER) && open.has('configuration')) open.add('prompt')
  open.delete(SECTIONS_MARKER)
  return open
}

interface SidebarProps {
  asPersistentPanel?: boolean
  onCollapse?: () => void
  /** Mounting the sidebar kicks off a real model request; tests pass false. */
  autoFetchModels?: boolean
}

export function Sidebar({ asPersistentPanel = false, onCollapse, autoFetchModels = true }: SidebarProps): React.JSX.Element {
  const design = useDesign()
  const navigate = useNavigate()
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const messageCount = useChatStore((s) => s.messages.length)
  const exportable = messageCount > 0
  const currentPromptName = usePromptStore((s) => s.currentPromptName)
  const [appVersion, setAppVersion] = useState('')

  const [availableModels, setAvailableModels] = useState<ModelInfo[] | null>(null)
  const [loadingModels, setLoadingModels] = useState(false)
  const [modelError, setModelError] = useState<string | null>(null)

  const [expanded, setExpanded] = useState<Set<string>>(new Set(['configuration', 'prompt']))
  const sectionsSeeded = useRef(false)
  const persistTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const pendingSections = useRef<string[] | null>(null)
  const modelTicket = useRef(0)

  const provider = currentProvider(config)
  const lastProvider = useRef<string | null>(null)
  const lastFreeRoute = useRef<string | null>(null)

  useEffect(() => {
    let live = true
    void window.api.app.version().then((version) => {
      if (live) setAppVersion(version)
    })
    return () => {
      live = false
    }
  }, [])

  // A section toggled just before the panel unmounts (collapse to the rail, drawer closed) is
  // written at once rather than dropped.
  useEffect(
    () => () => {
      if (persistTimer.current === null) return
      clearTimeout(persistTimer.current)
      persistTimer.current = null
      const sections = pendingSections.current
      pendingSections.current = null
      if (sections !== null) void patch({ expanded_settings_sections: sections })
    },
    [patch]
  )

  useEffect(() => {
    if (config === null || sectionsSeeded.current) return
    sectionsSeeded.current = true
    setExpanded(seedExpandedSections(expandedSettingsSections(config)))
  }, [config])

  const loadModels = useCallback(async () => {
    const ticket = ++modelTicket.current
    setLoadingModels(true)
    setModelError(null)
    try {
      const models = await window.api.providers.listModels(provider)
      // A reply for a provider that is no longer current changes nothing.
      if (ticket !== modelTicket.current) return
      // Prune selected models that no longer exist in available models.
      const currentSelected = selectedModels(useConfigStore.getState().config, provider)
      const pruned = prunedSelection(provider, models, currentSelected)
      if (pruned !== null) await patch({ providerSelectedModels: { provider, models: pruned } })
      setAvailableModels(models)
    } catch (cause) {
      if (ticket === modelTicket.current) setModelError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      if (ticket === modelTicket.current) setLoadingModels(false)
    }
  }, [patch, provider])

  // Refetch when the provider changes, or when the Free route changes while Free is active
  //.
  useEffect(() => {
    if (config === null) return
    const route = freeRoute(config)
    const providerChanged = lastProvider.current !== provider
    const routeChanged = lastFreeRoute.current !== route
    if (!providerChanged && !(provider === 'Free' && routeChanged)) return
    lastProvider.current = provider
    lastFreeRoute.current = route
    setAvailableModels(null)
    if (autoFetchModels) void loadModels()
  }, [autoFetchModels, config, loadModels, provider])

  const toggleSection = (id: string): void => {
    setExpanded((current) => {
      const next = new Set(current)
      if (!next.delete(id)) next.add(id)
      // Debounced: section headers get clicked in quick succession and each write re-encodes
      // and rewrites config.json.
      if (persistTimer.current !== null) clearTimeout(persistTimer.current)
      const sections = [...next, SECTIONS_MARKER]
      pendingSections.current = sections
      persistTimer.current = setTimeout(() => {
        persistTimer.current = null
        pendingSections.current = null
        void patch({ expanded_settings_sections: sections })
      }, 400)
      return next
    })
  }

  const selected = selectedModels(config, provider)
  // One of the user's own files by its display name, never its opaque id.
  const ownNames = useLocalEnhancerOwnNames()
  const firstModel = selected[0]
  const modelSummary = `${providerLabel(provider, config?.custom_providers)}${firstModel !== undefined ? ` · ${ownNames(firstModel)}` : ''}`
  const autoPrompt = config?.auto_system_prompt ?? true
  const promptSummary = autoPrompt
    ? `Auto · ${config?.generation_output_type === 'video' ? 'Video' : 'Image'}`
    : systemPromptChipLabel(config, currentPromptName)

  return (
    <div className="settings-panel" data-testid="sidebar">
      <div className="settings-head">
        <h2 className="settings-title">Workspace</h2>
        {asPersistentPanel && onCollapse !== undefined ? (
          <IconButton label="Collapse sidebar" onClick={onCollapse} data-testid="sidebar-collapse">
            <ChevronRightIcon size={18} />
          </IconButton>
        ) : null}
        {!asPersistentPanel ? (
          <IconButton label="Close" onClick={() => onCollapse?.()}>
            <CloseIcon size={18} />
          </IconButton>
        ) : null}
      </div>

      <QuickSettingsStrip modelsLoading={loadingModels} />

      <div className="settings-scroll">
        <SettingsSection
          id="configuration"
          icon={<MemoryIcon size={16} />}
          title={design === 'workbench' ? 'Model & provider' : 'Model'}
          summary={modelSummary}
          badge={selected.length > 0 ? <Badge tone="accent">{selected.length}</Badge> : null}
          expanded={expanded.has('configuration')}
          onToggle={toggleSection}
        >
          <ModelSection
            availableModels={availableModels}
            loadingModels={loadingModels}
            modelError={modelError}
            onFetchModels={() => void loadModels()}
          />
        </SettingsSection>

        <SettingsSection
          id="prompt"
          icon={<ArticleIcon size={16} />}
          title="System prompt"
          summary={promptSummary}
          expanded={expanded.has('prompt')}
          onToggle={toggleSection}
        >
          <PromptSection />
        </SettingsSection>

        {design === 'workbench' ? (
          <SettingsSection
            id="appearance"
            icon={<PaletteIcon size={16} />}
            title="Appearance & input"
            expanded={expanded.has('appearance')}
            onToggle={toggleSection}
          >
            <AppearanceSection />
          </SettingsSection>
        ) : null}

        {exportable ? (
          <SettingsSection
            id="export"
            icon={<UploadFileIcon size={16} />}
            title="Export"
            summary=".txt · .json"
            expanded={expanded.has('export')}
            onToggle={toggleSection}
          >
            <ExportSection />
          </SettingsSection>
        ) : null}

        <SettingsSection
          id="data"
          icon={<DeleteSweepIcon size={16} />}
          title="Data management"
          expanded={expanded.has('data')}
          onToggle={toggleSection}
        >
          <DataManagementSection />
        </SettingsSection>

        {/* The Settings page gathers everything this panel holds, and more. */}
        <Button
          variant="text"
          size="sm"
          className="settings-all-link"
          onClick={() => void navigate(settingsRoute())}
          data-testid="settings-open-page"
        >
          <SettingsIcon size={14} />
          All settings…
        </Button>

        {/* `FittedBox(fit: BoxFit.scaleDown)`: the links and the version
            need more room than the panel's minimum width leaves, and wrapping would strand
            the separator. Each link shrinks and ellipsises its own label instead, so the row
            stays on one line inside its box at every width the resizer allows. */}
        <div className="settings-foot min-w-0 overflow-hidden" data-testid="sidebar-footer-links">
          <Button
            variant="text"
            size="sm"
            className="settings-foot-link min-w-0 truncate"
            onClick={() => void window.api.shell.openExternal(SOURCE_PAGE_URL)}
          >
            GitHub
          </Button>
          {appVersion.length > 0 ? (
            <>
              <span className="settings-foot-sep" aria-hidden="true" />
              <span className="settings-foot-version">v{appVersion}</span>
            </>
          ) : null}
        </div>
      </div>
    </div>
  )
}

// ═══════════════════════════════════════════════════
// Model
// ═══════════════════════════════════════════════════

function ModelSection({
  availableModels,
  loadingModels,
  modelError,
  onFetchModels
}: {
  availableModels: ModelInfo[] | null
  loadingModels: boolean
  modelError: string | null
  onFetchModels: () => void
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const isGenerating = useChatStore((s) => s.isGenerating)
  const [apiSettingsOpen, setApiSettingsOpen] = useState(false)
  const provider = currentProvider(config)
  const providers = visibleProviders(config)
  // What is on this computer is read beside the models, not after them, so the list is drawn once in its
  // groups instead of moving under the pointer. Never before the models are asked for: reading it looks at the folders.
  const known = useLocalModelKnowledge(provider === LOCAL_ENHANCER_PROVIDER_ID && (loadingModels || availableModels !== null))

  return (
    <>
      <LabelRow
        action={
          <Button variant="text" size="sm" onClick={() => setApiSettingsOpen(true)} data-testid="open-api-settings">
            <SettingsIcon size={14} />
            API Settings
          </Button>
        }
      >
        API Provider
      </LabelRow>
      <Select
        aria-label="API Provider"
        data-testid="provider-select"
        disabled={isGenerating}
        value={provider}
        onValueChange={(next) => void patch({ api_provider: next })}
        searchPlaceholder="Search providers…"
        options={providers.map((option) => ({ value: option, label: providerLabel(option, config?.custom_providers) }))}
      />

      {provider === 'Free' ? (
        <>
          <LabelRow>Free Route</LabelRow>
          <div className="settings-route">
            <RouteIcon size={16} aria-hidden="true" />
            <Select
              aria-label="Free Route"
              data-testid="free-route-select"
              disabled={isGenerating}
              value={freeRoute(config)}
              onValueChange={(route) => void patch({ freeRoute: route })}
              options={FREE_ROUTES.map((route) => ({ value: route.id, label: route.label }))}
            />
          </div>
        </>
      ) : null}

      <LabelRow
        action={
          <Button variant="text" size="sm" disabled={loadingModels} onClick={onFetchModels} data-testid="fetch-models">
            <RefreshIcon size={14} />
            {loadingModels ? 'Fetching...' : 'Fetch Models'}
          </Button>
        }
      >
        Select Model(s) <span className="settings-label-aside">· multi-select</span>
      </LabelRow>

      {modelError !== null ? <ModelErrorCard error={modelError} /> : null}

      {availableModels !== null ? (
        <PanelModels models={availableModels} provider={provider} known={known} onFetchModels={onFetchModels} />
      ) : null}

      <ApiSettingsDialog
        open={apiSettingsOpen}
        onClose={() => {
          setApiSettingsOpen(false)
          // Refresh models in case provider or URL changed.
          onFetchModels()
        }}
      />
    </>
  )
}

/**
 * `_buildGeneralModelPicker`: selected models sort to the front in
 * selection order, everything else keeps the provider's order. Signal wraps them as chips;
 * Workbench lists them as checklist rows in a sunken box (sidebar.css).
 *
 * Built-in AI · Text's are drawn in two groups, on this computer and to download, each model with its mark
 * (`LocalModelRuns`), and *Manage models…* under them opens the whole list.
 */
function PanelModels({
  models,
  provider,
  known,
  onFetchModels
}: {
  models: ModelInfo[]
  provider: string
  /** What is known of Built-in AI · Text's models on this computer. */
  known: LocalModelKnowledge
  onFetchModels: () => void
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const selected = selectedModels(config, provider)
  const [search, setSearch] = useState('')
  const found = filterModels(models, search)
  const shown = orderModels(found, selected)
  // A file of the user's that is gone has no chip here, so the user's own pick lets go of it.
  // Only once the user's folders were read; until then it is kept.
  const { gone: goneOwn } = useGoneOwnFiles(provider, models, selected, onFetchModels)
  const keptOnPick = selected.filter((id) => !goneOwn.includes(id))
  const local = provider === LOCAL_ENHANCER_PROVIDER_ID
  const localModels = useLocalEnhancerStore((s) => s.catalog)
  const setSelection = (models_: string[]): void => {
    void patch({ providerSelectedModels: { provider, models: models_ } })
  }

  const option = (model: ModelInfo, state: LocalModelState | null = null): React.JSX.Element =>
    <ModelOption
      key={model.id}
      model={model}
      layout="chips"
      state={state}
      checked={selected.includes(model.id)}
      testId={`sidebar-model-${model.id}`}
      onToggle={(next) => setSelection(next ? [...keptOnPick, model.id] : selected.filter((id) => id !== model.id))}
    />

  return (
    <>
      {models.length > 8 ? (
        <TextField
          aria-label="Search models"
          placeholder="Search models…"
          value={search}
          leading={<SearchIcon size={16} />}
          onChange={(event) => setSearch(event.target.value)}
        />
      ) : null}
      {shown.length === 0 ? (
        <p className="settings-empty">
          No models found
        </p>
      ) : (
        <div
          className="settings-models"
          data-testid="sidebar-models"
          role="group"
          aria-label="Models"
        >
          {local ? (
            // What is on this computer first.
            <LocalModelRuns
              rows={found}
              catalog={localModels}
              known={known}
              chosen={selected}
              arrange={orderModels}
              searching={search.length > 0}
              testId="sidebar-models"
            >
              {({ row, state }) => option(row, state)}
            </LocalModelRuns>
          ) : (
            shown.map((model) => option(model))
          )}
        </div>
      )}
      {local ? (
        <Button
          variant="text"
          size="sm"
          className="settings-models-manage"
          aria-haspopup="dialog"
          data-testid="sidebar-models-manage"
          onClick={() => useGlobalDialogStore.getState().openTextModels()}
        >
          <LibraryIcon size={14} />
          Manage models…
        </Button>
      ) : null}
    </>
  )
}

// ═══════════════════════════════════════════════════
// System prompt
// ═══════════════════════════════════════════════════

function PromptSection(): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const promptState = usePromptStore()
  const [promptSearch, setPromptSearch] = useState('')
  const [browserOpen, setBrowserOpen] = useState(false)
  const [builderOpen, setBuilderOpen] = useState(false)

  const autoSystemPrompt = config?.auto_system_prompt ?? true
  const byCategory = useMemo(() => promptsByCategory(promptState), [promptState])
  const categories = useMemo(() => promptCategories(promptState), [promptState])

  // Lowercased here, not on the way into state. `sidebar.dart:490-494` keeps the field
  // uncontrolled and only lowercases the query variable, so the user's own capitalisation
  // stays on screen.
  const promptQuery = promptSearch.toLowerCase()
  const matches = (name: string): boolean => promptQuery.length === 0 || name.toLowerCase().includes(promptQuery)
  const pick = (name: string): void => {
    void promptState.selectPrompt(name)
    void patch({ last_system_prompt_name: name })
  }

  return (
    <>
      <SettingsSwitchRow title="Auto System Prompt" hint="Picks prompt by output type">
        <AutoSystemPromptSwitch />
      </SettingsSwitchRow>

      {autoSystemPrompt ? <OutputTypeControl place="panel" className="settings-segment" /> : null}

      <LabelRow
        action={
          <span className="settings-label-actions">
            <IconButton label="Browse all system prompts" size="sm" onClick={() => setBrowserOpen(true)}>
              <MosaicIcon size={16} />
            </IconButton>
            <IconButton label="Open Prompt Builder" size="sm" onClick={() => setBuilderOpen(true)}>
              <BuildIcon size={16} />
            </IconButton>
          </span>
        }
      >
        System Prompt
      </LabelRow>

      <TextField
        aria-label="Search prompts"
        placeholder="Search prompts..."
        value={promptSearch}
        leading={<SearchIcon size={16} />}
        onChange={(event) => setPromptSearch(event.target.value)}
      />

      <div
        className="settings-prompt-list"
        data-dimmed={autoSystemPrompt ? 'true' : undefined}
        inert={autoSystemPrompt}
        role="radiogroup"
        aria-label="System Prompt"
        data-testid="sidebar-prompt-list"
      >
        {categories.map((category) => {
          const names = Object.keys(byCategory[category] ?? {}).filter(matches)
          if (names.length === 0) return null
          return (
            <div key={category} role="group" aria-label={category}>
              <div className="settings-prompt-category" aria-hidden="true">
                {category}
              </div>
              {names.map((name) => (
                <PromptRadioRow
                  key={name}
                  name={name}
                  checked={promptState.currentPromptName === name}
                  testId={`sidebar-prompt-${name}`}
                  onPick={() => pick(name)}
                  trailing={typesForPrompt(promptState, name).map((type) => (
                    <TypeChip key={type} type={type} />
                  ))}
                />
              ))}
            </div>
          )
        })}
      </div>

      <Button variant="outlined" size="sm" className="settings-block" onClick={() => setBrowserOpen(true)}>
        <OpenInFullIcon size={14} />
        Browse all prompts
      </Button>

      <SystemPromptBrowser open={browserOpen} onClose={() => setBrowserOpen(false)} />
      <PromptBuilderDialog open={builderOpen} onClose={() => setBuilderOpen(false)} />
    </>
  )
}

// ═══════════════════════════════════════════════════
// Appearance & input (Workbench)
// ═══════════════════════════════════════════════════

/**
 * Only settings the app has: the theme mode, the theme, the design, the interface size
 * and Send with Enter. The
 * prototype's direction and reduce-motion switches are not settings here (Fixed decision 10).
 *
 * The theme and the design are picked from the same thumbnail cards as the title bar's
 * theme menu (`shell/ThemePicker`), and every change plays the `theme-change` motion.
 * The Settings page's Appearance section shows the same controls in every design.
 */
function AppearanceSection(): React.JSX.Element {
  return (
    <>
      <LabelRow>Theme</LabelRow>
      <ThemeModeControl testId="settings-theme-mode" className="settings-segment" />
      <LabelRow>Colours</LabelRow>
      <ThemeGrid label="Colour theme" testId="settings-theme" placement="settings" />
      <LabelRow>Design</LabelRow>
      <DesignGrid label="Design" testId="settings-design" placement="settings" />
      <LabelRow>Interface size</LabelRow>
      <InterfaceSizeControl placement="settings" />
      <SettingsSwitchRow title="Send with Enter" hint="Off: Ctrl+Enter sends, Enter adds a line">
        <SendWithEnterSwitch testId="settings-send-with-enter" />
      </SettingsSwitchRow>
    </>
  )
}

// ═══════════════════════════════════════════════════
// Export
// ═══════════════════════════════════════════════════

/**
 * `_buildExportSection`. The original calls `Share.share`, which has no
 * Electron equivalent; the port writes to a user-picked destination instead.
 */
function ExportSection(): React.JSX.Element {
  const messages = useChatStore((s) => s.messages)

  const exportTxt = async (): Promise<void> => {
    // An answer from one of the user's own files is named by the file, whose list is read first if it was not.
    const listed = (): LocalEnhancerModelList | null => useLocalEnhancerModelsStore.getState().view
    if (listed()?.own.walkedAt == null && messages.some((message) => message.model?.includes('own:') === true)) {
      await readLocalEnhancerOwnModelsWalked()
    }
    const ownModels = localEnhancerOwnModelsOf(listed())
    const lines: string[] = []
    for (const message of messages) {
      lines.push(`${message.role.toUpperCase()}:`)
      lines.push(message.content)
      if (message.model != null) lines.push(`(Model: ${localEnhancerOwnNamesIn(message.model, ownModels)})`)
      lines.push('')
    }
    const path = await window.api.files.saveExport('conversation.txt', lines.join('\n'), 'txt')
    if (path !== null) showSnackbar(`Saved to ${path}`)
  }

  const exportJson = async (): Promise<void> => {
    const payload = JSON.stringify(messages, null, 2)
    const path = await window.api.files.saveExport('conversation.json', payload, 'json')
    if (path !== null) showSnackbar(`Saved to ${path}`)
  }

  return (
    <>
      <div className="settings-button-row">
        <Button variant="outlined" size="sm" onClick={() => void exportTxt()}>
          <UploadFileIcon size={14} />
          .txt
        </Button>
        <Button variant="outlined" size="sm" onClick={() => void exportJson()}>
          <DataObjectIcon size={14} />
          .json
        </Button>
      </div>
      <p className="settings-hint">Exports the open conversation.</p>
    </>
  )
}

// ═══════════════════════════════════════════════════
// Data management
// ═══════════════════════════════════════════════════

function DataManagementSection(): React.JSX.Element {
  return (
    <>
      <DeleteTempFilesAction testId="delete-temp-files" className="settings-block" />
      <DeleteAllDataAction testId="delete-all-data" className="settings-block" />
    </>
  )
}
