import { useEffect, useState, type CSSProperties, type ReactNode } from 'react'

import {
  FREE_ROUTES,
  resolveFreeRoute,
  LOCAL_ENHANCER_PROVIDER_ID,
  MINIMAX_PROVIDER_ID,
  providerLabel,
  providerUniverse,
  UNSLOTH_PROVIDER_ID,
  LOCAL_ENHANCER_LABEL,
  LOCAL_ENHANCER_POWERED_BY
} from '@shared/config'
import {
  CUSTOM_PROVIDER_COLORS,
  DEFAULT_CUSTOM_PROVIDER_COLOR,
  customProviderColorHex,
  customProviderNameProblem
} from '@shared/custom-providers'
import { currentProvider, isCustomProvider, providerOptions, useConfigStore, visibleProviders } from '../../stores/config'
import { Dialog, DialogActions, DialogBody, DialogTitle } from '../ui/Dialog'
import { ConfirmDialog } from '../ui/ConfirmDialog'
import { Button, Checkbox, IconButton, TextField } from '../ui/controls'
import { Select } from '../ui/Select'
import { showSnackbar } from '../ui/Snackbar'
import { LocalEnhancerConfigDialog } from '../dialogs/LocalEnhancerConfigDialog'
import { LocalEnhancerStorageControl } from '../local-enhancer/LocalEnhancerStorageControl'
import { LocalEnhancerModelsDialog } from '../local-enhancer/LocalEnhancerModelsDialog'
import {
  AddIcon,
  AutoAwesomeIcon,
  BoltIcon,
  CloudQueueIcon,
  DeleteIcon,
  DeveloperBoardIcon,
  DnsIcon,
  GroupsIcon,
  HubIcon,
  KeyIcon,
  LinkIcon,
  MemoryIcon,
  ModelTrainingIcon,
  MosaicIcon,
  OpenInNewIcon,
  PaletteIcon,
  PsychologyIcon,
  RenameIcon,
  RouteIcon,
  SmartToyIcon,
  SwapHorizIcon,
  TuneIcon,
  DownloadIcon,
  VideocamIcon
} from '../icons'
import { ApiDetailHead, ApiSettingsRow, FieldLabel, Labelled, Note, StatusBadge } from './api-settings-parts'

import { isLocalProvider, providerStatus } from './parts'
import { providerLinkOf } from './provider-links'
import { UnslothOptions } from './UnslothOptions'

/**
 * API Settings' content: the provider rows, the CLI engines and the custom
 * providers' add, edit and delete. One component, two hosts: `ApiSettingsDialog` wraps it in its
 * frame, and the Settings page's providers section draws it inline. Both are this code, so
 * everything the dialog can do the page can do, and both read and write the one config store.
 *
 * The Local Enhancer is a provider like any other, stored as `local_enhancer` since
 * Its `data-testid`s carry the stored id.
 *
 * One arrangement in every design, Workbench's (sidebar.css,
 * `.api-*`): a list of full-width rows divided by lines, each with its brand dot, its status
 * badge and the "visible in sidebar" switch, that opens in place to the provider's details. The
 * expanded row starts with what Signal's detail pane headed its form with — the brand tile and
 * the whole subtitle — above the provider's links, fields and options.
 *
 * Reordered. Three groups of those rows: the local providers, the CLI
 * engines, which need no key (`CliEnginesSection`), and the API providers with the custom ones.
 * The one open row can be in any of them.
 *
 * The renderer never holds a key: a key field starts empty, is a password input, and says
 * only whether a key is saved (`has_api_key`).
 */

interface ProviderMeta {
  icon: ReactNode
  subtitle: string
  color: string
}

const PROVIDER_META: Record<string, ProviderMeta> = {
  Free: {
    icon: <CloudQueueIcon size={20} />,
    subtitle: 'Free AI — no API key required',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#4CAF50'
  },
  [LOCAL_ENHANCER_PROVIDER_ID]: {
    icon: <MemoryIcon size={20} />,
    subtitle: 'Local GGUF inference — no API key, runs on this machine',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#14B8A6'
  },
  Ollama: {
    icon: <SmartToyIcon size={20} />,
    subtitle: 'Local Ollama server',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#FF9800'
  },
  'LM Studio': {
    icon: <TuneIcon size={20} />,
    subtitle: 'LM Studio local server',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#9C27B0'
  },
  Koboldcpp: {
    icon: <DeveloperBoardIcon size={20} />,
    subtitle: 'KoboldCpp local server',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#E91E63'
  },
  Google: {
    icon: <AutoAwesomeIcon size={20} />,
    subtitle: 'Google Gemini — requires an API key (free tier available)',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#00BCD4'
  },
  'Vertex AI': {
    icon: <HubIcon size={20} />,
    subtitle: 'Google Cloud Vertex AI — requires a Google Cloud project',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#4285F4'
  },
  OpenAI: {
    icon: <SmartToyIcon size={20} />,
    subtitle: 'GPT-4.1, o3, o4 — requires an API key',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#10A37F'
  },
  Anthropic: {
    icon: <PsychologyIcon size={20} />,
    subtitle: 'Claude 4 Sonnet, Opus, Haiku — requires an API key',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#D97706'
  },
  Mistral: {
    icon: <MosaicIcon size={20} />,
    subtitle: 'Mistral Large, Codestral — requires an API key',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#FF7000'
  },
  OpenRouter: {
    icon: <HubIcon size={20} />,
    subtitle: 'Multi-provider gateway — requires an API key',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#6366F1'
  },
  Groq: {
    icon: <BoltIcon size={20} />,
    subtitle: 'Ultra-fast inference — requires an API key',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#F55036'
  },
  Together: {
    icon: <GroupsIcon size={20} />,
    subtitle: 'Open-source models — requires an API key',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#0EA5E9'
  },
  SwiftRouter: {
    icon: <SwapHorizIcon size={20} />,
    subtitle:
      'Multi-provider gateway — requires an API key (free balance available)',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#3B82F6'
  },
  NVIDIA: {
    icon: <MemoryIcon size={20} />,
    subtitle: 'NVIDIA NIM chat and image models — requires an API key (free)',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#76B900'
  },
  OmniRoute: {
    // `Icons.alt_route_rounded` has no counterpart in this icon set;
    // `RouteIcon` is the nearest genuine Material glyph already shipped.
    icon: <RouteIcon size={20} />,
    subtitle: 'Local AI gateway — 291+ providers, API key optional',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#8B5CF6'
  },
  [UNSLOTH_PROVIDER_ID]: {
    icon: <ModelTrainingIcon size={20} />,
    subtitle: 'Unsloth Studio local server — API key optional',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#16A34A'
  },
  [MINIMAX_PROVIDER_ID]: {
    icon: <VideocamIcon size={20} />,
    subtitle: 'MiniMax M3 chat — requires an API key',
    // design-waiver(colour): the provider's brand colour, data that identifies it, not styling
    color: '#E5446D'
  }
}

/**
 * Providers whose API key is optional. OmniRoute runs keyless by default
 * (`REQUIRE_API_KEY=false`), so the field is labelled to say so rather than reading as a
 * missing requirement.
 */
const KEY_OPTIONAL_PROVIDERS: ReadonlySet<string> = new Set(['OmniRoute', UNSLOTH_PROVIDER_ID])

function metaFor(config: ReturnType<typeof useConfigStore.getState>['config'], provider: string): ProviderMeta {
  return (
    PROVIDER_META[provider] ?? {
      icon: <DnsIcon size={20} />,
      subtitle: 'Custom OpenAI-compatible provider',
      color: customProviderColorHex(config?.custom_providers?.[provider]?.color)
    }
  )
}

/**
 * Where the content is drawn. `dialog`: inside API Settings' frame, its body scrolling and
 * "Add Custom Provider" beside Close in the dialog's actions. `page`: inline on the Settings
 * page, rooted at `settings-page-providers`, with "Add Custom Provider" at the head of the
 * providers' group.
 */
export type ApiSettingsHost = 'dialog' | 'page'

export function ApiSettingsContent({
  host,
  open,
  onClose
}: {
  host: ApiSettingsHost
  /** Whether the host shows it: the dialog's open state; always true on the page. */
  open: boolean
  /** The dialog's Close button; the page has none. */
  onClose?: () => void
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  // The one open row, if any: rows open and close in place, and every row starts closed.
  const [selected, setSelected] = useState<string | null>(null)
  const [addOpen, setAddOpen] = useState(false)
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null)
  // The custom provider being edited; kept after its dialog closes so the dialog can animate out.
  // `opened` counts the opens, so each one mounts a fresh form from what is stored at that moment.
  const [edit, setEdit] = useState<{ id: string; open: boolean; opened: number } | null>(null)

  const options = providerOptions(config)
  const visible = visibleProviders(config)
  const active = currentProvider(config)
  const custom = config?.custom_providers

  useEffect(() => {
    if (open) setSelected(null)
  }, [open])

  const toggle = (provider: string): void => {
    setSelected(selected === provider ? null : provider)
  }

  const setVisible = (provider: string, next: boolean): void => {
    const updated = [...visible]
    if (next) {
      if (!updated.includes(provider)) updated.push(provider)
    } else {
      // Keep at least one provider visible.
      if (updated.length <= 1) {
        showSnackbar('At least one provider must be visible.')
        return
      }
      updated.splice(updated.indexOf(provider), 1)
    }
    void patch({ visible_providers: updated })
  }

  const detail = (provider: string): React.JSX.Element => {
    const meta = metaFor(config, provider)
    const link = providerLinkOf(provider)
    return (
      <>
        <ApiDetailHead icon={meta.icon} color={meta.color}>
          {meta.subtitle}
        </ApiDetailHead>
        {link !== null ? (
          <Button
            variant="text"
            size="sm"
            className="api-link"
            onClick={() => void window.api.shell.openExternal(link.url)}
          >
            <OpenInNewIcon size={14} />
            {link.label}
          </Button>
        ) : null}
        <ProviderFields key={provider} provider={provider} />
      </>
    )
  }

  const addButton = (
    <Button
      variant="text"
      size={host === 'page' ? 'sm' : undefined}
      className={host === 'page' ? 'api-group-action' : 'api-add'}
      onClick={() => setAddOpen(true)}
      data-testid="add-custom-provider"
    >
      <AddIcon size={16} />
      Add Custom Provider
    </Button>
  )

  const rows = (providers: readonly string[]): React.JSX.Element[] =>
    providers.map((provider) => {
      const label = providerLabel(provider, custom)
      const meta = metaFor(config, provider)
      return (
        <ApiSettingsRow
          key={provider}
          provider={provider}
          label={label}
          color={meta.color}
          subtitle={meta.subtitle}
          badge={<StatusBadge status={providerStatus(config, provider)} />}
          active={active === provider}
          shown={selected === provider}
          onToggle={() => toggle(provider)}
          visible={visible.includes(provider)}
          onVisible={(next) => setVisible(provider, next)}
          actions={
            isCustomProvider(config, provider) ? (
              <>
                <IconButton
                  label={`Edit ${label}`}
                  tooltip="Edit name and colour"
                  size="sm"
                  tone="default"
                  data-testid={`edit-custom-provider-${provider}`}
                  onClick={() => setEdit((last) => ({ id: provider, open: true, opened: (last?.opened ?? 0) + 1 }))}
                >
                  <RenameIcon size={16} />
                </IconButton>
                <IconButton label="Delete custom provider" size="sm" tone="default" className="api-delete" onClick={() => setDeleteTarget(provider)}>
                  <DeleteIcon size={16} />
                </IconButton>
              </>
            ) : undefined
          }
        >
          {detail(provider)}
        </ApiSettingsRow>
      )
    })

  // Two groups, in this order — the providers that run on this computer, then the API providers (custom providers among them).
  const localOptions = options.filter((provider) => isLocalProvider(provider))
  const apiOptions = options.filter((provider) => !isLocalProvider(provider))

  const body = (
    <>
      <section className="api-group" aria-labelledby={`api-group-local-${host}`} data-testid="api-group-local">
        <div className="api-group-head">
          <div className="api-group-text">
            <h3 className="api-group-title" id={`api-group-local-${host}`}>
              Local
            </h3>
            <p className="api-group-sub">Models and servers that run on this computer. Where a key is asked for, it is optional.</p>
          </div>
        </div>
        <div className="api-list" role="list" aria-label="Local providers">
          {rows(localOptions)}
        </div>
      </section>
      <section className="api-group" aria-labelledby={`api-group-providers-${host}`} data-testid="api-group-providers">
        <div className="api-group-head">
          <div className="api-group-text">
            <h3 className="api-group-title" id={`api-group-providers-${host}`}>
              API providers
            </h3>
          </div>
          {host === 'page' ? addButton : null}
        </div>
        <div className="api-list" role="list" aria-label="Providers">
          {rows(apiOptions)}
        </div>
      </section>
    </>
  )

  const dialogs = (
    <>
      <AddCustomProviderDialog open={addOpen} onClose={() => setAddOpen(false)} />

      {edit === null ? null : (
        <EditCustomProviderDialog
          key={`${edit.id}:${edit.opened}`}
          id={edit.id}
          open={edit.open}
          onClose={() => setEdit({ ...edit, open: false })}
        />
      )}

      <ConfirmDialog
        open={deleteTarget !== null}
        title="Delete Custom Provider"
        label="Delete Custom Provider"
        message={
          <span className="whitespace-pre-line">
            {`Are you sure you want to delete "${deleteTarget === null ? '' : providerLabel(deleteTarget, custom)}"?\n\nThis will remove the provider and all its settings.`}
          </span>
        }
        confirmLabel="Delete"
        destructive
        maxWidth={420}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={() => {
          const target = deleteTarget
          setDeleteTarget(null)
          if (target !== null) {
            if (selected === target) setSelected(null)
            void patch({ removeCustomProvider: target })
          }
        }}
      />
    </>
  )

  if (host === 'page') {
    return (
      <div className="api-inline" data-testid="settings-page-providers">
        {body}
        {dialogs}
      </div>
    )
  }

  return (
    <>
      <DialogBody>{body}</DialogBody>
      <DialogActions>
        {addButton}
        <Button variant="text" onClick={onClose}>
          Close
        </Button>
      </DialogActions>
      {dialogs}
    </>
  )
}

function ProviderFields({ provider }: { provider: string }): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const setKey = useConfigStore((s) => s.setProviderApiKey)
  const providerConfig = config?.providers[provider]

  const [url, setUrl] = useState(providerConfig?.api_base_url ?? '')
  // What the user types, never a stored key: the renderer is told only `has_api_key`.
  const [key, setKey_] = useState('')

  useEffect(() => {
    setUrl(providerConfig?.api_base_url ?? '')
  }, [providerConfig?.api_base_url])

  const urlField = (
    <Labelled icon={<LinkIcon size={16} />} label="API Base URL">
      <TextField
        className="api-mono"
        dir="ltr"
        data-testid={`base-url-${provider}`}
        value={url}
        onChange={(event) => {
          setUrl(event.target.value)
          void patch({ providerBaseUrl: { provider, url: event.target.value } })
        }}
      />
    </Labelled>
  )

  const keyOptional = KEY_OPTIONAL_PROVIDERS.has(provider)
  const saved = providerConfig?.has_api_key === true
  const onKey = (value: string): void => {
    setKey_(value)
    void setKey(provider, value.length === 0 ? null : value)
  }
  const keyField = (
    <Labelled icon={<KeyIcon size={16} />} label={keyOptional ? 'API Key (optional)' : 'API Key'}>
      <KeyInput
        testId={`api-key-${provider}`}
        saved={saved}
        value={key}
        onChange={onKey}
        placeholder={keyOptional ? `Leave empty unless ${provider} requires a key` : `Enter your ${provider} API key`}
      />
    </Labelled>
  )

  const googleOptions = (target: 'Google' | 'Vertex AI'): React.JSX.Element => (
    <>
      <Labelled icon={<PsychologyIcon size={16} />} label="Thinking Level">
        <Select
          data-testid={`thinking-level-${target}`}
          value={providerConfig?.google_thinking_level ?? 'none'}
          onValueChange={(level) =>
            void patch({
              googleThinkingLevel: {
                provider: target,
                level: level === 'none' ? null : level
              }
            })
          }
          options={[
            { value: 'none', label: 'None (default)' },
            { value: 'LOW', label: 'Low' },
            { value: 'MEDIUM', label: 'Medium' },
            { value: 'HIGH', label: 'High' }
          ]}
        />
      </Labelled>
      <Checkbox
        checked={providerConfig?.google_search_grounding ?? false}
        onChange={(next) => void patch({ googleSearchGrounding: { provider: target, value: next } })}
        label={
          <span>
            Enable Google Search grounding
            <span className="api-hint">Adds real-time web search to responses</span>
          </span>
        }
      />
      <Checkbox
        checked={providerConfig?.google_safety_off ?? false}
        onChange={(next) => void patch({ googleSafetyOff: { provider: target, value: next } })}
        label={
          <span>
            Disable safety filters
            <span className="api-hint">
              {target === 'Google' ? 'Sets all safety thresholds to OFF' : 'Sets all safety thresholds to BLOCK_NONE'}
            </span>
          </span>
        }
      />
    </>
  )

  switch (provider) {
    case 'Google':
      return (
        <div className="api-fields">
          {keyField}
          {urlField}
          {googleOptions('Google')}
        </div>
      )
    case 'Vertex AI':
      return (
        <div className="api-fields">
          <Labelled icon={<KeyIcon size={16} />} label="API Key / OAuth Token">
            <KeyInput
              testId="api-key-Vertex AI"
              saved={saved}
              value={key}
              onChange={onKey}
              placeholder="Enter your Vertex AI API key or token"
            />
          </Labelled>
          {urlField}
          {googleOptions('Vertex AI')}
        </div>
      )
    case 'Free':
      return (
        <div className="api-fields">
          <Labelled icon={<RouteIcon size={16} />} label="Route">
            <Select
              data-testid="free-route"
              value={resolveFreeRoute(providerConfig?.free_route).id}
              onValueChange={(route) => void patch({ freeRoute: route })}
              options={FREE_ROUTES.map((route) => ({ value: route.id, label: route.label }))}
            />
          </Labelled>
          {urlField}
          <Note>
            Not all models support image analysis. As a free service, availability may vary.
          </Note>
        </div>
      )
    case 'Ollama':
      return (
        <div className="api-fields">
          {urlField}
          <Labelled icon={<TuneIcon size={16} />} label="Keep Alive (-1 for default)">
            <TextField
              type="number"
              data-testid="ollama-keep-alive"
              defaultValue={String(providerConfig?.keep_alive ?? -1)}
              onChange={(event) => {
                const parsed = Number.parseInt(event.target.value, 10)
                if (Number.isFinite(parsed)) void patch({ ollamaKeepAlive: parsed })
              }}
            />
          </Labelled>
        </div>
      )
    case 'LM Studio':
      return (
        <div className="api-fields">
          {urlField}
          <Checkbox
            checked={providerConfig?.unload_after_response ?? false}
            onChange={(next) => void patch({ lmStudioUnloadAfterResponse: next })}
            label="Unload model after response"
          />
        </div>
      )
    case 'Koboldcpp':
      return <div className="api-fields">{urlField}</div>
    case UNSLOTH_PROVIDER_ID:
      return (
        <div className="api-fields">
          {keyField}
          {urlField}
          <UnslothOptions />
        </div>
      )
    case LOCAL_ENHANCER_PROVIDER_ID:
      return <LocalEnhancerFields />
    default:
      return (
        <div className="api-fields">
          {keyField}
          {urlField}
        </div>
      )
  }
}

/**
 * `_buildWan2GPFields`: the server base URL, the auto-unload
 * checkbox, and the button that opens the advanced settings dialog — a modal on top of this
 * modal (the measurements). The models' storage location sits on
 * the card itself, above that button, instead of inside the dialog.
 */
function LocalEnhancerFields(): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const providerConfig = config?.providers[LOCAL_ENHANCER_PROVIDER_ID]
  const [url, setUrl] = useState(providerConfig?.api_base_url ?? '')
  const [advancedOpen, setAdvancedOpen] = useState(false)
  // The model list, opened from the card.
  const [modelsOpen, setModelsOpen] = useState(false)

  useEffect(() => {
    setUrl(providerConfig?.api_base_url ?? '')
  }, [providerConfig?.api_base_url])

  return (
    <div className="api-fields">
      {/* The app's own text model, named for what it is, with the program it runs. */}
      <p className="api-hint" data-testid="local-enhancer-powered-by">
        The app’s own text model, run on this computer. Powered by {LOCAL_ENHANCER_POWERED_BY}.
      </p>
      <Labelled icon={<LinkIcon size={16} />} label="Server Base URL">
        <TextField
          className="api-mono"
          dir="ltr"
          data-testid="base-url-local_enhancer"
          placeholder="http://127.0.0.1:7860"
          value={url}
          onChange={(event) => {
            setUrl(event.target.value)
            void patch({ providerBaseUrl: { provider: LOCAL_ENHANCER_PROVIDER_ID, url: event.target.value } })
          }}
        />
      </Labelled>
      <Checkbox
        checked={providerConfig?.local_enhancer_auto_unload ?? false}
        onChange={(next) => void patch({ localEnhancer: { autoUnload: next } })}
        label={
          <span>
            Auto-unload model after enhance
            <span className="api-hint">Frees the GPU as soon as a reply finishes</span>
          </span>
        }
      />
      <LocalEnhancerStorageControl />
      <Button
        variant="outlined"
        aria-haspopup="dialog"
        data-testid="open-local-enhancer-models"
        onClick={() => setModelsOpen(true)}
      >
        <DownloadIcon size={16} />
        Models of {LOCAL_ENHANCER_LABEL}
      </Button>
      <LocalEnhancerModelsDialog open={modelsOpen} onClose={() => setModelsOpen(false)} />
      <Button variant="outlined" data-testid="open-local-enhancer-settings" onClick={() => setAdvancedOpen(true)}>
        <TuneIcon size={16} />
        Advanced settings of {LOCAL_ENHANCER_LABEL}
      </Button>
      <LocalEnhancerConfigDialog open={advancedOpen} onClose={() => setAdvancedOpen(false)} />
    </div>
  )
}

/**
 * A key field: a password input that starts empty and holds only what the user types. A
 * stored key is shown only as "saved", from `has_api_key`.
 */
function KeyInput({
  testId,
  saved,
  value,
  onChange,
  placeholder
}: {
  testId: string
  saved: boolean
  value: string
  onChange: (value: string) => void
  placeholder: string
}): React.JSX.Element {
  return (
    <TextField
      type="password"
      className="api-mono"
      dir="ltr"
      autoComplete="off"
      spellCheck={false}
      data-testid={testId}
      placeholder={saved ? '•••••••• (saved)' : placeholder}
      value={value}
      onChange={(event) => onChange(event.target.value)}
    />
  )
}

function AddCustomProviderDialog({ open, onClose }: { open: boolean; onClose: () => void }): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const [name, setName] = useState('')
  const [url, setUrl] = useState('http://localhost:8080')
  const [error, setError] = useState<string | null>(null)

  const submit = (): void => {
    const trimmedName = name.trim()
    const trimmedUrl = url.trim()
    if (trimmedName.length === 0) {
      setError('Name is required')
      return
    }
    const existing = providerOptions(config)
    if (
      existing.includes(trimmedName) ||
      existing.some((provider) => providerLabel(provider, config?.custom_providers) === trimmedName)
    ) {
      setError('A provider with this name already exists')
      return
    }
    if (trimmedUrl.length === 0) {
      setError('URL is required')
      return
    }
    try {
      const parsed = new URL(trimmedUrl)
      if (parsed.protocol.length === 0) throw new Error('no scheme')
    } catch {
      setError('Enter a valid URL')
      return
    }
    void patch({ addCustomProvider: { name: trimmedName, baseUrl: trimmedUrl } })
    setName('')
    setError(null)
    onClose()
  }

  return (
    <Dialog open={open} onClose={onClose} label="Add Custom Provider" maxWidth={460} testId="add-custom-provider-dialog">
      <DialogTitle>Add Custom Provider</DialogTitle>
      <DialogBody>
        <div className="api-fields">
          <Labelled icon={<DnsIcon size={16} />} label="Provider Name">
            <TextField
              autoFocus
              dir="auto"
              data-testid="custom-provider-name"
              placeholder="e.g. My Local Server"
              value={name}
              aria-invalid={error !== null && name.trim().length === 0 ? true : undefined}
              onChange={(event) => setName(event.target.value)}
            />
          </Labelled>
          <Labelled icon={<LinkIcon size={16} />} label="Base URL">
            <TextField
              className="api-mono"
              dir="ltr"
              data-testid="custom-provider-url"
              placeholder="http://localhost:8080"
              value={url}
              onChange={(event) => setUrl(event.target.value)}
            />
          </Labelled>
          {error !== null ? (
            <p className="api-error" role="alert">
              {error}
            </p>
          ) : null}
          <Note>The provider must be OpenAI-compatible (supports /v1/chat/completions).</Note>
        </div>
      </DialogBody>
      <DialogActions>
        <Button variant="text" onClick={onClose}>
          Cancel
        </Button>
        <Button variant="primary" onClick={submit} data-testid="custom-provider-submit">
          Add
        </Button>
      </DialogActions>
    </Dialog>
  )
}

/**
 * Editing a custom provider: its display name and its colour. The id, the record
 * key that conversations and `visible_providers` refer to, never changes. The name follows the
 * add form's rules (not blank, no other provider's, not a CLI engine's) and MAIN checks them
 * again; the colour is one of `CUSTOM_PROVIDER_COLORS`, stored as the schema's integer.
 */
function EditCustomProviderDialog({
  id,
  open,
  onClose
}: {
  id: string
  open: boolean
  onClose: () => void
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const custom = config?.custom_providers
  // Mounted afresh on every open (keyed by id and open count), so the form starts from what is stored now.
  const [name, setName] = useState(() => providerLabel(id, custom))
  const [color, setColor] = useState(() => custom?.[id]?.color ?? DEFAULT_CUSTOM_PROVIDER_COLOR)
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const fieldId = `custom-provider-edit-${id.replace(/[^A-Za-z0-9_-]/g, '-')}`

  const submit = async (): Promise<void> => {
    const others = providerUniverse(Object.keys(custom ?? {}))
      .filter((other) => other !== id)
      .map((other) => ({ id: other, label: providerLabel(other, custom) }))
    const problem = customProviderNameProblem(name, id, others)
    if (problem !== null) {
      setError(problem)
      return
    }
    setSaving(true)
    try {
      await patch({ updateCustomProvider: { id, displayName: name.trim(), color } })
    } catch {
      setSaving(false)
      setError('The provider could not be saved. Try again.')
      return
    }
    setSaving(false)
    setError(null)
    onClose()
  }

  return (
    <Dialog open={open} onClose={onClose} label="Edit Custom Provider" maxWidth={460} testId="edit-custom-provider-dialog" stacked>
      <DialogTitle>Edit Custom Provider</DialogTitle>
      <DialogBody>
        <form
          className="api-fields"
          onSubmit={(event) => {
            event.preventDefault()
            void submit()
          }}
        >
          <Labelled icon={<DnsIcon size={16} />} label="Provider Name">
            <TextField
              autoFocus
              dir="auto"
              data-testid="custom-provider-edit-name"
              value={name}
              aria-invalid={error !== null ? true : undefined}
              aria-describedby={error !== null ? `${fieldId}-error` : undefined}
              onChange={(event) => {
                setName(event.target.value)
                setError(null)
              }}
            />
          </Labelled>
          <div className="api-field" role="radiogroup" aria-labelledby={`${fieldId}-colour`}>
            <span id={`${fieldId}-colour`}>
              <FieldLabel icon={<PaletteIcon size={16} />}>Colour</FieldLabel>
            </span>
            <div className="api-swatches">
              {CUSTOM_PROVIDER_COLORS.map((swatch) => {
                const hex = customProviderColorHex(swatch.value)
                return (
                  <input
                    key={swatch.value}
                    type="radio"
                    name={`${fieldId}-colour`}
                    value={hex}
                    aria-label={swatch.name}
                    title={swatch.name}
                    checked={(color & 0xffffff) === (swatch.value & 0xffffff)}
                    onChange={() => setColor(swatch.value)}
                    className="api-swatch kit-focus"
                    data-testid={`custom-provider-edit-color-${hex.slice(1)}`}
                    style={{ '--brand': hex } as CSSProperties}
                  />
                )
              })}
            </div>
          </div>
          {error !== null ? (
            <p className="api-error" role="alert" id={`${fieldId}-error`} data-testid="custom-provider-edit-error">
              {error}
            </p>
          ) : null}
          <Note>The provider keeps its address, its key and its conversations; only how it is shown changes.</Note>
        </form>
      </DialogBody>
      <DialogActions>
        <Button variant="text" onClick={onClose}>
          Cancel
        </Button>
        <Button variant="primary" disabled={saving} onClick={() => void submit()} data-testid="custom-provider-edit-submit">
          Save
        </Button>
      </DialogActions>
    </Dialog>
  )
}
