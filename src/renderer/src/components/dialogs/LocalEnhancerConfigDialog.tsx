import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  DEFAULT_LLAMA_CPP_BUILD,
  LLAMA_CPP_BACKENDS,
  LLAMA_CPP_BACKEND_HINTS,
  LLAMA_CPP_BACKEND_LABELS,
  LOCAL_ENHANCER_FPS_OPTIONS,
  storedLlamaCppBackend,
  type LlamaCppBackend,
  type LocalEnhancerModelSpec,
  alwaysThinks,
  findLocalEnhancerModel,
  localEnhancerSettings,
  supportsThinkingControl
} from '@shared/local-enhancer'
import { providerConfigOf, useConfigStore } from '../../stores/config'
import { localEnhancerCatalogIds, useLocalEnhancerStore } from '../../stores/local-enhancer'
import { followLocalEnhancerOwnModels, useLocalEnhancerModelsStore, useLocalEnhancerOwnModels } from '../../stores/local-enhancer-models'
import { isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'
import { Dialog, DialogActions, DialogBody, DialogTitle } from '../ui/Dialog'
import { FilledButton, FilterChip, IconButton, OutlinedButton, Slider, Spinner, Switch, TextButton, TextField } from '../ui/controls'
import { Select } from '../ui/Select'
import { showSnackbar } from '../ui/Snackbar'
import {
  CasinoIcon,
  CloseIcon,
  DownloadIcon,
  MemoryIcon,
  PsychologyIcon,
  SmartToyIcon,
  TagIcon,
  TuneIcon
} from '../icons'

import { LOCAL_ENHANCER_PROVIDER_ID, LOCAL_ENHANCER_LABEL } from '@shared/config'
import { LocalEnhancerModelsDialog } from '../local-enhancer/LocalEnhancerModelsDialog'
import { localEnhancerModelOptions } from '../local-enhancer/local-enhancer-model-list'

/**
 * "Local Enhancer Settings",
 * opened from the Local Enhancer card in API Settings (dialog row 22, a modal
 * stacked on a modal).
 *
 * The form is local state until Save, exactly as the Dart's `_save` is: it
 * awaits twelve `ConfigProvider` updates at once and only then tells the
 * runtime. Here that is one `localEnhancer` config patch, then
 * `localEnhancer:applySettings` so MAIN re-reads the build tag.
 *
 * The download storage location is not here: it is `LocalEnhancerStorageControl`, drawn on the Local Enhancer's API
 * Settings card, on the Settings page's Storage & data section, in the download dialogs and in
 * the model window, and applied as it is chosen. This dialog's Save leaves those two keys as they are.
 *
 * Neither design prototype draws this dialog. It is built from the kit: the
 * shared dialog head, eyebrow section titles between hairlines, kit sliders, chips, radios
 * and switches; every colour a token, in `local-enhancer.css`.
 */

function SliderRow({
  label,
  displayValue,
  value,
  min,
  max,
  step,
  testId,
  onChange
}: {
  label: string
  displayValue: string
  value: number
  min: number
  max: number
  step: number
  testId: string
  onChange: (next: number) => void
}): React.JSX.Element {
  return (
    <div className="lx-slider">
      <div className="lx-row">
        <span className="lx-field-label">{label}</span>
        <span className="lx-value" data-testid={`${testId}-value`}>
          {displayValue}
        </span>
      </div>
      <Slider
        aria-label={label}
        aria-valuetext={displayValue}
        data-testid={testId}
        min={min}
        max={max}
        step={step}
        value={Math.min(Math.max(value, min), max)}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </div>
  )
}

function SectionLabel({ children }: { children: string }): React.JSX.Element {
  return <h3 className="gd-section-title lx-section-title">{children}</h3>
}

function Hint({ children }: { children: string }): React.JSX.Element {
  return <p className="lx-hint">{children}</p>
}

/** A field label: an optional glyph, then the text, above its control. */
function FieldLabel({ icon, children }: { icon?: ReactNode; children: string }): React.JSX.Element {
  return (
    <span className="lx-field-label">
      {icon}
      {children}
    </span>
  )
}

/**
 * `fps == fps.truncateToDouble ? '${fps.toInt}': '$fps'` (`:373-375, 395`)
 * — `2` for a whole number, `0.5` otherwise.
 */
/** The backend choice's value for "follow the computer". */
const AUTO_BACKEND = 'auto'
type BackendChoice = LlamaCppBackend | typeof AUTO_BACKEND

function backendOptions(
  detected: LlamaCppBackend | null
): { value: string; label: string; hint: string }[] {
  return [
    {
      value: AUTO_BACKEND,
      label: detected === null ? 'Automatic' : `Automatic (${LLAMA_CPP_BACKEND_LABELS[detected]})`,
      hint: 'Chosen for this computer’s graphics card.'
    },
    ...LLAMA_CPP_BACKENDS.map((value) => ({
      value,
      label: LLAMA_CPP_BACKEND_LABELS[value],
      hint: LLAMA_CPP_BACKEND_HINTS[value]
    }))
  ]
}

function backendHint(choice: BackendChoice, detected: LlamaCppBackend | null): string {
  if (choice !== AUTO_BACKEND) return LLAMA_CPP_BACKEND_HINTS[choice]
  if (detected === null) return 'Chosen for this computer’s graphics card.'
  return `This computer gets the ${LLAMA_CPP_BACKEND_LABELS[detected]} build. ${LLAMA_CPP_BACKEND_HINTS[detected]}`
}

function fpsLabel(fps: number): string {
  return Number.isInteger(fps) ? String(Math.trunc(fps)) : String(fps)
}

/**
 * Whether choosing a model turns the thinking choice off: one that does not think at all. A model that always thinks
 * (gpt-oss 20B) has no switch either, but the stored choice waits behind it for the next model that has one.
 */
function turnsThinkingOff(model: LocalEnhancerModelSpec | null): boolean {
  return !supportsThinkingControl(model) && !alwaysThinks(model)
}

export function LocalEnhancerConfigDialog({
  open,
  onClose
}: {
  open: boolean
  onClose: () => void
}): React.JSX.Element {
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const status = useLocalEnhancerStore((s) => s.status)
  const applySettings = useLocalEnhancerStore((s) => s.applySettings)
  const unload = useLocalEnhancerStore((s) => s.unload)
  // The models of MAIN's catalogue in use, the seven until it has arrived.
  const catalog = useLocalEnhancerStore((s) => s.catalog)
  const catalogLoaded = useLocalEnhancerStore((s) => s.catalogLoaded)
  const ensureCatalog = useLocalEnhancerStore((s) => s.ensureCatalog)
  // The backend MAIN detected for this computer, named in *Automatic*.
  const detectedBackend = useLocalEnhancerStore((s) => s.installState?.detectedBackend ?? null)
  const refreshInstallState = useLocalEnhancerStore((s) => s.refreshInstallState)
  // Which models are on this computer, for the model choice's hints, and the model list's dialog.
  const downloadedIds = useLocalEnhancerStore((s) => s.installState?.downloadedModelIds ?? null)
  const [modelsOpen, setModelsOpen] = useState(false)
  // The user's own files MAIN lists, chosen here as much as a catalogue entry.
  const ownModels = useLocalEnhancerOwnModels()
  // Whether MAIN's walk of the user's folders ended: before it, a chosen file is not known to be gone.
  const ownRead = useLocalEnhancerModelsStore((s) => s.view !== null && s.view.own.walkedAt !== null)
  const known = useMemo(() => [...catalog, ...ownModels], [catalog, ownModels])

  const persisted = useMemo(
    () => localEnhancerSettings(providerConfigOf(config, LOCAL_ENHANCER_PROVIDER_ID), localEnhancerCatalogIds(catalog)),
    [config, catalog]
  )

  const [modelId, setModelId] = useState<string>(persisted.modelId)
  // Whether the model was chosen in this dialog since it opened: until then it follows the stored choice.
  const modelChosen = useRef(false)
  const [maxNewTokens, setMaxNewTokens] = useState(persisted.maxNewTokens)
  const [temperature, setTemperature] = useState(persisted.temperature)
  const [topP, setTopP] = useState(persisted.topP)
  const [seed, setSeed] = useState(persisted.seed)
  const [seedText, setSeedText] = useState(String(persisted.seed))
  const [thinking, setThinking] = useState(persisted.thinking)
  const [videoFps, setVideoFps] = useState(persisted.videoFps)
  // The pinned tag only; empty means the build follows the app's tested default.
  const [build, setBuild] = useState(persisted.llamaCppBuildPinned)
  // `auto` follows the computer (stored as null).
  const [backend, setBackend] = useState<BackendChoice>(persisted.llamaCppBackend ?? AUTO_BACKEND)
  const [fetchingLatest, setFetchingLatest] = useState(false)
  const [fetchError, setFetchError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  const spec = findLocalEnhancerModel(known, modelId)
  const thinkingSupported = supportsThinkingControl(spec)
  /**
   * The thinking choice a model opens with. An own file whose list has not arrived yet keeps the stored
   * choice (its switch shows once it is known), so a Save meanwhile never writes it off.
   */
  const openingThinking = (id: string): boolean => {
    const model = findLocalEnhancerModel(known, id)
    if (model === null && isLocalEnhancerOwnFileId(id)) return persisted.thinking
    return turnsThinkingOff(model) ? false : persisted.thinking
  }

  // `initState` reads ConfigProvider once per open, and disables thinking when
  // the model supports neither form of it (`:65-70`).
  useEffect(() => {
    if (!open) return
    modelChosen.current = false
    // The catalogue in use, asked for if it has not arrived yet.
    void ensureCatalog()
    setModelId(persisted.modelId)
    setMaxNewTokens(persisted.maxNewTokens)
    setTemperature(persisted.temperature)
    setTopP(persisted.topP)
    setSeed(persisted.seed)
    setSeedText(String(persisted.seed))
    setVideoFps(persisted.videoFps)
    setBuild(persisted.llamaCppBuildPinned)
    setBackend(persisted.llamaCppBackend ?? AUTO_BACKEND)
    void refreshInstallState().catch(() => undefined)
    setFetchError(null)
    setThinking(openingThinking(persisted.modelId))
    // Snapshot on open only — the form is local until Save.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  // And the own files. Followed while the dialog is open, because a first walk of the user's
  // folders may end after it opened.
  useEffect(() => (open ? followLocalEnhancerOwnModels() : undefined), [open])

  // A stored model the seven do not hold reads as the default until MAIN's catalogue arrives. When it
  // does, the stored choice is read again, unless one was made here meanwhile, so Save never writes the default over
  // a model the catalogue added.
  useEffect(() => {
    if (!open || !catalogLoaded || modelChosen.current || persisted.modelId === modelId) return
    setModelId(persisted.modelId)
    setThinking(openingThinking(persisted.modelId))
    // Only when the catalogue arrives, not on every change of the form's own fields.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [catalogLoaded])

  const fetchLatest = async (): Promise<void> => {
    setFetchingLatest(true)
    setFetchError(null)
    try {
      const tag = await window.api.localEnhancer.latestBuild()
      if (tag.length > 0) setBuild(tag)
    } catch (cause) {
      setFetchError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      setFetchingLatest(false)
    }
  }

  const save = async (): Promise<void> => {
    setSaving(true)
    try {
      // A model not chosen here is the stored one, read against MAIN's catalogue (never the seven alone).
      const listed = modelChosen.current ? catalog : await ensureCatalog()
      const savedModelId = modelChosen.current
        ? modelId
        : localEnhancerSettings(
            providerConfigOf(useConfigStore.getState().config, LOCAL_ENHANCER_PROVIDER_ID),
            localEnhancerCatalogIds(listed)
          ).modelId
      // A model that always thinks has no switch here, so the stored choice is left as it is, for the next model
      // that has one.
      const keepsThinking = alwaysThinks(findLocalEnhancerModel([...listed, ...ownModels], savedModelId))
      await patch({
        localEnhancer: {
          modelId: savedModelId,
          maxNewTokens,
          temperature,
          topP,
          seed,
          ...(keepsThinking ? {} : { thinking }),
          videoFps,
          // Empty (or the app's own default) is stored as null by MAIN: follow the app.
          llamaCppBuild: build.trim(),
          llamaCppBackend: backend === AUTO_BACKEND ? null : backend
        }
      })
      // `runtime.setLlamaCppBuild` (`:104`): MAIN re-reads it from config.json.
      await applySettings()
      onClose()
    } catch (cause) {
      showSnackbar(
        `Could not save the settings of ${LOCAL_ENHANCER_LABEL}: ${cause instanceof Error ? cause.message : String(cause)}`
      )
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      label={`${LOCAL_ENHANCER_LABEL} Settings`}
      maxWidth={520}
      maxHeight={720}
      testId="local-enhancer-config"
    >
      <div className="gd-head">
        <span className="gd-tile" aria-hidden="true">
          <TuneIcon size={20} />
        </span>
        <div className="gd-head-text lx-head-text">
          <DialogTitle>{LOCAL_ENHANCER_LABEL} Settings</DialogTitle>
        </div>
        <IconButton label="Close" onClick={onClose}>
          <CloseIcon size={18} />
        </IconButton>
      </div>

      <DialogBody>
        <div className="lx-form">
          <section className="lx-section" aria-label="Model">
            <div className="lx-model-row">
            <label className="lx-field lx-grow">
              <FieldLabel icon={<SmartToyIcon size={16} />}>GGUF Model</FieldLabel>
              <Select
                data-testid="le-model"
                value={modelId}
                onValueChange={(next) => {
                  const chosen = findLocalEnhancerModel(known, next)
                  if (chosen === null) return
                  modelChosen.current = true
                  setModelId(next)
                  if (turnsThinkingOff(chosen)) setThinking(false)
                }}
                // The model list's groups, and a model not downloaded with its size and a hint.
                options={localEnhancerModelOptions(catalog, downloadedIds, ownModels, modelId, ownRead)}
              />
            </label>
            <OutlinedButton
              aria-haspopup="dialog"
              data-testid="le-open-models"
              onClick={() => setModelsOpen(true)}
            >
              <DownloadIcon size={16} />
              Models…
            </OutlinedButton>
            </div>
            <LocalEnhancerModelsDialog
              open={modelsOpen}
              onClose={() => setModelsOpen(false)}
              chosenId={modelId}
              onUse={(id) => {
                const chosen = findLocalEnhancerModel(known, id)
                modelChosen.current = true
                setModelId(id)
                if (turnsThinkingOff(chosen)) setThinking(false)
              }}
            />
          </section>

          <hr className="gd-divider" />

          <section className="lx-section" aria-label="Sampling">
            <SliderRow
              label="Max new tokens"
              testId="le-max-tokens"
              displayValue={String(maxNewTokens)}
              value={maxNewTokens}
              min={64}
              max={4096}
              step={64}
              onChange={setMaxNewTokens}
            />
            <SliderRow
              label="Temperature"
              testId="le-temperature"
              displayValue={temperature.toFixed(2)}
              value={temperature}
              min={0}
              max={2}
              step={0.01}
              onChange={(next) => setTemperature(Math.round(next * 100) / 100)}
            />
            <SliderRow
              label="Top-p"
              testId="le-top-p"
              displayValue={topP.toFixed(2)}
              value={topP}
              min={0}
              max={1}
              step={0.01}
              onChange={(next) => setTopP(Math.round(next * 100) / 100)}
            />

            <label className="lx-field">
              <FieldLabel icon={<CasinoIcon size={16} />}>Seed (-1 = random)</FieldLabel>
              <TextField
                data-testid="le-seed"
                inputMode="numeric"
                dir="ltr"
                value={seedText}
                onChange={(event) => {
                  // `FilteringTextInputFormatter.allow(RegExp(r'^-?\d*'))` — the
                  // field accepts a partial `-`, and only a full integer commits.
                  const raw = event.target.value
                  const filtered = /^-?\d*$/u.test(raw) ? raw : seedText
                  setSeedText(filtered)
                  const parsed = Number.parseInt(filtered, 10)
                  if (Number.isFinite(parsed)) setSeed(parsed)
                }}
              />
            </label>
          </section>

          <hr className="gd-divider" />

          <section className="lx-section" aria-label="Video analysis FPS">
            <div className="lx-row">
              <SectionLabel>Video analysis FPS</SectionLabel>
              <span className="lx-value" data-testid="le-fps-value">
                {fpsLabel(videoFps)} fps
              </span>
            </div>
            <div className="lx-chips" role="group" aria-label="Video analysis FPS">
              {LOCAL_ENHANCER_FPS_OPTIONS.map((fps) => (
                <FilterChip
                  key={fps}
                  testId={`le-fps-${fps}`}
                  label={fpsLabel(fps)}
                  selected={videoFps === fps}
                  onToggle={() => setVideoFps(fps)}
                />
              ))}
            </div>
            <Hint>
              Frames extracted per second when analyzing a video. Higher values capture more
              motion but use more context tokens.
            </Hint>
          </section>

          <hr className="gd-divider" />

          <section className="lx-section" aria-label="llama.cpp runtime version">
            <SectionLabel>llama.cpp runtime version</SectionLabel>
            <div className="lx-build">
              <label className="lx-field lx-grow">
                <FieldLabel icon={<TagIcon size={16} />}>
                  Build tag (leave empty to follow the app)
                </FieldLabel>
                <TextField
                  data-testid="le-build"
                  dir="ltr"
                  value={build}
                  placeholder={`Follows the app (${DEFAULT_LLAMA_CPP_BUILD})`}
                  onChange={(event) => setBuild(event.target.value)}
                />
              </label>
              {build.trim().length === 0 ? null : (
                <TextButton data-testid="le-build-follow-app" onClick={() => setBuild('')}>
                  Follow the app
                </TextButton>
              )}
              <OutlinedButton
                data-testid="le-fetch-latest"
                disabled={fetchingLatest}
                aria-busy={fetchingLatest}
                onClick={() => void fetchLatest()}
              >
                {fetchingLatest ? <Spinner size={14} /> : <DownloadIcon size={16} />}
                {fetchingLatest ? 'Fetching…' : 'Latest'}
              </OutlinedButton>
            </div>
            {fetchError === null ? null : (
              <p className="lx-error" role="alert" data-testid="le-fetch-error">
                {fetchError}
              </p>
            )}
            <Hint>
              {`Left empty, ${LOCAL_ENHANCER_LABEL} uses the llama.cpp build tested with this version ` +
                'of the app, and moves to a newer one when the app updates. A tag pins that build. ' +
                'Latest fills in the newest llama.cpp release, which the app has not tested. ' +
                'Changing the build downloads the runtime again the next time a model is loaded; ' +
                'the one already installed is kept until the new one is ready.'}
            </Hint>
            <label className="lx-field">
              <FieldLabel icon={<MemoryIcon size={16} />}>Backend</FieldLabel>
              <Select
                data-testid="le-backend"
                value={backend}
                onValueChange={(next) => {
                  const chosen = storedLlamaCppBackend(next)
                  setBackend(chosen ?? AUTO_BACKEND)
                }}
                options={backendOptions(detectedBackend)}
              />
            </label>
            <Hint>
              {`${backendHint(backend, detectedBackend)} Changing the backend downloads its build the next time a ` +
                'model is loaded.'}
            </Hint>
          </section>

          <hr className="gd-divider" />

          <section
            className="lx-toggle-row"
            aria-label="Enable thinking mode"
            data-disabled={thinkingSupported ? undefined : 'true'}
          >
            <div className="lx-toggle-text">
              <SectionLabel>Enable thinking mode</SectionLabel>
              <Hint>
                {thinkingSupported
                  ? 'Supported by the selected model'
                  : alwaysThinks(spec)
                    ? 'The selected model always thinks, and has no switch for it'
                    : 'Not supported by the selected model'}
              </Hint>
            </div>
            {thinkingSupported ? (
              <div className="lx-toggle" data-testid="le-thinking-wrap">
                <Switch label="Enable thinking mode" checked={thinking} onChange={setThinking} />
              </div>
            ) : null}
          </section>

          <hr className="gd-divider" />

          <section className="lx-toggle-row" aria-label="Runtime">
            <div className="lx-toggle-text">
              <SectionLabel>Runtime</SectionLabel>
              <p className="lx-runtime" data-testid="le-runtime-status">
                {status.statusText}
              </p>
            </div>
            <TextButton
              size="sm"
              data-testid="le-unload"
              disabled={status.state !== 'running'}
              onClick={() => void unload()}
            >
              <PsychologyIcon size={16} />
              Unload model
            </TextButton>
          </section>
        </div>
      </DialogBody>

      <DialogActions>
        <TextButton data-testid="le-cancel" onClick={onClose}>
          Cancel
        </TextButton>
        <FilledButton
          data-testid="le-save"
          disabled={saving}
          aria-busy={saving}
          onClick={() => void save()}
        >
          Save
        </FilledButton>
      </DialogActions>
    </Dialog>
  )
}
