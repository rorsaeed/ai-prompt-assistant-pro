import { useEffect, useRef, useState } from 'react'
import { LOCAL_ENHANCER_LABEL, LOCAL_ENHANCER_PROVIDER_ID } from '@shared/config'
import {
  LLAMA_CPP_BACKEND_LABELS,
  findLocalEnhancerModel,
  knownLlamaCppArchives,
  type LlamaCppBackend
} from '@shared/local-enhancer'
import { isLocalEnhancerOwnFileId } from '@shared/local-enhancer-own-files'
import { formatStorageBytes } from '@shared/storage-bytes'
import { selectedModels, useConfigStore } from '../../stores/config'
import { useLocalEnhancerStore } from '../../stores/local-enhancer'
import { useLocalEnhancerModelsStore } from '../../stores/local-enhancer-models'
import { LocalEnhancerStorageControl } from '../local-enhancer/LocalEnhancerStorageControl'
import { LOCAL_ENHANCER_MODELS_TITLE, LocalEnhancerModelsDialog } from '../local-enhancer/LocalEnhancerModelsDialog'
import { Dialog, DialogActions, DialogBody } from '../ui/Dialog'
import { FilledButton, TextButton } from '../ui/controls'
import { DownloadIcon, ErrorIcon, FolderOpenIcon, MemoryIcon, PlayArrowIcon, SaveIcon } from '../icons'
import { DialogHead, DonePane, ErrorPane, InfoRow, LogPane } from './progress-parts'

/**
 * Ports `lib/widgets/wan2gp_backend_install_dialog.dart` and
 * `lib/widgets/wan2gp_download_dialog.dart`.
 *
 * Both are **blocking** dialogs: `barrierDismissible: false` plus a `PopScope`
 * that only pops in the settled phases (the measurements).
 * Escape and a backdrop click do nothing while work is in flight; the only way
 * out of `working` / `loading` is the Cancel button, which aborts the real
 * download through `localEnhancer:cancel`.
 *
 * Both resolve to a boolean — `true` once the runtime or the model is ready,
 * `false` on skip, cancel or error — which is the contract the Chat pre-flight
 * and Bulk Analysis are written against.
 *
 * Neither design prototype draws these. They are built from the kit: the shared
 * dialog head with a glyph tile, the kit progress bar over a token-coloured log pane, a danger
 * pane for a failure and a success panel for the 700 ms dwell (`progress-parts.tsx`, which the
 * CLI engines' install dialog shares); the actions sit in the kit dialog footer.
 */

type InstallPhase = 'intro' | 'working' | 'done' | 'error'
type DownloadPhase = 'confirm' | 'loading' | 'done' | 'error'

/** `Future.delayed(const Duration(milliseconds: 700))` before the auto-pop. */
const DONE_DWELL_MS = 700

// ── Shared chrome ───────────────────────────────────────────

/**
 * The dwell before a settled dialog reports `true`. The pending timer is cleared when the
 * dialog unmounts, so a dialog torn down mid-dwell never calls back into a stale owner.
 */
function useDoneDwell(): (then: () => void) => void {
  const timer = useRef<number | null>(null)
  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current)
    },
    []
  )
  return (then) => {
    if (timer.current !== null) window.clearTimeout(timer.current)
    timer.current = window.setTimeout(() => {
      timer.current = null
      then()
    }, DONE_DWELL_MS)
  }
}

function messageOf(cause: unknown): string {
  return cause instanceof Error ? cause.message : String(cause)
}

/**
 * The folder the files will go to, named before anything is downloaded, with a
 * *Change…* that opens the storage control in place. The Dart dialogs said "your local app data
 * folder" whatever the setting was; this is the root MAIN resolved.
 */
function StorageWhere({ open }: { open: boolean }): React.JSX.Element {
  const storageRoot = useLocalEnhancerStore((s) => s.status.storageRoot)
  const [changing, setChanging] = useState(false)
  useEffect(() => {
    if (open) setChanging(false)
  }, [open])
  if (changing) {
    return (
      <div className="lx-where-change">
        <LocalEnhancerStorageControl />
      </div>
    )
  }
  return (
    <div className="lx-where" data-testid="le-where">
      <span className="lx-field-label">
        <FolderOpenIcon size={16} />
        Stored in
      </span>
      <bdi dir="ltr" className="lx-where-path" data-testid="le-where-path">
        {storageRoot.length > 0 ? storageRoot : 'not resolved yet'}
      </bdi>
      <TextButton size="sm" data-testid="le-where-change" onClick={() => setChanging(true)}>
        Change…
      </TextButton>
    </div>
  )
}

/**
 * What the install fetches, named: the build, its backend and, for a build the app ships as its default,
 * the archives' size as its release lists it. Until MAIN has said, the runtime alone.
 */
function llamaCppInstallSummary(build: string | null, backend: LlamaCppBackend | null): string {
  if (build === null || backend === null) return 'The llama.cpp runtime will be downloaded and extracted to the folder below.'
  const archives = knownLlamaCppArchives(build, backend)
  const sizes = archives?.map((archive) => archive.size)
  const total =
    sizes !== undefined && sizes.length > 0 && sizes.every((size): size is number => size !== null)
      ? sizes.reduce((sum, size) => sum + size, 0)
      : null
  const what = `llama.cpp ${build} for ${LLAMA_CPP_BACKEND_LABELS[backend]}`
  return `${what}${total === null ? '' : ` (${formatStorageBytes(total)})`} will be downloaded and extracted to the folder below.`
}

// ── Install dialog (row 45) ─────────────────────────────────

export function LocalEnhancerInstallDialog({
  open,
  onResult
}: {
  open: boolean
  onResult: (ready: boolean) => void
}): React.JSX.Element {
  const store = useLocalEnhancerStore()
  const [phase, setPhase] = useState<InstallPhase>('intro')
  const [error, setError] = useState<string | null>(null)
  const dwell = useDoneDwell()
  // The build and backend MAIN will install, read when the dialog opens.
  const installState = useLocalEnhancerStore((s) => s.installState)

  // `showDialog` builds a fresh State every time, so each open starts at intro.
  useEffect(() => {
    if (!open) return
    setPhase('intro')
    setError(null)
    store.clearLog()
    void useLocalEnhancerStore.getState().refreshInstallState().catch(() => undefined)
    // Resetting on open only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  const start = async (): Promise<void> => {
    setPhase('working')
    setError(null)
    useLocalEnhancerStore.getState().clearLog()
    try {
      await useLocalEnhancerStore.getState().installRuntime()
      const state = await useLocalEnhancerStore.getState().refreshInstallState()
      if (!state.llamaCppInstalled) {
        // A cancelled install settles on `idle` rather than throwing, so the
        // absence of the binary is what tells the two apart.
        setPhase('intro')
        return
      }
      setPhase('done')
      dwell(() => onResult(true))
    } catch (cause) {
      setError(messageOf(cause))
      setPhase('error')
    }
  }

  const working = phase === 'working'

  return (
    <Dialog
      open={open}
      onClose={() => onResult(false)}
      dismissible={!working}
      label={`${LOCAL_ENHANCER_LABEL} Runtime`}
      maxWidth={520}
      testId="local-enhancer-install"
    >
      <div className="lx-phase" data-phase={phase}>
        {phase === 'intro' ? (
          <>
            <DialogHead
              icon={<DownloadIcon size={20} />}
              title={`${LOCAL_ENHANCER_LABEL} Runtime`}
              subtitle="One-time download required"
              subtitleDir="auto"
            />
            <DialogBody>
              <ul className="lx-infos">
                <InfoRow tone="accent">
                  <span data-testid="install-what">
                    {llamaCppInstallSummary(installState?.llamaBuild ?? null, installState?.llamaBackend ?? null)}
                  </span>
                </InfoRow>
                <InfoRow tone="warning">
                  GGUF model files are downloaded separately when you first run an
                  enhancement. Each model is typically 2–17 GB.
                </InfoRow>
                <InfoRow tone="info">
                  If you use Ollama, LM Studio, or Google Gemini, you can skip this — those
                  providers work without the runtime of {LOCAL_ENHANCER_LABEL}.
                </InfoRow>
              </ul>
              <StorageWhere open={open} />
            </DialogBody>
            <DialogActions>
              <TextButton data-testid="install-skip" onClick={() => onResult(false)}>
                Skip
              </TextButton>
              <FilledButton data-testid="install-start" onClick={() => void start()}>
                <DownloadIcon size={16} />
                Download Runtime
              </FilledButton>
            </DialogActions>
          </>
        ) : null}

        {working ? (
          <>
            <DialogHead
              icon={<MemoryIcon size={20} />}
              title="Installing Runtime"
              subtitle={
                installState === null
                  ? 'Downloading and extracting llama.cpp…'
                  : `Downloading and extracting llama.cpp ${installState.llamaBuild} (${LLAMA_CPP_BACKEND_LABELS[installState.llamaBackend]})…`
              }
              subtitleDir="auto"
            />
            <DialogBody>
              <LogPane
                lines={store.log}
                progress={store.status.progress}
                height={200}
                testId="install-log"
              />
            </DialogBody>
            <DialogActions>
              <TextButton
                data-testid="install-cancel"
                onClick={() => void useLocalEnhancerStore.getState().cancel()}
              >
                Cancel download
              </TextButton>
            </DialogActions>
          </>
        ) : null}

        {phase === 'done' ? (
          <DonePane title="Runtime Ready" body="llama.cpp runtime is installed successfully." />
        ) : null}

        {phase === 'error' ? (
          <>
            <DialogHead icon={<ErrorIcon size={20} />} tone="danger" title="Installation Failed" />
            <DialogBody>
              <ErrorPane message={error ?? 'An unexpected error occurred.'} />
            </DialogBody>
            <DialogActions>
              <TextButton data-testid="install-retry" onClick={() => setPhase('intro')}>
                Try again
              </TextButton>
              <TextButton data-testid="install-close" onClick={() => onResult(false)}>
                Close
              </TextButton>
            </DialogActions>
          </>
        ) : null}
      </div>
    </Dialog>
  )
}

// ── Download dialog (row 46) ────────────────────────────────

export function LocalEnhancerDownloadDialog({
  open,
  modelId,
  skipConfirm = false,
  onResult
}: {
  open: boolean
  /** A model of the catalogue in use. */
  modelId: string
  /** True when the weights are already on disk, so only the server must start. */
  skipConfirm?: boolean
  onResult: (ready: boolean) => void
}): React.JSX.Element {
  const store = useLocalEnhancerStore()
  const [phase, setPhase] = useState<DownloadPhase>('confirm')
  const [error, setError] = useState<string | null>(null)
  const dwell = useDoneDwell()
  // A file of the user's that could not start offers the model list, where its folders are.
  const [modelsOpen, setModelsOpen] = useState(false)
  // Another part of the app may have its own model (Bulk Analysis's override, the settings dialog's form).
  // The list opened from its failure is for the user's folders, and chooses nothing: Chat's model is not the one failing.
  const [appChoice, setAppChoice] = useState(true)
  const openModels = (): void => {
    setAppChoice(selectedModels(useConfigStore.getState().config, LOCAL_ENHANCER_PROVIDER_ID)[0] === modelId)
    setModelsOpen(true)
  }
  // The catalogue in use names it, a model it added as much as one of the seven. An own
  // file by the name the model list showed it with, never by its opaque id.
  const ownName = useLocalEnhancerModelsStore((s) => s.view?.own.files.find((file) => file.id === modelId)?.name ?? null)
  const label =
    findLocalEnhancerModel(store.catalog, modelId)?.label ??
    ownName ??
    (isLocalEnhancerOwnFileId(modelId) ? 'This model file' : modelId)

  // The model's own size, whole: what an interrupted download left here is not taken off.
  const listed = findLocalEnhancerModel(store.catalog, modelId)
  const size = listed === null ? null : formatStorageBytes(listed.totalBytes)

  const start = async (): Promise<void> => {
    setPhase('loading')
    setError(null)
    useLocalEnhancerStore.getState().clearLog()
    try {
      const status = await useLocalEnhancerStore.getState().load(modelId)
      if (status.state === 'error') {
        setError(status.statusText)
        setPhase('error')
        return
      }
      if (status.state !== 'running' || status.loadedModelId !== modelId) {
        // Cancelled: the runtime settled back to idle without an error.
        setPhase(skipConfirm ? 'error' : 'confirm')
        // A cancel before the switch leaves another model running, whose line says nothing of this one.
        if (skipConfirm) setError(status.state === 'running' ? 'Cancelled.' : status.statusText)
        return
      }
      setPhase('done')
      dwell(() => onResult(true))
    } catch (cause) {
      setError(messageOf(cause))
      setPhase('error')
    }
  }

  // `initState`: `skipConfirm` starts the load on the first frame.
  useEffect(() => {
    if (!open) return
    setError(null)
    store.clearLog()
    if (skipConfirm) {
      setPhase('loading')
      void start()
    } else {
      setPhase('confirm')
    }
    // Re-runs per open, and per model within one open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, modelId, skipConfirm])

  const loading = phase === 'loading'

  return (
    <Dialog
      open={open}
      onClose={() => onResult(false)}
      dismissible={!loading}
      label="Load Model"
      maxWidth={520}
      testId="local-enhancer-download"
    >
      <div className="lx-phase" data-phase={phase}>
        {phase === 'confirm' ? (
          <>
            <DialogHead icon={<DownloadIcon size={20} />} title="Load Model" subtitle={label} subtitleDir="auto" />
            <DialogBody>
              <p className="lx-lead">
                Any missing model files will be downloaded from Hugging Face and the
                llama-server will be started.
              </p>
              <ul className="lx-infos">
                <InfoRow tone="warning">
                  <span data-testid="download-size">
                    {size === null
                      ? 'Models are stored in the folder below. Download size depends on the model (2 – 17 GB).'
                      : `It downloads ${size}, once, into the folder below.`}
                  </span>
                </InfoRow>
              </ul>
              <StorageWhere open={open} />
            </DialogBody>
            <DialogActions>
              <TextButton data-testid="download-cancel" onClick={() => onResult(false)}>
                Cancel
              </TextButton>
              <FilledButton data-testid="download-start" onClick={() => void start()}>
                <PlayArrowIcon size={16} />
                Load
              </FilledButton>
            </DialogActions>
          </>
        ) : null}

        {loading ? (
          <>
            <DialogHead
              icon={<SaveIcon size={20} />}
              title="Loading Model"
              subtitle="Downloading files and starting server…"
              subtitleDir="auto"
            />
            <DialogBody>
              <LogPane
                lines={store.log}
                progress={store.status.progress}
                height={240}
                testId="download-log"
              />
            </DialogBody>
            <DialogActions>
              <TextButton
                data-testid="download-abort"
                onClick={() => void useLocalEnhancerStore.getState().cancel()}
              >
                Cancel download
              </TextButton>
            </DialogActions>
          </>
        ) : null}

        {phase === 'done' ? (
          <DonePane title="Model Ready" body="The model is loaded and the server is running." />
        ) : null}

        {phase === 'error' ? (
          <>
            <DialogHead icon={<ErrorIcon size={20} />} tone="danger" title="Failed to Load Model" />
            <DialogBody>
              <ErrorPane message={error ?? 'An unexpected error occurred.'} />
            </DialogBody>
            <DialogActions>
              {isLocalEnhancerOwnFileId(modelId) ? (
                <TextButton aria-haspopup="dialog" data-testid="download-open-models" onClick={openModels}>
                  {LOCAL_ENHANCER_MODELS_TITLE}
                </TextButton>
              ) : null}
              <TextButton data-testid="download-retry" onClick={() => void start()}>
                Try again
              </TextButton>
              <TextButton data-testid="download-close" onClick={() => onResult(false)}>
                Close
              </TextButton>
            </DialogActions>
          </>
        ) : null}
        {isLocalEnhancerOwnFileId(modelId) ? (
          <LocalEnhancerModelsDialog
            open={modelsOpen}
            onClose={() => setModelsOpen(false)}
            startOn="computer"
            {...(appChoice ? {} : { chosenId: modelId, onChoose: null })}
          />
        ) : null}
      </div>
    </Dialog>
  )
}
