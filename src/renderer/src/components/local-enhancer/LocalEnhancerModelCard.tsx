import { useEffect, useId, useRef, useState } from 'react'
import type { LocalEnhancerModelEntryState, LocalEnhancerModelList } from '@shared/ipc'
import type { LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'
import { useLocalEnhancerModelsStore } from '../../stores/local-enhancer-models'
import { CheckCircleIcon, DeleteIcon, DownloadIcon } from '../icons'
import { Button } from '../ui/controls'
import { Badge, ProgressBar } from '../ui/feedback'
import { showSnackbar } from '../ui/Snackbar'
import {
  localEnhancerCapabilityLabels,
  localEnhancerDeleteLine,
  localEnhancerDownloadSize,
  localEnhancerEntryStatus,
  localEnhancerMemoryLine
} from './local-enhancer-model-list'
import { chooseThisModel, type ModelListChoice } from './use-this-model'

/**
 * One model of the catalogue, as the model window shows it: what it is, its download size, its approximate
 * memory, what it can do and where it stands on this computer, and Download, Cancel, Delete and *Use this model*. MAIN
 * owns the queue, checks every file and refuses a Delete while the model is in use. Name and description are plain text.
 *
 * `data-main` marks its first step, for the window's Enter: `use` is pressed, `download` only takes the focus.
 */
export function LocalEnhancerModelCard({
  model,
  entry,
  view,
  chosen,
  onUse,
  onChoose
}: {
  model: LocalEnhancerCatalogModel
  entry: LocalEnhancerModelEntryState
  view: LocalEnhancerModelList
  chosen: boolean
} & ModelListChoice): React.JSX.Element {
  const id = model.id
  const status = localEnhancerEntryStatus(model, entry, view)
  const pending = useLocalEnhancerModelsStore((s) => s.pending.includes(id))
  const error = useLocalEnhancerModelsStore((s) => s.actionErrors[id] ?? null)
  const [confirming, setConfirming] = useState(false)
  const [using, setUsing] = useState(false)
  const focusAfter = useRef<'keep' | 'delete' | null>(null)
  const row = useRef<HTMLLIElement>(null)
  const nameId = useId()
  const lineId = useId()

  useEffect(() => {
    const target = focusAfter.current
    if (target === null) return
    focusAfter.current = null
    row.current?.querySelector<HTMLElement>(`[data-focus="${target}"]`)?.focus()
  }, [confirming])

  const store = useLocalEnhancerModelsStore.getState
  const downloading = entry.state === 'downloading'
  const waiting = entry.state === 'waiting'
  const busy = downloading || waiting || view.deleting === id
  const canDownload =
    !busy && model.downloadable && entry.state !== 'downloaded' && entry.needsBuild === null && (entry.fits || entry.state === 'partial')
  const downloadLabel = entry.failure !== null ? 'Try again' : entry.state === 'partial' || entry.bytesOnDisk > 0 ? 'Resume' : 'Download'
  const canDelete = !busy && entry.bytesOnDisk > 0
  const deleteBlocked = canDelete && entry.inUse ? `${model.label} is in use. Unload it before deleting it.` : null
  const canUse = onChoose !== null && entry.state === 'downloaded' && !chosen && entry.needsBuild === null

  const use = async (): Promise<void> => {
    setUsing(true)
    try {
      await chooseThisModel(id, model.label, { onUse, onChoose })
    } finally {
      setUsing(false)
    }
  }

  const capabilities = localEnhancerCapabilityLabels(model)
  const progress = model.totalBytes > 0 ? Math.min(1, entry.receivedBytes / model.totalBytes) : 0

  return (
    <li
      ref={row}
      className="lem-row"
      data-testid={`local-enhancer-model-${id}`}
      data-state={entry.state}
      data-chosen={chosen ? 'true' : 'false'}
      aria-labelledby={nameId}
      aria-describedby={lineId}
    >
      <div className="lem-row-head">
        <span className="lem-name" id={nameId}>
          {model.label}
        </span>
        {chosen ? (
          <Badge tone="success" testId={`local-enhancer-model-chosen-${id}`}>
            Chosen
          </Badge>
        ) : null}
        <Badge tone={status.tone} testId={`local-enhancer-model-state-${id}`}>
          {status.label}
        </Badge>
      </div>
      <p className="lem-description">{model.description}</p>
      <ul className="lem-facts" aria-label={`About ${model.label}`}>
        <li>{localEnhancerDownloadSize(model)} download</li>
        <li>{localEnhancerMemoryLine(model)}</li>
        <li>{model.contextLength.toLocaleString('en-US')}-token context</li>
        {capabilities.map((label) => (
          <li key={label} className="lem-capability">
            {label}
          </li>
        ))}
        {capabilities.length === 0 ? <li className="lem-capability">Text only</li> : null}
      </ul>
      {downloading ? (
        <ProgressBar
          value={entry.checking ? 1 : progress}
          label={`${model.label} download`}
          testId={`local-enhancer-model-progress-${id}`}
        />
      ) : null}
      <p
        id={lineId}
        className={entry.failure !== null && !busy ? 'lem-error' : 'lem-note'}
        data-testid={`local-enhancer-model-line-${id}`}
      >
        {status.line ?? ''}
      </p>
      {error !== null ? (
        <p className="lem-error" role="alert" data-testid={`local-enhancer-model-error-${id}`}>
          {error}
        </p>
      ) : null}
      {confirming ? (
        <div className="lem-confirm" role="group" aria-label={`Delete ${model.label}`} data-testid={`local-enhancer-model-confirm-${id}`}>
          <p className="lem-note">{localEnhancerDeleteLine(model, entry)}</p>
          <div className="lem-actions">
            <Button
              variant="danger"
              size="sm"
              data-focus="delete"
              data-testid={`local-enhancer-model-delete-confirm-${id}`}
              onClick={() => {
                setConfirming(false)
                void store()
                  .remove(id)
                  .then((removed) => {
                    if (removed) showSnackbar(`${model.label} was deleted from this computer.`)
                  })
              }}
            >
              Delete
            </Button>
            <Button
              variant="text"
              size="sm"
              data-focus="keep"
              data-testid={`local-enhancer-model-delete-keep-${id}`}
              onClick={() => {
                focusAfter.current = 'delete'
                setConfirming(false)
              }}
            >
              Keep
            </Button>
          </div>
        </div>
      ) : (
        <div className="lem-actions">
          {canUse ? (
            <Button
              variant="primary"
              size="sm"
              // Busy, not `disabled`, here and below: that would drop the focus of the one who pressed it.
              aria-busy={using}
              data-main="use"
              data-testid={`local-enhancer-model-use-${id}`}
              aria-label={`Use ${model.label}`}
              onClick={() => {
                if (!using) void use()
              }}
            >
              <CheckCircleIcon size={14} />
              Use this model
            </Button>
          ) : null}
          {canDownload ? (
            <Button
              variant={entry.failure !== null ? 'outlined' : 'tonal'}
              size="sm"
              aria-busy={pending}
              data-main="download"
              data-testid={`local-enhancer-model-download-${id}`}
              aria-label={`${downloadLabel} ${model.label}`}
              onClick={() => {
                if (!pending) void store().download(id)
              }}
            >
              <DownloadIcon size={14} />
              {downloadLabel}
            </Button>
          ) : null}
          {downloading || waiting ? (
            <Button
              variant="outlined"
              size="sm"
              aria-busy={pending}
              data-testid={`local-enhancer-model-cancel-${id}`}
              aria-label={`Cancel the download of ${model.label}`}
              onClick={() => {
                if (!pending) void store().cancel(id)
              }}
            >
              Cancel
            </Button>
          ) : null}
          {canDelete ? (
            <Button
              variant="text"
              size="sm"
              data-focus="delete"
              disabled={deleteBlocked !== null}
              aria-busy={pending}
              data-testid={`local-enhancer-model-delete-${id}`}
              aria-label={`Delete ${model.label}`}
              title={deleteBlocked ?? undefined}
              onClick={() => {
                if (pending) return
                focusAfter.current = 'keep'
                setConfirming(true)
              }}
            >
              <DeleteIcon size={14} />
              Delete
            </Button>
          ) : null}
        </div>
      )}
      {/* The end of a download is said by the window, whichever model it shows. */}
      <span className="sr-only" aria-live="polite">
        {downloading || (entry.state === 'downloaded' && !entry.inUse) || entry.failure !== null ? '' : status.label}
      </span>
    </li>
  )
}
