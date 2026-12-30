import { useEffect, useId, useRef, useState } from 'react'
import type { LocalEnhancerHubDownload, LocalEnhancerModelList, LocalEnhancerOwnFileState } from '@shared/ipc'
import { formatStorageBytes } from '@shared/storage-bytes'
import { useLocalEnhancerModelsStore } from '../../stores/local-enhancer-models'
import { CheckCircleIcon, DeleteIcon, DownloadIcon } from '../icons'
import { Button } from '../ui/controls'
import { Badge, ProgressBar } from '../ui/feedback'
import { showSnackbar } from '../ui/Snackbar'
import {
  LOCAL_ENHANCER_HUB_CHECKED_BADGE,
  hubDownloadAsModel,
  hubDownloadStatus
} from './local-enhancer-hub-list'
import { localEnhancerDeleteLine } from './local-enhancer-model-list'
import { localEnhancerOwnCapabilityLabels, localEnhancerOwnFileLine } from './local-enhancer-own-file-list'
import { chooseThisModel, type ModelListChoice } from './use-this-model'

/**
 * One model the user chose on Hugging Face, as the model window shows it: where it stands (the states a
 * catalogue model has), what its header says it can do once it is here, and Resume, Cancel, Delete and *Use this model*.
 * The app downloaded these files by a record of its own, so unlike the user's own it may delete them.
 */
export function HubDownloadCard({
  download,
  file,
  view,
  chosen,
  onUse,
  onChoose
}: {
  download: LocalEnhancerHubDownload
  /** The file as its header reads, once it is complete. */
  file: LocalEnhancerOwnFileState | null
  view: LocalEnhancerModelList
  chosen: boolean
} & ModelListChoice): React.JSX.Element {
  const { id, name } = download
  const status = hubDownloadStatus(download, view)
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
  const moving = download.state === 'downloading' || download.state === 'waiting'
  const busy = moving || view.deleting === id
  const canDownload = !busy && download.state !== 'downloaded' && (download.fits || download.state === 'partial')
  const downloadLabel = download.failure !== null ? 'Try again' : download.bytesOnDisk > 0 ? 'Resume' : 'Download'
  const canUse = onChoose !== null && file !== null && !busy && !chosen
  const statusLine = status.line ?? (file === null ? null : localEnhancerOwnFileLine(file))
  const capabilities = file === null ? [] : localEnhancerOwnCapabilityLabels(file)

  const use = async (): Promise<void> => {
    setUsing(true)
    try {
      await chooseThisModel(id, name, { onUse, onChoose })
    } finally {
      setUsing(false)
    }
  }

  return (
    <li
      ref={row}
      className="lem-row"
      data-testid={`local-enhancer-hub-model-${id}`}
      data-state={download.state}
      data-chosen={chosen ? 'true' : 'false'}
      aria-labelledby={nameId}
      aria-describedby={lineId}
    >
      <div className="lem-row-head">
        <bdi className="lem-name" id={nameId}>
          {name}
        </bdi>
        {chosen ? <Badge tone="success">Chosen</Badge> : null}
        <Badge tone={status.tone} testId={`local-enhancer-hub-state-${id}`}>
          {status.label}
        </Badge>
        {file !== null ? <Badge tone="neutral">{LOCAL_ENHANCER_HUB_CHECKED_BADGE}</Badge> : null}
      </div>
      <p className="lem-description lem-own-file-name">
        From <bdi>{download.repository}</bdi> · {download.licence === null ? 'licence not stated' : <>licence <bdi>{download.licence}</bdi></>}
      </p>
      <ul className="lem-facts" aria-label={`About ${name}`}>
        <li>
          {formatStorageBytes(download.totalBytes)}
          {download.parts > 1 ? ` in ${download.parts} parts` : ''}
        </li>
        {file !== null ? <li>{(file.confirmed?.contextLength ?? file.contextLength).toLocaleString('en-US')}-token context</li> : null}
        {capabilities.map((label) => (
          <li key={label} className="lem-capability">
            {label}
          </li>
        ))}
        {file === null && download.projector ? <li>Comes with what it needs to read pictures</li> : null}
        {file !== null && capabilities.length === 0 ? <li className="lem-capability">Text only</li> : null}
      </ul>
      {download.state === 'downloading' ? (
        <ProgressBar
          value={download.checking ? 1 : Math.min(1, download.receivedBytes / download.totalBytes)}
          label={`${name} download`}
          testId={`local-enhancer-hub-progress-${id}`}
        />
      ) : null}
      <p id={lineId} className={status.tone === 'danger' ? 'lem-error' : 'lem-note'} data-testid={`local-enhancer-hub-line-${id}`}>
        {statusLine ?? ''}
      </p>
      {error !== null ? (
        <p className="lem-error" role="alert">
          {error}
        </p>
      ) : null}
      {confirming ? (
        <div className="lem-confirm" role="group" aria-label={`Delete ${name}`}>
          <p className="lem-note">{localEnhancerDeleteLine(hubDownloadAsModel(download), download)}</p>
          <div className="lem-actions">
            <Button
              variant="danger"
              size="sm"
              data-focus="delete"
              data-testid={`local-enhancer-hub-delete-confirm-${id}`}
              onClick={() => {
                setConfirming(false)
                void store()
                  .hubRemove(id)
                  .then((removed) => {
                    if (removed) showSnackbar(`${name} was deleted from this computer.`)
                  })
              }}
            >
              Delete
            </Button>
            <Button
              variant="text"
              size="sm"
              data-focus="keep"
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
              data-testid={`local-enhancer-hub-use-${id}`}
              aria-label={`Use ${name}`}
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
              variant={download.failure !== null ? 'outlined' : 'tonal'}
              size="sm"
              aria-busy={pending}
              data-main="download"
              data-testid={`local-enhancer-hub-resume-${id}`}
              aria-label={`${downloadLabel} ${name}`}
              onClick={() => {
                if (!pending) void store().hubResume(id)
              }}
            >
              <DownloadIcon size={14} />
              {downloadLabel}
            </Button>
          ) : null}
          {moving ? (
            <Button
              variant="outlined"
              size="sm"
              aria-busy={pending}
              data-testid={`local-enhancer-hub-cancel-${id}`}
              aria-label={`Cancel the download of ${name}`}
              onClick={() => {
                if (!pending) void store().hubCancel(id)
              }}
            >
              Cancel
            </Button>
          ) : null}
          {!busy ? (
            <Button
              variant="text"
              size="sm"
              data-focus="delete"
              disabled={download.inUse}
              aria-busy={pending}
              data-testid={`local-enhancer-hub-delete-${id}`}
              aria-label={`Delete ${name}`}
              title={download.inUse ? `${name} is in use. Unload it before deleting it.` : undefined}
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
        {download.state === 'downloading' || (download.state === 'downloaded' && !download.inUse && download.problem === null) || download.failure !== null
          ? ''
          : status.label}
      </span>
    </li>
  )
}
