import { useId, useMemo } from 'react'
import type { LocalEnhancerOwnFolderStateView, LocalEnhancerOwnFilesState } from '@shared/ipc'
import { useLocalEnhancerModelsStore } from '../../stores/local-enhancer-models'
import { AddIcon, CloseIcon, FolderOpenIcon, RefreshIcon } from '../icons'
import { Button, Switch } from '../ui/controls'
import { Spinner } from '../ui/feedback'
import {
  LOCAL_ENHANCER_OWN_FOLDER_LABELS,
  LOCAL_ENHANCER_OWN_GROUP_LABEL,
  localEnhancerOwnEmptyLine,
  localEnhancerOwnFolderLine,
  localEnhancerOwnFolderTruncated,
  localEnhancerOwnReadLine
} from './local-enhancer-own-file-list'
import { OwnFileCard } from './OwnFileCard'
import type { ModelListChoice } from './use-this-model'

/**
 * *Your files* on the model window's *On this computer*: the user's own GGUF files, found in the app's
 * own folder for them, the folders the user added and LM Studio's model folder, each its card (`OwnFileCard`). Below
 * the files, the folders: *Add folder* (MAIN's own dialog), *Remove* (from the list only), *Open*, *Refresh*, and LM
 * Studio's switch.
 *
 * The renderer holds an opaque id per file and per folder; MAIN maps them to paths. A folder's path reads from the left.
 */
export function LocalEnhancerOwnFiles({
  own: every,
  chosen,
  onUse,
  onChoose
}: {
  own: LocalEnhancerOwnFilesState
  chosen: ReadonlySet<string>
} & ModelListChoice): React.JSX.Element {
  // A model from Hugging Face runs as these do and MAIN lists it with them; here it is among the app's downloads.
  const own = useMemo(() => ({ ...every, files: every.files.filter((file) => file.folderKind !== 'downloaded') }), [every])
  const headingId = useId()
  const foldersId = useId()
  const busy = useLocalEnhancerModelsStore((s) => s.ownBusy)
  const error = useLocalEnhancerModelsStore((s) => s.ownError)
  const line = useLocalEnhancerModelsStore((s) => s.ownLine)
  const store = useLocalEnhancerModelsStore.getState
  const firstWalk = own.walkedAt === null

  let files: React.ReactNode
  if (firstWalk) {
    files = (
      <p className="lem-loading" role="status" data-testid="local-enhancer-own-loading">
        <Spinner size={16} />
        Looking for GGUF files in your folders…
      </p>
    )
  } else if (own.files.length === 0) {
    files = (
      <p className="lem-note lem-callout" data-testid="local-enhancer-own-empty">
        {localEnhancerOwnEmptyLine(own)}
      </p>
    )
  } else {
    files = (
      <ul className="lem-list">
        {own.files.map((file) => (
          <OwnFileCard key={file.id} file={file} chosen={chosen.has(file.id)} onUse={onUse} onChoose={onChoose} />
        ))}
      </ul>
    )
  }

  return (
    <section className="lem-group" aria-labelledby={headingId} data-testid="local-enhancer-models-group-own">
      <h3 className="lem-group-title" id={headingId}>
        {LOCAL_ENHANCER_OWN_GROUP_LABEL}
        {firstWalk ? null : <span className="lem-group-count">{own.files.length}</span>}
      </h3>
      <p className="lem-hint" data-testid="local-enhancer-own-read">
        {localEnhancerOwnReadLine(own)}
      </p>
      {files}

      <div className="lem-own-folders" role="group" aria-labelledby={foldersId} data-testid="local-enhancer-own-folders">
        <div className="lem-own-folders-head">
          <h4 className="lem-own-folders-title" id={foldersId}>
            Folders read for your files
          </h4>
          <div className="lem-actions">
            <Button
              variant="tonal"
              size="sm"
              // Busy, not `disabled`, here and below: that would drop the focus of the one who pressed it.
              aria-busy={busy}
              data-testid="local-enhancer-own-add"
              onClick={() => {
                if (!busy) void store().addFolder()
              }}
            >
              <AddIcon size={14} />
              Add folder
            </Button>
            <Button
              variant="outlined"
              size="sm"
              aria-busy={busy || own.walking}
              aria-label="Refresh the folders read for your files"
              data-testid="local-enhancer-own-refresh"
              onClick={() => {
                if (!busy && !own.walking) void store().refreshOwn()
              }}
            >
              {own.walking ? <Spinner size={14} /> : <RefreshIcon size={14} />}
              Refresh
            </Button>
          </div>
        </div>
        {error !== null ? (
          <p className="lem-error" role="alert" data-testid="local-enhancer-own-error">
            {error}
          </p>
        ) : null}
        <p className="sr-only" role="status" aria-live="polite" data-testid="local-enhancer-own-line">
          {line ?? ''}
        </p>
        <ul className="lem-own-folder-list">
          {own.folders.map((folder) => (
            <OwnFolderRow key={folder.id} folder={folder} lmStudio={own.lmStudio} busy={busy} />
          ))}
        </ul>
      </div>
    </section>
  )
}

function OwnFolderRow({
  folder,
  lmStudio,
  busy
}: {
  folder: LocalEnhancerOwnFolderStateView
  lmStudio: boolean
  busy: boolean
}): React.JSX.Element {
  const labelId = useId()
  const lineId = useId()
  const store = useLocalEnhancerModelsStore.getState
  const label = LOCAL_ENHANCER_OWN_FOLDER_LABELS[folder.kind]
  const truncated = localEnhancerOwnFolderTruncated(folder)
  const canOpen = folder.kind === 'app' || folder.state === 'ready'
  const problemTone = folder.state === 'gone' || folder.state === 'unreadable'

  return (
    <li
      className="lem-own-folder"
      data-testid={`local-enhancer-own-folder-${folder.kind}`}
      data-folder-id={folder.id}
      data-state={folder.state}
      aria-labelledby={labelId}
      aria-describedby={lineId}
    >
      <div className="lem-own-folder-text">
        <span className="lem-own-folder-label" id={labelId}>
          {label}
        </span>
        {folder.where !== null ? (
          <bdi dir="ltr" className="lem-own-folder-where">
            {folder.where}
          </bdi>
        ) : null}
        <span className={problemTone ? 'lem-error' : 'lem-note'} id={lineId} data-testid={`local-enhancer-own-folder-line-${folder.id}`}>
          {localEnhancerOwnFolderLine(folder)}
        </span>
        {truncated !== null ? <span className="lem-hint">{truncated}</span> : null}
        {folder.problems.length > 0 ? (
          <ul className="lem-own-problems" aria-label={`Files in ${label} that are not offered`}>
            {folder.problems.map((problem) => (
              <li key={problem.fileName}>
                <bdi className="lem-own-problem-file">{problem.fileName}</bdi> {problem.line}
              </li>
            ))}
            {folder.moreProblems > 0 ? (
              <li>{folder.moreProblems === 1 ? 'And 1 more file.' : `And ${folder.moreProblems} more files.`}</li>
            ) : null}
          </ul>
        ) : null}
      </div>
      <div className="lem-actions">
        {folder.kind === 'lmstudio' ? (
          <Switch
            checked={lmStudio}
            busy={busy}
            label="Read LM Studio’s models"
            describedBy={lineId}
            testId="local-enhancer-own-lmstudio"
            onChange={(next) => {
              if (!busy) void store().setLmStudio(next)
            }}
          />
        ) : null}
        {canOpen ? (
          <Button
            variant="text"
            size="sm"
            aria-label={`Open ${label}`}
            data-testid={`local-enhancer-own-open-${folder.id}`}
            onClick={() => void store().openFolder(folder.id)}
          >
            <FolderOpenIcon size={14} />
            Open
          </Button>
        ) : null}
        {folder.kind === 'added' ? (
          <Button
            variant="text"
            size="sm"
            aria-busy={busy}
            aria-label={folder.where === null ? `Remove ${label} from the list` : `Remove ${folder.where} from the list`}
            data-testid={`local-enhancer-own-remove-${folder.id}`}
            onClick={() => {
              if (!busy) void store().removeFolder(folder.id)
            }}
          >
            <CloseIcon size={14} />
            Remove
          </Button>
        ) : null}
      </div>
    </li>
  )
}
