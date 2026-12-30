import { useEffect, useState } from 'react'
import type { BulkAnalysisResultEntry } from '../../stores/bulk-analysis'
import { showSnackbar } from '../ui/Snackbar'
import { Badge, IconButton } from '../ui/controls'
import { BrokenImageIcon, ContentCopyIcon, ErrorIcon } from '../icons'

/**
 * A result: the image, an index badge, the filename,
 * Copy, and the prompt — or, for a failed image, the error in its place — as a horizontal
 * card in a grid, with a Done / Failed chip at the end of the file line.
 *
 * Reads its own thumbnail rather than sharing `useImageDataUrl`: that hook
 * calls `files.readImageAsDataUrl`, which only serves the four Chat/Image
 * Studio upload extensions, while Bulk Analysis's images can be any of eight
 * (`bulkAnalysis.readThumbnail`).
 */
export function BulkAnalysisResultCard({
  index,
  entry
}: {
  index: number
  entry: BulkAnalysisResultEntry
}): React.JSX.Element {
  const [dataUrl, setDataUrl] = useState<string | null>(null)
  const [thumbnailFailed, setThumbnailFailed] = useState(false)
  const fileName = entry.imagePath.split(/[/\\]/).pop() ?? entry.imagePath
  const failed = entry.error !== null

  useEffect(() => {
    let cancelled = false
    setDataUrl(null)
    setThumbnailFailed(false)
    void window.api.bulkAnalysis
      .readThumbnail(entry.imagePath)
      .then((url) => {
        if (cancelled) return
        if (url === null) setThumbnailFailed(true)
        else setDataUrl(url)
      })
      .catch(() => {
        if (!cancelled) setThumbnailFailed(true)
      })
    return () => {
      cancelled = true
    }
  }, [entry.imagePath])

  return (
    <div
      role="listitem"
      className="bulk-card"
      data-testid="bulk-analysis-result-card"
      data-state={failed ? 'error' : 'success'}
    >
      <div className="bulk-card-thumb">
        {dataUrl !== null ? (
          <img src={dataUrl} alt={fileName} />
        ) : thumbnailFailed ? (
          <BrokenImageIcon size={24} aria-hidden="true" />
        ) : null}
      </div>

      <div className="bulk-card-file">
        <Badge className="bulk-card-index">{index}</Badge>
        <span className="bulk-card-name" dir="auto" title={entry.imagePath}>
          {fileName}
        </span>
        <Badge className="bulk-card-status" tone={failed ? 'danger' : 'success'}>
          {failed ? 'Failed' : 'Done'}
        </Badge>
      </div>

      <div className="bulk-card-text">
        {entry.error !== null ? (
          <div className="bulk-card-error" data-testid="bulk-analysis-error">
            <ErrorIcon size={14} aria-hidden="true" />
            <span className="select-text" dir="auto">
              {entry.error}
            </span>
          </div>
        ) : (
          <p className="select-text whitespace-pre-wrap" dir="auto">
            {entry.prompt}
          </p>
        )}
      </div>

      <div className="bulk-card-actions">
        {entry.prompt !== null ? (
          <IconButton
            size="sm"
            label="Copy prompt"
            data-testid="bulk-analysis-copy"
            onClick={() => {
              void navigator.clipboard.writeText(entry.prompt ?? '')
              showSnackbar('Copied!', 1000)
            }}
          >
            <ContentCopyIcon size={14} />
          </IconButton>
        ) : null}
      </div>
    </div>
  )
}
