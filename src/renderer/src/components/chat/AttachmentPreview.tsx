import { useEffect, useState, type ReactNode } from 'react'
import type { Attachment } from '@shared/models'
import { CloseIcon, ImageIcon, PlayArrowIcon, VideoLibraryIcon } from '../icons'

/**
 * Port of `_buildAttachmentThumbnail` and the
 * inline image/video tiles in the message bubble.
 *
 * The Flutter version extracts a video poster frame with `media_kit`. Chromium
 * renders the first frame of a `<video>` element itself, so the poster comes
 * from the same element rather than a separate screenshot pass.
 *
 * `variant="tile"` is the composer tray's square thumbnail: `COMPOSER_FRAME.thumbPx` square in every design, a tag over the picture, and a remove control
 * at the top end (Signal shows it on hover and focus). `message` is a file sent with a message:
 * a 104 x 78 tile in every design (`chat/thread.css`) that opens
 * the viewer, with a play mark on a video. `inline` is a preview at the
 * width the caller asks for.
 */
export function AttachmentPreview({
  attachment,
  isVideo,
  onRemove,
  removeDisabled = false,
  onOpen,
  size,
  variant = 'inline',
  tag
}: {
  attachment: Attachment
  isVideo: boolean
  onRemove?: () => void
  /** The tray holds a run's files while it is in flight: they cannot be removed under it. */
  removeDisabled?: boolean
  onOpen?: () => void
  size?: number
  variant?: 'inline' | 'tile' | 'message'
  tag?: ReactNode
}): React.JSX.Element {
  const [dataUrl, setDataUrl] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    void window.api.files.readAsDataUrl(attachment.path).then((value) => {
      if (!cancelled) setDataUrl(value)
    })
    return () => {
      cancelled = true
    }
  }, [attachment.path])

  const tile = variant === 'tile'
  const width = size ?? 80
  const previewHeight = tile ? width : (size ?? 60)

  if (variant === 'message') {
    return (
      <button
        type="button"
        className="chat-media kit-focus"
        data-testid={isVideo ? 'attachment-video' : 'attachment-image'}
        aria-label={`Open ${attachment.name}`}
        onClick={onOpen}
      >
        {dataUrl === null ? (
          <span className="chat-media-placeholder" aria-hidden="true">
            {isVideo ? <VideoLibraryIcon size={22} /> : <ImageIcon size={22} />}
          </span>
        ) : isVideo ? (
          <video src={dataUrl} preload="metadata" muted />
        ) : (
          <img src={dataUrl} alt="" />
        )}
        {isVideo ? (
          <span className="chat-media-play" aria-hidden="true">
            <PlayArrowIcon size={16} />
          </span>
        ) : null}
      </button>
    )
  }

  const media =
    dataUrl === null ? (
      <span className="flex items-center justify-center text-fg-muted" style={{ height: previewHeight }}>
        {isVideo ? <VideoLibraryIcon size={tile ? 22 : 28} /> : <ImageIcon size={tile ? 22 : 28} />}
      </span>
    ) : isVideo ? (
      <video src={dataUrl} className="w-full object-cover" style={{ height: previewHeight }} preload="metadata" muted />
    ) : (
      <img src={dataUrl} alt={attachment.name} className="w-full object-cover" style={{ height: previewHeight }} />
    )

  const remove =
    onRemove !== undefined ? (
      <button
        type="button"
        aria-label={`Remove ${attachment.name}`}
        data-testid="attachment-remove"
        className="composer-thumb-remove kit-focus"
        disabled={removeDisabled}
        onClick={onRemove}
      >
        <CloseIcon size={12} />
      </button>
    ) : null

  if (tile) {
    return (
      <div
        className="composer-thumb motion-attachment-in"
        data-testid={isVideo ? 'attachment-video' : 'attachment-image'}
        style={{ inlineSize: width, blockSize: width }}
      >
        <button
          type="button"
          className="composer-thumb-open kit-focus"
          aria-label={`Open ${attachment.name}`}
          onClick={onOpen}
        >
          {media}
        </button>
        {tag !== undefined ? (
          <span className="composer-thumb-tag" aria-hidden="true">
            {tag}
          </span>
        ) : null}
        {remove}
      </div>
    )
  }

  return (
    <div
      className="relative shrink-0 overflow-hidden rounded-ui-md border border-line bg-surface-sunken"
      data-testid={isVideo ? 'attachment-video' : 'attachment-image'}
      style={{ width }}
    >
      <button type="button" className="kit-focus block w-full" aria-label={`Open ${attachment.name}`} onClick={onOpen}>
        {media}
      </button>
      {remove}
      {size === undefined ? (
        <p className="break-all px-1 py-1 text-center text-fs-2xs text-fg">{attachment.name}</p>
      ) : null}
    </div>
  )
}
