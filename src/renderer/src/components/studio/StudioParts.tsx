import { type ReactNode } from 'react'
import { Spinner } from '../ui/feedback'
import {
  CloseIcon,
  ImageIcon,
  VideoLibraryIcon,
} from '../icons'
import { useImageDataUrl } from './useImageDataUrl'

// ─── Thumbnail ───────────────────────────────────────────────────────────────

/**
 * A reference or attachment thumbnail in a studio composer: the composer tray's tile at the
 * size the caller takes from the layout table, a tag over the picture, and a remove control at
 * the top end (shown on hover and focus). `src` is the media as a `data:` URL, or
 * null while it loads.
 */
export function StudioThumb({
  src,
  isVideo = false,
  size,
  name,
  tag,
  testId,
  removeLabel,
  removeTestId,
  removeDisabled = false,
  onRemove,
  onOpen
}: {
  src: string | null
  isVideo?: boolean
  size: number
  /** What the thumbnail shows, for the open control's name. */
  name: string
  tag?: ReactNode
  testId: string
  removeLabel: string
  removeTestId: string
  removeDisabled?: boolean
  onRemove: () => void
  onOpen?: () => void
}): React.JSX.Element {
  const media =
    src === null ? (
      isVideo ? (
        <VideoLibraryIcon size={20} />
      ) : (
        <ImageIcon size={20} />
      )
    ) : isVideo ? (
      <video src={src} preload="metadata" muted />
    ) : (
      <img src={src} alt="" />
    )
  return (
    <div
      className="composer-thumb motion-attachment-in"
      data-testid={testId}
      style={{ inlineSize: size, blockSize: size }}
    >
      {onOpen !== undefined ? (
        <button type="button" className="composer-thumb-open kit-focus" aria-label={`Open ${name}`} onClick={onOpen}>
          {media}
        </button>
      ) : (
        <span className="composer-thumb-open" role="img" aria-label={name}>
          {media}
        </span>
      )}
      {tag !== undefined ? (
        <span className="composer-thumb-tag" aria-hidden="true">
          {tag}
        </span>
      ) : null}
      <button
        type="button"
        aria-label={removeLabel}
        data-testid={removeTestId}
        className="composer-thumb-remove kit-focus"
        disabled={removeDisabled}
        onClick={onRemove}
      >
        <CloseIcon size={12} />
      </button>
    </div>
  )
}

/** A `StudioThumb` of an image on disk, read across the bridge. */
export function StudioImageThumb({
  path,
  ...rest
}: Omit<Parameters<typeof StudioThumb>[0], 'src' | 'isVideo'> & { path: string }): React.JSX.Element {
  const src = useImageDataUrl(path)
  return <StudioThumb src={src} {...rest} />
}

/**
 * A result still on its way: the frame it will fill, at the requested ratio, shimmering, with
 * a note on a solid chip. `detail` may carry live content (Video Studio's elapsed time).
 */
export function StudioLoading({
  ratio,
  title,
  detail,
  extra,
  testId
}: {
  ratio: number
  title: string
  detail: ReactNode
  /** Shown under the note but outside its live region, for text that changes while it waits. */
  extra?: ReactNode
  testId: string
}): React.JSX.Element {
  return (
    <div className="studio-loading" data-testid={testId} style={{ aspectRatio: `${ratio}` }}>
      <span className="studio-loading-fill motion-skeleton" aria-hidden="true" />
      <div className="studio-loading-note">
        <Spinner size={18} />
        <span className="flex min-w-0 flex-col">
          <span className="flex min-w-0 flex-col" role="status">
            <span className="studio-loading-title" dir="auto">
              {title}
            </span>
            <span className="studio-loading-sub">{detail}</span>
          </span>
          {extra === undefined ? null : <span className="studio-loading-sub">{extra}</span>}
        </span>
      </div>
    </div>
  )
}

// ─── Screen ──────────────────────────────────────────────────────────────────

/** A studio screen's header: the session's title, a one-line summary, and its actions. */
export function StudioHeader({
  title,
  subtitle,
  testId,
  children
}: {
  title: string
  subtitle: string
  testId: string
  children?: ReactNode
}): React.JSX.Element {
  return (
    <header className="studio-header" data-testid={testId}>
      <div className="studio-header-text">
        <h2 className="studio-header-title" dir="auto">
          {title}
        </h2>
        <p className="studio-header-sub" dir="auto">
          {subtitle}
        </p>
      </div>
      {children === undefined ? null : <div className="studio-header-actions">{children}</div>}
    </header>
  )
}
