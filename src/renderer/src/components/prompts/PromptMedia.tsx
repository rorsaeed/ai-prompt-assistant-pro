import { useState } from 'react'
import {
  BrokenImageIcon,
  CloseIcon,
  DownloadIcon,
  ImageIcon,
  ZoomInIcon
} from '../icons'
import { Button, IconButton, Spinner } from '../ui/controls'
import { MediaViewer } from '../ui/MediaViewer'

/**
 * A library prompt's media: a strip of image tiles.
 *
 * A tile's Open / Download actions sit on a scrim over the picture that detail.css
 * reveals on hover and on keyboard focus within the tile (`data-reveal="hover-focus"`), and
 * always on a touch screen. Open shows the picture in the kit's MediaViewer, which zooms on
 * the wheel and pans on drag. The media chrome's fixed dark scrims live in detail.css.
 */

export interface PromptMediaProps {
  images: readonly string[]
  onOpenImage?: (url: string) => void
  onDownload?: (url: string) => void
}

const LOADING_LABEL = 'Loading media'

function PreviewImage({ url }: { url: string }): React.JSX.Element {
  const [loaded, setLoaded] = useState(false)
  const [failed, setFailed] = useState(false)

  if (!url) {
    return (
      <div data-testid="library-image-empty" className="pld-tile-state">
        <ImageIcon size={24} />
      </div>
    )
  }

  return (
    <>
      {!loaded && !failed && (
        <div className="pld-tile-state" data-testid="library-image-loading">
          <Spinner label={LOADING_LABEL} size={22} />
        </div>
      )}
      {failed ? (
        <div className="pld-tile-state" data-testid="library-image-error">
          <BrokenImageIcon size={24} />
        </div>
      ) : (
        <img
          src={url}
          alt="Prompt preview"
          className="pld-tile-img"
          data-loaded={loaded ? 'true' : 'false'}
          draggable={false}
          onLoad={() => setLoaded(true)}
          onError={() => setFailed(true)}
        />
      )}
    </>
  )
}

/** The full-size picture; keyed by its URL, so each picture starts unloaded. */
export function LightboxImage({ url }: { url: string }): React.JSX.Element {
  const [loaded, setLoaded] = useState(false)
  const [failed, setFailed] = useState(false)

  return (
    <>
      {!loaded && !failed && (
        <span className="pld-lightbox-status">
          <Spinner label={LOADING_LABEL} size={24} />
        </span>
      )}
      {failed ? (
        <div className="pld-lightbox-status pld-lightbox-error" data-testid="library-lightbox-image-error">
          <BrokenImageIcon size={64} />
          <span>Could not load image</span>
        </div>
      ) : (
        <img
          src={url}
          alt="Full-size prompt preview"
          draggable={false}
          className="pld-lightbox-img"
          data-loaded={loaded ? 'true' : 'false'}
          onLoad={() => setLoaded(true)}
          onError={() => setFailed(true)}
        />
      )}
    </>
  )
}

function ImagePreviewDialog({
  url,
  onClose
}: {
  url: string | null
  onClose: () => void
}): React.JSX.Element {
  return (
    <MediaViewer
      open={url !== null}
      onClose={onClose}
      label="Image preview"
      testId="library-image-lightbox"
      zoom={{ minScale: 0.5, maxScale: 4 }}
      toolbar={
        <>
          <IconButton type="button" label="Close image preview" onClick={onClose}>
            <CloseIcon size={18} />
          </IconButton>
        </>
      }
    >
      {url !== null && <LightboxImage key={url} url={url} />}
    </MediaViewer>
  )
}

function MediaAction({
  label,
  icon,
  onClick
}: {
  label: string
  icon: React.ReactNode
  onClick: () => void
}): React.JSX.Element {
  return (
    <Button type="button" size="sm" variant="outlined" className="pld-media-btn" onClick={onClick}>
      {icon}
      {label}
    </Button>
  )
}

function ImageTile({
  url,
  onOpen,
  onDownload
}: {
  url: string
  onOpen: () => void
  onDownload?: () => void
}): React.JSX.Element {
  return (
    <div className="pld-tile">
      <PreviewImage url={url} />
      <div data-testid="library-image-actions" data-reveal="hover-focus" className="pld-tile-actions">
        <MediaAction onClick={onOpen} label="Open" icon={<ZoomInIcon size={16} />} />
        {onDownload && <MediaAction onClick={onDownload} label="Download" icon={<DownloadIcon size={16} />} />}
      </div>
    </div>
  )
}

export function PromptMedia({
  images,
  onOpenImage,
  onDownload
}: PromptMediaProps): React.JSX.Element {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)

  const openImage = (url: string): void => {
    onOpenImage?.(url)
    setPreviewUrl(url)
  }

  return (
    <>
      {images.length > 0 && (
        <div className="pld-strip" data-testid="library-images">
          {images.map((url, index) => (
            <ImageTile
              key={`${url}:${index}`}
              url={url}
              onOpen={() => openImage(url)}
              onDownload={onDownload ? () => onDownload(url) : undefined}
            />
          ))}
        </div>
      )}
      {images.length > 0 && (
        <ImagePreviewDialog url={previewUrl} onClose={() => setPreviewUrl(null)} />
      )}
    </>
  )
}
