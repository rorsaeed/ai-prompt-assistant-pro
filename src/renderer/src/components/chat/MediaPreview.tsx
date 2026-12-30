import { useEffect, useState } from 'react'
import type { Attachment } from '@shared/models'
import { CloseIcon } from '../icons'
import { IconButton } from '../ui/controls'
import { Spinner } from '../ui/feedback'
import { MediaViewer } from '../ui/MediaViewer'

/**
 * The Chat previews of an attached image or video: the kit's viewer
 * (`ui/MediaViewer.tsx`) in place of the two dialogs `ChatScreen` drew. They keep their test
 * ids (`image-preview`, `video-preview`) and their Close control; the viewer adds Escape, a
 * click beside the media, and, for an image, wheel zoom with drag to pan.
 */

/** The attachment's bytes as a `data:` URL, or null while they load. A stale read is dropped. */
function useAttachmentDataUrl(attachment: Attachment | null): string | null {
  const [loaded, setLoaded] = useState<{ path: string; url: string | null } | null>(null)
  const path = attachment?.path ?? null

  useEffect(() => {
    if (path === null) return
    let cancelled = false
    void window.api.files.readAsDataUrl(path).then((url) => {
      if (!cancelled) setLoaded({ path, url })
    })
    return () => {
      cancelled = true
    }
  }, [path])

  return loaded !== null && loaded.path === path ? loaded.url : null
}

function CloseButton({ onClose }: { onClose: () => void }): React.JSX.Element {
  return (
    <IconButton label="Close" data-testid="media-preview-close" onClick={onClose}>
      <CloseIcon size={18} />
    </IconButton>
  )
}

function Loading(): React.JSX.Element {
  return (
    <span className="chat-viewer-loading" role="status">
      <Spinner size={20} />
      <span>Loading…</span>
    </span>
  )
}

export function ImagePreviewDialog({
  attachment,
  onClose
}: {
  attachment: Attachment | null
  onClose: () => void
}): React.JSX.Element {
  const dataUrl = useAttachmentDataUrl(attachment)
  return (
    <MediaViewer
      open={attachment !== null}
      onClose={onClose}
      label={attachment === null ? 'Image preview' : `Image preview: ${attachment.name}`}
      testId="image-preview"
      toolbar={<CloseButton onClose={onClose} />}
      zoom={{ minScale: 0.5, maxScale: 5 }}
      closeOnMediaClick
    >
      {dataUrl !== null ? <img src={dataUrl} alt={attachment?.name ?? ''} /> : <Loading />}
    </MediaViewer>
  )
}

export function VideoPreviewDialog({
  attachment,
  onClose
}: {
  attachment: Attachment | null
  onClose: () => void
}): React.JSX.Element {
  const dataUrl = useAttachmentDataUrl(attachment)
  return (
    <MediaViewer
      open={attachment !== null}
      onClose={onClose}
      label={attachment === null ? 'Video preview' : `Video preview: ${attachment.name}`}
      testId="video-preview"
      toolbar={
        <>
          <span className="chat-viewer-title" dir="auto">
            {attachment?.name ?? ''}
          </span>
          <CloseButton onClose={onClose} />
        </>
      }
    >
      {/* PS-5/C-5: libmpv handled formats Chromium <video> may not. mp4/h264
          plays; exotic codecs may not. */}
      {dataUrl !== null ? <video src={dataUrl} controls /> : <Loading />}
    </MediaViewer>
  )
}
