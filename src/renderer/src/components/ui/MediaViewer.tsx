import { Dialog as BaseDialog } from '@base-ui/react/dialog'
import { useEffect, type ReactNode } from 'react'
import { useModalRegistration } from './Dialog'
import { useInteractiveViewer, type InteractiveViewerOptions, type ViewerTransform } from './useInteractiveViewer'

/**
 * The lightbox: one media item over a near-opaque scrim, with an optional floating
 * toolbar at the top end. It is the kit's replacement for the hand-rolled preview overlays
 * (Image Studio's preview, Video Studio's media preview, PromptFill's full-screen image).
 *
 * Built on Base UI's dialog, so it traps focus, returns focus on close, and closes on Escape; it
 * registers with the shell's modal count, so the window accelerators stand down while it is up.
 * A click on the stage around the media closes it. With `zoom`, the media zooms on the wheel,
 * pans on drag and resets on double-click (`useInteractiveViewer`), and `closeOnMediaClick`
 * also closes it on a click on the media itself, unless that gesture was a drag — the
 * behaviour the Flutter preview dialogs have.
 *
 * `children` is either the media node, or a function of the current zoom transform for media
 * that applies the transform itself.
 */
export interface MediaViewerProps {
  open: boolean
  onClose: () => void
  /** The viewer's accessible name. */
  label: string
  testId?: string
  /** Icon buttons shown in the floating toolbar (save, share, close …). */
  toolbar?: ReactNode
  /**
   * Controls laid over the stage, outside the media (a gallery's previous / next buttons). A click
   * on them is theirs: it neither closes the viewer nor reaches the media.
   */
  overlay?: ReactNode
  /** Zoom and pan the media; the scale limits default to Flutter's `InteractiveViewer`. */
  zoom?: InteractiveViewerOptions | boolean
  /** A plain click on the media closes the viewer too (a drag never does). */
  closeOnMediaClick?: boolean
  /** A change of this value starts the zoom again at scale 1 (a gallery moving to another item). */
  resetKey?: string | number
  children: ReactNode | ((view: ViewerTransform) => ReactNode)
}

export function MediaViewer({
  open,
  onClose,
  label,
  testId,
  toolbar,
  overlay,
  zoom = false,
  closeOnMediaClick = false,
  resetKey,
  children
}: MediaViewerProps): React.JSX.Element {
  useModalRegistration(open)
  const zoomOptions = typeof zoom === 'object' ? zoom : {}
  const { view, handlers, reset } = useInteractiveViewer(zoomOptions)
  const zooms = zoom !== false

  // Every opening, and every new item of a gallery, starts at scale 1, centred.
  useEffect(() => {
    if (open) reset()
  }, [open, reset, resetKey])

  const media = typeof children === 'function' ? children(view) : children

  return (
    <BaseDialog.Root open={open} onOpenChange={(next) => !next && onClose()}>
      <BaseDialog.Portal>
        <BaseDialog.Backdrop className="kit-viewer-backdrop motion-scrim-in" />
        <BaseDialog.Popup
          aria-label={label}
          data-testid={testId}
          className="kit-viewer motion-dialog-in"
        >
          <div
            className="kit-viewer-stage"
            data-testid={testId === undefined ? undefined : `${testId}-stage`}
            onClick={(event) => {
              if (event.target === event.currentTarget) onClose()
            }}
            {...(zooms ? handlers.container : {})}
          >
            <div
              className="kit-viewer-content"
              style={
                zooms && typeof children !== 'function'
                  ? {
                      transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})`,
                      cursor: view.scale > 1 ? 'grab' : 'default'
                    }
                  : undefined
              }
              onClick={(event) => {
                event.stopPropagation()
                const dragged = zooms && handlers.consumedDrag()
                if (closeOnMediaClick && !dragged) onClose()
              }}
              {...(zooms ? handlers.image : {})}
            >
              {media}
            </div>
          </div>
          {overlay}
          {toolbar !== undefined && (
            <div className="kit-viewer-toolbar" role="toolbar" aria-label={`${label} actions`}>
              {toolbar}
            </div>
          )}
        </BaseDialog.Popup>
      </BaseDialog.Portal>
    </BaseDialog.Root>
  )
}
