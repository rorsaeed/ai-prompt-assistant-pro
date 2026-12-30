import { useCallback, useRef, useState } from 'react'

/**
 * The zoom-and-pan behaviour of Flutter's `InteractiveViewer`, which both media
 * lightboxes wrap their content in — `image_generation_screen.dart:1469-1479`
 * with `minScale: 0.5, maxScale: 5.0`, and `video_generation_screen.dart:1360`
 * for the image branch of the media preview.
 *
 * Without it the "Preview" affordance on a 4K generation shows the same pixels
 * as the card it was opened from, which is the one thing it exists not to do.
 *
 * Both dialogs also close on a tap anywhere, including on the content itself —
 * the Dart wraps the whole dialog in a `GestureDetector(onTap: pop)` while
 * `InteractiveViewer` consumes the drag. `consumedDrag` reports whether the
 * gesture that just ended moved far enough to be a pan rather than a tap, so
 * the caller can suppress the close for a drag only.
 */

/** `InteractiveViewer`'s own defaults, used where the Dart passes neither. */
export const DEFAULT_MIN_SCALE = 0.8
export const DEFAULT_MAX_SCALE = 2.5

/** Movement past this many pixels is a pan, not a tap. */
const DRAG_SLOP_PX = 4

export interface InteractiveViewerOptions {
  minScale?: number
  maxScale?: number
}

export interface ViewerTransform {
  scale: number
  x: number
  y: number
}

interface DragState {
  pointerId: number
  startX: number
  startY: number
  originX: number
  originY: number
  moved: boolean
}

export interface InteractiveViewerHandlers {
  container: {
    onWheel: (event: React.WheelEvent) => void
  }
  image: {
    onPointerDown: (event: React.PointerEvent<HTMLElement>) => void
    onPointerMove: (event: React.PointerEvent<HTMLElement>) => void
    onPointerUp: (event: React.PointerEvent<HTMLElement>) => void
    onPointerCancel: (event: React.PointerEvent<HTMLElement>) => void
    onDoubleClick: (event: React.MouseEvent) => void
  }
  /** True when the gesture that just finished was a drag. Clears on read. */
  consumedDrag: () => boolean
}

export function useInteractiveViewer(options: InteractiveViewerOptions = {}): {
  view: ViewerTransform
  handlers: InteractiveViewerHandlers
  reset: () => void
} {
  const minScale = options.minScale ?? DEFAULT_MIN_SCALE
  const maxScale = options.maxScale ?? DEFAULT_MAX_SCALE
  const [view, setView] = useState<ViewerTransform>({ scale: 1, x: 0, y: 0 })
  const drag = useRef<DragState | null>(null)
  const draggedRef = useRef(false)

  const clamp = useCallback(
    (scale: number): number => Math.min(maxScale, Math.max(minScale, scale)),
    [maxScale, minScale]
  )

  const reset = useCallback(() => {
    drag.current = null
    draggedRef.current = false
    setView({ scale: 1, x: 0, y: 0 })
  }, [])

  const onWheel = useCallback((event: React.WheelEvent) => {
    // Ctrl + wheel sizes the whole interface; the plain wheel zooms the media.
    if (event.ctrlKey) return
    // Trackpads report fractional deltas; the exponential keeps the step
    // proportional so zooming feels the same at 0.5× and at 5×.
    setView((current) => {
      const next = clamp(current.scale * Math.exp(-event.deltaY / 500))
      if (next === current.scale) return current
      // Back to centre once fully zoomed out, so a pan cannot strand the image
      // off-screen with no way to recover it.
      if (next <= 1) return { scale: next, x: 0, y: 0 }
      const ratio = next / current.scale
      return { scale: next, x: current.x * ratio, y: current.y * ratio }
    })
  }, [clamp])

  const onPointerDown = useCallback((event: React.PointerEvent<HTMLElement>) => {
    if (event.button !== 0) return
    draggedRef.current = false
    setView((current) => {
      drag.current = {
        pointerId: event.pointerId,
        startX: event.clientX,
        startY: event.clientY,
        originX: current.x,
        originY: current.y,
        moved: false
      }
      return current
    })
    // jsdom has no pointer capture; the gesture still works without it.
    event.currentTarget.setPointerCapture?.(event.pointerId)
  }, [])

  const onPointerMove = useCallback((event: React.PointerEvent<HTMLElement>) => {
    const state = drag.current
    if (state === null || state.pointerId !== event.pointerId) return
    const dx = event.clientX - state.startX
    const dy = event.clientY - state.startY
    if (!state.moved && Math.abs(dx) + Math.abs(dy) < DRAG_SLOP_PX) return
    state.moved = true
    draggedRef.current = true
    setView((current) =>
      // Panning below 1× would only move the letterbox around.
      current.scale <= 1 ? current : { ...current, x: state.originX + dx, y: state.originY + dy }
    )
  }, [])

  const endDrag = useCallback((event: React.PointerEvent<HTMLElement>) => {
    if (drag.current?.pointerId !== event.pointerId) return
    drag.current = null
  }, [])

  /** `InteractiveViewer`'s usual companion: double-tap toggles 1× and maxScale. */
  const onDoubleClick = useCallback(
    (event: React.MouseEvent) => {
      event.stopPropagation()
      draggedRef.current = true
      setView((current) =>
        current.scale > 1 ? { scale: 1, x: 0, y: 0 } : { scale: maxScale, x: 0, y: 0 }
      )
    },
    [maxScale]
  )

  const consumedDrag = useCallback((): boolean => {
    const dragged = draggedRef.current
    draggedRef.current = false
    return dragged
  }, [])

  return {
    view,
    reset,
    handlers: {
      container: { onWheel },
      image: {
        onPointerDown,
        onPointerMove,
        onPointerUp: endDrag,
        onPointerCancel: endDrag,
        onDoubleClick
      },
      consumedDrag
    }
  }
}
