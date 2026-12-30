import { useCallback, useEffect, useRef, type KeyboardEvent } from 'react'

/**
 * `_MainScreenState._buildResizeHandle`: a drag strip on a
 * panel's edge.
 *
 * It sits in a zero-width slot of the shell grid and straddles the edge it moves:
 * Signal's 11px hit area with a 3px accent bar on hover, focus or drag,
 * Workbench's 10px area with a 2px bar over the middle of the edge (shell.css).
 *
 * It makes it a real window splitter: it takes focus, says what it is and how
 * wide its panel is (`aria-valuenow` / `-min` / `-max`, in px), moves with the arrow keys
 * (Home and End jump to the limits), and a double-click puts the design's default width
 * back. Whatever moves it, it reports how much wider the panel gets, never the raw
 * pointer delta: the panel's edge follows the pointer whichever side the panel is on and
 * whichever way the text runs.
 */

interface ResizeHandleProps {
  active: boolean
  onStart: () => void
  /** A drag frame: how many px wider the panel gets (negative: narrower). */
  onDrag: (growth: number) => void
  onEnd: () => void
  /** A width chosen from the keyboard, to be clamped and persisted by the caller. */
  onCommit: (width: number) => void
  /** Double-click: back to the design's default width. */
  onReset: () => void
  /** Enter: collapse the panel, where the design binds it (Signal). */
  onCollapse?: () => void
  /** The panel's width now, and the limits it is held to, px. */
  value: number
  min: number
  max: number
  /** One arrow-key step, and the step with Shift held (`null`: Shift changes nothing). */
  step: number
  stepLarge: number | null
  testId: string
  label: string
  /** Which panel's edge this is: history sits at the inline start, settings at the end. */
  edge: 'history' | 'settings'
}

/** The handle's text direction, from its nearest `dir` or, failing that, its computed style. */
function isRtl(element: Element): boolean {
  const dir = element.closest('[dir]')?.getAttribute('dir')
  if (dir === 'rtl' || dir === 'ltr') return dir === 'rtl'
  return getComputedStyle(element).direction === 'rtl'
}

/**
 * How much wider a physical rightward move of `dx` px makes the panel. History is at the
 * inline start, so in left-to-right text its edge moving right widens it; settings is at
 * the inline end, so the same move narrows it. Right-to-left text mirrors both.
 */
export function growthFor(edge: 'history' | 'settings', dx: number, rtl: boolean): number {
  const startSide = edge === 'history'
  return startSide !== rtl ? dx : -dx
}

export function ResizeHandle({
  active,
  onStart,
  onDrag,
  onEnd,
  onCommit,
  onReset,
  onCollapse,
  value,
  min,
  max,
  step,
  stepLarge,
  testId,
  label,
  edge
}: ResizeHandleProps): React.JSX.Element {
  const lastX = useRef<number | null>(null)
  const rtl = useRef(false)
  const onEndRef = useRef(onEnd)
  useEffect(() => {
    onEndRef.current = onEnd
  }, [onEnd])

  const handlePointerMove = useCallback(
    (event: PointerEvent) => {
      if (lastX.current === null || !Number.isFinite(event.clientX)) return
      const delta = event.clientX - lastX.current
      lastX.current = event.clientX
      if (delta !== 0) onDrag(growthFor(edge, delta, rtl.current))
    },
    [edge, onDrag]
  )

  const handlePointerUp = useCallback(() => {
    if (lastX.current === null) return
    lastX.current = null
    onEnd()
  }, [onEnd])

  useEffect(() => {
    window.addEventListener('pointermove', handlePointerMove)
    window.addEventListener('pointerup', handlePointerUp)
    return () => {
      window.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('pointerup', handlePointerUp)
    }
  }, [handlePointerMove, handlePointerUp])

  // A handle can leave mid-drag (Signal's sidebar snapping to its rail removes it); the
  // drag still ends, so the panel's transition comes back and the width is written.
  useEffect(
    () => () => {
      if (lastX.current === null) return
      lastX.current = null
      onEndRef.current()
    },
    []
  )

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    const by = event.shiftKey && stepLarge !== null ? stepLarge : step
    let next: number | null = null
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      const dx = event.key === 'ArrowRight' ? by : -by
      next = value + growthFor(edge, dx, isRtl(event.currentTarget))
    } else if (event.key === 'Home') next = min
    else if (event.key === 'End') next = max
    else if (event.key === 'Enter' && onCollapse !== undefined) {
      event.preventDefault()
      onCollapse()
      return
    }
    if (next === null) return
    event.preventDefault()
    const clamped = Math.min(Math.max(next, min), max)
    if (clamped !== value) onCommit(clamped)
  }

  return (
    <div
      role="separator"
      tabIndex={0}
      aria-orientation="vertical"
      aria-label={label}
      aria-valuenow={Math.round(value)}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuetext={`${Math.round(value)} px`}
      data-testid={testId}
      data-edge={edge}
      data-active={active ? 'true' : undefined}
      className="shell-handle"
      onPointerDown={(event) => {
        event.preventDefault()
        rtl.current = isRtl(event.currentTarget)
        lastX.current = event.clientX
        onStart()
      }}
      onDoubleClick={onReset}
      onKeyDown={onKeyDown}
    />
  )
}
