import {
  cloneElement,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type FocusEvent,
  type PointerEvent,
  type ReactElement,
  type ReactNode
} from 'react'
import { createPortal } from 'react-dom'
import { Kbd } from './feedback'

/**
 * The kit's tooltip (kit.md §3 "Tooltip").
 *
 * It replaces the native `title` attribute, which cannot be styled and shows a second,
 * system tooltip of its own. One tooltip in every design, Signal's (S
 * ui.js:276-316): it shows 380ms after the pointer arrives, or at once on keyboard focus, 7px
 * above its anchor when there is room and below it otherwise. It is suppressed while its
 * anchor's popup is open (`aria-haspopup` with `aria-expanded`), which Workbench did and every
 * design now keeps. It hides on leave, blur, any press, Esc and scroll. Nothing here outlives the component: the timer and the two
 * document listeners are cleared when it hides or unmounts, and the keydown listener a press
 * arms is cleared at the next key or on unmount.
 */

/**
 * How long the tooltip waits before it shows on pointer hover (motion.md §1 `tooltip`);
 * keyboard focus shows it at once. A delay is not motion, so reduced motion keeps it.
 */
export const TOOLTIP_DELAY_MS = 380

/** The space between the anchor and the tooltip, px. */
const GAP = 7

const EDGE_MARGIN = 6

type Side = 'top' | 'bottom'

/** Whether the browser counts this focus as a keyboard focus; true where it cannot say. */
function focusVisible(element: HTMLElement): boolean {
  try {
    return element.matches(':focus-visible')
  } catch {
    return true
  }
}

export interface TooltipOptions {
  /** A shortcut shown as a keycap after the text. */
  readonly kbd?: string
  /** Forces a side; by default it goes above when there is room. */
  readonly side?: Side
  /**
   * Whether the tooltip describes its anchor (`aria-describedby` while it shows). Leave it
   * off when the text is already the anchor's accessible name, so it is not read twice.
   */
  readonly describes?: boolean
}

export interface TooltipTriggerProps<T extends HTMLElement> {
  onPointerEnter: (event: PointerEvent<T>) => void
  onPointerLeave: (event: PointerEvent<T>) => void
  onPointerDown: (event: PointerEvent<T>) => void
  onFocus: (event: FocusEvent<T>) => void
  onBlur: (event: FocusEvent<T>) => void
  'aria-describedby'?: string
}

/** Where the tooltip goes: centred on its anchor, on `side`, kept inside the viewport. */
export function placeTooltip(
  anchor: { x: number; y: number; width: number; height: number },
  tip: { width: number; height: number },
  viewport: { width: number; height: number },
  forced?: Side
): { x: number; y: number; side: Side } {
  const bottom = anchor.y + anchor.height
  const side: Side = forced ?? (anchor.y > tip.height + 2 * GAP ? 'top' : 'bottom')
  const rawX = anchor.x + anchor.width / 2 - tip.width / 2
  const rawY = side === 'top' ? anchor.y - tip.height - GAP : bottom + GAP
  const clamp = (v: number, max: number): number => Math.max(EDGE_MARGIN, Math.min(v, max - EDGE_MARGIN))
  return {
    x: clamp(rawX, viewport.width - tip.width),
    y: clamp(rawY, viewport.height - tip.height),
    side
  }
}

/**
 * Gives an element a tooltip. Spread `triggerProps` on the anchor (chaining any handlers of
 * your own) and render `tooltip` anywhere; it portals to the document body.
 */
export function useTooltip<T extends HTMLElement>(
  content: ReactNode,
  options: TooltipOptions = {}
): { triggerProps: TooltipTriggerProps<T>; tooltip: ReactNode; open: boolean } {
  const { kbd, side, describes = false } = options
  const id = useId()
  const [open, setOpen] = useState(false)
  const [position, setPosition] = useState<{ x: number; y: number; side: Side } | null>(null)
  const anchorRef = useRef<HTMLElement | null>(null)
  const tipRef = useRef<HTMLDivElement | null>(null)
  const timerRef = useRef<number | undefined>(undefined)
  // A focus that follows a press is a pointer focus, which shows nothing. It stays a pointer
  // focus until the keyboard is used: a dialog the press opened hands focus back by code when
  // it closes, and that focus is not a keyboard focus either.
  const pressedRef = useRef(false)
  const releaseRef = useRef<(() => void) | undefined>(undefined)
  const enabled = content !== undefined && content !== null && content !== false && content !== ''

  const clearTimer = useCallback(() => {
    if (timerRef.current !== undefined) {
      window.clearTimeout(timerRef.current)
      timerRef.current = undefined
    }
  }, [])

  const hide = useCallback(() => {
    clearTimer()
    setOpen(false)
    setPosition(null)
  }, [clearTimer])

  const show = useCallback(
    (anchor: HTMLElement) => {
      if (!enabled) return
      // A disabled anchor carries its hint as the native title, which must not be doubled.
      if (anchor.matches(':disabled')) return
      // No tooltip while its anchor's popup (a menu, a popover, a dialog) is open: it would sit
      // over that popup. A disclosure toggle with no popup, such as the title bar's nav toggle,
      // keeps its hint while expanded.
      if (anchor.getAttribute('aria-expanded') === 'true' && anchor.hasAttribute('aria-haspopup')) return
      anchorRef.current = anchor
      setOpen(true)
    },
    [enabled]
  )

  const release = useCallback(() => {
    releaseRef.current?.()
    releaseRef.current = undefined
  }, [])

  // Unmounting, or losing the text, takes the tooltip, its timer and its listener with it.
  useEffect(
    () => () => {
      clearTimer()
      release()
    },
    [clearTimer, release]
  )
  if (!enabled && open) {
    setOpen(false)
    setPosition(null)
  }

  useEffect(() => {
    if (!open) return
    const onKey = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') hide()
    }
    const onScroll = (): void => hide()
    document.addEventListener('keydown', onKey, true)
    window.addEventListener('scroll', onScroll, true)
    return () => {
      document.removeEventListener('keydown', onKey, true)
      window.removeEventListener('scroll', onScroll, true)
    }
  }, [open, hide])

  useLayoutEffect(() => {
    if (!open) return
    const anchor = anchorRef.current
    const tip = tipRef.current
    if (!anchor || !tip) return
    setPosition(
      placeTooltip(
        anchor.getBoundingClientRect(),
        { width: tip.offsetWidth, height: tip.offsetHeight },
        { width: window.innerWidth, height: window.innerHeight },
        side
      )
    )
  }, [open, side, content, kbd])

  const triggerProps: TooltipTriggerProps<T> = {
    onPointerEnter: (event) => {
      if (!enabled || event.pointerType === 'touch') return
      const anchor = event.currentTarget
      clearTimer()
      timerRef.current = window.setTimeout(() => {
        timerRef.current = undefined
        show(anchor)
      }, TOOLTIP_DELAY_MS)
    },
    onPointerLeave: () => hide(),
    onPointerDown: () => {
      pressedRef.current = true
      if (releaseRef.current === undefined) {
        const onKey = (): void => {
          pressedRef.current = false
          release()
        }
        document.addEventListener('keydown', onKey, true)
        releaseRef.current = () => document.removeEventListener('keydown', onKey, true)
      }
      hide()
    },
    onFocus: (event) => {
      if (pressedRef.current) return
      // Chromium's own judgement of a keyboard focus, where it has one.
      if (!focusVisible(event.currentTarget)) return
      clearTimer()
      show(event.currentTarget)
    },
    onBlur: () => hide()
  }
  if (describes && open) triggerProps['aria-describedby'] = id

  const tooltip =
    open && typeof document !== 'undefined'
      ? createPortal(
          <div
            ref={tipRef}
            id={id}
            role="tooltip"
            className="kit-tooltip motion-tooltip-in"
            data-side={position?.side}
            style={{
              // design-waiver(geometry): a floating tip sits at its anchor's viewport coordinates
              left: position?.x ?? 0,
              top: position?.y ?? 0,
              visibility: position ? 'visible' : 'hidden'
            }}
          >
            <span>{content}</span>
            {kbd !== undefined ? <Kbd>{kbd}</Kbd> : null}
          </div>,
          document.body
        )
      : null

  return { triggerProps, tooltip, open }
}

/** Calls each defined handler in turn. */
export function chainHandlers<E>(
  ...handlers: ReadonlyArray<((event: E) => void) | undefined>
): (event: E) => void {
  return (event) => {
    for (const handler of handlers) handler?.(event)
  }
}

interface TooltipChildProps {
  onPointerEnter?: (event: PointerEvent<HTMLElement>) => void
  onPointerLeave?: (event: PointerEvent<HTMLElement>) => void
  onPointerDown?: (event: PointerEvent<HTMLElement>) => void
  onFocus?: (event: FocusEvent<HTMLElement>) => void
  onBlur?: (event: FocusEvent<HTMLElement>) => void
  'aria-describedby'?: string
}

/**
 * Wraps one focusable element (a button, a link, a field) and gives it a tooltip, keeping
 * every handler the element already has.
 */
export function Tooltip({
  content,
  kbd,
  side,
  describes = true,
  children
}: TooltipOptions & {
  content: ReactNode
  children: ReactElement<TooltipChildProps>
}): React.JSX.Element {
  const { triggerProps, tooltip } = useTooltip<HTMLElement>(content, { kbd, side, describes })
  const own = children.props
  const describedBy = [own['aria-describedby'], triggerProps['aria-describedby']]
    .filter((v): v is string => v !== undefined)
    .join(' ')
  return (
    <>
      {cloneElement(children, {
        onPointerEnter: chainHandlers(own.onPointerEnter, triggerProps.onPointerEnter),
        onPointerLeave: chainHandlers(own.onPointerLeave, triggerProps.onPointerLeave),
        onPointerDown: chainHandlers(own.onPointerDown, triggerProps.onPointerDown),
        onFocus: chainHandlers(own.onFocus, triggerProps.onFocus),
        onBlur: chainHandlers(own.onBlur, triggerProps.onBlur),
        'aria-describedby': describedBy === '' ? undefined : describedBy
      })}
      {tooltip}
    </>
  )
}
