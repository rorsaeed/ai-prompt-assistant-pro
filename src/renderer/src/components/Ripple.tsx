import {
  useCallback,
  useState,
  type FocusEvent,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode
} from 'react'

type PressHandlers<T extends HTMLElement> = {
  onPointerDown?: (event: PointerEvent<T>) => void
  onPointerUp?: (event: PointerEvent<T>) => void
  onPointerLeave?: (event: PointerEvent<T>) => void
  onPointerCancel?: (event: PointerEvent<T>) => void
  onKeyDown?: (event: KeyboardEvent<T>) => void
  onKeyUp?: (event: KeyboardEvent<T>) => void
  onBlur?: (event: FocusEvent<T>) => void
}

/** Whether a key presses a control: Space and Enter, as a button takes them. */
function isPressKey(key: string): boolean {
  return key === ' ' || key === 'Enter'
}

/**
 * Tracks whether the element is being pressed, and wraps the caller's own handlers so each
 * still runs. A press ends on release, on leaving, on cancel and on blur.
 */
export function usePressFeedback<T extends HTMLElement>(
  disabled: boolean,
  handlers: PressHandlers<T>
): { pressed: boolean; handlers: Required<PressHandlers<T>> } {
  const [pressed, setPressed] = useState(false)

  // A control disabled mid-press must not come back pressed when it is enabled again.
  if (disabled && pressed) setPressed(false)

  const { onPointerDown, onPointerUp, onPointerLeave, onPointerCancel, onKeyDown, onKeyUp, onBlur } =
    handlers

  const release = useCallback(() => setPressed(false), [])

  return {
    pressed: pressed && !disabled,
    handlers: {
      onPointerDown: (event) => {
        // A right or middle click is not a press (some event sources leave button unset).
        const otherButton = event.button > 0
        if (!disabled && !otherButton) setPressed(true)
        onPointerDown?.(event)
      },
      onPointerUp: (event) => {
        release()
        onPointerUp?.(event)
      },
      onPointerLeave: (event) => {
        release()
        onPointerLeave?.(event)
      },
      onPointerCancel: (event) => {
        release()
        onPointerCancel?.(event)
      },
      onKeyDown: (event) => {
        if (!disabled && !event.repeat && isPressKey(event.key)) setPressed(true)
        onKeyDown?.(event)
      },
      onKeyUp: (event) => {
        if (isPressKey(event.key)) release()
        onKeyUp?.(event)
      },
      onBlur: (event) => {
        release()
        onBlur?.(event)
      }
    }
  }
}

export interface RippleButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  children: ReactNode
}

/** A button with the shared hover and press feedback. Use this instead of a bare button. */
export function RippleButton({
  children,
  className = '',
  disabled,
  onPointerDown,
  onPointerUp,
  onPointerLeave,
  onPointerCancel,
  onKeyDown,
  onKeyUp,
  onBlur,
  ...rest
}: RippleButtonProps): React.JSX.Element {
  const press = usePressFeedback<HTMLButtonElement>(disabled === true, {
    onPointerDown,
    onPointerUp,
    onPointerLeave,
    onPointerCancel,
    onKeyDown,
    onKeyUp,
    onBlur
  })
  return (
    <button
      type="button"
      className={`ripple-host motion-hover motion-press ${className}`}
      disabled={disabled}
      data-pressed={press.pressed ? 'true' : undefined}
      {...press.handlers}
      {...rest}
    >
      {children}
    </button>
  )
}

/** A non-button surface (list row, tile) with the shared hover and press feedback. */
export function RippleSurface({
  children,
  className = '',
  disabled,
  onPointerDown,
  onPointerUp,
  onPointerLeave,
  onPointerCancel,
  onKeyDown,
  onKeyUp,
  onBlur,
  ...rest
}: React.HTMLAttributes<HTMLDivElement> & {
  children: ReactNode
  disabled?: boolean
}): React.JSX.Element {
  const press = usePressFeedback<HTMLDivElement>(disabled === true, {
    onPointerDown,
    onPointerUp,
    onPointerLeave,
    onPointerCancel,
    onKeyDown,
    onKeyUp,
    onBlur
  })
  return (
    <div
      className={`ripple-host motion-hover motion-press motion-press-card ${className}`}
      data-pressed={press.pressed ? 'true' : undefined}
      data-disabled={disabled === true ? 'true' : undefined}
      {...press.handlers}
      {...rest}
    >
      {children}
    </div>
  )
}
