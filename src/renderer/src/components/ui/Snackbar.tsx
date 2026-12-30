import type { CSSProperties } from 'react'
import { create } from 'zustand'
import { EXIT_REMOVE_MS } from '../../theme/motion'
import { TOAST_LAYOUT } from '../../theme/layout'

/**
 * `ScaffoldMessenger.showSnackBar` equivalent, drawn as the kit's toast (
 * the measurements"Toast").
 *
 * The API, the queue and the test ids are unchanged: `showSnackbar(message, durationMs,
 * actionLabel)`, `useSnackbarStore`, `snackbar` and `snackbar-action`. An action may also
 * carry something to do (`onAction`): the update notice opens its dialog from it. The stack sits where
 * `TOAST_LAYOUT` says, the same in every design (Signal's): it drops from the top
 * centre under the title bar. Toasts draw in inverse colours, show at most three at
 * once (the newest three; an older one waiting behind them still times out on its own clock),
 * and keep the app's 4s display time rather than the prototypes' shorter ones.
 *
 * The timers belong to the queue, not to the host: a toast expires whether or not a host is
 * mounted, and dismissing one clears its timers.
 */

interface SnackbarEntry {
  id: number
  message: string
  durationMs: number
  /**
   * `SnackBarAction.label`. The only snackbar in the app that carries one is
   * PromptFill's imported-prompt hint, whose
   * `onPressed` is ` {}` — so the button does nothing but dismiss, which is
   * Material's own built-in behaviour for a `SnackBarAction`.
   */
  actionLabel: string | null
  /** What the action does before the toast is dismissed; null for a dismiss-only action. */
  onAction: (() => void) | null
  /**
   * Names a toast that reports one changing value (the interface size). Showing
   * the key again rewrites the toast in place and restarts its clock, instead of
   * stacking a second one under it. Null for an ordinary toast.
   */
  key: string | null
  /** True for the short exit (`toast-out`) between expiry and removal. */
  leaving: boolean
}

interface SnackbarState {
  entries: SnackbarEntry[]
  show: (
    message: string,
    durationMs?: number,
    actionLabel?: string,
    key?: string,
    onAction?: () => void
  ) => void
  dismiss: (id: number) => void
}

/** How long an expired toast plays `toast-out` before it leaves the queue, ms. */
export const TOAST_EXIT_MS = EXIT_REMOVE_MS.toast

let nextId = 0
/** Each live entry's pending timer (expiry, then removal), so `dismiss` can clear it. */
const timers = new Map<number, ReturnType<typeof setTimeout>>()

export const useSnackbarStore = create<SnackbarState>((set, get) => {
  // The global timer functions, not the window's: a toast's timer may fire after a test
  // environment has torn its window down, and then it must only touch the store.
  const remove = (id: number): void => {
    const timer = timers.get(id)
    if (timer !== undefined) clearTimeout(timer)
    timers.delete(id)
    set((state) => ({ entries: state.entries.filter((e) => e.id !== id) }))
  }
  /** Starts (or restarts) an entry's clock: display time, then the exit, then removal. */
  const arm = (id: number, durationMs: number): void => {
    const running = timers.get(id)
    if (running !== undefined) clearTimeout(running)
    timers.set(
      id,
      setTimeout(() => {
        set((state) => ({
          entries: state.entries.map((e) => (e.id === id ? { ...e, leaving: true } : e))
        }))
        timers.set(
          id,
          setTimeout(() => remove(id), TOAST_EXIT_MS)
        )
      }, durationMs)
    )
  }
  return {
    entries: [],
    show: (message, durationMs = 4000, actionLabel, key, onAction) => {
      const current = key === undefined ? undefined : get().entries.find((e) => e.key === key)
      if (current !== undefined) {
        // The same toast with new text, back to full display time even if it was leaving.
        set((state) => ({
          entries: state.entries.map((e) =>
            e.id === current.id
              ? {
                  ...e,
                  message,
                  durationMs,
                  actionLabel: actionLabel ?? null,
                  onAction: onAction ?? null,
                  leaving: false
                }
              : e
          )
        }))
        arm(current.id, durationMs)
        return
      }
      const id = nextId++
      set((state) => ({
        entries: [
          ...state.entries,
          {
            id,
            message,
            durationMs,
            actionLabel: actionLabel ?? null,
            onAction: onAction ?? null,
            key: key ?? null,
            leaving: false
          }
        ]
      }))
      arm(id, durationMs)
    },
    dismiss: remove
  }
})

export function showSnackbar(
  message: string,
  durationMs?: number,
  actionLabel?: string,
  key?: string,
  onAction?: () => void
): void {
  useSnackbarStore.getState().show(message, durationMs, actionLabel, key, onAction)
}

export function SnackbarHost(): React.JSX.Element {
  const entries = useSnackbarStore((s) => s.entries)
  const dismiss = useSnackbarStore((s) => s.dismiss)
  const toast = TOAST_LAYOUT
  const visible = entries.slice(-toast.limit)
  return (
    <div
      className="kit-toast-host"
      data-testid="snackbar-host"
      data-placement={toast.placement}
      role="status"
      aria-live="polite"
      style={{ '--toast-offset': `${toast.offsetPx}px` } as CSSProperties}
    >
      {visible.map((entry) => (
        <div
          key={entry.id}
          data-testid="snackbar"
          data-leaving={entry.leaving ? 'true' : undefined}
          className={`kit-toast ${entry.leaving ? 'motion-toast-out' : 'motion-toast-in'}`}
        >
          <span>{entry.message}</span>
          {entry.actionLabel !== null && (
            <button
              type="button"
              data-testid="snackbar-action"
              className="kit-toast-action kit-focus"
              onClick={() => {
                entry.onAction?.()
                dismiss(entry.id)
              }}
            >
              {entry.actionLabel}
            </button>
          )}
        </div>
      ))}
    </div>
  )
}
