import { Dialog as BaseDialog } from '@base-ui/react/dialog'
import { useEffect, type ComponentProps, type ReactNode } from 'react'
import { useShellStore } from '../../stores/shell'
import { wrapTabAtEdges } from './tab-wrap'

/**
 * The app's dialog (the measurements"Dialog").
 *
 * Base UI owns the behaviour: focus moves into the dialog when it opens, is trapped there, and
 * returns to whatever had it when the dialog closes; Escape and a backdrop click close a
 * dismissible dialog. Tab and Shift+Tab wrap at the popup's own edges, on the key press
 * (`wrapTabAtEdges`), so the focus never rests on Base UI's focus guards outside it.
 * kit.css owns the chrome, one version in every design (Signal's): `--r-xl`, `--surface-overlay`, `--shadow-3`, a scrim blurred 4px, not glass; the tokens
 * give each design its own radius, colours and shadow.
 *
 * It enters on the `dialog-in` preset, the scrim on `scrim-in`.
 */

/**
 * Marks the shell as having something modal on top while `open`, so the
 * window-level accelerators stand down.
 *
 * `Dialog` (and `ConfirmDialog` and the command palette through it) and `MediaViewer`
 * call this.
 * `Drawer` calls it too; the shell lets Ctrl+H and Ctrl+B through an
 * open drawer, since they are its own open and close keys. The count drops again when
 * the overlay closes or unmounts, whichever comes first.
 */
export function useModalRegistration(open: boolean): void {
  useEffect(() => {
    if (!open) return
    const { pushModal, popModal } = useShellStore.getState()
    pushModal()
    return popModal
  }, [open])
}

/** The barrier opacity the design's `--scrim` stands for; other values scale its alpha. */
export const DEFAULT_BARRIER_OPACITY = 40

/**
 * The scrim colour for a barrier opacity. The default is the design's own `--scrim`; any other
 * value scales that scrim's alpha by `opacity / 40`, so a dialog that asked for a darker
 * barrier (the crash-consent dialog's 45) is still darker than the rest, in either design.
 */
export function scrimColour(barrierOpacity: number): string {
  if (barrierOpacity === DEFAULT_BARRIER_OPACITY) return 'var(--scrim)'
  const factor = Math.max(0, barrierOpacity) / DEFAULT_BARRIER_OPACITY
  return `rgb(from var(--scrim) r g b / calc(alpha * ${factor.toFixed(4)}))`
}

export interface DialogProps {
  open: boolean
  onClose: () => void
  children: ReactNode
  maxWidth?: number
  /** px, or a CSS length such as `'88vh'`; never more than the window leaves. */
  maxHeight?: number | string
  /**
   * A fixed height (a CSS length) for a window that fills its frame whatever it holds, such as the Studio's model
   * Library; by default the dialog's height follows its content. Still never more than `maxHeight`.
   */
  height?: string
  label: string
  testId?: string
  /**
   * `barrierDismissible: false` plus a `PopScope` that refuses to pop. When
   * false, Escape and a backdrop click are inert and only an in-dialog control
   * can close — which is what the two Local Enhancer progress dialogs need
   * while a download is in flight (the measurements).
   */
  dismissible?: boolean
  /**
   * Barrier opacity as a percentage. `SCREENS.md` §5.1 gives most dialogs black
   * at 0.35 and the crash-consent dialog black at 0.45 — the one dialog that
   * cannot be dismissed by clicking it, and which therefore says so visually.
   * The app's own default is 40, which now means "the design's scrim"
   * (`scrimColour`).
   */
  barrierOpacity?: number
  /** The element focused when the dialog opens; Base UI picks the first tabbable one by default. */
  initialFocus?: ComponentProps<typeof BaseDialog.Popup>['initialFocus']
  /** Where focus goes when the dialog closes; by default, back to what had it before. */
  finalFocus?: ComponentProps<typeof BaseDialog.Popup>['finalFocus']
  /**
   * A class added to the popup beside `kit-dialog`, for a surface that is a dialog in
   * behaviour but has its own chrome: the command palette's `kit-palette`.
   */
  className?: string
  /**
   * For a dialog that opens over another one: it dims that one too. Base UI draws no scrim for a
   * nested dialog of its own accord, which leaves both on one plane.
   */
  stacked?: boolean
}

export function Dialog({
  open,
  onClose,
  children,
  maxWidth = 560,
  maxHeight,
  height,
  label,
  testId,
  dismissible = true,
  barrierOpacity = DEFAULT_BARRIER_OPACITY,
  initialFocus,
  finalFocus,
  className,
  stacked = false
}: DialogProps): React.JSX.Element {
  useModalRegistration(open)

  return (
    <BaseDialog.Root
      open={open}
      onOpenChange={(next) => {
        if (next) return
        if (dismissible) onClose()
      }}
    >
      <BaseDialog.Portal>
        <BaseDialog.Backdrop
          className="kit-dialog-backdrop motion-scrim-in"
          forceRender={stacked}
          data-testid={testId === undefined ? undefined : `${testId}-backdrop`}
          style={{ backgroundColor: scrimColour(barrierOpacity) }}
        />
        <BaseDialog.Popup
          aria-label={label}
          data-testid={testId}
          data-dismissible={dismissible ? 'true' : 'false'}
          initialFocus={initialFocus}
          finalFocus={finalFocus}
          onKeyDown={wrapTabAtEdges}
          className={className === undefined ? 'kit-dialog motion-dialog-in' : `kit-dialog motion-dialog-in ${className}`}
          style={{
            // `math.min(size.width - 48, …)` / `math.min(size.height - 40, …)`
            // in the original: never larger than the space `insetPadding`
            // actually leaves, or the content is pushed off-screen on a short
            // window.
            maxWidth: `min(${maxWidth}px, calc(100vw - 48px))`,
            maxHeight:
              maxHeight === undefined
                ? 'calc(100vh - 40px)'
                : `min(${typeof maxHeight === 'number' ? `${maxHeight}px` : maxHeight}, calc(100vh - 40px))`,
            ...(height === undefined ? {} : { height })
          }}
        >
          {children}
        </BaseDialog.Popup>
      </BaseDialog.Portal>
    </BaseDialog.Root>
  )
}

/**
 * The footer row: actions at the inline end with 8px gaps, on the design's sunken tint behind
 * a top hairline.
 */
export function DialogActions({ children }: { children: ReactNode }): React.JSX.Element {
  return <div className="kit-dialog-actions">{children}</div>
}

/** The dialog's heading; the dialog's accessible name stays its `label`. */
export function DialogTitle({ children }: { children: ReactNode }): React.JSX.Element {
  return <h2 className="kit-dialog-title">{children}</h2>
}

export function DialogBody({ children }: { children: ReactNode }): React.JSX.Element {
  return <div className="kit-dialog-body">{children}</div>
}
