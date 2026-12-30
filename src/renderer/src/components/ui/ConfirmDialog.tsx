import { useId, type ReactNode } from 'react'
import { Button } from './controls'
import { Dialog, DialogActions, DialogBody, DialogTitle } from './Dialog'

/**
 * The confirm pattern: a title, a message and two actions, for the many
 * "Delete this …?" questions the feature folders ask. It is an ordinary kit `Dialog`, so it
 * registers with the shell's modal count, traps focus and returns it on close.
 *
 * A destructive confirm draws its action with `danger-solid` (Workbench's solid destructive
 * confirm, Signal's danger treatment) and opens with focus on Cancel, so a stray Enter never
 * deletes anything. A non-destructive confirm uses the primary button and focuses it, unless the
 * answer is the user's to give with thought (`focusCancel`).
 *
 * The app carries no string catalogue, so the caller names both actions; the defaults are the
 * English labels the existing confirmations use.
 */
export interface ConfirmDialogProps {
  open: boolean
  title: ReactNode
  /** The dialog's accessible name. */
  label: string
  message?: ReactNode
  /** Extra content under the message (a checkbox, a list of what will go). */
  children?: ReactNode
  confirmLabel?: string
  cancelLabel?: string
  destructive?: boolean
  /** Opens with focus on the cancel action although nothing is destroyed. */
  focusCancel?: boolean
  /** Disables the confirm action, e.g. while the work it starts is in flight. */
  busy?: boolean
  onConfirm: () => void
  onCancel: () => void
  testId?: string
  /**
   * The confirm action's id when it must be spelled out rather than derived as
   * `{testId}-confirm`, so the capability guard (tests/design/testids.ts) sees the literal.
   */
  confirmTestId?: string
  maxWidth?: number
  /** For a question that may be asked over another dialog (see `Dialog`). */
  stacked?: boolean
}

export function ConfirmDialog({
  open,
  title,
  label,
  message,
  children,
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  destructive = false,
  focusCancel = destructive,
  busy = false,
  onConfirm,
  onCancel,
  testId,
  confirmTestId,
  maxWidth = 440,
  stacked = false
}: ConfirmDialogProps): React.JSX.Element {
  // The kit Button takes no ref, so the action to focus first is found by a marker unique to
  // this dialog instance. React's ids carry no quote or backslash, so they sit safely inside a
  // quoted attribute selector.
  const focusId = useId()
  return (
    <Dialog
      open={open}
      onClose={onCancel}
      label={label}
      testId={testId}
      maxWidth={maxWidth}
      stacked={stacked}
      initialFocus={() =>
        document.querySelector<HTMLElement>(`[data-confirm-focus="${focusId}"]`)
      }
    >
      <DialogTitle>{title}</DialogTitle>
      {(message !== undefined || children !== undefined) && (
        <DialogBody>
          {message !== undefined && <p className="kit-confirm-message">{message}</p>}
          {children}
        </DialogBody>
      )}
      <DialogActions>
        <Button
          variant="text"
          data-confirm-focus={focusCancel ? focusId : undefined}
          data-testid={testId === undefined ? undefined : `${testId}-cancel`}
          onClick={onCancel}
        >
          {cancelLabel}
        </Button>
        <Button
          variant={destructive ? 'danger-solid' : 'primary'}
          data-confirm-focus={focusCancel ? undefined : focusId}
          data-testid={confirmTestId ?? (testId === undefined ? undefined : `${testId}-confirm`)}
          disabled={busy}
          onClick={onConfirm}
        >
          {confirmLabel}
        </Button>
      </DialogActions>
    </Dialog>
  )
}
