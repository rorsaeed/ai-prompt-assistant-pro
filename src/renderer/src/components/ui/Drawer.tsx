import { Dialog as BaseDialog } from '@base-ui/react/dialog'
import type { ReactNode } from 'react'
import { useModalRegistration } from './Dialog'

/**
 * Narrow-window drawer (the measurements). The Flutter shell
 * docks history on the leading edge and the sidebar on the trailing edge.
 *
 *
 * `side` keeps its two values and its test ids (`drawer-left`, `drawer-right`), but they now
 * mean the inline start and end: the sheet is placed with logical insets and enters on the
 * `drawer-start` / `drawer-end` preset, so under right-to-left the history drawer comes from the
 * right, as the history column does. Each design draws it as a glass sheet below the title bar,
 * inset 8px from its edge (kit.css `kit-drawer`); `shellPanel` names which shell panel it holds,
 * so the shell's stylesheet can place Workbench's history drawer beside the navigation rail.
 *
 * An open drawer registers with the shell's modal count (shell.md §3), so the
 * window accelerators stand down behind it. The shell still lets Ctrl+H and Ctrl+B through,
 * because those are the keys that open and close its drawers (shell.md §4).
 */
export function Drawer({
  open,
  onClose,
  side,
  width,
  label,
  shellPanel,
  initialFocus,
  children
}: {
  open: boolean
  onClose: () => void
  side: 'left' | 'right'
  width: number
  label: string
  shellPanel?: 'history' | 'settings'
  /** The element to focus on opening; Base UI's default (the first tabbable) otherwise. */
  initialFocus?: () => HTMLElement | null
  children: ReactNode
}): React.JSX.Element {
  useModalRegistration(open)
  const edge = side === 'left' ? 'start' : 'end'
  return (
    <BaseDialog.Root open={open} onOpenChange={(next) => !next && onClose()}>
      <BaseDialog.Portal>
        <BaseDialog.Backdrop className="kit-drawer-backdrop motion-scrim-in" />
        <BaseDialog.Popup
          aria-label={label}
          data-testid={`drawer-${side}`}
          data-side={edge}
          data-shell-panel={shellPanel}
          className={`kit-drawer motion-drawer-${edge}`}
          style={{ width: `min(${width}px, calc(100vw - 16px))` }}
          initialFocus={initialFocus === undefined ? undefined : () => initialFocus() ?? true}
        >
          {children}
        </BaseDialog.Popup>
      </BaseDialog.Portal>
    </BaseDialog.Root>
  )
}
