import { createContext, useContext, useLayoutEffect } from 'react'

/**
 * Files dragged over the page body.
 *
 * The shell owns the drag: it counts enter and leave on the page body and routes the drop by
 * tab. What the drag looks like belongs to the page. A page that draws its own drop target —
 * the Chat composer's dock or card — claims the drag-over
 * visual while it is mounted, and the shell's `shell-drop-overlay` steps aside for it
 * (shell.md §5). A page that claims nothing keeps the shell's overlay.
 */
export interface PageDropState {
  /** Files are being dragged over the page body right now. */
  readonly draggingFiles: boolean
  /** Takes over the drag-over visual; the returned function gives it back. */
  readonly claimDropLayer: () => () => void
}

const release = (): void => undefined

export const PageDropContext = createContext<PageDropState>({
  draggingFiles: false,
  claimDropLayer: () => release
})

/**
 * Claims the page's drag-over visual for as long as the caller is mounted, and reports
 * whether files are being dragged over the page.
 */
export function usePageDropLayer(): boolean {
  const { draggingFiles, claimDropLayer } = useContext(PageDropContext)
  useLayoutEffect(() => claimDropLayer(), [claimDropLayer])
  return draggingFiles
}
