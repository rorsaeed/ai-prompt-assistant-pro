import { useRef } from 'react'
import { MODEL_WINDOW_LAYOUT, modelWindowFrameStyle } from '../../theme/layout'
import { Dialog } from '../ui/Dialog'
import { LOCAL_ENHANCER_MODELS_TITLE, LocalEnhancerModelList, type LocalEnhancerModelListProps } from './LocalEnhancerModelList'

export { LOCAL_ENHANCER_MODELS_TITLE }

/**
 * Built-in AI · Text's model window, root `local-enhancer-models` as large as the Studio's
 * model Library. Opened from the settings dialog beside the model choice, from the API Settings card, from its Settings
 * row, the pickers, the Workspace panel and the command palette; each opener draws it in its own tree, so a window opened
 * over another dialog is that dialog's child and dims it (`stacked`). A download goes on when it closes: the queue is
 * MAIN's.
 */
export function LocalEnhancerModelsDialog({
  open,
  onClose,
  ...listProps
}: { open: boolean; onClose: () => void } & LocalEnhancerModelListProps): React.JSX.Element {
  const frame = modelWindowFrameStyle()
  const search = useRef<HTMLInputElement>(null)
  const dismiss = useRef<(() => boolean) | null>(null)
  return (
    <Dialog
      open={open}
      // Escape and the scrim close the filters' drawer first, then the window.
      onClose={() => {
        if (dismiss.current?.() !== true) onClose()
      }}
      label={LOCAL_ENHANCER_MODELS_TITLE}
      testId="local-enhancer-models"
      className="slib-dialog"
      maxWidth={MODEL_WINDOW_LAYOUT.maxWidth}
      maxHeight={frame.height}
      height={frame.height}
      // The tab it opens on may have no search box: then the first control takes the focus.
      initialFocus={() => search.current ?? true}
      stacked
    >
      {open ? (
        <div className="slib-root">
          <LocalEnhancerModelList {...listProps} onClose={onClose} searchRef={search} dismissRef={dismiss} />
        </div>
      ) : null}
    </Dialog>
  )
}
