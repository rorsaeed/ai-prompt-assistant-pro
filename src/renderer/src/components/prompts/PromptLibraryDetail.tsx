import {
  ChatBubbleOutlineIcon,
  CloseIcon,
  CopyIcon,
  OpenInNewIcon,
  StarBorderIcon,
  StarFilledIcon
} from '../icons'
import { Badge, Button, IconButton } from '../ui/controls'
import { Dialog, DialogActions, DialogBody, DialogTitle } from '../ui/Dialog'
import { PROMPTS_LAYOUT } from '../../theme/layout'
import { PromptMedia } from './PromptMedia'

/**
 * A library prompt's detail dialog, on the kit's Dialog. Its size comes from
 * `PROMPTS_LAYOUT.detailDialog`, the same in every design; every look is in detail.css, one paint in every
 * design: the metadata as one wrapping row of badges (the category in the
 * accent), eyebrow section headings, and the prompt in a sunken block with an inset ring.
 */

export interface PromptLibraryDetailItem {
  title: string
  description: string | null
  prompt: string
  category: string
  author: string | null
  isFavorite: boolean
  images: readonly string[]
}

export interface PromptLibraryDetailProps {
  open: boolean
  item: PromptLibraryDetailItem
  onClose: () => void
  onToggleFavorite: () => void
  onCopy: () => void
  onOpenSource?: () => void
  onOpenImage?: (url: string) => void
  onDownloadMedia?: (url: string) => void
  onUse: () => void
}

function Section({
  title,
  children
}: {
  title: string
  children: React.ReactNode
}): React.JSX.Element {
  return (
    <section className="pld-section">
      <h3 className="pld-section-title">{title}</h3>
      {children}
    </section>
  )
}

export function PromptLibraryDetail({
  open,
  item,
  onClose,
  onToggleFavorite,
  onCopy,
  onOpenSource,
  onOpenImage,
  onDownloadMedia,
  onUse
}: PromptLibraryDetailProps): React.JSX.Element {
  const { detailDialog } = PROMPTS_LAYOUT

  const hasDescription = item.description !== null && item.description.length > 0

  return (
    <Dialog
      open={open}
      onClose={onClose}
      label={`Prompt details: ${item.title}`}
      testId="prompt-library-detail"
      maxWidth={detailDialog.maxWidth}
      maxHeight={`${detailDialog.maxHeightVh}vh`}
    >
      <header className="pld-head">
        <div className="pld-head-text">
          <DialogTitle>
            <span dir="auto">{item.title}</span>
          </DialogTitle>
          <div className="pld-meta">
            <Badge tone="accent" className="pld-fact">
              <span dir="auto">{item.category}</span>
            </Badge>
            {item.author !== null && (
              <Badge className="pld-fact">
                <span dir="auto">By {item.author}</span>
              </Badge>
            )}
          </div>
        </div>
        <div className="pld-head-actions">
          <IconButton
            type="button"
            tone="accent"
            label={item.isFavorite ? 'Remove from favorites' : 'Add to favorites'}
            aria-pressed={item.isFavorite}
            onClick={onToggleFavorite}
          >
            {item.isFavorite ? <StarFilledIcon size={18} /> : <StarBorderIcon size={18} />}
          </IconButton>
          <IconButton type="button" label="Close" onClick={onClose}>
            <CloseIcon size={18} />
          </IconButton>
        </div>
      </header>

      <DialogBody>
        <div className="pld-body">
          {hasDescription && (
            <Section title="Description">
              <p dir="auto" className="pld-description">
                {item.description}
              </p>
            </Section>
          )}

          <Section title="Prompt">
            <pre dir="auto" className="selectable pld-prompt">
              {item.prompt}
            </pre>
          </Section>

          {item.images.length > 0 && (
            <Section title="Images">
              <PromptMedia images={item.images} onOpenImage={onOpenImage} onDownload={onDownloadMedia} />
            </Section>
          )}
        </div>
      </DialogBody>

      <DialogActions>
        {onOpenSource && (
          <Button variant="text" type="button" onClick={onOpenSource}>
            <OpenInNewIcon size={16} />
            Open Source
          </Button>
        )}
        <span className="pld-actions-spacer" aria-hidden="true" />
        <Button variant="tonal" type="button" onClick={onUse}>
          <ChatBubbleOutlineIcon size={16} />
          Use in Chat
        </Button>
        <Button variant="primary" type="button" onClick={onCopy}>
          <CopyIcon size={16} />
          Copy Prompt
        </Button>
      </DialogActions>
    </Dialog>
  )
}
