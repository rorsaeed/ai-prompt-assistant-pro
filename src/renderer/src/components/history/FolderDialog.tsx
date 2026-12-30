import { useEffect, useState } from 'react'
import type { Folder } from '@shared/models'
import { Dialog, DialogActions, DialogBody, DialogTitle } from '../ui/Dialog'
import { Button, Divider, Radio, TextField } from '../ui/controls'
import { FolderIcon, HomeRoundedIcon } from '../icons'
import { showSnackbar } from '../ui/Snackbar'

export function FolderDialog({
  open,
  title,
  initialName,
  onClose,
  onSave
}: {
  open: boolean
  title: string
  initialName?: string
  onClose: () => void
  onSave: (name: string) => Promise<void>
}): React.JSX.Element {
  const [name, setName] = useState(initialName ?? '')
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    if (open) {
      setName(initialName ?? '')
      setError(null)
      setSaving(false)
    }
  }, [open, initialName])

  const handleSave = async (): Promise<void> => {
    const trimmed = name.trim()
    if (trimmed.length === 0) {
      setError('Folder name cannot be empty')
      return
    }
    setSaving(true)
    setError(null)
    try {
      await onSave(trimmed)
      onClose()
    } catch (cause) {
      setError(`Failed to save: ${cause instanceof Error ? cause.message : String(cause)}`)
      setSaving(false)
    }
  }

  return (
    <Dialog open={open} onClose={onClose} label={title} maxWidth={400} testId="folder-dialog">
      <div className="flex items-center gap-sm px-md pt-md">
        <span className="history-folder-glyph" aria-hidden="true">
          <FolderIcon />
        </span>
        <DialogTitle>{title}</DialogTitle>
      </div>
      <DialogBody>
        <label className="history-field-label">
          <span>Folder Name</span>
          <TextField
            autoFocus
            dir="auto"
            data-testid="folder-name"
            disabled={saving}
            value={name}
            aria-invalid={error !== null ? true : undefined}
            onChange={(event) => setName(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter') void handleSave()
            }}
          />
        </label>
        {error !== null ? (
          <p className="history-field-error" role="alert">
            {error}
          </p>
        ) : null}
      </DialogBody>
      <DialogActions>
        <Button variant="text" onClick={onClose} disabled={saving}>
          Cancel
        </Button>
        <Button variant="primary" onClick={() => void handleSave()} disabled={saving} data-testid="folder-save">
          Save
        </Button>
      </DialogActions>
    </Dialog>
  )
}

/**
 * The and of `_MoveSessionDialog`
 * — the two are the same dialog with "Conversation"
 * swapped for "Session", so `entityLabel` selects between them.
 */
export function MoveConversationDialog({
  open,
  conversationTitle,
  currentFolderId,
  folders,
  entityLabel = 'Conversation',
  onClose,
  onMove
}: {
  open: boolean
  conversationTitle: string
  currentFolderId: string | null
  folders: Folder[]
  entityLabel?: string
  onClose: () => void
  onMove: (folderId: string | null) => Promise<void>
}): React.JSX.Element {
  const [selected, setSelected] = useState<string | null>(currentFolderId)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    if (open) {
      setSelected(currentFolderId)
      setSaving(false)
    }
  }, [open, currentFolderId])

  const option = (folderId: string | null, folderName: string, icon: React.JSX.Element): React.JSX.Element => (
    <div className="history-move-option" data-checked={selected === folderId ? 'true' : undefined}>
      <Radio
        name="move-target"
        value={folderId ?? ''}
        checked={selected === folderId}
        disabled={saving}
        onChange={() => setSelected(folderId)}
        label={
          <span className="history-move-option">
            <span className="history-folder-glyph" aria-hidden="true">
              {icon}
            </span>
            <span dir="auto">{folderName}</span>
          </span>
        }
      />
    </div>
  )

  const renderTree = (parentId: string | null): React.JSX.Element[] =>
    folders
      .filter((f) => f.parentId === parentId)
      .map((folder) => {
        const children = renderTree(folder.id)
        return (
          <div key={folder.id}>
            {option(folder.id, folder.name, <FolderIcon />)}
            {children.length > 0 ? <div className="history-move-children">{children}</div> : null}
          </div>
        )
      })

  return (
    <Dialog
      open={open}
      onClose={onClose}
      label={`Move ${entityLabel}`}
      maxWidth={440}
      testId="move-conversation-dialog"
    >
      <DialogTitle>Move {entityLabel}</DialogTitle>
      <DialogBody>
        <p className="history-dialog-text">
          Move &quot;<span dir="auto">{conversationTitle}</span>&quot; to:
        </p>
        <div role="radiogroup" aria-label="Destination" className="history-move-tree">
          {option(null, 'Root (No Folder)', <HomeRoundedIcon />)}
          <Divider />
          {renderTree(null)}
        </div>
      </DialogBody>
      <DialogActions>
        <Button variant="text" onClick={onClose} disabled={saving}>
          Cancel
        </Button>
        <Button
          variant="primary"
          data-testid="move-conversation-submit"
          disabled={saving}
          onClick={() => {
            setSaving(true)
            // `_handleMove`: a failure
            // reports and re-enables the dialog. Without the catch a rejection
            // leaves `saving` true, so both buttons stay disabled and the only
            // way out is the backdrop — with nothing said about what went wrong.
            void onMove(selected)
              .then(onClose)
              .catch((cause: unknown) => {
                showSnackbar(
                  `Failed to move: ${cause instanceof Error ? cause.message : String(cause)}`
                )
                setSaving(false)
              })
          }}
        >
          Move
        </Button>
      </DialogActions>
    </Dialog>
  )
}
