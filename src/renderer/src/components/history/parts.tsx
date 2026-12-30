import { useState, type DragEvent, type KeyboardEvent, type ReactNode } from 'react'
import type { Folder } from '@shared/models'
import { highlightSpans } from '../../history-grouping'
import { RippleSurface } from '../Ripple'
import { ConfirmDialog } from '../ui/ConfirmDialog'
import { Dialog, DialogActions, DialogBody, DialogTitle } from '../ui/Dialog'
import { Menu, MenuItem, MenuPopup, MenuTrigger } from '../ui/Menu'
import { Button, IconButton, TextField } from '../ui/controls'
import {
  ChevronRightIcon,
  CreateFolderIcon,
  DeleteIcon,
  DragHandleIcon,
  FolderIcon,
  FolderOpenIcon,
  HomeRoundedIcon,
  MoreVertIcon,
  MoveToFolderIcon,
  PushPinIcon,
  PushPinOutlineIcon,
  RenameIcon
} from '../icons'
import { FolderDialog, MoveConversationDialog } from './FolderDialog'

/**
 * The pieces the three history lists share: a folder node, a conversation or
 * session row with its pin and "more" actions and their dialogs, the root drop band, the
 * Delete Folder dialog and the keyboard movement between rows. The Chat tree, the session
 * tree and the recent list each used to carry their own copy of the small ones.
 *
 * Paint is history/history.css. Hover is CSS (:hover and:focus-within), so the actions are
 * reachable by Tab and need no pointer to appear.
 */

/** Marks an element as one stop of a history list's Up / Down / Home / End movement. */
export const HISTORY_ITEM_ATTR = 'data-history-item'

/**
 * True when a key event started on the row itself. A key pressed on a control inside the row
 * (the pin, the "more" trigger, an item of the menu it opened, which React bubbles through the
 * portal) belongs to that control: the row must neither open nor swallow it.
 */
export function fromRowItself(event: { target: EventTarget; currentTarget: EventTarget }): boolean {
  return event.target === event.currentTarget
}

/** Up / Down / Home / End move focus between the rows of a list, in document order. */
export function onHistoryListKeyDown(event: KeyboardEvent<HTMLElement>): void {
  const target = event.target
  if (!(target instanceof HTMLElement) || !target.hasAttribute(HISTORY_ITEM_ATTR)) return
  if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp' && event.key !== 'Home' && event.key !== 'End') return
  const items = [...event.currentTarget.querySelectorAll<HTMLElement>(`[${HISTORY_ITEM_ATTR}]`)]
  const index = items.indexOf(target)
  if (index === -1) return
  const last = items.length - 1
  const next =
    event.key === 'Home'
      ? 0
      : event.key === 'End'
        ? last
        : event.key === 'ArrowDown'
          ? Math.min(last, index + 1)
          : Math.max(0, index - 1)
  event.preventDefault()
  items[next]?.focus()
}

/** True when the element is laid out right to left. */
function isRtl(element: HTMLElement): boolean {
  return getComputedStyle(element).direction === 'rtl' || element.closest('[dir="rtl"]') !== null
}

/**
 * A drop target for one drag type. The highlight survives the pointer crossing the target's
 * own children (a `dragleave` into a descendant is not leaving), and a drop hands over the
 * dragged id; the caller decides whether the drop changes anything.
 */
function useDropZone(
  mime: string,
  onDropId: (id: string) => void
): {
  over: boolean
  handlers: {
    onDragOver: (event: DragEvent<HTMLElement>) => void
    onDragLeave: (event: DragEvent<HTMLElement>) => void
    onDrop: (event: DragEvent<HTMLElement>) => void
  }
} {
  const [over, setOver] = useState(false)
  return {
    over,
    handlers: {
      onDragOver: (event) => {
        if (!event.dataTransfer.types.includes(mime)) return
        event.preventDefault()
        if (!over) setOver(true)
      },
      onDragLeave: (event) => {
        const next = event.relatedTarget
        if (next instanceof Node && event.currentTarget.contains(next)) return
        setOver(false)
      },
      onDrop: (event) => {
        event.preventDefault()
        setOver(false)
        const id = event.dataTransfer.getData(mime)
        if (id.length > 0) onDropId(id)
      }
    }
  }
}

/** The title with each match of the search wrapped in a highlight. */
export function Highlighted({ text, query }: { text: string; query: string | null }): React.JSX.Element {
  return (
    <>
      {highlightSpans(text, query).map((span, i) =>
        span.match ? (
          <mark key={i} className="history-mark">
            {span.text}
          </mark>
        ) : (
          <span key={i}>{span.text}</span>
        )
      )}
    </>
  )
}

/** A row's pin. A pinned row keeps it visible, in the accent, so what is pinned shows at a glance. */
export function PinButton({ pinned, onToggle }: { pinned: boolean; onToggle: () => void }): React.JSX.Element {
  return (
    <IconButton
      label={pinned ? 'Unpin' : 'Pin'}
      size="sm"
      className="history-row-action"
      data-pinned={pinned ? 'true' : undefined}
      onClick={(event) => {
        event.stopPropagation()
        onToggle()
      }}
    >
      {pinned ? <PushPinIcon /> : <PushPinOutlineIcon />}
    </IconButton>
  )
}

/**
 * A row's "more" menu. The wrapper keeps a click on the trigger or on an item (React bubbles
 * it through the portal) from reaching the row, which would open it.
 */
export function RowMenu({
  label,
  testId,
  children
}: {
  label: string
  testId?: string
  children: ReactNode
}): React.JSX.Element {
  return (
    <span className="contents" onClick={(event) => event.stopPropagation()}>
      <Menu>
        <MenuTrigger
          render={<IconButton label={label} size="sm" className="history-row-action" data-testid={testId} />}
        >
          <MoreVertIcon />
        </MenuTrigger>
        <MenuPopup label={label} align="end">
          {children}
        </MenuPopup>
      </Menu>
    </span>
  )
}

/** The root band: 4px at rest, 34px reading "Move to root" while a drag is over it. */
export function RootDropBand({
  testId,
  mime,
  onDropId
}: {
  testId: string
  mime: string
  onDropId: (id: string) => void
}): React.JSX.Element {
  const drop = useDropZone(mime, onDropId)
  return (
    <div
      data-testid={testId}
      className="history-root-drop"
      data-active={drop.over ? 'true' : undefined}
      {...drop.handlers}
    >
      {drop.over ? (
        <>
          <HomeRoundedIcon aria-hidden="true" />
          <span>Move to root</span>
        </>
      ) : null}
    </div>
  )
}

/** "Delete Folder": cancel, keep the contents (they move up), or delete everything inside. */
function DeleteFolderDialog({
  open,
  name,
  onCancel,
  onDelete,
  keepTestId,
  deleteAllTestId
}: {
  open: boolean
  name: string
  onCancel: () => void
  onDelete: (deleteContents: boolean) => void
  keepTestId?: string
  deleteAllTestId?: string
}): React.JSX.Element {
  return (
    <Dialog open={open} onClose={onCancel} label="Delete Folder" maxWidth={440}>
      <DialogTitle>Delete Folder</DialogTitle>
      <DialogBody>
        <p className="history-dialog-text">
          What do you want to do with the contents of &quot;<span dir="auto">{name}</span>&quot;?
        </p>
      </DialogBody>
      <DialogActions>
        <Button variant="text" onClick={onCancel}>
          Cancel
        </Button>
        <Button variant="outlined" data-testid={keepTestId} onClick={() => onDelete(false)}>
          Keep contents
        </Button>
        <Button variant="danger" data-testid={deleteAllTestId} onClick={() => onDelete(true)}>
          Delete everything
        </Button>
      </DialogActions>
    </Dialog>
  )
}

export interface FolderNodeProps {
  name: string
  /** The number shown as "(N)" after the name. */
  count: number
  expanded: boolean
  testId: string
  menuTestId: string
  /** The drag type the folder accepts. */
  dragMime: string
  onToggle: () => void
  /** A dragged row dropped on the folder; the caller refuses a drop that changes nothing. */
  onDropId: (id: string) => void
  onCreateSubfolder: (name: string) => Promise<void>
  onRename: (name: string) => Promise<void>
  onDelete: (deleteContents: boolean) => void
  keepTestId?: string
  deleteAllTestId?: string
  /** The folder's subfolders and rows, drawn while it is expanded. */
  children: ReactNode
}

/** One folder of a tree: its row (toggle, drop target, menu), its children and its dialogs. */
export function FolderNode(props: FolderNodeProps): React.JSX.Element {
  const drop = useDropZone(props.dragMime, props.onDropId)
  const [dialog, setDialog] = useState<'rename' | 'subfolder' | 'delete' | null>(null)
  const close = (): void => setDialog(null)

  return (
    <div className="history-node">
      <RippleSurface
        role="treeitem"
        tabIndex={0}
        aria-expanded={props.expanded}
        data-history-item=""
        data-testid={props.testId}
        data-drop={drop.over ? 'true' : undefined}
        className="history-row history-folder"
        onClick={props.onToggle}
        onKeyDown={(event) => {
          if (!fromRowItself(event)) return
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault()
            props.onToggle()
            return
          }
          if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return
          const opens = (event.key === 'ArrowRight') !== isRtl(event.currentTarget)
          if (opens !== props.expanded) {
            event.preventDefault()
            props.onToggle()
          }
        }}
        {...drop.handlers}
      >
        <span className="history-twisty" aria-hidden="true">
          <ChevronRightIcon />
        </span>
        <span className="history-folder-glyph" aria-hidden="true">
          {props.expanded ? <FolderOpenIcon /> : <FolderIcon />}
        </span>
        <span className="history-folder-name" dir="auto">
          {props.name}
        </span>
        <span className="history-count">({props.count})</span>
        <span className="history-row-actions">
          <RowMenu label="Folder options" testId={props.menuTestId}>
            <MenuItem icon={<CreateFolderIcon />} onClick={() => setDialog('subfolder')}>
              New Subfolder
            </MenuItem>
            <MenuItem icon={<RenameIcon />} onClick={() => setDialog('rename')}>
              Rename
            </MenuItem>
            <MenuItem icon={<DeleteIcon />} danger onClick={() => setDialog('delete')}>
              Delete
            </MenuItem>
          </RowMenu>
        </span>
      </RippleSurface>

      {props.expanded ? (
        <div role="group" className="history-children">
          {props.children}
        </div>
      ) : null}

      <FolderDialog
        open={dialog === 'rename'}
        title="Rename Folder"
        initialName={props.name}
        onClose={close}
        onSave={props.onRename}
      />
      <FolderDialog
        open={dialog === 'subfolder'}
        title="New Subfolder"
        onClose={close}
        onSave={props.onCreateSubfolder}
      />
      <DeleteFolderDialog
        open={dialog === 'delete'}
        name={props.name}
        onCancel={close}
        onDelete={(deleteContents) => {
          close()
          props.onDelete(deleteContents)
        }}
        {...(props.keepTestId === undefined ? {} : { keepTestId: props.keepTestId })}
        {...(props.deleteAllTestId === undefined ? {} : { deleteAllTestId: props.deleteAllTestId })}
      />
    </div>
  )
}

export interface EntryRowProps {
  /** "Conversation" or "Session": names the dialogs. */
  entity: 'Conversation' | 'Session'
  testId: string
  title: string
  /** The date line. */
  meta: string
  icon: ReactNode
  current: boolean
  pinned: boolean
  /** The active search, highlighted in the title. */
  highlight: string | null
  dragMime: string
  dragId: string
  /** Another row dropped on this one: move it beside this row and reorder. */
  onDropId: (id: string) => void
  onOpen: () => void
  onTogglePin: () => void
  onRename: (title: string) => void
  onDelete: () => void
  folders: Folder[]
  folderId: string | null
  onMove: (folderId: string | null) => Promise<void>
  renameInputTestId: string
  renameSaveTestId: string
  /** The delete confirmation's id. */
  deleteTestId: string
  /** Its Delete action's id. */
  deleteConfirmTestId: string
}

/** A conversation or session in a folder tree, with its actions and their dialogs. */
export function EntryRow(props: EntryRowProps): React.JSX.Element {
  const drop = useDropZone(props.dragMime, props.onDropId)
  const [dialog, setDialog] = useState<'rename' | 'move' | 'delete' | null>(null)
  const [renameValue, setRenameValue] = useState(props.title)
  const close = (): void => setDialog(null)

  const saveRename = (): void => {
    // `if (controller.text.trim.isNotEmpty)`: an empty title keeps the dialog open rather
    // than clearing the name.
    const next = renameValue.trim()
    if (next.length === 0) return
    props.onRename(next)
    close()
  }

  return (
    <div className="history-node">
      <RippleSurface
        role="treeitem"
        tabIndex={0}
        draggable
        data-history-item=""
        aria-current={props.current ? 'true' : undefined}
        data-testid={props.testId}
        data-current={props.current ? 'true' : undefined}
        data-drop={drop.over ? 'true' : undefined}
        className="history-row"
        onDragStart={(event: DragEvent<HTMLDivElement>) => {
          event.dataTransfer.setData(props.dragMime, props.dragId)
          event.dataTransfer.effectAllowed = 'move'
        }}
        {...drop.handlers}
        onClick={props.onOpen}
        onKeyDown={(event) => {
          if (!fromRowItself(event)) return
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault()
            props.onOpen()
          }
        }}
      >
        <span className="history-row-grip" aria-hidden="true">
          <DragHandleIcon />
        </span>
        <span className="history-row-icon" aria-hidden="true">
          {props.icon}
        </span>
        <span className="history-row-text" data-meta="inline">
          <span className="history-row-title" dir="auto">
            <Highlighted text={props.title} query={props.highlight} />
          </span>
          <span className="history-row-meta">{props.meta}</span>
        </span>
        <span className="history-row-actions">
          <PinButton pinned={props.pinned} onToggle={props.onTogglePin} />
          <RowMenu label="More actions">
            <MenuItem
              icon={<RenameIcon />}
              onClick={() => {
                setRenameValue(props.title)
                setDialog('rename')
              }}
            >
              Rename
            </MenuItem>
            <MenuItem icon={<MoveToFolderIcon />} onClick={() => setDialog('move')}>
              Move to folder
            </MenuItem>
            <MenuItem icon={<DeleteIcon />} danger onClick={() => setDialog('delete')}>
              Delete
            </MenuItem>
          </RowMenu>
        </span>
      </RippleSurface>

      <Dialog open={dialog === 'rename'} onClose={close} label={`Rename ${props.entity}`} maxWidth={420}>
        <DialogTitle>Rename {props.entity}</DialogTitle>
        <DialogBody>
          <TextField
            autoFocus
            dir="auto"
            aria-label="Title"
            data-testid={props.renameInputTestId}
            value={renameValue}
            onChange={(event) => setRenameValue(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter') {
                event.preventDefault()
                saveRename()
              }
            }}
          />
        </DialogBody>
        <DialogActions>
          <Button variant="text" onClick={close}>
            Cancel
          </Button>
          <Button variant="primary" data-testid={props.renameSaveTestId} onClick={saveRename}>
            Save
          </Button>
        </DialogActions>
      </Dialog>

      <MoveConversationDialog
        open={dialog === 'move'}
        entityLabel={props.entity}
        conversationTitle={props.title}
        currentFolderId={props.folderId}
        folders={props.folders}
        onClose={close}
        onMove={props.onMove}
      />

      <ConfirmDialog
        open={dialog === 'delete'}
        title={`Delete ${props.entity}`}
        label={`Delete ${props.entity}`}
        message={
          <>
            Are you sure you want to delete &quot;<span dir="auto">{props.title}</span>&quot;?
          </>
        }
        confirmLabel="Delete"
        destructive
        testId={props.deleteTestId}
        confirmTestId={props.deleteConfirmTestId}
        maxWidth={420}
        onCancel={close}
        onConfirm={() => {
          close()
          props.onDelete()
        }}
      />
    </div>
  )
}
