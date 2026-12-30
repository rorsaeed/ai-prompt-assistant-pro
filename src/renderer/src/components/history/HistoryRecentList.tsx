import { useMemo, useState, type KeyboardEvent, type MouseEvent, type ReactNode } from 'react'
import { groupByBucket, labelFor, showsSubtitle, type HistoryDensity } from '../../history-grouping'

import { useChatStore } from '../../stores/chat'
import { openWriterConversation, useChatModeStore } from '../../stores/chat-mode'

import { snippetFor, useHistoryStore } from '../../stores/history'
import { useLocalEnhancerOwnNames } from '../../stores/local-enhancer-models'
import { RippleSurface } from '../Ripple'
import { ConfirmDialog } from '../ui/ConfirmDialog'
import { Badge, IconButton } from '../ui/controls'
import {
  ChatBubbleOutlineIcon,
  CheckBoxBlankIcon,
  CheckBoxIcon,
  CloseIcon,
  DeleteIcon,
  PushPinOutlineIcon
} from '../icons'
import { Highlighted, PinButton, fromRowItself, onHistoryListKeyDown } from './parts'

/**
 * The flat, time-grouped view.
 * The counterpart to the folder tree: folders and manual ordering cannot coexist
 * with date buckets, so the two are separate view modes.
 *
 * The Dart widget already takes its rows, icon, current id and callbacks as
 * parameters and is shared by all four tabs (`HistoryRowData`,
 * history_recent_list.dart). This component is parameterised the same way; the
 * wrapper at the bottom binds it to the Chat store.
 *
 * Paint is history/history.css: density is the list's `data-density`, a
 * selected row is `aria-selected`, the open one `data-current`, and hover is CSS.
 */

export interface HistoryRowData {
  id: string
  title: string
  modifiedAt: Date
  pinned: boolean
  badges: string[]
  snippet: string | null
}

export interface HistorySelection {
  selectedIds: Set<string>
  toggleSelected: (id: string) => void
  selectRangeTo: (id: string, visibleOrder: string[]) => void
  clearSelection: () => void
}

export function HistoryRecentList({
  rows,
  currentId,
  density,
  searchQuery,
  icon,
  selection,
  onOpen,
  onTogglePin,
  onBulkDelete,
  now
}: {
  rows: HistoryRowData[]
  currentId: string | null
  density: HistoryDensity
  searchQuery: string | null
  icon: ReactNode
  selection: HistorySelection
  onOpen: (id: string) => void
  onTogglePin: (id: string, pinned: boolean) => Promise<void>
  onBulkDelete: (ids: string[]) => Promise<void>
  /** Injectable clock, so bucketing in tests is not wall-clock dependent. */
  now?: Date
}): React.JSX.Element {
  const [confirmCount, setConfirmCount] = useState<number | null>(null)

  const groups = useMemo(
    () =>
      groupByBucket(rows, {
        timestamp: (r) => r.modifiedAt,
        isPinned: (r) => r.pinned,
        ...(now === undefined ? {} : { now })
      }),
    [rows, now]
  )

  const visibleOrder = groups.flatMap((g) => g.items.map((r) => r.id))
  const selectionMode = selection.selectedIds.size > 0

  if (rows.length === 0) {
    return (
      <p className="history-empty" data-testid="history-empty">
        {searchQuery !== null ? 'No matches' : 'Nothing here yet'}
      </p>
    )
  }

  return (
    <div className="history-recent" data-testid="history-recent-list" data-density={density}>
      <div
        role="listbox"
        aria-label="History"
        aria-multiselectable="true"
        className="history-recent-scroll"
        onKeyDown={onHistoryListKeyDown}
      >
        {groups.map((group) => (
          <div key={group.bucket} role="group" aria-label={labelFor(group.bucket)} className="history-group">
            <div className="history-group-label" aria-hidden="true">
              {labelFor(group.bucket)}
            </div>
            {group.items.map((row) => (
              <Row
                key={row.id}
                row={row}
                density={density}
                searchQuery={searchQuery}
                icon={icon}
                isCurrent={row.id === currentId}
                isSelected={selection.selectedIds.has(row.id)}
                selectionMode={selectionMode}
                onOpen={() => onOpen(row.id)}
                onToggleSelected={() => selection.toggleSelected(row.id)}
                onSelectRange={() => selection.selectRangeTo(row.id, visibleOrder)}
                onTogglePin={() => void onTogglePin(row.id, !row.pinned)}
              />
            ))}
          </div>
        ))}
      </div>

      {selectionMode ? (
        <div
          role="toolbar"
          aria-label="Selection"
          className="history-selbar motion-status-in"
          data-testid="selection-action-bar"
        >
          <span className="history-selbar-count" aria-live="polite">
            {selection.selectedIds.size} selected
          </span>
          <IconButton
            label="Pin selected"
            size="sm"
            onClick={() => {
              void (async () => {
                for (const id of selection.selectedIds) await onTogglePin(id, true)
                selection.clearSelection()
              })()
            }}
          >
            <PushPinOutlineIcon />
          </IconButton>
          <IconButton
            label="Delete selected"
            size="sm"
            className="history-danger"
            onClick={() => setConfirmCount(selection.selectedIds.size)}
          >
            <DeleteIcon />
          </IconButton>
          <IconButton label="Clear selection" size="sm" onClick={selection.clearSelection}>
            <CloseIcon />
          </IconButton>
        </div>
      ) : null}

      <ConfirmDialog
        open={confirmCount !== null}
        title="Delete selected?"
        label="Delete selected?"
        message={
          confirmCount === 1
            ? 'This permanently deletes 1 item.'
            : `This permanently deletes ${confirmCount ?? 0} items.`
        }
        confirmLabel="Delete"
        destructive
        testId="bulk-delete"
        confirmTestId="bulk-delete-confirm"
        maxWidth={400}
        onCancel={() => setConfirmCount(null)}
        onConfirm={() => {
          setConfirmCount(null)
          void (async () => {
            await onBulkDelete([...selection.selectedIds])
            selection.clearSelection()
          })()
        }}
      />
    </div>
  )
}

function Row({
  row,
  density,
  searchQuery,
  icon,
  isCurrent,
  isSelected,
  selectionMode,
  onOpen,
  onToggleSelected,
  onSelectRange,
  onTogglePin
}: {
  row: HistoryRowData
  density: HistoryDensity
  searchQuery: string | null
  icon: ReactNode
  isCurrent: boolean
  isSelected: boolean
  selectionMode: boolean
  onOpen: () => void
  onToggleSelected: () => void
  onSelectRange: () => void
  onTogglePin: () => void
}): React.JSX.Element {
  /**
   * Ctrl+click toggles one row, Shift+click extends from the anchor, a plain
   * click opens — except while a selection is active, where it toggles too, so a
   * selection cannot be lost by a stray click. Enter and Space with the same modifiers do
   * the same from the keyboard.
   */
  const activate = (event: MouseEvent | KeyboardEvent): void => {
    if (event.shiftKey) onSelectRange()
    else if (event.ctrlKey || event.metaKey || selectionMode) onToggleSelected()
    else onOpen()
  }

  return (
    <RippleSurface
      role="option"
      tabIndex={0}
      aria-selected={isSelected}
      aria-current={isCurrent ? 'true' : undefined}
      data-history-item=""
      data-testid={`history-row-${row.id}`}
      data-current={isCurrent ? 'true' : undefined}
      className="history-row"
      onClick={activate}
      onKeyDown={(event) => {
        if (!fromRowItself(event)) return
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault()
          activate(event)
        }
      }}
    >
      <span className={isSelected ? 'history-row-icon history-row-selected-glyph' : 'history-row-icon'} aria-hidden="true">
        {selectionMode ? isSelected ? <CheckBoxIcon /> : <CheckBoxBlankIcon /> : icon}
      </span>

      <span className="history-row-text">
        <span className="history-row-title" dir="auto">
          <Highlighted text={row.title} query={searchQuery} />
        </span>
        {showsSubtitle(density) && row.snippet !== null ? (
          <span className="history-row-meta" dir="auto">
            <Highlighted text={row.snippet} query={searchQuery} />
          </span>
        ) : null}
        {showsSubtitle(density) && row.badges.length > 0 ? (
          <span className="history-badges">
            {row.badges.map((badge) => (
              <Badge key={badge}>{badge}</Badge>
            ))}
          </span>
        ) : null}
      </span>

      <span className="history-row-actions">
        <PinButton pinned={row.pinned} onToggle={onTogglePin} />
      </span>
    </RippleSurface>
  )
}

/** The Chat binding — `_ConversationsList`'s `HistoryRecentList`. */
export function ChatRecentList({
  density,
  onOpened,
  now
}: {
  density: HistoryDensity
  onOpened: () => void
  now?: Date
}): React.JSX.Element {
  const history = useHistoryStore()
  const chat = useChatStore()
  const mode = useChatModeStore((s) => s.mode)
  const searchQuery = history.searchQuery.length > 0 ? history.searchQuery : null
  // A conversation answered by one of the user's own files names the file, never its id.
  const ownNames = useLocalEnhancerOwnNames()

  // `history.conversations ?? []` allocates a new array whenever the store has
  // no conversations, which changed the memo's dependency on every render and
  // made it a no-op. Kept inside the memo so the identity is stable.
  const rows: HistoryRowData[] = useMemo(
    () =>
      (history.conversations ?? []).map((c) => {
        const stats = history.stats[c.id]
        const badges: string[] = []
        if (stats?.model != null) badges.push(ownNames(stats.model))
        const messageCount = stats?.messageCount ?? 0
        if (messageCount > 0) badges.push(messageCount === 1 ? '1 msg' : `${messageCount} msgs`)
        return {
          id: c.id,
          title: c.title,
          modifiedAt: new Date(c.modifiedAt),
          pinned: c.pinned,
          badges,
          snippet: snippetFor(history, c.id)
        }
      }),
    [history, ownNames]
  )

  return (
    <HistoryRecentList
      rows={rows}
      currentId={mode === 'agent' ? null : chat.currentChatId}
      density={density}
      searchQuery={searchQuery}
      icon={<ChatBubbleOutlineIcon />}
      selection={{
        selectedIds: history.selectedIds,
        toggleSelected: history.toggleSelected,
        selectRangeTo: history.selectRangeTo,
        clearSelection: history.clearSelection
      }}
      onOpen={(id) => void openWriterConversation(id).then(onOpened)}
      onTogglePin={async (id, pinned) => {
        await window.api.conversations.setPinned(id, pinned)
        await history.loadConversations()
      }}
      onBulkDelete={async (ids) => {
        for (const id of ids) await chat.deleteConversation(id)
        await history.loadConversations()
      }}
      {...(now === undefined ? {} : { now })}
    />
  )
}
