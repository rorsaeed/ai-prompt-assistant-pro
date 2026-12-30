import type { Conversation, Folder } from '@shared/models'
import { formatConversationDate } from '../../history-grouping'

import { useChatStore } from '../../stores/chat'
import { openWriterConversation, useChatModeStore } from '../../stores/chat-mode'

import { useHistoryStore } from '../../stores/history'
import { ChatBubbleOutlineIcon } from '../icons'
import { EntryRow, FolderNode, RootDropBand, onHistoryListKeyDown } from './parts'

/** The folder view of the conversations, with drag-to-move and drag-to-reorder. */

const DRAG_MIME = 'application/x-apa-conversation'

/**
 * `onWillAcceptWithDetails` (118-119 for a folder header,
 * 441-442 for the root band): a drop that would not change the conversation's
 * folder is refused outright.
 *
 * The guard is not cosmetic. `moveConversationToFolder` rewrites `sort_order` to
 * `MIN(sort_order) - 1` (repositories.ts `nextTopSortOrder`), so without it a
 * gesture the original treats as a no-op silently jumps the conversation to the
 * top of its list.
 */
function movesToFolder(
  conversations: readonly Conversation[] | null,
  id: string,
  target: string | null
): boolean {
  const moved = conversations?.find((conversation) => conversation.id === id)
  return moved !== undefined && moved.folderId !== target
}

export function ConversationTree({ onOpened }: { onOpened: () => void }): React.JSX.Element {
  const history = useHistoryStore()
  const listed = history.conversations
  const conversations = listed ?? []
  const searchQuery = history.searchQuery.length > 0 ? history.searchQuery : null
  const rootFolders = history.folders.filter((f) => f.parentId === null)
  const rootConversations = conversations.filter((c) => c.folderId === null)

  return (
    <div
      role="tree"
      aria-label="Conversations"
      className="history-tree"
      data-testid="conversation-tree"
      onKeyDown={onHistoryListKeyDown}
    >
      <RootDropBand
        testId="root-drop-target"
        mime={DRAG_MIME}
        onDropId={(id) => {
          if (!movesToFolder(listed, id, null)) return
          void window.api.conversations.move(id, null).then(() => history.loadConversations())
        }}
      />
      {rootFolders.map((folder) => (
        <FolderBranch
          key={folder.id}
          folder={folder}
          conversations={conversations}
          searchQuery={searchQuery}
          onOpened={onOpened}
        />
      ))}
      {rootConversations.map((conversation) => (
        <ConversationRow
          key={conversation.id}
          conversation={conversation}
          conversations={conversations}
          searchQuery={searchQuery}
          onOpened={onOpened}
        />
      ))}
      {rootFolders.length === 0 && rootConversations.length === 0 ? (
        <p className="history-empty" data-testid="history-tree-empty">
          {searchQuery !== null ? 'No matches' : 'No conversations yet'}
        </p>
      ) : null}
    </div>
  )
}

function FolderBranch({
  folder,
  conversations,
  searchQuery,
  onOpened
}: {
  folder: Folder
  conversations: readonly Conversation[]
  searchQuery: string | null
  onOpened: () => void
}): React.JSX.Element {
  const history = useHistoryStore()
  const isExpanded = history.expandedFolders.has(folder.id)
  const childFolders = history.folders.filter((f) => f.parentId === folder.id)
  const folderConversations = conversations.filter((c) => c.folderId === folder.id)

  return (
    <FolderNode
      name={folder.name}
      count={folderConversations.length}
      expanded={isExpanded}
      testId={`folder-${folder.id}`}
      menuTestId={`folder-menu-${folder.id}`}
      dragMime={DRAG_MIME}
      onToggle={() => history.toggleFolderExpanded(folder.id)}
      onDropId={(id) => {
        if (!movesToFolder(conversations, id, folder.id)) return
        void (async () => {
          await window.api.conversations.move(id, folder.id)
          await history.loadConversations()
          if (!isExpanded) history.toggleFolderExpanded(folder.id)
        })()
      }}
      onCreateSubfolder={async (name) => {
        await window.api.folders.create(name, folder.id)
        await history.loadFolders()
      }}
      onRename={async (name) => {
        await window.api.folders.rename(folder.id, name)
        await history.loadFolders()
      }}
      onDelete={(deleteContents) => {
        void (async () => {
          await window.api.folders.delete(folder.id, deleteContents)
          await history.reloadAll()
        })()
      }}
    >
      {childFolders.map((child) => (
        <FolderBranch
          key={child.id}
          folder={child}
          conversations={conversations}
          searchQuery={searchQuery}
          onOpened={onOpened}
        />
      ))}
      {folderConversations.map((conversation) => (
        <ConversationRow
          key={conversation.id}
          conversation={conversation}
          conversations={conversations}
          searchQuery={searchQuery}
          onOpened={onOpened}
        />
      ))}
    </FolderNode>
  )
}

function ConversationRow({
  conversation,
  conversations,
  searchQuery,
  onOpened
}: {
  conversation: Conversation
  conversations: readonly Conversation[]
  searchQuery: string | null
  onOpened: () => void
}): React.JSX.Element {
  const history = useHistoryStore()
  /**
   * Selectors, not a bare `useChatStore`.
   *
   * The no-selector form subscribes to the whole store, so each of the many
   * `replaceMessage` calls a stream makes — one per chunk — re-rendered every
   * row in the history panel. All this row actually needs is the selected id
   * and one action, and the action's identity is stable.
   */
  const currentChatId = useChatStore((s) => s.currentChatId)
  const renameConversation = useChatStore((s) => s.renameConversation)
  const deleteConversation = useChatStore((s) => s.deleteConversation)
  const mode = useChatModeStore((s) => s.mode)
  const current = mode === 'writer' && currentChatId === conversation.id

  /** `_handleConversationDrop`. */
  const handleDrop = async (movedId: string): Promise<void> => {
    const moved = conversations.find((c) => c.id === movedId)
    if (moved === undefined || moved.id === conversation.id) return

    const targetFolderId = conversation.folderId
    if (moved.folderId !== targetFolderId) {
      await window.api.conversations.move(moved.id, targetFolderId)
    }

    // Reordering is disabled while searching.
    if (searchQuery !== null) {
      await history.loadConversations()
      return
    }
    // Listings sort pinned rows first, so a manual order crossing the pin
    // boundary would be overridden the instant it is written.
    if (moved.pinned !== conversation.pinned) {
      await history.loadConversations()
      return
    }

    const orderedIds = conversations
      .filter((c) => c.folderId === targetFolderId && c.pinned === conversation.pinned)
      .map((c) => c.id)
      .filter((id) => id !== moved.id)
    const targetIndex = orderedIds.indexOf(conversation.id)
    if (targetIndex === -1) {
      await history.loadConversations()
      return
    }
    orderedIds.splice(targetIndex, 0, moved.id)
    await window.api.conversations.reorder(orderedIds, targetFolderId)
    await history.loadConversations()
  }

  return (
    <EntryRow
      entity="Conversation"
      testId={`conversation-${conversation.id}`}
      title={conversation.title}
      meta={formatConversationDate(new Date(conversation.modifiedAt))}
      icon={<ChatBubbleOutlineIcon />}
      current={current}
      pinned={conversation.pinned}
      highlight={searchQuery}
      dragMime={DRAG_MIME}
      dragId={conversation.id}
      onDropId={(id) => void handleDrop(id)}
      onOpen={() => void openWriterConversation(conversation.id).then(onOpened)}
      onTogglePin={() => {
        void window.api.conversations
          .setPinned(conversation.id, !conversation.pinned)
          .then(() => history.loadConversations())
      }}
      onRename={(title) => {
        void renameConversation(conversation.id, title).then(() => history.loadConversations())
      }}
      onDelete={() => {
        void deleteConversation(conversation.id).then(() => history.loadConversations())
      }}
      folders={history.folders}
      folderId={conversation.folderId}
      onMove={async (folderId) => {
        await window.api.conversations.move(conversation.id, folderId)
        await history.loadConversations()
      }}
      renameInputTestId="rename-conversation-input"
      renameSaveTestId="rename-conversation-save"
      deleteTestId="delete-conversation"
      deleteConfirmTestId="delete-conversation-confirm"
    />
  )
}
