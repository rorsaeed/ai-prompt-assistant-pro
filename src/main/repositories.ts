import { randomUUID } from 'node:crypto'
import type { Database as Db } from 'better-sqlite3'
import type { ChatConversationStats, Conversation, Folder, Message } from '@shared/models'
import type { Clock } from '@shared/clock'
import { SESSION_ORDER_BY } from './database'

/** The tables Delete All Data clears, children first. */
const DELETE_ALL_TABLES = ['chat_attachments', 'chat_messages', 'chat_conversations', 'chat_folders'] as const

interface ConversationRow {
  id: string
  folder_id: string | null
  title: string
  created_at: number
  modified_at: number
  sort_order: number
  pinned: number
}

interface MessageRow {
  id: string
  conversation_id: string
  role: string
  content: string
  display_content: string
  model: string | null
  thinking: string | null
  sequence: number
  created_at: number
}

interface AttachmentRow {
  id: string
  message_id: string
  type: string
  path: string
  name: string
}

interface FolderRow {
  id: string
  parent_id: string | null
  name: string
  created_at: number
}

function toConversation(row: ConversationRow): Conversation {
  return {
    id: row.id,
    folderId: row.folder_id,
    title: row.title,
    createdAt: row.created_at,
    modifiedAt: row.modified_at,
    pinned: row.pinned === 1,
    sortOrder: row.sort_order
  }
}

function toFolder(row: FolderRow): Folder {
  return {
    id: row.id,
    parentId: row.parent_id,
    name: row.name,
    createdAt: row.created_at
  }
}

/**
 * One typed method per repository operation. forbids a raw
 * `exec(sql)` channel, so nothing here takes SQL from a caller.
 */
export class ChatRepository {
  constructor(
    private readonly db: Db,
    private readonly clock: Clock
  ) {}

  // ─── Folders (chat only; the other three folder types belong to later workflows) ───

  listAllFolders(): Folder[] {
    const rows = this.db
      .prepare('SELECT * FROM chat_folders ORDER BY name ASC')
      .all() as FolderRow[]
    return rows.map(toFolder)
  }

  createFolder(name: string, parentId: string | null): string {
    const id = randomUUID()
    this.db
      .prepare(
        'INSERT INTO chat_folders (id, parent_id, name, created_at) VALUES (?, ?, ?, ?)'
      )
      .run(id, parentId, name, this.clock.nowMs())
    return id
  }

  renameFolder(id: string, name: string): void {
    this.db.prepare('UPDATE chat_folders SET name = ? WHERE id = ?').run(name, id)
  }

  moveFolder(id: string, parentId: string | null): void {
    this.db.prepare('UPDATE chat_folders SET parent_id = ? WHERE id = ?').run(parentId, id)
  }

  /**
   * Deletes a folder and all its sub-folders. When `deleteContents` is false the
   * conversations inside are unassigned rather than deleted.
   */
  deleteFolder(id: string, deleteContents: boolean): void {
    const allFolderIds = this.folderSubtree(id)
    const tx = this.db.transaction(() => {
      for (const folderId of allFolderIds) {
        if (deleteContents) {
          this.db
            .prepare('DELETE FROM chat_conversations WHERE folder_id = ?')
            .run(folderId)
        } else {
          this.db
            .prepare('UPDATE chat_conversations SET folder_id = NULL WHERE folder_id = ?')
            .run(folderId)
        }
      }
      // Delete top-level folder; CASCADE handles sub-folders.
      this.db.prepare('DELETE FROM chat_folders WHERE id = ?').run(id)
    })
    tx()
  }

  private folderSubtree(rootId: string): string[] {
    const result: string[] = [rootId]
    const children = this.db
      .prepare('SELECT id FROM chat_folders WHERE parent_id = ?')
      .all(rootId) as { id: string }[]
    for (const child of children) result.push(...this.folderSubtree(child.id))
    return result
  }

  // ─── Conversations ───

  listAll(): Conversation[] {
    const rows = this.db
      .prepare(
        `SELECT * FROM chat_conversations ORDER BY ${SESSION_ORDER_BY}`
      )
      .all() as ConversationRow[]
    return rows.map(toConversation)
  }

  summary(id: string): Conversation | null {
    const row = this.db
      .prepare('SELECT * FROM chat_conversations WHERE id = ? LIMIT 1')
      .get(id) as ConversationRow | undefined
    return row ? toConversation(row) : null
  }

  /**
   * Title-match plus message-body match, de-duplicated by id with title hits
   * first. SQLite `LIKE` is case-insensitive for
   * ASCII by default; that behavior is preserved.
   */
  search(query: string): Conversation[] {
    if (query.length === 0) return this.listAll()
    const pattern = `%${query}%`
    const titleResults = this.db
      .prepare(
        `SELECT * FROM chat_conversations WHERE title LIKE ?
         ORDER BY ${SESSION_ORDER_BY}`
      )
      .all(pattern) as ConversationRow[]
    const messageResults = this.db
      .prepare(
        `SELECT DISTINCT c.* FROM chat_conversations c
         INNER JOIN chat_messages m ON c.id = m.conversation_id
         WHERE (m.content LIKE ? OR m.display_content LIKE ?)
         ORDER BY c.pinned DESC, c.sort_order ASC, c.modified_at DESC`
      )
      .all(pattern, pattern) as ConversationRow[]

    const seen = new Set<string>()
    const all: ConversationRow[] = []
    for (const row of [...titleResults, ...messageResults]) {
      if (!seen.has(row.id)) {
        seen.add(row.id)
        all.push(row)
      }
    }
    return all.map(toConversation)
  }

  loadMessages(conversationId: string): Message[] {
    const rows = this.db
      .prepare('SELECT * FROM chat_messages WHERE conversation_id = ? ORDER BY sequence ASC')
      .all(conversationId) as MessageRow[]

    const attachmentStmt = this.db.prepare(
      'SELECT * FROM chat_attachments WHERE message_id = ?'
    )

    return rows.map((row) => {
      const attachments = attachmentStmt.all(row.id) as AttachmentRow[]
      const images = attachments
        .filter((a) => a.type === 'image')
        .map((a) => ({ path: a.path, name: a.name }))
      const videos = attachments
        .filter((a) => a.type === 'video')
        .map((a) => ({ path: a.path, name: a.name }))
      return {
        id: row.id,
        role: row.role,
        content: row.content,
        displayContent: row.display_content,
        model: row.model,
        thinking: row.thinking,
        images: images.length === 0 ? null : images,
        videos: videos.length === 0 ? null : videos
      }
    })
  }

  /**
   * Mirrors StorageService.saveConversation: a
   * null id creates a conversation titled from the first user message.
   */
  save(chatId: string | null, messages: Message[]): string {
    if (chatId === null || chatId.length === 0) {
      const firstUserMsg = messages.find((m) => m.role === 'user')
      const title = sanitizeTitle(firstUserMsg ? firstUserMsg.content : 'New Chat')
      const newId = this.createConversation(title)
      this.updateMessages(newId, messages)
      return newId
    }
    this.updateMessages(chatId, messages)
    return chatId
  }

  private createConversation(title: string, folderId: string | null = null): string {
    const id = randomUUID()
    const now = this.clock.nowMs()
    this.db
      .prepare(
        `INSERT INTO chat_conversations
           (id, folder_id, title, created_at, modified_at, sort_order)
         VALUES (?, ?, ?, ?, ?, ?)`
      )
      .run(id, folderId, title, now, now, -now)
    return id
  }

  private updateMessages(id: string, messages: Message[]): void {
    const now = this.clock.nowMs()
    const tx = this.db.transaction(() => {
      this.db
        .prepare('UPDATE chat_conversations SET modified_at = ? WHERE id = ?')
        .run(now, id)
      // CASCADE on FK handles chat_attachments when chat_messages rows go.
      this.db.prepare('DELETE FROM chat_messages WHERE conversation_id = ?').run(id)

      const insertMessage = this.db.prepare(
        `INSERT INTO chat_messages
           (id, conversation_id, role, content, display_content, model, thinking, sequence, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      const insertAttachment = this.db.prepare(
        'INSERT INTO chat_attachments (id, message_id, type, path, name) VALUES (?, ?, ?, ?, ?)'
      )

      messages.forEach((message, i) => {
        insertMessage.run(
          message.id,
          id,
          message.role,
          message.content,
          message.displayContent,
          message.model ?? null,
          message.thinking ?? null,
          i,
          now
        )
        for (const image of message.images ?? []) {
          insertAttachment.run(randomUUID(), message.id, 'image', image.path, image.name)
        }
        for (const video of message.videos ?? []) {
          insertAttachment.run(randomUUID(), message.id, 'video', video.path, video.name)
        }
      })
    })
    tx()
  }

  rename(id: string, title: string): void {
    this.db.prepare('UPDATE chat_conversations SET title = ? WHERE id = ?').run(title, id)
  }

  delete(id: string): void {
    this.db.prepare('DELETE FROM chat_conversations WHERE id = ?').run(id)
  }

  moveToFolder(id: string, folderId: string | null): void {
    const sortOrder = this.nextTopSortOrder(folderId)
    this.db
      .prepare('UPDATE chat_conversations SET folder_id = ?, sort_order = ? WHERE id = ?')
      .run(folderId, sortOrder, id)
  }

  private nextTopSortOrder(folderId: string | null): number {
    const row = (
      folderId === null
        ? this.db
            .prepare(
              'SELECT MIN(sort_order) AS min_order FROM chat_conversations WHERE folder_id IS NULL'
            )
            .get()
        : this.db
            .prepare(
              'SELECT MIN(sort_order) AS min_order FROM chat_conversations WHERE folder_id = ?'
            )
            .get(folderId)
    ) as { min_order: number | null } | undefined
    return (row?.min_order ?? 0) - 1
  }

  reorder(orderedIds: string[], folderId: string | null): void {
    const stmt =
      folderId === null
        ? this.db.prepare(
            'UPDATE chat_conversations SET sort_order = ? WHERE id = ? AND folder_id IS NULL'
          )
        : this.db.prepare(
            'UPDATE chat_conversations SET sort_order = ? WHERE id = ? AND folder_id = ?'
          )
    const tx = this.db.transaction(() => {
      orderedIds.forEach((id, i) => {
        if (folderId === null) stmt.run(i, id)
        else stmt.run(i, id, folderId)
      })
    })
    tx()
  }

  /**
   * Pinning is not activity: `modified_at` is deliberately left alone, or
   * pinning something would silently jump it up the recency ordering too.
   */
  setPinned(id: string, pinned: boolean): void {
    this.db
      .prepare('UPDATE chat_conversations SET pinned = ? WHERE id = ?')
      .run(pinned ? 1 : 0, id)
  }

  stats(): Record<string, ChatConversationStats> {
    const rows = this.db
      .prepare(
        `SELECT m.conversation_id AS id,
                COUNT(*) AS message_count,
                (SELECT m2.model FROM chat_messages m2
                   WHERE m2.conversation_id = m.conversation_id
                     AND m2.model IS NOT NULL
                   ORDER BY m2.sequence DESC LIMIT 1) AS model
         FROM chat_messages m
         GROUP BY m.conversation_id`
      )
      .all() as { id: string; message_count: number; model: string | null }[]

    const result: Record<string, ChatConversationStats> = {}
    for (const row of rows) {
      result[row.id] = { messageCount: row.message_count ?? 0, model: row.model }
    }
    return result
  }

  /**
   * For each conversation with a message matching `query`, the text of its first
   * matching message — the snippet line under a search result.
   */
  searchSnippets(query: string): Record<string, string> {
    if (query.length === 0) return {}
    const pattern = `%${query}%`
    const rows = this.db
      .prepare(
        `SELECT m.conversation_id AS id, m.display_content AS snippet
         FROM chat_messages m
         WHERE (m.content LIKE ? OR m.display_content LIKE ?)
           AND m.sequence = (
             SELECT MIN(m2.sequence) FROM chat_messages m2
             WHERE m2.conversation_id = m.conversation_id
               AND (m2.content LIKE ? OR m2.display_content LIKE ?)
           )`
      )
      .all(pattern, pattern, pattern, pattern) as { id: string; snippet: string | null }[]

    const result: Record<string, string> = {}
    for (const row of rows) {
      if (row.snippet !== null) result[row.id] = row.snippet
    }
    return result
  }

  /** Delete All Data: every table, in one transaction. */
  deleteAll(): void {
    const tx = this.db.transaction(() => {
      for (const table of DELETE_ALL_TABLES) this.db.exec(`DELETE FROM ${table}`)
    })
    tx()
  }
}

/**
 * StorageService._sanitizeTitle: strip anything
 * that is not word/space/dot, then cap at 50 characters.
 */
export function sanitizeTitle(input: string): string {
  const sanitized = input.replace(/[^\w\s.]/gu, '')
  return sanitized.length > 50 ? sanitized.slice(0, 50) : sanitized
}
