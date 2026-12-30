import Database from 'better-sqlite3'
import type { Database as Db } from 'better-sqlite3'

/**
 * The conversations database: folders, conversations, their messages and the files attached to them.
 * The version is stored as SQLite's `user_version`. A new table or a nullable column is additive and
 * goes in through `onUpgrade` with a version step; an upgrade never rebuilds or drops a user's rows.
 */
export const DATABASE_VERSION = 1

/** Pinned first, then the manual order, then the most recent. */
export const SESSION_ORDER_BY = 'pinned DESC, sort_order ASC, modified_at DESC'

export function openDatabase(file: string): Db {
  const db = new Database(file)
  const current = db.pragma('user_version', { simple: true }) as number
  if (current < DATABASE_VERSION) {
    db.transaction(() => {
      createSchema(db)
      db.pragma(`user_version = ${DATABASE_VERSION}`)
    })()
  }
  db.pragma('foreign_keys = ON')
  return db
}

function createSchema(db: Db): void {
  db.exec(`
      CREATE TABLE IF NOT EXISTS chat_folders (
        id TEXT PRIMARY KEY,
        parent_id TEXT,
        name TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        FOREIGN KEY (parent_id) REFERENCES chat_folders(id) ON DELETE CASCADE
      );
      CREATE INDEX IF NOT EXISTS idx_chat_folders_parent ON chat_folders(parent_id);

      CREATE TABLE IF NOT EXISTS chat_conversations (
        id TEXT PRIMARY KEY,
        folder_id TEXT,
        title TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        modified_at INTEGER NOT NULL,
        sort_order INTEGER NOT NULL DEFAULT 0,
        pinned INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (folder_id) REFERENCES chat_folders(id)
      );
      CREATE INDEX IF NOT EXISTS idx_chat_convs_modified ON chat_conversations(modified_at DESC);
      CREATE INDEX IF NOT EXISTS idx_chat_convs_order
        ON chat_conversations(folder_id, pinned DESC, sort_order ASC);

      CREATE TABLE IF NOT EXISTS chat_messages (
        id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        display_content TEXT NOT NULL,
        model TEXT,
        thinking TEXT,
        sequence INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        FOREIGN KEY (conversation_id) REFERENCES chat_conversations(id) ON DELETE CASCADE
      );
      CREATE INDEX IF NOT EXISTS idx_chat_msgs_conv ON chat_messages(conversation_id, sequence);

      CREATE TABLE IF NOT EXISTS chat_attachments (
        id TEXT PRIMARY KEY,
        message_id TEXT NOT NULL,
        type TEXT NOT NULL,
        path TEXT NOT NULL,
        name TEXT NOT NULL,
        FOREIGN KEY (message_id) REFERENCES chat_messages(id) ON DELETE CASCADE
      );
      CREATE INDEX IF NOT EXISTS idx_chat_attachments_msg ON chat_attachments(message_id);
  `)
}
