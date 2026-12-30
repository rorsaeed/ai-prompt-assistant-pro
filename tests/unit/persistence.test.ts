import { mkdtempSync, rmSync } from 'node:fs'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import type { Database as Db } from 'better-sqlite3'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import type {
  Message,
} from '@shared/models'
import { DATABASE_VERSION, openDatabase } from '../../src/main/database'
import {
  ChatRepository,
  sanitizeTitle
} from '../../src/main/repositories'
import { FROZEN_INSTANT, testClock } from '../fixtures/clock'

let root: string
let db: Db
let repo: ChatRepository

function message(id: string, role: string, content: string, extra: Partial<Message> = {}): Message {
  return { id, role, content, displayContent: content, ...extra }
}

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'apa-db-'))
  db = openDatabase(join(root, 'conversations.db'))
  repo = new ChatRepository(db, testClock)
})

afterEach(() => {
  db.close()
  rmSync(root, { recursive: true, force: true })
})

describe('schema', () => {
  it('creates at the current version with foreign keys on', () => {
    expect(db.pragma('user_version', { simple: true })).toBe(DATABASE_VERSION)
    expect(db.pragma('foreign_keys', { simple: true })).toBe(1)
  })

  it('creates the four conversation tables', () => {
    const rows = db
      .prepare("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")
      .all() as { name: string }[]
    expect(rows.map((r) => r.name).sort()).toEqual([
      'chat_attachments',
      'chat_conversations',
      'chat_folders',
      'chat_messages'
    ])
  })

  it('cascades attachments when a conversation is deleted', () => {
    const id = repo.save(null, [
      message('m1', 'user', 'hi', { images: [{ path: '/a.png', name: 'a.png' }] })
    ])
    expect(db.prepare('SELECT COUNT(*) c FROM chat_attachments').get()).toEqual({ c: 1 })
    repo.delete(id)
    expect(db.prepare('SELECT COUNT(*) c FROM chat_messages').get()).toEqual({ c: 0 })
    expect(db.prepare('SELECT COUNT(*) c FROM chat_attachments').get()).toEqual({ c: 0 })
  })
})

describe('opening an existing database', () => {
  it('keeps every row and its version', () => {
    const file = join(root, 'again.db')
    const first = openDatabase(file)
    const id = new ChatRepository(first, testClock).save(null, [message('m1', 'user', 'kept')])
    first.close()

    const again = openDatabase(file)
    expect(again.pragma('user_version', { simple: true })).toBe(DATABASE_VERSION)
    expect(new ChatRepository(again, testClock).loadMessages(id)).toHaveLength(1)
    again.close()
  })
})

describe('conversations', () => {
  it('titles a new conversation from the first user message, sanitised and capped', () => {
    const id = repo.save(null, [
      message('m1', 'assistant', 'ignored'),
      message('m2', 'user', 'Hello! *world* — a very long title '.repeat(3))
    ])
    const summary = repo.summary(id)
    expect(summary?.title.length).toBeLessThanOrEqual(50)
    expect(summary?.title).not.toContain('*')
    expect(summary?.title).not.toContain('!')
  })

  it('round-trips messages with attachments', () => {
    const id = repo.save(null, [
      message('m1', 'user', 'look', {
        images: [{ path: '/img.png', name: 'img.png' }],
        videos: [{ path: '/vid.mp4', name: 'vid.mp4' }]
      }),
      message('m2', 'assistant', 'raw<think>x</think>', {
        displayContent: 'clean',
        model: 'gpt-4.1',
        thinking: 'x'
      })
    ])

    const loaded = repo.loadMessages(id)
    expect(loaded).toHaveLength(2)
    expect(loaded[0]?.images).toEqual([{ path: '/img.png', name: 'img.png' }])
    expect(loaded[0]?.videos).toEqual([{ path: '/vid.mp4', name: 'vid.mp4' }])
    expect(loaded[1]?.content).toBe('raw<think>x</think>')
    expect(loaded[1]?.displayContent).toBe('clean')
    expect(loaded[1]?.thinking).toBe('x')
    expect(loaded[1]?.model).toBe('gpt-4.1')
  })

  it('replaces the whole message set on save', () => {
    const id = repo.save(null, [message('m1', 'user', 'one')])
    repo.save(id, [message('m1', 'user', 'one'), message('m2', 'assistant', 'two')])
    expect(repo.loadMessages(id)).toHaveLength(2)
    repo.save(id, [message('m1', 'user', 'one')])
    expect(repo.loadMessages(id)).toHaveLength(1)
  })

  it('uses the injected clock for created_at and modified_at', () => {
    const id = repo.save(null, [message('m1', 'user', 'x')])
    const summary = repo.summary(id)
    expect(summary?.createdAt).toBe(FROZEN_INSTANT.getTime())
    expect(summary?.modifiedAt).toBe(FROZEN_INSTANT.getTime())
  })

  it('orders pinned first, then manual order, then recency', () => {
    const a = repo.save(null, [message('a1', 'user', 'alpha')])
    const b = repo.save(null, [message('b1', 'user', 'bravo')])
    const c = repo.save(null, [message('c1', 'user', 'charlie')])

    repo.reorder([a, b, c], null)
    expect(repo.listAll().map((x) => x.id)).toEqual([a, b, c])

    repo.setPinned(c, true)
    expect(repo.listAll().map((x) => x.id)).toEqual([c, a, b])
  })

  it('does not touch modified_at when pinning', () => {
    const id = repo.save(null, [message('m1', 'user', 'x')])
    const before = repo.summary(id)?.modifiedAt
    repo.setPinned(id, true)
    expect(repo.summary(id)?.modifiedAt).toBe(before)
    expect(repo.summary(id)?.pinned).toBe(true)
  })

  it('reports message counts and the last-used model', () => {
    const id = repo.save(null, [
      message('m1', 'user', 'q'),
      message('m2', 'assistant', 'a', { model: 'first' }),
      message('m3', 'assistant', 'b', { model: 'last' })
    ])
    expect(repo.stats()[id]).toEqual({ messageCount: 3, model: 'last' })
  })
})

describe('search', () => {
  it('matches titles and message bodies, de-duplicated', () => {
    const a = repo.save(null, [message('a1', 'user', 'needle in the title')])
    const b = repo.save(null, [
      message('b1', 'user', 'ordinary'),
      message('b2', 'assistant', 'the needle is here')
    ])
    const ids = repo.search('needle').map((c) => c.id)
    expect(ids).toContain(a)
    expect(ids).toContain(b)
    expect(new Set(ids).size).toBe(ids.length)
  })

  it('is case-insensitive for ASCII, matching SQLite LIKE', () => {
    repo.save(null, [message('m1', 'user', 'MixedCase Needle')])
    expect(repo.search('needle')).toHaveLength(1)
  })

  it('returns the first matching message as the snippet', () => {
    const id = repo.save(null, [
      message('m1', 'user', 'nothing here'),
      message('m2', 'assistant', 'the target text'),
      message('m3', 'assistant', 'target again')
    ])
    expect(repo.searchSnippets('target')[id]).toBe('the target text')
  })

  it('returns everything for an empty query', () => {
    repo.save(null, [message('m1', 'user', 'a')])
    expect(repo.search('')).toHaveLength(1)
    expect(repo.searchSnippets('')).toEqual({})
  })
})

describe('folders', () => {
  it('creates, renames and nests folders', () => {
    const parent = repo.createFolder('Parent', null)
    const child = repo.createFolder('Child', parent)
    repo.renameFolder(child, 'Renamed')
    const folders = repo.listAllFolders()
    expect(folders.find((f) => f.id === child)?.name).toBe('Renamed')
    expect(folders.find((f) => f.id === child)?.parentId).toBe(parent)
  })

  it('unassigns conversations when deleting without contents', () => {
    const folder = repo.createFolder('F', null)
    const id = repo.save(null, [message('m1', 'user', 'x')])
    repo.moveToFolder(id, folder)
    expect(repo.summary(id)?.folderId).toBe(folder)

    repo.deleteFolder(folder, false)
    expect(repo.summary(id)?.folderId).toBeNull()
    expect(repo.listAllFolders()).toHaveLength(0)
  })

  it('deletes conversations in the whole subtree when asked', () => {
    const parent = repo.createFolder('P', null)
    const child = repo.createFolder('C', parent)
    const inParent = repo.save(null, [message('p1', 'user', 'p')])
    const inChild = repo.save(null, [message('c1', 'user', 'c')])
    repo.moveToFolder(inParent, parent)
    repo.moveToFolder(inChild, child)

    repo.deleteFolder(parent, true)
    expect(repo.summary(inParent)).toBeNull()
    expect(repo.summary(inChild)).toBeNull()
    expect(repo.listAllFolders()).toHaveLength(0)
  })

  it('moves a conversation to the top of its new folder', () => {
    const folder = repo.createFolder('F', null)
    const first = repo.save(null, [message('a', 'user', 'a')])
    const second = repo.save(null, [message('b', 'user', 'b')])
    repo.moveToFolder(first, folder)
    repo.moveToFolder(second, folder)
    // The second move must sort above the first.
    const inFolder = repo.listAll().filter((c) => c.folderId === folder)
    expect(inFolder.map((c) => c.id)).toEqual([second, first])
  })
})

describe('sanitizeTitle', () => {
  it('strips punctuation but keeps word characters, spaces and dots', () => {
    expect(sanitizeTitle('Hello, world! v1.2 (draft)')).toBe('Hello world v1.2 draft')
  })

  it('caps at 50 characters', () => {
    expect(sanitizeTitle('a'.repeat(80))).toHaveLength(50)
  })
})

describe('deleteAll ("Delete All Data")', () => {
  const TABLES = [
    'chat_attachments',
    'chat_messages',
    'chat_conversations',
    'chat_folders'
  ] as const

  function rowCount(table: string): number {
    const row = db.prepare(`SELECT COUNT(*) AS n FROM ${table}`).get() as { n: number }
    return row.n
  }

  it('clears every table', () => {
    repo.createFolder('Keep me', null)
    repo.save(null, [
      message('m1', 'user', 'hello', { images: [{ path: 'a.png', name: 'a.png' }] })
    ])

    expect(rowCount('chat_conversations')).toBe(1)
    expect(rowCount('chat_messages')).toBe(1)
    expect(rowCount('chat_attachments')).toBe(1)

    repo.deleteAll()

    for (const table of TABLES) {
      expect(`${table}=${rowCount(table)}`).toBe(`${table}=0`)
    }
  })

  it('is a no-op on an already empty database', () => {
    expect(() => {
      repo.deleteAll()
    }).not.toThrow()
    for (const table of TABLES) expect(rowCount(table)).toBe(0)
  })
})
