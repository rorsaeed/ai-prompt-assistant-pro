import { existsSync } from 'node:fs'
import { lstat, readFile, readdir, rename, rm, writeFile } from 'node:fs/promises'
import { join, resolve } from 'node:path'
import { setTimeout as sleep } from 'node:timers/promises'
import { z } from 'zod'

import type { ProcessEntry } from './terminal'

/**
 * A local server a run of the app started and that outlived it, ended on the next launch: llama.cpp's llama-server
 * (`local-enhancer-server.ts`).
 *
 * Every launch has a folder of its own in the system's temp folder (the key file, the launch note), removed when the
 * server stops. **A leftover is recognised by its launch note and nothing else**: the note names the app's process (its
 * id and program) and the server's. On the next launch, a note whose app is no longer running has its server ended,
 * **only when** a running process still has that id and that very program, and it is one of the app's own installs
 * (`isServerProgram`). A server whose app still runs (another copy of the app, which keeps its own server) is left
 * alone, and so is any server the app has no note of (one the user started by hand). When the processes cannot be
 * listed, nothing is touched and the notes wait for the next launch.
 */

export const SERVER_LAUNCH_NOTE = 'apa-launch.json'

/**
 * How long a sweep waits for a server it ended to be gone, and how often it looks. Measured on a real llama-server:
 * `taskkill` returns while the process is still going, about a second before it lets go of its memory and folder.
 */
const ENDED_SERVER_WAIT_MS = 10_000
const ENDED_SERVER_POLL_MS = 100

const serverLaunchNoteSchema = z.object({
  /** The app's process id, and its program (`process.execPath`). */
  app: z.number().int().positive(),
  appExe: z.string().min(1),
  /** The server's process id, and its program. */
  server: z.number().int().positive(),
  exe: z.string().min(1)
})

export type ServerLaunchNote = z.infer<typeof serverLaunchNoteSchema>

export async function writeServerLaunchNote(folder: string, note: ServerLaunchNote): Promise<void> {
  await writeFile(join(folder, SERVER_LAUNCH_NOTE), `${JSON.stringify(note)}\n`, 'utf8')
}

async function readServerLaunchNote(folder: string): Promise<ServerLaunchNote | null> {
  try {
    const parsed = serverLaunchNoteSchema.safeParse(JSON.parse(await readFile(join(folder, SERVER_LAUNCH_NOTE), 'utf8')))
    return parsed.success ? parsed.data : null
  } catch {
    return null
  }
}

/** Windows paths compare without case, and either slash. */
export function sameProgramPath(a: string, b: string): boolean {
  const normal = (path: string): string => resolve(path).replaceAll('/', '\\').toLowerCase()
  return normal(a) === normal(b)
}

/** Whether `path` is the program `exe` anywhere inside a `runtime\<folder>` of the app's, or its `.staging`. */
export function isProgramInRuntimeFolder(path: string, exe: string, folder: string): boolean {
  const parts = resolve(path)
    .split(/[\\/]+/)
    .map((part) => part.toLowerCase())
  if (parts[parts.length - 1] !== exe) return false
  for (let index = 1; index < parts.length - 1; index++) {
    const part = parts[index]
    if ((part === folder || part === `${folder}.staging`) && parts[index - 1] === 'runtime') return true
  }
  return false
}

export interface ServerLeftoverSweepOptions {
  /** The folder launch folders are made in (the system's temp folder). */
  readonly tempRoot: string
  /** This app's process id: its own notes are never a leftover. */
  readonly currentPid: number
  readonly listProcesses: () => Promise<readonly ProcessEntry[]>
  readonly killProcessById: (pid: number) => Promise<void>
  readonly now?: number
  /** How long to wait for an ended server to be gone (`ENDED_SERVER_WAIT_MS`). */
  readonly endedWaitMs?: number
}

export interface ServerLeftoverSweep {
  /** The server processes ended. */
  readonly ended: readonly number[]
  /** The launch folders removed. */
  readonly removed: readonly string[]
}

/** Which launch folders a sweep reads, and which programs it may end. */
export interface ServerLeftoverKind {
  readonly launchPrefix: string
  readonly isServerProgram: (path: string) => boolean
}

/** Ends the servers of runs of the app that are gone, and removes their folders. Never rejects. */
export async function endServerLeftovers(
  kind: ServerLeftoverKind,
  options: ServerLeftoverSweepOptions
): Promise<ServerLeftoverSweep> {
  const ended: number[] = []
  const removed: string[] = []
  const now = options.now ?? Date.now()
  let processes: readonly ProcessEntry[] | null = null
  try {
    for (const folder of await foldersIn(options.tempRoot, [kind.launchPrefix])) {
      const note = await readServerLaunchNote(folder)
      if (note === null) {
        // A folder being made right now has no note yet; one this old never got one, and nothing runs from it.
        if (await olderThan(folder, now, LEFTOVER_AGE_MS)) {
          await removeUnused(folder)
          if (!existsSync(folder)) removed.push(folder)
        }
        continue
      }
      if (note.app === options.currentPid) continue
      processes ??= await options.listProcesses().catch((): readonly ProcessEntry[] => [])
      // Nothing listed: nothing can be told apart, so nothing is touched.
      if (processes.length === 0) break
      const ownerRuns = processes.some(
        (entry) => entry.pid === note.app && (entry.path === null || sameProgramPath(entry.path, note.appExe))
      )
      if (ownerRuns) continue
      const server = processes.find(
        (entry) =>
          entry.pid === note.server &&
          entry.path !== null &&
          sameProgramPath(entry.path, note.exe) &&
          kind.isServerProgram(entry.path)
      )
      if (server !== undefined) {
        await options.killProcessById(server.pid).catch(() => undefined)
        ended.push(server.pid)
      }
      // The server's working folder: Windows gives it up only once the process is gone, so its going is the sign that
      // the server's memory is free too, which the first start waits for.
      await removeUnused(folder)
      if (server !== undefined) {
        const deadline = Date.now() + (options.endedWaitMs ?? ENDED_SERVER_WAIT_MS)
        while (existsSync(folder) && Date.now() < deadline) {
          await sleep(ENDED_SERVER_POLL_MS)
          await removeUnused(folder)
        }
      }
      if (!existsSync(folder)) removed.push(folder)
    }
  } catch {
    // A sweep is housekeeping: the next launch looks again.
  }
  return { ended, removed }
}

async function olderThan(folder: string, now: number, age: number): Promise<boolean> {
  try {
    return now - (await lstat(folder)).mtimeMs >= age
  } catch {
    return false
  }
}

/** Another copy of the app may be running: only a folder this old is certainly nobody's. */
export const LEFTOVER_AGE_MS = 24 * 60 * 60 * 1000

/** The folders directly in `root` whose name starts with one of `prefixes`; [] when it cannot be read. */
export async function foldersIn(root: string, prefixes: readonly string[]): Promise<string[]> {
  try {
    const entries = await readdir(root, { withFileTypes: true })
    return entries
      .filter((entry) => entry.isDirectory() && prefixes.some((prefix) => entry.name.startsWith(prefix)))
      .map((entry) => join(root, entry.name))
  } catch {
    return []
  }
}

/** Removes a folder, unless a program runs in it: the next launch looks again. Never rejects. */
export async function removeUnused(folder: string): Promise<void> {
  const doomed = `${folder}-removed`
  try {
    await rename(folder, doomed)
    await rm(doomed, { recursive: true, force: true, maxRetries: 3, retryDelay: 100 })
  } catch {
    // In use, or gone meanwhile.
  }
}
