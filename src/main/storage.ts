import { appendFile, lstat, readdir, realpath, rm } from 'node:fs/promises'
import { join } from 'node:path'
import type { TempAutoCleanDays } from '@shared/config'
import {
  STORAGE_FOLDER_IDS,
  type StorageFolderId,
  type StorageFolderUsage,
  type StorageOpenResult,
  type StorageOpenTarget,
  type StorageSummary
} from '@shared/ipc'
import { isInside, tempFileFolders, type AppPaths } from './paths'

/**
 * The Storage & data section's MAIN side: how much room each of the app's
 * folders takes, opening one of them, and the automatic temp clean-up. Pure over a data root
 * and its seams, so a unit test drives it against a temp root.
 *
 * The walk is async and bounded, and it never follows a link: a symbolic link or a junction
 * inside the root is not counted, and a listed folder that is itself a link is measured only
 * when it resolves inside the root. Nothing here reads a path from the renderer.
 */

/** The walk's bounds. Past either, the folder's numbers are a floor and `truncated` says so. */
export interface StorageWalkLimits {
  readonly maxEntries: number
  readonly maxDepth: number
}

export const STORAGE_WALK_LIMITS: StorageWalkLimits = { maxEntries: 200_000, maxDepth: 24 }

/** Entries stat-ed at once while walking one directory. */
const STAT_BATCH = 64

const DAY_MS = 24 * 60 * 60 * 1000

/** How a listed folder is measured, and what "Open" shows for it. */
interface FolderSpec {
  readonly open: string
  readonly measure: { readonly kind: 'dir'; readonly dir: string } | { readonly kind: 'files'; readonly files: readonly string[] }
}

/** A SQLite file and the journal files beside it. */
function withJournals(file: string): readonly string[] {
  return [file, `${file}-wal`, `${file}-shm`, `${file}-journal`]
}

/** Every listed folder, resolved under one data root. */
export function storageFolderSpecs(paths: AppPaths): Record<StorageFolderId, FolderSpec> {
  const dir = (path: string): FolderSpec => ({ open: path, measure: { kind: 'dir', dir: path } })
  return {
    temp_images: dir(paths.tempImagesDir),
    temp_videos: dir(paths.tempVideosDir),
    database: {
      open: paths.dataDir,
      measure: {
        kind: 'files',
        files: [
          ...withJournals(paths.databaseFile),
          paths.configFile,
          paths.systemPromptsFile,
          paths.systemPromptUsageFile,
          paths.promptFavoritesFile
        ]
      }
    }
  }
}

interface Usage {
  bytes: number
  files: number
  truncated: boolean
}

/** The real path of `path`, or `null` when it does not exist or cannot be resolved. */
async function realPathOrNull(path: string): Promise<string | null> {
  try {
    return await realpath(path)
  } catch {
    return null
  }
}

/**
 * True when `dir` exists, is a directory, and is not a link that leads out of `root`. A listed
 * folder that is a link (or a junction) is followed only when its target is inside the root.
 */
async function measurableDirectory(dir: string, realRoot: string): Promise<boolean> {
  let info
  try {
    info = await lstat(dir)
  } catch {
    return false
  }
  if (info.isSymbolicLink()) {
    const target = await realPathOrNull(dir)
    if (target === null || !isInside(realRoot, target)) return false
    try {
      return (await lstat(target)).isDirectory()
    } catch {
      return false
    }
  }
  return info.isDirectory()
}

/** Sizes one directory tree without following any link inside it. */
async function measureDirectory(dir: string, realRoot: string, limits: StorageWalkLimits): Promise<Usage> {
  const usage: Usage = { bytes: 0, files: 0, truncated: false }
  if (!(await measurableDirectory(dir, realRoot))) return usage
  let seen = 0
  const stack: { path: string; depth: number }[] = [{ path: dir, depth: 0 }]
  while (stack.length > 0) {
    const current = stack.pop()
    if (current === undefined) break
    let names: string[]
    try {
      names = await readdir(current.path)
    } catch {
      continue
    }
    for (let start = 0; start < names.length; start += STAT_BATCH) {
      const batch = names.slice(start, start + STAT_BATCH)
      if (seen + batch.length > limits.maxEntries) {
        usage.truncated = true
        return usage
      }
      seen += batch.length
      const infos = await Promise.all(
        batch.map(async (name) => {
          const path = join(current.path, name)
          try {
            return { path, info: await lstat(path) }
          } catch {
            return null
          }
        })
      )
      for (const entry of infos) {
        if (entry === null) continue
        // A link (a junction reads as one) is never followed, and never counted.
        if (entry.info.isSymbolicLink()) continue
        if (entry.info.isDirectory()) {
          if (current.depth + 1 > limits.maxDepth) usage.truncated = true
          else stack.push({ path: entry.path, depth: current.depth + 1 })
        } else if (entry.info.isFile()) {
          usage.bytes += entry.info.size
          usage.files += 1
        }
      }
    }
  }
  return usage
}

/** Sizes a fixed set of files, each counted only when it is a plain file. */
async function measureFiles(files: readonly string[]): Promise<Usage> {
  const usage: Usage = { bytes: 0, files: 0, truncated: false }
  for (const file of files) {
    try {
      const info = await lstat(file)
      if (info.isFile()) {
        usage.bytes += info.size
        usage.files += 1
      }
    } catch {
      // Not there: it adds nothing.
    }
  }
  return usage
}

/** The data root's path and every listed folder's size and file count. A missing folder is 0. */
export async function storageSummary(
  paths: AppPaths,
  limits: StorageWalkLimits = STORAGE_WALK_LIMITS
): Promise<StorageSummary> {
  const specs = storageFolderSpecs(paths)
  const realRoot = (await realPathOrNull(paths.root)) ?? paths.root
  const folders = await Promise.all(
    STORAGE_FOLDER_IDS.map(async (id): Promise<StorageFolderUsage> => {
      const { measure } = specs[id]
      const usage =
        measure.kind === 'dir' ? await measureDirectory(measure.dir, realRoot, limits) : await measureFiles(measure.files)
      return { id, ...usage }
    })
  )
  return { root: paths.root, folders }
}

/**
 * The one way a folder is opened: Electron's `shell.openPath`, which resolves with an error
 * message, empty on success. Injected, so a test sees every path that would be opened.
 */
export type OpenFolder = (path: string) => Promise<string>

/** The file the recording opener writes under an overridden data root. */
export const OPEN_FOLDER_RECORD_FILE = 'open-folder-requests.jsonl'

/**
 * How this launch opens a folder. Under `APA_APP_DATA_ROOT` (every e2e launch)
 * nothing opens: each request is recorded, one JSON line, into that root's
 * `open-folder-requests.jsonl`, as a notification is recorded instead of shown. Otherwise it is
 * `openPath`, Electron's `shell.openPath`.
 */
export function createFolderOpener(openPath: OpenFolder, env: NodeJS.ProcessEnv = process.env): OpenFolder {
  const root = env['APA_APP_DATA_ROOT']
  if (typeof root !== 'string' || root.trim().length === 0) return openPath
  const file = join(root, OPEN_FOLDER_RECORD_FILE)
  return async (path) => {
    try {
      await appendFile(file, `${JSON.stringify({ path })}\n`, 'utf8')
    } catch {
      // A test's record only; the app goes on without it.
    }
    return ''
  }
}

/**
 * Opens a listed folder, or the root, in Explorer. The path is MAIN's own, from the fixed list,
 * and it is opened only when both it and its real path are inside the data root: nothing
 * outside the root is ever handed to the opener, a link included.
 */
export async function openStorageFolder(
  paths: AppPaths,
  target: StorageOpenTarget,
  open: OpenFolder
): Promise<StorageOpenResult> {
  const folder = target === 'root' ? paths.root : storageFolderSpecs(paths)[target].open
  if (!isInside(paths.root, folder)) throw new Error('Refusing to open a folder outside the data root')
  const realFolder = await realPathOrNull(folder)
  if (realFolder === null) return { opened: false, error: 'missing' }
  const realRoot = (await realPathOrNull(paths.root)) ?? paths.root
  if (!isInside(realRoot, realFolder)) throw new Error('Refusing to open a folder outside the data root')
  const error = await open(folder)
  return error.length === 0 ? { opened: true, error: null } : { opened: false, error: 'failed' }
}

/**
 * Deletes the plain files in the temp folders ("Delete Temporary Files"' own list) whose last
 * change is more than `days` days before `now`. Links and folders are left alone, and so is
 * every other folder of the root. `0` deletes nothing. A file that cannot be deleted (open in
 * another program) is skipped. Resolves with the number deleted.
 */
export async function deleteOldTempFiles(
  paths: Pick<AppPaths, 'tempImagesDir' | 'tempVideosDir'>,
  days: TempAutoCleanDays,
  now: number
): Promise<number> {
  if (days <= 0) return 0
  const cutoff = now - days * DAY_MS
  let count = 0
  for (const dir of tempFileFolders(paths)) {
    let entries
    try {
      entries = await readdir(dir, { withFileTypes: true })
    } catch {
      continue
    }
    for (const entry of entries) {
      if (!entry.isFile()) continue
      const file = join(dir, entry.name)
      try {
        const info = await lstat(file)
        if (!info.isFile() || info.mtimeMs >= cutoff) continue
        await rm(file)
        count += 1
      } catch {
        // In use, or gone already: the next run tries again.
      }
    }
  }
  return count
}

export interface TempAutoCleanOptions {
  /** `temp_auto_clean_days`, read at every check. */
  readonly days: () => TempAutoCleanDays
  readonly clean: (days: TempAutoCleanDays, now: number) => Promise<number>
  readonly now?: () => number
  /** How often the running app checks whether a day has passed. */
  readonly checkEveryMs?: number
}

/**
 * The automatic temp clean-up's schedule: once at launch (after startup work, which the caller
 * decides) and then at most once a day while the app runs. A setting of `0` runs nothing; a
 * setting switched on later is picked up by the next check. Runs never overlap.
 */
export class TempAutoClean {
  private readonly options: TempAutoCleanOptions
  private lastRun: number | null = null
  private running: Promise<number | null> | null = null
  private timer: ReturnType<typeof setInterval> | null = null

  constructor(options: TempAutoCleanOptions) {
    this.options = options
  }

  /** Runs the clean-up when it is on and a day has passed since the last run; else `null`. */
  tick(): Promise<number | null> {
    if (this.running !== null) return this.running
    const days = this.options.days()
    if (days <= 0) return Promise.resolve(null)
    const now = (this.options.now ?? Date.now)()
    if (this.lastRun !== null && now - this.lastRun < DAY_MS) return Promise.resolve(null)
    this.lastRun = now
    const run = this.options
      .clean(days, now)
      .catch(() => 0)
      .finally(() => {
        this.running = null
      })
    this.running = run
    return run
  }

  /** The launch run, then a check every hour (by default) for the next day's. */
  start(): void {
    if (this.timer !== null) return
    void this.tick()
    this.timer = setInterval(() => void this.tick(), this.options.checkEveryMs ?? 60 * 60 * 1000)
    this.timer.unref?.()
  }

  stop(): void {
    if (this.timer !== null) clearInterval(this.timer)
    this.timer = null
  }
}
