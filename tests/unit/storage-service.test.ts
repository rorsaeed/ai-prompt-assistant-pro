import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { STORAGE_FOLDER_IDS, storageOpenTargetSchema, type StorageSummary } from '@shared/ipc'
import { isInside, pathsForRoot, resolveAppDataRoot, type AppPaths } from '../../src/main/paths'
import {
  OPEN_FOLDER_RECORD_FILE,
  TempAutoClean,
  createFolderOpener,
  deleteOldTempFiles,
  openStorageFolder,
  storageFolderSpecs,
  storageSummary
} from '../../src/main/storage'

vi.mock('electron', () => ({
  dialog: { showSaveDialog: vi.fn(), showOpenDialog: vi.fn() },
  shell: { showItemInFolder: vi.fn(), openPath: vi.fn() }
}))

const { FileService } = await import('../../src/main/files')

/**
 * the Storage & data section's MAIN side against a temp data root — the sizes and
 * counts, links never followed out of the root, a folder opened only inside the root, and the
 * automatic temp clean-up touching exactly the folders "Delete Temporary Files" empties.
 */

const DAY = 24 * 60 * 60 * 1000

let base: string
let root: string
let outside: string
let paths: AppPaths

function write(path: string, bytes: number): void {
  mkdirSync(join(path, '..'), { recursive: true })
  writeFileSync(path, Buffer.alloc(bytes, 1))
}

function usage(summary: StorageSummary, id: string): { bytes: number; files: number; truncated: boolean } {
  const folder = summary.folders.find((candidate) => candidate.id === id)
  if (folder === undefined) throw new Error(`no ${id}`)
  return { bytes: folder.bytes, files: folder.files, truncated: folder.truncated }
}

/** A directory link: a junction on Windows (no privilege needed), a symbolic link elsewhere. */
function linkDirectory(target: string, link: string): void {
  symlinkSync(target, link, process.platform === 'win32' ? 'junction' : 'dir')
}

beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'apa-storage-'))
  root = join(base, 'root')
  outside = join(base, 'outside')
  mkdirSync(root, { recursive: true })
  mkdirSync(outside, { recursive: true })
  paths = pathsForRoot(root)
})

afterEach(() => {
  rmSync(base, { recursive: true, force: true })
})

describe('storageSummary', () => {
  it('reports the root and every listed folder, in order', async () => {
    const summary = await storageSummary(paths)
    expect(summary.root).toBe(root)
    expect(summary.folders.map((folder) => folder.id)).toEqual([...STORAGE_FOLDER_IDS])
  })

  it('sums sizes and counts files, nested folders included', async () => {
    write(join(paths.tempImagesDir, 'a.png'), 100)
    write(join(paths.tempImagesDir, 'b.png'), 250)
    write(join(paths.tempImagesDir, 'sub', 'deeper', 'c.png'), 50)
    write(join(paths.tempVideosDir, 'clip.mp4'), 4096)
    const summary = await storageSummary(paths)
    expect(usage(summary, 'temp_images')).toEqual({ bytes: 400, files: 3, truncated: false })
    expect(usage(summary, 'temp_videos')).toEqual({ bytes: 4096, files: 1, truncated: false })
  })

  it('reads a missing folder as 0', async () => {
    expect(existsSync(paths.tempImagesDir)).toBe(false)
    const summary = await storageSummary(paths)
    for (const id of STORAGE_FOLDER_IDS) expect(usage(summary, id)).toEqual({ bytes: 0, files: 0, truncated: false })
  })

  it('counts only the database and settings files under data/, not the folders beside them', async () => {
    write(paths.databaseFile, 1000)
    write(`${paths.databaseFile}-wal`, 24)
    write(paths.configFile, 3)
    write(paths.promptFavoritesFile, 5)
    write(join(paths.appSupportDir, 'support.bin'), 7)
    const summary = await storageSummary(paths)
    expect(usage(summary, 'database')).toEqual({ bytes: 1032, files: 4, truncated: false })
  })

  it('never follows a link inside a folder out of the root', async () => {
    write(join(outside, 'huge.bin'), 50_000)
    write(join(paths.tempImagesDir, 'own.png'), 10)
    linkDirectory(outside, join(paths.tempImagesDir, 'linked'))
    const summary = await storageSummary(paths)
    expect(usage(summary, 'temp_images')).toEqual({ bytes: 10, files: 1, truncated: false })
  })

  it('reads a listed folder that is itself a link out of the root as 0', async () => {
    write(join(outside, 'huge.bin'), 50_000)
    linkDirectory(outside, paths.tempImagesDir)
    const summary = await storageSummary(paths)
    expect(usage(summary, 'temp_images')).toEqual({ bytes: 0, files: 0, truncated: false })
  })

  it('stops at its bounds and says so', async () => {
    for (let i = 0; i < 5; i += 1) write(join(paths.tempImagesDir, `f${i}.png`), 1)
    write(join(paths.tempVideosDir, 'a', 'b', 'c', 'deep.mp4'), 1)
    const summary = await storageSummary(paths, { maxEntries: 3, maxDepth: 1 })
    expect(usage(summary, 'temp_images').truncated).toBe(true)
    expect(usage(summary, 'temp_videos')).toEqual({ bytes: 0, files: 0, truncated: true })
  })
})

describe('openStorageFolder', () => {
  it('refuses an unknown id at the schema, before anything resolves a path', () => {
    for (const bad of ['../', 'C:\\Windows', 'data', '', 'generated_image', 42, null]) {
      expect(storageOpenTargetSchema.safeParse(bad).success).toBe(false)
    }
    expect(storageOpenTargetSchema.safeParse('root').success).toBe(true)
    for (const id of STORAGE_FOLDER_IDS) expect(storageOpenTargetSchema.safeParse(id).success).toBe(true)
  })

  it('hands the seam only paths inside the data root, for the root and every folder', async () => {
    for (const id of STORAGE_FOLDER_IDS) mkdirSync(storageFolderSpecs(paths)[id].open, { recursive: true })
    const opened: string[] = []
    const open = vi.fn(async (path: string) => {
      opened.push(path)
      return ''
    })
    expect(await openStorageFolder(paths, 'root', open)).toEqual({ opened: true, error: null })
    for (const id of STORAGE_FOLDER_IDS) {
      expect(await openStorageFolder(paths, id, open)).toEqual({ opened: true, error: null })
    }
    expect(opened[0]).toBe(root)
    expect(opened).toContain(paths.dataDir)
    expect(opened).toContain(paths.tempImagesDir)
    for (const path of opened) expect(isInside(root, path)).toBe(true)
  })

  it('under APA_APP_DATA_ROOT opens nothing outside that root', async () => {
    const testPaths = pathsForRoot(resolveAppDataRoot({ APA_APP_DATA_ROOT: root }, () => join(base, 'Documents')))
    expect(testPaths.root).toBe(root)
    for (const id of STORAGE_FOLDER_IDS) mkdirSync(storageFolderSpecs(testPaths)[id].open, { recursive: true })
    // One folder made a link to a folder outside the root: it is refused, never opened.
    rmSync(testPaths.tempVideosDir, { recursive: true })
    linkDirectory(outside, testPaths.tempVideosDir)
    const opened: string[] = []
    const open = async (path: string): Promise<string> => {
      opened.push(path)
      return ''
    }
    for (const target of ['root', ...STORAGE_FOLDER_IDS] as const) {
      if (target === 'temp_videos') {
        await expect(openStorageFolder(testPaths, target, open)).rejects.toThrow(/outside the data root/)
      } else {
        await openStorageFolder(testPaths, target, open)
      }
    }
    expect(opened).toHaveLength(STORAGE_FOLDER_IDS.length)
    expect(opened).not.toContain(testPaths.tempVideosDir)
    for (const path of opened) expect(isInside(root, path)).toBe(true)
    expect(opened.some((path) => isInside(outside, path))).toBe(false)
  })

  it('reports a missing folder without calling the seam, and a failed open', async () => {
    const open = vi.fn(async () => '')
    expect(await openStorageFolder(paths, 'temp_images', open)).toEqual({ opened: false, error: 'missing' })
    expect(open).not.toHaveBeenCalled()
    mkdirSync(paths.tempImagesDir, { recursive: true })
    const failing = vi.fn(async () => 'No application is associated')
    expect(await openStorageFolder(paths, 'temp_images', failing)).toEqual({ opened: false, error: 'failed' })
  })
})

describe('deleteOldTempFiles', () => {
  const now = Date.UTC(2026, 11, 1, 12)

  function aged(path: string, days: number): void {
    write(path, 8)
    const when = new Date(now - days * DAY)
    utimesSync(path, when, when)
  }

  beforeEach(() => {
    aged(join(paths.tempImagesDir, 'old.png'), 10)
    aged(join(paths.tempImagesDir, 'new.png'), 2)
    aged(join(paths.tempVideosDir, 'old.mp4'), 40)
    aged(join(paths.tempVideosDir, 'new.mp4'), 0)
    aged(join(paths.tempImagesDir, 'nested', 'old-inside-folder.png'), 40)
    aged(join(paths.appSupportDir, 'old.json'), 40)
    aged(join(root, 'someone-elses.png'), 40)
  })

  it('deletes only old plain files in the two temp folders', async () => {
    expect(await deleteOldTempFiles(paths, 7, now)).toBe(2)
    expect(existsSync(join(paths.tempImagesDir, 'old.png'))).toBe(false)
    expect(existsSync(join(paths.tempVideosDir, 'old.mp4'))).toBe(false)
    expect(existsSync(join(paths.tempImagesDir, 'new.png'))).toBe(true)
    expect(existsSync(join(paths.tempVideosDir, 'new.mp4'))).toBe(true)
    expect(existsSync(join(paths.tempImagesDir, 'nested', 'old-inside-folder.png'))).toBe(true)
    expect(existsSync(join(paths.appSupportDir, 'old.json'))).toBe(true)
    expect(existsSync(join(root, 'someone-elses.png'))).toBe(true)
  })

  it('takes the age from the setting', async () => {
    expect(await deleteOldTempFiles(paths, 30, now)).toBe(1)
    expect(existsSync(join(paths.tempImagesDir, 'old.png'))).toBe(true)
    expect(await deleteOldTempFiles(paths, 1, now)).toBe(2)
    expect(existsSync(join(paths.tempImagesDir, 'new.png'))).toBe(false)
    expect(existsSync(join(paths.tempVideosDir, 'new.mp4'))).toBe(true)
  })

  it('does nothing at 0', async () => {
    expect(await deleteOldTempFiles(paths, 0, now)).toBe(0)
    expect(existsSync(join(paths.tempImagesDir, 'old.png'))).toBe(true)
  })

  it('keeps a file stored today from a source last modified long ago', async () => {
    const today = Date.now()
    const photo = join(outside, 'holiday.png')
    const clip = join(outside, 'holiday.mp4')
    for (const source of [photo, clip]) {
      write(source, 8)
      const when = new Date(today - 40 * DAY)
      utimesSync(source, when, when)
    }
    mkdirSync(paths.tempImagesDir, { recursive: true })
    mkdirSync(paths.tempVideosDir, { recursive: true })
    const files = new FileService(paths)
    const image = await files.storeImage(photo, 'holiday.png')
    const video = await files.storeVideo(clip, 'holiday.mp4')
    await deleteOldTempFiles(paths, 30, today)
    expect(existsSync(image.path)).toBe(true)
    expect(existsSync(video.path)).toBe(true)
  })

  it('does not follow a link in a temp folder', async () => {
    aged(join(outside, 'precious.png'), 400)
    linkDirectory(outside, join(paths.tempImagesDir, 'linked'))
    await deleteOldTempFiles(paths, 1, now)
    expect(existsSync(join(outside, 'precious.png'))).toBe(true)
  })
})

describe('TempAutoClean', () => {
  it('runs nothing while the setting is Never', async () => {
    const clean = vi.fn(async () => 0)
    const schedule = new TempAutoClean({ days: () => 0, clean, now: () => 0 })
    expect(await schedule.tick()).toBeNull()
    expect(clean).not.toHaveBeenCalled()
  })

  it('runs at most once a day, and picks up a setting switched on later', async () => {
    let now = 1_000_000
    let days: 0 | 1 | 7 | 30 = 0
    const clean = vi.fn(async () => 3)
    const schedule = new TempAutoClean({ days: () => days, clean, now: () => now })
    expect(await schedule.tick()).toBeNull()
    days = 7
    expect(await schedule.tick()).toBe(3)
    expect(clean).toHaveBeenLastCalledWith(7, now)
    now += DAY - 1
    expect(await schedule.tick()).toBeNull()
    now += 1
    expect(await schedule.tick()).toBe(3)
    expect(clean).toHaveBeenCalledTimes(2)
  })

  it('never overlaps two runs', async () => {
    let finish: (count: number) => void = () => undefined
    const clean = vi.fn(() => new Promise<number>((resolve) => (finish = resolve)))
    const schedule = new TempAutoClean({ days: () => 1, clean, now: () => 0 })
    const first = schedule.tick()
    const second = schedule.tick()
    finish(4)
    expect(await first).toBe(4)
    expect(await second).toBe(4)
    expect(clean).toHaveBeenCalledTimes(1)
  })

  it('starts with a launch run and checks again on its timer', async () => {
    vi.useFakeTimers()
    try {
      let now = 0
      const clean = vi.fn(async () => 0)
      const schedule = new TempAutoClean({ days: () => 1, clean, now: () => now, checkEveryMs: 1000 })
      schedule.start()
      await vi.advanceTimersByTimeAsync(0)
      expect(clean).toHaveBeenCalledTimes(1)
      await vi.advanceTimersByTimeAsync(5000)
      expect(clean).toHaveBeenCalledTimes(1)
      now = DAY
      await vi.advanceTimersByTimeAsync(1000)
      expect(clean).toHaveBeenCalledTimes(2)
      schedule.stop()
      now = 3 * DAY
      await vi.advanceTimersByTimeAsync(5000)
      expect(clean).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })
})

/**
 * the audit found MAIN handing every "Open" of the Storage section to
 * `shell.openPath`, test launches included, so a click in an e2e run opened a real Explorer
 * window. Under `APA_APP_DATA_ROOT` the request is recorded instead, as a notification is.
 */
describe('the folder opener', () => {
  it('records the folder under APA_APP_DATA_ROOT and never opens it', async () => {
    const real = vi.fn(async (_path: string) => '')
    const open = createFolderOpener(real, { APA_APP_DATA_ROOT: base })
    const folder = join(base, 'generated_images')
    expect(await open(folder)).toBe('')
    expect(await open(base)).toBe('')
    expect(real).not.toHaveBeenCalled()
    const lines = readFileSync(join(base, OPEN_FOLDER_RECORD_FILE), 'utf8').trim().split('\n')
    expect(lines.map((line) => JSON.parse(line) as unknown)).toEqual([{ path: folder }, { path: base }])
  })

  it('opens the folder with the real opener when the data root is not redirected', async () => {
    const real = vi.fn(async (_path: string) => '')
    const open = createFolderOpener(real, { APA_APP_DATA_ROOT: '  ' })
    await open(join(base, 'generated_images'))
    expect(real).toHaveBeenCalledWith(join(base, 'generated_images'))
    expect(existsSync(join(base, OPEN_FOLDER_RECORD_FILE))).toBe(false)
  })
})
