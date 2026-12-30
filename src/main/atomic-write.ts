import { closeSync, fsyncSync, openSync, renameSync, rmSync, writeSync } from 'node:fs'
import { open, rename, rm } from 'node:fs/promises'

/**
 * The waits between the attempts of one rename, about a second in all.
 *
 * Windows refuses to rename over a file another process holds open (an antivirus scan, an
 * indexer, a backup), with `EPERM`, `EACCES` or `EBUSY`, and such a hold is usually over
 * in milliseconds. So a refused rename is tried again for about a second before the save
 * gives up.
 *
 * The target is never deleted to make room. These
 * writers used to fall back to deleting it and renaming again, but in Electron's MAIN deleting a
 * held file only marks it for deletion: the name stays taken, the rename after the delete is
 * refused as well, and once the other process lets go the file is gone. A `config.json` lost
 * that way took every API key and setting with it. Now a save that is still refused after the
 * waits fails and keeps the old file whole: losing one save is better than losing the file.
 */
export const RENAME_RETRY_DELAYS_MS: readonly number[] = [10, 20, 40, 80, 150, 200, 250, 250]

const isHeldFileRefusal = (error: unknown): boolean =>
  error instanceof Error &&
  'code' in error &&
  (error.code === 'EPERM' || error.code === 'EACCES' || error.code === 'EBUSY')

/** Blocks the thread for `ms`: the synchronous writer has no event loop turn to wait in. */
const pauseSync = (ms: number): void => {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms)
}

function renameWaitingSync(from: string, to: string): void {
  for (const delay of RENAME_RETRY_DELAYS_MS) {
    try {
      renameSync(from, to)
      return
    } catch (error) {
      if (!isHeldFileRefusal(error)) throw error
      pauseSync(delay)
    }
  }
  renameSync(from, to)
}

async function renameWaiting(from: string, to: string): Promise<void> {
  for (const delay of RENAME_RETRY_DELAYS_MS) {
    try {
      await rename(from, to)
      return
    } catch (error) {
      if (!isHeldFileRefusal(error)) throw error
      await new Promise((resolve) => setTimeout(resolve, delay))
    }
  }
  await rename(from, to)
}

/**
 * Write `contents` to `targetPath` without ever leaving a half-written file
 * behind: flush a sibling temp file, fsync it, then publish it with a rename.
 *
 * A refused rename is tried again for about a second (`RENAME_RETRY_DELAYS_MS`). If it is
 * still refused, the temp file is removed, the target is left exactly as it was, and the
 * rename's error is thrown: the target is never deleted to make room (see the constant).
 */
export async function writeFileAtomically(
  targetPath: string,
  contents: string | Uint8Array
): Promise<void> {
  const tempPath = `${targetPath}.tmp`
  const handle = await open(tempPath, 'w')
  try {
    await handle.writeFile(contents, 'utf8')
    await handle.sync()
  } finally {
    await handle.close()
  }

  try {
    await renameWaiting(tempPath, targetPath)
  } catch (error) {
    await rm(tempPath, { force: true }).catch(() => undefined)
    throw error
  }
}

/**
 * The synchronous twin, for `config.json` (`saveConfig`).
 *
 * `ConfigStore` saves synchronously, and its file holds every API key and every setting
 * with no other copy. Written in place, a crash or a power cut in the middle of the write
 * leaves a truncated file, which the next start can only move aside and replace with
 * defaults. Written to a sibling and renamed, the file on disk is always a whole one: the
 * old or the new.
 *
 * If the temp file cannot be written, or the rename is still refused after the waits, the
 * target is not touched and the error is thrown.
 */
export function writeFileAtomicallySync(targetPath: string, contents: string): void {
  const tempPath = `${targetPath}.tmp`
  const descriptor = openSync(tempPath, 'w')
  try {
    writeSync(descriptor, contents, null, 'utf8')
    fsyncSync(descriptor)
  } finally {
    closeSync(descriptor)
  }

  try {
    renameWaitingSync(tempPath, targetPath)
  } catch (error) {
    try {
      rmSync(tempPath, { force: true })
    } catch {
      // The temp file is only a leftover; the next save writes over it.
    }
    throw error
  }
}
