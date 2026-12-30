import { statfs } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'

export interface DriveSpace {
  /** Bytes a user may still write on the drive. */
  readonly free: number
  /** The drive's whole size. */
  readonly total: number
}

/**
 * The room of the drive holding `folder`, through `statfs` of the nearest folder that exists (the model folder may
 * not exist before the first download); null when the drive does not answer.
 */
export async function driveSpace(folder: string): Promise<DriveSpace | null> {
  let path = resolve(folder)
  for (;;) {
    try {
      const stats = await statfs(path)
      const free = Number(stats.bavail) * Number(stats.bsize)
      const total = Number(stats.blocks) * Number(stats.bsize)
      if (!Number.isFinite(free) || !Number.isFinite(total) || free < 0) return null
      return { free: Math.floor(free), total: Math.floor(total) }
    } catch (error) {
      const parent = dirname(path)
      // Only a folder that is not there yet is walked up from; any other refusal means the drive did not answer.
      if (parent === path || !isMissing(error)) return null
      path = parent
    }
  }
}

function isMissing(error: unknown): boolean {
  return typeof error === 'object' && error !== null && 'code' in error && (error.code === 'ENOENT' || error.code === 'ENOTDIR')
}
