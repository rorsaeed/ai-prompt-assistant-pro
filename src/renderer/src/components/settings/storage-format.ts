import type { StorageFolderId } from '@shared/ipc'

/**
 * The Storage & data section's words and numbers. Pure, so a test holds them.
 * Numerals follow the locale (`Intl.NumberFormat`); the unit stays the app's English one.
 */

export const STORAGE_FOLDER_LABELS: Record<StorageFolderId, string> = {
  temp_images: 'Temporary images',
  temp_videos: 'Temporary videos',
  database: 'Conversations and settings'
}

/** A size in bytes as a person reads it: `0 B`, `512 B`, `1.5 KB`, `12 MB`, `3.4 GB` (shared with MAIN's sentences). */
export { formatStorageBytes } from '@shared/storage-bytes'

/** A count of files, grouped as the locale groups numbers. */
export function formatStorageCount(count: number, locale?: string): string {
  return new Intl.NumberFormat(locale).format(count)
}
