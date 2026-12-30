import { create } from 'zustand'
import type { StorageSummary } from '@shared/ipc'

/**
 * The Storage & data section's numbers: MAIN's summary of the data root and its
 * folders. The section's rows share it, so the location and the usage table come from one walk.
 * `refresh` joins a walk already in flight; a walk that fails keeps the last numbers shown.
 */
export interface StorageState {
  /** `null` until MAIN has answered once. */
  summary: StorageSummary | null
  loading: boolean
  /** The last walk failed; cleared by the next answer. */
  failed: boolean
  refresh: () => Promise<void>
}

let inFlight: Promise<void> | null = null

export const useStorageStore = create<StorageState>((set) => ({
  summary: null,
  loading: false,
  failed: false,
  refresh: () => {
    if (inFlight !== null) return inFlight
    set({ loading: true })
    const run = window.api.storage
      .summary()
      .then(
        (summary) => set({ summary, loading: false, failed: false }),
        () => set({ loading: false, failed: true })
      )
      .finally(() => {
        inFlight = null
      })
    inFlight = run
    return run
  }
}))
