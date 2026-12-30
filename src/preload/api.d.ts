import type { AppBridge } from './index'

declare global {
  interface Window {
    /** The single preload bridge. See src/preload/index.ts for the allow-list. */
    api: AppBridge
  }
}

export {}
