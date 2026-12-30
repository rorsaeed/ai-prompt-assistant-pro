import type { WorkNotifierPort } from '../work-notifier'
import type { Database as Db } from 'better-sqlite3'
import type { ConfigStore } from '../config-store'
import type { FileService } from '../files'
import type { AppPaths } from '../paths'
import type { ChatRepository } from '../repositories'
import type { SystemPromptStore } from '../system-prompts'
import type { UniversalPromptStore } from '../universal-prompts'
import type { FfmpegService } from '../ffmpeg'
import type { LocalEnhancerRuntime } from '../local-enhancer'
import type { SvgExportService } from '../svg-export'
import type { PromptLibraryMediaService } from '../prompt-library-media'
import type { PromptFavoritesStore } from '../prompt-favorites'

/** Everything the domain handlers are allowed to reach. */
export interface IpcContext {
  config: ConfigStore
  db: Db
  chats: ChatRepository
  prompts: SystemPromptStore
  universalPrompts: UniversalPromptStore
  promptFavorites: PromptFavoritesStore
  promptLibraryMedia: PromptLibraryMediaService
  files: FileService
  ffmpeg: FfmpegService
  svgExports: SvgExportService
  localEnhancer: LocalEnhancerRuntime
  paths: AppPaths
  appVersion: string
  /** Same hook for the SVG provider paths. */
  svgFetch?: typeof fetch
  /**
   * How the `storage` domain opens a folder (`shell.openPath` by default). A test
   * injects one to see every path that would be opened.
   */
  openFolder?: (path: string) => Promise<string>
  /** How a repository's page is opened in the browser (`shell.openExternal` by default, in a real launch only). */
  openPage?: (url: string) => Promise<void>
  /**
   * Told when long work finishes, so it can show a notification while the window
   * is in the background. Absent on a bench that does not wire one: nothing is told.
   */
  notifier?: WorkNotifierPort & { test(): { shown: boolean } }
}

