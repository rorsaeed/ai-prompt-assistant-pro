import { app } from 'electron'
import { mkdirSync } from 'node:fs'
import { join } from 'node:path'
import { isInside } from './path-inside'

/**
 * Filesystem roots. All user data lives under **Documents**, in `<Documents>/ai_prompt_writer`.
 *
 * `APA_APP_DATA_ROOT` redirects the whole tree. It is read only from the environment, never from
 * the renderer: the tests point it at a fresh temporary folder, so none touches a real installation.
 *
 * Built-in AI's program and models are not here: they are large, belong to this computer and live
 * under `%LOCALAPPDATA%` (`local-enhancer.ts`).
 */
export interface AppPaths {
  root: string
  dataDir: string
  tempImagesDir: string
  tempVideosDir: string
  /** Scratch space for FFmpeg: the downloaded archive and its extraction folder. Disposable. */
  mediaToolsDir: string
  /** Where the downloaded `ffmpeg.exe` is kept. */
  appSupportDir: string
  databaseFile: string
  configFile: string
  systemPromptsFile: string
  systemPromptUsageFile: string
  /** The starred prompts of the Prompts tab. */
  promptFavoritesFile: string
}

/** The app's own data folder under Documents. */
export const APP_DATA_FOLDER = 'ai_prompt_writer'

/**
 * Pure, so the resolution is testable without Electron. `documentsDir` is a **thunk** and must stay
 * one: `app.getPath` is unavailable under vitest, and an overridden root never needs it.
 */
export function resolveAppDataRoot(env: NodeJS.ProcessEnv, documentsDir: () => string): string {
  const override = env['APA_APP_DATA_ROOT']
  return override !== undefined && override.length > 0 ? override : join(documentsDir(), APP_DATA_FOLDER)
}

/** Pure: the whole layout below a root. */
export function pathsForRoot(root: string): AppPaths {
  const dataDir = join(root, 'data')
  return {
    root,
    dataDir,
    tempImagesDir: join(root, 'temp_images'),
    tempVideosDir: join(root, 'temp_videos'),
    mediaToolsDir: join(root, 'media_tools'),
    appSupportDir: join(dataDir, 'support'),
    databaseFile: join(dataDir, 'conversations.db'),
    configFile: join(dataDir, 'config.json'),
    systemPromptsFile: join(dataDir, 'system_prompts.json'),
    systemPromptUsageFile: join(dataDir, 'system_prompt_usage.json'),
    promptFavoritesFile: join(dataDir, 'prompt_favorites.json')
  }
}

let cached: string | null = null

export function appPaths(): AppPaths {
  cached ??= resolveAppDataRoot(process.env, () => app.getPath('documents'))
  return pathsForRoot(cached)
}

export function ensureDirectories(paths: AppPaths): void {
  for (const dir of [
    paths.dataDir,
    paths.tempImagesDir,
    paths.tempVideosDir,
    paths.mediaToolsDir,
    paths.appSupportDir
  ]) {
    mkdirSync(dir, { recursive: true })
  }
}

export { isInside }

/**
 * The folders "Delete Temporary Files" empties, and the only folders the automatic clean-up touches.
 * One list, so the two cannot drift.
 */
export function tempFileFolders(paths: Pick<AppPaths, 'tempImagesDir' | 'tempVideosDir'>): readonly string[] {
  return [paths.tempImagesDir, paths.tempVideosDir]
}
