
import { APP_CHANNELS } from './app'
import { BULK_ANALYSIS_CHANNELS } from './bulk-analysis'
import { CONFIG_CHANNELS } from './config'
import { CONVERSATION_CHANNELS } from './conversations'
import { FILE_CHANNELS } from './files'
import { FOLDER_CHANNELS } from './folders'
import { LOCAL_ENHANCER_CHANNELS } from './local-enhancer'
import { PROMPT_LIBRARY_CHANNELS } from './prompt-library'
import { PROVIDER_CHANNELS } from './providers'
import { SHELL_CHANNELS } from './shell'
import { STORAGE_CHANNELS } from './storage'
import { SVG_STUDIO_CHANNELS } from './svg-studio'
import { SYSTEM_PROMPT_CHANNELS } from './system-prompts'
import { UNIVERSAL_PROMPT_CHANNELS } from './universal-prompts'
import { WINDOW_CHANNELS } from './window'
export * from './app'
export * from './bulk-analysis'
export * from './config'
export * from './conversations'
export * from './files'
export * from './folders'
export * from './local-enhancer'
export * from './prompt-library'
export * from './providers'
export * from './shell'
export * from './storage'
export * from './svg-studio'
export * from './system-prompts'
export * from './universal-prompts'
export * from './window'

/**
 * The complete IPC allow-list. named domain methods only —
 * no generic invoke, no raw SQL channel, no arbitrary-URL fetch. Every entry
 * carries the Zod schema used to validate its input in MAIN and its output
 * before it reaches the renderer.
 */

export const IPC = {
  ...WINDOW_CHANNELS,
  ...APP_CHANNELS,
  ...BULK_ANALYSIS_CHANNELS,
  ...CONFIG_CHANNELS,
  ...CONVERSATION_CHANNELS,
  ...FOLDER_CHANNELS,
  ...SYSTEM_PROMPT_CHANNELS,
  ...FILE_CHANNELS,
  ...PROVIDER_CHANNELS,
  ...SVG_STUDIO_CHANNELS,
  ...LOCAL_ENHANCER_CHANNELS,
  ...UNIVERSAL_PROMPT_CHANNELS,
  ...PROMPT_LIBRARY_CHANNELS,
  ...SHELL_CHANNELS,
  ...STORAGE_CHANNELS,
} as const
