import type { IpcContext } from './context'
import { registerApp } from './app'
import { registerBulkAnalysis } from './bulk-analysis'
import { registerConfig } from './config'
import { registerConversations } from './conversations'
import { registerFiles } from './files'
import { registerFolders } from './folders'
import { cancelAllLocalEnhancerModelDownloads, registerLocalEnhancer, stopAllLocalEnhancerHubReads } from './local-enhancer'
import { registerPromptLibrary } from './prompt-library'
import { cancelAllChatRuns, registerProviders } from './providers'
import { registerShell } from './shell'
import { registerStorage } from './storage'
import { cancelAllSvgRuns, registerSvgStudio } from './svg-studio'
import { registerPrompts } from './system-prompts'
import { registerUniversalPrompts } from './universal-prompts'
import { registerWindow } from './window'

/**
 * The main process's IPC entry point, one module per domain under `./`.
 *
 * Every handler is registered through `./handle`'s wrapper, which is the single
 * place `ipcMain.handle` is called — named domain methods
 * only, Zod-validated in **both** directions, inputs before they reach a
 * privileged API and outputs before they reach the renderer.
 *
 * Adding a feature area means adding one `./<domain>.ts` exporting a
 * `register<Domain>(ctx)`, then one line in `registerIpc` below. A domain that
 * tracks cancellable work also exports a `cancelAll<Domain>Runs` and adds one
 * line to `cancelAllRuns`.
 */

export type { IpcContext } from './context'
export { startupTasksEnabled } from './app'

export function registerIpc(ctx: IpcContext): void {
  registerWindow()
  registerApp(ctx)
  registerBulkAnalysis(ctx)
  registerConfig(ctx)
  registerConversations(ctx)
  registerFolders(ctx)
  registerPrompts(ctx)
  registerSvgStudio(ctx)
  registerLocalEnhancer(ctx)
  registerUniversalPrompts(ctx)
  registerPromptLibrary(ctx)
  registerFiles(ctx)
  registerProviders(ctx)
  registerShell()
  registerStorage(ctx)
}

/**
 * Cancels every in-flight run. Called from the close interceptor.
 * Each domain swallows per step, so one failure cannot block the close.
 */
export function cancelAllRuns(): void {
  cancelAllChatRuns()
  cancelAllSvgRuns()
  // Built-in AI · Text's model-list downloads (not generations either; their parts stay).
  cancelAllLocalEnhancerModelDownloads()
  // And what its search of Hugging Face is still reading.
  stopAllLocalEnhancerHubReads()
}
