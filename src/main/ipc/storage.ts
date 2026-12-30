import { basename } from 'node:path'
import { shell } from 'electron'
import { redactConfig } from '@shared/config'
import {
  IPC,
  settingsExportResultSchema,
  settingsImportApplySchema,
  settingsImportPreviewSchema,
  settingsImportResultSchema,
  settingsResetResultSchema,
  storageChooseSaveFolderResultSchema,
  storageOpenResultSchema,
  storageOpenTargetSchema,
  storageSummarySchema,
  type SettingsExportResult,
  type SettingsImportPreview
} from '@shared/ipc'
import { countBySection } from '@shared/settings-file'
import { isExistingDirectory, saveDialogDefaultPath, saveFolderDefaultPath } from '../save-folder'
import { SettingsBackup } from '../settings-backup'
import { openStorageFolder, storageSummary } from '../storage'
import { broadcastConfig } from './config'
import type { IpcContext } from './context'
import { handle, voidSchema, windowFor } from './handle'
import { showOpenDialog, showSaveDialog } from '../dialogs'

/**
 * The `storage` domain. Intent only: a folder id from the fixed list, never a
 * path. The sizes are walked in MAIN, async and bounded; a folder is opened only when it is
 * inside the data root; the default save folder is whatever MAIN's own folder dialog returned.
 * Clearing it is an ordinary config patch (`default_save_folder: null`).
 *
 * It adds the settings file: export and import go through MAIN's own save and open
 * dialogs, so the only path involved is one MAIN produced, and it never crosses the bridge. An
 * import is previewed first and applied only when the renderer echoes the preview's token back.
 */
export function registerStorage(ctx: IpcContext): void {
  const openFolder = ctx.openFolder ?? ((path: string): Promise<string> => shell.openPath(path))

  handle(IPC.storageSummary, voidSchema, storageSummarySchema, () => storageSummary(ctx.paths))

  handle(IPC.storageOpenFolder, storageOpenTargetSchema, storageOpenResultSchema, (target) =>
    openStorageFolder(ctx.paths, target, openFolder)
  )

  handle(IPC.storageChooseSaveFolder, voidSchema, storageChooseSaveFolderResultSchema, async (_input, event) => {
    const window = windowFor(event)
    const current = ctx.config.get().default_save_folder
    const options: Electron.OpenDialogOptions = {
      title: 'Choose the default save folder',
      buttonLabel: 'Choose folder',
      properties: ['openDirectory', 'createDirectory'],
      ...(current !== null && isExistingDirectory(current) ? { defaultPath: current } : {})
    }
    const picked = await showOpenDialog(window, options)
    const folder = picked.filePaths[0]
    if (picked.canceled || folder === undefined) return { folder: current, changed: false }
    broadcastConfig(
      ctx.config.mutate((draft) => {
        draft.default_save_folder = folder
      })
    )
    return { folder, changed: true }
  })

  registerSettingsBackup(ctx)
}

function registerSettingsBackup(ctx: IpcContext): void {
  const backup = new SettingsBackup(ctx.config, ctx.appVersion)

  handle(IPC.storageExportSettings, voidSchema, settingsExportResultSchema, async (_input, event): Promise<SettingsExportResult> => {
    const window = windowFor(event)
    const options: Electron.SaveDialogOptions = {
      title: 'Export settings',
      buttonLabel: 'Export',
      defaultPath: saveDialogDefaultPath(backup.suggestedFileName(), ctx.config.get().default_save_folder),
      filters: [{ name: 'Settings file', extensions: ['json'] }]
    }
    const picked = await showSaveDialog(window, options)
    const target = picked.filePath
    if (picked.canceled || target === undefined || target.length === 0) return { status: 'cancelled', fileName: null }
    await backup.exportTo(target)
    return { status: 'saved', fileName: basename(target) }
  })

  handle(IPC.storagePreviewSettingsImport, voidSchema, settingsImportPreviewSchema, async (_input, event): Promise<SettingsImportPreview> => {
    const window = windowFor(event)
    const folder = saveFolderDefaultPath(ctx.config.get().default_save_folder)
    const options: Electron.OpenDialogOptions = {
      title: 'Import settings',
      buttonLabel: 'Import',
      properties: ['openFile'],
      filters: [{ name: 'Settings file', extensions: ['json'] }],
      ...(folder !== undefined ? { defaultPath: folder } : {})
    }
    const picked = await showOpenDialog(window, options)
    const source = picked.filePaths[0]
    if (picked.canceled || source === undefined) {
      backup.discard()
      return { status: 'cancelled' }
    }
    const preview = await backup.preview(source)
    if (preview.status === 'refused') return preview
    return {
      status: 'ready',
      token: preview.token,
      fileName: preview.fileName,
      appVersion: preview.appVersion,
      exportedAt: preview.exportedAt,
      total: preview.plan.differences.length,
      sections: countBySection(preview.plan.differences),
      skippedProviders: [...preview.plan.skippedProviders],
      ignored: preview.plan.ignored.length,
      warnings: [...preview.plan.warnings],
      appearance: preview.appearance
    }
  })

  handle(IPC.storageApplySettingsImport, settingsImportApplySchema, settingsImportResultSchema, ({ token }) => {
    const result = backup.apply(token)
    if (result.status === 'expired') return result
    broadcastConfig(result.config)
    return { status: 'applied', changed: result.changed, config: redactConfig(result.config) }
  })

  handle(IPC.storageDiscardSettingsImport, voidSchema, voidSchema, () => {
    backup.discard()
  })

  handle(IPC.storageResetSettings, voidSchema, settingsResetResultSchema, () => {
    const result = backup.reset()
    broadcastConfig(result.config)
    return { changed: result.changed, config: redactConfig(result.config) }
  })
}
