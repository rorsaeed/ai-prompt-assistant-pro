import { z } from 'zod'
import { SETTINGS_IMPORT_REFUSALS, settingsImportWarningSchema } from '../settings-file'
import { SETTINGS_SECTION_IDS } from '../settings-sections'
import { configPatchSchema, redactedConfigLikeSchema } from './config'

/**
 * The `storage` domain: where the app's data lives, how much room each of its
 * folders takes, opening one of them in Explorer, and choosing the folder every save dialog
 * starts in. It carries intent only: a folder id from the fixed list below, never a path. The
 * one path that crosses is the data root's, MAIN's to report, and the save folder MAIN's own
 * dialog produced.
 */
export const STORAGE_CHANNELS = {
  storageSummary: 'storage:summary',
  storageOpenFolder: 'storage:openFolder',
  storageChooseSaveFolder: 'storage:chooseSaveFolder',
  // Settings export, import (preview, then apply or discard) and reset.
  storageExportSettings: 'storage:exportSettings',
  storagePreviewSettingsImport: 'storage:previewSettingsImport',
  storageApplySettingsImport: 'storage:applySettingsImport',
  storageDiscardSettingsImport: 'storage:discardSettingsImport',
  storageResetSettings: 'storage:resetSettings'
} as const

/**
 * The folders the usage table lists, in its order. `database` is the database and
 * the settings files in `data/` (opened, it shows `data/`).
 */
export const STORAGE_FOLDER_IDS = [
  'temp_images',
  'temp_videos',
  'database'
] as const

export type StorageFolderId = (typeof STORAGE_FOLDER_IDS)[number]

export const storageFolderIdSchema = z.enum(STORAGE_FOLDER_IDS)

/** What `storage.openFolder` takes: a listed folder, or the data root itself. */
export const storageOpenTargetSchema = z.union([storageFolderIdSchema, z.literal('root')])
export type StorageOpenTarget = z.infer<typeof storageOpenTargetSchema>

export const storageFolderUsageSchema = z.object({
  id: storageFolderIdSchema,
  bytes: z.number().int().nonnegative(),
  files: z.number().int().nonnegative(),
  /** True when the walk stopped at its bound, so the numbers are a floor. */
  truncated: z.boolean()
})
export type StorageFolderUsage = z.infer<typeof storageFolderUsageSchema>

export const storageSummarySchema = z.object({
  /** The data root: `Documents/ai_prompt_writer`, or `APA_APP_DATA_ROOT`. */
  root: z.string(),
  folders: z.array(storageFolderUsageSchema)
})
export type StorageSummary = z.infer<typeof storageSummarySchema>

/** `missing`: the folder does not exist yet. `failed`: Explorer would not open it. */
export const storageOpenResultSchema = z.object({
  opened: z.boolean(),
  error: z.enum(['missing', 'failed']).nullable()
})
export type StorageOpenResult = z.infer<typeof storageOpenResultSchema>

/** The folder now stored in `default_save_folder`; `changed` is false for a cancelled dialog. */
export const storageChooseSaveFolderResultSchema = z.object({
  folder: z.string().nullable(),
  changed: z.boolean()
})
export type StorageChooseSaveFolderResult = z.infer<typeof storageChooseSaveFolderResultSchema>

/**
 * "Export settings…". MAIN shows its own save dialog and writes the file there;
 * only the file's name comes back, for the snackbar.
 */
export const settingsExportResultSchema = z.object({
  status: z.enum(['saved', 'cancelled']),
  fileName: z.string().nullable()
})
export type SettingsExportResult = z.infer<typeof settingsExportResultSchema>

/** The design, mode, theme and accent an import sets, so the renderer can run the theme transition. */
export const settingsImportAppearanceSchema = configPatchSchema.pick({
  design_style: true,
  theme_mode: true,
  theme_name: true,
  custom_accent_color: true
})
export type SettingsImportAppearance = z.infer<typeof settingsImportAppearanceSchema>

/**
 * "Import settings…" first step. MAIN shows its own open dialog, reads and checks the
 * file, and says what importing it would change, without changing anything. `token` names the
 * previewed import for `applySettingsImport`.
 */
export const settingsImportPreviewSchema = z.discriminatedUnion('status', [
  z.object({ status: z.literal('cancelled') }),
  z.object({ status: z.literal('refused'), reason: z.enum(SETTINGS_IMPORT_REFUSALS) }),
  z.object({
    status: z.literal('ready'),
    token: z.string().min(1).max(128),
    fileName: z.string(),
    /** The version that wrote the file, and when, as the file says. */
    appVersion: z.string(),
    exportedAt: z.string(),
    /** How many settings would change, and how many in each Settings page section. */
    total: z.number().int().nonnegative(),
    sections: z.array(z.object({ section: z.enum(SETTINGS_SECTION_IDS), count: z.number().int().positive() })),
    /** Providers the file configures that this computer does not have: skipped. */
    skippedProviders: z.array(z.string()),
    /** Values in the file this version does not accept: left as they are. */
    ignored: z.number().int().nonnegative(),
    /** The changes named one by one: a provider sent elsewhere, a guard lowered. */
    warnings: z.array(settingsImportWarningSchema).max(256),
    appearance: settingsImportAppearanceSchema
  })
])
export type SettingsImportPreview = z.infer<typeof settingsImportPreviewSchema>

export const settingsImportApplySchema = z.object({ token: z.string().min(1).max(128) })

/** `expired`: no previewed import with that token is waiting (another was previewed, or none). */
export const settingsImportResultSchema = z.discriminatedUnion('status', [
  z.object({
    status: z.literal('applied'),
    changed: z.number().int().nonnegative(),
    config: redactedConfigLikeSchema
  }),
  z.object({ status: z.literal('expired') })
])
export type SettingsImportResult = z.infer<typeof settingsImportResultSchema>

/** "Reset settings to defaults": how many settings changed, and the config after. */
export const settingsResetResultSchema = z.object({
  changed: z.number().int().nonnegative(),
  config: redactedConfigLikeSchema
})
export type SettingsResetResult = z.infer<typeof settingsResetResultSchema>
