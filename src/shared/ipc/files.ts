import { z } from 'zod'

import { attachmentSchema } from '../models'

/** File pickers, attachment storage, data-URL reads and the save-as dialogs. */
export const FILE_CHANNELS = {
  filesPickImages: 'files:pickImages',
  filesPickVideos: 'files:pickVideos',
  filesStoreImage: 'files:storeImage',
  filesStoreVideo: 'files:storeVideo',
  filesDeleteUploaded: 'files:deleteUploaded',
  filesReadAsDataUrl: 'files:readAsDataUrl',
  filesDeleteTemp: 'files:deleteTemp',
  filesDeleteAllData: 'files:deleteAllData',
  filesSaveExport: 'files:saveExport',
  filesReadImageAsDataUrl: 'files:readImageAsDataUrl',
} as const

export const attachmentListSchema = z.array(attachmentSchema)

/**
 * `FilePicker.pickFiles(allowMultiple: …)`. Absent means the historical
 * behaviour — a multi-select dialog — so Chat and Image Studio are unchanged.
 */
export const pickFilesSchema = z.object({ multiple: z.boolean() }).optional()

export const storeFileSchema = z.object({
  sourcePath: z.string(),
  name: z.string()
})

export const saveExportSchema = z.object({
  suggestedName: z.string(),
  contents: z.string(),
  /** `md`: an agent conversation saved as Markdown. */
  extension: z.enum(['txt', 'json', 'md'])
})

