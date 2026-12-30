import {
  IPC,
  attachmentListSchema,
  pickFilesSchema,
  saveExportSchema,
  storeFileSchema
} from '@shared/ipc'

import type { IpcContext } from './context'
import {
  handle,
  nullableStringSchema,
  numberSchema,
  stringSchema,
  voidSchema,
  windowFor
} from './handle'

export function registerFiles(ctx: IpcContext): void {
  // `allowMultiple` differs per call site: Chat's and Image Studio's pickers
  // pass `true`, while
  // Video Studio's four (`:939`, `:944`, `:981`, `:990`) and SVG Studio's
  // (`:233`) leave it at its `false` default and read a single file. Offering
  // a multi-select dialog and then discarding all but the first is a promise
  // the app does not keep.
  handle(IPC.filesPickImages, pickFilesSchema, attachmentListSchema, (options, event) =>
    ctx.files.pickImages(windowFor(event), options?.multiple ?? true)
  )
  handle(IPC.filesPickVideos, pickFilesSchema, attachmentListSchema, (options, event) =>
    ctx.files.pickVideos(windowFor(event), options?.multiple ?? true)
  )
  handle(IPC.filesStoreImage, storeFileSchema, attachmentListSchema, async ({ sourcePath, name }) => [
    await ctx.files.storeImage(sourcePath, name)
  ])
  handle(IPC.filesStoreVideo, storeFileSchema, attachmentListSchema, async ({ sourcePath, name }) => [
    await ctx.files.storeVideo(sourcePath, name)
  ])

  handle(IPC.filesDeleteUploaded, stringSchema, voidSchema, (path) =>
    ctx.files.deleteUploaded(path)
  )
  handle(IPC.filesReadAsDataUrl, stringSchema, nullableStringSchema, (path) =>
    ctx.files.readAsDataUrl(path)
  )
  handle(IPC.filesDeleteTemp, voidSchema, numberSchema, () => ctx.files.deleteTempFiles())
  handle(IPC.filesDeleteAllData, voidSchema, numberSchema, async () => {
    ctx.chats.deleteAll()
    return ctx.files.deleteTempFiles()
  })
  handle(
    IPC.filesSaveExport,
    saveExportSchema,
    nullableStringSchema,
    ({ suggestedName, contents, extension }, event) =>
      ctx.files.saveExport(windowFor(event), suggestedName, contents, extension)
  )
  handle(IPC.filesReadImageAsDataUrl, stringSchema, nullableStringSchema, (path) =>
    ctx.files.readImageAsDataUrl(path)
  )
}
