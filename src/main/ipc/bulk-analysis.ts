import {
  IPC,
  detectImagesRequestSchema,
  detectImagesResultSchema,
  detectProgressPayloadSchema,
  saveTextFileRequestSchema
} from '@shared/ipc'
import { detectImages, readThumbnailDataUrl, saveTextFile } from '../bulk-analysis'
import type { IpcContext } from './context'
import { handle, nullableStringSchema, stringSchema, voidSchema, windowFor } from './handle'

export function registerBulkAnalysis(ctx: IpcContext): void {
  handle(IPC.bulkAnalysisPickFolder, voidSchema, nullableStringSchema, (_arg, event) =>
    ctx.files.pickFolder(windowFor(event))
  )

  handle(
    IPC.bulkAnalysisDetectImages,
    detectImagesRequestSchema,
    detectImagesResultSchema,
    async ({ folderPath }, event) => {
      const sender = event.sender
      const images = await detectImages(folderPath, (scanned) => {
        if (sender.isDestroyed()) return
        sender.send(IPC.bulkAnalysisDetectProgress, detectProgressPayloadSchema.parse({ scanned }))
      })
      return { images }
    }
  )

  handle(
    IPC.bulkAnalysisSaveTextFile,
    saveTextFileRequestSchema,
    voidSchema,
    ({ imagePath, contents }) => saveTextFile(imagePath, contents)
  )

  handle(IPC.bulkAnalysisReadThumbnail, stringSchema, nullableStringSchema, (path) =>
    readThumbnailDataUrl(path)
  )
}
