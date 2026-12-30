import { z } from 'zod'

/**
 * Bulk Analysis: the folder picker, the recursive image scan and its progress
 * push, the sibling `.txt` writer, and a thumbnail reader scoped to the wider
 * extension set the screen's grid needs. `bulk_analysis_screen.dart` owns no
 * service of its own in the original — everything here is new surface this
 * port needs because the renderer has no filesystem access.
 */
export const BULK_ANALYSIS_CHANNELS = {
  bulkAnalysisPickFolder: 'bulkAnalysis:pickFolder',
  bulkAnalysisDetectImages: 'bulkAnalysis:detectImages',
  bulkAnalysisDetectProgress: 'bulkAnalysis:detectProgress',
  bulkAnalysisSaveTextFile: 'bulkAnalysis:saveTextFile',
  bulkAnalysisReadThumbnail: 'bulkAnalysis:readThumbnail'
} as const

/**
 * `_isImageFile` — eight extensions. Wider than
 * `IMAGE_EXTENSIONS` in `src/main/files.ts`, which only serves the Chat/Image
 * Studio attachment pickers and must not change on Bulk Analysis's account.
 */
export const BULK_ANALYSIS_IMAGE_EXTENSIONS: readonly string[] = [
  'png',
  'jpg',
  'jpeg',
  'webp',
  'gif',
  'bmp',
  'tif',
  'tiff'
]

export const detectImagesRequestSchema = z.object({ folderPath: z.string() })
export const detectImagesResultSchema = z.object({ images: z.array(z.string()) })

/** Pushed while a scan is in flight, so a large folder still shows life. */
export const detectProgressPayloadSchema = z.object({ scanned: z.number() })
export type DetectProgressPayload = z.infer<typeof detectProgressPayloadSchema>

export const saveTextFileRequestSchema = z.object({
  imagePath: z.string(),
  contents: z.string()
})
