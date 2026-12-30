import { z } from 'zod'
import { folderSchema } from '../models'

/**
 * Chat folders. The create/rename/delete schemas are shared verbatim with
 * Image Studio's and Video Studio's folder channels, which carry the same
 * payloads against a different repository.
 */
export const FOLDER_CHANNELS = {
  folderList: 'folder:list',
  folderCreate: 'folder:create',
  folderRename: 'folder:rename',
  folderDelete: 'folder:delete',
} as const

export const folderCreateSchema = z.object({
  name: z.string(),
  parentId: z.string().nullable()
})

export const folderRenameSchema = z.object({ id: z.string(), name: z.string() })

export const folderDeleteSchema = z.object({
  id: z.string(),
  deleteContents: z.boolean()
})

export const folderListSchema = z.array(folderSchema)
