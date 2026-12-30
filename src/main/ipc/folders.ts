import {
  IPC,
  folderCreateSchema,
  folderDeleteSchema,
  folderListSchema,
  folderRenameSchema
} from '@shared/ipc'
import type { IpcContext } from './context'
import { handle, stringSchema, voidSchema } from './handle'

export function registerFolders(ctx: IpcContext): void {
  handle(IPC.folderList, voidSchema, folderListSchema, () => ctx.chats.listAllFolders())
  handle(IPC.folderCreate, folderCreateSchema, stringSchema, ({ name, parentId }) =>
    ctx.chats.createFolder(name, parentId)
  )
  handle(IPC.folderRename, folderRenameSchema, voidSchema, ({ id, name }) =>
    ctx.chats.renameFolder(id, name)
  )
  handle(IPC.folderDelete, folderDeleteSchema, voidSchema, ({ id, deleteContents }) =>
    ctx.chats.deleteFolder(id, deleteContents)
  )
}
