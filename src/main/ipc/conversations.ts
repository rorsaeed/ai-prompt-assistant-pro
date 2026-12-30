import {
  IPC,
  convMoveSchema,
  convRenameSchema,
  convReorderSchema,
  convSaveResultSchema,
  convSaveSchema,
  convSetPinnedSchema,
  conversationListSchema,
  messageListSchema,
  snippetMapSchema,
  statsMapSchema
} from '@shared/ipc'
import type { IpcContext } from './context'
import { handle, stringSchema, voidSchema } from './handle'

export function registerConversations(ctx: IpcContext): void {
  handle(IPC.convList, voidSchema, conversationListSchema, () => ctx.chats.listAll())
  handle(IPC.convSearch, stringSchema, conversationListSchema, (query) =>
    ctx.chats.search(query)
  )
  handle(IPC.convLoad, stringSchema, messageListSchema, (id) => ctx.chats.loadMessages(id))
  handle(IPC.convSave, convSaveSchema, convSaveResultSchema, ({ chatId, messages }) => ({
    id: ctx.chats.save(chatId, messages)
  }))
  handle(IPC.convSummary, stringSchema, conversationListSchema, (id) => {
    const summary = ctx.chats.summary(id)
    return summary === null ? [] : [summary]
  })
  handle(IPC.convRename, convRenameSchema, voidSchema, ({ id, title }) =>
    ctx.chats.rename(id, title)
  )
  handle(IPC.convDelete, stringSchema, voidSchema, (id) => ctx.chats.delete(id))
  handle(IPC.convMove, convMoveSchema, voidSchema, ({ id, folderId }) =>
    ctx.chats.moveToFolder(id, folderId)
  )
  handle(IPC.convReorder, convReorderSchema, voidSchema, ({ orderedIds, folderId }) =>
    ctx.chats.reorder(orderedIds, folderId)
  )
  handle(IPC.convSetPinned, convSetPinnedSchema, voidSchema, ({ id, pinned }) =>
    ctx.chats.setPinned(id, pinned)
  )
  handle(IPC.convStats, voidSchema, statsMapSchema, () => ctx.chats.stats())
  handle(IPC.convSnippets, stringSchema, snippetMapSchema, (query) =>
    ctx.chats.searchSnippets(query)
  )
}
