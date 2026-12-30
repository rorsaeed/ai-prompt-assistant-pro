import { IPC, promptLibraryFavoritesSchema, promptLibraryMediaRequestSchema } from '@shared/ipc'
import type { IpcContext } from './context'
import { handle, nullableStringSchema, voidSchema, windowFor } from './handle'

export function registerPromptLibrary(ctx: IpcContext): void {
  handle(IPC.promptLibraryLoadFavorites, voidSchema, promptLibraryFavoritesSchema, () => ctx.promptFavorites.load())
  handle(IPC.promptLibrarySaveFavorites, promptLibraryFavoritesSchema, voidSchema, (ids) =>
    ctx.promptFavorites.save(ids)
  )
  handle(IPC.promptLibrarySaveMedia, promptLibraryMediaRequestSchema, nullableStringSchema, ({ url }, event) =>
    ctx.promptLibraryMedia.saveMedia(windowFor(event), url)
  )
}
