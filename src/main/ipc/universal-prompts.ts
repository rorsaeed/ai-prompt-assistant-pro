import { IPC, universalPromptDataSchema } from '@shared/ipc'
import type { IpcContext } from './context'
import { handle, voidSchema } from './handle'

/** The bundled universal prompt catalog. */
export function registerUniversalPrompts(ctx: IpcContext): void {
  handle(IPC.universalPromptsLoad, voidSchema, universalPromptDataSchema, () =>
    ctx.universalPrompts.load()
  )
}
