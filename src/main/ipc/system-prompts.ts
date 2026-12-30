import { IPC, promptsLoadResultSchema, promptsSaveCustomSchema } from '@shared/ipc'
import { systemPromptUsageSchema } from '@shared/models'
import type { IpcContext } from './context'
import { handle, stringSchema, voidSchema } from './handle'

export function registerPrompts(ctx: IpcContext): void {
  handle(IPC.promptsLoad, voidSchema, promptsLoadResultSchema, () => ({
    predefined: ctx.prompts.loadPredefined(),
    custom: ctx.prompts.loadCustom(),
    usage: ctx.prompts.loadUsage()
  }))
  handle(IPC.promptsSaveCustom, promptsSaveCustomSchema, voidSchema, ({ name, record }) =>
    ctx.prompts.saveCustom(name, record)
  )
  handle(IPC.promptsDeleteCustom, stringSchema, voidSchema, (name) =>
    ctx.prompts.deleteCustom(name)
  )
  handle(IPC.promptsSaveUsage, systemPromptUsageSchema, voidSchema, (usage) =>
    ctx.prompts.saveUsage(usage)
  )
}
