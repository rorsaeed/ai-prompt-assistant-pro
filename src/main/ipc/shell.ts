import { shell } from 'electron'
import { IPC } from '@shared/ipc'
import { openExternalSchema } from '@shared/ipc'
import { handle, nullSchema } from './handle'

export function registerShell(): void {
  handle(IPC.shellOpenExternal, openExternalSchema, nullSchema, async ({ url }) => {
    // The scheme is checked here, never in the renderer: only a web address opens.
    const parsed = new URL(url)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      throw new Error(`Refusing to open a ${parsed.protocol} URL`)
    }
    await shell.openExternal(url)
    return null
  })
}
