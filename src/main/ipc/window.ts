import { IPC } from '@shared/ipc'
import { booleanSchema, handle, voidSchema, windowFor } from './handle'

export function registerWindow(): void {
  handle(IPC.windowMinimize, voidSchema, voidSchema, (_arg, event) => {
    windowFor(event)?.minimize()
  })
  handle(IPC.windowToggleMaximize, voidSchema, booleanSchema, (_arg, event) => {
    const win = windowFor(event)
    if (!win) return false
    if (win.isMaximized()) win.unmaximize()
    else win.maximize()
    return win.isMaximized()
  })
  handle(IPC.windowClose, voidSchema, voidSchema, (_arg, event) => {
    windowFor(event)?.close()
  })
  handle(IPC.windowIsMaximized, voidSchema, booleanSchema, (_arg, event) => {
    return windowFor(event)?.isMaximized() ?? false
  })
}
