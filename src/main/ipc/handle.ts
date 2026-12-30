import { BrowserWindow, ipcMain } from 'electron'
import { z } from 'zod'

/**
 * The single place `ipcMain.handle` is called. named domain
 * methods only, Zod-validated in **both** directions — inputs before they reach
 * a privileged API, outputs before they reach the renderer.
 */

export function windowFor(event: Electron.IpcMainInvokeEvent): BrowserWindow | null {
  return BrowserWindow.fromWebContents(event.sender)
}

/**
 * The third type argument pins the schema's *input* to `unknown`, so `I` is
 * always the schema's **output** type. Without it, `z.ZodType<I>` defaults its
 * input to `I` too, and a schema carrying `.default`s — whose input and
 * output differ — makes the handler see the pre-parse shape with every
 * defaulted field optional, even though `parse` has already filled them in.
 */
export function handle<I, O>(
  channel: string,
  input: z.ZodType<I, z.ZodTypeDef, unknown>,
  output: z.ZodType<O, z.ZodTypeDef, unknown>,
  fn: (arg: I, event: Electron.IpcMainInvokeEvent) => O | Promise<O>
): void {
  ipcMain.handle(channel, async (event, raw: unknown) => {
    const parsed = input.parse(raw)
    const result = await fn(parsed, event)
    return output.parse(result)
  })
}

export const voidSchema = z.void()
export const nullSchema = z.null()
export const stringSchema = z.string()
export const nullableStringSchema = z.string().nullable()
export const booleanSchema = z.boolean()
export const numberSchema = z.number()
