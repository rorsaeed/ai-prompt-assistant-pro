import { readdirSync } from 'node:fs'
import { app } from 'electron'
import {
  IPC,
  loginItemStatusSchema,
  testNotificationResultSchema,
  workDoneReportSchema
} from '@shared/ipc'
import { LoginItemService, isInstalledBuild, loginItemIsolated } from '../login-item'
import type { IpcContext } from './context'
import { booleanSchema, handle, stringSchema, voidSchema } from './handle'

/**
 * `APA_DISABLE_STARTUP_TASKS` switches off what the app would start by itself at launch (the
 * daily clean-up of the temporary files), so an end-to-end launch keeps every file it was given.
 */
export function startupTasksEnabled(): boolean {
  const flag = process.env['APA_DISABLE_STARTUP_TASKS']
  return flag === undefined || flag === '' || flag === '0'
}

/**
 * The real "Start with Windows" service — Electron's login-item settings for the
 * installed executable, never called under `APA_APP_DATA_ROOT` (`../login-item.ts`).
 */
function createLoginItemService(): LoginItemService {
  return new LoginItemService({
    os: {
      read: () => app.getLoginItemSettings().openAtLogin,
      write: (openAtLogin) => {
        app.setLoginItemSettings({ openAtLogin })
      }
    },
    installed: app.isPackaged && isInstalledBuild(app.getPath('exe'), (folder) => readdirSync(folder)),
    isolated: loginItemIsolated()
  })
}

export function registerApp(ctx: IpcContext): void {
  const loginItem = createLoginItemService()

  handle(IPC.appVersion, voidSchema, stringSchema, () => ctx.appVersion)

  handle(IPC.appLoginItem, voidSchema, loginItemStatusSchema, () => loginItem.status())

  handle(IPC.appSetLoginItem, booleanSchema, loginItemStatusSchema, (openAtLogin) => loginItem.set(openAtLogin))

  // The renderer's own long work (Bulk Analysis) finished — a kind and an outcome.
  handle(IPC.appNotifyWorkDone, workDoneReportSchema, voidSchema, (report) => {
    ctx.notifier?.workDone({ kind: report.kind, outcome: report.outcome })
  })
  handle(IPC.appTestNotification, voidSchema, testNotificationResultSchema, () =>
    ctx.notifier === undefined ? { shown: false } : ctx.notifier.test()
  )
}
