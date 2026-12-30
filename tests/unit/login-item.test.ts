import { describe, expect, it, vi } from 'vitest'
import { loginItemStatusSchema } from '@shared/ipc'
import {
  LOGIN_ITEM_UNAVAILABLE_REASON,
  LoginItemService,
  loginItemIsolated,
  type LoginItemOs
} from '../../src/main/login-item'

/**
 * "Start with Windows" reads and writes the operating system's login item, only on
 * an installed build, and never under `APA_APP_DATA_ROOT`, where the request is recorded instead.
 */

function spyOs(openAtLogin = false): LoginItemOs & { read: ReturnType<typeof vi.fn>; write: ReturnType<typeof vi.fn> } {
  return { read: vi.fn(() => openAtLogin), write: vi.fn() }
}

describe('LoginItemService', () => {
  it('never calls the operating system while isolated, and records the request', () => {
    const os = spyOs()
    const service = new LoginItemService({ os, installed: true, isolated: true })
    expect(service.status()).toEqual({ available: true, enabled: false, reason: null })
    expect(service.set(true)).toEqual({ available: true, enabled: true, reason: null })
    expect(service.set(false).enabled).toBe(false)
    expect(service.set(true).enabled).toBe(true)
    expect(service.recordedRequests()).toEqual([true, false, true])
    expect(service.status().enabled).toBe(true)
    expect(os.read).not.toHaveBeenCalled()
    expect(os.write).not.toHaveBeenCalled()
  })

  it('reports unavailable, with its reason, on a build the installer did not put in place', () => {
    const os = spyOs(true)
    for (const isolated of [true, false]) {
      const service = new LoginItemService({ os, installed: false, isolated })
      const status = service.status()
      expect(status).toEqual({ available: false, enabled: false, reason: LOGIN_ITEM_UNAVAILABLE_REASON })
      expect(loginItemStatusSchema.parse(status)).toEqual(status)
      expect(service.set(true)).toEqual(status)
      expect(service.recordedRequests()).toEqual([])
    }
    expect(LOGIN_ITEM_UNAVAILABLE_REASON).toBe('Available in the installed app')
    expect(os.read).not.toHaveBeenCalled()
    expect(os.write).not.toHaveBeenCalled()
  })

  it('reads and writes the operating system on an installed build outside a test', () => {
    let state = false
    const os: LoginItemOs = {
      read: vi.fn(() => state),
      write: vi.fn((next: boolean) => {
        state = next
      })
    }
    const service = new LoginItemService({ os, installed: true, isolated: false })
    expect(service.status().enabled).toBe(false)
    expect(service.set(true)).toEqual({ available: true, enabled: true, reason: null })
    expect(os.write).toHaveBeenCalledWith(true)
    expect(service.recordedRequests()).toEqual([])
  })
})

describe('loginItemIsolated', () => {
  it('is on whenever the app data root is redirected', () => {
    expect(loginItemIsolated({ APA_APP_DATA_ROOT: 'C:\\temp\\apa' })).toBe(true)
    expect(loginItemIsolated({ APA_APP_DATA_ROOT: '  ' })).toBe(false)
    expect(loginItemIsolated({})).toBe(false)
  })
})
