import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { APP_TAB_ROUTES, AppTabs } from '@shared/app-tabs'
import { configSchema, defaultConfig } from '@shared/config'
import { configPatchSchema } from '@shared/ipc'
import { startupRoute } from '@shared/startup-route'

/**
 * the four startup-and-window keys. Each defaults to today's behaviour (Home,
 * maximize at launch), from an empty file and from a config captured before they existed, and a
 * bad value of each reads as its default rather than failing the parse.
 */

const here = dirname(fileURLToPath(import.meta.url))
const fixtureConfig = JSON.parse(
  readFileSync(join(here, '..', 'fixtures', 'older-config', 'config.json'), 'utf8')
) as Record<string, unknown>

const DEFAULTS = {
  startup_tab: 'home',
  last_tab_route: null,
  window_restore_bounds: false,
  window_bounds: null
} as const

describe('the startup and window keys', () => {
  it('parse their defaults from an empty object', () => {
    const parsed = configSchema.parse({})
    expect(parsed).toMatchObject(DEFAULTS)
  })

  it('parse their defaults from defaultConfig()', () => {
    expect(defaultConfig()).toMatchObject(DEFAULTS)
  })

  it('parse their defaults from a config captured before they existed', () => {
    for (const key of Object.keys(DEFAULTS)) expect(fixtureConfig).not.toHaveProperty(key)
    expect(configSchema.parse(fixtureConfig)).toMatchObject(DEFAULTS)
  })

  it('read a bad value of each as its default', () => {
    const parsed = configSchema.parse({
      ...fixtureConfig,
      startup_tab: 'somewhere',
      last_tab_route: 42,
      window_restore_bounds: 'yes',
      window_bounds: { x: 'left', y: 0, width: 1000, height: 700, maximized: false }
    })
    expect(parsed).toMatchObject(DEFAULTS)
    expect(configSchema.parse({ window_bounds: [1, 2, 3] }).window_bounds).toBeNull()
  })

  it('keep good values', () => {
    const bounds = { x: -1200, y: 40, width: 1100, height: 760, maximized: true }
    const parsed = configSchema.parse({
      startup_tab: 'last',
      last_tab_route: '/studio',
      window_restore_bounds: true,
      window_bounds: bounds
    })
    expect(parsed).toMatchObject({
      startup_tab: 'last',
      last_tab_route: '/studio',
      window_restore_bounds: true,
      window_bounds: bounds
    })
  })
})

describe('the config patch for them', () => {
  it('takes the first tab, a tab route and the restore switch', () => {
    expect(
      configPatchSchema.parse({ startup_tab: 'last', last_tab_route: '/chat', window_restore_bounds: true })
    ).toMatchObject({ startup_tab: 'last', last_tab_route: '/chat', window_restore_bounds: true })
  })

  it('refuses a route that is not a tab, and an unknown first tab', () => {
    expect(configPatchSchema.safeParse({ last_tab_route: '/settings' }).success).toBe(false)
    expect(configPatchSchema.safeParse({ last_tab_route: '/nowhere' }).success).toBe(false)
    expect(configPatchSchema.safeParse({ startup_tab: 'chat' }).success).toBe(false)
  })

  it('does not let the renderer write the saved window place', () => {
    const parsed = configPatchSchema.safeParse({
      window_bounds: { x: 0, y: 0, width: 900, height: 700, maximized: false }
    })
    // A strict patch refuses the key; a lenient one drops it. Either way it never reaches MAIN.
    if (parsed.success) expect(parsed.data).not.toHaveProperty('window_bounds')
  })
})

describe('startupRoute', () => {
  const home = APP_TAB_ROUTES[AppTabs.home]

  it("opens Home for 'home', whatever was used last", () => {
    expect(startupRoute('home', '/studio')).toBe(home)
    expect(startupRoute('home', null)).toBe(home)
  })

  it("opens the last tab for 'last' with a tab route", () => {
    for (const route of APP_TAB_ROUTES) expect(startupRoute('last', route)).toBe(route)
  })

  it("opens Home for 'last' with nothing, the Settings page or an unknown route", () => {
    expect(startupRoute('last', null)).toBe(home)
    expect(startupRoute('last', undefined)).toBe(home)
    expect(startupRoute('last', '/settings')).toBe(home)
    expect(startupRoute('last', '/settings/general')).toBe(home)
    expect(startupRoute('last', '/skills')).toBe(home)
    expect(startupRoute('last', '')).toBe(home)
  })
})
