import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, configSchema } from '@shared/config'
import { arrangeShell, effectiveHistoryWidth, effectiveSettingsWidth, LAYOUT } from '@/stores/shell'
import { STATIC_TOKENS } from '@/theme/design-static-tokens'
import { DESIGN_LAYOUT, clampPanelWidth } from '@/theme/layout'

/**
 * the shell's row of the layout table and the one
 * function that decides what goes where (sections 3 and 4).
 */

describe('the shell layout table', () => {
  it.each(DESIGN_STYLES)('%s agrees with the static layout tokens', (design) => {
    const shell = DESIGN_LAYOUT[design].shell
    const tokens = STATIC_TOKENS[design] as Readonly<Record<string, string>>
    expect(tokens['--titlebar-h']).toBe(`${shell.titleBarHeight}px`)
    expect(tokens['--nav-w']).toBe(`${shell.navWidth}px`)
    expect(tokens['--nav-rail-w']).toBe(`${shell.navRailWidth}px`)
    expect(tokens['--history-w']).toBe(`${shell.history.default}px`)
    expect(tokens['--inspector-w']).toBe(`${shell.settings.default}px`)
    expect(tokens['--content-gutter']).toBe(`${shell.gutter}px`)
    expect(tokens['--reading-w']).toBe(`${shell.readingWidth}px`)
    expect(tokens['--reading-w-wide']).toBe(`${shell.readingWidthWide}px`)
    expect(tokens['--r-xl']).toBe(`${shell.pageRadius}px`)
  })

  it('holds the values of each design', () => {
    const signal = DESIGN_LAYOUT.signal.shell
    const workbench = DESIGN_LAYOUT.workbench.shell
    expect([signal.titleBarHeight, workbench.titleBarHeight]).toEqual([44, 42])
    expect([signal.navRailWidth, workbench.navRailWidth]).toEqual([56, 60])
    expect(signal.history).toEqual({ default: 264, min: 220, max: 400 })
    expect(workbench.history).toEqual({ default: 276, min: 220, max: 440 })
    expect(signal.settings).toEqual({ default: 328, min: 280, max: 460 })
    expect(workbench.settings).toEqual({ default: 328, min: 280, max: 480 })
    expect([signal.collapsedRailWidth, workbench.collapsedRailWidth]).toEqual([44, 48])
    expect([signal.navRailBelow, workbench.navRailBelow]).toEqual([1100, 1081])
    expect([signal.settingsDrawerBelow, workbench.settingsDrawerBelow]).toEqual([1240, 1281])
    expect([signal.historyInlineMin, workbench.historyInlineMin]).toEqual([1100, 1081])
  })

  it.each(DESIGN_STYLES)('keeps both stored defaults inside the %s ranges', (design) => {
    const defaults = configSchema.parse({})
    expect(defaults.history_panel_width).toBe(LAYOUT.historyPanelWidth)
    expect(defaults.settings_sidebar_width).toBe(LAYOUT.sidebarWidth)
    expect(defaults.nav_pane_collapsed).toBe(false)
    expect(effectiveHistoryWidth(design, LAYOUT.historyPanelWidth)).toBe(LAYOUT.historyPanelWidth)
    expect(effectiveSettingsWidth(design, LAYOUT.sidebarWidth)).toBe(LAYOUT.sidebarWidth)
  })

  it('clamps a stored width on read, and reads nonsense as the default', () => {
    const range = { default: 300, min: 220, max: 400 }
    expect(clampPanelWidth(100, range)).toBe(220)
    expect(clampPanelWidth(900, range)).toBe(400)
    expect(clampPanelWidth(321, range)).toBe(321)
    expect(clampPanelWidth(Number.NaN, range)).toBe(300)
    // A Workbench-wide history (440) reads as Signal's widest sidebar (400) and back.
    expect(effectiveHistoryWidth('signal', 440)).toBe(400)
    expect(effectiveHistoryWidth('workbench', 440)).toBe(440)
  })
})

const WIDE = { tab: AppTabs.chat, navCollapsed: false, historyVisible: true, settingsCollapsed: false }

describe('arrangeShell', () => {
  it('lays everything out inline on a wide window', () => {
    for (const design of DESIGN_STYLES) {
      expect(arrangeShell(design, 1440, WIDE)).toEqual({
        navRail: false,
        navRailForced: false,
        history: 'inline',
        settings: 'docked'
      })
    }
  })

  it('has no history on a tab without sessions', () => {
    for (const design of DESIGN_STYLES) {
      for (const tab of [AppTabs.home, AppTabs.storyboard, AppTabs.svgStudio, AppTabs.promptFill, AppTabs.prompts, AppTabs.bulkAnalysis]) {
        expect(arrangeShell(design, 1440, { ...WIDE, tab }).history).toBe('none')
      }
    }
  })

  it('turns settings into a drawer at each design breakpoint', () => {
    expect(arrangeShell('signal', 1240, WIDE).settings).toBe('docked')
    expect(arrangeShell('signal', 1239, WIDE).settings).toBe('drawer')
    expect(arrangeShell('workbench', 1281, WIDE).settings).toBe('docked')
    expect(arrangeShell('workbench', 1280, WIDE).settings).toBe('drawer')
    // History stays inline across that band.
    expect(arrangeShell('signal', 1100, WIDE).history).toBe('inline')
    expect(arrangeShell('workbench', 1081, WIDE).history).toBe('inline')
  })

  it('forces the rail and the history drawer below the narrow breakpoint without touching the key', () => {
    const signal = arrangeShell('signal', 1099, WIDE)
    expect(signal).toEqual({ navRail: true, navRailForced: true, history: 'drawer', settings: 'drawer' })
    const workbench = arrangeShell('workbench', 1080, WIDE)
    expect(workbench).toEqual({ navRail: true, navRailForced: true, history: 'drawer', settings: 'drawer' })
  })

  it('puts Signal history in the drawer whenever its sidebar is a rail; Workbench keeps its card', () => {
    const collapsed = { ...WIDE, navCollapsed: true }
    expect(arrangeShell('signal', 1440, collapsed)).toMatchObject({ navRail: true, navRailForced: false, history: 'drawer' })
    expect(arrangeShell('workbench', 1440, collapsed)).toMatchObject({ navRail: true, navRailForced: false, history: 'inline' })
  })

  it('folds hidden history and collapses the settings sidebar where they are inline', () => {
    const hidden = { ...WIDE, historyVisible: false, settingsCollapsed: true }
    for (const design of DESIGN_STYLES) {
      expect(arrangeShell(design, 1440, hidden)).toMatchObject({ history: 'folded', settings: 'collapsed' })
    }
  })
})

describe('the layout table source', () => {
  it('puts every doc comment directly on its own declaration', () => {
    const source = readFileSync(join('src', 'renderer', 'src', 'theme', 'layout.ts'), 'utf8')
    // A doc block followed (after only whitespace) by another doc block documents nothing:
    // the first one dangles and its interface loses its hover text. The file's own header
    // (its first doc block) describes the module, not a declaration, and is allowed.
    const header = source.indexOf('/**')
    const dangling = [...source.matchAll(/\/\*\*(?:(?!\*\/)[\s\S])*\*\/\s*(?=\/\*\*)/g)]
      .filter((match) => match.index !== header)
      .map((match) => match[0].split(/\r?\n/)[1]?.trim())
    expect(dangling).toEqual([])
  })
})
