import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { APP_TAB_LABELS, AppTabs } from '@shared/app-tabs'
import { App } from '@/App'
import smallAppIcon from '@/assets/app-icon-small.svg'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { useHistoryStore } from '@/stores/history'
import { usePromptStore } from '@/stores/prompts'
import { effectiveHistoryWidth, effectiveSettingsWidth, useShellStore, LAYOUT } from '@/stores/shell'
import {
  COLOR_TOKEN_NAMES,
  DESIGN_THEME_IDS,
  DESIGN_THEME_LABELS,
  resolveDesignTokens,
  tokenVar
} from '@/theme/design-tokens'
import { isPaintableColor } from '@/theme/srgb'
import { THEME_GRID_COLUMNS } from '@/components/shell/ThemePicker'
import {
  CUSTOM_THEME_NAME,
  DESIGN_CHOICES,
  DESIGN_STYLES,
  redactConfig,
  type DesignStyle
} from '@shared/config'
import { DESIGN_LAYOUT, type ShellLayout } from '@/theme/layout'
import { useSnackbarStore } from '@/components/ui/Snackbar'
import { UI_ZOOM_PRESETS } from '@shared/ui-zoom'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * Component tests for the shell: the ten tabs, the panels, and theme switching.
 */

let bridge: MockBridgeState

function resetStores(): void {
  useConfigStore.setState({ config: null })
  useChatStore.setState({
    messages: [],
    currentChatId: null,
    currentChatTitle: null,
    uploadedFiles: [],
    uploadedVideos: [],
    lastUploadedFiles: [],
    lastUploadedVideos: [],
    draft: '',
    scrollTop: 0,
    coCreatorEnabled: false,
    isGenerating: false,
    isCancelled: false,
    generationRunId: 0,
    activeRunId: null
  })
  useHistoryStore.setState({
    conversations: null,
    folders: [],
    expandedFolders: new Set(),
    stats: {},
    snippets: {},
    searchQuery: '',
    selectedIds: new Set(),
    selectionAnchor: null
  })
  usePromptStore.setState({ initialized: false, allPrompts: {} })
  useShellStore.setState({
    selectedIndex: AppTabs.home,
    settingsCollapsed: false,
    settingsWidth: LAYOUT.sidebarWidth,
    historyVisible: true,
    historyWidth: LAYOUT.historyPanelWidth,
    navCollapsed: false,
    layoutSeeded: false,
    narrowHistoryOpen: false,
    narrowSettingsOpen: false
  })
}

function setViewport(width: number): void {
  Object.defineProperty(window, 'innerWidth', { value: width, configurable: true })
  window.dispatchEvent(new Event('resize'))
}

beforeEach(() => {
  resetStores()
  bridge = installMockBridge()
  setViewport(1600)
  window.location.hash = '#/'
})

async function renderApp(): Promise<void> {
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('nav-pane')).toBeInTheDocument())
}

describe('navigation', () => {
  it('renders exactly nine tabs in the documented order', async () => {
    await renderApp()
    const nav = screen.getByTestId('nav-pane')
    const tabs = within(nav).getAllByRole('tab')
    expect(tabs).toHaveLength(AppTabs.count)
    expect(tabs.map((t) => t.getAttribute('data-tab-label'))).toEqual([
      'Home',
      'Chat',
      'Studio',
      'Song Storyboard',
      'Video Storyboard',
      'SVG Studio',
      'PromptFill',
      'Prompts',
      'Bulk Analysis'
    ])
  })

  it('navigates to Chat and back to Bulk Analysis', async () => {
    const user = userEvent.setup()
    await renderApp()

    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    expect(await screen.findByTestId('chat-screen')).toBeInTheDocument()

    await user.click(screen.getByTestId(`nav-tab-${AppTabs.bulkAnalysis}`))
    expect(await screen.findByTestId('bulk-analysis-screen')).toBeInTheDocument()
  })

  it('renders the Home dashboard rather than a placeholder', async () => {
    const user = userEvent.setup()
    await renderApp()

    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    expect(await screen.findByTestId('chat-screen')).toBeInTheDocument()

    await user.click(screen.getByTestId(`nav-tab-${AppTabs.home}`))
    expect(await screen.findByTestId('home-dashboard')).toBeInTheDocument()
    expect(screen.queryByTestId('tab-placeholder')).toBeNull()
  })

  /**
   * What used to assert that a tab was honestly unimplemented now asserts the
   * opposite for every tab: each one reaches a real screen, and
   * `tab-placeholder` is nowhere in the app.
   */
  const REAL_SCREENS: ReadonlyArray<readonly [number, string]> = [
    [AppTabs.home, 'home-dashboard'],
    [AppTabs.chat, 'chat-screen'],
    [AppTabs.studio, 'release-only'],
    [AppTabs.songStoryboard, 'release-only'],
    [AppTabs.storyboard, 'release-only'],
    [AppTabs.svgStudio, 'svg-studio'],
    [AppTabs.promptFill, 'release-only'],
    [AppTabs.prompts, 'libraries-screen'],
    [AppTabs.bulkAnalysis, 'bulk-analysis-screen']
  ]

  it.each(REAL_SCREENS.map(([index, testId]) => [APP_TAB_LABELS[index]!, index, testId] as const))(
    'renders a real screen for %s',
    async (_label, index, testId) => {
      const user = userEvent.setup()
      await renderApp()
      await user.click(screen.getByTestId(`nav-tab-${index}`))

      expect(await screen.findByTestId(testId)).toBeInTheDocument()
      expect(screen.queryByTestId('tab-placeholder')).toBeNull()
    }
  )

  it('renders Bulk Analysis rather than a placeholder', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.bulkAnalysis}`))

    expect(await screen.findByTestId('bulk-analysis-screen')).toBeInTheDocument()
    expect(screen.queryByTestId('tab-placeholder')).toBeNull()
  })
  it('shows the real Prompts libraries screen', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.prompts}`))
    expect(await screen.findByTestId('libraries-screen')).toBeInTheDocument()
    expect(screen.queryByTestId('tab-placeholder')).toBeNull()
  })
  it('switches tabs with Ctrl+digit', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{Control>}2{/Control}')
    expect(await screen.findByTestId('chat-screen')).toBeInTheDocument()
  })
})

/** The active design's shell row of the layout table. */
function shellRow(design: DesignStyle): ShellLayout {
  return DESIGN_LAYOUT[design].shell
}

const px = (value: number): string => `${value}px`

describe.each(DESIGN_STYLES)('panels in %s', (design) => {
  const row = shellRow(design)
  beforeEach(() => {
    bridge.config.design_style = design
  })

  it('shows both panels on a wide window', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))

    expect(await screen.findByTestId('history-panel')).toBeInTheDocument()
    expect(screen.getByTestId('sidebar')).toBeInTheDocument()
  })

  it('sizes every slot from the layout table and the stored widths', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    await screen.findByTestId('history-panel')

    const history = effectiveHistoryWidth(design, LAYOUT.historyPanelWidth)
    const settings = effectiveSettingsWidth(design, LAYOUT.sidebarWidth)
    // Signal's history lives in its sidebar, so the sidebar is as wide as the history.
    const nav = row.navWidthIsHistoryWidth ? history : row.navWidth
    expect(screen.getByTestId('nav-pane').style.width).toBe(px(nav))
    expect(screen.getByTestId('history-slot').style.width).toBe(px(row.navWidthIsHistoryWidth ? nav : history))
    expect(screen.getByTestId('settings-slot').style.width).toBe(px(settings))
    expect(screen.getByTestId('title-bar').style.height).toBe(px(row.titleBarHeight))
  })

  it('clamps a stored width to the range of the design without rewriting it', async () => {
    bridge.config.history_panel_width = 470
    bridge.config.settings_sidebar_width = 999
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    await screen.findByTestId('history-panel')

    expect(screen.getByTestId('history-slot').style.width).toBe(px(row.history.max))
    expect(screen.getByTestId('settings-slot').style.width).toBe(px(row.settings.max))
    expect(useShellStore.getState().historyWidth).toBe(470)
    expect(bridge.config.history_panel_width).toBe(470)
    expect(bridge.config.settings_sidebar_width).toBe(999)
  })

  it('collapses the settings sidebar to its rail with Ctrl+B', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{Control>}b{/Control}')
    expect(await screen.findByTestId('collapsed-settings-rail')).toBeInTheDocument()
    expect(screen.queryByTestId('sidebar')).toBeNull()
    expect(screen.getByTestId('settings-slot').style.width).toBe(px(row.collapsedRailWidth))
  })

  it('folds history with Ctrl+H on a tab that has history, and the expand control shows it again', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    await user.keyboard('{Control>}h{/Control}')
    expect(await screen.findByTestId('collapsed-history-rail')).toBeInTheDocument()
    expect(screen.queryByTestId('history-panel')).toBeNull()
    // Signal folds the block to one row inside its sidebar; Workbench keeps a rail card.
    expect(screen.getByTestId('history-slot').style.width).toBe(
      px(
        row.navWidthIsHistoryWidth
          ? effectiveHistoryWidth(design, LAYOUT.historyPanelWidth)
          : row.collapsedRailWidth
      )
    )

    await user.click(screen.getByTestId('rail-expand-history'))
    expect(await screen.findByTestId('history-panel')).toBeInTheDocument()
  })

  it('leaves history alone on Ctrl+H where the tab has none', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{Control>}h{/Control}')
    expect(useShellStore.getState().historyVisible).toBe(true)
  })

  it('dims the history toggle while the panel is hidden', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    expect(screen.getByTestId('toggle-history')).not.toHaveAttribute('data-dim')
    expect(screen.getByTestId('toggle-history')).toHaveAttribute('aria-pressed', 'true')

    await user.keyboard('{Control>}h{/Control}')
    await waitFor(() =>
      expect(screen.getByTestId('toggle-history')).toHaveAttribute('data-dim', 'true')
    )
    expect(screen.getByTestId('toggle-history')).toHaveAttribute('aria-pressed', 'false')
  })

  it('gives history zero width on a tab that owns no sessions', async () => {
    await renderApp()
    // Home is one of the six tabs without a session list.
    const slot = screen.getByTestId('history-slot')
    expect(slot.style.width).toBe('0px')
  })

  it('persists panel geometry through the config bridge', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{Control>}b{/Control}')
    await waitFor(
      () => {
        expect(bridge.config.settings_sidebar_collapsed).toBe(true)
      },
      { timeout: 2000 }
    )
  })

  it('turns the settings sidebar into a drawer below its breakpoint, keeping history inline', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))

    setViewport(row.settingsDrawerBelow - 1)
    await waitFor(() => expect(screen.queryByTestId('sidebar')).toBeNull())
    expect(screen.getByTestId('settings-slot').style.width).toBe('0px')
    expect(screen.getByTestId('history-panel')).toBeInTheDocument()

    // Ctrl+B opens the drawer now, as the title-bar button does.
    await user.keyboard('{Control>}b{/Control}')
    expect(await screen.findByTestId('drawer-right')).toBeInTheDocument()
  })

  it('forces the rail and switches to drawers below the narrow breakpoint', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))

    setViewport(1000)
    await waitFor(() => expect(screen.queryByTestId('sidebar')).toBeNull())
    expect(screen.getByTestId('nav-pane').style.width).toBe(px(row.navRailWidth))
    expect(screen.getByTestId('nav-pane')).toHaveAttribute('data-rail', 'true')
    expect(useShellStore.getState().navCollapsed).toBe(false)

    await user.click(screen.getByTestId('toggle-sidebar'))
    expect(await screen.findByTestId('drawer-right')).toBeInTheDocument()

    await user.click(screen.getByTestId('toggle-history'))
    expect(await screen.findByTestId('drawer-left')).toBeInTheDocument()
  })

  it('opens the history drawer with Ctrl+H below the narrow breakpoint', async () => {
    const user = userEvent.setup()
    setViewport(1000)
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    await user.keyboard('{Control>}h{/Control}')
    expect(await screen.findByTestId('drawer-left')).toBeInTheDocument()
    expect(useShellStore.getState().historyVisible).toBe(true)
  })

  it('collapses the navigation to its rail from the title bar and stores the choice', async () => {
    const user = userEvent.setup()
    await renderApp()
    const toggle = screen.getByTestId('toggle-nav')
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(toggle).toHaveAccessibleName('Collapse navigation')

    await user.click(toggle)
    await waitFor(() => expect(screen.getByTestId('nav-pane').style.width).toBe(px(row.navRailWidth)))
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    await waitFor(() => expect(bridge.config.nav_pane_collapsed).toBe(true), { timeout: 2000 })
    // Every tab is still there, named, in the rail.
    expect(within(screen.getByTestId('nav-pane')).getAllByRole('tab')).toHaveLength(AppTabs.count)
  })

  it('opens collapsed when nav_pane_collapsed was stored, as after a relaunch', async () => {
    bridge.config.nav_pane_collapsed = true
    await renderApp()
    await waitFor(() => expect(screen.getByTestId('nav-pane').style.width).toBe(px(row.navRailWidth)))
    expect(screen.getByTestId('toggle-nav')).toHaveAttribute('aria-expanded', 'false')
  })

  it('keeps the key and says why when the window forces the rail', async () => {
    const user = userEvent.setup()
    setViewport(row.navRailBelow - 1)
    await renderApp()
    await user.click(screen.getByTestId('toggle-nav'))
    expect(
      await screen.findByText('The navigation stays a rail while the window is this narrow')
    ).toBeInTheDocument()
    expect(useShellStore.getState().navCollapsed).toBe(false)
  })

  it('offers every title-bar control by its test id and name', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    const bar = screen.getByTestId('title-bar')
    const names: Record<string, string> = {
      'open-search': 'Search everything (Ctrl+K)',
      'theme-palette': 'Choose theme',
      'toggle-history': 'Hide history',
      'toggle-sidebar': 'Hide sidebar',
      'cycle-theme': 'Theme: System',
      'toggle-nav': 'Collapse navigation',
      'window-minimize': 'Minimize',
      'window-maximize': 'Maximize',
      'window-close': 'Close'
    }
    for (const [id, name] of Object.entries(names)) {
      expect(within(bar).getByTestId(id), id).toHaveAccessibleName(name)
    }
  })

  it('wears the app icon as its brand badge, the same drawing in every design', async () => {
    await renderApp()
    const badge = within(screen.getByTestId('title-bar')).getByTestId('title-brand-mark')
    expect(badge).toHaveAttribute('aria-hidden', 'true')
    const image = badge.querySelector('img')
    // The small drawing, at the one badge size: nothing here follows the design or the theme.
    expect(image?.getAttribute('src')).toBe(smallAppIcon)
    expect(image).toHaveAttribute('width', '24')
    expect(image).toHaveAttribute('height', '24')
    expect(image).toHaveAttribute('alt', '')
    expect(badge.querySelector('svg')).toBeNull()
  })

  it('moves between the tabs with the arrow keys, wrapping', async () => {
    const user = userEvent.setup()
    await renderApp()
    const home = screen.getByTestId('nav-tab-0')
    home.focus()
    await user.keyboard('{ArrowUp}')
    expect(screen.getByTestId(`nav-tab-${AppTabs.count - 1}`)).toHaveFocus()
    await user.keyboard('{ArrowDown}{ArrowDown}{Enter}')
    expect(await screen.findByTestId('chat-screen')).toBeInTheDocument()
  })

  it('gives a pressed tab the press feedback, with its tooltip wired in the rail', async () => {
    bridge.config.nav_pane_collapsed = true
    const user = userEvent.setup()
    await renderApp()
    const tab = screen.getByTestId(`nav-tab-${AppTabs.chat}`)
    fireEvent.pointerDown(tab)
    expect(tab).toHaveAttribute('data-pressed', 'true')
    fireEvent.pointerUp(tab)
    expect(tab).not.toHaveAttribute('data-pressed')

    await user.hover(screen.getByTestId(`nav-tab-${AppTabs.prompts}`))
    expect(await screen.findByRole('tooltip')).toHaveTextContent('Prompts')
  })
})

describe('Signal: history lives in the sidebar', () => {
  it('reaches history through the rail and its drawer once the sidebar is a rail', async () => {
    bridge.config.nav_pane_collapsed = true
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    expect(screen.getByTestId('history-slot').style.width).toBe('0px')

    const rail = within(screen.getByTestId('nav-footer')).getByTestId('collapsed-history-rail')
    await user.click(within(rail).getByTestId('rail-expand-history'))
    expect(await screen.findByTestId('drawer-left')).toBeInTheDocument()
    expect(useShellStore.getState().historyVisible).toBe(true)
  })

  it('toggles the history drawer with Ctrl+H while the sidebar is a rail', async () => {
    bridge.config.nav_pane_collapsed = true
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    await user.keyboard('{Control>}h{/Control}')
    await waitFor(() => expect(useShellStore.getState().narrowHistoryOpen).toBe(true))
    expect(useShellStore.getState().historyVisible).toBe(true)
  })
})

/**
 * The shell stylesheet's rule that turns Signal's title bar into `auto 1fr auto`, so a
 * compact search fills the centre column instead of keeping its max-content width.
 */
function signalCompactTitleBarSelector(): string {
  const css = readFileSync(join('src', 'renderer', 'src', 'components', 'shell', 'shell.css'), 'utf8')
  const rule = /([^{}]+)\{\s*grid-template-columns:\s*auto minmax\(0, 1fr\) auto;/.exec(css)
  const selector = rule?.[1]?.replace(/\/\*[\s\S]*?\*\//g, '').trim()
  if (!selector) throw new Error('shell.css has no compact title-bar grid rule')
  return selector
}

describe('Signal: the compact search fills the title bar centre', () => {
  it('marks the title bar so the compact grid rule applies below searchCompactBelow', async () => {
    const compactBelow = DESIGN_LAYOUT.signal.shell.searchCompactBelow
    setViewport(compactBelow - 1)
    await renderApp()
    const selector = signalCompactTitleBarSelector()
    await waitFor(() => expect(screen.getByTestId('title-bar').matches(selector)).toBe(true))

    act(() => setViewport(compactBelow))
    await waitFor(() => expect(screen.getByTestId('title-bar').matches(selector)).toBe(false))
  })
})

describe('Workbench: the history toggle on a tab without history', () => {
  it('stays in the title bar, disabled', async () => {
    bridge.config.design_style = 'workbench'
    const user = userEvent.setup()
    await renderApp()
    const toggle = screen.getByTestId('toggle-history')
    expect(toggle).toHaveAttribute('aria-disabled', 'true')
    await user.click(toggle)
    expect(useShellStore.getState().historyVisible).toBe(true)
  })
})

/** The light or dark mode ThemeProvider resolved, as it marks it on `<html>`. */
function activeMode(): 'light' | 'dark' {
  return document.documentElement.dataset['theme'] === 'light' ? 'light' : 'dark'
}

describe('theme', () => {
  it('applies the resolved palette to CSS variables', async () => {
    await renderApp()
    const accentText = document.documentElement.style.getPropertyValue('--accent-text')
    expect(accentText).toMatch(/^#[0-9a-fA-F]{6}$/)
  })

  it.each(DESIGN_STYLES)(
    'paints every contract token on <html>, and no legacy name, in %s',
    async (design) => {
      bridge.config.design_style = design
      await renderApp()
      await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))
      const style = document.documentElement.style
      for (const name of COLOR_TOKEN_NAMES) {
        expect(isPaintableColor(style.getPropertyValue(tokenVar(name))), name).toBe(true)
      }
      // The legacy bridge is gone: nothing on <html> carries an old name.
      const inline = Array.from({ length: style.length }, (_, i) => style.item(i))
      expect(inline.filter((name) => name.startsWith('--c-'))).toEqual([])
      expect(style.getPropertyValue('--c-primary')).toBe('')
      // A new install is on `signature`, the design's own colours.
      expect(bridge.config.theme_name).toBe('signature')
      expect(style.getPropertyValue('--accent')).toBe(
        resolveDesignTokens(design, activeMode(), 'signature').colors.accent
      )
    }
  )

  it('paints nothing of its own over the window background until the stored config arrives', async () => {
    // jsdom has no matchMedia, so the system reads as dark; the stored choice
    // is explicit light Workbench, which is what MAIN painted the window with.
    bridge.config.theme_mode = 'light'
    bridge.config.design_style = 'workbench'
    const root = document.documentElement
    root.removeAttribute('style')
    delete root.dataset['theme']
    root.dataset['design'] = 'signal'
    let release = (): void => {}
    const gate = new Promise<void>((resolve) => {
      release = resolve
    })
    vi.mocked(window.api.config.get).mockImplementationOnce(async () => {
      await gate
      return redactConfig(bridge.config)
    })

    render(<App />)
    const loading = screen.getByTestId('app-loading')
    // No colour of a design or mode the user did not pick: not the loader's
    // fill, not an inline token, not a dark colour scheme on <html>.
    expect(loading.style.background).not.toMatch(/var\(/)
    expect(root.style.getPropertyValue('--surface-app')).toBe('')
    expect(root.style.colorScheme).toBe('')
    expect(root.dataset['theme']).toBeUndefined()

    release()
    await waitFor(() => expect(root.dataset['theme']).toBe('light'))
    expect(root.dataset['design']).toBe('workbench')
    expect(root.style.getPropertyValue('--surface-app')).toBe(
      resolveDesignTokens('workbench', 'light', 'signature').colors['surface-app']
    )
  })

  it('changes the accent when design_style changes, without a reload', async () => {
    await renderApp()
    const style = document.documentElement.style
    const accent = style.getPropertyValue('--accent')
    const accentText = style.getPropertyValue('--accent-text')
    expect(accent).toBe(resolveDesignTokens('signal', activeMode(), 'signature').colors.accent)

    await useConfigStore.getState().patch({ design_style: 'workbench' })
    await waitFor(() => expect(style.getPropertyValue('--accent')).not.toBe(accent))
    expect(style.getPropertyValue('--accent')).toBe(
      resolveDesignTokens('workbench', activeMode(), 'signature').colors.accent
    )
    expect(style.getPropertyValue('--accent-text')).not.toBe(accentText)
    expect(document.documentElement.dataset['design']).toBe('workbench')
  })

  it('keeps unsent chat text across a design switch: nothing remounts', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    const composer = await screen.findByTestId('chat-composer')
    await user.type(composer, 'words not sent yet')
    const body = screen.getByTestId('page-body')

    await useConfigStore.getState().patch({ design_style: 'workbench' })
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe('workbench'))

    expect(screen.getByTestId('chat-composer')).toBe(composer)
    expect(screen.getByTestId('page-body')).toBe(body)
    expect(composer).toHaveValue('words not sent yet')
  })

  it('keeps the history and settings panels mounted across a design switch, both ways', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    const history = await screen.findByTestId('history-panel')
    const sidebar = screen.getByTestId('sidebar')
    const body = screen.getByTestId('page-body')

    for (const design of ['workbench', 'signal'] as const) {
      await useConfigStore.getState().patch({ design_style: design })
      await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))
      expect(screen.getByTestId('history-panel')).toBe(history)
      expect(screen.getByTestId('sidebar')).toBe(sidebar)
      expect(screen.getByTestId('page-body')).toBe(body)
    }
  })

  it('lists Signature first in the theme menu, each card a thumbnail in that theme colours', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('theme-palette'))
    await screen.findByTestId('theme-option-signature')

    // The eleven presets in picker order, then the custom theme.
    const options = screen.getAllByTestId(/^theme-option-/)
    expect(options.map((option) => option.getAttribute('data-testid'))).toEqual([
      ...DESIGN_THEME_IDS.map((id) => `theme-option-${id}`),
      'theme-option-custom'
    ])
    expect(options[0]).toHaveAccessibleName('Signature')
    expect(options[0]).toHaveAttribute('aria-checked', 'true')
    for (const id of DESIGN_THEME_IDS) {
      const option = screen.getByTestId(`theme-option-${id}`)
      expect(option).toHaveAttribute('role', 'radio')
      expect(option).toHaveAccessibleName(DESIGN_THEME_LABELS[id])
      // The thumbnail is painted with the colours the resolver gives that theme.
      const thumb = option.querySelector<HTMLElement>('.shell-theme-thumb')
      const colors = resolveDesignTokens('signal', activeMode(), id).colors
      expect(thumb, id).toHaveAttribute('aria-hidden', 'true')
      expect(thumb?.style.getPropertyValue('--thumb-accent'), id).toBe(colors.accent)
      expect(thumb?.style.getPropertyValue('--thumb-bg'), id).toBe(colors['surface-app'])
      expect(thumb?.style.getPropertyValue('--thumb-ink'), id).toBe(colors.fg)
      // Its name is written on the card.
      expect(option).toHaveTextContent(DESIGN_THEME_LABELS[id])
    }

    await user.click(screen.getByTestId('theme-option-stitch'))
    await waitFor(() => expect(bridge.config.theme_name).toBe('stitch'))
    // The popover stays open while the window repaints behind it.
    await waitFor(() => expect(screen.getByTestId('theme-option-stitch')).toHaveAttribute('aria-checked', 'true'))
    await user.click(screen.getByTestId('theme-option-signature'))
    await waitFor(() => expect(bridge.config.theme_name).toBe('signature'))
  })

  it('cycles theme mode from the title bar and persists it', async () => {
    const user = userEvent.setup()
    await renderApp()
    expect(bridge.config.theme_mode).toBe('system')
    await user.click(screen.getByTestId('cycle-theme'))
    await waitFor(() => expect(bridge.config.theme_mode).toBe('light'))
    await user.click(screen.getByTestId('cycle-theme'))
    await waitFor(() => expect(bridge.config.theme_mode).toBe('dark'))
    await user.click(screen.getByTestId('cycle-theme'))
    await waitFor(() => expect(bridge.config.theme_mode).toBe('system'))
  })

  it('picks a palette from the title bar menu', async () => {
    const user = userEvent.setup()
    await renderApp()
    expect(screen.queryByRole('radio', { name: 'Forest Green' })).toBeNull()

    await user.click(screen.getByTestId('theme-palette'))
    await user.click(await screen.findByRole('radio', { name: 'Forest Green' }))
    await waitFor(() => expect(bridge.config.theme_name).toBe('forest'))
    // The chosen card is the one marked, and the only tab stop of the grid.
    const forest = await screen.findByRole('radio', { name: 'Forest Green' })
    await waitFor(() => expect(forest).toHaveAttribute('aria-checked', 'true'))
    expect(forest).toHaveAttribute('tabindex', '0')
    expect(screen.getByRole('radio', { name: 'Signature' })).toHaveAttribute('tabindex', '-1')
  })

  it('moves the theme choice through the card grid with the arrow keys', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('theme-palette'))
    const first = await screen.findByTestId(`theme-option-${DESIGN_THEME_IDS[0]}`)
    first.focus()
    await user.keyboard('{ArrowRight}')
    await waitFor(() => expect(bridge.config.theme_name).toBe(DESIGN_THEME_IDS[1]))
    expect(screen.getByTestId(`theme-option-${DESIGN_THEME_IDS[1]}`)).toHaveFocus()
    // Three cards a row: down moves one row, End and Home jump to the ends.
    await user.keyboard('{ArrowDown}')
    await waitFor(() => expect(bridge.config.theme_name).toBe(DESIGN_THEME_IDS[1 + THEME_GRID_COLUMNS]))
    await user.keyboard('{ArrowUp}')
    await waitFor(() => expect(bridge.config.theme_name).toBe(DESIGN_THEME_IDS[1]))
    // End lands on the last card, Custom; Home comes back to Signature.
    await user.keyboard('{End}')
    await waitFor(() => expect(bridge.config.theme_name).toBe(CUSTOM_THEME_NAME))
    expect(screen.getByTestId('theme-option-custom')).toHaveFocus()
    await user.keyboard('{Home}')
    await waitFor(() => expect(bridge.config.theme_name).toBe(DESIGN_THEME_IDS[0]))
    expect(first).toHaveFocus()
  })

  it('starts the custom theme from the accent in use, then repaints as a colour is picked', async () => {
    const user = userEvent.setup()
    await renderApp()
    const accent = document.documentElement.style.getPropertyValue('--accent')
    await user.click(screen.getByTestId('theme-palette'))
    // No colour row until Custom is the theme.
    expect(screen.queryByTestId('theme-custom-color')).toBeNull()

    const custom = await screen.findByTestId('theme-option-custom')
    expect(custom).toHaveAccessibleName('Custom')
    await user.click(custom)
    await waitFor(() => expect(bridge.config.theme_name).toBe(CUSTOM_THEME_NAME))
    // Seeded with the accent the window wore, so choosing Custom alone changes no colour.
    expect(bridge.config.custom_accent_color).toBe(accent)
    await waitFor(() => expect(custom).toHaveAttribute('aria-checked', 'true'))
    expect(screen.getByTestId('theme-option-signature')).toHaveAttribute('aria-checked', 'false')

    const well = await screen.findByTestId('theme-custom-color')
    expect(well).toHaveValue(accent)
    expect(well).toHaveAccessibleName('Custom accent colour')

    // Typing a hex repaints at once and is saved once it has rested.
    const hex = screen.getByTestId('theme-custom-hex')
    await user.clear(hex)
    await user.type(hex, 'D6336C')
    const painted = resolveDesignTokens('signal', activeMode(), CUSTOM_THEME_NAME, '#d6336c').colors
    await waitFor(() =>
      expect(document.documentElement.style.getPropertyValue('--accent')).toBe(painted.accent)
    )
    await waitFor(() => expect(bridge.config.custom_accent_color).toBe('#d6336c'))
    expect(well).toHaveValue('#d6336c')
    // The Custom card's thumbnail wears the colour too.
    expect(
      custom.querySelector<HTMLElement>('.shell-theme-thumb')?.style.getPropertyValue('--thumb-accent')
    ).toBe(painted.accent)

    // The colour well drives the same value.
    fireEvent.change(well, { target: { value: '#2f9e44' } })
    await waitFor(() => expect(bridge.config.custom_accent_color).toBe('#2f9e44'))

    // A preset takes over, and the stored colour stays for next time.
    await user.click(screen.getByTestId('theme-option-ocean'))
    await waitFor(() => expect(bridge.config.theme_name).toBe('ocean'))
    await waitFor(() => expect(screen.queryByTestId('theme-custom-color')).toBeNull())
    expect(bridge.config.custom_accent_color).toBe('#2f9e44')
    await user.click(screen.getByTestId('theme-option-custom'))
    await waitFor(() => expect(bridge.config.theme_name).toBe(CUSTOM_THEME_NAME))
    expect(bridge.config.custom_accent_color).toBe('#2f9e44')
  })

  it('saves a colour still resting when the theme menu closes', async () => {
    const user = userEvent.setup()
    bridge.config.theme_name = CUSTOM_THEME_NAME
    bridge.config.custom_accent_color = '#d6336c'
    await renderApp()
    await user.click(screen.getByTestId('theme-palette'))
    const well = await screen.findByTestId('theme-custom-color')

    fireEvent.change(well, { target: { value: '#1971c2' } })
    // Shown at once, not yet saved.
    expect(useConfigStore.getState().config?.custom_accent_color).toBe('#1971c2')
    expect(bridge.config.custom_accent_color).toBe('#d6336c')

    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByTestId('theme-menu')).toBeNull())
    await waitFor(() => expect(bridge.config.custom_accent_color).toBe('#1971c2'))
  })

  it('draws each design card in that design colours and arrangement', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('theme-palette'))
    for (const choice of DESIGN_CHOICES) {
      const card = await screen.findByTestId(`design-option-${choice}`)
      expect(card).toHaveAttribute('role', 'radio')
      const thumb = card.querySelector<HTMLElement>('.shell-theme-thumb')
      expect(thumb, choice).toHaveAttribute('data-choice', choice)
      expect(thumb?.style.getPropertyValue('--thumb-accent'), choice).toBe(
        resolveDesignTokens(choice, activeMode(), 'signature').colors.accent
      )
    }
  })

  it('sets the colour mode from the theme menu', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('theme-palette'))
    await user.click(await screen.findByTestId('theme-mode-option-dark'))
    await waitFor(() => expect(bridge.config.theme_mode).toBe('dark'))
    expect(screen.getByTestId('theme-mode-option-dark')).toHaveAttribute('aria-checked', 'true')
  })

  it('starts in Signal and marks it on <html>', async () => {
    await renderApp()
    expect(bridge.config.design_style).toBe('signal')
    expect(document.documentElement.dataset['design']).toBe('signal')
  })

  it('switches design from the title bar menu, which still lists every palette', async () => {
    const user = userEvent.setup()
    await renderApp()

    await user.click(screen.getByTestId('theme-palette'))
    const signal = await screen.findByTestId('design-option-signal')
    const workbench = screen.getByTestId('design-option-workbench')
    expect(signal).toHaveAttribute('aria-checked', 'true')
    expect(workbench).toHaveAttribute('aria-checked', 'false')
    for (const id of DESIGN_THEME_IDS) {
      expect(screen.getByRole('radio', { name: DESIGN_THEME_LABELS[id] })).toBeInTheDocument()
    }

    await user.click(workbench)
    await waitFor(() => expect(bridge.config.design_style).toBe('workbench'))
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe('workbench'))

    // Still open, now on Workbench, still listing every palette.
    expect(await screen.findByTestId('design-option-workbench')).toHaveAttribute(
      'aria-checked',
      'true'
    )
    for (const id of DESIGN_THEME_IDS) {
      expect(screen.getByRole('radio', { name: DESIGN_THEME_LABELS[id] })).toBeInTheDocument()
    }
  })

  it('keeps the page body mounted across a design switch', async () => {
    await renderApp()
    const body = screen.getByTestId('page-body')
    await useConfigStore.getState().patch({ design_style: 'workbench' })
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe('workbench'))
    expect(screen.getByTestId('page-body')).toBe(body)
  })

  it("switches to Stitch: Signal's layout under Stitch's colours", async () => {
    const user = userEvent.setup()
    await renderApp()
    const signalAccent = document.documentElement.style.getPropertyValue('--accent')

    await user.click(screen.getByTestId('theme-palette'))
    const stitch = await screen.findByTestId('design-option-stitch')
    expect(stitch).toHaveTextContent('Stitch')
    expect(stitch).toHaveAttribute('aria-checked', 'false')

    await user.click(stitch)
    await waitFor(() => expect(bridge.config.design_style).toBe('stitch'))
    await waitFor(() => expect(document.documentElement.dataset['skin']).toBe('stitch'))
    // The structure stays Signal's, so every Signal rule and arrangement applies.
    expect(document.documentElement.dataset['design']).toBe('signal')
    expect(document.documentElement.style.getPropertyValue('--accent')).not.toBe(signalAccent)
    expect(await screen.findByTestId('design-option-stitch')).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByTestId('design-option-signal')).toHaveAttribute('aria-checked', 'false')

    await user.click(screen.getByTestId('design-option-workbench'))
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe('workbench'))
    expect(document.documentElement.dataset['skin']).toBeUndefined()
  })

  it('keeps the page body mounted across a switch to Stitch and back', async () => {
    await renderApp()
    const body = screen.getByTestId('page-body')
    await useConfigStore.getState().patch({ design_style: 'stitch' })
    await waitFor(() => expect(document.documentElement.dataset['skin']).toBe('stitch'))
    expect(screen.getByTestId('page-body')).toBe(body)
    await useConfigStore.getState().patch({ design_style: 'signal' })
    await waitFor(() => expect(document.documentElement.dataset['skin']).toBeUndefined())
    expect(screen.getByTestId('page-body')).toBe(body)
  })

  it('repaints when the palette changes', async () => {
    await renderApp()
    const before = document.documentElement.style.getPropertyValue('--accent-text')
    await useConfigStore.getState().patch({ theme_name: 'forest' })
    await waitFor(() => {
      expect(document.documentElement.style.getPropertyValue('--accent-text')).not.toBe(before)
    })
  })
})

describe('window controls', () => {
  it('routes minimize, maximize and close through the bridge', async () => {
    const user = userEvent.setup()
    await renderApp()

    await user.click(screen.getByTestId('window-minimize'))
    expect(window.api.window.minimize).toHaveBeenCalled()

    await user.click(screen.getByTestId('window-maximize'))
    expect(window.api.window.toggleMaximize).toHaveBeenCalled()

    await user.click(screen.getByTestId('window-close'))
    expect(window.api.window.close).toHaveBeenCalled()
  })
})

describe('command palette', () => {
  it('opens with Ctrl+K and lists conversations', async () => {
    bridge.conversations.push({
      id: 'c1',
      folderId: null,
      title: 'Sunset prompt',
      createdAt: 0,
      modifiedAt: Date.now(),
      pinned: false
    })
    const user = userEvent.setup()
    await renderApp()

    await user.keyboard('{Control>}k{/Control}')
    const palette = await screen.findByTestId('command-palette')
    expect(await within(palette).findByText('Sunset prompt')).toBeInTheDocument()
  })
})

describe('command palette design actions', () => {
  it('lists an action for each design, marks the current one, and patches the config', async () => {
    const user = userEvent.setup()
    await renderApp()

    await user.keyboard('{Control>}k{/Control}')
    const palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByTestId('command-palette-input'), 'design')

    const signal = await within(palette).findByTestId('palette-row-action:design-signal')
    const workbench = within(palette).getByTestId('palette-row-action:design-workbench')
    expect(within(signal).getByText('Design: Signal')).toBeInTheDocument()
    expect(within(signal).getByText('Action · Current design')).toBeInTheDocument()
    expect(within(workbench).getByText('Design: Workbench')).toBeInTheDocument()
    expect(within(workbench).queryByText('Action · Current design')).toBeNull()

    await user.click(workbench)
    await waitFor(() => expect(bridge.config.design_style).toBe('workbench'))
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe('workbench'))
    await waitFor(() => expect(screen.queryByTestId('command-palette')).toBeNull())

    // Reopened, the mark has moved, and the other design switches back.
    await user.keyboard('{Control>}k{/Control}')
    const again = await screen.findByTestId('command-palette')
    await user.type(within(again).getByTestId('command-palette-input'), 'design')
    const back = await within(again).findByTestId('palette-row-action:design-signal')
    expect(
      within(
        within(again).getByTestId('palette-row-action:design-workbench')
      ).getByText('Action · Current design')
    ).toBeInTheDocument()
    await user.click(back)
    await waitFor(() => expect(bridge.config.design_style).toBe('signal'))
  })

  it('lists Stitch beside the two designs', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{Control>}k{/Control}')
    const palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByTestId('command-palette-input'), 'design')
    const stitch = await within(palette).findByTestId('palette-row-action:design-stitch')
    expect(within(stitch).getByText('Design: Stitch')).toBeInTheDocument()
    await user.click(stitch)
    await waitFor(() => expect(bridge.config.design_style).toBe('stitch'))
  })

  it('lists an action for each theme and for Custom, and marks the one in use', async () => {
    const user = userEvent.setup()
    await renderApp()
    const accent = document.documentElement.style.getPropertyValue('--accent')

    await user.keyboard('{Control>}k{/Control}')
    const palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByTestId('command-palette-input'), 'theme:')
    for (const id of DESIGN_THEME_IDS) {
      const row = await within(palette).findByTestId(`palette-row-action:theme-${id}`)
      expect(within(row).getByText(`Theme: ${DESIGN_THEME_LABELS[id]}`)).toBeInTheDocument()
    }
    const signature = within(palette).getByTestId('palette-row-action:theme-signature')
    expect(within(signature).getByText('Action · Current theme')).toBeInTheDocument()
    const forest = within(palette).getByTestId('palette-row-action:theme-forest')
    expect(within(forest).queryByText('Action · Current theme')).toBeNull()

    await user.click(forest)
    await waitFor(() => expect(bridge.config.theme_name).toBe('forest'))
    await waitFor(() => expect(screen.queryByTestId('command-palette')).toBeNull())

    // Custom starts from the accent in use, as the card in the theme menu does.
    await user.keyboard('{Control>}k{/Control}')
    const again = await screen.findByTestId('command-palette')
    await user.type(within(again).getByTestId('command-palette-input'), 'theme: custom')
    const custom = await within(again).findByTestId('palette-row-action:theme-custom')
    expect(within(custom).getByText('Theme: Custom')).toBeInTheDocument()
    const forestAccent = document.documentElement.style.getPropertyValue('--accent')
    expect(forestAccent).not.toBe(accent)
    await user.click(custom)
    await waitFor(() => expect(bridge.config.theme_name).toBe(CUSTOM_THEME_NAME))
    expect(bridge.config.custom_accent_color).toBe(forestAccent)
  })
})

describe('keyboard shortcuts dialog', () => {
  it('opens with F1 and documents every tab accelerator', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{F1}')

    const dialog = await screen.findByTestId('shortcuts-dialog')
    for (let i = 0; i < 9; i += 1) {
      expect(within(dialog).getByText(`Ctrl+${i + 1}`)).toBeInTheDocument()
    }
    expect(within(dialog).getByText('Search everything')).toBeInTheDocument()
  })

  it('rewrites the Enter row as the preference flips', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{F1}')

    const dialog = await screen.findByTestId('shortcuts-dialog')
    expect(within(dialog).getAllByText('New line')).toHaveLength(2)

    await user.click(within(dialog).getByRole('switch', { name: 'Send message with Enter' }))
    await waitFor(() => expect(within(dialog).getAllByText('Send message')).toHaveLength(2))
  })
})

describe('shell drag-and-drop', () => {
  /**
   * `_wrapWithDropTarget` wraps the whole page body,
   * not the Chat route. Only the Chat root used to handle drops, so a file
   * dropped anywhere else hit Chromium's default action — a top-level
   * navigation to `file://…` that replaced the app with the dropped file.
   */
  function fileDrag(): DataTransfer {
    // jsdom has no DataTransfer constructor; only `types` and `files` are read.
    return { types: ['Files'], files: [], getData: () => '' } as unknown as DataTransfer
  }

  it('steps aside over Chat, whose composer draws the drop target', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))

    const body = screen.getByTestId('page-body')
    fireEvent.dragEnter(body, { dataTransfer: fileDrag() })

    // The composer claims the drag-over visual (page-drop.ts); the shell still routes the drop.
    expect(await screen.findByTestId('composer-drop-layer')).toHaveTextContent('Drop to attach')
    expect(screen.queryByTestId('shell-drop-overlay')).toBeNull()
  })

  it('shows the refusing overlay over a tab that takes no files', async () => {
    const user = userEvent.setup()
    await renderApp()
    // Flutter's accepting set is Chat…SVG Studio, so Bulk Analysis — which
    // takes its inputs through its own picker — must refuse a drop.
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.bulkAnalysis}`))

    const body = screen.getByTestId('page-body')
    fireEvent.dragEnter(body, { dataTransfer: fileDrag() })

    const overlay = await screen.findByTestId('shell-drop-overlay')
    expect(
      within(overlay).getByText('This tab does not accept dropped files')
    ).toBeInTheDocument()
  })

  it('hides the overlay again once the drag leaves', async () => {
    await renderApp()
    const body = screen.getByTestId('page-body')

    fireEvent.dragEnter(body, { dataTransfer: fileDrag() })
    expect(await screen.findByTestId('shell-drop-overlay')).toBeInTheDocument()

    fireEvent.dragLeave(body, { dataTransfer: fileDrag() })
    await waitFor(() =>
      expect(screen.queryByTestId('shell-drop-overlay')).not.toBeInTheDocument()
    )
  })

  it('reports the refusal on a tab that cannot take files', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.bulkAnalysis}`))

    fireEvent.drop(screen.getByTestId('page-body'), { dataTransfer: fileDrag() })

    expect(
      await screen.findByText('Drag-and-drop is not supported on this tab.')
    ).toBeInTheDocument()
  })
})

describe('modal keyboard ownership', () => {
  /**
   * main_screen.dart:130-131 — "anything modal on top owns the keyboard; do not
   * act behind it". Base UI traps focus but not window-level listeners, so
   * without the guard Ctrl+1-9 navigated the tab underneath an open dialog.
   */
  it('does not navigate tabs while a dialog is open', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{F1}')
    await screen.findByTestId('shortcuts-dialog')

    const before = useShellStore.getState().selectedIndex
    await user.keyboard('{Control>}5{/Control}')

    expect(useShellStore.getState().selectedIndex).toBe(before)
    expect(screen.getByTestId('shortcuts-dialog')).toBeInTheDocument()
  })

  it('navigates again once the dialog closes', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{F1}')
    await screen.findByTestId('shortcuts-dialog')
    await user.keyboard('{Escape}')
    await waitFor(() =>
      expect(screen.queryByTestId('shortcuts-dialog')).not.toBeInTheDocument()
    )

    await user.keyboard('{Control>}5{/Control}')
    await waitFor(() =>
      expect(useShellStore.getState().selectedIndex).toBe(AppTabs.storyboard)
    )
  })
})

describe('nav pane footer', () => {
  it('opens the shortcuts dialog from the pane, not only from Ctrl+/', async () => {
    const user = userEvent.setup()
    await renderApp()

    await user.click(screen.getByTestId('nav-shortcuts'))
    expect(await screen.findByTestId('shortcuts-dialog')).toBeInTheDocument()
  })
})

/**
 * The resizable-panel overflow fixes. Both panels are user-resizable down
 * to a minimum that is narrower than the natural width of their header rows;
 * before the fix the title and the trailing buttons overran the row.
 *
 * jsdom performs no layout, so these assert the *contract* that keeps the row
 * inside its box — the title yields its space and ellipsises, and every item in
 * the sidebar footer can shrink — rather than a measured pixel width, which
 * would be identically zero for every element here.
 */
describe.each(DESIGN_STYLES)('panels at their minimum resizable width in %s', (design) => {
  const row = shellRow(design)
  beforeEach(() => {
    bridge.config.design_style = design
  })

  it('lays out the history panel title so it ellipsises instead of overflowing', async () => {
    // `AppShell` seeds the panel widths from the persisted config on first
    // render, so the minimum has to be in the config, not only in the store.
    bridge.config.history_panel_width = row.history.min
    const user = userEvent.setup()
    await renderApp()
    // The panel only exists on a tab that has history.
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))

    const slot = await screen.findByTestId('history-slot')
    await waitFor(() =>
      expect(slot.style.width).toBe(`${row.history.min}px`)
    )

    const panel = await screen.findByTestId('history-panel')
    // Signal's eyebrow reads "History"; Workbench's card names the tab's list.
    const title = within(panel).getByRole('heading', { name: design === 'workbench' ? 'Chats' : 'History' })
    // `Expanded(child: Text(maxLines: 1, overflow: ellipsis))` — the title
    // takes the remaining space and truncates; a fixed-width title plus a
    // spacer cannot give anything back.
    expect(title.className).toContain('flex-1')
    expect(title.className).toContain('truncate')

    // The two trailing controls are still present at the minimum width.
    expect(within(panel).getByTestId('history-options')).toBeInTheDocument()
    expect(within(panel).getByTestId('history-collapse')).toBeInTheDocument()
  })

  it('keeps the sidebar footer links on one line inside the panel at its minimum width', async () => {
    bridge.config.settings_sidebar_width = row.settings.min
    await renderApp()

    const slot = await screen.findByTestId('settings-slot')
    await waitFor(() => expect(slot.style.width).toBe(`${row.settings.min}px`))

    const footer = await screen.findByTestId('sidebar-footer-links')
    // `FittedBox(fit: BoxFit.scaleDown)` — the row never wraps and never spills.
    expect(footer.className).not.toContain('flex-wrap')
    expect(footer.className).toContain('overflow-hidden')
    expect(footer.className).toContain('min-w-0')

    const links = within(footer).getAllByRole('button')
    expect(links.map((b) => b.textContent)).toEqual(['GitHub'])
    for (const link of links) {
      expect(link.className).toContain('min-w-0')
      expect(link.className).toContain('truncate')
    }
  })
})

/**
 * the two resize handles are window splitters in
 * both designs. They take focus, report the panel's width and its limits in px, move by
 * the design's step from the arrow keys, jump to the limits on Home and End, reset on a
 * double-click, and write the width through the shell's 400ms debounce.
 */
/**
 * jsdom has no PointerEvent, and the generic event Testing Library falls back to carries no
 * coordinates; a MouseEvent of the pointer type does, and React's pointer handlers take it.
 */
function pointer(type: 'pointerdown' | 'pointermove' | 'pointerup', target: EventTarget, clientX: number): void {
  act(() => {
    target.dispatchEvent(new MouseEvent(type, { clientX, bubbles: true, cancelable: true }))
  })
}

describe.each(DESIGN_STYLES)('resize handles in %s', (design) => {
  const row = shellRow(design)
  beforeEach(() => {
    bridge.config.design_style = design
  })

  async function chatAtWideWidth(): Promise<{ history: HTMLElement; settings: HTMLElement }> {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    await screen.findByTestId('history-panel')
    return {
      history: screen.getByTestId('shell-history-handle'),
      settings: screen.getByTestId('shell-settings-handle')
    }
  }

  it('says what each handle is and exposes its current, minimum and maximum width', async () => {
    const { history, settings } = await chatAtWideWidth()
    const historyNow = effectiveHistoryWidth(design, LAYOUT.historyPanelWidth)
    const settingsNow = effectiveSettingsWidth(design, LAYOUT.sidebarWidth)

    expect(history).toHaveAttribute('role', 'separator')
    expect(history).toHaveAttribute('aria-orientation', 'vertical')
    expect(history).toHaveAttribute('tabindex', '0')
    expect(history).toHaveAccessibleName(row.navWidthIsHistoryWidth ? 'Resize sidebar' : 'Resize history panel')
    expect(history).toHaveAttribute('aria-valuenow', String(historyNow))
    expect(history).toHaveAttribute('aria-valuemin', String(row.history.min))
    expect(history).toHaveAttribute('aria-valuemax', String(row.history.max))

    expect(settings).toHaveAttribute('role', 'separator')
    expect(settings).toHaveAttribute('tabindex', '0')
    expect(settings).toHaveAccessibleName('Resize settings sidebar')
    expect(settings).toHaveAttribute('aria-valuenow', String(settingsNow))
    expect(settings).toHaveAttribute('aria-valuemin', String(row.settings.min))
    expect(settings).toHaveAttribute('aria-valuemax', String(row.settings.max))
  })

  it('moves the history edge with the arrow keys and persists the width through the debounce', async () => {
    const { history } = await chatAtWideWidth()
    const start = effectiveHistoryWidth(design, LAYOUT.historyPanelWidth)
    const before = bridge.config.history_panel_width

    act(() => history.focus())
    fireEvent.keyDown(history, { key: 'ArrowRight' })
    expect(history).toHaveAttribute('aria-valuenow', String(start + row.resizeStep))
    expect(useShellStore.getState().historyWidth).toBe(start + row.resizeStep)
    // Not written on the key press itself: the shell's debounce holds the write back.
    expect(bridge.config.history_panel_width).toBe(before)
    await waitFor(() => expect(bridge.config.history_panel_width).toBe(start + row.resizeStep), {
      timeout: 2000
    })

    fireEvent.keyDown(history, { key: 'ArrowLeft' })
    fireEvent.keyDown(history, { key: 'ArrowLeft' })
    expect(history).toHaveAttribute('aria-valuenow', String(start - row.resizeStep))

    fireEvent.keyDown(history, { key: 'End' })
    expect(history).toHaveAttribute('aria-valuenow', String(row.history.max))
    fireEvent.keyDown(history, { key: 'ArrowRight' })
    expect(history).toHaveAttribute('aria-valuenow', String(row.history.max))
    fireEvent.keyDown(history, { key: 'Home' })
    expect(history).toHaveAttribute('aria-valuenow', String(row.history.min))
    await waitFor(() => expect(bridge.config.history_panel_width).toBe(row.history.min), { timeout: 2000 })
  })

  it('moves the settings edge the way the arrow points: right narrows the panel at the end', async () => {
    const { settings } = await chatAtWideWidth()
    const start = effectiveSettingsWidth(design, LAYOUT.sidebarWidth)

    fireEvent.keyDown(settings, { key: 'ArrowRight' })
    expect(settings).toHaveAttribute('aria-valuenow', String(start - row.resizeStep))
    fireEvent.keyDown(settings, { key: 'ArrowLeft' })
    fireEvent.keyDown(settings, { key: 'ArrowLeft' })
    expect(settings).toHaveAttribute('aria-valuenow', String(start + row.resizeStep))
    expect(screen.getByTestId('settings-slot').style.width).toBe(px(start + row.resizeStep))
    await waitFor(() => expect(bridge.config.settings_sidebar_width).toBe(start + row.resizeStep), {
      timeout: 2000
    })
  })

  it('takes the large step with Shift only where the design has one', async () => {
    const { history } = await chatAtWideWidth()
    const start = effectiveHistoryWidth(design, LAYOUT.historyPanelWidth)
    fireEvent.keyDown(history, { key: 'ArrowRight', shiftKey: true })
    expect(history).toHaveAttribute('aria-valuenow', String(start + (row.resizeStepLarge ?? row.resizeStep)))
  })

  it('mirrors the arrow keys under right-to-left text', async () => {
    document.documentElement.setAttribute('dir', 'rtl')
    try {
      const { history, settings } = await chatAtWideWidth()
      const historyStart = effectiveHistoryWidth(design, LAYOUT.historyPanelWidth)
      const settingsStart = effectiveSettingsWidth(design, LAYOUT.sidebarWidth)
      // History is on the right now: its edge moving left widens it.
      fireEvent.keyDown(history, { key: 'ArrowLeft' })
      expect(history).toHaveAttribute('aria-valuenow', String(historyStart + row.resizeStep))
      fireEvent.keyDown(settings, { key: 'ArrowRight' })
      expect(settings).toHaveAttribute('aria-valuenow', String(settingsStart + row.resizeStep))
    } finally {
      document.documentElement.removeAttribute('dir')
    }
  })

  it('follows the pointer: dragging the settings edge towards the page widens the panel', async () => {
    const { settings } = await chatAtWideWidth()
    const start = effectiveSettingsWidth(design, LAYOUT.sidebarWidth)

    pointer('pointerdown', settings, 1000)
    expect(useShellStore.getState().settingsResizing).toBe(true)
    pointer('pointermove', window, 960)
    expect(settings).toHaveAttribute('aria-valuenow', String(start + 40))
    pointer('pointerup', window, 960)
    expect(useShellStore.getState().settingsResizing).toBe(false)
    await waitFor(() => expect(bridge.config.settings_sidebar_width).toBe(start + 40), { timeout: 2000 })
  })

  it('resets to the design default on a double-click and persists it', async () => {
    const { history, settings } = await chatAtWideWidth()
    fireEvent.keyDown(history, { key: 'End' })
    fireEvent.keyDown(settings, { key: 'End' })
    fireEvent.doubleClick(history)
    fireEvent.doubleClick(settings)
    expect(history).toHaveAttribute('aria-valuenow', String(row.history.default))
    expect(settings).toHaveAttribute('aria-valuenow', String(row.settings.default))
    await waitFor(
      () => {
        expect(bridge.config.history_panel_width).toBe(row.history.default)
        expect(bridge.config.settings_sidebar_width).toBe(row.settings.default)
      },
      { timeout: 2000 }
    )
  })

  it('collapses the panel on Enter only where the design binds it', async () => {
    const { settings } = await chatAtWideWidth()
    fireEvent.keyDown(settings, { key: 'Enter' })
    if (row.resizeEnterCollapses) {
      expect(await screen.findByTestId('collapsed-settings-rail')).toBeInTheDocument()
      expect(screen.getByTestId('toggle-sidebar')).toHaveFocus()
    } else {
      expect(useShellStore.getState().settingsCollapsed).toBe(false)
      expect(screen.getByTestId('sidebar')).toBeInTheDocument()
    }
  })
})

describe('Signal: the sidebar handle snaps to the rail', () => {
  it('folds the sidebar to its rail when dragged narrower than navRailSnapBelow', async () => {
    const row = shellRow('signal')
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    const handle = screen.getByTestId('shell-history-handle')
    const start = effectiveHistoryWidth('signal', LAYOUT.historyPanelWidth)
    const snap = row.navRailSnapBelow ?? 0

    pointer('pointerdown', handle, 400)
    // To the minimum first: held there, not snapped yet.
    pointer('pointermove', window, 400 - (start - row.history.min) - 10)
    expect(handle).toHaveAttribute('aria-valuenow', String(row.history.min))
    expect(useShellStore.getState().navCollapsed).toBe(false)

    pointer('pointermove', window, 400 - (start - snap) - 1)
    await waitFor(() => expect(screen.getByTestId('nav-pane')).toHaveAttribute('data-rail', 'true'))
    expect(useShellStore.getState().navCollapsed).toBe(true)
    // The handle left with the full sidebar and ended its drag on the way out.
    expect(screen.getByTestId('shell-history-handle')).not.toHaveAttribute('role')
    expect(useShellStore.getState().historyResizing).toBe(false)
    await waitFor(() => expect(bridge.config.nav_pane_collapsed).toBe(true), { timeout: 2000 })
  })

  it('does not snap the Workbench history card', async () => {
    bridge.config.design_style = 'workbench'
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    const handle = screen.getByTestId('shell-history-handle')
    pointer('pointerdown', handle, 400)
    pointer('pointermove', window, 100)
    pointer('pointerup', window, 100)
    expect(handle).toHaveAttribute('aria-valuenow', String(shellRow('workbench').history.min))
    expect(useShellStore.getState().navCollapsed).toBe(false)
  })
})

/**
 * Spec shell.md section 3: an open drawer is modal, so the window accelerators stand down
 * behind it, except Ctrl+H and Ctrl+B, which open and close the drawers (section 4).
 */
describe.each(DESIGN_STYLES)('drawers in %s', (design) => {
  beforeEach(() => {
    bridge.config.design_style = design
  })

  it('stands the tab shortcuts down while a drawer is open, and Ctrl+B still closes it', async () => {
    const user = userEvent.setup()
    setViewport(1000)
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    await user.keyboard('{Control>}b{/Control}')
    expect(await screen.findByTestId('drawer-right')).toBeInTheDocument()
    await waitFor(() => expect(useShellStore.getState().modalDepth).toBe(1))

    await user.keyboard('{Control>}5{/Control}')
    expect(useShellStore.getState().selectedIndex).toBe(AppTabs.chat)

    await user.keyboard('{Control>}b{/Control}')
    await waitFor(() => expect(screen.queryByTestId('drawer-right')).toBeNull())
    await waitFor(() => expect(useShellStore.getState().modalDepth).toBe(0))
    await user.keyboard('{Control>}5{/Control}')
    await waitFor(() => expect(useShellStore.getState().selectedIndex).toBe(AppTabs.storyboard))
  })

  it('closes the history drawer with Ctrl+H, the key that opened it', async () => {
    const user = userEvent.setup()
    setViewport(1000)
    await renderApp()
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    await user.keyboard('{Control>}h{/Control}')
    const drawer = await screen.findByTestId('drawer-left')
    expect(drawer).toHaveAttribute('data-shell-panel', 'history')
    await user.keyboard('{Control>}h{/Control}')
    await waitFor(() => expect(screen.queryByTestId('drawer-left')).toBeNull())
  })
})

/** Spec shell.md section 5: the collapsed settings rail keeps its three pickers in both designs. */
describe.each(DESIGN_STYLES)('the collapsed settings rail in %s', (design) => {
  beforeEach(() => {
    bridge.config.design_style = design
  })

  it('offers expand, Provider, Model, System prompt and Settings, each opening what it names', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{Control>}b{/Control}')
    const rail = await screen.findByTestId('collapsed-settings-rail')
    expect(rail).toHaveAttribute('role', 'group')
    const buttons = within(rail).getAllByRole('button')
    expect(buttons.map((b) => b.getAttribute('aria-label')?.split(':')[0])).toEqual([
      'Expand sidebar',
      'Provider',
      'Model',
      'System prompt',
      'Expand sidebar'
    ])

    await user.click(buttons[1]!)
    expect(await screen.findByRole('dialog')).toBeInTheDocument()
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

    await user.click(within(rail).getByTestId('rail-expand-sidebar'))
    expect(await screen.findByTestId('sidebar')).toBeInTheDocument()
  })
})

describe.each(DESIGN_STYLES)('the shell drop treatment in %s', (design) => {
  beforeEach(() => {
    bridge.config.design_style = design
  })

  function fileDrag(): DataTransfer {
    return { types: ['Files'], files: [], getData: () => '' } as unknown as DataTransfer
  }

  it('refuses a drop with the tab message, over a release-only tab too', async () => {
    const user = userEvent.setup()
    await renderApp()
    // Chat's and SVG Studio's composers claim the drag themselves, and their own tests cover that.
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.storyboard}`))
    fireEvent.dragEnter(screen.getByTestId('page-body'), { dataTransfer: fileDrag() })
    expect(await screen.findByTestId('shell-drop-overlay')).toHaveAttribute('data-accepts', 'false')
    fireEvent.dragLeave(screen.getByTestId('page-body'), { dataTransfer: fileDrag() })
    await waitFor(() => expect(screen.queryByTestId('shell-drop-overlay')).toBeNull())

    await user.click(screen.getByTestId(`nav-tab-${AppTabs.prompts}`))
    fireEvent.dragEnter(screen.getByTestId('page-body'), { dataTransfer: fileDrag() })
    const refusing = await screen.findByTestId('shell-drop-overlay')
    expect(refusing).toHaveAttribute('data-accepts', 'false')
    expect(within(refusing).getByRole('status')).toHaveTextContent('This tab does not accept dropped files')
  })
})

/**
 * The interface size. MAIN applies the zoom, so what the renderer owns is the
 * picker, the commands and the toast that names a size reached without the picker. One
 * result in both designs.
 */
describe.each(DESIGN_STYLES)('the interface size in %s', (design) => {
  beforeEach(() => {
    bridge.config.design_style = design
    useSnackbarStore.setState({ entries: [] })
  })

  const sizeToasts = (): string[] =>
    screen.queryAllByTestId('snackbar').map((toast) => toast.textContent)

  it('offers the five sizes in the theme menu, marks the one in use, and stores a pick without a toast', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('theme-palette'))
    const menu = await screen.findByTestId('theme-menu')

    const group = within(menu).getByRole('radiogroup', { name: 'Interface size' })
    const options = within(group).getAllByRole('radio')
    expect(options.map((option) => option.textContent)).toEqual(
      UI_ZOOM_PRESETS.map((preset) => `${preset}%`)
    )
    expect(options.map((option) => option.getAttribute('data-testid'))).toEqual(
      UI_ZOOM_PRESETS.map((preset) => `ui-zoom-option-${preset}`)
    )
    expect(within(menu).getByTestId('ui-zoom-option-100')).toHaveAttribute('aria-checked', 'true')
    expect(within(menu).getByTestId('ui-zoom-hint')).toHaveTextContent('Ctrl+Wheel for any size')

    await user.click(within(menu).getByTestId('ui-zoom-option-125'))
    await waitFor(() => expect(bridge.config.ui_zoom).toBe(125))
    await waitFor(() =>
      expect(within(menu).getByTestId('ui-zoom-option-125')).toHaveAttribute('aria-checked', 'true')
    )
    expect(within(menu).getByTestId('ui-zoom-option-100')).toHaveAttribute('aria-checked', 'false')
    // The picker is the confirmation. The menu stays open to compare sizes.
    expect(sizeToasts()).toEqual([])
    expect(screen.getByTestId('theme-menu')).toBeInTheDocument()
  })

  it('moves along the sizes with the arrow keys', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('theme-palette'))
    const current = await screen.findByTestId('ui-zoom-option-100')
    current.focus()
    await user.keyboard('{ArrowRight}')
    await waitFor(() => expect(bridge.config.ui_zoom).toBe(110))
    expect(screen.getByTestId('ui-zoom-option-110')).toHaveFocus()
    await user.keyboard('{End}')
    await waitFor(() => expect(bridge.config.ui_zoom).toBe(150))
  })

  it('names a size between two presets and marks none of them', async () => {
    bridge.config.ui_zoom = 120
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('theme-palette'))
    const menu = await screen.findByTestId('theme-menu')
    const group = within(menu).getByRole('radiogroup', { name: 'Interface size' })
    expect(within(group).queryByRole('radio', { checked: true })).toBeNull()
    // With nothing chosen the first size is the group's one tab stop.
    expect(within(group).getAllByRole('radio').map((radio) => radio.tabIndex)).toEqual([0, -1, -1, -1, -1])
    expect(within(menu).getByTestId('ui-zoom-hint')).toHaveTextContent('Now 120%. Ctrl+0 returns to 100%')
  })

  it('says a size that arrives from Ctrl + wheel or a chord in one toast, rewritten as it moves', async () => {
    await renderApp()
    // The stored size the window opened with is not news.
    expect(sizeToasts()).toEqual([])

    // What MAIN does on a notch of the wheel: it stores the size and tells the window.
    await act(async () => {
      await window.api.config.patch({ ui_zoom: 110 })
    })
    await waitFor(() => expect(sizeToasts()).toEqual(['Zoom 110%']))
    await act(async () => {
      await window.api.config.patch({ ui_zoom: 120 })
    })
    await waitFor(() => expect(sizeToasts()).toEqual(['Zoom 120%']))

    // Any other setting changing says nothing about the size.
    await act(async () => {
      await window.api.config.patch({ send_with_enter: true })
    })
    expect(sizeToasts()).toEqual(['Zoom 120%'])
  })

  it('still announces a wheel step that lands on the size last picked from the menu', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('theme-palette'))
    await user.click(await screen.findByTestId('ui-zoom-option-110'))
    await waitFor(() => expect(bridge.config.ui_zoom).toBe(110))
    expect(sizeToasts()).toEqual([])

    await act(async () => {
      await window.api.config.patch({ ui_zoom: 100 })
    })
    await waitFor(() => expect(sizeToasts()).toEqual(['Zoom 100%']))
    await act(async () => {
      await window.api.config.patch({ ui_zoom: 110 })
    })
    await waitFor(() => expect(sizeToasts()).toEqual(['Zoom 110%']))
  })

  it('reaches every size and the three zoom commands from the command palette', async () => {
    const user = userEvent.setup()
    await renderApp()

    await user.keyboard('{Control>}k{/Control}')
    let palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByTestId('command-palette-input'), 'interface size')
    for (const preset of UI_ZOOM_PRESETS) {
      const row = await within(palette).findByTestId(`palette-row-action:ui-zoom-${preset}`)
      expect(within(row).getByText(`Interface Size: ${preset}%`)).toBeInTheDocument()
    }
    expect(
      within(within(palette).getByTestId('palette-row-action:ui-zoom-100')).getByText('Action · Current size')
    ).toBeInTheDocument()
    await user.click(within(palette).getByTestId('palette-row-action:ui-zoom-150'))
    await waitFor(() => expect(bridge.config.ui_zoom).toBe(150))
    await waitFor(() => expect(screen.queryByTestId('command-palette')).toBeNull())
    // The palette has closed, so the toast is what confirms the size.
    await waitFor(() => expect(sizeToasts()).toEqual(['Zoom 150%']))

    await user.keyboard('{Control>}k{/Control}')
    palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByTestId('command-palette-input'), 'zoom')
    const zoomIn = await within(palette).findByTestId('palette-row-action:zoom-in')
    expect(within(zoomIn).getByText('Action · Ctrl+=\u200E')).toBeInTheDocument()
    expect(
      within(within(palette).getByTestId('palette-row-action:zoom-out')).getByText('Action · Ctrl+-\u200E')
    ).toBeInTheDocument()
    expect(
      within(within(palette).getByTestId('palette-row-action:zoom-reset')).getByText('Action · Ctrl+0\u200E')
    ).toBeInTheDocument()
    await user.click(zoomIn)
    await waitFor(() => expect(bridge.config.ui_zoom).toBe(160))

    await user.keyboard('{Control>}k{/Control}')
    palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByTestId('command-palette-input'), 'reset zoom')
    await user.click(await within(palette).findByTestId('palette-row-action:zoom-reset'))
    await waitFor(() => expect(bridge.config.ui_zoom).toBe(100))
  })
})
