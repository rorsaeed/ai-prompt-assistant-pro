import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { App } from '@/App'
import { LAST_TAB_ROUTE_DELAY_MS } from '@/components/shell/last-tab-route'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * the General & startup section's first tab, "Start with Windows" and the window's
 * remembered place, and the startup navigation they drive. One page in every design: each test
 * expects the same in both.
 */

let bridge: MockBridgeState

beforeEach(() => {
  sessionStorage.clear()
  useConfigStore.setState({ config: null })
  useChatStore.setState({ messages: [], currentChatId: null, draft: '', isGenerating: false })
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
    narrowSettingsOpen: false,
    modalDepth: 0
  })
  bridge = installMockBridge()
  Object.defineProperty(window, 'innerWidth', { value: 1600, configurable: true })
  window.dispatchEvent(new Event('resize'))
  window.location.hash = ''
})

async function renderAt(design: DesignStyle, hash: string): Promise<void> {
  bridge.config.design_style = design
  window.location.hash = hash
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('nav-pane')).toBeInTheDocument())
  await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))
}

describe.each(DESIGN_STYLES)('the General & startup section in %s', (design) => {
  it('draws the first tab, Start with Windows, and the window row', async () => {
    await renderAt(design, '#/settings/general')
    const panel = await screen.findByTestId('settings-page-panel')
    for (const id of ['startup-tab', 'start-with-windows', 'window-restore-bounds']) {
      expect(within(panel).getByTestId(`settings-page-row-${id}`)).toBeInTheDocument()
    }
    expect(within(panel).getByTestId('settings-page-startup-tab-home')).toHaveAttribute('aria-checked', 'true')
    expect(within(panel).getByTestId('settings-page-window-restore')).toHaveAttribute('aria-checked', 'false')
  })

  it('disables Start with Windows with its reason when MAIN reports it unavailable', async () => {
    await renderAt(design, '#/settings/general')
    const row = await screen.findByTestId('settings-page-row-start-with-windows')
    await waitFor(() => expect(row).toHaveTextContent('Available in the installed app'))
    const toggle = within(row).getByTestId('settings-page-start-with-windows')
    expect(toggle).toBeDisabled()
    expect(toggle).toHaveAttribute('aria-checked', 'false')
    expect(toggle).toHaveAccessibleDescription('Available in the installed app')
  })

  it('turns Start with Windows on through MAIN when it is available', async () => {
    const user = userEvent.setup()
    bridge.loginItem = { available: true, enabled: false, reason: null }
    await renderAt(design, '#/settings/general')
    const toggle = await screen.findByTestId('settings-page-start-with-windows')
    await waitFor(() => expect(toggle).toBeEnabled())
    await user.click(toggle)
    await waitFor(() => expect(toggle).toHaveAttribute('aria-checked', 'true'))
    expect(bridge.loginItemRequests).toEqual([true])
    expect(screen.getByTestId('settings-page-row-start-with-windows')).toHaveTextContent(
      'Opens the app when you sign in to Windows'
    )
  })

  it('patches startup_tab from First tab, and window_restore_bounds from its switch', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/general')
    await user.click(await screen.findByTestId('settings-page-startup-tab-last'))
    await waitFor(() => expect(bridge.config.startup_tab).toBe('last'))
    expect(screen.getByTestId('settings-page-startup-tab-last')).toHaveAttribute('aria-checked', 'true')

    await user.click(screen.getByTestId('settings-page-window-restore'))
    await waitFor(() => expect(bridge.config.window_restore_bounds).toBe(true))
  })

  it('finds the rows by startup and window words, in English and Arabic', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/general')
    const search = await screen.findByTestId('settings-page-search')
    for (const [query, row] of [
      ['maximize', 'window-restore-bounds'],
      ['login', 'start-with-windows'],
      ['نافذة', 'window-restore-bounds'],
      ['بدء', 'startup-tab']
    ] as const) {
      await user.clear(search)
      await user.type(search, query)
      await waitFor(() => expect(screen.getByTestId(`settings-page-row-${row}`)).toBeInTheDocument())
    }
  })
})

describe.each(DESIGN_STYLES)('the startup tab in %s', (design) => {
  it('opens the tab used last, and never paints Home first', async () => {
    bridge.config.startup_tab = 'last'
    bridge.config.last_tab_route = '/studio'
    await renderAt(design, '')
    expect(screen.getByTestId('release-only')).toBeInTheDocument()
    expect(screen.queryByTestId('home-dashboard')).toBeNull()
    expect(window.location.hash).toBe('#/studio')
  })

  it('opens Home when the first tab is Home, or the route recorded is not a tab', async () => {
    bridge.config.startup_tab = 'home'
    bridge.config.last_tab_route = '/not-a-tab'
    await renderAt(design, '')
    expect(screen.getByTestId('home-dashboard')).toBeInTheDocument()
  })

  it('opens Home for a recorded Settings route', async () => {
    bridge.config.startup_tab = 'last'
    bridge.config.last_tab_route = '/settings'
    await renderAt(design, '')
    expect(screen.getByTestId('home-dashboard')).toBeInTheDocument()
  })

  it('records the tab moved to, and never the Settings page', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/')
    await user.click(screen.getByTestId(`nav-tab-${String(AppTabs.studio)}`))
    await waitFor(() => expect(bridge.config.last_tab_route).toBe('/studio'), {
      timeout: LAST_TAB_ROUTE_DELAY_MS + 2000
    })
    await user.click(screen.getByTestId('nav-settings'))
    await screen.findByTestId('settings-page')
    await new Promise((resolve) => setTimeout(resolve, LAST_TAB_ROUTE_DELAY_MS + 200))
    expect(bridge.config.last_tab_route).toBe('/studio')
  })
})
