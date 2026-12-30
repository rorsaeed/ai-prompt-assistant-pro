import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { App } from '@/App'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { visibleSettingsSections } from '@/components/settings/settings-registry'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * The Settings page's frame: the route, the section list, the search and every
 * way in. One page in every design, so each test expects the same result in both.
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
    isGenerating: false,
    isCancelled: false,
    generationRunId: 0,
    activeRunId: null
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
    narrowSettingsOpen: false,
    modalDepth: 0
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

async function renderAt(design: DesignStyle, hash: string): Promise<void> {
  bridge.config.design_style = design
  window.location.hash = hash
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('nav-pane')).toBeInTheDocument())
  await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))
}

function pressCtrlComma(): void {
  fireEvent.keyDown(window, { key: ',', code: 'Comma', ctrlKey: true })
}

const FIRST = visibleSettingsSections()[0]!.id

describe.each(DESIGN_STYLES)('the Settings page in %s', (design) => {
  it('renders the section tablist, the first visible section selected', async () => {
    await renderAt(design, '#/settings')
    const list = await screen.findByTestId('settings-page-sections')
    expect(list).toHaveAttribute('role', 'tablist')
    expect(list).toHaveAttribute('aria-orientation', 'vertical')
    const tabs = within(list).getAllByRole('tab')
    expect(tabs.map((tab) => tab.getAttribute('data-testid'))).toEqual(
      visibleSettingsSections().map((section) => `settings-page-section-${section.id}`)
    )
    await waitFor(() => expect(window.location.hash).toBe(`#/settings/${FIRST}`))
    expect(screen.getByTestId(`settings-page-section-${FIRST}`)).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByTestId('settings-page-panel')).toHaveAttribute('data-section', FIRST)
  })

  it('shows every section now that each has rows, and redirects an unknown route', async () => {
    // Advanced was the last empty section until recent rows gave it rows; hiding an empty section and
    // redirecting its route is held by settings-registry.test.ts against a table of its own.
    await renderAt(design, '#/settings/advanced')
    expect(await screen.findByTestId('settings-page-section-advanced')).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByTestId('settings-page-panel')).toHaveAttribute('data-section', 'advanced')
    expect(screen.getByTestId('settings-page-section-studios')).toBeInTheDocument()
    expect(screen.getByTestId('settings-page-section-notifications')).toBeInTheDocument()

    act(() => {
      window.location.hash = '#/settings/nonsense'
    })
    await waitFor(() => expect(window.location.hash).toBe(`#/settings/${FIRST}`))
  })

  it('opens a section by its deep link', async () => {
    await renderAt(design, '#/settings/notifications')
    expect(await screen.findByTestId('settings-page-section-notifications')).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByTestId('settings-page-row-notify-when-done')).toBeInTheDocument()
  })

  it('moves between sections with the arrow keys, wrapping, and Home and End', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/input')
    const ids = visibleSettingsSections().map((section) => section.id)
    const next = ids[ids.indexOf('input') + 1]!
    const last = ids[ids.length - 1]!
    const input = await screen.findByTestId('settings-page-section-input')
    input.focus()
    await user.keyboard('{ArrowDown}')
    await waitFor(() => expect(window.location.hash).toBe(`#/settings/${next}`))
    expect(screen.getByTestId(`settings-page-section-${next}`)).toHaveFocus()
    expect(screen.getByTestId(`settings-page-section-${next}`)).toHaveAttribute('aria-selected', 'true')
    expect(screen.getByTestId(`settings-page-section-${next}`)).toHaveAttribute('tabindex', '0')
    expect(screen.getByTestId('settings-page-section-input')).toHaveAttribute('tabindex', '-1')

    await user.keyboard('{ArrowUp}')
    await waitFor(() => expect(window.location.hash).toBe('#/settings/input'))
    expect(screen.getByTestId('settings-page-section-input')).toHaveFocus()

    // Both ends wrap.
    await user.keyboard('{End}')
    await waitFor(() => expect(window.location.hash).toBe(`#/settings/${last}`))
    await user.keyboard('{ArrowDown}')
    await waitFor(() => expect(window.location.hash).toBe(`#/settings/${FIRST}`))
    await user.keyboard('{ArrowUp}')
    await waitFor(() => expect(window.location.hash).toBe(`#/settings/${last}`))
    await user.keyboard('{Home}')
    await waitFor(() => expect(window.location.hash).toBe(`#/settings/${FIRST}`))
  })

  it('searches every section, grouped by section, with an empty state; clearing returns', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/input')
    const search = await screen.findByTestId('settings-page-search')

    await user.type(search, 'NOTIF')
    const results = await screen.findByTestId('settings-page-results')
    expect(within(results).getByTestId('settings-page-results-notifications')).toBeInTheDocument()
    expect(within(results).queryByTestId('settings-page-results-input')).toBeNull()
    expect(within(results).getByTestId('settings-page-row-notify-when-done')).toBeInTheDocument()
    expect(screen.queryByTestId('settings-page-panel')).toBeNull()

    await user.clear(search)
    await user.type(search, 'enter')
    expect(within(screen.getByTestId('settings-page-results')).getByTestId('settings-page-results-input')).toBeInTheDocument()

    await user.clear(search)
    await user.type(search, 'zqxjvw')
    expect(await screen.findByTestId('settings-page-search-empty')).toHaveTextContent('No settings match')

    await user.clear(search)
    expect(await screen.findByTestId('settings-page-panel')).toHaveAttribute('data-section', 'input')
    expect(screen.queryByTestId('settings-page-results')).toBeNull()
  })

  it('selects no tab in the navigation, and runs no Home behaviour', async () => {
    await renderAt(design, '#/settings')
    await screen.findByTestId('settings-page')
    const tabs = within(screen.getByTestId('nav-pane')).getAllByRole('tab')
    expect(tabs).toHaveLength(AppTabs.count)
    for (const tab of tabs) expect(tab).toHaveAttribute('aria-selected', 'false')
    expect(useShellStore.getState().selectedIndex).toBeNull()
    expect(screen.queryByTestId('home-dashboard')).toBeNull()
    expect(screen.getByTestId('nav-settings')).toHaveAttribute('aria-current', 'page')
  })

  it('keeps one navigation tab in the Tab order while no tab is selected', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings')
    await screen.findByTestId('settings-page')
    const tabs = within(screen.getByTestId('nav-pane')).getAllByRole('tab')
    const stops = tabs.filter((tab) => tab.getAttribute('tabindex') === '0')
    expect(stops).toHaveLength(1)
    for (const tab of tabs) expect(tab).toHaveAttribute('aria-selected', 'false')

    // From that stop the arrow keys reach the other tabs, and Enter leaves the page.
    act(() => stops[0]!.focus())
    await user.keyboard('{ArrowDown}')
    expect(screen.getByTestId('nav-tab-1')).toHaveFocus()
    await user.keyboard('{Enter}')
    await waitFor(() => expect(window.location.hash).toBe('#/chat'))
  })

  it('stays on the open section when Settings is chosen again from the footer or the palette', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/notifications')
    await screen.findByTestId('settings-page')
    await waitFor(() => expect(window.location.hash).toBe('#/settings/notifications'))

    await user.click(within(screen.getByTestId('nav-footer')).getByTestId('nav-settings'))
    await screen.findByTestId('settings-page')
    expect(window.location.hash).toBe('#/settings/notifications')

    fireEvent.keyDown(window, { key: 'k', code: 'KeyK', ctrlKey: true })
    const palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByRole('combobox'), 'open settings')
    await user.click(await within(palette).findByText('Open Settings'))
    await waitFor(() => expect(screen.queryByTestId('command-palette')).toBeNull())
    expect(window.location.hash).toBe('#/settings/notifications')
  })

  // the audit found the search kept across a section chosen from the palette, so
  // the page stayed on "No settings match" under the new section's address.
  it('shows the section a palette deep link names, the search cleared, even while one is typed', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/appearance')
    await user.type(await screen.findByTestId('settings-page-search'), 'zqxjvw')
    expect(await screen.findByTestId('settings-page-search-empty')).toBeInTheDocument()

    fireEvent.keyDown(window, { key: 'k', code: 'KeyK', ctrlKey: true })
    const palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByRole('combobox'), 'settings: storage')
    await user.click(await within(palette).findByText('Settings: Storage & data'))
    await waitFor(() => expect(window.location.hash).toBe('#/settings/storage'))
    expect(await screen.findByTestId('settings-page-panel')).toHaveAttribute('data-section', 'storage')
    expect(screen.getByTestId('settings-page-search')).toHaveValue('')
    expect(screen.queryByTestId('settings-page-results')).toBeNull()
  })

  // the audit found the palette's "Toggle Settings Sidebar" writing the stored flag
  // on the page, where Ctrl+B and the title-bar toggle change nothing.
  it("changes nothing stored when the palette's Toggle Settings Sidebar is chosen on the page", async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/general')
    await screen.findByTestId('settings-page')
    const before = useShellStore.getState().settingsCollapsed
    fireEvent.keyDown(window, { key: 'k', code: 'KeyK', ctrlKey: true })
    const palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByRole('combobox'), 'toggle settings sidebar')
    await user.click(await within(palette).findByText('Toggle Settings Sidebar'))
    await waitFor(() => expect(screen.queryByTestId('command-palette')).toBeNull())
    expect(useShellStore.getState().settingsCollapsed).toBe(before)
    const patched = vi.mocked(window.api.config.patch).mock.calls.flatMap(([patch]) => Object.keys(patch))
    expect(patched).not.toContain('settings_sidebar_collapsed')
  })

  // the audit found the theme menu's "All settings…" leaving the open section for
  // the first one, where the footer's gear and the palette stay.
  it("stays on the open section when the theme menu's All settings… is chosen on the page", async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/appearance')
    await screen.findByTestId('settings-page')
    await user.click(screen.getByTestId('theme-palette'))
    await user.click(await screen.findByTestId('theme-menu-all-settings'))
    await waitFor(() => expect(screen.queryByTestId('theme-menu')).toBeNull())
    expect(window.location.hash).toBe('#/settings/appearance')
    expect(screen.getByTestId('settings-page-panel')).toHaveAttribute('data-section', 'appearance')
  })

  // design-composition.spec.ts found the rows' own English text set `dir="auto"`, so in
  // a right-to-left window it read left to right and sat against the control instead of the start
  // edge. Only what a user or a provider wrote decides its own direction: the search, a value.
  it.each(['general', 'storage', 'notifications', 'chat'])('lets the %s section’s own text take the page’s direction', async (section) => {
    await renderAt(design, `#/settings/${section}`)
    const panel = await screen.findByTestId('settings-page-panel')
    await waitFor(() => expect(panel).toHaveAttribute('data-section', section))
    const page = screen.getByTestId('settings-page')
    const auto = Array.from(page.querySelectorAll('[dir="auto"]')).filter(
      (el) => !(el instanceof HTMLInputElement) && !el.classList.contains('settings-page-value')
    )
    expect(auto.map((el) => el.outerHTML.slice(0, 80))).toEqual([])
    for (const label of Array.from(panel.querySelectorAll('.settings-page-row-label, .settings-page-row-hint'))) {
      expect(label).not.toHaveAttribute('dir')
    }
  })

  // audit: a hint takes the page's direction, so a name someone else wrote inside it
  // (a custom provider's, the feedback form's remembered name and email) must sit in a `<bdi>`, or
  // right-to-left reorders its neutral characters — `My Proxy (EU)` showed its bracket at the wrong end.
  it('isolates the chat provider’s user-written name in the studio provider hints', async () => {
    const custom = 'My Proxy (EU)'
    bridge.config.custom_providers = { [custom]: { display_name: custom, color: 0xff6366f1 } }
    bridge.config.providers[custom] = {
      api_base_url: 'http://localhost:8080',
      selected_models: []
    } as unknown as (typeof bridge.config.providers)[string]
    bridge.config.api_provider = custom
    await renderAt(design, '#/settings/studios')
    for (const row of ['svg-studio-provider', 'bulk-analysis-provider']) {
      const hint = (await screen.findByTestId(`settings-page-row-${row}`)).querySelector('.settings-page-row-hint')!
      await waitFor(() => expect(hint.textContent).toContain(custom))
      expect(Array.from(hint.querySelectorAll('bdi')).map((el) => el.textContent)).toEqual([custom])
    }
  })

  it('sets the history and Workspace panels aside, restores them on leaving, and writes neither', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/chat')
    expect(await screen.findByTestId('history-panel')).toBeInTheDocument()
    expect(screen.getByTestId('sidebar')).toBeInTheDocument()
    const before = {
      history: bridge.config.history_panel_visible,
      settings: bridge.config.settings_sidebar_collapsed
    }

    pressCtrlComma()
    await screen.findByTestId('settings-page')
    expect(screen.queryByTestId('history-panel')).toBeNull()
    expect(screen.queryByTestId('sidebar')).toBeNull()
    expect(screen.getByTestId('settings-slot')).toHaveStyle({ width: '0px' })
    expect(screen.getByTestId('toggle-sidebar')).toHaveAttribute('aria-disabled', 'true')

    // Ctrl+B and Ctrl+H on the page change nothing stored.
    fireEvent.keyDown(window, { key: 'b', code: 'KeyB', ctrlKey: true })
    fireEvent.keyDown(window, { key: 'h', code: 'KeyH', ctrlKey: true })
    await user.click(screen.getByTestId('toggle-sidebar'))

    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    expect(await screen.findByTestId('history-panel')).toBeInTheDocument()
    expect(screen.getByTestId('sidebar')).toBeInTheDocument()
    expect(bridge.config.history_panel_visible).toBe(before.history)
    expect(bridge.config.settings_sidebar_collapsed).toBe(before.settings)
    const patched = vi.mocked(window.api.config.patch).mock.calls.flatMap(([patch]) => Object.keys(patch))
    expect(patched).not.toContain('history_panel_visible')
    expect(patched).not.toContain('settings_sidebar_collapsed')
  })

  it('opens with Ctrl+, from any tab, but not behind a dialog', async () => {
    await renderAt(design, '#/prompt-fill')
    await waitFor(() => expect(screen.getByTestId(`nav-tab-${AppTabs.promptFill}`)).toHaveAttribute('aria-selected', 'true'))

    // The shortcuts sheet is open: the chord belongs to it, not to the page behind.
    fireEvent.keyDown(window, { key: 'F1', code: 'F1' })
    expect(await screen.findByTestId('shortcuts-dialog')).toBeInTheDocument()
    expect(within(screen.getByTestId('shortcuts-dialog')).getByText('Open Settings')).toBeInTheDocument()
    pressCtrlComma()
    expect(screen.queryByTestId('settings-page')).toBeNull()
    fireEvent.keyDown(screen.getByTestId('shortcuts-dialog'), { key: 'Escape', code: 'Escape' })
    await waitFor(() => expect(screen.queryByTestId('shortcuts-dialog')).toBeNull())
    await waitFor(() => expect(useShellStore.getState().modalDepth).toBe(0))

    pressCtrlComma()
    expect(await screen.findByTestId('settings-page')).toBeInTheDocument()
    await waitFor(() => expect(window.location.hash).toBe(`#/settings/${FIRST}`))
  })

  it('has nav-settings in the full and the rail footer, and it opens the page', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/')
    const footer = screen.getByTestId('nav-footer')
    expect(within(footer).getByTestId('nav-settings')).toHaveAccessibleName('Settings')
    await user.click(within(footer).getByTestId('nav-settings'))
    expect(await screen.findByTestId('settings-page')).toBeInTheDocument()

    act(() => useShellStore.getState().setNavCollapsed(true))
    await waitFor(() => expect(screen.getByTestId('nav-footer')).toHaveAttribute('data-rail', 'true'))
    expect(within(screen.getByTestId('nav-footer')).getByTestId('nav-settings')).toHaveAccessibleName('Settings')
  })

  it('reaches the page from the Workspace panel and the theme menu', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/')
    await user.click(await screen.findByTestId('settings-open-page'))
    expect(await screen.findByTestId('settings-page')).toBeInTheDocument()

    await user.click(screen.getByTestId(`nav-tab-${AppTabs.home}`))
    await waitFor(() => expect(screen.queryByTestId('settings-page')).toBeNull())
    await user.click(screen.getByTestId('theme-palette'))
    await user.click(await screen.findByTestId('theme-menu-all-settings'))
    expect(await screen.findByTestId('settings-page')).toBeInTheDocument()
    await waitFor(() => expect(screen.queryByTestId('theme-menu')).toBeNull())
  })

  it('reaches the page and each section from the command palette', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/')
    fireEvent.keyDown(window, { key: 'k', code: 'KeyK', ctrlKey: true })
    const palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByRole('combobox'), 'settings')
    expect(await within(palette).findByText('Open Settings')).toBeInTheDocument()
    for (const section of visibleSettingsSections()) {
      expect(within(palette).getByText(`Settings: ${section.label}`)).toBeInTheDocument()
    }
    // Advanced has rows now, so the palette offers it like every other section.
    expect(within(palette).getByText('Settings: Advanced')).toBeInTheDocument()
    await user.click(within(palette).getByText('Settings: Notifications'))
    await waitFor(() => expect(window.location.hash).toBe('#/settings/notifications'))
  })

  it('keeps an action ahead of a Settings section whose name contains it in the palette', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/')
    fireEvent.keyDown(window, { key: 'k', code: 'KeyK', ctrlKey: true })
    const palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByRole('combobox'), 'Settings')
    expect(await within(palette).findByTestId('palette-row-action:open-settings')).toHaveAttribute('aria-selected', 'true')
    expect(within(palette).getByText('Settings: Notifications')).toBeInTheDocument()
  })

  it('writes send_with_enter, which the composer menu shows, and the reverse', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/chat')
    expect(await screen.findByTestId('composer-send-key')).toHaveAccessibleName(/Send with Ctrl\+Enter/)

    // The composer's menu → the page.
    await user.click(screen.getByTestId('composer-send-key'))
    await user.click(await screen.findByRole('menuitemradio', { name: /^Enter sends/ }))
    await waitFor(() => expect(bridge.config.send_with_enter).toBe(true))
    pressCtrlComma()
    await waitFor(() => expect(window.location.hash).toBe(`#/settings/${FIRST}`))
    await user.click(screen.getByTestId('settings-page-section-input'))
    await waitFor(() => expect(window.location.hash).toBe('#/settings/input'))
    const toggle = await screen.findByTestId('settings-page-send-with-enter')
    expect(toggle).toHaveAttribute('aria-checked', 'true')

    // The page → the composer's menu.
    await user.click(toggle)
    await waitFor(() => expect(bridge.config.send_with_enter).toBe(false))
    expect(toggle).toHaveAttribute('aria-checked', 'false')
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))
    expect(await screen.findByTestId('composer-send-key')).toHaveAccessibleName(/Send with Ctrl\+Enter/)
    await user.click(screen.getByTestId('composer-send-key'))
    expect(await screen.findByRole('menuitemradio', { name: /^Ctrl\+Enter sends/ })).toHaveAttribute('aria-checked', 'true')
  })

  it('opens the existing Keyboard Shortcuts dialog from Input & keyboard', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/input')
    await user.click(await screen.findByTestId('settings-page-open-shortcuts'))
    expect(await screen.findByTestId('shortcuts-dialog')).toBeInTheDocument()
  })
})
