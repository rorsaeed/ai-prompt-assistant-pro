import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { App } from '@/App'
import { openNotificationTarget } from '@/components/shell/notification-open'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * the Notifications section (the two switches and the test button) and a clicked
 * notification opening its tab. One page in every design: each test expects the same in both.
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

describe.each(DESIGN_STYLES)('the Notifications section in %s', (design) => {
  it('draws its three rows, both switches off by default', async () => {
    await renderAt(design, '#/settings/notifications')
    const panel = await screen.findByTestId('settings-page-panel')
    for (const id of ['notify-when-done', 'notify-sound', 'test-notification']) {
      expect(within(panel).getByTestId(`settings-page-row-${id}`)).toBeInTheDocument()
    }
    expect(within(panel).getByTestId('settings-page-notify-when-done')).toHaveAttribute('aria-checked', 'false')
    expect(within(panel).getByTestId('settings-page-notify-sound')).toHaveAttribute('aria-checked', 'false')
    expect(within(panel).getByTestId('settings-page-row-notify-when-done')).toHaveTextContent(
      'Only while the app is in the background'
    )
  })

  it('keeps Play a sound disabled while notifications are off, and enables it once they are on', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/notifications')
    const sound = await screen.findByTestId('settings-page-notify-sound')
    expect(sound).toBeDisabled()
    expect(screen.getByTestId('settings-page-row-notify-sound')).toHaveTextContent('Turn on notifications first')

    await user.click(screen.getByTestId('settings-page-notify-when-done'))
    await waitFor(() => expect(bridge.config.notify_when_done).toBe(true))
    await waitFor(() => expect(sound).toBeEnabled())
    expect(screen.getByTestId('settings-page-notify-when-done')).toHaveAttribute('aria-checked', 'true')

    await user.click(sound)
    await waitFor(() => expect(bridge.config.notify_sound).toBe(true))
    expect(sound).toHaveAttribute('aria-checked', 'true')
  })

  it('sends a test notification through the preload method', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/notifications')
    await user.click(await screen.findByTestId('settings-page-test-notification'))
    await waitFor(() => expect(bridge.testNotificationCalls).toBe(1))
    expect(window.api.app.testNotification).toHaveBeenCalledTimes(1)
    expect((await screen.findAllByText('Test notification sent.')).length).toBeGreaterThan(0)
  })

  it('says so when Windows has no notifications', async () => {
    const user = userEvent.setup()
    bridge.testNotificationShown = false
    await renderAt(design, '#/settings/notifications')
    await user.click(await screen.findByTestId('settings-page-test-notification'))
    expect((await screen.findAllByText('Windows notifications are not available here.')).length).toBeGreaterThan(0)
  })

  it('is found by the page search in English and Arabic', async () => {
    const user = userEvent.setup()
    await renderAt(design, '#/settings/general')
    const search = await screen.findByTestId('settings-page-search')
    await user.type(search, 'إشعار')
    await waitFor(() => expect(screen.getByTestId('settings-page-row-notify-when-done')).toBeInTheDocument())
    await user.clear(search)
    await user.type(search, 'toast')
    await waitFor(() => expect(screen.getByTestId('settings-page-row-test-notification')).toBeInTheDocument())
  })

  it('opens the tab a clicked notification belongs to', async () => {
    await renderAt(design, '#/settings/notifications')
    await waitFor(() => expect(bridge.notificationOpenListeners.length).toBeGreaterThan(0))
    act(() => {
      for (const listener of bridge.notificationOpenListeners) listener({ route: '/studio' })
    })
    await waitFor(() => expect(window.location.hash).toBe('#/studio'))
    await waitFor(() => expect(useShellStore.getState().selectedIndex).toBe(AppTabs.studio))
  })
})

describe('openNotificationTarget', () => {
  it('navigates only to one of the nine tab routes', () => {
    const navigate = vi.fn()
    for (const target of [{ route: '/settings' }, { route: 'https://example.com' }, { route: '/chat', extra: 1 }, null, 'x']) {
      expect(openNotificationTarget(target, navigate)).toBe(false)
    }
    expect(navigate).not.toHaveBeenCalled()
    expect(openNotificationTarget({ route: '/storyboard' }, navigate)).toBe(true)
    expect(navigate).toHaveBeenCalledWith('/storyboard')
  })
})
