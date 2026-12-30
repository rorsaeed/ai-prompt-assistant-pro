import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { App } from '@/App'
import { readWholeNumberField } from '@/components/settings/rows/advanced-settings'
import { searchSettings } from '@/components/settings/settings-registry'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * the Advanced section — four request timeouts, Storyboard's concurrency and
 * "Restore defaults". One page in every design: each test expects the same in both.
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

async function renderAt(design: DesignStyle): Promise<HTMLElement> {
  bridge.config.design_style = design
  window.location.hash = '#/settings/advanced'
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('nav-pane')).toBeInTheDocument())
  await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))
  return screen.findByTestId('settings-page-panel')
}

function timeoutPatches(): unknown[] {
  return vi.mocked(window.api.config.patch).mock.calls
    .map(([patch]) => patch as Record<string, unknown>)
    .filter((patch) => 'request_timeout_seconds' in patch)
}

describe.each(DESIGN_STYLES)('the Advanced section in %s', (design) => {
  it('draws its caution, its rows and each default as a placeholder', async () => {
    const panel = await renderAt(design)
    expect(panel).toHaveAttribute('data-section', 'advanced')
    expect(within(panel).getByRole('heading', { level: 2 })).toHaveTextContent('Advanced')
    expect(panel).toHaveTextContent('Change these only if requests time out')
    for (const id of [
      'timeout-chat',
      'timeout-svg',
      'advanced-restore'
    ]) {
      expect(within(panel).getByTestId(`settings-page-row-${id}`)).toBeInTheDocument()
    }
    const placeholders = {
      'settings-page-timeout-chat': '300',
      'settings-page-timeout-svg': '300'
    }
    for (const [testId, placeholder] of Object.entries(placeholders)) {
      const field = within(panel).getByTestId(testId)
      expect(field).toHaveValue('')
      expect(field).toHaveAttribute('placeholder', placeholder)
    }
    expect(within(panel).getByTestId('settings-page-advanced-restore')).toBeDisabled()
  })

  it('saves a value in range on Enter, and the default again when the field is emptied', async () => {
    const user = userEvent.setup()
    await renderAt(design)
    const chat = screen.getByTestId('settings-page-timeout-chat')
    await user.type(chat, '900{Enter}')
    await waitFor(() => expect(bridge.config.request_timeout_seconds.chat).toBe(900))
    expect(vi.mocked(window.api.config.patch)).toHaveBeenCalledWith({ request_timeout_seconds: { chat: 900 } })
    // The other one is untouched.
    expect(bridge.config.request_timeout_seconds).toEqual({ chat: 900, svg: null })

    await user.clear(chat)
    await user.tab()
    await waitFor(() => expect(bridge.config.request_timeout_seconds.chat).toBeNull())
  })

  it('shows the range for an out-of-range value and never patches it', async () => {
    const user = userEvent.setup()
    await renderAt(design)
    const svg = screen.getByTestId('settings-page-timeout-svg')
    await user.type(svg, '5000')
    await user.tab()
    const error = await screen.findByTestId('settings-page-timeout-svg-error')
    expect(error).toHaveTextContent('Enter a whole number from 30 to 1800, or leave it empty for 300')
    expect(svg).toHaveAttribute('aria-invalid', 'true')
    expect(timeoutPatches()).toEqual([])
    expect(bridge.config.request_timeout_seconds.svg).toBeNull()

    // A value under the floor is refused the same way.
    const chat = screen.getByTestId('settings-page-timeout-chat')
    await user.type(chat, '29{Enter}')
    expect(await screen.findByTestId('settings-page-timeout-chat-error')).toHaveTextContent('from 30 to 1800')
    expect(timeoutPatches()).toEqual([])

    // Typing again clears the message; a good value then saves.
    await user.clear(svg)
    expect(screen.queryByTestId('settings-page-timeout-svg-error')).toBeNull()
    await user.type(svg, '600{Enter}')
    await waitFor(() => expect(bridge.config.request_timeout_seconds.svg).toBe(600))
  })

  it('Restore defaults patches every timeout to null', async () => {
    const user = userEvent.setup()
    bridge.config.request_timeout_seconds = { chat: 600, svg: 90 }
    await renderAt(design)
    expect(screen.getByTestId('settings-page-timeout-chat')).toHaveValue('600')

    const restore = screen.getByTestId('settings-page-advanced-restore')
    expect(restore).toBeEnabled()
    await user.click(restore)
    await waitFor(() =>
      expect(vi.mocked(window.api.config.patch)).toHaveBeenCalledWith({
        request_timeout_seconds: { chat: null, svg: null }
      })
    )
    await waitFor(() => expect(screen.getByTestId('settings-page-timeout-chat')).toHaveValue(''))
    expect(bridge.config.request_timeout_seconds).toEqual({ chat: null, svg: null })
    expect(restore).toBeDisabled()
  })
})

describe('the Advanced section’s parts', () => {
  it('reads a field as the default, a whole number in range, or invalid', () => {
    expect(readWholeNumberField('', 30, 900)).toEqual({ kind: 'default' })
    expect(readWholeNumberField('  ', 30, 900)).toEqual({ kind: 'default' })
    expect(readWholeNumberField('30', 30, 900)).toEqual({ kind: 'value', value: 30 })
    expect(readWholeNumberField(' 900 ', 30, 900)).toEqual({ kind: 'value', value: 900 })
    for (const bad of ['29', '901', '12.5', '-40', '1e3', 'abc', '60s']) {
      expect(readWholeNumberField(bad, 30, 900)).toEqual({ kind: 'invalid' })
    }
  })

  it('is found by its keywords in English and Arabic', () => {
    for (const query of ['timeout', 'slow', 'seconds', 'مهلة', 'متقدم']) {
      const sections = new Set(searchSettings(query).map((setting) => setting.section))
      expect(sections.has('advanced')).toBe(true)
    }
  })
})
