import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { App } from '@/App'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * the Studios section — what Image and Video Studio start with, "Remember my last
 * choice", and SVG Studio's and Bulk Analysis's own provider. One page in every design: each test
 * expects the same in both. Since a default's model is one button that opens the Studio's Library.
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

/** Every config patch the page sent, in order. */
function patches(): Record<string, unknown>[] {
  return vi.mocked(window.api.config.patch).mock.calls.map(([patch]) => patch as Record<string, unknown>)
}

describe.each(DESIGN_STYLES)('the Studios section in %s', (design) => {
  it('draws its groups and their rows', async () => {
    await renderAt(design, '#/settings/studios')
    const panel = await screen.findByTestId('settings-page-panel')
    for (const title of ['SVG Studio', 'Bulk Analysis']) {
      expect(within(panel).getByRole('heading', { name: title })).toBeInTheDocument()
    }
    for (const id of [
      'svg-studio-provider',
      'svg-studio-restore',
      'bulk-analysis-provider',
      'bulk-analysis-restore'
    ]) {
      expect(within(panel).getByTestId(`settings-page-row-${id}`)).toBeInTheDocument()
    }
    expect(within(panel).getByTestId('settings-page-svg-provider-chat')).toHaveAttribute('aria-checked', 'true')
  })

  it('chooses SVG Studio’s own provider without touching the chat’s, and follows the chat again', async () => {
    bridge.models = ['vector-pro'].map((id) => ({
      id,
      name: id,
      backends: [],
      supportsImage: true,
      supportsVideo: false,
      supportsAudio: false,
      supportsThinking: false
    }))
    const user = userEvent.setup()
    await renderAt(design, '#/settings/studios')
    const chat = useConfigStore.getState().config!.api_provider

    await user.click(await screen.findByTestId('settings-page-svg-provider-own'))
    const picker = await screen.findByTestId('model-picker')
    await user.click(await within(picker).findByTestId('model-chip-vector-pro'))
    await waitFor(() =>
      expect(patches()).toContainEqual({ svg_studio_provider_override: { provider: chat, model: 'vector-pro' } })
    )
    expect(patches().some((p) => 'api_provider' in p || 'providerSelectedModels' in p)).toBe(false)
    expect(await screen.findByTestId('settings-page-svg-provider-pick')).toHaveTextContent('vector-pro')

    await user.click(screen.getByTestId('settings-page-svg-restore'))
    await waitFor(() => expect(patches()).toContainEqual({ svg_studio_provider_override: null }))
  })

  it('says when Bulk Analysis’s own provider is gone and the chat’s is used', async () => {
    bridge.config.bulk_analysis_provider_override = { provider: 'Retired Box', model: 'm' }
    await renderAt(design, '#/settings/studios')
    const row = await screen.findByTestId('settings-page-row-bulk-analysis-provider')
    expect(row).toHaveTextContent('Retired Box')
    expect(row).toHaveTextContent('the chat provider is used')
  })

  it('SVG Studio runs on its own provider, says when it is gone, and links to the section', async () => {
    bridge.config.svg_studio_provider_override = { provider: 'OpenAI', model: 'gpt-special' }
    const user = userEvent.setup()
    await renderAt(design, '#/svg-studio')
    expect(await screen.findByTestId('svg-provider-model')).toHaveTextContent('OpenAI: gpt-special')
    expect(screen.queryByTestId('svg-provider-notice')).toBeNull()

    await user.click(screen.getByTestId('svg-studio-settings'))
    await waitFor(() => expect(window.location.hash).toBe('#/settings/studios'))
  })

  it('SVG Studio falls back to the chat provider, in one line, when its own is gone', async () => {
    bridge.config.svg_studio_provider_override = { provider: 'Retired Box', model: 'm' }
    await renderAt(design, '#/svg-studio')
    expect(await screen.findByTestId('svg-provider-notice')).toHaveTextContent('Retired Box')
    expect(screen.getByTestId('svg-provider-model')).not.toHaveTextContent('Retired Box')
  })
})
