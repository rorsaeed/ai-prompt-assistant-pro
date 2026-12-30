import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import userEvent, { type UserEvent } from '@testing-library/user-event'
import { useState } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, UNSLOTH_PROVIDER_ID } from '@shared/config'
import { ProvidersSetting } from '@/components/settings/rows/providers-settings'
import { SETTINGS } from '@/components/settings/settings-registry'
import { ApiSettingsDialog } from '@/components/sidebar/ApiSettingsDialog'
import { UNSLOTH_SERVER_TOOLS_CONFIRM_TEXT } from '@/components/sidebar/UnslothOptions'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { ThemeProvider } from '@/theme/ThemeProvider'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * Unsloth Studio's card in API Settings: its key (optional), its address, *Unload model
 * after response*, and *Allow Unsloth's server tools*, which asks before it is switched on and
 * nothing before it is switched off. The same card in the dialog and on the Settings page, and the
 * same in every design.
 */

let bridge: MockBridgeState

const providersRow = SETTINGS.find((setting) => setting.id === 'api-providers')!

beforeEach(() => {
  cleanup()
  sessionStorage.clear()
  useConfigStore.setState({ config: null })
  useChatStore.setState({ messages: [], isGenerating: false })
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
  window.location.hash = '#/'
})

function Hosts(): React.JSX.Element {
  const [dialogOpen, setDialogOpen] = useState(false)
  return (
    <ThemeProvider>
      <MemoryRouter>
        <ProvidersSetting setting={providersRow} />
        <button type="button" onClick={() => setDialogOpen(true)}>
          open dialog
        </button>
        <ApiSettingsDialog open={dialogOpen} onClose={() => setDialogOpen(false)} />
      </MemoryRouter>
    </ThemeProvider>
  )
}

async function renderPage(design: (typeof DESIGN_STYLES)[number]): Promise<HTMLElement> {
  bridge.config.design_style = design
  await useConfigStore.getState().load()
  render(<Hosts />)
  await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))
  return screen.findByTestId('settings-page-providers')
}

async function expand(user: UserEvent, host: HTMLElement): Promise<HTMLElement> {
  const row = within(host).getByTestId(`api-card-${UNSLOTH_PROVIDER_ID}`)
  await user.click(row.querySelector<HTMLElement>('.api-row-main')!)
  return row
}

function unsloth(): NonNullable<MockBridgeState['config']['providers'][string]> {
  const entry = bridge.config.providers[UNSLOTH_PROVIDER_ID]
  if (entry === undefined) throw new Error('no Unsloth entry')
  return entry
}

describe.each(DESIGN_STYLES)('Unsloth Studio in API Settings, in %s', (design) => {
  it('draws its card with an optional key, its address and both choices off', async () => {
    const user = userEvent.setup()
    const page = await renderPage(design)
    const row = await expand(user, page)
    expect(within(row).getAllByText('Unsloth Studio local server — API key optional').length).toBeGreaterThan(0)
    expect(within(row).getByText('API Key (optional)')).toBeInTheDocument()
    expect(within(row).getByTestId(`base-url-${UNSLOTH_PROVIDER_ID}`)).toHaveValue('http://localhost:8888')
    expect(within(row).getByTestId('unsloth-unload')).not.toBeChecked()
    expect(within(row).getByTestId('unsloth-server-tools')).not.toBeChecked()
  })

  it('saves Unload model after response at once, and the dialog shows it', async () => {
    const user = userEvent.setup()
    const page = await renderPage(design)
    const row = await expand(user, page)
    await user.click(within(row).getByTestId('unsloth-unload'))
    await waitFor(() => expect(unsloth().unload_after_response).toBe(true))
    await user.click(screen.getByRole('button', { name: 'open dialog' }))
    const dialog = await screen.findByTestId('api-settings')
    const dialogRow = await expand(user, dialog)
    expect(within(dialogRow).getByTestId('unsloth-unload')).toBeChecked()
  })

  it('asks before the server tools are switched on: Cancel keeps them off', async () => {
    const user = userEvent.setup()
    const page = await renderPage(design)
    const row = await expand(user, page)
    await user.click(within(row).getByTestId('unsloth-server-tools'))
    const confirm = await screen.findByTestId('unsloth-server-tools-confirm-dialog')
    expect(confirm).toHaveTextContent(UNSLOTH_SERVER_TOOLS_CONFIRM_TEXT)
    await user.click(within(confirm).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByTestId('unsloth-server-tools-confirm-dialog')).toBeNull())
    expect(unsloth().unsloth_server_tools).toBe(false)
    expect(within(row).getByTestId('unsloth-server-tools')).not.toBeChecked()
  })

  it('switches the server tools on only through the confirmation, and off without one', async () => {
    const user = userEvent.setup()
    const page = await renderPage(design)
    const row = await expand(user, page)
    await user.click(within(row).getByTestId('unsloth-server-tools'))
    await user.click(await screen.findByTestId('unsloth-server-tools-confirm'))
    await waitFor(() => expect(unsloth().unsloth_server_tools).toBe(true))
    await waitFor(() => expect(within(row).getByTestId('unsloth-server-tools')).toBeChecked())
    await user.click(within(row).getByTestId('unsloth-server-tools'))
    expect(screen.queryByTestId('unsloth-server-tools-confirm-dialog')).toBeNull()
    await waitFor(() => expect(unsloth().unsloth_server_tools).toBe(false))
  })
})
