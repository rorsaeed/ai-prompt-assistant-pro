import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import userEvent, { type UserEvent } from '@testing-library/user-event'
import { useState } from 'react'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, providerLabel, type AppConfig } from '@shared/config'
import { App } from '@/App'
import { ProvidersSetting } from '@/components/settings/rows/providers-settings'
import { SETTINGS } from '@/components/settings/settings-registry'
import { ApiSettingsDialog } from '@/components/sidebar/ApiSettingsDialog'
import { ProviderPickerDialog } from '@/components/sidebar/QuickSettings'
import { SnackbarHost } from '@/components/ui/Snackbar'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { ThemeProvider } from '@/theme/ThemeProvider'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * API Settings' content is one component with two hosts, the dialog and the
 * Settings page's providers section. Both are the same code over the one config store, so a
 * change in one shows in the other; and a custom provider's name and colour can be edited in
 * either. One page in every design: each test expects the same in both.
 */

const hosts = vi.hoisted(() => [] as string[])

vi.mock('@/components/sidebar/ApiSettingsContent', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/components/sidebar/ApiSettingsContent')>()
  function Recorded(props: Parameters<typeof actual.ApiSettingsContent>[0]): React.JSX.Element {
    hosts.push(props.host)
    return <actual.ApiSettingsContent {...props} />
  }
  return { ...actual, ApiSettingsContent: Recorded }
})

const CUSTOM = 'My Server'

let bridge: MockBridgeState

const providersRow = SETTINGS.find((setting) => setting.id === 'api-providers')!

beforeEach(() => {
  cleanup()
  hosts.length = 0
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
  bridge.config.custom_providers = { [CUSTOM]: { display_name: CUSTOM, color: 0xff6366f1 } }
  bridge.config.providers[CUSTOM] = {
    api_base_url: 'http://localhost:8080',
    selected_models: []
  } as unknown as AppConfig['providers'][string]
  Object.defineProperty(window, 'innerWidth', { value: 1600, configurable: true })
  window.dispatchEvent(new Event('resize'))
  window.location.hash = '#/'
})

/** The page's providers section and, on demand, the API Settings dialog, over one store. */
function Hosts(): React.JSX.Element {
  const [dialogOpen, setDialogOpen] = useState(false)
  const [pickerOpen, setPickerOpen] = useState(false)
  return (
    <ThemeProvider>
      <MemoryRouter>
        <ProvidersSetting setting={providersRow} />
        <button type="button" onClick={() => setDialogOpen(true)}>
          open dialog
        </button>
        <button type="button" onClick={() => setPickerOpen(true)}>
          open picker
        </button>
        <ApiSettingsDialog open={dialogOpen} onClose={() => setDialogOpen(false)} />
        <ProviderPickerDialog open={pickerOpen} onClose={() => setPickerOpen(false)} />
        <SnackbarHost />
      </MemoryRouter>
    </ThemeProvider>
  )
}

async function renderHosts(design: (typeof DESIGN_STYLES)[number]): Promise<HTMLElement> {
  bridge.config.design_style = design
  await useConfigStore.getState().load()
  render(<Hosts />)
  await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))
  return screen.findByTestId('settings-page-providers')
}

async function openDialog(user: UserEvent): Promise<HTMLElement> {
  await user.click(screen.getByRole('button', { name: 'open dialog' }))
  return screen.findByTestId('api-settings')
}

/** Opens a provider's row in one host and returns it. */
async function expand(user: UserEvent, host: HTMLElement, provider: string): Promise<HTMLElement> {
  const row = within(host).getByTestId(`api-card-${provider}`)
  await user.click(row.querySelector<HTMLElement>('.api-row-main')!)
  return row
}

describe.each(DESIGN_STYLES)('the providers section and API Settings, in %s', (design) => {
  it('draws the one exported content component in both hosts', async () => {
    const user = userEvent.setup()
    const page = await renderHosts(design)
    expect(hosts).toContain('page')
    expect(hosts).not.toContain('dialog')
    const dialog = await openDialog(user)
    expect(hosts).toContain('dialog')
    // The same rows in both, each host's own copy.
    for (const host of [page, dialog]) {
      expect(within(host).getByTestId('api-card-OpenAI')).toBeInTheDocument()
      expect(within(host).getByTestId(`api-card-${CUSTOM}`)).toBeInTheDocument()
      expect(within(host).getByTestId('add-custom-provider')).toBeInTheDocument()
    }
  })

  it('hides a provider on the page, and the dialog opens with it hidden', async () => {
    const user = userEvent.setup()
    const page = await renderHosts(design)
    await user.click(within(page).getByRole('switch', { name: 'Hide OpenAI from sidebar' }))
    await waitFor(() => expect(bridge.config.visible_providers).not.toContain('OpenAI'))
    const dialog = await openDialog(user)
    const row = within(dialog).getByTestId('api-card-OpenAI')
    expect(row).toHaveAttribute('data-hidden', 'true')
    expect(within(row).getByRole('switch', { name: 'Show OpenAI in sidebar' })).toHaveAttribute('aria-checked', 'false')
  })

  it('saves a base URL on the page, and the dialog shows it', async () => {
    const user = userEvent.setup()
    const page = await renderHosts(design)
    const pageRow = await expand(user, page, 'OpenAI')
    const field = within(pageRow).getByTestId('base-url-OpenAI')
    await user.clear(field)
    await user.type(field, 'http://localhost:1234/v1')
    await waitFor(() => expect(bridge.config.providers['OpenAI']?.api_base_url).toBe('http://localhost:1234/v1'))
    const dialog = await openDialog(user)
    const dialogRow = await expand(user, dialog, 'OpenAI')
    expect(within(dialogRow).getByTestId('base-url-OpenAI')).toHaveValue('http://localhost:1234/v1')
  })

  it('refuses to hide the last visible provider from the page', async () => {
    const user = userEvent.setup()
    bridge.config.visible_providers = ['OpenAI']
    const page = await renderHosts(design)
    const patch = vi.mocked(window.api.config.patch)
    patch.mockClear()
    const toggle = within(page).getByRole('switch', { name: 'Hide OpenAI from sidebar' })
    await user.click(toggle)
    expect(await screen.findByText('At least one provider must be visible.')).toBeInTheDocument()
    expect(patch).not.toHaveBeenCalled()
    expect(bridge.config.visible_providers).toEqual(['OpenAI'])
    expect(toggle).toHaveAttribute('aria-checked', 'true')
  })

  it("edits a custom provider's name and colour, shown in both hosts and the provider picker", async () => {
    const user = userEvent.setup()
    const page = await renderHosts(design)
    await user.click(within(page).getByTestId(`edit-custom-provider-${CUSTOM}`))
    const form = await screen.findByTestId('edit-custom-provider-dialog')
    const name = within(form).getByTestId('custom-provider-edit-name')
    expect(name).toHaveValue(CUSTOM)
    expect(within(form).getByTestId('custom-provider-edit-color-6366f1')).toBeChecked()
    await user.clear(name)
    await user.type(name, '  Studio Box ')
    await user.click(within(form).getByTestId('custom-provider-edit-color-14b8a6'))
    await user.click(within(form).getByTestId('custom-provider-edit-submit'))

    await waitFor(() => expect(bridge.config.custom_providers?.[CUSTOM]?.display_name).toBe('Studio Box'))
    expect(bridge.config.custom_providers?.[CUSTOM]?.color).toBe(0xff14b8a6)
    // The id never changes: the record key, its provider settings and the visible list keep it.
    expect(Object.keys(bridge.config.custom_providers ?? {})).toEqual([CUSTOM])
    expect(bridge.config.providers[CUSTOM]?.api_base_url).toBe('http://localhost:8080')
    await waitFor(() => expect(screen.queryByTestId('edit-custom-provider-dialog')).not.toBeInTheDocument())

    const pageRow = within(page).getByTestId(`api-card-${CUSTOM}`)
    await waitFor(() => expect(pageRow).toHaveTextContent('Studio Box'))
    expect(pageRow.querySelector<HTMLElement>('.api-brand-dot')?.style.getPropertyValue('--brand')).toBe('#14b8a6')

    const dialog = await openDialog(user)
    const dialogRow = within(dialog).getByTestId(`api-card-${CUSTOM}`)
    expect(dialogRow).toHaveTextContent('Studio Box')
    expect(dialogRow.querySelector<HTMLElement>('.api-brand-dot')?.style.getPropertyValue('--brand')).toBe('#14b8a6')
    await user.click(within(dialog).getAllByRole('button', { name: 'Close' })[0]!)
    await waitFor(() => expect(screen.queryByTestId('api-settings')).not.toBeInTheDocument())

    expect(providerLabel(CUSTOM, useConfigStore.getState().config?.custom_providers)).toBe('Studio Box')
    await user.click(screen.getByRole('button', { name: 'open picker' }))
    expect(await screen.findByRole('radio', { name: /^Studio Box, / })).toBeInTheDocument()
  })

  it('reopens the edit form from what is stored, not from a cancelled draft', async () => {
    const user = userEvent.setup()
    const page = await renderHosts(design)
    await user.click(within(page).getByTestId(`edit-custom-provider-${CUSTOM}`))
    let form = await screen.findByTestId('edit-custom-provider-dialog')
    const name = within(form).getByTestId('custom-provider-edit-name')
    await user.clear(name)
    await user.type(name, 'Unsaved Draft')
    await user.click(within(form).getByTestId('custom-provider-edit-color-14b8a6'))
    await user.click(within(form).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByTestId('edit-custom-provider-dialog')).not.toBeInTheDocument())
    expect(bridge.config.custom_providers?.[CUSTOM]?.display_name).toBe(CUSTOM)

    await user.click(within(page).getByTestId(`edit-custom-provider-${CUSTOM}`))
    form = await screen.findByTestId('edit-custom-provider-dialog')
    expect(within(form).getByTestId('custom-provider-edit-name')).toHaveValue(CUSTOM)
    expect(within(form).getByTestId('custom-provider-edit-color-6366f1')).toBeChecked()
  })

  it("reopens the page's edit form with a rename saved in the dialog, so a colour change keeps it", async () => {
    const user = userEvent.setup()
    const page = await renderHosts(design)
    // The page's form is opened and closed once, so it has been mounted before the rename.
    await user.click(within(page).getByTestId(`edit-custom-provider-${CUSTOM}`))
    let form = await screen.findByTestId('edit-custom-provider-dialog')
    await user.click(within(form).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByTestId('edit-custom-provider-dialog')).not.toBeInTheDocument())

    const dialog = await openDialog(user)
    await user.click(within(dialog).getByTestId(`edit-custom-provider-${CUSTOM}`))
    form = await screen.findByTestId('edit-custom-provider-dialog')
    const name = within(form).getByTestId('custom-provider-edit-name')
    await user.clear(name)
    await user.type(name, 'Renamed Elsewhere')
    await user.click(within(form).getByTestId('custom-provider-edit-submit'))
    await waitFor(() => expect(bridge.config.custom_providers?.[CUSTOM]?.display_name).toBe('Renamed Elsewhere'))
    await waitFor(() => expect(screen.queryByTestId('edit-custom-provider-dialog')).not.toBeInTheDocument())
    await user.click(within(dialog).getAllByRole('button', { name: 'Close' })[0]!)
    await waitFor(() => expect(screen.queryByTestId('api-settings')).not.toBeInTheDocument())

    await user.click(within(page).getByTestId(`edit-custom-provider-${CUSTOM}`))
    form = await screen.findByTestId('edit-custom-provider-dialog')
    expect(within(form).getByTestId('custom-provider-edit-name')).toHaveValue('Renamed Elsewhere')
    await user.click(within(form).getByTestId('custom-provider-edit-color-14b8a6'))
    await user.click(within(form).getByTestId('custom-provider-edit-submit'))
    await waitFor(() => expect(bridge.config.custom_providers?.[CUSTOM]?.color).toBe(0xff14b8a6))
    expect(bridge.config.custom_providers?.[CUSTOM]?.display_name).toBe('Renamed Elsewhere')
  })

  it('refuses an empty or a duplicate name with a message', async () => {
    const user = userEvent.setup()
    const page = await renderHosts(design)
    const patch = vi.mocked(window.api.config.patch)
    await user.click(within(page).getByTestId(`edit-custom-provider-${CUSTOM}`))
    const form = await screen.findByTestId('edit-custom-provider-dialog')
    const name = within(form).getByTestId('custom-provider-edit-name')
    patch.mockClear()

    await user.clear(name)
    await user.type(name, '   ')
    await user.click(within(form).getByTestId('custom-provider-edit-submit'))
    expect(within(form).getByRole('alert')).toHaveTextContent('Name is required')
    expect(name).toHaveAttribute('aria-invalid', 'true')

    for (const taken of ['OpenAI', 'local enhancer']) {
      await user.clear(name)
      await user.type(name, taken)
      await user.click(within(form).getByTestId('custom-provider-edit-submit'))
      expect(within(form).getByRole('alert')).toHaveTextContent('A provider with this name already exists')
    }

    expect(patch).not.toHaveBeenCalled()
    expect(bridge.config.custom_providers?.[CUSTOM]?.display_name).toBe(CUSTOM)
    expect(screen.getByTestId('edit-custom-provider-dialog')).toBeInTheDocument()
  })
})

describe.each(DESIGN_STYLES)('Open in Settings, in %s', (design) => {
  it('closes API Settings and opens the providers section', async () => {
    const user = userEvent.setup()
    bridge.config.design_style = design
    window.location.hash = '#/chat'
    render(<App />)
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))
    await user.click(await screen.findByTestId('open-api-settings'))
    const dialog = await screen.findByTestId('api-settings')
    await user.click(within(dialog).getByTestId('api-settings-open-in-settings'))
    await waitFor(() => expect(screen.queryByTestId('api-settings')).not.toBeInTheDocument())
    expect(window.location.hash).toBe('#/settings/providers')
    const panel = await screen.findByTestId('settings-page-panel')
    expect(panel).toHaveAttribute('data-section', 'providers')
    expect(within(panel).getByTestId('settings-page-providers')).toBeInTheDocument()
  })
})
