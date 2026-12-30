import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { STORAGE_FOLDER_IDS } from '@shared/ipc'
import { App } from '@/App'
import { formatStorageBytes, formatStorageCount } from '@/components/settings/storage-format'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { useStorageStore } from '@/stores/storage'
import { installMockBridge, type MockBridgeState } from './mock-bridge'
import { chooseOption, expectSelectValue } from './select-helpers'

/**
 * the Storage & data section — the data folder, the usage table with its loading,
 * error and refresh, the automatic temp clean-up, the default save folder, and the clean-up
 * actions refreshing the table. One page in every design: each test expects the same in both.
 */

let bridge: MockBridgeState

beforeEach(() => {
  sessionStorage.clear()
  useConfigStore.setState({ config: null })
  useStorageStore.setState({ summary: null, loading: false, failed: false })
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

async function renderStorage(design: DesignStyle): Promise<HTMLElement> {
  bridge.config.design_style = design
  window.location.hash = '#/settings/storage'
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('nav-pane')).toBeInTheDocument())
  await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))
  return screen.findByTestId('settings-page-panel')
}

describe('formatStorageBytes', () => {
  it('reads bytes as a person does, with the locale’s numerals', () => {
    expect(formatStorageBytes(0, 'en')).toBe('0 B')
    expect(formatStorageBytes(512, 'en')).toBe('512 B')
    expect(formatStorageBytes(1536, 'en')).toBe('1.5 KB')
    expect(formatStorageBytes(12 * 1024 * 1024, 'en')).toBe('12 MB')
    expect(formatStorageBytes(3.44 * 1024 ** 3, 'en')).toBe('3.4 GB')
    expect(formatStorageBytes(1536, 'ar-EG')).toBe('١٫٥ KB')
    expect(formatStorageCount(1234, 'en')).toBe('1,234')
  })
})

describe.each(DESIGN_STYLES)('the Storage & data section in %s', (design) => {
  it('draws its rows in order: location, usage, saving, backup, clean-up', async () => {
    const panel = await renderStorage(design)
    const rows = within(panel)
      .getAllByTestId(/^settings-page-row-/u)
      .map((row) => row.dataset['testid'])
    expect(rows).toEqual([
      'settings-page-row-data-folder',
      'settings-page-row-local-enhancer-storage',
      'settings-page-row-storage-usage',
      'settings-page-row-default-save-folder',
      'settings-page-row-export-settings',
      'settings-page-row-import-settings',
      'settings-page-row-reset-settings',
      'settings-page-row-temp-auto-clean',
      'settings-page-row-delete-temp-files',
      'settings-page-row-delete-all-data'
    ])
  })

  it('places the Local Enhancer models folder beside the data folder, applied as it is chosen', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    const row = within(panel).getByTestId('settings-page-row-local-enhancer-storage')
    expect(row).toHaveTextContent('Built-in AI models')
    expect(within(row).getByTestId('le-storage-appdata')).toBeChecked()
    expect(within(row).getByTestId('le-storage-current')).toHaveTextContent('C:/le')

    await user.click(within(row).getByTestId('le-storage-app_dir'))
    await waitFor(() =>
      expect(bridge.config.providers['local_enhancer']?.local_enhancer_storage_mode).toBe('app_dir')
    )
    expect(bridge.localEnhancerApplyCalls).toBe(1)

    bridge.localEnhancerNextStorageFolder = 'E:/Models'
    await user.click(within(row).getByTestId('le-storage-choose'))
    await waitFor(() => expect(within(row).getByTestId('le-storage-custom')).toBeChecked())
    expect(within(row).getByTestId('le-custom-path')).toHaveValue('E:/Models')
    expect(within(row).getByTestId('le-storage-current')).toHaveTextContent('E:/Models')

    await user.click(within(row).getByTestId('le-storage-open'))
    await waitFor(() => expect(bridge.localEnhancerOpenStorageCalls).toBe(1))
  })

  it('shows the loading state, then the data folder and the table', async () => {
    let release: () => void = () => undefined
    const gate = new Promise<void>((resolve) => (release = resolve))
    const answer = bridge.storageSummary
    vi.mocked(window.api.storage.summary).mockImplementation(async () => {
      await gate
      return answer
    })
    const panel = await renderStorage(design)
    expect(await within(panel).findByTestId('settings-page-storage-loading')).toHaveTextContent('Measuring the folders')
    expect(within(panel).getByTestId('settings-page-row-data-folder')).toHaveTextContent('Finding the data folder')
    release()
    const table = await within(panel).findByTestId('settings-page-storage-table')
    expect(within(panel).queryByTestId('settings-page-storage-loading')).toBeNull()
    expect(within(panel).getByTestId('settings-page-data-root')).toHaveTextContent(answer.root)
    expect(within(table).getAllByRole('row')).toHaveLength(STORAGE_FOLDER_IDS.length + 2)
    expect(within(table).getByTestId('settings-page-storage-size-temp_images')).toHaveTextContent(
      formatStorageBytes(5 * 1024 * 1024)
    )
    expect(within(table).getByTestId('settings-page-storage-files-temp_images')).toHaveTextContent(
      formatStorageCount(1234)
    )
    expect(within(table).getByRole('rowheader', { name: 'Temporary images' })).toBeInTheDocument()
    expect(within(table).getByTestId('settings-page-storage-total')).toHaveTextContent(formatStorageBytes(5 * 1024 * 1024))
  })

  it('shows its error state, and Try again measures again', async () => {
    const user = userEvent.setup()
    bridge.storageSummaryFails = true
    const panel = await renderStorage(design)
    const error = await within(panel).findByTestId('settings-page-storage-error')
    expect(error).toHaveAttribute('role', 'alert')
    expect(error).toHaveTextContent('The folders could not be measured.')
    expect(within(panel).queryByTestId('settings-page-storage-table')).toBeNull()
    expect(within(panel).getByTestId('settings-page-row-data-folder')).toHaveTextContent(
      'The data folder could not be read'
    )
    bridge.storageSummaryFails = false
    await user.click(within(error).getByRole('button', { name: 'Try again' }))
    expect(await within(panel).findByTestId('settings-page-storage-table')).toBeInTheDocument()
    expect(within(panel).queryByTestId('settings-page-storage-error')).toBeNull()
  })

  it('Refresh measures again, and Open names a folder by its id', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    await within(panel).findByTestId('settings-page-storage-table')
    const before = bridge.storageSummaryCalls
    await user.click(within(panel).getByTestId('settings-page-storage-refresh'))
    await waitFor(() => expect(bridge.storageSummaryCalls).toBe(before + 1))
    await user.click(within(panel).getByRole('button', { name: 'Open Temporary images' }))
    await user.click(within(panel).getByTestId('settings-page-open-data-folder'))
    expect(bridge.storageOpened).toEqual(['temp_images', 'root'])
  })

  it('patches the automatic clean-up when a value is chosen', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    const select = within(panel).getByTestId('settings-page-temp-auto-clean')
    expectSelectValue(select, '0')
    expect(select).toHaveAccessibleName('Delete temporary files automatically')
    expect(within(panel).getByTestId('settings-page-row-temp-auto-clean')).toHaveTextContent('lose their previews')
    await chooseOption(select, 'After 7 days', user)
    await waitFor(() => expect(bridge.config.temp_auto_clean_days).toBe(7))
    await chooseOption(select, 'Never', user)
    await waitFor(() => expect(bridge.config.temp_auto_clean_days).toBe(0))
  })

  it('refreshes the table after deleting temporary files', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    await within(panel).findByTestId('settings-page-storage-table')
    const before = bridge.storageSummaryCalls
    await user.click(within(panel).getByTestId('settings-page-delete-temp-files'))
    const dialog = await screen.findByRole('dialog', { name: 'Delete Temporary Files?' })
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }))
    await waitFor(() => expect(window.api.files.deleteTemp).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(bridge.storageSummaryCalls).toBe(before + 1))
  })

  it('chooses the default save folder in MAIN and clears it with a patch', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    const row = within(panel).getByTestId('settings-page-row-default-save-folder')
    expect(row).toHaveTextContent('Not set')
    expect(within(row).getByTestId('settings-page-save-folder-clear')).toBeDisabled()
    bridge.storageNextSaveFolder = 'D:\\Exports'
    await user.click(within(row).getByTestId('settings-page-save-folder-choose'))
    expect(await within(row).findByTestId('settings-page-save-folder-path')).toHaveTextContent('D:\\Exports')
    expect(window.api.storage.chooseSaveFolder).toHaveBeenCalledWith()
    await user.click(within(row).getByTestId('settings-page-save-folder-clear'))
    await waitFor(() => expect(bridge.config.default_save_folder).toBeNull())
    await waitFor(() => expect(row).toHaveTextContent('Not set'))
  })
})
