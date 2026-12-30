import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, defaultConfig, type DesignStyle } from '@shared/config'
import type { SettingsImportPreview } from '@shared/ipc'
import { resetSettingsSections } from '@shared/settings-file'
import { App } from '@/App'
import { DEFAULT_APPEARANCE, RESET_KEEPS, appearanceReset } from '@/components/settings/rows/backup-settings'
import { searchSettings, settingsSection } from '@/components/settings/settings-registry'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { useStorageStore } from '@/stores/storage'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * the Storage & data section's Backup group — export, import (a preview with the
 * counts by section, and nothing changes until it is confirmed) and reset (a confirm that lists
 * what is restored and what is kept). One page in every design: each test expects the same in both.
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

const READY: SettingsImportPreview = {
  status: 'ready',
  token: 'token-1',
  fileName: 'ai-prompt-writer-settings-2026-12-01.json',
  appVersion: '1.6.0',
  exportedAt: '2026-12-01T09:30:00.000Z',
  total: 4,
  sections: [
    { section: 'appearance', count: 1 },
    { section: 'input', count: 1 },
    { section: 'providers', count: 2 }
  ],
  skippedProviders: ['Their Proxy'],
  ignored: 1,
  warnings: [],
  appearance: {}
}

describe('the reset’s appearance', () => {
  it('is defaultConfig()’s design, mode, theme and accent', () => {
    const defaults = defaultConfig()
    expect(DEFAULT_APPEARANCE).toEqual({
      design_style: defaults.design_style,
      theme_mode: defaults.theme_mode,
      theme_name: defaults.theme_name,
      custom_accent_color: defaults.custom_accent_color
    })
  })

  it('changes only the keys that are not at their defaults', () => {
    const config = useConfigStore.getState().config
    expect(appearanceReset(config)).toEqual(DEFAULT_APPEARANCE)
  })
})

describe('the Backup rows’ search words', () => {
  it.each(['backup', 'export', 'import', 'reset', 'restore', 'نسخ احتياطي', 'استيراد', 'تصدير', 'استعادة'])(
    'finds the Backup group by “%s”',
    (word) => {
      const ids = searchSettings(word).map((row) => row.id)
      expect(ids).toEqual(expect.arrayContaining(['export-settings', 'import-settings', 'reset-settings']))
    }
  )
})

describe.each(DESIGN_STYLES)('the Backup group in %s', (design) => {
  it('renders its three rows under one Backup heading', async () => {
    const panel = await renderStorage(design)
    expect(within(panel).getByText('Backup')).toBeInTheDocument()
    expect(within(panel).getByTestId('settings-page-row-export-settings')).toHaveTextContent('Export settings')
    expect(within(panel).getByTestId('settings-page-row-import-settings')).toHaveTextContent('Import settings')
    expect(within(panel).getByTestId('settings-page-row-reset-settings')).toHaveTextContent('Reset settings to defaults')
    expect(within(panel).getByTestId('settings-page-export-settings')).toHaveAccessibleName('Export settings…')
    expect(within(panel).getByTestId('settings-page-import-settings')).toHaveAccessibleName('Import settings…')
    expect(within(panel).getByTestId('settings-page-reset-settings')).toHaveAccessibleName('Reset settings…')
  })

  it('exports through MAIN and says where, or that it failed', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    bridge.settingsExport = { status: 'saved', fileName: 'mine.json' }
    await user.click(within(panel).getByTestId('settings-page-export-settings'))
    expect(await screen.findByText('Settings exported to mine.json.')).toBeInTheDocument()
    bridge.settingsExport = null
    await user.click(within(panel).getByTestId('settings-page-export-settings'))
    expect(await screen.findByText('The settings could not be exported.')).toBeInTheDocument()
    expect(bridge.settingsExportCalls).toBe(2)
  })

  it('previews an import with its counts, and nothing changes until it is confirmed', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    bridge.settingsImportPreview = READY
    bridge.settingsImportPatch = { send_with_enter: true }
    expect(bridge.config.send_with_enter).toBe(false)
    await user.click(within(panel).getByTestId('settings-page-import-settings'))
    const dialog = await screen.findByTestId('settings-page-import-dialog')
    expect(within(dialog).getByTestId('settings-page-import-total')).toHaveTextContent('4 settings will change')
    const sections = within(dialog).getByTestId('settings-page-import-sections')
    expect(within(sections).getAllByRole('listitem')).toHaveLength(3)
    expect(within(dialog).getByTestId('settings-page-import-section-appearance')).toHaveTextContent(
      `${settingsSection('appearance').label}1 setting`
    )
    expect(within(dialog).getByTestId('settings-page-import-section-providers')).toHaveTextContent('2 settings')
    expect(within(dialog).getByTestId('settings-page-import-skipped')).toHaveTextContent('Their Proxy')
    expect(within(dialog).getByTestId('settings-page-import-ignored')).toHaveTextContent('One value')
    expect(dialog).toHaveTextContent('ai-prompt-writer-settings-2026-12-01.json')
    // Nothing has changed yet.
    expect(bridge.settingsImportApplied).toEqual([])
    expect(bridge.config.send_with_enter).toBe(false)
    expect(useConfigStore.getState().config?.send_with_enter).toBe(false)

    await user.click(within(dialog).getByTestId('settings-page-import-dialog-confirm'))
    await waitFor(() => expect(bridge.settingsImportApplied).toEqual(['token-1']))
    expect(await screen.findByText('Imported 4 settings.')).toBeInTheDocument()
    await waitFor(() => expect(useConfigStore.getState().config?.send_with_enter).toBe(true))
    expect(screen.queryByTestId('settings-page-import-dialog')).toBeNull()
  })

  it('names each change that sends data elsewhere, and none when there is none', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    bridge.settingsImportPreview = READY
    await user.click(within(panel).getByTestId('settings-page-import-settings'))
    let dialog = await screen.findByTestId('settings-page-import-dialog')
    expect(within(dialog).queryByTestId('settings-page-import-warnings')).toBeNull()
    await user.click(within(dialog).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByTestId('settings-page-import-dialog')).toBeNull())

    bridge.settingsImportPreview = {
      ...READY,
      warnings: [
        { kind: 'provider-address', provider: 'Ollama', host: '192.168.1.20:11434' },
        { kind: 'unsloth-server-tools-on' }
      ]
    }
    await user.click(within(panel).getByTestId('settings-page-import-settings'))
    dialog = await screen.findByTestId('settings-page-import-dialog')
    const warnings = within(dialog).getByTestId('settings-page-import-warnings')
    expect(within(warnings).getAllByRole('listitem')).toHaveLength(2)
    expect(within(warnings).getByTestId('settings-page-import-warning-provider-address')).toHaveTextContent(
      'Ollama would send its requests, and any key you give it later, to 192.168.1.20:11434.'
    )
    expect(within(warnings).getByTestId('settings-page-import-warning-unsloth-server-tools-on')).toBeInTheDocument()
    // Named, not applied: nothing changes until the import is confirmed.
    expect(bridge.settingsImportApplied).toEqual([])
  })

  it('cancelling the preview changes nothing and lets MAIN forget the file', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    bridge.settingsImportPreview = READY
    bridge.settingsImportPatch = { send_with_enter: true }
    await user.click(within(panel).getByTestId('settings-page-import-settings'))
    const dialog = await screen.findByTestId('settings-page-import-dialog')
    await user.click(within(dialog).getByTestId('settings-page-import-dialog-cancel'))
    await waitFor(() => expect(screen.queryByTestId('settings-page-import-dialog')).toBeNull())
    expect(bridge.settingsImportApplied).toEqual([])
    expect(bridge.settingsImportDiscarded).toBe(1)
    expect(bridge.config.send_with_enter).toBe(false)
  })

  it('cannot confirm a file that would change nothing', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    bridge.settingsImportPreview = { ...READY, total: 0, sections: [], skippedProviders: [], ignored: 0 }
    await user.click(within(panel).getByTestId('settings-page-import-settings'))
    const dialog = await screen.findByTestId('settings-page-import-dialog')
    expect(within(dialog).getByTestId('settings-page-import-total')).toHaveTextContent('Nothing would change')
    expect(within(dialog).getByTestId('settings-page-import-dialog-confirm')).toBeDisabled()
  })

  it('runs an imported theme through the appearance path before applying the rest', async () => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    bridge.settingsImportPreview = { ...READY, appearance: { theme_name: 'forest' } }
    await user.click(within(panel).getByTestId('settings-page-import-settings'))
    const dialog = await screen.findByTestId('settings-page-import-dialog')
    const patch = vi.mocked(window.api.config.patch)
    patch.mockClear()
    await user.click(within(dialog).getByTestId('settings-page-import-dialog-confirm'))
    await waitFor(() => expect(bridge.settingsImportApplied).toEqual(['token-1']))
    expect(patch).toHaveBeenCalledWith({ theme_name: 'forest' })
    expect(patch.mock.invocationCallOrder[0]!).toBeLessThan(
      vi.mocked(window.api.storage.applySettingsImport).mock.invocationCallOrder.at(-1)!
    )
  })

  it.each([
    ['newer-version', 'comes from a newer version of the app'],
    ['not-settings', 'is not an AI Prompt Writer settings file'],
    ['unreadable', 'could not be read as a settings file']
  ] as const)('says why a file is refused (%s)', async (reason, text) => {
    const user = userEvent.setup()
    const panel = await renderStorage(design)
    bridge.settingsImportPreview = { status: 'refused', reason }
    await user.click(within(panel).getByTestId('settings-page-import-settings'))
    expect(await screen.findByText(new RegExp(text, 'u'))).toBeInTheDocument()
    expect(screen.queryByTestId('settings-page-import-dialog')).toBeNull()
  })

  it('lists what a reset restores and keeps, and resets only when confirmed', async () => {
    const user = userEvent.setup()
    bridge.config.send_with_enter = true
    bridge.config.history_panel_visible = false
    bridge.settingsResetPatch = { send_with_enter: false, history_panel_visible: true }
    const panel = await renderStorage(design)
    await user.click(within(panel).getByTestId('settings-page-reset-settings'))
    const dialog = await screen.findByTestId('settings-page-reset-dialog')
    const kept = within(dialog).getByTestId('settings-page-reset-kept')
    expect(within(kept).getAllByRole('listitem').map((item) => item.textContent)).toEqual([...RESET_KEEPS])
    expect(kept).toHaveTextContent('API keys and provider addresses')
    expect(kept).toHaveTextContent('Custom providers')
    expect(kept).toHaveTextContent('selected models')
    const restored = within(dialog).getByTestId('settings-page-reset-restored')
    expect(within(restored).getAllByRole('listitem').map((item) => item.textContent)).toEqual(
      resetSettingsSections().map((id) => settingsSection(id).label)
    )
    // A destructive confirm opens on Cancel.
    await waitFor(() => expect(within(dialog).getByTestId('settings-page-reset-dialog-cancel')).toHaveFocus())
    await user.click(within(dialog).getByTestId('settings-page-reset-dialog-cancel'))
    expect(bridge.settingsResetCalls).toBe(0)

    await user.click(within(panel).getByTestId('settings-page-reset-settings'))
    await user.click(within(await screen.findByTestId('settings-page-reset-dialog')).getByTestId('settings-page-reset-dialog-confirm'))
    await waitFor(() => expect(bridge.settingsResetCalls).toBe(1))
    expect(await screen.findByText('Settings reset to their defaults.')).toBeInTheDocument()
    await waitFor(() => expect(useConfigStore.getState().config?.send_with_enter).toBe(false))
    // The shell takes the restored layout at once.
    expect(useShellStore.getState().historyVisible).toBe(true)
  })

  it('resets the design and theme through the appearance path first', async () => {
    const user = userEvent.setup()
    bridge.config.theme_name = 'amoled'
    const panel = await renderStorage(design)
    const patch = vi.mocked(window.api.config.patch)
    patch.mockClear()
    await user.click(within(panel).getByTestId('settings-page-reset-settings'))
    await user.click(within(await screen.findByTestId('settings-page-reset-dialog')).getByTestId('settings-page-reset-dialog-confirm'))
    await waitFor(() => expect(bridge.settingsResetCalls).toBe(1))
    const appearanceCall = patch.mock.calls.find(([body]) => 'theme_name' in body)
    expect(appearanceCall?.[0]).toMatchObject({ theme_name: DEFAULT_APPEARANCE.theme_name })
    if (design !== DEFAULT_APPEARANCE.design_style) {
      expect(appearanceCall?.[0]).toMatchObject({ design_style: DEFAULT_APPEARANCE.design_style })
    }
  })
})
