import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES } from '@shared/config'
import {
  DEFAULT_LLAMA_CPP_BUILD,
  LOCAL_ENHANCER_MODELS,
  LOCAL_ENHANCER_MODEL_IDS,
  localEnhancerSettings
} from '@shared/local-enhancer'
import { sevenLocalEnhancerModels } from '@shared/local-enhancer-models'
import { App } from '@/App'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { useHistoryStore } from '@/stores/history'
import { useLocalEnhancerStore } from '@/stores/local-enhancer'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { LocalEnhancerConfigDialog } from '@/components/dialogs/LocalEnhancerConfigDialog'
import {
  LocalEnhancerDownloadDialog,
  LocalEnhancerInstallDialog
} from '@/components/dialogs/LocalEnhancerRuntimeDialogs'
import { QuickSettingsStrip } from '@/components/sidebar/QuickSettings'
import { installMockBridge, localEnhancerModelListFor, type MockBridgeState } from './mock-bridge'
import { showTextModel } from './text-model-window-helpers'
import { expectSelectValue, optionRows, selectOption } from './select-helpers'

/**
 * The Local Enhancer's surfaces: the settings screen, the two blocking
 * runtime dialogs, and the Chat pre-flight that opens them.
 *
 * Nothing here downloads anything: `installMockBridge` answers the
 * `localEnhancer:*` and `whisper:*` channels in memory, exactly as the preload
 * shapes them.
 */

let bridge: MockBridgeState

function resetStores(): void {
  useConfigStore.setState({ config: null })
  useLocalEnhancerStore.setState({
    status: {
      state: 'idle',
      statusText: 'No model loaded.',
      loadedModelId: null,
      serverBaseUrl: null,
      llamaBuild: '',
      storageRoot: '',
      progress: null
    },
    installState: null,
    log: [],
    // the seven until MAIN's catalogue arrives, as at launch.
    catalog: sevenLocalEnhancerModels(),
    catalogLoaded: false
  })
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
  usePromptStore.setState({
    initialized: false,
    allPrompts: {},
    customPromptNames: new Set(),
    favoritePromptNames: new Set(),
    recentPromptNames: []
  })
  useShellStore.setState({
    selectedIndex: AppTabs.chat,
    settingsCollapsed: false,
    settingsWidth: LAYOUT.sidebarWidth,
    historyVisible: true,
    historyWidth: LAYOUT.historyPanelWidth,
    layoutSeeded: false,
    narrowHistoryOpen: false,
    narrowSettingsOpen: false
  })
}

beforeEach(() => {
  resetStores()
  bridge = installMockBridge()
  bridge.config.api_provider = 'local_enhancer'
  bridge.config.auto_system_prompt = true
  bridge.config.providers['local_enhancer']!.selected_models = ['gemma4_e4b']
  // `_getWan2GPModels` answers from the catalogue, so the sidebar's prune pass
  // must see the same seven ids the config selects from.
  bridge.models = LOCAL_ENHANCER_MODELS.map((model) => ({
    id: model.id,
    name: model.label,
    backends: ['gguf'],
    supportsImage: model.supportsImage,
    supportsVideo: model.supportsVideo,
    supportsAudio: false,
    supportsThinking: model.supportsThinking,
    defaultBackend: 'gguf'
  }))
  Object.defineProperty(window, 'innerWidth', { value: 1600, configurable: true })
  window.location.hash = '#/chat'
})

async function renderChat(): Promise<void> {
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('chat-screen')).toBeInTheDocument())
}

/** The settings dialog on its own, with the config store already loaded. */
async function renderConfigDialog(): Promise<void> {
  await useConfigStore.getState().load()
  await useLocalEnhancerStore.getState().refresh()
  render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
  await screen.findByTestId('local-enhancer-config')
}

// ═════════════════════════════════════════════════════════════
// The settings screen
// ═════════════════════════════════════════════════════════════

describe('Local Enhancer settings screen', () => {
  it('renders every control the Flutter screen exposes', async () => {
    await renderConfigDialog()

    expect(screen.getByTestId('le-model')).toBeInTheDocument()
    expect(screen.getByTestId('le-max-tokens')).toBeInTheDocument()
    expect(screen.getByTestId('le-temperature')).toBeInTheDocument()
    expect(screen.getByTestId('le-top-p')).toBeInTheDocument()
    expect(screen.getByTestId('le-seed')).toBeInTheDocument()
    expect(screen.getByTestId('le-build')).toBeInTheDocument()
    expect(screen.getByTestId('le-fetch-latest')).toBeInTheDocument()
    expect(screen.getByTestId('le-thinking-wrap')).toBeInTheDocument()
    // the storage location moved out to the API Settings card, the Settings page and
    // the download dialogs (local-enhancer-storage.test.tsx).
    expect(screen.queryByTestId('le-storage-appdata')).toBeNull()
    expect(screen.queryByTestId('le-custom-path')).toBeNull()
    // The five FPS steps.
    for (const fps of ['0.5', '1', '2', '4', '8']) {
      expect(screen.getByTestId(`le-fps-${fps}`)).toBeInTheDocument()
    }
    // every model of the catalogue in use (MAIN's answer). what is on this computer first (none
    // here), then the others, those the catalogue marks older last, each in the catalogue's order.
    const rows = await optionRows(screen.getByTestId('le-model'))
    const current = bridge.localEnhancerCatalog.filter((model) => model.status !== 'older').map((model) => model.id)
    const older = bridge.localEnhancerCatalog.filter((model) => model.status === 'older').map((model) => model.id)
    expect(older).toEqual(['llama_joycaption_beta_one'])
    expect(rows.map((row) => row.value)).toEqual([...current, ...older])
    expect(rows.map((row) => row.value)).toEqual(expect.arrayContaining([...LOCAL_ENHANCER_MODEL_IDS]))
    const labels = new Map(rows.map((row) => [row.value, row.label]))
    expect(LOCAL_ENHANCER_MODELS.map((model) => labels.get(model.id))).toEqual(LOCAL_ENHANCER_MODELS.map((model) => model.label))
    expect(rows.length).toBeGreaterThan(7)
  })

  // a model of the catalogue in use that is not one of the seven.
  it('shows and keeps a stored model the catalogue added, and offers its thinking switch', async () => {
    bridge.config.providers['local_enhancer']!.selected_models = ['gemma4_12b_qat']
    bridge.config.providers['local_enhancer']!.local_enhancer_thinking = true
    const user = userEvent.setup()
    await renderConfigDialog()
    expectSelectValue(screen.getByTestId('le-model'), 'gemma4_12b_qat')
    expect(within(screen.getByTestId('le-thinking-wrap')).getByRole('switch')).toBeEnabled()
    expect(within(screen.getByTestId('le-thinking-wrap')).getByRole('switch')).toBeChecked()
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() => expect(bridge.localEnhancerApplyCalls).toBe(1))
    expect(bridge.config.providers['local_enhancer']?.selected_models).toEqual(['gemma4_12b_qat'])

    // A model it added can be chosen too, and one that neither thinks nor has a switch (Ministral 3 8B) turns thinking off.
    cleanup()
    bridge.localEnhancerApplyCalls = 0
    render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
    await screen.findByTestId('local-enhancer-config')
    await selectOption(screen.getByTestId('le-model'), 'ministral3_8b', user)
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() => expect(bridge.localEnhancerApplyCalls).toBe(1))
    expect(bridge.config.providers['local_enhancer']?.selected_models).toEqual(['ministral3_8b'])
    expect(bridge.config.providers['local_enhancer']?.local_enhancer_thinking).toBe(false)
  })

  // It drew a switch that sent nothing: only a model with the toggle is sent the choice.
  it('draws no thinking switch for a model that always thinks, and says so', async () => {
    bridge.config.providers['local_enhancer']!.selected_models = ['gpt_oss_20b']
    await renderConfigDialog()
    expectSelectValue(screen.getByTestId('le-model'), 'gpt_oss_20b')
    expect(screen.queryByTestId('le-thinking-wrap')).toBeNull()
    expect(screen.getByText('The selected model always thinks, and has no switch for it')).toBeInTheDocument()
  })

  it('never saves the default over a stored model the catalogue added while the catalogue is on its way', async () => {
    bridge.config.providers['local_enhancer']!.selected_models = ['gemma4_12b_qat']
    const user = userEvent.setup()
    await useConfigStore.getState().load()
    // Not refreshed: the store still holds the seven, as in the first moments after launch.
    expect(useLocalEnhancerStore.getState().catalogLoaded).toBe(false)
    render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
    await screen.findByTestId('local-enhancer-config')
    await waitFor(() => expect(useLocalEnhancerStore.getState().catalogLoaded).toBe(true))
    await waitFor(() => expectSelectValue(screen.getByTestId('le-model'), 'gemma4_12b_qat'))
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() => expect(bridge.localEnhancerApplyCalls).toBe(1))
    expect(bridge.config.providers['local_enhancer']?.selected_models).toEqual(['gemma4_12b_qat'])
  })

  it('seeds every field from config.json', async () => {
    const wan = bridge.config.providers['local_enhancer']!
    wan.selected_models = ['qwen35_9b_abliterated']
    wan.local_enhancer_max_new_tokens = 2048
    wan.local_enhancer_temperature = 0.25
    wan.local_enhancer_top_p = 0.5
    wan.local_enhancer_seed = 99
    wan.local_enhancer_video_fps = 4
    wan.llama_cpp_build = 'b8000'
    await renderConfigDialog()

    expectSelectValue(screen.getByTestId('le-model'), 'qwen35_9b_abliterated')
    expect(screen.getByTestId('le-max-tokens')).toHaveValue('2048')
    expect(screen.getByTestId('le-temperature-value')).toHaveTextContent('0.25')
    expect(screen.getByTestId('le-top-p-value')).toHaveTextContent('0.50')
    expect(screen.getByTestId('le-seed')).toHaveValue('99')
    expect(screen.getByTestId('le-fps-value')).toHaveTextContent('4 fps')
    expect(screen.getByTestId('le-build')).toHaveValue('b8000')
  })

  it('persists every control through one config patch and re-applies the runtime settings', async () => {
    const user = userEvent.setup()
    await renderConfigDialog()

    await selectOption(screen.getByTestId('le-model'), 'qwen35_4b_abliterated', user)
    await user.clear(screen.getByTestId('le-seed'))
    await user.type(screen.getByTestId('le-seed'), '42')
    await user.click(screen.getByTestId('le-fps-2'))
    await user.clear(screen.getByTestId('le-build'))
    await user.type(screen.getByTestId('le-build'), 'b9100')
    await user.click(within(screen.getByTestId('le-thinking-wrap')).getByRole('switch'))
    await user.click(screen.getByTestId('le-save'))

    await waitFor(() => {
      const settings = localEnhancerSettings(bridge.config.providers['local_enhancer'], LOCAL_ENHANCER_MODEL_IDS)
      expect(settings.modelId).toBe('qwen35_4b_abliterated')
      expect(settings.seed).toBe(42)
      expect(settings.videoFps).toBe(2)
      expect(settings.llamaCppBuild).toBe('b9100')
      expect(settings.thinking).toBe(true)
    })
    // `runtime.setLlamaCppBuild` is re-read in MAIN.
    expect(bridge.localEnhancerApplyCalls).toBe(1)
  })

  it('leaves the storage location alone on Save', async () => {
    const wan = bridge.config.providers['local_enhancer']!
    wan.local_enhancer_storage_mode = 'custom'
    wan.local_enhancer_custom_path = 'D:/le'
    const user = userEvent.setup()
    await renderConfigDialog()
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() => expect(bridge.localEnhancerApplyCalls).toBe(1))
    const settings = localEnhancerSettings(bridge.config.providers['local_enhancer'], LOCAL_ENHANCER_MODEL_IDS)
    expect(settings.storageMode).toBe('custom')
    expect(settings.customPath).toBe('D:/le')
  })

  it('persists a slider move', async () => {
    await renderConfigDialog()
    const user = userEvent.setup()
    // A range input is dragged, not typed; fire the change the drag produces.
    fireEvent.change(screen.getByTestId('le-max-tokens'), { target: { value: '2560' } })
    fireEvent.change(screen.getByTestId('le-temperature'), { target: { value: '1.25' } })
    fireEvent.change(screen.getByTestId('le-top-p'), { target: { value: '0.33' } })
    expect(screen.getByTestId('le-max-tokens-value')).toHaveTextContent('2560')
    expect(screen.getByTestId('le-temperature-value')).toHaveTextContent('1.25')
    expect(screen.getByTestId('le-top-p-value')).toHaveTextContent('0.33')

    await user.click(screen.getByTestId('le-save'))
    await waitFor(() => {
      const settings = localEnhancerSettings(bridge.config.providers['local_enhancer'], LOCAL_ENHANCER_MODEL_IDS)
      expect(settings.maxNewTokens).toBe(2560)
      expect(settings.temperature).toBe(1.25)
      expect(settings.topP).toBe(0.33)
    })
  })

  it('shows the thinking toggle only for a model that supports it', async () => {
    const user = userEvent.setup()
    await renderConfigDialog()
    // Gemma 4 thinks natively.
    expect(screen.getByTestId('le-thinking-wrap')).toBeInTheDocument()

    // Qwen3.5 does not think natively but accepts the toggle.
    await selectOption(screen.getByTestId('le-model'), 'qwen35_4b_abliterated', user)
    expect(screen.getByTestId('le-thinking-wrap')).toBeInTheDocument()
    expect(screen.getByText('Supported by the selected model')).toBeInTheDocument()

    // JoyCaption supports neither, so the control goes away.
    await selectOption(screen.getByTestId('le-model'), 'llama_joycaption_beta_one', user)
    expect(screen.queryByTestId('le-thinking-wrap')).toBeNull()
    expect(screen.getByText('Not supported by the selected model')).toBeInTheDocument()
  })

  it('clears thinking when the newly chosen model cannot think', async () => {
    bridge.config.providers['local_enhancer']!.local_enhancer_thinking = true
    const user = userEvent.setup()
    await renderConfigDialog()
    await selectOption(screen.getByTestId('le-model'), 'llama_joycaption_beta_one', user)
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() =>
      expect(localEnhancerSettings(bridge.config.providers['local_enhancer'], LOCAL_ENHANCER_MODEL_IDS).thinking).toBe(false)
    )
  })

  it('fills the build tag from the fetch-latest action', async () => {
    bridge.localEnhancerLatestBuild = 'b9321'
    const user = userEvent.setup()
    await renderConfigDialog()
    await user.click(screen.getByTestId('le-fetch-latest'))
    await waitFor(() => expect(screen.getByTestId('le-build')).toHaveValue('b9321'))
  })

  // an empty field follows the app's tested default; a tag pins a build.
  it('shows an empty, following field for no tag or a frozen app default', async () => {
    bridge.config.providers['local_enhancer']!.llama_cpp_build = DEFAULT_LLAMA_CPP_BUILD
    await renderConfigDialog()
    const field = screen.getByTestId('le-build')
    expect(field).toHaveValue('')
    expect(field).toHaveAttribute('placeholder', `Follows the app (${DEFAULT_LLAMA_CPP_BUILD})`)
    expect(screen.queryByTestId('le-build-follow-app')).not.toBeInTheDocument()
  })

  it('pins the fetched latest tag, and Follow the app clears it back to null on Save', async () => {
    bridge.localEnhancerLatestBuild = 'b9321'
    const user = userEvent.setup()
    await renderConfigDialog()
    await user.click(screen.getByTestId('le-fetch-latest'))
    await waitFor(() => expect(screen.getByTestId('le-build')).toHaveValue('b9321'))
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() =>
      expect(bridge.config.providers['local_enhancer']!.llama_cpp_build).toBe('b9321')
    )

    cleanup()
    await renderConfigDialog()
    await user.click(screen.getByTestId('le-build-follow-app'))
    expect(screen.getByTestId('le-build')).toHaveValue('')
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() =>
      expect(bridge.config.providers['local_enhancer']!.llama_cpp_build ?? null).toBeNull()
    )
    const settings = localEnhancerSettings(bridge.config.providers['local_enhancer'], LOCAL_ENHANCER_MODEL_IDS)
    expect(settings.llamaCppBuild).toBe(DEFAULT_LLAMA_CPP_BUILD)
  })

  it('reports a failed fetch instead of silently doing nothing', async () => {
    ;(window.api.localEnhancer.latestBuild as unknown as { mockRejectedValue: (e: Error) => void })
      .mockRejectedValue(new Error('GitHub API error 503'))
    const user = userEvent.setup()
    await renderConfigDialog()
    await user.click(screen.getByTestId('le-fetch-latest'))
    expect(await screen.findByTestId('le-fetch-error')).toHaveTextContent('GitHub API error 503')
  })

  it('offers a manual unload only while a server is running', async () => {
    await renderConfigDialog()
    expect(screen.getByTestId('le-unload')).toBeDisabled()

    await useLocalEnhancerStore.getState().load('gemma4_e4b')
    await waitFor(() => expect(screen.getByTestId('le-unload')).toBeEnabled())

    await userEvent.setup().click(screen.getByTestId('le-unload'))
    await waitFor(() => expect(bridge.localEnhancerUnloadCalls).toBe(1))
    expect(useLocalEnhancerStore.getState().status.loadedModelId).toBeNull()
  })

  it('discards the form on Cancel', async () => {
    const user = userEvent.setup()
    await useConfigStore.getState().load()
    await useLocalEnhancerStore.getState().refresh()
    let closed = false
    render(<LocalEnhancerConfigDialog open onClose={() => (closed = true)} />)
    await screen.findByTestId('local-enhancer-config')

    await selectOption(screen.getByTestId('le-model'), 'gemma4_26b_a4b', user)
    await user.click(screen.getByTestId('le-cancel'))
    expect(closed).toBe(true)
    expect(localEnhancerSettings(bridge.config.providers['local_enhancer'], LOCAL_ENHANCER_MODEL_IDS).modelId).toBe('gemma4_e4b')
  })
})

/**
 * a model that always thinks (gpt-oss 20B) draws no switch and is sent none, so the stored choice says nothing
 * about it. It is kept, for the next model that has a switch: neither opening the dialog, choosing that model nor Save
 * writes it off. A model that does not think at all still turns it off.
 */
describe.each(DESIGN_STYLES)('the stored thinking choice and a model that always thinks (%s)', (design) => {
  const stored = (): boolean | null | undefined => bridge.config.providers['local_enhancer']?.local_enhancer_thinking
  const thinkingSwitch = (): HTMLElement => within(screen.getByTestId('le-thinking-wrap')).getByRole('switch')

  beforeEach(() => {
    document.documentElement.dataset['design'] = design
    bridge.config.design_style = design
    bridge.config.providers['local_enhancer']!.local_enhancer_thinking = true
  })

  async function save(user: ReturnType<typeof userEvent.setup>): Promise<void> {
    await user.click(screen.getByTestId('le-save'))
    await waitFor(() => expect(bridge.localEnhancerApplyCalls).toBe(1))
  }

  it('keeps it when the dialog opens on such a model and is saved', async () => {
    bridge.config.providers['local_enhancer']!.selected_models = ['gpt_oss_20b']
    const user = userEvent.setup()
    await renderConfigDialog()
    expectSelectValue(screen.getByTestId('le-model'), 'gpt_oss_20b')
    await save(user)
    expect(bridge.config.providers['local_enhancer']?.selected_models).toEqual(['gpt_oss_20b'])
    expect(stored()).toBe(true)
  })

  it('keeps it when such a model is chosen, and shows it again on the next model with a switch', async () => {
    const user = userEvent.setup()
    await renderConfigDialog()
    await selectOption(screen.getByTestId('le-model'), 'gpt_oss_20b', user)
    expect(screen.queryByTestId('le-thinking-wrap')).toBeNull()
    await selectOption(screen.getByTestId('le-model'), 'gemma4_e4b', user)
    expect(thinkingSwitch()).toBeChecked()
    await selectOption(screen.getByTestId('le-model'), 'gpt_oss_20b', user)
    await save(user)
    expect(bridge.config.providers['local_enhancer']?.selected_models).toEqual(['gpt_oss_20b'])
    expect(stored()).toBe(true)
  })

  it('keeps it when such a model is chosen from the model list', async () => {
    bridge.localEnhancerModelList = localEnhancerModelListFor(bridge.localEnhancerCatalog, { gpt_oss_20b: { state: 'downloaded' } })
    const user = userEvent.setup()
    await renderConfigDialog()
    await user.click(screen.getByTestId('le-open-models'))
    await showTextModel('gpt_oss_20b', user)
    await user.click(screen.getByTestId('local-enhancer-model-use-gpt_oss_20b'))
    expectSelectValue(screen.getByTestId('le-model'), 'gpt_oss_20b')
    await user.click(screen.getByTestId('local-enhancer-models-close'))
    await waitFor(() => expect(screen.queryByTestId('local-enhancer-models')).toBeNull())
    await save(user)
    expect(stored()).toBe(true)
  })

  it('keeps it when a model that does not think was looked at on the way to one that always does', async () => {
    const user = userEvent.setup()
    await renderConfigDialog()
    await selectOption(screen.getByTestId('le-model'), 'llama_joycaption_beta_one', user)
    await selectOption(screen.getByTestId('le-model'), 'gpt_oss_20b', user)
    await save(user)
    expect(stored()).toBe(true)
  })

  it('keeps a stored choice of no thinking as it is too', async () => {
    bridge.config.providers['local_enhancer']!.selected_models = ['gpt_oss_20b']
    bridge.config.providers['local_enhancer']!.local_enhancer_thinking = false
    const user = userEvent.setup()
    await renderConfigDialog()
    await save(user)
    expect(stored()).toBe(false)
  })

  it('still turns it off for a model that does not think at all, opened or chosen', async () => {
    bridge.config.providers['local_enhancer']!.selected_models = ['llama_joycaption_beta_one']
    const user = userEvent.setup()
    await renderConfigDialog()
    await save(user)
    expect(stored()).toBe(false)
  })
})

// ═════════════════════════════════════════════════════════════
// The two blocking dialogs
// ═════════════════════════════════════════════════════════════

describe('the runtime install dialog', () => {
  it('returns false when the user skips', async () => {
    const results: boolean[] = []
    render(<LocalEnhancerInstallDialog open onResult={(ok) => results.push(ok)} />)
    await userEvent.setup().click(await screen.findByTestId('install-skip'))
    expect(results).toEqual([false])
  })

  it('lets Escape and a barrier click close it in the intro phase', async () => {
    const results: boolean[] = []
    render(<LocalEnhancerInstallDialog open onResult={(ok) => results.push(ok)} />)
    await screen.findByTestId('local-enhancer-install')
    await userEvent.setup().keyboard('{Escape}')
    expect(results).toEqual([false])
  })

  it('refuses Escape while the install is working', async () => {
    bridge.localEnhancerHangs = true
    const results: boolean[] = []
    const user = userEvent.setup()
    render(<LocalEnhancerInstallDialog open onResult={(ok) => results.push(ok)} />)
    await user.click(await screen.findByTestId('install-start'))
    await screen.findByTestId('install-log')

    await user.keyboard('{Escape}')
    expect(results).toEqual([])
    // The barrier is inert too — the popup is still on screen.
    expect(screen.getByTestId('local-enhancer-install')).toBeInTheDocument()
    expect(screen.getByTestId('install-log')).toBeInTheDocument()
  })

  it('cancelling the working phase aborts the real download and returns to intro', async () => {
    bridge.localEnhancerHangs = true
    const results: boolean[] = []
    const user = userEvent.setup()
    render(<LocalEnhancerInstallDialog open onResult={(ok) => results.push(ok)} />)
    await user.click(await screen.findByTestId('install-start'))
    await user.click(await screen.findByTestId('install-cancel'))
    expect(bridge.localEnhancerCancelCalls).toBe(1)
    // The runtime settled without installing, so the dialog offers the intro
    // again rather than claiming success.
    expect(await screen.findByTestId('install-start')).toBeInTheDocument()
    expect(results).toEqual([])
  })

  it('reports a failed install and lets Escape close it again', async () => {
    bridge.localEnhancerInstallError = new Error('archive was truncated')
    const results: boolean[] = []
    const user = userEvent.setup()
    render(<LocalEnhancerInstallDialog open onResult={(ok) => results.push(ok)} />)
    await user.click(await screen.findByTestId('install-start'))
    expect(await screen.findByText('archive was truncated')).toBeInTheDocument()

    await user.keyboard('{Escape}')
    expect(results).toEqual([false])
  })

  it('reports true once the runtime is installed', async () => {
    const results: boolean[] = []
    const user = userEvent.setup()
    render(<LocalEnhancerInstallDialog open onResult={(ok) => results.push(ok)} />)
    await user.click(await screen.findByTestId('install-start'))
    expect(await screen.findByText('Runtime Ready')).toBeInTheDocument()
    await waitFor(() => expect(results).toEqual([true]), { timeout: 3000 })
  })

  it('streams the runtime progress lines into the log', async () => {
    bridge.localEnhancerHangs = true
    bridge.localEnhancerProgress = [
      {
        state: 'preparing',
        statusText: 'Downloading llama.cpp…',
        loadedModelId: null,
        serverBaseUrl: null,
        llamaBuild: 'b8683',
        storageRoot: 'C:/le',
        progress: 40
      },
      {
        state: 'preparing',
        statusText: 'Extracting llama.cpp…',
        loadedModelId: null,
        serverBaseUrl: null,
        llamaBuild: 'b8683',
        storageRoot: 'C:/le',
        progress: 100
      }
    ]
    // The App-level subscription is what carries the pushes; open it here.
    const unsubscribe = useLocalEnhancerStore.getState().subscribe()
    const user = userEvent.setup()
    render(<LocalEnhancerInstallDialog open onResult={() => undefined} />)
    await user.click(await screen.findByTestId('install-start'))
    const log = await screen.findByTestId('install-log')
    await waitFor(() => expect(log).toHaveTextContent('Downloading llama.cpp…'))
    expect(log).toHaveTextContent('Extracting llama.cpp…')
    unsubscribe()
  })

  it.each([
    [0, 0],
    [1, 1],
    [50, 50],
    [100, 100]
  ])('draws the percentage MAIN sends: %s is a bar at %s %%', async (progress, percent) => {
    bridge.localEnhancerHangs = true
    bridge.localEnhancerProgress = [
      {
        state: 'preparing',
        statusText: `Downloading llama.cpp: ${progress}%`,
        loadedModelId: null,
        serverBaseUrl: null,
        llamaBuild: 'b8683',
        storageRoot: 'C:/le',
        progress
      }
    ]
    const unsubscribe = useLocalEnhancerStore.getState().subscribe()
    const user = userEvent.setup()
    render(<LocalEnhancerInstallDialog open onResult={() => undefined} />)
    await user.click(await screen.findByTestId('install-start'))
    const bar = await screen.findByRole('progressbar', { name: 'Download progress' })
    await waitFor(() => expect(bar).toHaveAttribute('aria-valuenow', String(percent)))
    expect(bar).not.toHaveAttribute('data-indeterminate')
    expect((bar.firstElementChild as HTMLElement).style.width).toBe(`${percent}%`)
    unsubscribe()
  })
})

describe('the model download dialog', () => {
  it('asks for confirmation first, and returns false on Cancel', async () => {
    const results: boolean[] = []
    render(
      <LocalEnhancerDownloadDialog
        open
        modelId="gemma4_e4b"
        onResult={(ok) => results.push(ok)}
      />
    )
    expect(await screen.findByText('Load Model')).toBeInTheDocument()
    await userEvent.setup().click(screen.getByTestId('download-cancel'))
    expect(results).toEqual([false])
    expect(bridge.localEnhancerLoadCalls).toEqual([])
  })

  it('lets Escape close it in the confirm phase', async () => {
    const results: boolean[] = []
    render(
      <LocalEnhancerDownloadDialog
        open
        modelId="gemma4_e4b"
        onResult={(ok) => results.push(ok)}
      />
    )
    await screen.findByTestId('local-enhancer-download')
    await userEvent.setup().keyboard('{Escape}')
    expect(results).toEqual([false])
  })

  it('skipConfirm goes straight to loading, skipping the confirm phase', async () => {
    bridge.localEnhancerHangs = true
    render(
      <LocalEnhancerDownloadDialog
        open
        skipConfirm
        modelId="gemma4_e4b"
        onResult={() => undefined}
      />
    )
    expect(await screen.findByTestId('download-log')).toBeInTheDocument()
    expect(screen.queryByTestId('download-start')).toBeNull()
    await waitFor(() => expect(bridge.localEnhancerLoadCalls).toEqual(['gemma4_e4b']))
  })

  it('refuses Escape while loading', async () => {
    bridge.localEnhancerHangs = true
    const results: boolean[] = []
    const user = userEvent.setup()
    render(
      <LocalEnhancerDownloadDialog
        open
        modelId="gemma4_e4b"
        onResult={(ok) => results.push(ok)}
      />
    )
    await user.click(await screen.findByTestId('download-start'))
    await screen.findByTestId('download-log')

    await user.keyboard('{Escape}')
    expect(results).toEqual([])
    expect(screen.getByTestId('local-enhancer-download')).toBeInTheDocument()
  })

  it('cancelling the load aborts the real download and returns false when it cannot recover', async () => {
    bridge.localEnhancerHangs = true
    const results: boolean[] = []
    const user = userEvent.setup()
    render(
      <LocalEnhancerDownloadDialog
        open
        modelId="gemma4_e4b"
        onResult={(ok) => results.push(ok)}
      />
    )
    await user.click(await screen.findByTestId('download-start'))
    await user.click(await screen.findByTestId('download-abort'))
    expect(bridge.localEnhancerCancelCalls).toBe(1)
    // Back to the confirm phase, still open, nothing resolved.
    expect(await screen.findByTestId('download-start')).toBeInTheDocument()
    expect(results).toEqual([])

    await user.click(screen.getByTestId('download-cancel'))
    expect(results).toEqual([false])
  })

  it('surfaces a load failure and closes with false', async () => {
    bridge.localEnhancerLoadError = new Error('llama-server exited with code 9')
    const results: boolean[] = []
    const user = userEvent.setup()
    render(
      <LocalEnhancerDownloadDialog
        open
        modelId="gemma4_e4b"
        onResult={(ok) => results.push(ok)}
      />
    )
    await user.click(await screen.findByTestId('download-start'))
    expect(await screen.findByText('llama-server exited with code 9')).toBeInTheDocument()
    await user.click(screen.getByTestId('download-close'))
    expect(results).toEqual([false])
  })

  it('returns true once the server is running the requested model', async () => {
    const results: boolean[] = []
    const user = userEvent.setup()
    render(
      <LocalEnhancerDownloadDialog
        open
        modelId="gemma4_e4b"
        onResult={(ok) => results.push(ok)}
      />
    )
    await user.click(await screen.findByTestId('download-start'))
    expect(await screen.findByText('Model Ready')).toBeInTheDocument()
    await waitFor(() => expect(results).toEqual([true]), { timeout: 3000 })
  })
})

// ═════════════════════════════════════════════════════════════
// The Chat pre-flight
// ═════════════════════════════════════════════════════════════

describe('Chat pre-flight for the Local Enhancer', () => {
  it('opens the install dialog when the runtime is missing', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'a lighthouse')
    await user.click(screen.getByTestId('chat-send'))

    expect(await screen.findByTestId('local-enhancer-install')).toBeInTheDocument()
    expect(bridge.startedChats).toHaveLength(0)
  })

  it('aborts the send, and keeps the draft, when the install is skipped', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'a lighthouse')
    await user.click(screen.getByTestId('chat-send'))
    await user.click(await screen.findByTestId('install-skip'))

    await waitFor(() => expect(screen.queryByTestId('local-enhancer-install')).toBeNull())
    expect(bridge.startedChats).toHaveLength(0)
    expect(useChatStore.getState().messages).toHaveLength(0)
    expect(useChatStore.getState().draft).toBe('a lighthouse')
  })

  it('opens the download dialog when the runtime is present but no model is loaded', async () => {
    bridge.localEnhancerInstallState = {
      llamaCppInstalled: true,
      llamaBuild: 'b8683',
      llamaBackend: 'cuda',
      detectedBackend: 'cuda',
      storageRoot: 'C:/le',
      downloadedModelIds: []
    }
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'a lighthouse')
    await user.click(screen.getByTestId('chat-send'))

    expect(await screen.findByTestId('local-enhancer-download')).toBeInTheDocument()
    // Weights are absent, so the confirm phase is shown.
    expect(screen.getByTestId('download-start')).toBeInTheDocument()
    expect(screen.queryByTestId('local-enhancer-install')).toBeNull()
  })

  it('skips the confirm phase when the weights are already downloaded', async () => {
    bridge.localEnhancerInstallState = {
      llamaCppInstalled: true,
      llamaBuild: 'b8683',
      llamaBackend: 'cuda',
      detectedBackend: 'cuda',
      storageRoot: 'C:/le',
      downloadedModelIds: ['gemma4_e4b']
    }
    bridge.localEnhancerHangs = true
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'a lighthouse')
    await user.click(screen.getByTestId('chat-send'))

    expect(await screen.findByTestId('download-log')).toBeInTheDocument()
    expect(screen.queryByTestId('download-start')).toBeNull()
  })

  it('opens neither dialog when the runtime and the model are both ready', async () => {
    bridge.localEnhancerInstallState = {
      llamaCppInstalled: true,
      llamaBuild: 'b8683',
      llamaBackend: 'cuda',
      detectedBackend: 'cuda',
      storageRoot: 'C:/le',
      downloadedModelIds: ['gemma4_e4b']
    }
    bridge.localEnhancerStatus = {
      state: 'running',
      statusText: 'Server ready.',
      loadedModelId: 'gemma4_e4b',
      serverBaseUrl: 'http://127.0.0.1:8099',
      llamaBuild: 'b8683',
      storageRoot: 'C:/le',
      progress: null
    }
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'a lighthouse')
    await user.click(screen.getByTestId('chat-send'))

    await waitFor(() => expect(bridge.startedChats).toHaveLength(1))
    expect(bridge.startedChats[0]?.provider).toBe('local_enhancer')
    expect(bridge.startedChats[0]?.model).toBe('gemma4_e4b')
    expect(screen.queryByTestId('local-enhancer-install')).toBeNull()
    expect(screen.queryByTestId('local-enhancer-download')).toBeNull()
  })

  it('sends once the download dialog reports the model is ready', async () => {
    bridge.localEnhancerInstallState = {
      llamaCppInstalled: true,
      llamaBuild: 'b8683',
      llamaBackend: 'cuda',
      detectedBackend: 'cuda',
      storageRoot: 'C:/le',
      downloadedModelIds: []
    }
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'a lighthouse')
    await user.click(screen.getByTestId('chat-send'))
    await user.click(await screen.findByTestId('download-start'))

    await waitFor(() => expect(bridge.startedChats).toHaveLength(1), { timeout: 3000 })
    expect(bridge.localEnhancerLoadCalls).toEqual(['gemma4_e4b'])
  })
})

// ═════════════════════════════════════════════════════════════
// Quick Settings
// ═════════════════════════════════════════════════════════════

/**
 * `quick_settings.dart` touches the Local Enhancer in exactly two places: it
 * renders every provider through `providerLabel` (line 20-23), and it fetches
 * the model list with the runtime's server base URL (line 35). The port keeps
 * the first as the shared `providerLabel` and moves the second behind
 * `providers:listModels`, which resolves the base URL in MAIN. These tests
 * prove the pinned strip really does offer the provider under its user-facing
 * name while persisting its stored `local_enhancer` id.
 */
describe('Local Enhancer in Quick Settings', () => {
  async function renderStrip(): Promise<void> {
    await useConfigStore.getState().load()
    render(<QuickSettingsStrip />)
    await screen.findByTestId('quick-provider')
  }

  it('labels the pinned provider chip "Local Enhancer"', async () => {
    await renderStrip()

    const chip = screen.getByTestId('quick-provider')
    expect(chip).toHaveTextContent('Built-in AI · Text')
    expect(chip).not.toHaveTextContent('local_enhancer')
    expect(chip).toHaveAttribute('aria-label', 'Provider: Built-in AI · Text')
  })

  it('offers the provider in the picker and stores the pick under its local_enhancer id', async () => {
    bridge.config.api_provider = 'Free'
    const user = userEvent.setup()
    await renderStrip()

    await user.click(screen.getByTestId('quick-provider'))
    const option = await screen.findByTestId('provider-option-local_enhancer')
    expect(option).toHaveTextContent('Built-in AI · Text')
    expect(option).not.toHaveTextContent('local_enhancer')

    await user.click(option)
    await waitFor(() => expect(bridge.config.api_provider).toBe('local_enhancer'))
    expect(screen.getByTestId('quick-provider')).toHaveTextContent('Built-in AI · Text')
    expect(screen.queryByTestId('provider-picker')).toBeNull()
  })

  it('titles the model picker with the Local Enhancer name and persists a catalogue pick', async () => {
    const user = userEvent.setup()
    await renderStrip()

    await user.click(screen.getByTestId('quick-model'))
    const picker = await screen.findByTestId('model-picker')
    expect(within(picker).getByRole('heading')).toHaveTextContent('Models — Built-in AI · Text')

    const chip = await screen.findByTestId('model-chip-qwen35_4b_abliterated')
    expect(chip).toHaveAttribute('aria-checked', 'false')
    await user.click(chip)

    await waitFor(() =>
      expect(bridge.config.providers['local_enhancer']?.selected_models).toContain(
        'qwen35_4b_abliterated'
      )
    )
    expect(window.api.providers.listModels).toHaveBeenCalledWith('local_enhancer')
  })

  it('shows the loaded model on the chip once a model is selected', async () => {
    bridge.config.providers['local_enhancer']!.selected_models = ['gemma4_e4b', 'qwen35_4b_abliterated']
    await renderStrip()

    // The chip keeps the Dart's two-space gap before the badge
    //, which `toHaveTextContent` would normalise away.
    expect(screen.getByTestId('quick-model')).toHaveAttribute(
      'aria-label',
      // by its name, never its id.
      'Model: Gemma 4 E4B  +1'
    )
  })
})
