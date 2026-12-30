import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DESIGN_STYLES, LOCAL_ENHANCER_PROVIDER_ID, type DesignStyle } from '@shared/config'
import type { LocalEnhancerOwnFileState } from '@shared/ipc'
import { LOCAL_ENHANCER_OWN_FILE_SENTENCES } from '@shared/local-enhancer-own-files'
import { localEnhancerModelBook } from '@shared/local-enhancer-models'
import { useLocalEnhancerPreflight } from '@/components/chat/useLocalEnhancerPreflight'
import { LocalEnhancerConfigDialog } from '@/components/dialogs/LocalEnhancerConfigDialog'
import { ModelPickerDialog, modelContextNote } from '@/components/sidebar/QuickSettings'
import { Sidebar } from '@/components/sidebar/Sidebar'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { useLocalEnhancerStore } from '@/stores/local-enhancer'
import { useLocalEnhancerModelsStore } from '@/stores/local-enhancer-models'
import { useShellStore } from '@/stores/shell'
import { bundledLocalEnhancerCatalog } from '../unit/local-enhancer-test-catalog'
import { installMockBridge, localEnhancerModelListFor, localEnhancerOwnFilesFor, type MockBridgeState } from './mock-bridge'
import { optionRows } from './select-helpers'

/**
 * the user's own GGUF files in the places that choose a Built-in AI · Text model: the model picker
 * (Chat's, the agent's lead, Bulk Analysis's and the studios' override) lists them under *Your files* with their
 * window, names them by their display name and says when a chosen one is gone, with the way to the model list; the
 * settings dialog's model choice has the same group; the pre-flight never asks to download one, and a file that cannot
 * start says why before the send. One structure in every design: each test expects the same.
 */

let bridge: MockBridgeState

const MINE = 'own:1111111111111111'
const GONE = 'own:9999999999999999'

function ownFile(overrides: Partial<LocalEnhancerOwnFileState> = {}): LocalEnhancerOwnFileState {
  return {
    id: MINE,
    name: 'Lantern 4B (mine)',
    fileName: 'lantern-4b.Q4_K_M.gguf',
    folderId: 'bbbbbbbbbbbbbbbb',
    folderKind: 'added',
    bytes: 2.7 * 1024 ** 3,
    parts: 1,
    architecture: 'qwen35',
    quantisation: 'Q4_K_M',
    trainedContext: 262_144,
    contextLength: 32_768,
    projector: true,
    pairing: 'paired',
    thinkingSwitch: true,
    inUse: false,
    confirmed: null,
    ...overrides
  }
}

async function setUp(design: DesignStyle, selected: string[], file: LocalEnhancerOwnFileState | null = ownFile()): Promise<void> {
  document.documentElement.dataset['design'] = design
  bridge.config.design_style = design
  bridge.config.api_provider = LOCAL_ENHANCER_PROVIDER_ID
  bridge.config.providers[LOCAL_ENHANCER_PROVIDER_ID]!.selected_models = selected
  const catalog = localEnhancerModelBook(bundledLocalEnhancerCatalog()).models
  // one model of the catalogue is here too, so it is never folded away.
  bridge.localEnhancerModelList = localEnhancerModelListFor(bridge.localEnhancerCatalog, { gemma4_e4b: { state: 'downloaded' } }, {
    own: localEnhancerOwnFilesFor({ files: file === null ? [] : [file] })
  })
  // The install state says the same, as MAIN's does.
  bridge.localEnhancerInstallState = { ...bridge.localEnhancerInstallState, llamaCppInstalled: true, downloadedModelIds: ['gemma4_e4b', ...(file === null ? [] : [file.id])] }
  // MAIN's list: the catalogue's entries, then the own files it lists.
  bridge.models = [
    ...catalog.map((model) => ({ id: model.id, name: model.label, backends: ['gguf'], supportsImage: model.supportsImage, supportsVideo: model.supportsVideo, supportsAudio: false, supportsThinking: model.supportsThinking, defaultBackend: 'gguf' })),
    ...(file === null ? [] : [{ id: file.id, name: file.name, backends: ['gguf'], supportsImage: false, supportsVideo: false, supportsAudio: false, supportsThinking: false, defaultBackend: 'gguf' }])
  ]
  await useConfigStore.getState().load()
  await useLocalEnhancerStore.getState().refresh()
}

/**
 * MAIN's first walk of the user's folders still under way: the install state and the model list answer
 * at once, the list saying so, and the pickers' models carry no own file. `finish` ends it: MAIN's list then has the
 * file, and the walk's push says so, which is the only word the renderer gets.
 */
function walking(file: LocalEnhancerOwnFileState | null = ownFile()): { finish: () => void } {
  const finished = bridge.localEnhancerModelList
  const models = bridge.models
  bridge.localEnhancerModelList = { ...finished, own: localEnhancerOwnFilesFor({ walking: true, walkedAt: null, folders: [] }) }
  bridge.models = models.filter((model) => !model.id.startsWith('own:'))
  return {
    finish: () => {
      bridge.models = file === null ? bridge.models : models
      act(() => bridge.pushLocalEnhancerModels(finished))
    }
  }
}

/** Built-in AI · Text's stored choice now. */
function chosen(): readonly string[] | null | undefined {
  return useConfigStore.getState().config?.providers[LOCAL_ENHANCER_PROVIDER_ID]?.selected_models
}

beforeEach(() => {
  bridge = installMockBridge()
  useShellStore.setState({ modalDepth: 0 })
  useConfigStore.setState({ config: null })
  useLocalEnhancerStore.setState({ installState: null, log: [] })
  useLocalEnhancerModelsStore.setState({ view: null, loadError: null })
})

afterEach(() => {
  useLocalEnhancerModelsStore.setState({ view: null })
})

describe.each(DESIGN_STYLES)('own files in the model picker (%s)', (design) => {

  it('chooses for the opener alone from the model list a gone override opens, never Chat’s model', async () => {
    const user = userEvent.setup()
    await setUp(design, ['gemma4_e4b'])
    bridge.localEnhancerModelList = localEnhancerModelListFor(bridge.localEnhancerCatalog, { gemma4_e4b: { state: 'downloaded' } }, {
      own: localEnhancerOwnFilesFor({ files: [ownFile()] })
    })
    const picked: [string, string][] = []
    render(
      <ModelPickerDialog
        open
        onClose={() => undefined}
        choice={{ provider: LOCAL_ENHANCER_PROVIDER_ID, model: GONE, onPick: (provider, model) => picked.push([provider, model]) }}
      />
    )
    await user.click(await screen.findByTestId('model-picker-own-gone-open'))
    const list = await screen.findByTestId('local-enhancer-models')
    // The opener's choice is the one shown as chosen: Chat's model is not it, so it can be used here.
    await user.click(await within(list).findByTestId(`local-enhancer-own-use-${MINE}`))
    await waitFor(() => expect(picked).toEqual([[LOCAL_ENHANCER_PROVIDER_ID, MINE]]))
    await user.click(within(list).getByTestId('local-enhancer-model-use-gemma4_e4b'))
    await waitFor(() => expect(picked).toHaveLength(2))
    expect(picked[1]).toEqual([LOCAL_ENHANCER_PROVIDER_ID, 'gemma4_e4b'])
    expect(chosen()).toEqual(['gemma4_e4b'])
  })

  it('lets go of a gone file when the user ticks a model in Chat’s checklist, and keeps every other choice', async () => {
    const user = userEvent.setup()
    await setUp(design, [GONE, MINE])
    render(<ModelPickerDialog open onClose={() => undefined} />)
    expect(await screen.findByTestId('model-picker-own-gone')).toBeInTheDocument()
    await user.click(await screen.findByTestId('model-chip-gemma4_e4b'))
    await waitFor(() => expect(chosen()).toEqual([MINE, 'gemma4_e4b']))
    await waitFor(() => expect(screen.queryByTestId('model-picker-own-gone')).toBeNull())
  })

  it('lets go of a gone file when a model is ticked in the Workspace panel, which draws no chip for it', async () => {
    const user = userEvent.setup()
    await setUp(design, [GONE])
    bridge.config.expanded_settings_sections = ['split-prompt-section', 'configuration']
    await useConfigStore.getState().load()
    render(
      <MemoryRouter>
        <Sidebar asPersistentPanel />
      </MemoryRouter>
    )
    await user.click(await screen.findByTestId('sidebar-model-gemma4_e4b'))
    await waitFor(() => expect(chosen()).toEqual(['gemma4_e4b']))
  })

  it('never calls a chosen file gone while the folders are still being read, keeps it, and lists it once they were', async () => {
    const user = userEvent.setup()
    await setUp(design, [MINE])
    const walk = walking()
    render(<ModelPickerDialog open onClose={() => undefined} />)
    const picker = await screen.findByTestId('model-picker')
    const other = await screen.findByTestId('model-chip-gemma4_e4b')
    expect(screen.queryByTestId('model-picker-own-gone')).toBeNull()
    expect(picker).not.toHaveTextContent('gone')
    expect(await screen.findByTestId('model-picker-own-unread')).toHaveTextContent('Your folders have not been read yet')
    // Ticking another model keeps the file, which is there.
    await user.click(other)
    await waitFor(() => expect(chosen()).toEqual([MINE, 'gemma4_e4b']))
    walk.finish()
    expect(await screen.findByTestId(`model-chip-${MINE}`)).toHaveTextContent('Lantern 4B (mine)')
    expect(screen.queryByTestId('model-picker-own-unread')).toBeNull()
    expect(screen.queryByTestId('model-picker-own-gone')).toBeNull()
  })

  it('keeps a chosen file when a model is ticked in the Workspace panel while the folders are read, and draws its chip after', async () => {
    const user = userEvent.setup()
    await setUp(design, [MINE])
    bridge.config.expanded_settings_sections = ['split-prompt-section', 'configuration']
    await useConfigStore.getState().load()
    const walk = walking()
    render(
      <MemoryRouter>
        <Sidebar asPersistentPanel />
      </MemoryRouter>
    )
    await user.click(await screen.findByTestId('sidebar-model-gemma4_e4b'))
    await waitFor(() => expect(chosen()).toEqual([MINE, 'gemma4_e4b']))
    walk.finish()
    expect(await screen.findByTestId(`sidebar-model-${MINE}`)).toHaveTextContent('Lantern 4B (mine)')
  })

  it('notes a file by the window its server confirmed once it was loaded', () => {
    const own = [{ id: MINE, contextLength: 16_384 }]
    expect(modelContextNote(LOCAL_ENHANCER_PROVIDER_ID, MINE, [], own)).toBe('Your file · 16,384-token context')
    expect(modelContextNote(LOCAL_ENHANCER_PROVIDER_ID, GONE, [], own)).toBe('A model file')
    expect(modelContextNote('Ollama', MINE, [], own)).toBeUndefined()
  })
})

describe.each(DESIGN_STYLES)('own files in the settings dialog’s model choice (%s)', (design) => {
  it('offers them on this computer, and keeps a gone one in view without letting it be chosen again', async () => {
    const user = userEvent.setup()
    await setUp(design, [GONE])
    render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
    await screen.findByTestId('local-enhancer-config')
    await waitFor(() => expect(useLocalEnhancerModelsStore.getState().view).not.toBeNull())
    const rows = await optionRows(screen.getByTestId('le-model'), user)
    expect(rows.slice(0, 2)).toEqual([
      { value: 'gemma4_e4b', label: 'Gemma 4 E4B', disabled: false },
      { value: MINE, label: 'Lantern 4B (mine)', disabled: false }
    ])
    expect(rows.at(-1)).toEqual({ value: GONE, label: 'A model that is gone', disabled: true })
  })

  it('never calls a chosen file gone while the user’s folders are still being read', async () => {
    const user = userEvent.setup()
    await setUp(design, [MINE])
    const walk = walking()
    render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
    await screen.findByTestId('local-enhancer-config')
    expect(screen.getByTestId('le-model')).toHaveTextContent('A model file')
    expect(screen.getByTestId('le-model')).not.toHaveTextContent('gone')
    expect((await optionRows(screen.getByTestId('le-model'), user)).at(-1)).toEqual({ value: MINE, label: 'A model file', disabled: true })
    walk.finish()
    await waitFor(() => expect(screen.getByTestId('le-model')).toHaveTextContent('Lantern 4B (mine)'))
  })

  it('offers the user’s files once the first walk ends, though it opened before that and no own file is chosen', async () => {
    const user = userEvent.setup()
    await setUp(design, ['gemma4_e4b'])
    const walk = walking()
    render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
    await screen.findByTestId('local-enhancer-config')
    await waitFor(() => expect(useLocalEnhancerModelsStore.getState().view).not.toBeNull())
    walk.finish()
    expect((await optionRows(screen.getByTestId('le-model'), user))[1]).toEqual({ value: MINE, label: 'Lantern 4B (mine)', disabled: false })
  })

  it('opens a chosen own file with its thinking switch and the stored choice', async () => {
    await setUp(design, [MINE])
    bridge.config.providers[LOCAL_ENHANCER_PROVIDER_ID]!.local_enhancer_thinking = true
    await useConfigStore.getState().load()
    render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
    await screen.findByTestId('local-enhancer-config')
    const wrap = await screen.findByTestId('le-thinking-wrap')
    expect(within(wrap).getByRole('switch')).toBeChecked()
  })

  it('offers no thinking switch for a file the measured rule gives none', async () => {
    await setUp(design, [MINE], ownFile({ thinkingSwitch: false }))
    render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
    await screen.findByTestId('local-enhancer-config')
    await waitFor(() => expect(useLocalEnhancerModelsStore.getState().view).not.toBeNull())
    expect(screen.queryByTestId('le-thinking-wrap')).toBeNull()
    expect(screen.getByText('Not supported by the selected model')).toBeInTheDocument()
  })
})

describe.each(DESIGN_STYLES)('an own file named where a chosen model is printed (%s)', (design) => {

  it('Chat’s text export names it, reading the user’s files first when they were not read yet', async () => {
    const user = userEvent.setup()
    await setUp(design, [MINE])
    bridge.config.expanded_settings_sections = ['split-prompt-section', 'export']
    await useConfigStore.getState().load()
    useChatStore.setState({ messages: [{ id: 'm1', role: 'assistant', content: 'A lighthouse.', displayContent: 'A lighthouse.', model: MINE }] as never })
    render(
      <MemoryRouter>
        <Sidebar asPersistentPanel autoFetchModels={false} />
      </MemoryRouter>
    )
    useLocalEnhancerModelsStore.setState({ view: null })
    await user.click(await screen.findByRole('button', { name: '.txt' }))
    await waitFor(() => expect(bridge.savedExports).toHaveLength(1))
    expect(bridge.savedExports[0]!.contents).toContain('(Model: Lantern 4B (mine))')
    useChatStore.setState({ messages: [] })
  })

  it('Chat’s text export waits for the first walk of the folders to name it', async () => {
    const user = userEvent.setup()
    await setUp(design, ['gemma4_e4b'])
    bridge.config.expanded_settings_sections = ['split-prompt-section', 'export']
    await useConfigStore.getState().load()
    const walk = walking()
    useChatStore.setState({ messages: [{ id: 'm1', role: 'assistant', content: 'A lighthouse.', displayContent: 'A lighthouse.', model: MINE }] as never })
    render(
      <MemoryRouter>
        <Sidebar asPersistentPanel autoFetchModels={false} />
      </MemoryRouter>
    )
    await user.click(await screen.findByRole('button', { name: '.txt' }))
    await waitFor(() => expect(useLocalEnhancerModelsStore.getState().view).not.toBeNull())
    walk.finish()
    await waitFor(() => expect(bridge.savedExports).toHaveLength(1))
    expect(bridge.savedExports[0]!.contents).toContain('(Model: Lantern 4B (mine))')
    useChatStore.setState({ messages: [] })
  })
})

function Preflight({ id, onReady }: { id: string; onReady: (ready: boolean) => void }): React.JSX.Element {
  const { ensureReady, dialogs } = useLocalEnhancerPreflight()
  return (
    <>
      <button type="button" onClick={() => void ensureReady(id).then(onReady)}>
        Send
      </button>
      {dialogs}
    </>
  )
}

describe.each(DESIGN_STYLES)('the pre-flight for an own file (%s)', (design) => {
  beforeEach(() => {
    bridge.localEnhancerInstallState = { ...bridge.localEnhancerInstallState, llamaCppInstalled: true, downloadedModelIds: [] }
  })

  it('never asks to download it: it is started at once, and the send goes on', async () => {
    const user = userEvent.setup()
    await setUp(design, [MINE])
    const outcomes: boolean[] = []
    render(<Preflight id={MINE} onReady={(ready) => outcomes.push(ready)} />)
    await user.click(screen.getByRole('button', { name: 'Send' }))
    expect(await screen.findByTestId('local-enhancer-download')).toBeInTheDocument()
    expect(screen.queryByTestId('download-start')).toBeNull()
    await waitFor(() => expect(outcomes).toEqual([true]))
    expect(bridge.localEnhancerLoadCalls).toEqual([MINE])
  })

  it('still asks for llama.cpp first when it is not installed', async () => {
    const user = userEvent.setup()
    await setUp(design, [MINE])
    bridge.localEnhancerInstallState = { ...bridge.localEnhancerInstallState, llamaCppInstalled: false }
    render(<Preflight id={MINE} onReady={() => undefined} />)
    await user.click(screen.getByRole('button', { name: 'Send' }))
    expect(await screen.findByTestId('local-enhancer-install')).toBeInTheDocument()
    expect(bridge.localEnhancerLoadCalls).toEqual([])
  })

  it('says a file changed since it was listed before the send, with the way to the model list', async () => {
    const user = userEvent.setup()
    await setUp(design, [MINE])
    const changed = LOCAL_ENHANCER_OWN_FILE_SENTENCES.changed('Lantern 4B (mine)')
    bridge.localEnhancerLoadError = new Error(changed)
    const outcomes: boolean[] = []
    render(<Preflight id={MINE} onReady={(ready) => outcomes.push(ready)} />)
    await user.click(screen.getByRole('button', { name: 'Send' }))
    const dialog = await screen.findByTestId('local-enhancer-download')
    await waitFor(() => expect(dialog).toHaveTextContent(changed))
    await user.click(within(dialog).getByTestId('download-open-models'))
    expect(await screen.findByTestId('local-enhancer-models')).toBeInTheDocument()
    expect(outcomes).toEqual([])
  })

  it('opens the list for its folders alone when the file is another tab’s own model, not Chat’s', async () => {
    const user = userEvent.setup()
    // Bulk Analysis's override: the pre-flight loads MINE while Chat's model is another.
    await setUp(design, ['gemma4_e4b'])
    bridge.localEnhancerLoadError = new Error(LOCAL_ENHANCER_OWN_FILE_SENTENCES.changed('Lantern 4B (mine)'))
    render(<Preflight id={MINE} onReady={() => undefined} />)
    await user.click(screen.getByRole('button', { name: 'Send' }))
    await user.click(await screen.findByTestId('download-open-models'))
    const list = await screen.findByTestId('local-enhancer-models')
    expect(await within(list).findByTestId('local-enhancer-own-refresh')).toBeInTheDocument()
    expect(await within(list).findByText('lantern-4b.Q4_K_M.gguf', { exact: false })).toBeInTheDocument()
    expect(list.querySelectorAll('[data-testid*="-use-"]')).toHaveLength(0)
    expect(chosen()).toEqual(['gemma4_e4b'])
  })

  it('says a cancelled start was cancelled, not that another model is loaded', async () => {
    const user = userEvent.setup()
    await setUp(design, [MINE])
    // A cancel before the switch leaves the model that was loaded running: MAIN's status is that one's.
    vi.mocked(window.api.localEnhancer.load).mockResolvedValueOnce({
      ...bridge.localEnhancerStatus,
      state: 'running',
      statusText: 'Loaded: Gemma 4 E4B',
      loadedModelId: 'gemma4_e4b',
      serverBaseUrl: 'http://127.0.0.1:8099'
    })
    render(<Preflight id={MINE} onReady={() => undefined} />)
    await user.click(screen.getByRole('button', { name: 'Send' }))
    const dialog = await screen.findByTestId('local-enhancer-download')
    await waitFor(() => expect(within(dialog).getByTestId('download-retry')).toBeInTheDocument())
    expect(dialog).toHaveTextContent('Cancelled.')
    expect(dialog).not.toHaveTextContent('Loaded:')
  })
})
