import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DESIGN_STYLES, LOCAL_ENHANCER_PROVIDER_ID, type DesignStyle } from '@shared/config'
import type { LocalEnhancerOwnFileState } from '@shared/ipc'
import { ComposerModelPill } from '@/components/composer/Composer'
import { LocalEnhancerDownloadDialog } from '@/components/dialogs/LocalEnhancerRuntimeDialogs'
import { LocalEnhancerModelsHost } from '@/components/local-enhancer/LocalEnhancerModelsHost'
import { ModelPickerDialog } from '@/components/sidebar/QuickSettings'
import { Sidebar } from '@/components/sidebar/Sidebar'
import { useConfigStore } from '@/stores/config'
import { useGlobalDialogStore } from '@/stores/global-dialogs'
import { useLocalEnhancerStore } from '@/stores/local-enhancer'
import { localEnhancerOwnModelsOf, useLocalEnhancerModelsStore } from '@/stores/local-enhancer-models'
import { useSnackbarStore } from '@/components/ui/Snackbar'
import { useShellStore } from '@/stores/shell'
import { installMockBridge, localEnhancerHubDownloadFor, localEnhancerModelListFor, localEnhancerOwnFilesFor, type MockBridgeState } from './mock-bridge'
import { showTextModel, textModelRow } from './text-model-window-helpers'

/**
 * which Built-in AI · Text models are on this computer, wherever one is chosen: the picker and the Workspace
 * panel list what is here first, mark every model, fold the rest into one line, follow a download made anywhere, and
 * open the model list, whose choice drops nothing the user ticked. Other providers' lists are as they were.
 */

let bridge: MockBridgeState

const READY = 'qwen35_4b_abliterated'
const AWAY = 'gemma4_e4b'
const OLDER = 'llama_joycaption_beta_one'

type Entries = NonNullable<Parameters<typeof localEnhancerModelListFor>[1]>

const HUB = 'own:1f1f1f1f1f1f1f1f'

/** A model chosen on Hugging Face and here, as MAIN lists it among the own files. */
function hubFile(overrides: Partial<LocalEnhancerOwnFileState> = {}): LocalEnhancerOwnFileState {
  return {
    id: HUB,
    name: 'lantern-9b-Q4_K_M',
    fileName: 'lantern-9b-Q4_K_M.gguf',
    folderId: 'cccccccccccccccc',
    folderKind: 'downloaded',
    bytes: 5 * 1024 ** 3,
    parts: 1,
    architecture: 'qwen35',
    quantisation: 'Q4_K_M',
    trainedContext: 32_768,
    contextLength: 32_768,
    projector: false,
    pairing: 'none',
    thinkingSwitch: false,
    inUse: false,
    confirmed: null,
    ...overrides
  }
}

const listOf = (entries: Entries): ReturnType<typeof localEnhancerModelListFor> => localEnhancerModelListFor(bridge.localEnhancerCatalog, entries)

async function setUp(design: DesignStyle, selected: string[], entries: Entries = { [READY]: { state: 'downloaded' } }): Promise<void> {
  document.documentElement.dataset['design'] = design
  bridge.config.design_style = design
  bridge.config.api_provider = LOCAL_ENHANCER_PROVIDER_ID
  bridge.config.providers[LOCAL_ENHANCER_PROVIDER_ID]!.selected_models = selected
  bridge.config.expanded_settings_sections = ['split-prompt-section', 'configuration']
  bridge.localEnhancerModelList = listOf(entries)
  bridge.localEnhancerInstallState = {
    ...bridge.localEnhancerInstallState,
    llamaCppInstalled: true,
    downloadedModelIds: Object.entries(entries).flatMap(([id, entry]) => (entry.state === 'downloaded' ? [id] : []))
  }
  bridge.models = bridge.localEnhancerCatalog.map((model) => ({
    id: model.id,
    name: model.label,
    backends: ['gguf'],
    supportsImage: model.supportsImage,
    supportsVideo: model.supportsVideo,
    supportsAudio: false,
    supportsThinking: model.supportsThinking,
    defaultBackend: 'gguf'
  }))
  await useConfigStore.getState().load()
  await useLocalEnhancerStore.getState().refresh()
}

function chosen(): readonly string[] | null | undefined {
  return useConfigStore.getState().config?.providers[LOCAL_ENHANCER_PROVIDER_ID]?.selected_models
}

function renderPanel(): void {
  render(
    <MemoryRouter>
      <Sidebar asPersistentPanel />
      <LocalEnhancerModelsHost />
    </MemoryRouter>
  )
}

const toast = (): string => useSnackbarStore.getState().entries.at(-1)?.message ?? ''
const run = (name: 'here' | 'away' | 'folded'): HTMLElement => document.querySelector<HTMLElement>(`[data-run="${name}"]`)!

beforeEach(() => {
  bridge = installMockBridge()
  useShellStore.setState({ modalDepth: 0 })
  useConfigStore.setState({ config: null })
  useGlobalDialogStore.setState({ textModelsOpen: false })
  useSnackbarStore.setState({ entries: [] })
  useLocalEnhancerStore.setState({ installState: null, log: [] })
  useLocalEnhancerModelsStore.setState({ view: null, loadError: null })
})

afterEach(() => {
  useLocalEnhancerModelsStore.setState({ view: null })
})

describe.each(DESIGN_STYLES)('the model picker on Built-in AI · Text (%s)', (design) => {
  it('lists what is on this computer first, marked, and folds the rest into one line that opens', async () => {
    const user = userEvent.setup()
    await setUp(design, [READY])
    render(<ModelPickerDialog open onClose={() => undefined} />)
    const ready = await screen.findByRole('checkbox', { name: /Qwen3\.5-4B Abliterated.*Ready on this computer/u })
    expect(within(run('here')).getAllByRole('checkbox')).toEqual([ready])
    expect(ready).toHaveTextContent('32,768-token context')
    expect(screen.getAllByTestId('model-picker-group').map((heading) => heading.textContent)).toEqual(['On this computer1'])
    expect(screen.queryByTestId(`model-chip-${AWAY}`)).toBeNull()

    const fold = screen.getByTestId('model-picker-fold')
    expect(fold).toHaveTextContent('17 more to download')
    expect(fold).toHaveAttribute('aria-expanded', 'false')
    await user.click(fold)
    expect(fold).toHaveAttribute('aria-expanded', 'true')
    expect(within(run('folded')).getByRole('checkbox', { name: /Gemma 4 E4B 131,072.*5\.9 GB to download, not on this computer/u })).toBeInTheDocument()
    expect(screen.getByTestId(`model-chip-${OLDER}`)).toHaveTextContent('Older model')
    await user.click(fold)
    expect(screen.queryByTestId(`model-chip-${AWAY}`)).toBeNull()
  })

  it('keeps a chosen model and one under way in view though they are not here', async () => {
    await setUp(design, [AWAY], {
      [READY]: { state: 'downloaded' },
      gemma4_e2b_qat: { state: 'downloading', receivedBytes: 0 },
      gemma4_12b_qat: { state: 'waiting' }
    })
    render(<ModelPickerDialog open onClose={() => undefined} />)
    await screen.findByTestId('model-picker-fold')
    expect(within(run('away')).getAllByRole('checkbox').map((row) => row.dataset['testid'])).toEqual([
      `model-chip-${AWAY}`,
      'model-chip-gemma4_e2b_qat',
      'model-chip-gemma4_12b_qat'
    ])
    expect(screen.getByTestId('model-chip-gemma4_e2b_qat')).toHaveTextContent('0%')
    expect(screen.getByTestId('model-chip-gemma4_12b_qat')).toHaveTextContent('Waiting')
  })

  it('shows what a search finds without the fold, and a model picked there is still chosen', async () => {
    const user = userEvent.setup()
    await setUp(design, [READY])
    render(<ModelPickerDialog open onClose={() => undefined} />)
    await screen.findByTestId('model-picker-fold')
    await user.type(screen.getByRole('textbox', { name: 'Search models' }), 'gpt-oss')
    expect(screen.queryByTestId('model-picker-fold')).toBeNull()
    await user.click(screen.getByTestId('model-chip-gpt_oss_20b'))
    expect(chosen()).toEqual([READY, 'gpt_oss_20b'])
  })

  it('says so when no model is here, with every one in view', async () => {
    await setUp(design, [], {})
    render(<ModelPickerDialog open onClose={() => undefined} />)
    expect(await screen.findByTestId('model-picker-none-here')).toHaveTextContent('No model is on this computer yet.')
    expect(screen.queryByTestId('model-picker-fold')).toBeNull()
    expect(screen.getAllByRole('checkbox')).toHaveLength(bridge.localEnhancerCatalog.length)
  })

  it('does not say that none is here while the user’s folders are still being read', async () => {
    await setUp(design, [], {})
    bridge.localEnhancerModelList = { ...listOf({}), own: localEnhancerOwnFilesFor({ walking: true, walkedAt: null }) }
    render(<ModelPickerDialog open onClose={() => undefined} />)
    await screen.findByTestId('model-picker-group')
    expect(screen.queryByTestId('model-picker-none-here')).toBeNull()
    act(() => bridge.pushLocalEnhancerModels(listOf({})))
    expect(screen.getByTestId('model-picker-none-here')).toBeInTheDocument()
  })

  it('says nothing of what is here until it is read, and lists every model meanwhile', async () => {
    await setUp(design, [READY])
    vi.mocked(window.api.localEnhancer.modelList).mockReturnValue(new Promise(() => undefined))
    vi.mocked(window.api.localEnhancer.installState).mockReturnValue(new Promise(() => undefined))
    render(<ModelPickerDialog open onClose={() => undefined} />)
    expect(await screen.findAllByRole('checkbox')).toHaveLength(bridge.localEnhancerCatalog.length)
    expect(screen.queryByTestId('model-picker-group')).toBeNull()
    expect(document.querySelector('.settings-model-state')).toBeNull()
  })

  it('keeps a ticked row where it is, and the focus on it, until the focus leaves the list', async () => {
    const user = userEvent.setup()
    await setUp(design, [READY])
    render(<ModelPickerDialog open onClose={() => undefined} />)
    await user.click(await screen.findByTestId('model-picker-fold'))
    const row = within(run('folded')).getByTestId(`model-chip-${AWAY}`)
    row.focus()
    await user.keyboard(' ')
    await waitFor(() => expect(chosen()).toEqual([READY, AWAY]))
    expect(row).toHaveFocus()
    expect(row).toBeChecked()
    expect(run('folded')).toContainElement(row)
    // A second press undoes it, on the same row.
    await user.keyboard(' ')
    await waitFor(() => expect(chosen()).toEqual([READY]))
    expect(row).toHaveFocus()
    await user.keyboard(' ')
    await waitFor(() => expect(chosen()).toEqual([READY, AWAY]))
    act(() => screen.getByRole('textbox', { name: 'Search models' }).focus())
    expect(within(run('away')).getByTestId(`model-chip-${AWAY}`)).toBeChecked()
  })

  it('moves nothing under a button that is being pressed, only after its click', async () => {
    const user = userEvent.setup()
    await setUp(design, [READY, AWAY])
    let closed = 0
    render(<ModelPickerDialog open onClose={() => (closed += 1)} />)
    await user.click(await screen.findByTestId(`model-chip-${AWAY}`))
    await waitFor(() => expect(chosen()).toEqual([READY]))
    const done = screen.getByRole('button', { name: 'Done' })
    await user.pointer({ keys: '[MouseLeft>]', target: done })
    expect(within(run('away')).getByTestId(`model-chip-${AWAY}`)).not.toBeChecked()
    await user.pointer({ keys: '[/MouseLeft]', target: done })
    expect(closed).toBe(1)
    await waitFor(() => expect(run('away')).toBeNull())
  })

  it('moves nothing under a button that is being tapped: a touch lets go before the focus moves', async () => {
    await setUp(design, [READY, AWAY])
    render(<ModelPickerDialog open onClose={() => undefined} />)
    const row = await screen.findByTestId(`model-chip-${AWAY}`)
    act(() => row.focus())
    fireEvent.click(row)
    await waitFor(() => expect(chosen()).toEqual([READY]))
    const done = screen.getByRole('button', { name: 'Done' })
    fireEvent.pointerDown(done, { pointerType: 'touch' })
    fireEvent.pointerUp(done, { pointerType: 'touch' })
    fireEvent.mouseDown(done)
    act(() => done.focus())
    expect(run('away')).toContainElement(row)
    fireEvent.mouseUp(done)
    fireEvent.click(done)
    await waitFor(() => expect(run('away')).toBeNull())
  })

  it('ticks nothing by the second click of a double-click that opened the fold', async () => {
    await setUp(design, [READY])
    render(<ModelPickerDialog open onClose={() => undefined} />)
    fireEvent.click(await screen.findByTestId('model-picker-fold'), { detail: 1 })
    const row = screen.getByTestId(`model-chip-${AWAY}`)
    fireEvent.click(row, { detail: 2 })
    expect(row).not.toBeChecked()
    // A press of its own is a press.
    fireEvent.click(row, { detail: 1 })
    await waitFor(() => expect(chosen()).toEqual([READY, AWAY]))
  })

  it('does not say that no model is here because a space in the search leaves it out', async () => {
    const user = userEvent.setup()
    await setUp(design, [])
    bridge.models = bridge.models.map((model) => (model.id === READY ? { ...model, name: 'one-word' } : model))
    render(<ModelPickerDialog open onClose={() => undefined} />)
    await screen.findByTestId('model-picker-fold')
    await user.type(screen.getByRole('textbox', { name: 'Search models' }), ' ')
    expect(screen.queryByTestId(`model-chip-${READY}`)).toBeNull()
    expect(screen.queryByTestId('model-picker-none-here')).toBeNull()
  })

  it('brings a model ticked in the fold into view when the fold is closed', async () => {
    const user = userEvent.setup()
    await setUp(design, [READY])
    render(<ModelPickerDialog open onClose={() => undefined} />)
    const fold = await screen.findByTestId('model-picker-fold')
    await user.click(fold)
    await user.click(screen.getByTestId(`model-chip-${AWAY}`))
    await user.click(fold)
    expect(fold).toHaveAttribute('aria-expanded', 'false')
    expect(within(run('away')).getByTestId(`model-chip-${AWAY}`)).toBeChecked()
  })

  it('does not reorder what a search found, or a list with nothing here, when one is ticked', async () => {
    const user = userEvent.setup()
    await setUp(design, [], {})
    render(<ModelPickerDialog open onClose={() => undefined} />)
    const order = (): (string | undefined)[] => screen.getAllByRole('checkbox').map((row) => row.dataset['testid'])
    await screen.findByTestId('model-picker-none-here')
    const before = order()
    await user.click(screen.getByTestId('model-chip-gpt_oss_20b'))
    await waitFor(() => expect(chosen()).toEqual(['gpt_oss_20b']))
    expect(order()).toEqual(before)
    await user.type(screen.getByRole('textbox', { name: 'Search models' }), 'gemma')
    const found = order()
    await user.click(screen.getByTestId('model-chip-gemma4_31b_qat'))
    await waitFor(() => expect(chosen()).toHaveLength(2))
    expect(order()).toEqual(found)
  })

  it('keeps the focus on a row its finished download moves to the other group', async () => {
    await setUp(design, [READY], { [READY]: { state: 'downloaded' }, [AWAY]: { state: 'downloading' } })
    render(<ModelPickerDialog open onClose={() => undefined} />)
    const row = await screen.findByTestId(`model-chip-${AWAY}`)
    await waitFor(() => expect(run('away')).toContainElement(row))
    act(() => row.focus())
    act(() => bridge.pushLocalEnhancerModels(listOf({ [READY]: { state: 'downloaded' }, [AWAY]: { state: 'downloaded' } })))
    expect(within(run('here')).getByTestId(`model-chip-${AWAY}`)).toHaveFocus()
  })

  it('does not call a model ready while its engine is not installed', async () => {
    await setUp(design, [READY])
    bridge.localEnhancerInstallState = { ...bridge.localEnhancerInstallState, llamaCppInstalled: false }
    render(<ModelPickerDialog open onClose={() => undefined} />)
    await waitFor(() => expect(within(run('here')).getByTestId(`model-chip-${READY}`)).toHaveTextContent('Needs the engine'))
  })

  it('has no groups, marks or way to these models on another provider', async () => {
    await setUp(design, [READY])
    bridge.config.api_provider = 'OpenAI'
    await useConfigStore.getState().load()
    render(<ModelPickerDialog open onClose={() => undefined} />)
    expect((await screen.findAllByRole('checkbox')).length).toBeGreaterThan(0)
    expect(screen.queryByTestId('model-picker-group')).toBeNull()
    expect(screen.queryByTestId('model-picker-manage')).toBeNull()
    expect(document.querySelector('.settings-model-state')).toBeNull()
  })
})

describe.each(DESIGN_STYLES)('Manage models… (%s)', (design) => {
  const BOTH = { [READY]: { state: 'downloaded' as const }, gemma4_12b_qat: { state: 'downloaded' as const } }

  async function manage(selected: string[]): Promise<ReturnType<typeof userEvent.setup>> {
    const user = userEvent.setup()
    await setUp(design, selected, BOTH)
    render(<ModelPickerDialog open onClose={() => undefined} />)
    await user.click(await screen.findByTestId('model-picker-manage'))
    await screen.findByTestId('local-enhancer-models')
    return user
  }

  it('joins the models the writer ticked, dropping none', async () => {
    const user = await manage([AWAY, READY])
    expect(within(await textModelRow(AWAY)).getByText('Chosen')).toBeInTheDocument()
    expect(within(await textModelRow(READY)).getByText('Chosen')).toBeInTheDocument()
    await showTextModel('gemma4_12b_qat', user)
    await user.click(screen.getByTestId('local-enhancer-model-use-gemma4_12b_qat'))
    await waitFor(() => expect(chosen()).toEqual(['gemma4_12b_qat', AWAY, READY]))
    expect(await screen.findByTestId('local-enhancer-model-chosen-gemma4_12b_qat')).toBeInTheDocument()
  })

  it('takes the place of the writer’s one model, which may not even be here', async () => {
    const user = await manage([AWAY])
    await showTextModel('gemma4_12b_qat', user)
    await user.click(screen.getByTestId('local-enhancer-model-use-gemma4_12b_qat'))
    await waitFor(() => expect(chosen()).toEqual(['gemma4_12b_qat']))
  })

  it('puts it in the place of a file that is gone and keeps the model beside it', async () => {
    const user = await manage(['own:9999999999999999', READY])
    await showTextModel('gemma4_12b_qat', user)
    await user.click(screen.getByTestId('local-enhancer-model-use-gemma4_12b_qat'))
    await waitFor(() => expect(chosen()).toEqual(['gemma4_12b_qat', READY]))
  })

  it('says a choice was not made when it could not be saved', async () => {
    const user = await manage([AWAY])
    vi.mocked(window.api.config.patch).mockRejectedValueOnce(new Error('the drive is full'))
    await showTextModel('gemma4_12b_qat', user)
    await user.click(screen.getByTestId('local-enhancer-model-use-gemma4_12b_qat'))
    await waitFor(() => expect(toast()).toContain('Gemma 4 12B (QAT) could not be chosen'))
    expect(chosen()).toEqual([AWAY])
  })

  it('marks no model as chosen for a part of the app that only follows the chat', async () => {
    const user = userEvent.setup()
    await setUp(design, [READY], BOTH)
    const picked: string[] = []
    render(
      <ModelPickerDialog
        open
        onClose={() => undefined}
        choice={{ provider: LOCAL_ENHANCER_PROVIDER_ID, model: READY, follows: true, onPick: (_provider, model) => picked.push(model) }}
      />
    )
    await user.click(await screen.findByTestId('model-picker-manage'))
    await showTextModel(READY, user)
    await user.click(screen.getByTestId(`local-enhancer-model-use-${READY}`))
    await waitFor(() => expect(picked).toEqual([READY]))
  })

})

describe.each(DESIGN_STYLES)('the model list the shell opens (%s)', (design) => {
  const BOTH = { [READY]: { state: 'downloaded' as const }, gemma4_12b_qat: { state: 'downloaded' as const } }

  it('from the panel, joins every model that is ticked', async () => {
    const user = userEvent.setup()
    await setUp(design, [AWAY, READY], BOTH)
    renderPanel()
    await user.click(await screen.findByTestId('sidebar-models-manage'))
    await showTextModel('gemma4_12b_qat', user)
    await user.click(screen.getByTestId('local-enhancer-model-use-gemma4_12b_qat'))
    await waitFor(() => expect(chosen()).toEqual(['gemma4_12b_qat', AWAY, READY]))
    await waitFor(() => expect(toast()).toBe('Gemma 4 12B (QAT) is chosen.'))
  })

  it('says which provider goes on answering when Chat is on another one, and does not change it', async () => {
    const user = userEvent.setup()
    await setUp(design, [READY], BOTH)
    bridge.config.api_provider = 'OpenAI'
    await useConfigStore.getState().load()
    render(<LocalEnhancerModelsHost />)
    act(() => useGlobalDialogStore.getState().openTextModels())
    await showTextModel('gemma4_12b_qat', user)
    await user.click(screen.getByTestId('local-enhancer-model-use-gemma4_12b_qat'))
    await waitFor(() => expect(toast()).toBe('Gemma 4 12B (QAT) is now the model of Built-in AI · Text. Chat still uses OpenAI.'))
    expect(useConfigStore.getState().config?.api_provider).toBe('OpenAI')
  })
})

describe.each(DESIGN_STYLES)('the Workspace panel on Built-in AI · Text (%s)', (design) => {
  const THREE = { [READY]: { state: 'downloaded' as const }, gemma4_12b_qat: { state: 'downloaded' as const }, gpt_oss_20b: { state: 'downloaded' as const } }
  const order = (group: 'here' | 'away'): (string | undefined)[] => within(run(group)).getAllByRole('checkbox').map((row) => row.dataset['testid'])

  it('keeps the order of its models while one is ticked, and puts the ticked ones first once the focus leaves', async () => {
    const user = userEvent.setup()
    await setUp(design, [READY], THREE)
    renderPanel()
    const last = await screen.findByTestId('sidebar-model-gpt_oss_20b')
    const before = order('here')
    expect(before).toEqual([`sidebar-model-${READY}`, 'sidebar-model-gemma4_12b_qat', 'sidebar-model-gpt_oss_20b'])
    await user.click(last)
    await waitFor(() => expect(chosen()).toEqual([READY, 'gpt_oss_20b']))
    expect(order('here')).toEqual(before)
    expect(last).toHaveFocus()
    act(() => screen.getByRole('textbox', { name: 'Search models' }).focus())
    expect(order('here')).toEqual([`sidebar-model-${READY}`, 'sidebar-model-gpt_oss_20b', 'sidebar-model-gemma4_12b_qat'])
  })

  it('shows a model chosen from elsewhere while the focus is in its list', async () => {
    await setUp(design, [READY], THREE)
    renderPanel()
    const first = await screen.findByTestId(`sidebar-model-${READY}`)
    act(() => first.focus())
    await act(async () => {
      await useConfigStore.getState().patch({ providerSelectedModels: { provider: LOCAL_ENHANCER_PROVIDER_ID, models: [READY, AWAY] } })
    })
    expect(within(run('away')).getByTestId(`sidebar-model-${AWAY}`)).toBeChecked()
  })

  it('says what is on its way from Hugging Face, which no list offers yet', async () => {
    await setUp(design, [], {})
    const hub = localEnhancerHubDownloadFor({ id: HUB, name: 'lantern-9b-Q4_K_M', state: 'downloading', totalBytes: 100, receivedBytes: 80, bytesOnDisk: 80 })
    bridge.localEnhancerModelList = { ...listOf({}), hub: [hub] }
    renderPanel()
    expect(await screen.findByTestId('sidebar-models-arriving')).toHaveTextContent('lantern-9b-Q4_K_M from Hugging Face: 80% downloaded.')
    expect(screen.queryByTestId('sidebar-models-none-here')).toBeNull()
  })

  it('has the same two groups and marks, and its button opens the model list', async () => {
    const user = userEvent.setup()
    await setUp(design, [READY])
    renderPanel()
    expect(await screen.findByRole('checkbox', { name: 'Qwen3.5-4B Abliterated Ready on this computer' })).toBeChecked()
    expect(screen.queryByTestId(`sidebar-model-${AWAY}`)).toBeNull()
    await user.click(screen.getByTestId('sidebar-models-fold'))
    expect(screen.getByTestId(`sidebar-model-${AWAY}`)).toBeInTheDocument()
    await user.click(screen.getByTestId('sidebar-models-manage'))
    expect(await screen.findByTestId('local-enhancer-models')).toBeInTheDocument()
  })

  it('moves a model the moment its download ends, with the model list closed', async () => {
    await setUp(design, [READY])
    renderPanel()
    await screen.findByTestId('sidebar-models-fold')
    act(() => bridge.pushLocalEnhancerModels(listOf({ [READY]: { state: 'downloaded' }, [AWAY]: { state: 'downloading' } })))
    expect(within(run('away')).getByTestId(`sidebar-model-${AWAY}`)).toHaveTextContent('0%')
    act(() => bridge.pushLocalEnhancerModels(listOf({ [READY]: { state: 'downloaded' }, [AWAY]: { state: 'downloaded' } })))
    expect(within(run('here')).getByTestId(`sidebar-model-${AWAY}`)).toHaveTextContent('Ready')
    act(() => bridge.pushLocalEnhancerModels(listOf({ [READY]: { state: 'downloaded' } })))
    expect(within(run('here')).queryByTestId(`sidebar-model-${AWAY}`)).toBeNull()
  })

  it('lists a model a newer catalogue added since the panel fetched its models', async () => {
    await setUp(design, [READY])
    const added = bridge.models.at(-1)!
    bridge.models = bridge.models.slice(0, -1)
    bridge.localEnhancerModelList = { ...bridge.localEnhancerModelList, entries: bridge.localEnhancerModelList.entries.slice(0, -1) }
    renderPanel()
    expect(await screen.findByTestId('sidebar-models-fold')).toHaveTextContent('16 more to download')
    bridge.models = [...bridge.models, added]
    act(() => bridge.pushLocalEnhancerModels(listOf({ [READY]: { state: 'downloaded' }, [added.id]: { state: 'downloaded' } })))
    expect(within(run('here')).getByTestId(`sidebar-model-${READY}`)).toBeInTheDocument()
    expect(await screen.findByTestId(`sidebar-model-${added.id}`)).toHaveTextContent('Ready')
  })

  it('reads the list again once a message’s load has fetched and started a model', async () => {
    await setUp(design, [AWAY], {})
    renderPanel()
    await screen.findByTestId('sidebar-models-none-here')
    bridge.localEnhancerModelList = listOf({ [AWAY]: { state: 'downloaded' } })
    await act(async () => {
      await useLocalEnhancerStore.getState().load(AWAY)
    })
    await waitFor(() => expect(within(run('here')).getByTestId(`sidebar-model-${AWAY}`)).toHaveTextContent('Loaded'))
    // Unloaded, only a list read since then knows that its files are here.
    bridge.localEnhancerStatus = { ...bridge.localEnhancerStatus, state: 'idle', loadedModelId: null, serverBaseUrl: null }
    await act(async () => {
      await useLocalEnhancerStore.getState().unload()
    })
    expect(within(run('here')).getByTestId(`sidebar-model-${AWAY}`)).toHaveTextContent('Ready')
  })

  it('reads the list again when another llama.cpp build is to be used', async () => {
    await setUp(design, [READY], { [READY]: { state: 'downloaded', needsBuild: 'b13677' } })
    renderPanel()
    await waitFor(() => expect(within(run('here')).getByTestId(`sidebar-model-${READY}`)).toHaveTextContent('Needs a newer engine'))
    bridge.localEnhancerModelList = listOf({ [READY]: { state: 'downloaded' } })
    act(() => useLocalEnhancerStore.setState((state) => ({ status: { ...state.status, llamaBuild: 'b99999' } })))
    await waitFor(() => expect(within(run('here')).getByTestId(`sidebar-model-${READY}`)).toHaveTextContent('Ready'))
  })

  it('lets go of a model from Hugging Face the moment it is deleted', async () => {
    const user = userEvent.setup()
    await setUp(design, [HUB, READY])
    const withHub = { ...listOf({ [READY]: { state: 'downloaded' } }), own: localEnhancerOwnFilesFor({ files: [hubFile()] }) }
    bridge.localEnhancerModelList = withHub
    const catalogModels = bridge.models
    bridge.models = [...catalogModels, { ...catalogModels[0]!, id: HUB, name: 'lantern-9b-Q4_K_M' }]
    renderPanel()
    await waitFor(() => expect(within(run('here')).getByTestId(`sidebar-model-${HUB}`)).toHaveTextContent('Ready'))
    bridge.models = catalogModels
    bridge.localEnhancerModelList = { ...withHub, own: localEnhancerOwnFilesFor() }
    act(() => bridge.pushLocalEnhancerModels(bridge.localEnhancerModelList))
    expect(screen.queryByTestId(`sidebar-model-${HUB}`)).toBeNull()
    // Gone, it is let go of by the next pick.
    await user.click(screen.getByTestId('sidebar-models-fold'))
    await waitFor(() => expect(screen.getByTestId(`sidebar-model-${AWAY}`)).toBeInTheDocument())
    await user.click(screen.getByTestId(`sidebar-model-${AWAY}`))
    await waitFor(() => expect(chosen()).toEqual([READY, AWAY]))
  })
})

describe('MAIN’s pushes while a model downloads', () => {
  it('give the same own models as the same array, so nothing that names a model is drawn again', async () => {
    await setUp('signal', [READY])
    const view = (receivedBytes: number, files: LocalEnhancerOwnFileState[]): ReturnType<typeof listOf> => ({
      ...listOf({ [AWAY]: { state: 'downloading', receivedBytes } }),
      own: localEnhancerOwnFilesFor({ files })
    })
    const first = localEnhancerOwnModelsOf(view(1, [hubFile()]))
    // What the server holds is not a fact of the model.
    expect(localEnhancerOwnModelsOf(view(2, [hubFile({ inUse: true })]))).toBe(first)
    const renamed = localEnhancerOwnModelsOf(view(3, [hubFile({ name: 'Another name' })]))
    expect(renamed).not.toBe(first)
    expect(renamed[0]?.label).toBe('Another name')
  })
})

describe.each(DESIGN_STYLES)('a catalogue model named where it is chosen (%s)', (design) => {
  it('is its name on the composer’s button, never its id', async () => {
    await setUp(design, [AWAY])
    render(<ComposerModelPill provider={LOCAL_ENHANCER_PROVIDER_ID} models={[AWAY, READY]} warn={false} onClick={() => undefined} testId="pill" />)
    expect(screen.getByTestId('pill')).toHaveTextContent('Gemma 4 E4B')
    expect(screen.getByTestId('pill')).not.toHaveTextContent(AWAY)
  })

  it('is asked about with its own size before it downloads', async () => {
    await setUp(design, [AWAY])
    render(<LocalEnhancerDownloadDialog open modelId={AWAY} onResult={() => undefined} />)
    expect(await screen.findByTestId('download-size')).toHaveTextContent('It downloads 5.9 GB, once, into the folder below.')
  })
})
