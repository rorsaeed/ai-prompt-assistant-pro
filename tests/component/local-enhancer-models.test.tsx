import { StrictMode } from 'react'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DESIGN_STYLES, LOCAL_ENHANCER_LABEL, type DesignStyle } from '@shared/config'
import { LOCAL_ENHANCER_MODEL_IDS } from '@shared/local-enhancer'
import { LocalEnhancerModelList } from '@/components/local-enhancer/LocalEnhancerModelList'
import { LocalEnhancerModelsDialog } from '@/components/local-enhancer/LocalEnhancerModelsDialog'
import { LocalEnhancerConfigDialog } from '@/components/dialogs/LocalEnhancerConfigDialog'
import { useConfigStore } from '@/stores/config'
import { useLocalEnhancerStore } from '@/stores/local-enhancer'
import { useLocalEnhancerModelsStore } from '@/stores/local-enhancer-models'
import { useShellStore } from '@/stores/shell'
import { installMockBridge, localEnhancerHubDownloadFor, localEnhancerModelListFor, type MockBridgeState } from './mock-bridge'
import { chooseOption } from './select-helpers'
import { showTextModel, showTextModelsTab, textModelIds, textModelRow } from './text-model-window-helpers'

/**
 * in window — Built-in AI · Text's model list: its groups (what is here, what is not finished, what
 * could be downloaded, then those the catalogue marks older under *Older models*), a model's page with every state an entry can be in (downloaded, not downloaded, downloading with progress and Cancel, waiting, no room
 * with the free space, needs a newer engine, a file missing, in use, a failed download, no longer offered), its
 * actions (Download, Cancel, Delete with its confirmation, Use this model), the published list's check, and its
 * loading and error states. One list in every design: each test expects the same.
 */

let bridge: MockBridgeState

const NEWER = 'gemma4_12b_qat'
const OLDER = 'gemma4_e4b'
const GB = 1024 ** 3

async function setUp(design: DesignStyle): Promise<void> {
  document.documentElement.dataset['design'] = design
  bridge.config.design_style = design
  await useConfigStore.getState().load()
  await useLocalEnhancerStore.getState().refresh()
}

function list(entries: Parameters<typeof localEnhancerModelListFor>[1] = {}, overrides: Parameters<typeof localEnhancerModelListFor>[2] = {}): void {
  bridge.localEnhancerModelList = localEnhancerModelListFor(bridge.localEnhancerCatalog, entries, overrides)
}

/** The words at the end of a model's row. */
async function rowMark(id: string): Promise<string> {
  return (await textModelRow(id)).querySelector('.slib-row-state')?.textContent ?? ''
}

function renderList(): void {
  render(<LocalEnhancerModelsDialog open onClose={() => undefined} />)
}

/** A model's place in the catalogue, which orders a group of the list. */
function order(id: string): number {
  return bridge.localEnhancerCatalog.findIndex((model) => model.id === id)
}

function row(id: string): HTMLElement {
  return screen.getByTestId(`local-enhancer-model-${id}`)
}

function state(id: string): string {
  return screen.getByTestId(`local-enhancer-model-state-${id}`).textContent ?? ''
}

beforeEach(() => {
  bridge = installMockBridge()
  useShellStore.setState({ modalDepth: 0 })
  useConfigStore.setState({ config: null })
  useLocalEnhancerStore.setState({ installState: null, log: [] })
  useLocalEnhancerModelsStore.setState({ view: null, loadError: null, actionErrors: {}, pending: [] })
})

afterEach(() => {
  vi.unstubAllGlobals()
  useLocalEnhancerModelsStore.setState({ view: null })
})

describe.each(DESIGN_STYLES)('the model list of Built-in AI · Text (%s)', (design) => {
  beforeEach(() => setUp(design))

  it('opens as its own dialog, lists the current models first and those the catalogue marks older under Older models', async () => {
    renderList()
    const dialog = await screen.findByTestId('local-enhancer-models')
    expect(dialog).toHaveAccessibleName(`${LOCAL_ENHANCER_LABEL} models`)
    // It opens on the model chosen, with its page beside the list.
    expect(await textModelRow(OLDER)).toHaveAttribute('aria-selected', 'true')
    expect(row(OLDER)).toBeInTheDocument()
    const newer = screen.getByRole('group', { name: 'To download' })
    const older = screen.getByRole('group', { name: 'Older models' })
    // The groups' order on the page, and the catalogue's own mark (the approved list): only an entry it marks
    // `older` is under Older models, in the catalogue's order; the other six of the seven, the default among them, stay
    // current.
    expect(newer.compareDocumentPosition(older) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    const markedOlder = bridge.localEnhancerCatalog.filter((model) => model.status === 'older').map((model) => model.id)
    expect(markedOlder).toEqual(['llama_joycaption_beta_one'])
    expect(textModelIds('older')).toEqual(markedOlder)
    expect(textModelIds('away')).toEqual(bridge.localEnhancerCatalog.filter((model) => model.status !== 'older').map((model) => model.id))
    expect(textModelIds('away')).toEqual(expect.arrayContaining(LOCAL_ENHANCER_MODEL_IDS.filter((id) => id !== 'llama_joycaption_beta_one')))
    expect(textModelIds('away')).toEqual(expect.arrayContaining([OLDER, NEWER]))
    // Its name, description, size, memory and what it can do.
    await showTextModel(NEWER)
    const gemma = row(NEWER)
    expect(gemma).toHaveTextContent('Gemma 4 12B (QAT)')
    expect(gemma).toHaveTextContent('6.7 GB download')
    expect(gemma).toHaveTextContent('About 11 GB of memory')
    expect(gemma).toHaveTextContent('Images')
    expect(gemma).toHaveTextContent('Video frames')
    expect(gemma).toHaveTextContent('Thinking')
    expect(await showTextModel('ministral3_8b')).toHaveTextContent('Memory use not measured yet')
    expect(await showTextModel('gpt_oss_20b')).toHaveTextContent('Always thinks')
    // Opening it asks for nothing to be downloaded.
    expect(bridge.localEnhancerModelCalls).toEqual([])
  })

  it('shows an entry a newer catalogue marks older under Older models', async () => {
    bridge.localEnhancerCatalog = bridge.localEnhancerCatalog.map((model) =>
      model.id === NEWER ? { ...model, status: 'older' as const } : model
    )
    await useLocalEnhancerStore.getState().refresh()
    list()
    renderList()
    await textModelRow(NEWER)
    expect(textModelIds('older')).toContain(NEWER)
    expect(textModelIds('away')).not.toContain(NEWER)
  })

  it('shows every state with its own words', async () => {
    list(
      {
        gemma4_12b_qat: { state: 'downloaded', bytesOnDisk: 7 * GB, filesOnDisk: 2, missingBytes: 0 },
        gemma4_e2b_qat: { state: 'downloading', receivedBytes: 2 * GB },
        gemma4_e4b_qat: { state: 'waiting' },
        qwen38_27b: { fits: false, missingBytes: 17 * GB },
        ministral3_8b: { needsBuild: 'b13677' },
        gpt_oss_20b: { state: 'partial', filesOnDisk: 1, bytesOnDisk: GB },
        gemma4_e4b: { state: 'downloaded', inUse: true, bytesOnDisk: 6 * GB, filesOnDisk: 2 },
        ministral3_14b: { failure: 'ministral.gguf is not the file the model list names (its sha256 differs), so it was removed.' }
      },
      { freeBytes: 10 * GB, llamaBuild: 'b12921' }
    )
    bridge.localEnhancerInstallState = { ...bridge.localEnhancerInstallState, llamaCppInstalled: true, downloadedModelIds: ['gemma4_12b_qat', 'gemma4_e4b'] }
    renderList()
    // Each row says it at a glance, what is here and what is not finished before the rest.
    await textModelRow(NEWER)
    expect(textModelIds('here')).toEqual(['gemma4_e4b', 'gemma4_12b_qat'].sort((a, b) => order(a) - order(b)))
    expect(textModelIds('unfinished')).toEqual(expect.arrayContaining(['gemma4_e2b_qat', 'gemma4_e4b_qat', 'gpt_oss_20b', 'ministral3_14b']))
    await waitFor(async () => expect(await rowMark('gemma4_12b_qat')).toContain('Ready'))
    expect(await rowMark('gemma4_e2b_qat')).toContain('49%')
    expect(await rowMark('gemma4_e4b_qat')).toContain('Waiting')
    expect(await rowMark('gpt_oss_20b')).toContain('A file is missing')
    expect(await rowMark('ministral3_14b')).toContain('Download failed')
    expect(await rowMark('gemma4_31b_qat')).toBe('Not downloaded')
    // The page of each says all of it.
    const user = userEvent.setup()
    await showTextModel('gemma4_12b_qat', user)
    expect(state('gemma4_12b_qat')).toBe('Downloaded')
    await showTextModel('gemma4_e2b_qat', user)
    expect(state('gemma4_e2b_qat')).toBe('Downloading')
    expect(screen.getByTestId('local-enhancer-model-progress-gemma4_e2b_qat')).toHaveAttribute('aria-valuenow', '50')
    expect(screen.getByTestId('local-enhancer-model-line-gemma4_e2b_qat')).toHaveTextContent('2 GB of 4 GB')
    expect(screen.getByTestId('local-enhancer-model-cancel-gemma4_e2b_qat')).toBeEnabled()
    await showTextModel('gemma4_e4b_qat', user)
    expect(state('gemma4_e4b_qat')).toBe('Waiting')
    expect(screen.getByTestId('local-enhancer-model-cancel-gemma4_e4b_qat')).toBeEnabled()
    await showTextModel('qwen38_27b', user)
    expect(state('qwen38_27b')).toBe('No room')
    expect(screen.getByTestId('local-enhancer-model-line-qwen38_27b')).toHaveTextContent('the drive has 10 GB free')
    expect(screen.queryByTestId('local-enhancer-model-download-qwen38_27b')).toBeNull()
    await showTextModel('ministral3_8b', user)
    expect(state('ministral3_8b')).toBe('Needs a newer engine')
    expect(screen.getByTestId('local-enhancer-model-line-ministral3_8b')).toHaveTextContent('Needs llama.cpp b13677 or newer; this computer has b12921.')
    await showTextModel('gpt_oss_20b', user)
    expect(state('gpt_oss_20b')).toBe('A file is missing')
    expect(screen.getByTestId('local-enhancer-model-download-gpt_oss_20b')).toHaveTextContent('Resume')
    await showTextModel('gemma4_e4b', user)
    expect(state('gemma4_e4b')).toBe('In use')
    expect(screen.getByTestId('local-enhancer-model-delete-gemma4_e4b')).toBeDisabled()
    await showTextModel('ministral3_14b', user)
    expect(state('ministral3_14b')).toBe('Download failed')
    expect(screen.getByTestId('local-enhancer-model-line-ministral3_14b')).toHaveTextContent('its sha256 differs')
    expect(screen.getByTestId('local-enhancer-model-download-ministral3_14b')).toHaveTextContent('Try again')
    await showTextModel('gemma4_31b_qat', user)
    expect(state('gemma4_31b_qat')).toBe('Not downloaded')
    expect(screen.getByTestId('local-enhancer-models-space')).toHaveTextContent('10 GB free')
    expect(screen.getByTestId('local-enhancer-models-queue')).toBeInTheDocument()
  })

  it('downloads, cancels and follows MAIN’s pushes of the queue', async () => {
    const user = userEvent.setup()
    renderList()
    await showTextModel(NEWER, user)
    await user.click(screen.getByTestId(`local-enhancer-model-download-${NEWER}`))
    await waitFor(() => expect(state(NEWER)).toBe('Waiting'))
    // It moved to another group, and its page stayed.
    expect(textModelIds('unfinished')).toEqual([NEWER])
    expect(bridge.localEnhancerModelCalls).toContain(`download:${NEWER}`)
    // MAIN starts it and reports its bytes.
    const downloading = localEnhancerModelListFor(bridge.localEnhancerCatalog, {
      [NEWER]: { state: 'downloading', receivedBytes: 3 * GB }
    })
    act(() => bridge.pushLocalEnhancerModels(downloading))
    expect(state(NEWER)).toBe('Downloading')
    await user.click(screen.getByTestId(`local-enhancer-model-cancel-${NEWER}`))
    await waitFor(() => expect(bridge.localEnhancerModelCalls).toContain(`cancel:${NEWER}`))
    // A file being checked says so.
    act(() =>
      bridge.pushLocalEnhancerModels(
        localEnhancerModelListFor(bridge.localEnhancerCatalog, { [NEWER]: { state: 'downloading', receivedBytes: 7 * GB, checking: true } })
      )
    )
    expect(state(NEWER)).toBe('Checking')
  })

  it('shows MAIN’s refusal in its own words', async () => {
    bridge.localEnhancerModelError = new Error(
      "Error invoking remote method 'localEnhancer:downloadModel': Error: There is not enough room for Gemma 4 12B (QAT)."
    )
    const user = userEvent.setup()
    renderList()
    await showTextModel(NEWER, user)
    await user.click(screen.getByTestId(`local-enhancer-model-download-${NEWER}`))
    expect(await screen.findByTestId(`local-enhancer-model-error-${NEWER}`)).toHaveTextContent(
      /^There is not enough room for Gemma 4 12B \(QAT\)\.$/
    )
  })

  // The store outlives the list, so what an action answered in one opening greeted the next one.
  describe('the messages of an earlier opening', () => {
    const REFUSAL = 'No room for this model on its drive.'
    const WAITING = 'ministral3_8b'
    const errorOf = (id: string): string => `local-enhancer-model-error-${id}`

    /** A refused download, on screen. */
    async function leaveMessages(user: ReturnType<typeof userEvent.setup>): Promise<void> {
      bridge.localEnhancerModelError = new Error(REFUSAL)
      await showTextModel(NEWER, user)
      await user.click(screen.getByTestId(`local-enhancer-model-download-${NEWER}`))
      expect(await screen.findByTestId(errorOf(NEWER))).toHaveTextContent(REFUSAL)
      bridge.localEnhancerModelError = null
    }

    it('are gone when the list opens again, while the view and a download on its way stay', async () => {
      const user = userEvent.setup()
      list({ [OLDER]: { state: 'downloading', receivedBytes: 2 * GB, bytesOnDisk: 2 * GB } })
      const { unmount } = render(<LocalEnhancerModelsDialog open onClose={() => undefined} />)
      await leaveMessages(user)
      // An action MAIN has not answered yet when the list closes.
      vi.mocked(window.api.localEnhancer.downloadModel).mockReturnValueOnce(new Promise(() => undefined))
      await showTextModel(WAITING, user)
      await user.click(screen.getByTestId(`local-enhancer-model-download-${WAITING}`))
      unmount()

      renderList()
      // At once, before MAIN answers anything: the rows of the view held, the download's progress, no old message.
      expect(screen.queryByTestId('local-enhancer-models-loading')).toBeNull()
      expect(screen.getByTestId(`local-enhancer-model-progress-${OLDER}`)).toBeInTheDocument()
      await showTextModel(WAITING, user)
      // Still under way: a second press asks MAIN for nothing.
      const asked = vi.mocked(window.api.localEnhancer.downloadModel).mock.calls.length
      expect(screen.getByTestId(`local-enhancer-model-download-${WAITING}`)).toHaveAttribute('aria-busy', 'true')
      await user.click(screen.getByTestId(`local-enhancer-model-download-${WAITING}`))
      expect(window.api.localEnhancer.downloadModel).toHaveBeenCalledTimes(asked)
      await showTextModel(NEWER, user)
      expect(row(NEWER)).toBeInTheDocument()
      expect(screen.queryByTestId(errorOf(NEWER))).toBeNull()
    })

    it('are gone under StrictMode too, which mounts twice, and a message of this opening stays', async () => {
      const user = userEvent.setup()
      const strict = (
        <StrictMode>
          <LocalEnhancerModelsDialog open onClose={() => undefined} />
        </StrictMode>
      )
      const { unmount } = render(strict)
      await leaveMessages(user)
      unmount()
      render(strict)
      await showTextModel(NEWER, user)
      expect(screen.queryByTestId(errorOf(NEWER))).toBeNull()
      await leaveMessages(user)
      expect(screen.getByTestId(errorOf(NEWER))).toHaveTextContent(REFUSAL)
    })

    it('stay while the list that shows them is open, when a second list opens and closes beside it', async () => {
      const user = userEvent.setup()
      const lists = (second: boolean): React.JSX.Element => (
        <div>
          <LocalEnhancerModelList />
          {second ? <LocalEnhancerModelList /> : null}
        </div>
      )
      const { rerender, unmount } = render(lists(false))
      await leaveMessages(user)
      rerender(lists(true))
      // The second opens on the model chosen, as every opening does.
      const [, second] = screen.getAllByTestId(`local-enhancer-models-option-${NEWER}`)
      if (second === undefined) throw new Error('the second list is not there')
      await user.click(second)
      expect(screen.getAllByTestId(errorOf(NEWER))).toHaveLength(2)
      rerender(lists(false))
      expect(screen.getByTestId(errorOf(NEWER))).toHaveTextContent(REFUSAL)
      unmount()
      render(lists(false))
      await showTextModel(NEWER, user)
      expect(screen.queryByTestId(errorOf(NEWER))).toBeNull()
    })
  })

  it('deletes only after a confirmation that names what goes and its size, and Keep keeps it', async () => {
    list({ [NEWER]: { state: 'downloaded', bytesOnDisk: 7 * GB, filesOnDisk: 2, missingBytes: 0 } })
    const user = userEvent.setup()
    renderList()
    await showTextModel(NEWER, user)
    await user.click(screen.getByTestId(`local-enhancer-model-delete-${NEWER}`))
    const confirm = screen.getByTestId(`local-enhancer-model-confirm-${NEWER}`)
    expect(confirm).toHaveTextContent('Delete Gemma 4 12B (QAT)? Its 2 files (7 GB) are removed from this computer.')
    // Focus moves to Keep, the safe choice.
    expect(screen.getByTestId(`local-enhancer-model-delete-keep-${NEWER}`)).toHaveFocus()
    await user.click(screen.getByTestId(`local-enhancer-model-delete-keep-${NEWER}`))
    expect(bridge.localEnhancerModelCalls).not.toContain(`delete:${NEWER}`)
    expect(screen.getByTestId(`local-enhancer-model-delete-${NEWER}`)).toHaveFocus()
    await user.click(screen.getByTestId(`local-enhancer-model-delete-${NEWER}`))
    await user.click(screen.getByTestId(`local-enhancer-model-delete-confirm-${NEWER}`))
    await waitFor(() => expect(bridge.localEnhancerModelCalls).toContain(`delete:${NEWER}`))
    await waitFor(() => expect(state(NEWER)).toBe('Not downloaded'))
    expect(textModelIds('here')).toEqual([])
  })

  it('uses a downloaded model through the settings patch, and marks the chosen one', async () => {
    list({ [NEWER]: { state: 'downloaded', bytesOnDisk: 7 * GB, filesOnDisk: 2, missingBytes: 0 } })
    const user = userEvent.setup()
    renderList()
    expect(await screen.findByTestId(`local-enhancer-model-chosen-${OLDER}`)).toHaveTextContent('Chosen')
    expect(within(await textModelRow(OLDER)).getByText('Chosen')).toBeInTheDocument()
    await showTextModel(NEWER, user)
    await user.click(screen.getByTestId(`local-enhancer-model-use-${NEWER}`))
    await waitFor(() => expect(bridge.config.providers['local_enhancer']?.selected_models).toEqual([NEWER]))
    await waitFor(() => expect(screen.getByTestId(`local-enhancer-model-chosen-${NEWER}`)).toBeInTheDocument())
    expect(within(await textModelRow(NEWER)).getByText('Chosen')).toBeInTheDocument()
    expect(within(await textModelRow(OLDER)).queryByText('Chosen')).toBeNull()
    // A model not downloaded offers no Use, only its download.
    await showTextModel('gemma4_31b_qat', user)
    expect(screen.getByTestId('local-enhancer-model-download-gemma4_31b_qat')).toBeInTheDocument()
    expect(screen.queryByTestId('local-enhancer-model-use-gemma4_31b_qat')).toBeNull()
  })

  it('has a loading state, and an error state with Try again', async () => {
    let fail = true
    const original = window.api.localEnhancer.modelList
    vi.spyOn(window.api.localEnhancer, 'modelList').mockImplementation(async () => {
      if (fail) throw new Error('MAIN did not answer.')
      return original()
    })
    renderList()
    expect(screen.getByTestId('local-enhancer-models-loading')).toHaveTextContent('Reading the models on this computer')
    expect(await screen.findByTestId('local-enhancer-models-error')).toHaveTextContent('MAIN did not answer.')
    fail = false
    await userEvent.setup().click(within(screen.getByTestId('local-enhancer-models-error')).getByRole('button', { name: /Try again/ }))
    expect(await textModelRow(NEWER)).toBeInTheDocument()
  })

  it('says when llama.cpp is not installed yet, and is reached from the settings dialog beside the model choice', async () => {
    const user = userEvent.setup()
    render(<LocalEnhancerConfigDialog open onClose={() => undefined} />)
    await user.click(await screen.findByTestId('le-open-models'))
    expect(await screen.findByTestId('local-enhancer-models')).toBeInTheDocument()
    expect(await screen.findByTestId('local-enhancer-models-not-installed')).toHaveTextContent('llama.cpp')
    // Use this model from the list chooses it in the dialog's own form too.
    act(() =>
      bridge.pushLocalEnhancerModels(
        localEnhancerModelListFor(bridge.localEnhancerCatalog, { [NEWER]: { state: 'downloaded', bytesOnDisk: GB, filesOnDisk: 2, missingBytes: 0 } })
      )
    )
    await showTextModel(NEWER, user)
    await user.click(await screen.findByTestId(`local-enhancer-model-use-${NEWER}`))
    await waitFor(() => expect(screen.getByTestId(`local-enhancer-model-chosen-${NEWER}`)).toBeInTheDocument())
  })

  it('is operated by the keyboard alone', async () => {
    list({ [NEWER]: { state: 'downloaded', bytesOnDisk: GB, filesOnDisk: 2, missingBytes: 0 } })
    const user = userEvent.setup()
    renderList()
    // The search box has the focus; the arrows move in the list, and Enter uses the model marked.
    const search = await screen.findByTestId('local-enhancer-models-search')
    await waitFor(() => expect(search).toHaveFocus())
    await textModelRow(NEWER)
    await user.keyboard('{Control>}{Home}{/Control}{Home}')
    await user.keyboard('gemma 4 12b')
    expect(await textModelRow(NEWER)).toHaveAttribute('aria-selected', 'true')
    expect(search).toHaveAttribute('aria-activedescendant', (await textModelRow(NEWER)).id)
    await user.keyboard('{Enter}')
    await waitFor(() => expect(bridge.config.providers['local_enhancer']?.selected_models).toEqual([NEWER]))
    const remove = screen.getByTestId(`local-enhancer-model-delete-${NEWER}`)
    remove.focus()
    await user.keyboard('{Enter}')
    expect(screen.getByTestId(`local-enhancer-model-delete-keep-${NEWER}`)).toHaveFocus()
    await user.keyboard('{Shift>}{Tab}{/Shift}{Enter}')
    await waitFor(() => expect(bridge.localEnhancerModelCalls).toContain(`delete:${NEWER}`))
  })

  describe('the search and the filters', () => {
    it('finds by name and by what a model can do, and Escape empties the box before it closes the window', async () => {
      const onClose = vi.fn()
      const user = userEvent.setup()
      render(<LocalEnhancerModelsDialog open onClose={onClose} />)
      const search = await screen.findByTestId('local-enhancer-models-search')
      await textModelRow(NEWER)
      const all = textModelIds().length
      expect(screen.getByTestId('local-enhancer-models-count')).toHaveTextContent(`${all} models`)
      await user.type(search, 'gemma4')
      expect(textModelIds()).toContain(NEWER)
      expect(textModelIds()).not.toContain('ministral3_8b')
      expect(screen.getByTestId('local-enhancer-models-count')).toHaveTextContent(`${textModelIds().length} of ${all} models`)
      await user.keyboard('{Escape}')
      expect(search).toHaveValue('')
      expect(onClose).not.toHaveBeenCalled()
      expect(textModelIds()).toHaveLength(all)
      await user.keyboard('{Escape}')
      expect(onClose).toHaveBeenCalledTimes(1)
    })

    it('sends nothing typed in it anywhere, and passes the words to the search of Hugging Face unsent', async () => {
      const user = userEvent.setup()
      renderList()
      await user.type(await screen.findByTestId('local-enhancer-models-search'), 'no such model')
      const nothing = await screen.findByTestId('local-enhancer-models-nothing')
      expect(nothing).toHaveTextContent('No model matches “no such model”')
      expect(screen.getByTestId('local-enhancer-models-page')).toHaveTextContent('Choose a model from the list')
      await user.click(screen.getByTestId('local-enhancer-models-nothing-hub'))
      expect(screen.getByTestId('local-enhancer-models-view-search')).toHaveAttribute('aria-selected', 'true')
      expect(await screen.findByDisplayValue('no such model')).toBeInTheDocument()
      expect(bridge.localEnhancerHubCalls).toEqual([])
      // Back in the list, the search is still there; one press shows every model.
      await showTextModelsTab('models', user)
      await user.click(screen.getByTestId('local-enhancer-models-nothing-clear'))
      expect(textModelIds()).toHaveLength(bridge.localEnhancerCatalog.length)
    })

    it('filters by where a model is, what it can do and the graphics card, once its memory is known', async () => {
      list({ [NEWER]: { state: 'downloaded', bytesOnDisk: 7 * GB, filesOnDisk: 2, missingBytes: 0 } })
      const user = userEvent.setup()
      renderList()
      await textModelRow(NEWER)
      expect(screen.queryByTestId('local-enhancer-models-facet-fit')).toBeNull()
      expect(screen.queryByTestId('local-enhancer-models-fit')).toBeNull()
      act(() =>
        bridge.pushLocalEnhancerModels({ ...bridge.localEnhancerModelList, card: { processor: false, bytes: 12 * GB } })
      )
      const fits = screen.getByTestId('local-enhancer-models-facet-fit')
      expect(fits).toHaveTextContent('Estimates, for your card’s 12 GB.')
      expect(await showTextModel(NEWER, user)).toHaveTextContent('An estimate')

      await user.click(within(screen.getByTestId('local-enhancer-models-facet-place')).getByRole('checkbox', { name: /^Here/ }))
      expect(textModelIds()).toEqual([NEWER])
      await user.click(screen.getByTestId('local-enhancer-models-filters-clear'))
      expect(textModelIds()).toHaveLength(bridge.localEnhancerCatalog.length)
    })
  })

  it('walks the list with the arrows from the search box, and uses a model with a double click', async () => {
    list({ [NEWER]: { state: 'downloaded', bytesOnDisk: GB, filesOnDisk: 2, missingBytes: 0 } })
    const user = userEvent.setup()
    renderList()
    const search = await screen.findByTestId('local-enhancer-models-search')
    await textModelRow(NEWER)
    await user.type(search, 'gemma')
    const ids = textModelIds()
    const marked = (): number =>
      ids.findIndex((id) => screen.getByTestId(`local-enhancer-models-option-${id}`).getAttribute('aria-selected') === 'true')
    expect(ids.length).toBeGreaterThan(3)
    expect(marked()).toBe(0)
    await user.keyboard('{ArrowDown}{ArrowDown}')
    expect(marked()).toBe(2)
    expect(within(screen.getByTestId('local-enhancer-models-page')).getByTestId(`local-enhancer-model-${ids[2] ?? ''}`)).toBeInTheDocument()
    await user.keyboard('{ArrowUp}')
    expect(marked()).toBe(1)
    await user.keyboard('{PageDown}')
    expect(marked()).toBe(ids.length - 1)
    expect(search).toHaveFocus()
    await user.dblClick(await textModelRow(NEWER))
    await waitFor(() => expect(bridge.config.providers['local_enhancer']?.selected_models).toEqual([NEWER]))
  })

  it('orders the list as asked, and keeps the page that is open', async () => {
    const user = userEvent.setup()
    renderList()
    await showTextModel(NEWER, user)
    await chooseOption(screen.getByTestId('local-enhancer-models-sort'), 'Smallest first', user)
    const size = (id: string): number => bridge.localEnhancerCatalog.find((model) => model.id === id)?.totalBytes ?? 0
    const sizes = textModelIds('all').map(size)
    expect(sizes).toHaveLength(bridge.localEnhancerCatalog.length)
    expect(sizes).toEqual([...sizes].sort((a, b) => a - b))
    expect(await textModelRow(NEWER)).toHaveAttribute('aria-selected', 'true')
  })

  describe('a download that ends while the window is open', () => {
    const OTHER = 'gemma4_e2b_qat'
    const push = (entries: Parameters<typeof localEnhancerModelListFor>[1], overrides: Parameters<typeof localEnhancerModelListFor>[2] = {}): void =>
      act(() => bridge.pushLocalEnhancerModels(localEnhancerModelListFor(bridge.localEnhancerCatalog, entries, overrides)))
    const page = (): string | undefined => screen.getByTestId('local-enhancer-models-page').querySelector<HTMLElement>('.lem-row')?.dataset['testid']

    it('changes neither the page of a model found by a search nor what Enter would use', async () => {
      const ready = { state: 'downloaded' as const, bytesOnDisk: GB, filesOnDisk: 2, missingBytes: 0 }
      list({ [OTHER]: { state: 'downloading' }, ministral3_8b: ready })
      const user = userEvent.setup()
      renderList()
      await textModelRow(OTHER)
      await user.type(screen.getByTestId('local-enhancer-models-search'), 'images')
      expect(page()).toBe('local-enhancer-model-ministral3_8b')
      // It is listed before the other now.
      push({ [OTHER]: ready, ministral3_8b: ready })
      expect(textModelIds('here')).toEqual([OTHER, 'ministral3_8b'].sort((a, b) => order(a) - order(b)))
      expect(page()).toBe('local-enhancer-model-ministral3_8b')
      await user.keyboard('{Enter}')
      await waitFor(() => expect(bridge.config.providers['local_enhancer']?.selected_models).toEqual(['ministral3_8b']))
    })

    it('leaves the reason of a failure on the page while the next one starts', async () => {
      list({ [OTHER]: { state: 'downloading' }, [NEWER]: { state: 'waiting' } }, { waiting: [NEWER] })
      const user = userEvent.setup()
      renderList()
      await textModelRow(OTHER)
      await user.type(screen.getByTestId('local-enhancer-models-search'), 'qat')
      expect(page()).toBe(`local-enhancer-model-${OTHER}`)
      push({ [OTHER]: { failure: 'The connection dropped.' }, [NEWER]: { state: 'downloading' } })
      expect(page()).toBe(`local-enhancer-model-${OTHER}`)
      expect(screen.getByTestId('local-enhancer-models-page')).toHaveTextContent('The connection dropped.')
    })

    it.each(['another page', 'its own page', 'On this computer'] as const)('is said once to a screen reader, whatever is on screen (%s)', async (shown) => {
      list({ [NEWER]: { state: 'downloading' } })
      renderList()
      await textModelRow(NEWER)
      if (shown === 'its own page') await showTextModel(NEWER)
      if (shown === 'On this computer') await showTextModelsTab('computer')
      const said = screen.getByTestId('local-enhancer-models-news')
      expect(said).toHaveAttribute('aria-live', 'polite')
      expect(said).toBeEmptyDOMElement()
      push({ [NEWER]: { state: 'downloaded', bytesOnDisk: GB, filesOnDisk: 2, missingBytes: 0 } })
      expect(said).toHaveTextContent('Gemma 4 12B (QAT) is downloaded.')
      // The same element, or it would not be read out; and no card says it again.
      expect(screen.getByTestId('local-enhancer-models-news')).toBe(said)
      const live = [...document.querySelectorAll('[aria-live]')].filter((element) => /(?:^|is )downloaded/iu.test(element.textContent ?? ''))
      expect(live).toEqual([said])
    })

    it('says of a file from Hugging Face that it arrived as named only once it did', async () => {
      const failed = localEnhancerHubDownloadFor({ state: 'missing', bytesOnDisk: 0, failure: 'It is not the file Hugging Face named.' })
      list({}, { hub: [failed] })
      renderList()
      const opened = await showTextModel(failed.id)
      expect(opened).toHaveTextContent('It is not the file Hugging Face named.')
      expect(opened).not.toHaveTextContent('The file arrived')
      push({}, { hub: [localEnhancerHubDownloadFor()] })
      expect(opened).toHaveTextContent('The file arrived as Hugging Face named it')
    })
  })

  it('says how much of a stopped download is here when some of its files are whole', async () => {
    list({ [OLDER]: { state: 'partial', filesOnDisk: 6, files: 8, bytesOnDisk: 3 * GB } })
    renderList()
    await showTextModel(OLDER)
    expect(screen.getByTestId(`local-enhancer-model-line-${OLDER}`)).toHaveTextContent('6 of 8 files are here, 3 GB of 5.9 GB. Resume fetches the rest.')
  })

  it('calls a stopped download by the same words in its row, on its page and in the filters', async () => {
    list({ [NEWER]: { bytesOnDisk: 3 * GB } })
    const user = userEvent.setup()
    renderList()
    await showTextModel(NEWER, user)
    expect(await rowMark(NEWER)).toContain('Stopped at')
    expect(state(NEWER)).toBe('Download not finished')
    expect(screen.getByTestId(`local-enhancer-model-line-${NEWER}`)).toHaveTextContent('3 GB of 6.7 GB is here. Resume fetches the rest.')
    expect(screen.getByTestId(`local-enhancer-model-download-${NEWER}`)).toHaveTextContent('Resume')
    await user.click(within(screen.getByTestId('local-enhancer-models-facet-place')).getByRole('checkbox', { name: /^Download not finished/ }))
    expect(textModelIds()).toEqual([NEWER])
  })

  it('opens the filters over the list in a narrow window; Escape closes them first, then the window', async () => {
    class NarrowWindow {
      constructor(private readonly callback: ResizeObserverCallback) {}
      observe(target: Element): void {
        if (!target.classList.contains('slib-window')) return
        this.callback([{ contentRect: { width: 900 } } as ResizeObserverEntry], this as unknown as ResizeObserver)
      }
      unobserve(): void {}
      disconnect(): void {}
    }
    vi.stubGlobal('ResizeObserver', NarrowWindow)
    const onClose = vi.fn()
    const user = userEvent.setup()
    render(<LocalEnhancerModelsDialog open onClose={onClose} />)
    await textModelRow(NEWER)
    expect(screen.queryByTestId('local-enhancer-models-filters')).toBeNull()
    const button = screen.getByTestId('local-enhancer-models-filters-button')
    await user.click(button)
    const drawer = screen.getByTestId('local-enhancer-models-filters-drawer')
    expect(button).toHaveAttribute('aria-expanded', 'true')
    expect(drawer.contains(document.activeElement)).toBe(true)
    await user.click(within(drawer).getByRole('checkbox', { name: /^Thinking/ }))
    expect(button).toHaveAccessibleName('Filters, 1 in use')
    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByTestId('local-enhancer-models-filters-drawer')).toBeNull())
    expect(onClose).not.toHaveBeenCalled()
    expect(button).toHaveFocus()
    await user.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('keeps the focus on a Download that MAIN refuses, and says why', async () => {
    let refuse: ((cause: Error) => void) | null = null
    vi.mocked(window.api.localEnhancer.downloadModel).mockImplementation(() => new Promise((_resolve, reject) => (refuse = reject)))
    const user = userEvent.setup()
    renderList()
    await showTextModel(NEWER, user)
    const download = screen.getByTestId(`local-enhancer-model-download-${NEWER}`)
    await user.click(download)
    // Disabled, a browser would take the focus from it.
    expect(download).toBeEnabled()
    expect(download).toHaveAttribute('aria-busy', 'true')
    await user.click(download)
    expect(window.api.localEnhancer.downloadModel).toHaveBeenCalledTimes(1)
    await act(async () => refuse?.(new Error('There is not enough room.')))
    expect(screen.getByTestId(`local-enhancer-model-error-${NEWER}`)).toHaveTextContent('There is not enough room.')
    expect(download).toHaveFocus()
    expect(download).toHaveAttribute('aria-busy', 'false')
  })

  it('puts Enter on a download, and starts it only with the next press', async () => {
    const user = userEvent.setup()
    renderList()
    const search = await screen.findByTestId('local-enhancer-models-search')
    await textModelRow(NEWER)
    await user.type(search, 'gemma 4 12b{Enter}')
    const download = screen.getByTestId(`local-enhancer-model-download-${NEWER}`)
    expect(download).toHaveFocus()
    expect(bridge.localEnhancerModelCalls).not.toContain(`download:${NEWER}`)
    // Still held down, its repeats go to Download: they do not press it.
    expect(fireEvent.keyDown(download, { key: 'Enter', repeat: true })).toBe(false)
    expect(fireEvent.keyDown(screen.getByTestId('local-enhancer-models-sort'), { key: 'a', repeat: true })).toBe(true)
    await user.keyboard('{Enter}')
    await waitFor(() => expect(bridge.localEnhancerModelCalls).toContain(`download:${NEWER}`))
    // Its button is gone with the press; the focus is still in the window.
    await waitFor(() => expect(screen.getByTestId('local-enhancer-models').contains(document.activeElement)).toBe(true))
    expect(document.activeElement).not.toBe(document.body)
  })

  describe('On this computer', () => {

    it('unloads the model in use, which a Delete needs, and names the engine', async () => {
      const user = userEvent.setup()
      act(() => useLocalEnhancerStore.setState((s) => ({ status: { ...s.status, state: 'running', loadedModelId: NEWER } })))
      renderList()
      await textModelRow(NEWER)
      await showTextModelsTab('computer', user)
      expect(screen.getByTestId('local-enhancer-models-engine')).toHaveTextContent('llama.cpp')
      const unload = vi.spyOn(window.api.localEnhancer, 'unload')
      await user.click(screen.getByTestId('local-enhancer-models-unload'))
      expect(unload).toHaveBeenCalledTimes(1)
      // Nothing is loaded now, and there is nothing to press: the keyboard goes to the tab.
      act(() => useLocalEnhancerStore.setState((s) => ({ status: { ...s.status, state: 'idle', loadedModelId: null } })))
      expect(screen.queryByTestId('local-enhancer-models-unload')).toBeNull()
      expect(screen.getByTestId('local-enhancer-models-view-computer')).toHaveFocus()
    })

    it('offers Unload while a model is in memory, whatever became of an install since', async () => {
      act(() => useLocalEnhancerStore.setState((s) => ({ status: { ...s.status, state: 'error', loadedModelId: NEWER } })))
      renderList()
      await textModelRow(NEWER)
      await showTextModelsTab('computer')
      expect(screen.getByTestId('local-enhancer-models-unload')).toBeEnabled()
      act(() => useLocalEnhancerStore.setState((s) => ({ status: { ...s.status, state: 'preparing' } })))
      expect(screen.queryByTestId('local-enhancer-models-unload')).toBeNull()
    })

    it('leaves the focus alone while the control that had it is still there', async () => {
      renderList()
      await textModelRow(NEWER)
      await showTextModelsTab('computer')
      const refresh = await screen.findByTestId('local-enhancer-own-refresh')
      refresh.focus()
      refresh.blur()
      act(() => bridge.pushLocalEnhancerModels({ ...bridge.localEnhancerModelList }))
      expect(refresh).toBeInTheDocument()
      expect(document.body).toHaveFocus()
    })
  })
})
