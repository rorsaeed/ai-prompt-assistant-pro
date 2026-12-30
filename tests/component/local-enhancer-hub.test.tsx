import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { DESIGN_STYLES, LOCAL_ENHANCER_PROVIDER_ID, type DesignStyle } from '@shared/config'
import type { LocalEnhancerHubDownload, LocalEnhancerHubListing, LocalEnhancerHubPage, LocalEnhancerHubRepository, LocalEnhancerOwnFileState } from '@shared/ipc'
import { localEnhancerOwnFileModel } from '@shared/local-enhancer-models'
import { LocalEnhancerModelsDialog } from '@/components/local-enhancer/LocalEnhancerModelsDialog'
import { hubDownloadStatus, hubFitWords, hubLeftOutLine, hubListingFacts, hubResultsLine } from '@/components/local-enhancer/local-enhancer-hub-list'
import { localEnhancerModelOptions } from '@/components/local-enhancer/local-enhancer-model-list'
import { modelContextNote } from '@/components/sidebar/QuickSettings'
import { useConfigStore } from '@/stores/config'
import { ipcMessage } from '@/stores/ipc-message'
import { useLocalEnhancerStore } from '@/stores/local-enhancer'
import { useLocalEnhancerHubStore } from '@/stores/local-enhancer-hub'
import { useLocalEnhancerModelsStore } from '@/stores/local-enhancer-models'
import { useShellStore } from '@/stores/shell'
import { HUB_CARD_FITS } from '@shared/hugging-face-models'
import { installMockBridge, localEnhancerHubDownloadFor, localEnhancerModelListFor, localEnhancerOwnFilesFor, type MockBridgeState } from './mock-bridge'
import { chooseOption } from './select-helpers'
import { showTextModel, showTextModelsTab, textModelIds } from './text-model-window-helpers'

/**
 * the model list's *Search Hugging Face*: nothing sent before the user searches; the results, their pages and
 * every state of a search (searching, nothing found, offline, too many requests); a repository's versions with their
 * sizes and the guess at the card; a choice checked, refused, changed or queued; and what was chosen, among the models
 * and on *On this computer*, with Resume, Cancel, Delete and *Use this model*. One view in every design.
 */

let bridge: MockBridgeState
const GB = 1024 ** 3
const ID = 'own:1f1f1f1f1f1f1f1f'
const CHOICE = 'aaaaaaaaaaaaaaaa'

const listing = (repository: string, more: Partial<LocalEnhancerHubListing> = {}): LocalEnhancerHubListing => ({
  repository,
  downloads: 8_276_511,
  likes: 10,
  updatedAt: '2026-11-13T10:49:42.000Z',
  licence: 'apache-2.0',
  ...more
})
const page = (results: LocalEnhancerHubListing[], more: Partial<LocalEnhancerHubPage> = {}): LocalEnhancerHubPage => ({
  words: 'lantern',
  sort: 'downloads',
  results,
  leftOut: 0,
  more: false,
  ...more
})
const repository = (more: Partial<LocalEnhancerHubRepository> = {}): LocalEnhancerHubRepository => ({
  listing: listing('lamps/Lantern-GGUF'),
  choices: [
    { choiceId: CHOICE, name: 'lantern-9b-Q4_K_M', quantisation: 'Q4_K_M', bytes: 5 * GB, parts: 1, cardFit: 'fits', roomFits: true, inList: null, downloadId: null },
    { choiceId: 'bbbbbbbbbbbbbbbb', name: 'lantern-9b-BF16', quantisation: 'BF16', bytes: 50 * GB, parts: 2, cardFit: 'larger', roomFits: false, inList: null, downloadId: null }
  ],
  projectorBytes: 900 * 1024 ** 2,
  leftOut: 0,
  unsafe: 0,
  cardBytes: 24 * GB,
  ...more
})
const file = (more: Partial<LocalEnhancerOwnFileState> = {}): LocalEnhancerOwnFileState => ({
  id: ID,
  name: 'lantern-9b-Q4_K_M',
  fileName: 'lantern-9b-Q4_K_M.gguf',
  folderId: '0d0d0d0d0d0d0d0d',
  folderKind: 'downloaded',
  bytes: 5 * GB,
  parts: 1,
  architecture: 'qwen35',
  quantisation: 'Q4_K_M',
  trainedContext: 131_072,
  contextLength: 32_768,
  projector: false,
  pairing: 'none',
  thinkingSwitch: true,
  inUse: false,
  confirmed: null,
  ...more
})
function listed(downloads: LocalEnhancerHubDownload[], files: LocalEnhancerOwnFileState[] = []): void {
  bridge.localEnhancerModelList = localEnhancerModelListFor(bridge.localEnhancerCatalog, {}, { hub: downloads, own: localEnhancerOwnFilesFor({ files }) })
}

beforeEach(() => {
  bridge = installMockBridge()
  useShellStore.setState({ modalDepth: 0 })
  useConfigStore.setState({ config: null })
  useLocalEnhancerStore.setState({ installState: null, log: [] })
  useLocalEnhancerModelsStore.setState({ view: null, loadError: null, actionErrors: {}, pending: [] })
  useLocalEnhancerHubStore.setState({
    words: '', sort: 'downloads', results: null, searching: false, loadingMore: false, searchError: null, opened: null, checking: null, choiceError: null
  })
})

async function setUp(design: DesignStyle): Promise<void> {
  document.documentElement.dataset['design'] = design
  bridge.config.design_style = design
  await useConfigStore.getState().load()
  await useLocalEnhancerStore.getState().refresh()
}
async function openSearch(user: ReturnType<typeof userEvent.setup>): Promise<void> {
  render(<LocalEnhancerModelsDialog open onClose={() => undefined} />)
  await user.click(await screen.findByTestId('local-enhancer-models-view-search'))
}
async function searched(user: ReturnType<typeof userEvent.setup>, words = 'lantern'): Promise<void> {
  await openSearch(user)
  await user.type(screen.getByTestId('local-enhancer-hub-words'), `${words}{Enter}`)
}

describe.each(DESIGN_STYLES)('the search of Hugging Face (%s)', (design) => {
  beforeEach(() => setUp(design))

  it('opens on the models, sends nothing while the user types, and says where the words go', async () => {
    const user = userEvent.setup()
    await openSearch(user)
    expect(screen.getByText(/What you type is sent to Hugging Face when you press Search/u)).toBeInTheDocument()
    expect(screen.getByText('Find another model')).toBeInTheDocument()
    expect(screen.getByTestId('local-enhancer-hub-search')).toBeDisabled()
    await user.type(screen.getByTestId('local-enhancer-hub-words'), 'qwen 8b')
    expect(bridge.localEnhancerHubCalls).toEqual([])
    // Escape empties the words and keeps the window.
    await user.keyboard('{Escape}')
    expect(screen.getByTestId('local-enhancer-hub-words')).toHaveValue('')
    expect(screen.getByTestId('local-enhancer-models')).toBeInTheDocument()
  })

  it('lists what was found, shows more, and asks again in another order', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [
      page([listing('lamps/Lantern-GGUF')], { leftOut: 2, more: true }),
      page([listing('lamps/Lantern-GGUF'), listing('others/Torch-GGUF', { licence: null, downloads: 1 })])
    ]
    await searched(user)
    const [first] = await screen.findAllByTestId('local-enhancer-hub-result')
    expect(first).toHaveTextContent('Lantern-GGUF')
    expect(first).toHaveTextContent('Published by lamps')
    expect(first).toHaveTextContent('8.3M downloads last month')
    expect(first).toHaveTextContent('Updated 13 Nov 2026')
    expect(first).toHaveTextContent('Licence: apache-2.0')
    expect(screen.getByTestId('local-enhancer-hub-count')).toHaveTextContent('1 repository so far. 2 more left out')
    await user.click(screen.getByTestId('local-enhancer-hub-more'))
    await waitFor(() => expect(screen.getAllByTestId('local-enhancer-hub-result')).toHaveLength(2))
    expect(screen.getAllByTestId('local-enhancer-hub-result')[1]).toHaveTextContent('Licence not stated')
    expect(screen.queryByTestId('local-enhancer-hub-more')).toBeNull()
    await chooseOption(screen.getByTestId('local-enhancer-hub-sort'), 'Newest', user)
    await waitFor(() => expect(bridge.localEnhancerHubCalls).toEqual(['search:downloads:lantern', 'more', 'search:updated:lantern']))
  })

  it('says it searches, that nothing was found, and why a search failed, with a way to try again', async () => {
    const user = userEvent.setup()
    let answer: (value: LocalEnhancerHubPage) => void = () => undefined
    bridge.localEnhancerHubPages = [
      new Promise((resolve) => {
        answer = resolve
      }),
      new Error("Error invoking remote method 'localEnhancer:hubSearch': Error: Hugging Face has had too many requests from this connection. Try again in 3 minutes."),
      page([listing('lamps/Lantern-GGUF')])
    ]
    await searched(user)
    expect(await screen.findByTestId('local-enhancer-hub-searching')).toHaveTextContent('Searching Hugging Face…')
    await act(async () => answer(page([])))
    expect(await screen.findByText('Nothing found for “lantern”')).toBeInTheDocument()
    await user.click(screen.getByTestId('local-enhancer-hub-search'))
    const problem = await screen.findByTestId('local-enhancer-hub-error')
    expect(problem).toHaveAttribute('role', 'alert')
    expect(problem).toHaveTextContent(/^Hugging Face has had too many requests from this connection\. Try again in 3 minutes\./u)
    await user.click(within(problem).getByRole('button', { name: 'Try again' }))
    expect(await screen.findByTestId('local-enhancer-hub-result')).toBeInTheDocument()
  })

  it('opens a repository with its versions, returns the keyboard to where it was, and opens its page by name', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [page([listing('lamps/Lantern-GGUF')])]
    bridge.localEnhancerHubRepository = repository({ leftOut: 1 })
    bridge.localEnhancerModelList = { ...bridge.localEnhancerModelList, freeBytes: 20 * GB }
    await searched(user)
    await user.click(await screen.findByRole('button', { name: 'See the versions of Lantern-GGUF by lamps' }))
    const [small, large] = await screen.findAllByTestId('local-enhancer-hub-choice')
    expect(small).toHaveTextContent('Should fit your graphics card')
    expect(small).toHaveTextContent('5 GB')
    expect(small).toHaveTextContent('to read pictures')
    expect(large).toHaveTextContent('Larger than your card')
    expect(large).toHaveTextContent('50 GB in 2 parts')
    expect(large).toHaveTextContent('The models’ drive has no room for it.')
    expect(within(large!).getByRole('button', { name: 'Download lantern-9b-BF16' })).toBeDisabled()
    expect(screen.getByText(/What fits is an estimate/u)).toHaveTextContent('24 GB')
    expect(screen.getByTestId('local-enhancer-hub-left-out')).toHaveTextContent('1 file is left out')
    await user.click(screen.getByRole('button', { name: 'Open the page of Lantern-GGUF in the browser' }))
    expect(bridge.localEnhancerHubCalls).toContain('page:lamps/Lantern-GGUF')
    await user.click(screen.getByTestId('local-enhancer-hub-back'))
    expect(await screen.findByRole('button', { name: 'See the versions of Lantern-GGUF by lamps' })).toHaveFocus()
  })

  it('leaves the focus on the tab when the tabs’ arrows come back to an open repository', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [page([listing('lamps/Lantern-GGUF')])]
    bridge.localEnhancerHubRepository = repository()
    await searched(user)
    await user.click(await screen.findByRole('button', { name: 'See the versions of Lantern-GGUF by lamps' }))
    const heading = await screen.findByRole('heading', { name: /Lantern-GGUF/u })
    expect(heading).toHaveFocus()
    screen.getByTestId('local-enhancer-models-view-search').focus()
    await user.keyboard('{ArrowLeft}')
    expect(screen.getByTestId('local-enhancer-models-view-computer')).toHaveFocus()
    await user.keyboard('{ArrowRight}')
    expect(await screen.findByRole('heading', { name: /Lantern-GGUF/u })).toBeInTheDocument()
    expect(screen.getByTestId('local-enhancer-models-view-search')).toHaveFocus()
  })

  it('checks a choice, queues it, follows it, and leads to it under Models', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [page([listing('lamps/Lantern-GGUF')])]
    bridge.localEnhancerHubRepository = repository()
    let answer: () => void = () => undefined
    const download = localEnhancerHubDownloadFor({ state: 'downloading', receivedBytes: GB, bytesOnDisk: GB, filesOnDisk: 0 })
    const after = repository()
    after.choices[0] = { ...after.choices[0]!, downloadId: ID }
    bridge.localEnhancerHubDownloadResult = new Promise((resolve) => {
      answer = () =>
        resolve({ modelId: ID, changed: false, repository: after, view: localEnhancerModelListFor(bridge.localEnhancerCatalog, {}, { hub: [download] }) })
    })
    await searched(user)
    await user.click(await screen.findByRole('button', { name: /See the versions/u }))
    await user.click(await screen.findByRole('button', { name: 'Download lantern-9b-Q4_K_M' }))
    expect(await screen.findByText('Checking that it is a model the app can chat with…')).toBeInTheDocument()
    expect(bridge.localEnhancerHubCalls).toContain(`download:lamps/Lantern-GGUF:${CHOICE}`)
    await act(async () => answer())
    const row = screen.getAllByTestId('local-enhancer-hub-choice')[0]!
    await waitFor(() => expect(row).toHaveTextContent('Downloading'))
    expect(row).toHaveTextContent('1 GB of 5 GB')
    act(() => bridge.pushLocalEnhancerModels(localEnhancerModelListFor(bridge.localEnhancerCatalog, {}, { hub: [localEnhancerHubDownloadFor()] })))
    await waitFor(() => expect(row).toHaveTextContent('Downloaded'))
    await user.click(within(row).getByRole('button', { name: 'Show lantern-9b-Q4_K_M under Models' }))
    expect(await screen.findByTestId(`local-enhancer-hub-model-${ID}`)).toBeInTheDocument()
  })

  it('says why a choice was refused, and shows what a changed repository holds now', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [page([listing('lamps/Lantern-GGUF')])]
    bridge.localEnhancerHubRepository = repository()
    bridge.localEnhancerHubDownloadResult = new Error('That file cannot be chatted with.')
    await searched(user)
    await user.click(await screen.findByRole('button', { name: /See the versions/u }))
    await user.click(await screen.findByRole('button', { name: 'Download lantern-9b-Q4_K_M' }))
    expect(await screen.findByTestId('local-enhancer-hub-choice-error')).toHaveTextContent('That file cannot be chatted with.')
    const now = repository()
    bridge.localEnhancerHubDownloadResult = {
      modelId: null,
      changed: true,
      // It was renamed too: its new name is no reason to say nothing.
      repository: { ...now, listing: listing('lamps/Lantern-2-GGUF'), choices: [{ ...now.choices[0]!, choiceId: 'cccccccccccccccc', bytes: 6 * GB }] },
      view: bridge.localEnhancerModelList
    }
    await user.click(screen.getByRole('button', { name: 'Download lantern-9b-Q4_K_M' }))
    await waitFor(() => expect(screen.getAllByTestId('local-enhancer-hub-choice')).toHaveLength(1))
    expect(screen.getByTestId('local-enhancer-hub-choice')).toHaveTextContent('6 GB')
    expect(screen.getByTestId('local-enhancer-hub-choice-error')).toHaveTextContent('changed since they were shown')
  })

  it('stops what it reads when it is left, and only then', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [new Promise(() => undefined)]
    await searched(user)
    await screen.findByTestId('local-enhancer-hub-searching')
    await user.click(screen.getByTestId('local-enhancer-models-view-models'))
    await waitFor(() => expect(bridge.localEnhancerHubCalls).toEqual(['search:downloads:lantern', 'stop']))
    await user.click(screen.getByTestId('local-enhancer-models-view-search'))
    expect(screen.queryByTestId('local-enhancer-hub-searching')).toBeNull()
    await user.click(screen.getByTestId('local-enhancer-models-view-models'))
    expect(bridge.localEnhancerHubCalls).toEqual(['search:downloads:lantern', 'stop'])
  })

  it('asks in a new order for the words that were searched, never for what is only typed', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [page([listing('lamps/Lantern-GGUF')])]
    await searched(user)
    await screen.findByTestId('local-enhancer-hub-result')
    await user.type(screen.getByTestId('local-enhancer-hub-words'), ' private draft')
    await chooseOption(screen.getByTestId('local-enhancer-hub-sort'), 'Trending', user)
    await waitFor(() => expect(bridge.localEnhancerHubCalls).toEqual(['search:downloads:lantern', 'search:trending:lantern']))
  })

  it('shows a new search’s results, whatever a repository that was being read answers later', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [page([listing('lamps/Lantern-GGUF')])]
    let fail: (cause: Error) => void = () => undefined
    bridge.localEnhancerHubRepository = new Promise((_resolve, reject) => {
      fail = reject
    })
    await searched(user)
    await user.click(await screen.findByRole('button', { name: /See the versions/u }))
    await screen.findByTestId('local-enhancer-hub-reading')
    await user.click(screen.getByTestId('local-enhancer-hub-search'))
    await act(async () => fail(new Error('Stopped.')))
    expect(await screen.findByTestId('local-enhancer-hub-result')).toBeInTheDocument()
    expect(screen.queryByText('Stopped.')).toBeNull()
  })

  it('says nothing of a next page that a repository opened meanwhile replaced', async () => {
    const user = userEvent.setup()
    let fail: (cause: Error) => void = () => undefined
    bridge.localEnhancerHubPages = [
      page([listing('lamps/Lantern-GGUF')], { more: true }),
      new Promise((_resolve, reject) => {
        fail = reject
      })
    ]
    bridge.localEnhancerHubRepository = repository()
    await searched(user)
    await user.click(await screen.findByTestId('local-enhancer-hub-more'))
    await user.click(screen.getByRole('button', { name: /See the versions/u }))
    await screen.findAllByTestId('local-enhancer-hub-choice')
    await act(async () => fail(new Error('Stopped.')))
    await user.click(screen.getByTestId('local-enhancer-hub-back'))
    expect(await screen.findByTestId('local-enhancer-hub-more')).toBeEnabled()
    expect(screen.queryByText('Stopped.')).toBeNull()
  })

  it('stops the check of a choice when its repository is left', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [page([listing('lamps/Lantern-GGUF')])]
    bridge.localEnhancerHubRepository = repository()
    let fail: (cause: Error) => void = () => undefined
    bridge.localEnhancerHubDownloadResult = new Promise((_resolve, reject) => {
      fail = reject
    })
    await searched(user)
    await user.click(await screen.findByRole('button', { name: /See the versions/u }))
    await user.click(await screen.findByRole('button', { name: 'Download lantern-9b-Q4_K_M' }))
    await user.click(screen.getByTestId('local-enhancer-hub-back'))
    expect(bridge.localEnhancerHubCalls.at(-1)).toBe('stop')
    await user.click(await screen.findByRole('button', { name: /See the versions/u }))
    await act(async () => fail(new Error('Stopped.')))
    expect(await screen.findByRole('button', { name: 'Download lantern-9b-Q4_K_M' })).toBeEnabled()
    expect(screen.queryByTestId('local-enhancer-hub-choice-error')).toBeNull()
  })

  it('gives a version back its Download once room was made, and says every reason it has none', async () => {
    const user = userEvent.setup()
    bridge.localEnhancerHubPages = [page([listing('lamps/Lantern-GGUF')])]
    const view = repository()
    bridge.localEnhancerHubRepository = { ...view, choices: [{ ...view.choices[0]!, inList: 'Lantern 9B' }] }
    bridge.localEnhancerModelList = { ...bridge.localEnhancerModelList, freeBytes: GB }
    await searched(user)
    await user.click(await screen.findByRole('button', { name: /See the versions/u }))
    const row = await screen.findByTestId('local-enhancer-hub-choice')
    expect(row).toHaveTextContent('The models’ drive has no room for it. The app’s own list has this very file: Lantern 9B.')
    expect(within(row).getByRole('button', { name: /^Download/u })).toBeDisabled()
    act(() => bridge.pushLocalEnhancerModels({ ...bridge.localEnhancerModelList, freeBytes: 100 * GB }))
    await waitFor(() => expect(within(row).getByRole('button', { name: /^Download/u })).toBeEnabled())
  })

  it('lists what was chosen apart from the user’s own files, and uses, resumes and deletes it', async () => {
    const user = userEvent.setup()
    listed([localEnhancerHubDownloadFor()], [file(), file({ id: 'own:2222222222222222', name: 'Mine', folderKind: 'added' })])
    render(<LocalEnhancerModelsDialog open onClose={() => undefined} />)
    // Among the models it is one row, though its file is in MAIN's list of files too.
    await showTextModel(ID, user)
    expect(textModelIds('here')).toEqual([ID, 'own:2222222222222222'])
    await showTextModelsTab('computer', user)
    const row = await screen.findByTestId(`local-enhancer-hub-model-${ID}`)
    expect(within(screen.getByTestId('local-enhancer-models-computer-here')).getByRole('heading', { level: 3 })).toHaveTextContent('Models Built-in AI · Text downloaded1')
    expect(row).toHaveTextContent('File checked · model not tested')
    expect(row).toHaveTextContent('From lamps/Lantern-GGUF · licence apache-2.0')
    expect(row).toHaveTextContent('32,768-token context')
    expect(row).toHaveTextContent('Thinking allowed')
    const mine = screen.getByTestId('local-enhancer-models-group-own')
    expect(within(mine).getByTestId('local-enhancer-own-file-own:2222222222222222')).toBeInTheDocument()
    expect(within(mine).queryByTestId(`local-enhancer-own-file-${ID}`)).toBeNull()
    expect(within(mine).getByRole('heading', { level: 3 })).toHaveTextContent('Your files1')

    await user.click(within(row).getByRole('button', { name: 'Use lantern-9b-Q4_K_M' }))
    await waitFor(() => expect(within(row).getByText('Chosen')).toBeInTheDocument())
    await user.click(within(row).getByRole('button', { name: 'Delete lantern-9b-Q4_K_M' }))
    expect(within(row).getByRole('button', { name: 'Keep' })).toHaveFocus()
    expect(row).toHaveTextContent('Delete lantern-9b-Q4_K_M? Its file (5 GB) is removed from this computer.')
    await user.click(screen.getByTestId(`local-enhancer-hub-delete-confirm-${ID}`))
    await waitFor(() => expect(screen.queryByTestId(`local-enhancer-hub-model-${ID}`)).toBeNull())
    expect(screen.getByTestId('local-enhancer-models-computer-here')).toHaveTextContent('None yet.')
    expect(bridge.localEnhancerHubCalls).toEqual([`hubDelete:${ID}`])
    expect(bridge.localEnhancerModelCalls).toEqual([])
  })

  it('resumes one that stopped, cancels one that runs, and offers none that is no model', async () => {
    const user = userEvent.setup()
    const other = 'own:3333333333333333'
    const broken = 'own:4444444444444444'
    listed([
      localEnhancerHubDownloadFor({ state: 'missing', bytesOnDisk: GB, filesOnDisk: 0, missingBytes: 4 * GB, failure: 'Hugging Face did not answer.' }),
      localEnhancerHubDownloadFor({ id: other, name: 'torch', state: 'downloading', receivedBytes: GB, bytesOnDisk: GB }),
      localEnhancerHubDownloadFor({ id: broken, name: 'broken', problem: 'This file is not a language model llama.cpp can run.' })
    ])
    render(<LocalEnhancerModelsDialog open onClose={() => undefined} />)
    await showTextModelsTab('computer', user)
    const row = await screen.findByTestId(`local-enhancer-hub-model-${ID}`)
    expect(row).toHaveTextContent('Hugging Face did not answer.')
    await user.click(within(row).getByRole('button', { name: 'Try again lantern-9b-Q4_K_M' }))
    await waitFor(() => expect(screen.getByTestId(`local-enhancer-hub-model-${ID}`)).toHaveTextContent('Waiting'))
    // Its place is MAIN's queue's, wherever it stands in the list.
    act(() => bridge.pushLocalEnhancerModels({ ...bridge.localEnhancerModelList, waiting: ['gemma4_12b_qat', ID] }))
    await waitFor(() => expect(screen.getByTestId(`local-enhancer-hub-model-${ID}`)).toHaveTextContent('Waiting its turn: 2 in the queue.'))
    await user.click(screen.getByTestId(`local-enhancer-hub-cancel-${other}`))
    expect(bridge.localEnhancerHubCalls).toEqual([`hubResume:${ID}`, `hubCancel:${other}`])
    const bad = screen.getByTestId(`local-enhancer-hub-model-${broken}`)
    expect(bad).toHaveTextContent('Cannot be used')
    expect(within(bad).queryByRole('button', { name: /^Use/u })).toBeNull()
    expect(within(bad).getByRole('button', { name: 'Delete broken' })).toBeEnabled()
  })

  it('tells the pickers of a finished download', async () => {
    listed([localEnhancerHubDownloadFor({ state: 'downloading', receivedBytes: GB })])
    render(<LocalEnhancerModelsDialog open onClose={() => undefined} />)
    await showTextModel(ID)
    const reads = vi.mocked(window.api.localEnhancer.installState).mock.calls.length
    act(() => bridge.pushLocalEnhancerModels(localEnhancerModelListFor(bridge.localEnhancerCatalog, {}, { hub: [localEnhancerHubDownloadFor()] })))
    await waitFor(() => expect(vi.mocked(window.api.localEnhancer.installState).mock.calls.length).toBeGreaterThan(reads))
  })
})

describe('its words', () => {
  it('never promise that a model fits, nor say that one cannot run', () => {
    for (const fit of HUB_CARD_FITS) {
      const words = hubFitWords(fit)
      expect(`${words.label} ${words.line ?? ''}`).not.toMatch(/won.t|cannot|will not|can.t/iu)
    }
    expect(hubFitWords('fits').label).toBe('Should fit your graphics card')
  })

  it('count what was found and what was left out', () => {
    expect(hubResultsLine(1, 0, false)).toBe('1 repository.')
    expect(hubResultsLine(40, 1, true)).toBe('40 repositories so far. 1 more left out: it holds no model to chat with, or asks for a Hugging Face account.')
    expect(hubResultsLine(0, 3, false)).toMatch(/^No model to chat with was found\. 3 more left out/u)
    expect(hubLeftOutLine(repository({ unsafe: 2 }))).toMatch(/^2 models are left out: Hugging Face’s own scan/u)
    expect(hubLeftOutLine(repository())).toBeNull()
    expect(hubListingFacts(listing('a/b', { downloads: 1, updatedAt: 'nonsense', licence: null }))).toEqual(['1 download last month', 'Licence not stated'])
  })

  it('name the check of a file by who declared it', () => {
    const checking = localEnhancerHubDownloadFor({ state: 'downloading', checking: true })
    expect(hubDownloadStatus(checking, localEnhancerModelListFor([], {}, { hub: [checking] })).line).toBe('Checking the file against the one Hugging Face named…')
  })

  it('come from the app, without the bridge’s prefix', () => {
    expect(ipcMessage(new Error("Error invoking remote method 'x:y': Error: Plain words."))).toBe('Plain words.')
    expect(ipcMessage(new Error('Plain words.'))).toBe('Plain words.')
  })
})

describe('the pickers', () => {
  const there = localEnhancerOwnFileModel(file())
  const mine = localEnhancerOwnFileModel(file({ id: 'own:2222222222222222', name: 'Mine', folderKind: 'added' }))
  it('list a model from Hugging Face before the user’s files, on this computer as they are, and say where it is from', () => {
    const listed = localEnhancerModelOptions([], [], [mine, there])
    expect(listed.map((option) => [option.label, option.group])).toEqual([
      ['lantern-9b-Q4_K_M', 'On this computer'],
      ['Mine', 'On this computer']
    ])
    expect(listed.map((option) => option.hint)).toEqual(['From Hugging Face', 'Your own file, used where it is'])
    expect(modelContextNote(LOCAL_ENHANCER_PROVIDER_ID, there.id, [], [there])).toBe('From Hugging Face · 32,768-token context')
    expect(modelContextNote(LOCAL_ENHANCER_PROVIDER_ID, mine.id, [], [mine])).toBe('Your file · 32,768-token context')
  })
  it('mark no other file', () => {
    expect('fromHub' in mine).toBe(false)
  })
})
