import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { DESIGN_STYLES, LOCAL_ENHANCER_LABEL, type DesignStyle } from '@shared/config'
import type { LocalEnhancerOwnFileState, LocalEnhancerOwnFilesState } from '@shared/ipc'
import { LOCAL_ENHANCER_NOT_CHECKED_HINT } from '@shared/local-enhancer-own-files'
import { LocalEnhancerModelsDialog } from '@/components/local-enhancer/LocalEnhancerModelsDialog'
import { useConfigStore } from '@/stores/config'
import { useLocalEnhancerStore } from '@/stores/local-enhancer'
import { useLocalEnhancerModelsStore } from '@/stores/local-enhancer-models'
import { useShellStore } from '@/stores/shell'
import { installMockBridge, localEnhancerModelListFor, localEnhancerOwnFilesFor, type MockBridgeState } from './mock-bridge'
import { showTextModel, showTextModelsTab, textModelIds } from './text-model-window-helpers'

/**
 * on the window's *On this computer* since the *Your files* group: the user's own GGUF files (each with what its header says, then
 * what the running server confirmed, a *Not checked* badge with its hint, *Use this model* and no Delete), the folders
 * they are read from (the app's own with *Open*, an added one with *Remove*, one that is gone, LM Studio's switch,
 * *Add folder* and *Refresh*), and the empty, loading and error states. One group in every design: each test expects
 * the same.
 */

let bridge: MockBridgeState

const APP_FOLDER = 'aaaaaaaaaaaaaaaa'
const ADDED = 'bbbbbbbbbbbbbbbb'
const GONE = 'cccccccccccccccc'
const LMSTUDIO = 'dddddddddddddddd'
const LANTERN = 'own:1111111111111111'
const PLAIN = 'own:2222222222222222'

function file(overrides: Partial<LocalEnhancerOwnFileState>): LocalEnhancerOwnFileState {
  return {
    id: LANTERN,
    name: 'Test Lantern 4B',
    fileName: 'lantern-4b.Q4_K_M.gguf',
    folderId: ADDED,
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

function own(overrides: Partial<LocalEnhancerOwnFilesState> = {}): LocalEnhancerOwnFilesState {
  return localEnhancerOwnFilesFor({
    files: [
      file({}),
      file({
        id: PLAIN,
        name: '<b>Plain</b> Model',
        fileName: 'plain.gguf',
        folderId: LMSTUDIO,
        folderKind: 'lmstudio',
        projector: false,
        pairing: 'none',
        thinkingSwitch: false,
        trainedContext: 8192,
        contextLength: 8192
      })
    ],
    folders: [
      { id: APP_FOLDER, kind: 'app', where: 'D:/Storage/models/your_gguf_files', state: 'notMade', models: 0, skipped: 0, problems: [], moreProblems: 0, truncated: false },
      {
        id: ADDED,
        kind: 'added',
        where: 'D:/My GGUF',
        state: 'ready',
        models: 1,
        skipped: 1,
        problems: [{ fileName: 'half.gguf', line: 'ends before its header does (an unfinished download?).' }],
        moreProblems: 2,
        truncated: false
      },
      { id: GONE, kind: 'added', where: 'E:/Unplugged', state: 'gone', models: 0, skipped: 0, problems: [], moreProblems: 0, truncated: false },
      { id: LMSTUDIO, kind: 'lmstudio', where: 'D:/LM/models', state: 'ready', models: 1, skipped: 0, problems: [], moreProblems: 0, truncated: false }
    ],
    ...overrides
  })
}

async function setUp(design: DesignStyle, ownFiles: LocalEnhancerOwnFilesState = own()): Promise<void> {
  document.documentElement.dataset['design'] = design
  bridge.config.design_style = design
  bridge.localEnhancerModelList = localEnhancerModelListFor(bridge.localEnhancerCatalog, {}, { own: ownFiles })
  await useConfigStore.getState().load()
  await useLocalEnhancerStore.getState().refresh()
}

async function openList(): Promise<HTMLElement> {
  render(<LocalEnhancerModelsDialog open onClose={() => undefined} />)
  await showTextModelsTab('computer')
  return screen.findByTestId('local-enhancer-models-group-own')
}

beforeEach(() => {
  bridge = installMockBridge()
  useShellStore.setState({ modalDepth: 0 })
  useConfigStore.setState({ config: null })
  useLocalEnhancerStore.setState({ installState: null, log: [] })
  useLocalEnhancerModelsStore.setState({
    view: null,
    loadError: null,
    actionErrors: {},
    pending: [],
    ownBusy: false,
    ownError: null,
    ownLine: null
  })
})

afterEach(() => {
  useLocalEnhancerModelsStore.setState({ view: null })
})

describe.each(DESIGN_STYLES)('Your files in the model list (%s)', (design) => {
  it('comes after the app’s own models, each file with its facts, a Not checked badge and its hint, and no Delete', async () => {
    await setUp(design)
    const group = await openList()
    expect(within(group).getByRole('heading', { level: 3 })).toHaveTextContent('Your files')
    const downloaded = screen.getByTestId('local-enhancer-models-computer-here')
    expect(downloaded.compareDocumentPosition(group) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

    const lantern = screen.getByTestId(`local-enhancer-own-file-${LANTERN}`)
    expect(within(lantern).getByTestId(`local-enhancer-own-not-checked-${LANTERN}`)).toHaveTextContent('Not checked')
    expect(lantern).toHaveAccessibleDescription(LOCAL_ENHANCER_NOT_CHECKED_HINT)
    expect(lantern).toHaveTextContent('lantern-4b.Q4_K_M.gguf · In a folder you added')
    expect(within(lantern).getByRole('list', { name: 'About Test Lantern 4B' })).toHaveTextContent('Q4_K_M')
    expect(lantern).toHaveTextContent('32,768-token context')
    expect(lantern).toHaveTextContent('Images')
    expect(lantern).toHaveTextContent('Thinking allowed')
    expect(lantern).toHaveTextContent('the server confirms it once it is loaded')
    expect(within(lantern).queryByRole('button', { name: /delete/i })).toBeNull()

    // A name from a header is plain text, never markup.
    const plain = screen.getByTestId(`local-enhancer-own-file-${PLAIN}`)
    expect(plain).toHaveTextContent('<b>Plain</b> Model')
    expect(plain.querySelector('b')).toBeNull()
    expect(plain).toHaveTextContent('Text only')
    expect(plain).toHaveTextContent('In LM Studio’s models')
    // No line anywhere names where a file is.
    expect(group).not.toHaveTextContent('D:/My GGUF/lantern')
  })

  it('lists each file among the models too, with the same card on its page', async () => {
    await setUp(design)
    render(<LocalEnhancerModelsDialog open onClose={() => undefined} />)
    const page = await showTextModel(PLAIN)
    expect(textModelIds('here')).toEqual([LANTERN, PLAIN])
    const card = within(page).getByTestId(`local-enhancer-own-file-${PLAIN}`)
    expect(card).toHaveTextContent('<b>Plain</b> Model')
    expect(card.querySelector('b')).toBeNull()
    expect(within(card).getByRole('button', { name: 'Use <b>Plain</b> Model' })).toBeInTheDocument()
    // From the list, one press leads to the folders they are read from.
    await userEvent.click(screen.getByTestId('local-enhancer-models-own-folders'))
    expect(screen.getByTestId('local-enhancer-own-folders')).toBeInTheDocument()
  })

  it('says what the server confirmed once a file was loaded, and pictures off when it took no projector', async () => {
    await setUp(
      design,
      own({
        files: [
          file({ inUse: true, confirmed: { contextLength: 32_768, vision: true, audio: false, picturesOff: false } }),
          file({ id: PLAIN, name: 'Refused', confirmed: { contextLength: 4096, vision: false, audio: false, picturesOff: true } })
        ]
      })
    )
    await openList()
    const lantern = screen.getByTestId(`local-enhancer-own-file-${LANTERN}`)
    expect(lantern).toHaveTextContent('In use')
    expect(lantern).toHaveTextContent('Loaded with a 32,768-token context.')
    const refused = screen.getByTestId(`local-enhancer-own-file-${PLAIN}`)
    expect(refused).toHaveTextContent('Pictures off')
    expect(refused).toHaveTextContent('the server did not take its projector, so it runs text-only.')
    expect(refused).toHaveTextContent('4,096-token context')
    expect(within(refused).getByRole('list', { name: 'About Refused' })).not.toHaveTextContent('Images')
  })

  it('chooses a file with Use this model, storing its id', async () => {
    await setUp(design)
    await openList()
    await userEvent.click(screen.getByTestId(`local-enhancer-own-use-${LANTERN}`))
    await waitFor(() => expect(bridge.config.providers['local_enhancer']!.selected_models).toEqual([LANTERN]))
    await waitFor(() => expect(screen.getByTestId(`local-enhancer-own-chosen-${LANTERN}`)).toHaveTextContent('Chosen'))
    expect(screen.queryByTestId(`local-enhancer-own-use-${LANTERN}`)).toBeNull()
  })

  it('lists the folders with their states, and adds, removes, opens and refreshes through MAIN by id', async () => {
    await setUp(design)
    await openList()
    const folders = screen.getByTestId('local-enhancer-own-folders')
    const app = within(folders).getByTestId('local-enhancer-own-folder-app')
    expect(app).toHaveTextContent(`${LOCAL_ENHANCER_LABEL}’s folder for your files`)
    expect(app).toHaveTextContent('Empty: put GGUF files in it, then Refresh.')
    const [added, gone] = within(folders).getAllByTestId('local-enhancer-own-folder-added')
    expect(added).toHaveTextContent('D:/My GGUF')
    expect(added).toHaveTextContent('1 model · 1 other GGUF file (a projector or the like).')
    expect(added).toHaveTextContent('half.gguf ends before its header does (an unfinished download?).')
    expect(added).toHaveTextContent('And 2 more files.')
    expect(gone).toHaveTextContent('This folder is no longer there.')
    expect(within(gone!).queryByRole('button', { name: /^Open/ })).toBeNull()
    expect(within(app).queryByRole('button', { name: /^Remove/ })).toBeNull()

    await userEvent.click(within(app).getByRole('button', { name: `Open ${LOCAL_ENHANCER_LABEL}’s folder for your files` }))
    await userEvent.click(within(gone!).getByRole('button', { name: 'Remove E:/Unplugged from the list' }))
    await waitFor(() => expect(within(folders).getAllByTestId('local-enhancer-own-folder-added')).toHaveLength(1))
    await userEvent.click(screen.getByTestId('local-enhancer-own-refresh'))
    bridge.localEnhancerAddFolderResult = { added: true }
    await userEvent.click(screen.getByTestId('local-enhancer-own-add'))
    await waitFor(() => expect(screen.getByTestId('local-enhancer-own-line')).toHaveTextContent('The folder was added, and read.'))
    expect(bridge.localEnhancerOwnCalls).toEqual(['refresh', `open:${APP_FOLDER}`, `remove:${GONE}`, 'refresh', 'add'])
  })

  it('switches LM Studio’s models off and on, and says when LM Studio is not found', async () => {
    await setUp(design)
    await openList()
    const lmstudio = screen.getByTestId('local-enhancer-own-folder-lmstudio')
    const toggle = within(lmstudio).getByRole('switch', { name: 'Read LM Studio’s models' })
    expect(toggle).toHaveAttribute('aria-checked', 'true')
    await userEvent.click(toggle)
    await waitFor(() => expect(screen.getByTestId('local-enhancer-own-folder-lmstudio')).toHaveTextContent('Not read.'))
    expect(within(screen.getByTestId('local-enhancer-own-folder-lmstudio')).getByRole('switch')).toHaveAttribute('aria-checked', 'false')
    await userEvent.click(within(screen.getByTestId('local-enhancer-own-folder-lmstudio')).getByRole('switch'))
    await waitFor(() =>
      expect(screen.getByTestId('local-enhancer-own-folder-lmstudio')).toHaveTextContent('LM Studio was not found on this computer.')
    )
    expect(bridge.localEnhancerOwnCalls.filter((call) => call.startsWith('lmstudio:'))).toEqual(['lmstudio:off', 'lmstudio:on'])
  })

  it('shows the first walk loading, an empty list with what to do, and a refused folder in the app’s words', async () => {
    await setUp(design, localEnhancerOwnFilesFor({ walking: true, walkedAt: null, folders: [] }))
    await openList()
    expect(screen.getByTestId('local-enhancer-own-loading')).toHaveTextContent('Looking for GGUF files in your folders…')

    bridge.pushLocalEnhancerModels(localEnhancerModelListFor(bridge.localEnhancerCatalog, {}, { own: localEnhancerOwnFilesFor() }))
    await waitFor(() => expect(screen.getByTestId('local-enhancer-own-empty')).toHaveTextContent('No GGUF file of yours was found yet.'))

    bridge.localEnhancerAddFolderResult = new Error('That is the app’s own data folder. Choose a folder that holds your GGUF files.')
    await userEvent.click(screen.getByTestId('local-enhancer-own-add'))
    expect(await screen.findByTestId('local-enhancer-own-error')).toHaveTextContent('That is the app’s own data folder.')
  })

  // A file's name, a file name and a folder's place are other people's text: one in Arabic, or with a right-to-left
  // override in it, turns only itself, never the app's words around it.
  it.each([
    ['Arabic', 'فانوس الورق', 'فانوس-٤.gguf', 'D:/نماذج/فوانيس', 'ناقص-٢.gguf'],
    ['a right-to-left override', 'Lantern \u202egpj.exe', 'lantern\u202efugg.gguf', 'D:/My\u202e GGUF', 'half\u202efugg.gguf']
  ])('keeps a name in %s to itself, so the line around it still reads in order', async (_kind, name, fileName, where, problemFile) => {
    const base = own()
    await setUp(
      design,
      own({
        files: [file({ name, fileName })],
        folders: base.folders.map((folder) =>
          folder.id === ADDED ? { ...folder, where, problems: [{ fileName: problemFile, line: 'is not a GGUF file.' }], moreProblems: 0 } : folder
        )
      })
    )
    await openList()
    const row = screen.getByTestId(`local-enhancer-own-file-${LANTERN}`)
    // The name is a line of its own: its first letter sets its direction.
    expect(within(row).getByText((_text, element) => element?.classList.contains('lem-name') === true)).toHaveAttribute('dir', 'auto')
    expect(row).toHaveAccessibleName(name)
    // The file name opens a sentence of the app's: isolated, with the app's words outside it.
    const line = row.querySelector('.lem-own-file-name')
    expect(line?.textContent).toBe(`${fileName} · In a folder you added`)
    expect([...(line?.querySelectorAll('bdi') ?? [])].map((part) => part.textContent)).toEqual([fileName])

    const folder = screen.getAllByTestId('local-enhancer-own-folder-added')[0]!
    // A path reads from the left whatever its folders are called, as every path in the app does.
    const path = folder.querySelector('.lem-own-folder-where')
    expect(path?.tagName).toBe('BDI')
    expect(path).toHaveAttribute('dir', 'ltr')
    expect(path?.textContent).toBe(where)
    const problem = within(folder).getByRole('listitem')
    expect(problem.textContent).toBe(`${problemFile} is not a GGUF file.`)
    expect([...problem.querySelectorAll('bdi')].map((part) => part.textContent)).toEqual([problemFile])
  })

  it('opens with no message an earlier opening left: neither a refused folder nor the last outcome', async () => {
    const user = userEvent.setup()
    await setUp(design)
    const { unmount } = render(<LocalEnhancerModelsDialog open onClose={() => undefined} />)
    await showTextModelsTab('computer', user)
    await user.click(await screen.findByTestId('local-enhancer-own-refresh'))
    await waitFor(() => expect(screen.getByTestId('local-enhancer-own-line')).toHaveTextContent('The folders were read again.'))
    bridge.localEnhancerAddFolderResult = new Error('That is the app’s own data folder. Choose a folder that holds your GGUF files.')
    await user.click(screen.getByTestId('local-enhancer-own-add'))
    expect(await screen.findByTestId('local-enhancer-own-error')).toBeInTheDocument()
    unmount()

    await openList()
    expect(screen.queryByTestId('local-enhancer-own-error')).toBeNull()
    expect(screen.getByTestId('local-enhancer-own-line')).toBeEmptyDOMElement()
    // The files stay on screen meanwhile: only the messages went.
    expect(screen.getByTestId(`local-enhancer-own-file-${LANTERN}`)).toBeInTheDocument()
  })

  it('keeps the focus on the button pressed while MAIN works, and takes no second press', async () => {
    await setUp(design)
    await openList()
    let answer: (() => void) | null = null
    vi.mocked(window.api.localEnhancer.refreshOwnFiles).mockImplementation(async () => {
      bridge.localEnhancerOwnCalls.push('refresh')
      await new Promise<void>((resolve) => (answer = resolve))
      return bridge.localEnhancerModelList
    })
    const before = bridge.localEnhancerOwnCalls.length
    const refresh = screen.getByTestId('local-enhancer-own-refresh')
    await userEvent.click(refresh)
    expect(refresh).toHaveAttribute('aria-busy', 'true')
    // Disabled, a browser would take the focus from it.
    expect(refresh).toBeEnabled()
    expect(within(screen.getByTestId('local-enhancer-own-folder-lmstudio')).getByRole('switch')).toHaveAttribute('aria-busy', 'true')
    await userEvent.click(refresh)
    await userEvent.click(screen.getByTestId('local-enhancer-own-add'))
    expect(bridge.localEnhancerOwnCalls.slice(before)).toEqual(['refresh'])
    refresh.focus()
    await act(async () => answer?.())
    await waitFor(() => expect(refresh).toHaveAttribute('aria-busy', 'false'))
    expect(refresh).toHaveFocus()
  })

  it('is reached by keyboard: every action of a file and a folder is a Tab stop with a name', async () => {
    await setUp(design)
    const group = await openList()
    const use = within(group).getByTestId(`local-enhancer-own-use-${LANTERN}`)
    use.focus()
    expect(use).toHaveFocus()
    expect(use).toHaveAccessibleName('Use Test Lantern 4B')
    await userEvent.tab()
    expect(document.activeElement).toHaveAccessibleName('Use <b>Plain</b> Model')
    await userEvent.tab()
    expect(document.activeElement).toBe(screen.getByTestId('local-enhancer-own-add'))
    await userEvent.tab()
    expect(document.activeElement).toBe(screen.getByTestId('local-enhancer-own-refresh'))
  })
})

describe('the Workspace panel’s pruning of a choice', () => {
  it('never drops an own file’s id from Built-in AI · Text’s choice, and still drops a model no longer listed', async () => {
    const { prunedSelection } = await import('@/components/sidebar/parts')
    const { modelInfoSchema } = await import('@shared/models')
    const listed = [modelInfoSchema.parse({ id: 'gemma4_e4b', name: 'Gemma 4 E4B' })]
    expect(prunedSelection('local_enhancer', listed, [LANTERN])).toBeNull()
    expect(prunedSelection('local_enhancer', listed, [LANTERN, 'gone_model'])).toEqual([LANTERN])
    expect(prunedSelection('OpenAI', listed, [LANTERN])).toEqual([])
  })
})
