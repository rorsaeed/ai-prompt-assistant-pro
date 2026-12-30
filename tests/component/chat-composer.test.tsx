import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { App } from '@/App'
import { useSnackbarStore } from '@/components/ui/Snackbar'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { useHistoryStore } from '@/stores/history'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { CHAT_COMPOSER_FRAME, COMPOSER_FRAME, COMPOSER_METRICS, layoutFor } from '@/theme/layout'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * the Chat composer in both designs, in every state the app has:
 * empty, typing, long text, attachments, files dragged over,
 * generating with Stop, a failed send, and a provider with no key. Each test runs once per
 * design: the controls are the same, with the same ids, names and behaviour; what differs
 * is where a design puts them.
 */

let bridge: MockBridgeState

function resetStores(): void {
  useConfigStore.setState({ config: null })
  useSnackbarStore.setState({ entries: [] })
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

function fileDrag(): DataTransfer {
  // jsdom has no DataTransfer constructor; only `types` and `files` are read.
  return { types: ['Files'], files: [], getData: () => '' } as unknown as DataTransfer
}

async function renderChat(design: DesignStyle): Promise<void> {
  bridge.config.design_style = design
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('chat-screen')).toBeInTheDocument())
  await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))
}

beforeEach(() => {
  resetStores()
  bridge = installMockBridge()
  bridge.config.api_provider = 'Free'
  bridge.config.auto_system_prompt = false
  bridge.config.providers['Free']!.selected_models = ['openai']
  bridge.models = [
    {
      id: 'openai',
      name: 'openai',
      backends: [],
      supportsImage: false,
      supportsVideo: false,
      supportsAudio: false,
      supportsThinking: false,
      defaultBackend: null
    }
  ]
  Object.defineProperty(window, 'innerWidth', { value: 1600, configurable: true })
  window.location.hash = '#/chat'
})

describe.each(DESIGN_STYLES)('the Chat composer (%s)', (design) => {
  describe('empty', () => {
    it('shows every control, with Send looking disabled and doing nothing', async () => {
      const user = userEvent.setup()
      await renderChat(design)

      const send = screen.getByTestId('chat-send')
      expect(send).toHaveAttribute('aria-disabled', 'true')
      expect(send).toHaveAccessibleName('Send (Ctrl+Enter)')
      for (const id of ['chat-attach', 'chat-prompt-director', 'chat-co-creator-toggle', 'composer-model']) {
        expect(screen.getByTestId(id)).toBeEnabled()
      }
      expect(screen.getByTestId('chat-attach')).toHaveAccessibleName('Attach')
      expect(screen.getByTestId('chat-prompt-director')).toHaveAccessibleName('Prompt Director')
      expect(screen.getByTestId('chat-co-creator-toggle')).toHaveAccessibleName('Proactive Co-Creator')
      expect(screen.getByTestId('chat-co-creator-toggle')).toHaveAttribute('aria-pressed', 'false')
      expect(screen.getByTestId('chat-composer')).toHaveAttribute('dir', 'auto')
      expect(screen.getByTestId('chat-composer')).toHaveAccessibleName('Message')
      expect(screen.queryByTestId('attachment-strip')).toBeNull()
      expect(screen.queryByTestId('chat-analyze')).toBeNull()
      expect(screen.queryByTestId('chat-generating')).toBeNull()
      expect(await screen.findByTestId('example-chip')).toBeInTheDocument()
      expect(screen.getByTestId('composer-try')).not.toHaveAttribute('data-hidden')

      await user.click(send)
      expect(bridge.startedChats).toHaveLength(0)
    })

    it('keeps New Chat with both entries in the screen header', async () => {
      const user = userEvent.setup()
      act(() => {
        useChatStore.setState({ lastUploadedFiles: [{ path: '/temp/a.png', name: 'a.png' }] })
      })
      await renderChat(design)
      const header = screen.getByTestId('chat-header')
      await user.click(within(header).getByTestId('chat-new'))
      expect(await screen.findByRole('menuitem', { name: 'New Chat' })).toBeInTheDocument()
      await user.click(screen.getByRole('menuitem', { name: 'New Chat (Keep Uploads)' }))
      await waitFor(() => expect(useChatStore.getState().uploadedFiles).toHaveLength(1))
    })
  })

  describe('typing and long text', () => {
    it('lights Send up and fades the Try row while there is a draft', async () => {
      const user = userEvent.setup()
      await renderChat(design)
      await screen.findByTestId('example-chip')
      await user.type(screen.getByTestId('chat-composer'), 'a lighthouse')

      expect(screen.getByTestId('chat-send')).not.toHaveAttribute('aria-disabled')
      expect(screen.getByTestId('chat-send')).not.toHaveAttribute('data-muted')
      expect(screen.getByTestId('composer-try')).toHaveAttribute('data-hidden', 'true')
    })

    it('scrolls once the draft passes the design limit', async () => {
      const metrics = COMPOSER_METRICS
      Object.defineProperty(HTMLTextAreaElement.prototype, 'scrollHeight', {
        configurable: true,
        get() {
          return 60 * metrics.fontPx * metrics.lineHeight + metrics.paddingBlockPx
        }
      })
      await renderChat(design)
      act(() => {
        useChatStore.setState({ draft: 'line\n'.repeat(60) })
      })
      await waitFor(() => expect(screen.getByTestId('chat-composer').style.overflowY).toBe('auto'))
    })
  })

  describe('with attachments', () => {
    it('shows the tray, its tiles, the add tile and Analyze, and Send accepts the attachments alone', async () => {
      act(() => {
        useChatStore.setState({
          uploadedFiles: [{ path: '/temp/a.png', name: 'a.png' }],
          uploadedVideos: [{ path: '/temp/b.mp4', name: 'b.mp4' }]
        })
      })
      await renderChat(design)
      const tray = screen.getByTestId('attachment-strip')
      const thumb = COMPOSER_FRAME.thumbPx
      const image = within(tray).getByTestId('attachment-image')
      expect(image).toHaveStyle({ inlineSize: `${thumb}px` })
      expect(within(tray).getByTestId('attachment-video')).toBeInTheDocument()
      expect(within(tray).getAllByTestId('attachment-remove')).toHaveLength(2)
      expect(within(tray).getByTestId('composer-tray-add')).toBeInTheDocument()
      expect(within(tray).getByTestId('chat-analyze')).toHaveTextContent('Analyze All')
      expect(screen.getByTestId('chat-send')).not.toHaveAttribute('aria-disabled')
    })

    it('opens the same attach menu from the tray tile', async () => {
      const user = userEvent.setup()
      act(() => {
        useChatStore.setState({ uploadedFiles: [{ path: '/temp/a.png', name: 'a.png' }] })
      })
      await renderChat(design)
      await user.click(screen.getByTestId('composer-tray-add'))
      expect(await screen.findByText('Attach Image')).toBeInTheDocument()
      expect(screen.queryByText('Attach Video')).toBeNull()
    })
  })

  describe('files dragged over', () => {
    it('turns the composer into the drop target and keeps the shell overlay away', async () => {
      await renderChat(design)
      const body = screen.getByTestId('page-body')
      fireEvent.dragEnter(body, { dataTransfer: fileDrag() })

      const layer = await screen.findByTestId('composer-drop-layer')
      expect(layer).toHaveTextContent('Drop to attach')
      expect(screen.getByTestId('composer-card')).toHaveAttribute('data-drop-active', 'true')
      expect(screen.queryByTestId('shell-drop-overlay')).toBeNull()

      fireEvent.dragLeave(body, { dataTransfer: fileDrag() })
      await waitFor(() => expect(screen.queryByTestId('composer-drop-layer')).toBeNull())
    })
  })

  describe('generating', () => {

    it('puts Stop in place of Send, keeps the editor read-only, and Escape stops', async () => {
      bridge.hangUntilCancelled = true
      const user = userEvent.setup()
      await renderChat(design)
      await user.type(screen.getByTestId('chat-composer'), 'long answer')
      await user.click(screen.getByTestId('chat-send'))

      const stop = await screen.findByTestId('chat-stop')
      expect(stop).toHaveAccessibleName('Stop')
      expect(screen.queryByTestId('chat-send')).toBeNull()
      const status = screen.getByTestId('chat-generating')
      expect(status).toHaveTextContent('Generating with openai…')
      expect(screen.getByTestId('chat-composer')).toHaveAttribute('readonly')
      expect(screen.getByTestId('composer-card').className).toContain('motion-generating')
      // The status line opens the card, above the editor, in every design.
      expect(status.closest('.composer-bar')).toBeNull()
      expect(
        status.compareDocumentPosition(screen.getByTestId('chat-composer')) & Node.DOCUMENT_POSITION_FOLLOWING
      ).toBeTruthy()
      expect(status).toHaveTextContent(/Esc\s*to stop/)

      await user.keyboard('{Escape}')
      await waitFor(() => expect(bridge.cancelledRuns).toHaveLength(1))
      expect(await screen.findByTestId('chat-send')).toBeInTheDocument()
    })

    it("keeps the run's attachments: their remove controls are not operable while generating", async () => {
      bridge.hangUntilCancelled = true
      const user = userEvent.setup()
      await renderChat(design)
      await act(async () => {
        await useChatStore.getState().addUploadedFile('/temp/a.png', 'a.png')
      })
      await user.type(screen.getByTestId('chat-composer'), 'describe')
      await user.click(screen.getByTestId('chat-send'))
      await screen.findByTestId('chat-stop')

      const remove = screen.getByTestId('attachment-remove')
      expect(remove).toBeDisabled()
      await user.click(remove)
      expect(window.api.files.deleteUploaded).not.toHaveBeenCalled()

      await user.keyboard('{Escape}')
      await screen.findByTestId('chat-send')
      expect(screen.getByTestId('attachment-remove')).toBeEnabled()
    })
  })

  describe('a failed send', () => {
    it('keeps the draft, shows the message in the composer, and clears on dismiss', async () => {
      bridge.config.providers['Free']!.selected_models = []
      const user = userEvent.setup()
      await renderChat(design)
      await user.type(screen.getByTestId('chat-composer'), 'hello')
      await user.click(screen.getByTestId('chat-send'))

      const error = await screen.findByTestId('composer-error')
      expect(error).toHaveTextContent('Please select at least one model')
      expect(screen.getByTestId('composer-card')).toHaveAttribute('data-state', 'error')
      expect(screen.getByTestId('chat-composer')).toHaveValue('hello')
      expect(screen.queryByTestId('composer-retry')).toBeNull()
      expect(screen.getByTestId('snackbar')).toHaveTextContent('Please select at least one model')

      await user.click(within(error).getByTestId('composer-notice-dismiss'))
      expect(screen.queryByTestId('composer-error')).toBeNull()
      expect(screen.getByTestId('composer-card')).toHaveAttribute('data-state', 'idle')
    })

    it('offers Retry, the existing regenerate, after the provider fails, and Switch model', async () => {
      const startChat = vi.mocked(window.api.providers.startChat)
      startChat.mockImplementationOnce(async () => {
        throw new Error('429 rate limited')
      })
      const user = userEvent.setup()
      await renderChat(design)
      await user.type(screen.getByTestId('chat-composer'), 'hello')
      await user.click(screen.getByTestId('chat-send'))

      const error = await screen.findByTestId('composer-error')
      expect(error).toHaveTextContent('Error with openai: 429 rate limited')

      await user.click(within(error).getByTestId('composer-switch-model'))
      expect(await screen.findByTestId('model-picker')).toBeInTheDocument()
      await user.keyboard('{Escape}')
      await waitFor(() => expect(screen.queryByTestId('model-picker')).toBeNull())

      await user.click(screen.getByTestId('composer-retry'))
      await waitFor(() => expect(startChat).toHaveBeenCalledTimes(2))
      await waitFor(() => expect(screen.queryByTestId('composer-error')).toBeNull())
    })

    it('Retry regenerates the failed answer itself after an earlier message is deleted', async () => {
      bridge.config.providers['Free']!.selected_models = ['openai', 'other']
      bridge.models = [...bridge.models, { ...bridge.models[0]!, id: 'other', name: 'other' }]
      bridge.scriptedChunks = ['good answer']
      const startChat = vi.mocked(window.api.providers.startChat)
      startChat.mockImplementationOnce(async () => {
        throw new Error('429 rate limited')
      })
      const user = userEvent.setup()
      await renderChat(design)
      await user.type(screen.getByTestId('chat-composer'), 'hello')
      await user.click(screen.getByTestId('chat-send'))
      await screen.findByTestId('composer-error')
      await waitFor(() => expect(useChatStore.getState().isGenerating).toBe(false))

      const [, failed, good] = useChatStore.getState().messages
      expect(failed?.model).toBe('openai')
      expect(good?.content).toBe('good answer')

      // Deleting the question shifts every answer one place up.
      await user.click(screen.getAllByTestId('message-delete')[0]!)
      await user.click(screen.getByTestId('composer-retry'))
      // Regenerate re-runs every selected model, as the message's own Regenerate does.
      await waitFor(() => expect(startChat).toHaveBeenCalledTimes(4))
      await waitFor(() => expect(useChatStore.getState().isGenerating).toBe(false))

      const after = useChatStore.getState().messages
      expect(after.some((m) => m.id === good!.id)).toBe(true)
      expect(after.some((m) => m.id === failed!.id)).toBe(false)
    })

    it('withdraws Retry once the failed answer itself is deleted', async () => {
      const startChat = vi.mocked(window.api.providers.startChat)
      startChat.mockImplementationOnce(async () => {
        throw new Error('429 rate limited')
      })
      const user = userEvent.setup()
      await renderChat(design)
      await user.type(screen.getByTestId('chat-composer'), 'hello')
      await user.click(screen.getByTestId('chat-send'))
      await screen.findByTestId('composer-retry')
      await waitFor(() => expect(useChatStore.getState().isGenerating).toBe(false))

      await user.click(screen.getAllByTestId('message-delete')[1]!)
      expect(screen.queryByTestId('composer-retry')).toBeNull()
    })

    it('clears a refused send in an unsaved chat when a conversation is opened', async () => {
      bridge.config.providers['Free']!.selected_models = []
      bridge.conversations = [
        { id: 'conv-old', folderId: null, title: 'Old', createdAt: 0, modifiedAt: 0, pinned: false }
      ]
      bridge.messagesById['conv-old'] = [{ id: 'm1', role: 'user', content: 'old question', displayContent: 'old question' }]
      const user = userEvent.setup()
      await renderChat(design)
      await user.type(screen.getByTestId('chat-composer'), 'hi')
      await user.click(screen.getByTestId('chat-send'))
      await screen.findByTestId('composer-error')
      expect(useChatStore.getState().currentChatId).toBeNull()

      await act(async () => {
        await useChatStore.getState().loadConversation('conv-old')
      })
      expect(useChatStore.getState().currentChatId).toBe('conv-old')
      expect(screen.queryByTestId('composer-error')).toBeNull()
    })
  })

  describe('a provider with no key', () => {
    beforeEach(() => {
      bridge.config.api_provider = 'OpenAI'
      bridge.config.providers['OpenAI']!.api_key = ''
      bridge.config.providers['OpenAI']!.selected_models = ['gpt-4o']
    })

    it('says so, keeps the editor writable, and Add API key opens API Settings', async () => {
      const user = userEvent.setup()
      await renderChat(design)

      const notice = await screen.findByTestId('composer-no-key')
      expect(notice).toHaveTextContent('OpenAI needs an API key.')
      expect(screen.getByTestId('composer-card')).toHaveAttribute('data-state', 'nokey')
      expect(screen.getByTestId('composer-model')).toHaveAttribute('data-warn', 'true')
      const editor = screen.getByTestId('chat-composer')
      expect(editor).not.toHaveAttribute('readonly')
      // The notice carries the missing key, so the placeholder stays the ordinary one.
      expect(editor).toHaveAttribute('placeholder', 'Type a message...')
      expect(notice).toHaveTextContent('You can still draft here.')
      await user.type(editor, 'draft without a key')
      expect(editor).toHaveValue('draft without a key')
      expect(screen.getByTestId('chat-send')).toHaveAttribute('data-muted', 'true')

      await user.click(within(notice).getByTestId('composer-add-key'))
      expect(await screen.findByTestId('api-settings')).toBeInTheDocument()
    })

    it('keeps the Try row usable while the editor is empty', async () => {
      await renderChat(design)
      await screen.findByTestId('composer-no-key')
      const row = await screen.findByTestId('composer-try')
      expect(row).not.toHaveAttribute('inert')
      expect(row).not.toHaveAttribute('data-hidden')
      expect(within(row).getAllByTestId('example-chip').length).toBeGreaterThan(0)
    })

    it('is never shown for a provider that takes no key', async () => {
      bridge.config.api_provider = 'Free'
      await renderChat(design)
      expect(screen.queryByTestId('composer-no-key')).toBeNull()
      expect(screen.getByTestId('composer-card')).toHaveAttribute('data-state', 'idle')
    })
  })

  describe('routes to the existing pickers and settings', () => {
    it('opens the model picker from the model pill', async () => {
      const user = userEvent.setup()
      await renderChat(design)
      const pill = screen.getByTestId('composer-model')
      expect(pill).toHaveAccessibleName(/Model: openai/)
      await user.click(pill)
      expect(await screen.findByTestId('model-picker')).toBeInTheDocument()
    })

    it('opens the system prompt picker from the footer', async () => {
      const user = userEvent.setup()
      await renderChat(design)
      await user.click(screen.getByTestId('composer-system-prompt'))
      expect(await screen.findByTestId('system-prompt-picker')).toBeInTheDocument()
    })

    it('opens Prompt Director and toggles Co-Creator', async () => {
      const user = userEvent.setup()
      await renderChat(design)
      const toggle = screen.getByTestId('chat-co-creator-toggle')
      await user.click(toggle)
      expect(toggle).toHaveAttribute('aria-pressed', 'true')
      expect(useChatStore.getState().coCreatorEnabled).toBe(true)

      await user.click(screen.getByTestId('chat-prompt-director'))
      expect(await screen.findByTestId('prompt-director')).toBeInTheDocument()
    })

    it('shows and switches the send key, which the editor then honours', async () => {
      const user = userEvent.setup()
      await renderChat(design)
      const sendKey = screen.getByTestId('composer-send-key')
      expect(sendKey).toHaveAccessibleName(/Send with Ctrl\+Enter/)
      // The footer hint opens a two-item menu in every design; each item names the new-line key.
      expect(sendKey.closest('.composer-footer')).not.toBeNull()
      await user.click(sendKey)
      expect(await screen.findByRole('menuitemradio', { name: /^Ctrl\+Enter sends/ })).toHaveTextContent(
        'Enter for a new line'
      )
      await user.click(await screen.findByRole('menuitemradio', { name: /^Enter sends/ }))
      await waitFor(() => expect(bridge.config.send_with_enter).toBe(true))
      await waitFor(() => expect(screen.getByTestId('chat-send')).toHaveAccessibleName('Send (Enter)'))

      await user.type(screen.getByTestId('chat-composer'), 'hello{Enter}')
      await waitFor(() => expect(bridge.startedChats).toHaveLength(1))
    })
  })
})

describe('switching design', () => {
  it('restyles the composer without remounting it: the draft and a run in flight survive', async () => {
    bridge.hangUntilCancelled = true
    const user = userEvent.setup()
    await renderChat('signal')
    const editor = screen.getByTestId('chat-composer')
    await user.type(editor, 'unsent text')

    act(() => {
      const config = useConfigStore.getState().config
      if (config !== null) useConfigStore.setState({ config: { ...config, design_style: 'workbench' } })
    })
    await waitFor(() => expect(document.documentElement.dataset.design).toBe('workbench'))
    expect(screen.getByTestId('chat-composer')).toBe(editor)
    expect(editor).toHaveValue('unsent text')

    await user.click(screen.getByTestId('chat-send'))
    await screen.findByTestId('chat-stop')
    act(() => {
      const config = useConfigStore.getState().config
      if (config !== null) useConfigStore.setState({ config: { ...config, design_style: 'signal' } })
    })
    await waitFor(() => expect(document.documentElement.dataset.design).toBe('signal'))
    expect(screen.getByTestId('chat-stop')).toBeInTheDocument()
    expect(screen.getByTestId('chat-composer')).toBe(editor)
    expect(bridge.cancelledRuns).toHaveLength(0)
  })
})

describe('the layout table and composer.css agree', () => {
  const css = readFileSync(
    join(process.cwd(), 'src', 'renderer', 'src', 'components', 'composer', 'composer.css'),
    'utf8'
  )

  /** The rules inside `@container composer (max-width: <px>px) { … }`. */
  function containerBlock(px: number): string {
    const start = css.indexOf(`@container composer (max-width: ${px}px) {`)
    expect(start).toBeGreaterThan(-1)
    const next = css.indexOf('@container', start + 1)
    return css.slice(start, next === -1 ? undefined : next)
  }

  it.each(DESIGN_STYLES)('%s: the editor is drawn at the metrics its auto-grow computes with', async (design) => {
    await renderChat(design)
    const metrics = COMPOSER_METRICS
    const editor = screen.getByTestId('chat-composer')
    expect(editor.style.fontSize).toBe(`${metrics.fontPx}px`)
    expect(editor.style.lineHeight).toBe(String(metrics.lineHeight))
    // No stylesheet size competes with the inline one.
    expect(css).not.toMatch(/\.composer-editor\s*\{[^}]*font-size/)
  })

  it.each(DESIGN_STYLES)("%s: the Chat rows are the one shared table (Signal's)", (design) => {
    // One shared frame and one set of editor metrics: the design's own row holds neither.
    const row = layoutFor(design)
    expect(row).not.toHaveProperty('composer')
    expect(row).not.toHaveProperty('composerFrame')
    const frame = COMPOSER_FRAME
    for (const [key, value] of Object.entries(CHAT_COMPOSER_FRAME)) {
      expect(frame[key as keyof typeof CHAT_COMPOSER_FRAME]).toEqual(value)
    }
    expect(frame.toolLabelsHiddenAt).toBe(600)
    expect(frame.compactAt).toBe(440)
  })

  it('labels hide at 600px, the model pill narrows, and the name shortens at 440px, in every design', () => {
    const frame = CHAT_COMPOSER_FRAME
    const labels = containerBlock(frame.toolLabelsHiddenAt)
    expect(labels).toMatch(/^\s*\.composer-tool-label,$/m)
    expect(labels).toContain(`max-inline-size: ${frame.modelPillMaxNarrow}px`)
    expect(containerBlock(frame.compactAt)).toMatch(/^\s*\.composer-model-name \{$/m)
    expect(css).toContain(`max-inline-size: ${frame.modelPillMax}px`)
    expect(css).not.toContain('data-design=')
    expect(css.match(/@container composer/g)).toHaveLength(2)
  })

  it("the editor padding adds up to the metrics' block padding", () => {
    const pad = COMPOSER_FRAME.editorPadding
    expect(pad.blockStart + pad.blockEnd).toBe(COMPOSER_METRICS.paddingBlockPx)
  })
})
