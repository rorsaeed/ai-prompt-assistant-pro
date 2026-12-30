import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import type { UiMessage } from '@shared/models'
import { App } from '@/App'
import { tokenizeJson } from '@/components/chat/Markdown'
import { threadBlocks } from '@/components/chat/Thread'
import { autoGrowHeight, autoGrowLimits } from '@/components/ui/auto-grow'
import { useSnackbarStore } from '@/components/ui/Snackbar'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { useHistoryStore } from '@/stores/history'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { COMPOSER_METRICS, lineHeightPx } from '@/theme/layout'
import { installMockBridge, type MockBridgeState } from './mock-bridge'
import { expectSelectValue, optionLabels, optionRows, selectOption } from './select-helpers'

/**
 * Component tests for the Chat tab: empty state, composer behaviour, streaming
 * assembly with `<think>` filtering, cancellation, provider/model selection, and
 * system-prompt management.
 */

let bridge: MockBridgeState

// jsdom has no PointerEvent, and Base UI dispatches one when Enter activates a menu row (the
// history row's "More actions" menu, driven from the keyboard below). The same shim as
// ui-overlays.test.tsx.
if (typeof window.PointerEvent === 'undefined') {
  class PointerEventShim extends MouseEvent {
    readonly pointerId: number
    readonly pointerType: string
    constructor(type: string, init: PointerEventInit = {}) {
      super(type, init)
      this.pointerId = init.pointerId ?? 0
      this.pointerType = init.pointerType ?? ''
    }
  }
  Object.defineProperty(window, 'PointerEvent', { value: PointerEventShim, configurable: true, writable: true })
}

function resetStores(): void {
  useConfigStore.setState({ config: null })
  // A toast outlives its test; the per-design runs would otherwise read the last one's.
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

async function renderChat(): Promise<void> {
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('chat-screen')).toBeInTheDocument())
}

describe.each(DESIGN_STYLES)('empty state (%s)', (design) => {
  beforeEach(() => {
    // The thread is drawn per design; its behaviour is the same in both.
    bridge.config.design_style = design
  })

  it('invites the user to start a conversation', async () => {
    await renderChat()
    expect(screen.getByText('Start a conversation')).toBeInTheDocument()
    expect(
      screen.getByText('Upload images and send a message to begin')
    ).toBeInTheDocument()
  })
})

describe.each(DESIGN_STYLES)('composer (%s)', (design) => {
  beforeEach(() => {
    // The composer is drawn per design; its behaviour is the same in both.
    bridge.config.design_style = design
  })

  it('inserts a newline on bare Enter by default', async () => {
    const user = userEvent.setup()
    await renderChat()
    const composer = screen.getByTestId('chat-composer')
    await user.type(composer, 'line one{Enter}line two')
    expect(bridge.startedChats).toHaveLength(0)
    expect(useChatStore.getState().draft).toContain('\n')
  })

  it('sends on Ctrl+Enter regardless of the preference', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'hello')
    await user.keyboard('{Control>}{Enter}{/Control}')
    await waitFor(() => expect(bridge.startedChats).toHaveLength(1))
  })

  it('sends on bare Enter once the preference is on', async () => {
    bridge.config.send_with_enter = true
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'hello{Enter}')
    await waitFor(() => expect(bridge.startedChats).toHaveLength(1))
  })

  it('refuses to send with no model selected', async () => {
    bridge.config.providers['Free']!.selected_models = []
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'hello')
    await user.click(screen.getByTestId('chat-send'))
    expect(await screen.findByTestId('snackbar')).toHaveTextContent(
      'Please select at least one model'
    )
    expect(bridge.startedChats).toHaveLength(0)
  })

  it('ignores an empty send', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(screen.getByTestId('chat-send'))
    expect(bridge.startedChats).toHaveLength(0)
  })

  it('keeps the draft when the tab changes and comes back', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'unsent text')

    await user.click(screen.getByTestId(`nav-tab-${AppTabs.bulkAnalysis}`))
    await screen.findByTestId('bulk-analysis-screen')
    await user.click(screen.getByTestId(`nav-tab-${AppTabs.chat}`))

    const composer = await screen.findByTestId('chat-composer')
    expect(composer).toHaveValue('unsent text')
  })
})

describe.each(DESIGN_STYLES)('streaming (%s)', (design) => {
  beforeEach(() => {
    // The thread is drawn per design; its behaviour is the same in both.
    bridge.config.design_style = design
  })

  it('renders the assembled response and hides think blocks', async () => {
    bridge.scriptedChunks = ['<think>hidden ', 'reasoning</think>', 'Visible ', 'answer']
    const user = userEvent.setup()
    await renderChat()

    await user.type(screen.getByTestId('chat-composer'), 'hello')
    await user.click(screen.getByTestId('chat-send'))

    await waitFor(() => {
      expect(screen.getByText('Visible answer')).toBeInTheDocument()
    })
    // The reasoning is collapsed, not rendered inline.
    expect(screen.queryByText(/hidden reasoning/)).toBeNull()
    expect(screen.getByTestId('thinking-section')).toBeInTheDocument()
  })

  it('reveals the reasoning when the Thinking section is expanded', async () => {
    bridge.scriptedChunks = ['<think>because reasons</think>done']
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'hello')
    await user.click(screen.getByTestId('chat-send'))

    const section = await screen.findByTestId('thinking-section')
    await user.click(within(section).getByRole('button'))
    expect(await within(section).findByText('because reasons')).toBeInTheDocument()
  })

  it('stores the raw text and displays the filtered text', async () => {
    bridge.scriptedChunks = ['<think>t</think>shown']
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'hello')
    await user.click(screen.getByTestId('chat-send'))

    await waitFor(() => expect(screen.getByText('shown')).toBeInTheDocument())
    const assistant = useChatStore.getState().messages.find((m) => m.role === 'assistant')!
    expect(assistant.content).toBe('<think>t</think>shown')
    expect(assistant.displayContent).toBe('shown')
    expect(assistant.thinking).toBe('t')
  })

  it('renders fenced code with a copy button', async () => {
    bridge.scriptedChunks = ['```ts\nconst a = 1\n```']
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'code please')
    await user.click(screen.getByTestId('chat-send'))

    const block = await screen.findByTestId('code-block')
    expect(within(block).getByText('ts')).toBeInTheDocument()
    expect(within(block).getByTestId('code-copy')).toBeInTheDocument()
  })

  it('persists the conversation after the run completes', async () => {
    bridge.scriptedChunks = ['saved']
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'remember me')
    await user.click(screen.getByTestId('chat-send'))

    await waitFor(() => expect(bridge.conversations).toHaveLength(1))
    expect(bridge.conversations[0]?.title).toBe('remember me')
  })
})

describe.each(DESIGN_STYLES)('cancellation (%s)', (design) => {
  beforeEach(() => {
    // The composer is drawn per design; its behaviour is the same in both.
    bridge.config.design_style = design
  })

  it('shows the stop button while generating and aborts the real run', async () => {
    bridge.hangUntilCancelled = true
    bridge.scriptedChunks = ['partial']
    const user = userEvent.setup()
    await renderChat()

    await user.type(screen.getByTestId('chat-composer'), 'long answer')
    await user.click(screen.getByTestId('chat-send'))

    const stop = await screen.findByTestId('chat-stop')
    expect(screen.getByTestId('chat-generating')).toBeInTheDocument()
    // Stop takes Send's place, and the editor stays mounted but read-only during the run.
    expect(screen.queryByTestId('chat-send')).toBeNull()
    expect(screen.getByTestId('chat-composer')).toHaveAttribute('readonly')

    await user.click(stop)
    await waitFor(() => expect(bridge.cancelledRuns).toHaveLength(1))
    expect(bridge.cancelledRuns[0]).toBe(bridge.startedChats[0]?.runId)
    // Send comes back once the run is cancelled.
    expect(await screen.findByTestId('chat-send')).toBeInTheDocument()
    expect(screen.getByTestId('chat-composer')).not.toHaveAttribute('readonly')
  })

  it('cancels with Escape while a run is in flight', async () => {
    bridge.hangUntilCancelled = true
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'x')
    await user.click(screen.getByTestId('chat-send'))
    await screen.findByTestId('chat-generating')

    await user.keyboard('{Escape}')
    await waitFor(() => expect(bridge.cancelledRuns).toHaveLength(1))
  })
})

describe.each(DESIGN_STYLES)('message actions (%s)', (design) => {
  beforeEach(() => {
    // The thread is drawn per design; its behaviour is the same in both.
    bridge.config.design_style = design
  })

  it('deletes a message', async () => {
    bridge.scriptedChunks = ['answer']
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'question')
    await user.click(screen.getByTestId('chat-send'))
    await waitFor(() => expect(screen.getByText('answer')).toBeInTheDocument())

    const deletes = screen.getAllByTestId('message-delete')
    await user.click(deletes[0]!)
    await waitFor(() => expect(useChatStore.getState().messages).toHaveLength(1))
  })

  it('regenerates an assistant message', async () => {
    bridge.scriptedChunks = ['first']
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'question')
    await user.click(screen.getByTestId('chat-send'))
    await waitFor(() => expect(screen.getByText('first')).toBeInTheDocument())

    bridge.scriptedChunks = ['second']
    await user.click(screen.getByTestId('message-regenerate'))
    await waitFor(() => expect(screen.getByText('second')).toBeInTheDocument())
    expect(screen.queryByText('first')).toBeNull()
  })

  it('copies a message to the clipboard', async () => {
    bridge.scriptedChunks = ['copy me']
    // userEvent installs its own clipboard stub, so read back through it.
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'q')
    await user.click(screen.getByTestId('chat-send'))
    await waitFor(() => expect(screen.getByText('copy me')).toBeInTheDocument())

    const copies = screen.getAllByTestId('message-copy')
    await user.click(copies[copies.length - 1]!)
    await waitFor(async () => {
      expect(await navigator.clipboard.readText()).toBe('copy me')
    })
    expect(await screen.findByTestId('snackbar')).toHaveTextContent(
      'Response copied to clipboard'
    )
  })
})

describe('new chat', () => {
  it('clears the transcript and the attachments', async () => {
    bridge.scriptedChunks = ['answer']
    const user = userEvent.setup()
    await renderChat()
    await user.type(screen.getByTestId('chat-composer'), 'question')
    await user.click(screen.getByTestId('chat-send'))
    await waitFor(() => expect(screen.getByText('answer')).toBeInTheDocument())

    act(() => {
      useChatStore.getState().startNewChat()
    })
    await waitFor(() => expect(screen.getByText('Start a conversation')).toBeInTheDocument())
    expect(useChatStore.getState().currentChatId).toBeNull()
  })

  it('restores the previous uploads with Keep Uploads', async () => {
    act(() => {
      useChatStore.setState({
        uploadedFiles: [],
        lastUploadedFiles: [{ path: '/temp/a.png', name: 'a.png' }]
      })
    })
    await renderChat()
    act(() => {
      useChatStore.getState().startNewChat({ keepUploads: true })
    })
    expect(useChatStore.getState().uploadedFiles).toHaveLength(1)
  })
})

describe.each(DESIGN_STYLES)('attachments (%s)', (design) => {
  beforeEach(() => {
    // The composer is drawn per design; its behaviour is the same in both.
    bridge.config.design_style = design
  })

  it('adds an attachment through the store and shows the strip', async () => {
    await renderChat()
    await act(async () => {
      await useChatStore.getState().addUploadedFile('/src/a.png', 'a.png')
    })
    expect(await screen.findByTestId('attachment-strip')).toBeInTheDocument()
    expect(screen.getByTestId('attachment-image')).toBeInTheDocument()
    expect(screen.getByTestId('chat-analyze')).toBeInTheDocument()
  })

  it('removes an attachment and deletes the temp file', async () => {
    const user = userEvent.setup()
    await renderChat()
    await act(async () => {
      await useChatStore.getState().addUploadedFile('/src/a.png', 'a.png')
    })
    await user.click(await screen.findByTestId('attachment-remove'))
    await waitFor(() => expect(useChatStore.getState().uploadedFiles).toHaveLength(0))
    expect(window.api.files.deleteUploaded).toHaveBeenCalledWith('/temp/a.png')
  })

  it('sends "Analyze" as the message when only attachments are present', async () => {
    bridge.scriptedChunks = ['described']
    const user = userEvent.setup()
    await renderChat()
    await act(async () => {
      await useChatStore.getState().addUploadedFile('/src/a.png', 'a.png')
    })
    await user.click(await screen.findByTestId('chat-analyze'))
    await waitFor(() => expect(bridge.startedChats).toHaveLength(1))
    expect(useChatStore.getState().messages[0]?.content).toBe('Analyze')
  })

  it('hides the video attach option for providers that cannot take video', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(screen.getByTestId('chat-attach'))
    expect(await screen.findByText('Attach Image')).toBeInTheDocument()
    expect(screen.queryByText('Attach Video')).toBeNull()
  })

  it('offers video attachment on Google', async () => {
    bridge.config.api_provider = 'Google'
    bridge.config.providers['Google']!.selected_models = ['gemini-2.5-pro']
    const user = userEvent.setup()
    await renderChat()
    await user.click(screen.getByTestId('chat-attach'))
    expect(await screen.findByText('Attach Video')).toBeInTheDocument()
  })
})

describe('provider and model selection', () => {
  it('switches provider from the sidebar dropdown', async () => {
    const user = userEvent.setup()
    await renderChat()
    await selectOption(await screen.findByTestId('provider-select'), 'Groq', user)
    await waitFor(() => expect(bridge.config.api_provider).toBe('Groq'))
  })

  it('offers the Local Enhancer in the picker under its Local Enhancer label', async () => {
    await renderChat()
    const select = await screen.findByTestId('provider-select')
    const options = await optionRows(select)
    const values = options.map((o) => o.value)
    // The Local Enhancer is on; it sits second, where
    // `ConfigProvider._builtInProviders` puts it.
    expect(values).toContain('local_enhancer')
    expect(values[1]).toBe('local_enhancer')
    expect(options[1]?.label).toBe('Built-in AI · Text')
    expect(values).toContain('Ollama')
    expect(values).toContain('Koboldcpp')
    expect(values).toContain('OmniRoute')
    // Unsloth Studio is the seventeenth built-in; MiniMax, the eighteenth, comes last.
    expect(values[16]).toBe('Unsloth')
    expect(values[17]).toBe('MiniMax')
    expect(values).toHaveLength(18)
  })

  it('fetches models and toggles a selection off then on', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('fetch-models'))

    const chip = await screen.findByTestId('sidebar-model-openai')
    expect(chip).toHaveAttribute('aria-checked', 'true')

    await user.click(chip)
    await waitFor(() =>
      expect(bridge.config.providers['Free']?.selected_models).toEqual([])
    )

    await user.click(await screen.findByTestId('sidebar-model-openai'))
    await waitFor(() =>
      expect(bridge.config.providers['Free']?.selected_models).toEqual(['openai'])
    )
  })

  it('shows the Free route selector only for Free', async () => {
    const user = userEvent.setup()
    await renderChat()
    const routes = await screen.findByTestId('free-route-select')
    // the four g4f.space routes are gone; Pollinations is the one left, and selected.
    expect(await optionLabels(routes)).toEqual([
      'Pollinations'
    ])
    expectSelectValue(routes, 'pollinations')
    await selectOption(screen.getByTestId('provider-select'), 'Groq', user)
    await waitFor(() => expect(screen.queryByTestId('free-route-select')).toBeNull())
  })
})

describe('system prompts', () => {
  it('selects a prompt from the sidebar and persists it', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('sidebar-prompt-Default Image-to-Prompt'))
    await waitFor(() =>
      expect(bridge.config.last_system_prompt_name).toBe('Default Image-to-Prompt')
    )
    expect(usePromptStore.getState().currentPromptName).toBe('Default Image-to-Prompt')
  })

  it('creates a custom prompt through the builder and lists it', async () => {
    const user = userEvent.setup()
    await renderChat()

    await user.click(await screen.findByRole('button', { name: 'Open Prompt Builder' }))
    const builder = await screen.findByTestId('prompt-builder')
    // The editor mirrors the active prompt's content, so clear before typing.
    await user.clear(within(builder).getByTestId('builder-content'))
    await user.type(within(builder).getByTestId('builder-content'), 'my custom body')
    await user.type(within(builder).getByTestId('builder-prompt-name'), 'My Prompt')
    await user.click(within(builder).getByTestId('builder-save'))

    await waitFor(() => expect(bridge.custom['My Prompt']).toBeDefined())
    expect(bridge.custom['My Prompt']?.content).toBe('my custom body')
    expect(usePromptStore.getState().customPromptNames.has('My Prompt')).toBe(true)
  })

  it('deletes a custom prompt from the browser', async () => {
    const user = userEvent.setup()
    await renderChat()
    await act(async () => {
      await usePromptStore
        .getState()
        .saveCustomPrompt('Disposable', 'body', { category: 'Custom' })
    })

    await user.click(await screen.findByRole('button', { name: 'Browse all system prompts' }))
    const browser = await screen.findByTestId('system-prompt-browser')
    await user.click(within(browser).getByTestId('browser-prompt-Disposable'))
    await user.click(await within(browser).findByTestId('browser-delete-prompt'))
    await user.click(await screen.findByTestId('browser-delete-confirm'))

    await waitFor(() =>
      expect(usePromptStore.getState().customPromptNames.has('Disposable')).toBe(false)
    )
    expect(bridge.custom['Disposable']).toBeUndefined()
  })

  it('applies a prompt from the browser and closes', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByRole('button', { name: 'Browse all system prompts' }))
    const browser = await screen.findByTestId('system-prompt-browser')
    await user.click(within(browser).getByTestId('browser-prompt-Default Image-to-Prompt'))
    await user.click(within(browser).getByTestId('browser-use-prompt'))

    await waitFor(() => expect(screen.queryByTestId('system-prompt-browser')).toBeNull())
    expect(usePromptStore.getState().currentPromptName).toBe('Default Image-to-Prompt')
  })

  it('filters the browser by search and reports the count', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByRole('button', { name: 'Browse all system prompts' }))
    const browser = await screen.findByTestId('system-prompt-browser')

    expect(within(browser).getByTestId('browser-count')).toHaveTextContent('1 of 1')
    await user.type(within(browser).getByTestId('browser-search'), 'zzzz')
    await waitFor(() =>
      expect(within(browser).getByTestId('browser-count')).toHaveTextContent('0 of 1')
    )
    expect(within(browser).getByText('No prompts match')).toBeInTheDocument()
  })

  it('marks a prompt as a favourite and persists usage', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByRole('button', { name: 'Browse all system prompts' }))
    const browser = await screen.findByTestId('system-prompt-browser')
    await user.click(within(browser).getAllByRole('button', { name: 'Add favorite' })[0]!)

    await waitFor(() =>
      expect(bridge.usage.favorites).toContain('Default Image-to-Prompt')
    )
  })
})

/**
 * the pickers and the settings panel in each design. The model picker opened
 * from the composer is the design's popover; what it picks is the one stored selection the
 * composer, the quick strip and the panel all read.
 */
describe.each(DESIGN_STYLES)('settings panel and pickers (%s)', (design) => {
  const model = (id: string): (typeof bridge.models)[number] => ({
    id,
    name: id,
    backends: [],
    supportsImage: false,
    supportsVideo: false,
    supportsAudio: false,
    supportsThinking: false,
    defaultBackend: null
  })

  beforeEach(() => {
    bridge.config.design_style = design
    bridge.config.providers['Free']!.selected_models = []
    bridge.models = [model('alpha-model'), model('beta-model'), model('gamma-other')]
  })

  it('picks two models from the composer, and the composer and the panel show them', async () => {
    const user = userEvent.setup()
    await renderChat()
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))

    await user.click(screen.getByTestId('composer-model'))
    const picker = await screen.findByTestId('model-picker')
    expect(within(picker).getByRole('heading')).toHaveTextContent('Models — Free')
    await user.type(await within(picker).findByRole('textbox', { name: 'Search models' }), 'MODEL')
    expect(within(picker).queryByTestId('model-chip-gamma-other')).toBeNull()

    await user.click(within(picker).getByTestId('model-chip-alpha-model'))
    await user.click(within(picker).getByTestId('model-chip-beta-model'))
    await waitFor(() =>
      expect(bridge.config.providers['Free']?.selected_models).toEqual(['alpha-model', 'beta-model'])
    )
    expect(within(picker).getByTestId('model-chip-alpha-model')).toHaveAttribute('aria-checked', 'true')
    expect(within(picker).getByText('2 models answer side by side')).toBeInTheDocument()

    await user.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByTestId('model-picker')).toBeNull())
    // Focus goes back to the control that opened the picker.
    expect(screen.getByTestId('composer-model')).toHaveFocus()

    expect(screen.getByTestId('composer-model')).toHaveTextContent('alpha-model')
    expect(screen.getByTestId('composer-model')).toHaveTextContent('+1')
    expect(screen.getByTestId('quick-model')).toHaveAttribute('aria-label', 'Model: alpha-model  +1')
    expect(await screen.findByTestId('sidebar-model-alpha-model')).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByTestId('sidebar-model-beta-model')).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByTestId('sidebar-model-gamma-other')).toHaveAttribute('aria-checked', 'false')
  })

  it('switches provider from the model picker side column, the same in every design', async () => {
    bridge.config.providers['OpenAI']!.api_key = 'sk-stored-secret-1234'
    const user = userEvent.setup()
    await renderChat()
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))
    await user.click(await screen.findByTestId('quick-model'))
    const picker = await screen.findByTestId('model-picker')
    // Signal's side column of radio rows with status dots, never a select.
    const column = within(picker).getByTestId('model-picker-provider')
    expect(column).toHaveAttribute('role', 'radiogroup')
    expect(within(picker).queryByRole('combobox')).toBeNull()
    expect(within(column).getByTestId('model-picker-provider-Free')).toHaveAttribute('aria-checked', 'true')
    // What Workbench's provider badge said is in the column: a missing key, a local server, a saved key.
    expect(within(column).getByTestId('model-picker-provider-Groq')).toHaveTextContent('set key')
    expect(within(column).getByTestId('model-picker-provider-Groq')).toHaveAccessibleName('Groq, API key not set')
    expect(within(column).getByTestId('model-picker-provider-OpenAI')).toHaveTextContent('key ok')

    await user.click(within(column).getByTestId('model-picker-provider-Groq'))
    await waitFor(() => expect(bridge.config.api_provider).toBe('Groq'))
    expect(await within(picker).findByRole('heading')).toHaveTextContent('Models — Groq')
    expect(within(column).getByTestId('model-picker-provider-Groq')).toHaveAttribute('aria-checked', 'true')
  })

  it('drops a model list that arrives after the provider has changed again', async () => {
    const pending = new Map<string, ((models: typeof bridge.models) => void)[]>()
    const resolve = (provider: string, models: typeof bridge.models): void => {
      for (const reply of (pending.get(provider) ?? []).splice(0)) reply(models)
    }
    vi.mocked(window.api.providers.listModels).mockImplementation(
      (provider: string) =>
        new Promise((reply) => {
          pending.set(provider, [...(pending.get(provider) ?? []), reply])
        })
    )
    const user = userEvent.setup()
    await renderChat()
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))
    await user.click(await screen.findByTestId('quick-model'))
    const picker = await screen.findByTestId('model-picker')
    const pick = async (provider: string): Promise<void> => {
      await user.click(within(picker).getByTestId(`model-picker-provider-${provider}`))
      await waitFor(() => expect(bridge.config.api_provider).toBe(provider))
    }
    await pick('Google')
    await pick('Groq')
    await waitFor(() => expect(pending.get('Groq')?.length ?? 0).toBeGreaterThan(0))
    await act(async () => resolve('Groq', [model('groq-llama')]))
    expect(await within(picker).findByTestId('model-chip-groq-llama')).toBeInTheDocument()
    // Google's reply arrives last; it belongs to a provider no longer shown.
    await act(async () => resolve('Google', [model('gemini-pro')]))

    expect(within(picker).getByRole('heading')).toHaveTextContent('Models — Groq')
    expect(within(picker).queryByTestId('model-chip-gemini-pro')).toBeNull()
    expect(within(picker).getByTestId('model-chip-groq-llama')).toBeInTheDocument()
    expect(screen.queryByTestId('sidebar-model-gemini-pro')).toBeNull()
    expect(screen.getByTestId('sidebar-model-groq-llama')).toBeInTheDocument()
  })

  it('never exposes a stored API key: the field is a password input that starts empty', async () => {
    bridge.config.providers['OpenAI']!.api_key = 'sk-stored-secret-1234'
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('open-api-settings'))
    const dialog = await screen.findByTestId('api-settings')
    const card = within(dialog).getByTestId('api-card-OpenAI')
    expect(card).toHaveTextContent('Key saved')
    await user.click(within(card).getByText('OpenAI'))

    const keyInput = await within(card).findByTestId('api-key-OpenAI')
    expect(keyInput).toHaveAttribute('type', 'password')
    expect(keyInput).toHaveValue('')
    expect(keyInput).toHaveAttribute('placeholder', '•••••••• (saved)')
    // Nothing in the dialog carries the key: no field's value, no text, no attribute.
    for (const field of within(dialog).queryAllByRole('textbox')) {
      expect((field as HTMLInputElement).value).not.toContain('sk-stored-secret')
    }
    expect(dialog.outerHTML).not.toContain('sk-stored-secret')
    expect(JSON.stringify(useConfigStore.getState().config)).not.toContain('sk-stored-secret')
  })

  it('opens a provider inside its API Settings row and closes it again, the same in every design', async () => {
    const user = userEvent.setup()
    await renderChat()
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))
    await user.click(await screen.findByTestId('open-api-settings'))
    const dialog = await screen.findByTestId('api-settings')
    // Workbench's full-width rows, each showing its status; every row starts closed
    // and there is no separate detail pane.
    const card = within(dialog).getByTestId('api-card-Groq')
    expect(card).toHaveTextContent('No key')
    expect(within(dialog).getByTestId('api-card-Free')).toHaveTextContent('Ready')
    expect(within(dialog).queryByTestId('base-url-Free')).toBeNull()
    expect(within(dialog).queryByTestId('base-url-Groq')).toBeNull()

    const row = within(card).getAllByRole('button')[0]!
    expect(row).toHaveAttribute('aria-expanded', 'false')
    await user.click(row)
    expect(row).toHaveAttribute('aria-expanded', 'true')
    // The provider's URL and key fields open inside its own row, under the brand tile and subtitle.
    expect(within(card).getByTestId('base-url-Groq')).toBeInTheDocument()
    expect(within(card).getByTestId('api-key-Groq')).toHaveAttribute('type', 'password')
    expect(card.querySelector('.api-detail .api-brand-tile')).not.toBeNull()
    expect(card.querySelector('.api-detail')).toHaveTextContent('Ultra-fast inference — requires an API key')

    // Opening another row closes this one; clicking the open row closes it.
    const other = within(dialog).getByTestId('api-card-OpenAI')
    await user.click(within(other).getAllByRole('button')[0]!)
    expect(within(card).queryByTestId('base-url-Groq')).toBeNull()
    expect(within(other).getByTestId('base-url-OpenAI')).toBeInTheDocument()
    await user.click(within(other).getAllByRole('button')[0]!)
    expect(within(dialog).queryByTestId('base-url-OpenAI')).toBeNull()
  })

  it('keeps every section, and Workbench groups only the appearance settings the app has', async () => {
    const user = userEvent.setup()
    await renderChat()
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe(design))
    // Export is offered only for a conversation with messages.
    const message: UiMessage = { id: 'm1', role: 'user', content: 'hello', displayContent: 'hello' }
    act(() => useChatStore.setState({ messages: [message] }))
    for (const id of ['configuration', 'prompt', 'export', 'data']) {
      expect(await screen.findByTestId(`sidebar-section-${id}`)).toBeInTheDocument()
    }
    if (design === 'signal') {
      expect(screen.queryByTestId('sidebar-section-appearance')).toBeNull()
      return
    }
    await user.click(screen.getByTestId('sidebar-section-appearance'))
    expect(screen.getByTestId('sidebar-section-appearance')).toHaveAttribute('aria-expanded', 'true')
    await user.click(screen.getByTestId('settings-send-with-enter'))
    await waitFor(() => expect(bridge.config.send_with_enter).toBe(true))
    // The interface size is the menu's picker under the panel's own ids.
    const sizes = within(screen.getByTestId('settings-ui-zoom')).getByRole('radiogroup', {
      name: 'Interface size'
    })
    expect(within(sizes).getAllByRole('radio').map((radio) => radio.textContent)).toEqual([
      '90%',
      '100%',
      '110%',
      '125%',
      '150%'
    ])
    await user.click(screen.getByTestId('settings-ui-zoom-option-125'))
    await waitFor(() => expect(bridge.config.ui_zoom).toBe(125))
    await waitFor(() =>
      expect(screen.getByTestId('settings-ui-zoom-option-125')).toHaveAttribute('aria-checked', 'true')
    )
    // The theme is picked from the same thumbnail cards as the title bar's menu.
    const themes = screen.getByTestId('settings-theme')
    expect(themes).toHaveAttribute('role', 'radiogroup')
    await user.click(within(themes).getByRole('radio', { name: 'Ocean Blue' }))
    await waitFor(() => expect(bridge.config.theme_name).toBe('ocean'))
    expect(screen.getByTestId('settings-theme-option-ocean')).toHaveAttribute('aria-checked', 'true')
    // Custom brings its colour row into the panel.
    expect(screen.queryByTestId('settings-theme-custom-color')).toBeNull()
    await user.click(screen.getByTestId('settings-theme-option-custom'))
    await waitFor(() => expect(bridge.config.theme_name).toBe('custom'))
    expect(await screen.findByTestId('settings-theme-custom-color')).toBeInTheDocument()
    const modes = screen.getByTestId('settings-theme-mode')
    await user.click(within(modes).getByRole('radio', { name: 'Dark' }))
    await waitFor(() => expect(bridge.config.theme_mode).toBe('dark'))
    // Picking the other design from the panel switches the whole window.
    await user.click(within(screen.getByTestId('settings-design')).getByRole('radio', { name: 'Signal' }))
    await waitFor(() => expect(document.documentElement.dataset['design']).toBe('signal'))
  })
})

describe('settings sections stored before the prompt section split', () => {
  it('opens the prompt section wherever the old configuration section was open', async () => {
    const { seedExpandedSections } = await import('@/components/sidebar/Sidebar')
    expect([...seedExpandedSections(['configuration'])].sort()).toEqual(['configuration', 'prompt'])
    expect([...seedExpandedSections(['data'])]).toEqual(['data'])
    // Once the panel has written its list, the prompt section keeps its own state.
    expect([...seedExpandedSections(['configuration', 'split-prompt-section'])]).toEqual(['configuration'])
  })

  it('saves a section toggled just before the panel collapses', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('sidebar-section-data'))
    await user.click(screen.getByTestId('sidebar-collapse'))
    await waitFor(() => expect(screen.queryByTestId('sidebar')).toBeNull())
    await waitFor(() => expect(bridge.config.expanded_settings_sections).toContain('data'))
    expect(bridge.config.expanded_settings_sections).toContain('split-prompt-section')
    // The collapse is saved 400 ms later, by a timer that outlives the test: left to fire in a later
    // one, it collapsed that test's panel before it was drawn, and the quick strip never mounted.
    await waitFor(() => expect(bridge.config.settings_sidebar_collapsed).toBe(true), { timeout: 5_000 })
  })
})

// The strip mounts with the settings panel, after the whole App's first render. On a loaded
// full-suite run that has taken longer than Testing Library's default 1 s wait (the provider test
// failed that way twice in one day, and passed alone each time), so the first lookup of a chip
// waits up to 5 s and the tests get room for it. What they assert is unchanged.
const STRIP_WAIT = { timeout: 5_000 }

describe('quick settings', { timeout: 15_000 }, () => {
  it('opens the model picker from the pinned strip', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('quick-model', undefined, STRIP_WAIT))
    const picker = await screen.findByTestId('model-picker')
    expect(await within(picker).findByTestId('model-chip-openai')).toBeInTheDocument()
  })

  it('opens the provider picker and switches provider', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('quick-provider', undefined, STRIP_WAIT))
    const picker = await screen.findByTestId('provider-picker')
    await user.click(within(picker).getByTestId('provider-option-Anthropic'))
    await waitFor(() => expect(bridge.config.api_provider).toBe('Anthropic'))
  })

  it('shows Auto on the prompt chip when auto system prompt is on', async () => {
    bridge.config.auto_system_prompt = true
    await renderChat()
    expect(await screen.findByTestId('quick-prompt', undefined, STRIP_WAIT)).toHaveTextContent('Auto')
  })
})

describe.each(DESIGN_STYLES)('history (%s)', (design) => {
  beforeEach(() => {
    // The lists are drawn per design; what they do is the same in both.
    bridge.config.design_style = design
  })

  it('loads a conversation from the history panel', async () => {
    bridge.conversations.push({
      id: 'c1',
      folderId: null,
      title: 'Old chat',
      createdAt: 0,
      modifiedAt: Date.now(),
      pinned: false
    })
    bridge.messagesById['c1'] = [
      { id: 'm1', role: 'user', content: 'stored question', displayContent: 'stored question' }
    ]

    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('conversation-c1'))
    await waitFor(() => expect(screen.getByText('stored question')).toBeInTheDocument())
    expect(useChatStore.getState().currentChatId).toBe('c1')
  })

  it('pins a conversation from the row action', async () => {
    bridge.conversations.push({
      id: 'c1',
      folderId: null,
      title: 'Pin me',
      createdAt: 0,
      modifiedAt: Date.now(),
      pinned: false
    })
    const user = userEvent.setup()
    await renderChat()
    const row = await screen.findByTestId('conversation-c1')
    // The row's actions appear on hover or keyboard focus through CSS, so
    // they are operable without a pointer event first.
    await user.click(await within(row).findByRole('button', { name: 'Pin' }))
    await waitFor(() => expect(bridge.conversations[0]?.pinned).toBe(true))
  })

  it('drives a row entirely from the keyboard: focus, open, pin, menu, delete, confirm', async () => {
    const now = Date.now()
    bridge.conversations.push(
      { id: 'k1', folderId: null, title: 'First by keyboard', createdAt: 0, modifiedAt: now, pinned: false },
      { id: 'k2', folderId: null, title: 'Second by keyboard', createdAt: 0, modifiedAt: now - 1000, pinned: false }
    )
    bridge.messagesById['k1'] = [
      { id: 'm1', role: 'user', content: 'keyboard question', displayContent: 'keyboard question' }
    ]
    const user = userEvent.setup()
    await renderChat()
    await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))

    // Focus a row, and move between rows with the arrow keys.
    const second = await screen.findByTestId('conversation-k2')
    act(() => second.focus())
    await user.keyboard('{ArrowUp}')
    const row = screen.getByTestId('conversation-k1')
    expect(row).toHaveFocus()

    // Enter opens it.
    await user.keyboard('{Enter}')
    await waitFor(() => expect(useChatStore.getState().currentChatId).toBe('k1'))

    // Tab reaches the row's pin; Enter pins without opening anything else.
    await user.tab()
    expect(within(row).getByRole('button', { name: 'Pin' })).toHaveFocus()
    await user.keyboard('{Enter}')
    await waitFor(() => expect(bridge.conversations.find((c) => c.id === 'k1')?.pinned).toBe(true))
    expect(within(screen.getByTestId('conversation-k1')).getByRole('button', { name: 'Unpin' })).toBeInTheDocument()

    // Tab reaches its "More actions" menu; the keyboard opens it and picks Delete.
    await user.tab()
    const more = within(screen.getByTestId('conversation-k1')).getByRole('button', { name: 'More actions' })
    expect(more).toHaveFocus()
    await user.keyboard('{Enter}')
    const menu = await screen.findByRole('menu', { name: 'More actions' })
    expect(within(menu).getAllByRole('menuitem').map((item) => item.textContent)).toEqual([
      'Rename',
      'Move to folder',
      'Delete'
    ])
    await user.keyboard('{End}')
    expect(within(menu).getByRole('menuitem', { name: 'Delete' })).toHaveFocus()
    await user.keyboard('{Enter}')

    // The confirmation opens on Cancel, so a stray Enter deletes nothing; Tab, then Enter.
    const confirm = await screen.findByTestId('delete-conversation-confirm')
    await waitFor(() => expect(screen.getByTestId('delete-conversation-cancel')).toHaveFocus())
    await user.tab()
    expect(confirm).toHaveFocus()
    await user.keyboard('{Enter}')
    await waitFor(() => expect(bridge.conversations.map((c) => c.id)).toEqual(['k2']))
    await waitFor(() => expect(screen.queryByTestId('conversation-k1')).toBeNull())
  })

  it('creates a folder from the history panel', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('history-new-folder'))
    const dialog = await screen.findByTestId('folder-dialog')
    await user.type(within(dialog).getByTestId('folder-name'), 'Ideas')
    await user.click(within(dialog).getByTestId('folder-save'))
    await waitFor(() => expect(bridge.folders.map((f) => f.name)).toContain('Ideas'))
  })
})

describe('api settings', () => {
  it('adds a custom OpenAI-compatible provider', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('open-api-settings'))
    await user.click(await screen.findByTestId('add-custom-provider'))

    const dialog = await screen.findByTestId('add-custom-provider-dialog')
    await user.clear(within(dialog).getByTestId('custom-provider-name'))
    await user.type(within(dialog).getByTestId('custom-provider-name'), 'My Server')
    await user.click(within(dialog).getByTestId('custom-provider-submit'))

    await waitFor(() =>
      expect(bridge.config.custom_providers?.['My Server']).toBeDefined()
    )
  })

  it('shows a Local Enhancer card keyed on the persisted local_enhancer id', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('open-api-settings'))
    await screen.findByTestId('api-settings')
    const card = screen.getByTestId('api-card-local_enhancer')
    expect(card).toBeInTheDocument()
    // The stored id never reaches the user; the label does.
    expect(card.textContent).toContain('Built-in AI · Text')
    expect(screen.getByTestId('api-card-Ollama')).toBeInTheDocument()
  })

  /**
   * The OmniRoute is a local gateway that runs keyless by default, so its
   * card has to say the key is optional rather than leaving a user hunting for
   * one they do not need.
   */
  it('shows the OmniRoute card and labels its API key optional', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('open-api-settings'))
    const card = await screen.findByTestId('api-card-OmniRoute')
    expect(card).toHaveTextContent('Local AI gateway')
    expect(card).toHaveTextContent('API key optional')

    await user.click(within(card).getByText('OmniRoute'))
    const keyInput = await screen.findByTestId('api-key-OmniRoute')
    expect(keyInput).toHaveAttribute(
      'placeholder',
      'Leave empty unless OmniRoute requires a key'
    )
    expect(keyInput.closest('label')).toHaveTextContent('API Key (optional)')
    expect(screen.getByTestId('base-url-OmniRoute')).toHaveValue('http://localhost:20128')
  })

  it('keeps the plain API Key label for a provider that requires one', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('open-api-settings'))
    const card = await screen.findByTestId('api-card-OpenAI')
    await user.click(within(card).getByText('OpenAI'))
    const keyInput = await screen.findByTestId('api-key-OpenAI')
    expect(keyInput).toHaveAttribute('placeholder', 'Enter your OpenAI API key')
    expect(keyInput.closest('label')?.textContent).toContain('API Key')
    expect(keyInput.closest('label')?.textContent).not.toContain('optional')
  })
})

describe.each(DESIGN_STYLES)('example chips (%s)', (design) => {
  beforeEach(() => {
    // The composer is drawn per design; its behaviour is the same in both.
    bridge.config.design_style = design
  })

  it('shows example chips for the active prompt when auto is off', async () => {
    await renderChat()
    expect(await screen.findByTestId('example-chip')).toHaveTextContent('an example input')
  })

  it('hides example chips when auto system prompt is on', async () => {
    bridge.config.auto_system_prompt = true
    await renderChat()
    await waitFor(() => expect(screen.queryByTestId('example-chip')).toBeNull())
  })

  it('fills the composer from an example chip', async () => {
    const user = userEvent.setup()
    await renderChat()
    await user.click(await screen.findByTestId('example-chip'))
    expect(screen.getByTestId('chat-composer')).toHaveValue('an example input')
  })
})

describe.each(DESIGN_STYLES)('composer auto-grow (%s)', (design) => {
  /**
   * The editor grows with its draft on the design's own line metrics (theme/layout.ts
   * `composer`) and then scrolls: Signal to eight 23.25px lines,
   * Workbench to min(42vh, 360px) of 24.8px lines. Both formulas replace the old
   * `6 × 20 + 28`.
   *
   * jsdom performs no layout, so `scrollHeight` is stubbed to what a browser would report
   * for the design: the lines at its line height plus the editor's block padding.
   */
  const metrics = COMPOSER_METRICS
  const line = lineHeightPx(metrics)

  beforeEach(() => {
    bridge.config.design_style = design
  })

  function stubScrollHeight(lineCount: () => number): void {
    Object.defineProperty(HTMLTextAreaElement.prototype, 'scrollHeight', {
      configurable: true,
      get() {
        return lineCount() * line + metrics.paddingBlockPx
      }
    })
  }

  /** The border-box height the table's metrics give for `lines` of text. */
  function heightFor(lines: number): string {
    const limits = autoGrowLimits(metrics, window.innerHeight)
    const { heightPx } = autoGrowHeight(lines * line + metrics.paddingBlockPx, metrics.borderBlockPx, limits)
    return `${heightPx}px`
  }

  it('takes its numbers from the design row of the layout table', () => {
    const limits = autoGrowLimits(metrics, window.innerHeight)
    // Signal's in every design: 15px at 1.55, padding 14 / 2, one line
    // minimum, eight lines maximum.
    expect(line).toBeCloseTo(23.25)
    expect(limits.minPx).toBeCloseTo(39.25)
    expect(limits.maxPx).toBeCloseTo(202)
  })

  it("grows with the draft and stops at the design's limit", async () => {
    let lines = 1
    stubScrollHeight(() => lines)
    await renderChat()

    const composer = screen.getByTestId('chat-composer')
    expect(composer.style.height).toBe(heightFor(1))

    lines = 3
    act(() => {
      useChatStore.setState({ draft: 'a\nb\nc' })
    })
    await waitFor(() => expect(composer.style.height).toBe(heightFor(3)))
    expect(composer.style.overflowY).toBe('hidden')

    // Past the design's ceiling a longer draft scrolls inside the box instead.
    lines = 40
    act(() => {
      useChatStore.setState({ draft: 'x'.repeat(2000) })
    })
    await waitFor(() => expect(composer.style.height).toBe(heightFor(40)))
    expect(heightFor(40)).toBe(`${autoGrowLimits(metrics, window.innerHeight).maxPx}px`)
    expect(composer.style.overflowY).toBe('auto')
  })

  it('shrinks back when the draft is cleared', async () => {
    let lines = 1
    stubScrollHeight(() => lines)
    await renderChat()
    const composer = screen.getByTestId('chat-composer')

    lines = 5
    act(() => {
      useChatStore.setState({ draft: 'a\nb\nc\nd\ne' })
    })
    await waitFor(() => expect(composer.style.height).toBe(heightFor(5)))

    // Resetting to `auto` before measuring is what lets it come back down;
    // without it `scrollHeight` can only ever report the current height.
    lines = 1
    act(() => {
      useChatStore.setState({ draft: '' })
    })
    await waitFor(() => expect(composer.style.height).toBe(heightFor(1)))
  })
})

describe.each(DESIGN_STYLES)('conversation drop guards (%s)', (design) => {
  beforeEach(() => {
    bridge.config.design_style = design
  })

  /**
   * `onWillAcceptWithDetails` refuses a drop that would not change the
   * folder. Without it `move` still ran, and `moveToFolder` rewrites
   * `sort_order` to `MIN(sort_order) - 1` — so dropping a root conversation back
   * on the root band silently jumped it to the top of the list.
   */
  function dragWith(id: string): DataTransfer {
    return {
      types: ['application/x-apa-conversation'],
      getData: () => id
    } as unknown as DataTransfer
  }

  function seedRootConversation(): void {
    bridge.conversations.push({
      id: 'c1',
      folderId: null,
      title: 'Already at root',
      createdAt: 0,
      modifiedAt: Date.now(),
      pinned: false
    })
  }

  it('ignores a root conversation dropped back on the root band', async () => {
    seedRootConversation()
    await renderChat()
    await screen.findByTestId('conversation-c1')

    fireEvent.drop(screen.getByTestId('root-drop-target'), {
      dataTransfer: dragWith('c1')
    })

    await waitFor(() => expect(screen.getByTestId('conversation-c1')).toBeInTheDocument())
    expect(vi.mocked(window.api.conversations.move)).not.toHaveBeenCalled()
  })

  it('still moves a conversation that is in a folder', async () => {
    bridge.folders.push({ id: 'f1', name: 'Ideas', parentId: null, createdAt: 0 })
    bridge.conversations.push({
      id: 'c2',
      folderId: 'f1',
      title: 'In a folder',
      createdAt: 0,
      modifiedAt: Date.now(),
      pinned: false
    })
    await renderChat()
    await screen.findByTestId('root-drop-target')

    fireEvent.drop(screen.getByTestId('root-drop-target'), {
      dataTransfer: dragWith('c2')
    })

    await waitFor(() =>
      expect(vi.mocked(window.api.conversations.move)).toHaveBeenCalledWith('c2', null)
    )
  })
})

// ─── the thread in both designs ────────────────────────────

const THREAD: UiMessage[] = [
  {
    id: 'u1',
    role: 'user',
    content: 'مرحبا، كيف حالك؟',
    displayContent: 'مرحبا، كيف حالك؟',
    images: [{ path: 'C:/temp_images/cat.png', name: 'cat.png' }]
  },
  {
    id: 'a1',
    role: 'assistant',
    content: 'Hello there.\n\n```ts\nconst a = 1\n```',
    displayContent: 'Hello there.\n\n```ts\nconst a = 1\n```',
    model: 'gpt-4o',
    thinking: 'weighing the reply',
    generationStats: { tokensPerSecond: 12.5, completionTokens: 40, durationSeconds: 3.2, stopReason: 'stop' }
  }
]

async function renderThread(design: DesignStyle, messages: UiMessage[] = THREAD): Promise<void> {
  bridge.config.design_style = design
  await renderChat()
  act(() => useChatStore.setState({ messages }))
  await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))
}

function setDesign(design: DesignStyle): void {
  act(() => {
    const config = useConfigStore.getState().config
    if (config !== null) useConfigStore.setState({ config: { ...config, design_style: design } })
  })
}

describe.each(DESIGN_STYLES)('the thread (%s)', (design) => {
  it("draws the user's bubble and the assistant's attribution", async () => {
    await renderThread(design)
    const user = screen.getByTestId('message-user')
    expect(user).toHaveAttribute('data-role', 'user')
    expect(within(user).getByText('You')).toHaveClass('sr-only')
    expect(user.querySelector('.chat-bubble')).not.toBeNull()

    const assistant = screen.getByTestId('message-assistant')
    expect(within(assistant).getByText('gpt-4o')).toHaveClass('chat-msg-model')
    // Signal's accent mark in every design; Workbench's initials avatar is gone.
    expect(assistant.querySelector('.chat-ai-mark svg')).not.toBeNull()
    expect(assistant.querySelector('.chat-ai-avatar')).toBeNull()
  })

  it("keeps every line of a user's multi-line message, and a model's single newlines as markdown", async () => {
    await renderThread(design, [
      { id: 'u1', role: 'user', content: 'one\ntwo\nthree', displayContent: 'one\ntwo\nthree' },
      { id: 'a1', role: 'assistant', content: 'alpha\nbeta', displayContent: 'alpha\nbeta', model: 'gpt-4o' }
    ])
    const bubble = screen.getByTestId('message-user').querySelector('.chat-bubble')
    expect(bubble?.querySelectorAll('br')).toHaveLength(2)
    expect(bubble?.querySelectorAll('p')).toHaveLength(1)
    expect(screen.getByTestId('message-assistant').querySelectorAll('.chat-answer-text br')).toHaveLength(0)
  })

  it('gives each message its own direction and keeps code left to right', async () => {
    await renderThread(design)
    const arabic = screen.getByText('مرحبا، كيف حالك؟')
    const english = screen.getByText('Hello there.')
    // Each block takes its direction from its own first strong character.
    expect(arabic).toHaveAttribute('dir', 'auto')
    expect(english).toHaveAttribute('dir', 'auto')
    expect(arabic.closest('.chat-bubble')).toHaveAttribute('dir', 'auto')
    expect(arabic.closest('[data-testid="markdown-body"]')).toHaveAttribute('dir', 'auto')
    expect(english.closest('[data-testid="markdown-body"]')).toHaveAttribute('dir', 'auto')
    // In the same thread, inside a right-to-left window too, code stays left to right.
    document.documentElement.dir = 'rtl'
    try {
      const code = within(screen.getByTestId('code-block')).getByText('const a = 1')
      expect(code.closest('pre')).toHaveAttribute('dir', 'ltr')
      expect(code.closest('[dir="auto"]')).toBeNull()
    } finally {
      document.documentElement.dir = 'ltr'
    }
  })

  it('keeps the thinking block and the statistics', async () => {
    const user = userEvent.setup()
    await renderThread(design)
    const thinking = screen.getByTestId('thinking-section')
    const toggle = within(thinking).getByRole('button', { name: 'Thinking' })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(within(thinking).queryByText('weighing the reply')).toBeNull()
    // Keyboard operable: Enter opens it.
    toggle.focus()
    await user.keyboard('{Enter}')
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(within(thinking).getByText('weighing the reply')).toBeInTheDocument()

    const stats = screen.getByTestId('generation-stats')
    expect(stats).toHaveTextContent('12.50 tok/sec')
    expect(stats).toHaveTextContent('40 tokens')
    expect(stats).toHaveTextContent('3.20s')
    expect(stats).toHaveTextContent('Stop reason: stop')
  })

  it('reaches every message action by keyboard', async () => {
    const user = userEvent.setup()
    await renderThread(design)
    const assistant = screen.getByTestId('message-assistant')
    const actions = within(assistant).getByRole('group', { name: 'Message actions' })
    for (const name of ['Copy', 'Regenerate', 'Delete']) {
      expect(within(actions).getByRole('button', { name })).toBeEnabled()
    }
    const userActions = within(screen.getByTestId('message-user')).getByRole('group', { name: 'Message actions' })
    expect(within(userActions).queryByRole('button', { name: 'Regenerate' })).toBeNull()

    const copy = within(actions).getByRole('button', { name: 'Copy' })
    copy.focus()
    await user.keyboard('{Enter}')
    await waitFor(async () => expect(await navigator.clipboard.readText()).toBe(THREAD[1]!.displayContent))
    // The last message's actions are always shown; the others appear on hover and focus.
    expect(actions).toHaveAttribute('data-last', 'true')
    expect(userActions).not.toHaveAttribute('data-last')
  })

  it('names every message action by its tooltip, with no visible label', async () => {
    const user = userEvent.setup()
    await renderThread(design)
    const actions = within(screen.getByTestId('message-assistant')).getByRole('group', { name: 'Message actions' })
    expect(actions.querySelector('.chat-act-label')).toBeNull()
    for (const name of ['Copy', 'Regenerate', 'Delete']) {
      const button = within(actions).getByRole('button', { name })
      // An icon only: the accessible name is the label, and nothing else is written in it.
      expect(button).toHaveTextContent('')
      await user.hover(button)
      expect(await screen.findByRole('tooltip')).toHaveTextContent(name)
      await user.unhover(button)
      await waitFor(() => expect(screen.queryByRole('tooltip')).toBeNull())
    }
  })

  it("opens a message's image in the kit's viewer and closes it", async () => {
    const user = userEvent.setup()
    await renderThread(design)
    await user.click(within(screen.getByTestId('message-user')).getByRole('button', { name: 'Open cat.png' }))
    const viewer = await screen.findByTestId('image-preview')
    expect(viewer).toHaveClass('kit-viewer')
    await waitFor(() => expect(within(viewer).getByRole('img', { name: 'cat.png' })).toBeInTheDocument())
    await user.click(within(viewer).getByRole('button', { name: 'Close' }))
    await waitFor(() => expect(screen.queryByTestId('image-preview')).toBeNull())
  })

  it("groups several models' answers to one message, every one shown", async () => {
    await renderThread(design, [
      { id: 'q', role: 'user', content: 'compare', displayContent: 'compare' },
      { id: 'x', role: 'assistant', content: 'from x', displayContent: 'from x', model: 'model-x' },
      { id: 'y', role: 'assistant', content: 'from y', displayContent: 'from y', model: 'model-y' }
    ])
    const group = screen.getByTestId('chat-answers')
    expect(group).toHaveAccessibleName('2 models answered')
    expect(within(group).getAllByTestId('message-assistant')).toHaveLength(2)
    // Signal's cards in every design: no tabs, nothing hidden behind a choice.
    expect(screen.queryByTestId('chat-answers-tabs')).toBeNull()
    const panels = group.querySelectorAll('.chat-answer')
    expect(panels).toHaveLength(2)
    for (const panel of panels) expect(panel).not.toHaveAttribute('data-selected')
    expect(within(group).getByText('from x')).toBeInTheDocument()
    expect(within(group).getByText('from y')).toBeInTheDocument()
    // Each answer keeps its own model name and its own actions.
    for (const [n, model] of ['model-x', 'model-y'].entries()) {
      const panel = panels[n] as HTMLElement
      expect(within(panel).getByText(model)).toHaveClass('chat-msg-model')
      expect(within(panel).getByRole('button', { name: 'Regenerate' })).toBeEnabled()
    }
  })

  it('shows every answer when a group gains a member while it streams', async () => {
    const q: UiMessage = { id: 'q', role: 'user', content: 'compare', displayContent: 'compare' }
    const x: UiMessage = { id: 'x', role: 'assistant', content: 'from x', displayContent: 'from x', model: 'model-x' }
    const y: UiMessage = { id: 'y', role: 'assistant', content: '', displayContent: 'streaming y', model: 'model-y' }
    await renderThread(design, [q, x])
    act(() => useChatStore.setState({ messages: [q, x, y] }))
    const group = screen.getByTestId('chat-answers')
    expect(group.querySelectorAll('.chat-answer')).toHaveLength(2)
    expect(within(group).getByText('from x')).toBeInTheDocument()
    expect(within(group).getByText('streaming y')).toBeInTheDocument()
    // A regenerate inside the group: the old answer goes, new ones stream in; all of them show.
    const x2: UiMessage = { ...x, id: 'x2', content: '', displayContent: 'again x' }
    act(() => useChatStore.setState({ messages: [q, x] }))
    act(() => useChatStore.setState({ messages: [q, x, x2] }))
    const after = screen.getByTestId('chat-answers')
    expect(after.querySelectorAll('.chat-answer')).toHaveLength(2)
    expect(within(after).getByText('from x')).toBeInTheDocument()
    expect(within(after).getByText('again x')).toBeInTheDocument()
  })

  it('keeps an open thinking block when its answer joins or leaves a group', async () => {
    const user = userEvent.setup()
    const [q, a] = THREAD as [UiMessage, UiMessage]
    const b: UiMessage = { id: 'b', role: 'assistant', content: '', displayContent: 'streaming b', model: 'model-b' }
    await renderThread(design, [q, a])
    const thinking = screen.getByTestId('thinking-section')
    await user.click(within(thinking).getByRole('button', { name: 'Thinking' }))
    act(() => useChatStore.setState({ messages: [q, a, b] }))
    expect(screen.getByTestId('thinking-section')).toBe(thinking)
    expect(within(thinking).getByRole('button', { name: 'Thinking' })).toHaveAttribute('aria-expanded', 'true')
    act(() => useChatStore.setState({ messages: [q, a] }))
    expect(screen.getByTestId('thinking-section')).toBe(thinking)
    expect(within(thinking).getByText('weighing the reply')).toBeInTheDocument()
  })

  it('draws the Co-Creator card with every control, Refine in the magic role', async () => {
    await renderThread(design, [
      { id: 'q', role: 'user', content: 'a cat', displayContent: 'a cat' },
      {
        id: 'c',
        role: 'assistant',
        content: 'Prompt analyzed.',
        displayContent: '',
        model: 'gpt-4o (Co-Creator)',
        beliefGraphData: {
          entities: [
            {
              name: 'cat',
              presence_in_prompt: true,
              description: 'the subject',
              attributes: [{ name: 'colour', presence_in_prompt: false, value: ['black', 'white'] }]
            }
          ]
        },
        clarificationsData: [{ question: 'Indoors or outdoors?', options: ['Indoors', 'Outdoors'] }]
      }
    ])
    const card = screen.getByTestId('co-creator-bubble')
    expect(card).toHaveClass('chat-cocreator')
    expect(within(card).getByRole('button', { name: 'Exclude cat' })).toBeInTheDocument()
    expect(within(card).getByText('Explicit')).toBeInTheDocument()
    expect(within(card).getByRole('checkbox', { name: 'black' })).toBeChecked()
    expect(within(card).getByRole('checkbox', { name: '[NOT RELEVANT]' })).toBeInTheDocument()
    expect(within(card).getByRole('checkbox', { name: '[YOU DECIDE]' })).toBeInTheDocument()
    expect(within(card).getByRole('textbox', { name: 'Your own answer: Indoors or outdoors?' })).toHaveAttribute(
      'dir',
      'auto'
    )
    expect(screen.getByTestId('co-creator-refine')).toHaveAttribute('data-variant', 'magic')
    // The Co-Creator's answer is marked with the reasoning glyph in Signal's accent tile.
    const mark = screen.getByTestId('message-assistant').querySelector('.chat-ai-mark')
    expect(mark?.querySelectorAll('svg')).toHaveLength(1)
    expect(screen.getByTestId('message-assistant').querySelector('.chat-ai-avatar')).toBeNull()
  })
})

describe('the thread across a design switch', () => {
  it('keeps an open thinking block and the scroll area mounted', async () => {
    const user = userEvent.setup()
    await renderThread('signal')
    const scroller = screen.getByTestId('chat-messages')
    const thinking = screen.getByTestId('thinking-section')
    await user.click(within(thinking).getByRole('button', { name: 'Thinking' }))
    setDesign('workbench')
    await waitFor(() => expect(document.documentElement.dataset.design).toBe('workbench'))
    expect(screen.getByTestId('chat-messages')).toBe(scroller)
    expect(screen.getByTestId('thinking-section')).toBe(thinking)
    expect(within(thinking).getByText('weighing the reply')).toBeInTheDocument()
  })
})

describe('thread helpers', () => {
  const m = (id: string, role: string, extra: Partial<UiMessage> = {}): UiMessage => ({
    id,
    role,
    content: id,
    displayContent: id,
    ...extra
  })

  it('groups only runs of two or more answers', () => {
    expect(
      threadBlocks([
        m('u', 'user'),
        m('w', 'assistant', { model: '⚠ Warning' }),
        m('a', 'assistant', { model: 'x' }),
        m('b', 'assistant', { model: 'y' }),
        m('u2', 'user'),
        m('c', 'assistant', { model: 'x' })
      ])
    ).toEqual([
      { kind: 'message', index: 0 },
      { kind: 'message', index: 1 },
      { kind: 'answers', indices: [2, 3] },
      { kind: 'message', index: 4 },
      { kind: 'message', index: 5 }
    ])
  })

  it('splits JSON into coloured runs that join back to the input', () => {
    const text = '{\n  "a": [1, true, null],\n  "b": "x"\n}'
    const tokens = tokenizeJson(text)
    expect(tokens.map((t) => t.text).join('')).toBe(text)
    expect(tokens.filter((t) => t.kind === 'key').map((t) => t.text)).toEqual(['"a"', '"b"'])
    expect(tokens.filter((t) => t.kind === 'string').map((t) => t.text)).toEqual(['"x"'])
    expect(tokens.filter((t) => t.kind === 'number').map((t) => t.text)).toEqual(['1'])
    expect(tokens.filter((t) => t.kind === 'keyword').map((t) => t.text)).toEqual(['true', 'null'])
  })
})

describe('the thread stylesheet', () => {
  const css = readFileSync(join(process.cwd(), 'src/renderer/src/components/chat/thread.css'), 'utf8')

  it('paints one thread in every design, with no per-design rule', () => {
    expect(css).not.toMatch(/data-design='(signal|workbench)'/)
  })

  it('shows every answer of a group: cards side by side from 780px, never one hidden', () => {
    expect(css).toMatch(/@container chat-thread \(min-width: 780px\) \{\s*\.chat-answers-list \{\s*grid-template-columns: repeat\(2, minmax\(0, 1fr\)\);/)
    expect(css).not.toMatch(/\.chat-answer[^-{]*\{[^}]*display:\s*none/)
  })
})
