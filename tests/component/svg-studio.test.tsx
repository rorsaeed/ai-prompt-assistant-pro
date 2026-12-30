import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { App } from '@/App'
import { useSnackbarStore } from '@/components/ui/Snackbar'
import { useConfigStore } from '@/stores/config'
import { useHistoryStore } from '@/stores/history'
import { usePromptStore } from '@/stores/prompts'
import { LAYOUT, useShellStore } from '@/stores/shell'
import { resetSvgStore, svgExportFileName, useSvgStore } from '@/stores/svg'
import { svgStageBackground } from '@/components/svg/SvgPreviewFrame'
import { resolveActiveTheme } from '@/theme/active-theme'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * Component tests for SVG Studio: every state of the screen, the generation
 * lifecycle including cancellation and errors, the reference-image flows, the
 * result card's actions and the whole export menu, plus the shell integration
 * (drop routing and Esc).
 *
 * The preview frame is a sandboxed cross-origin iframe, so the tests speak its
 * real `postMessage` protocol rather than reaching into it — `installFakeFrame`
 * below stands in for `svg-frame.html`.
 */

let bridge: MockBridgeState
/** The design every test below renders in; `describe.each` runs the file in both. */
let design: DesignStyle = 'signal'

function seedModels(): void {
  bridge.models = [
    {
      id: 'gemini-3-pro',
      name: 'gemini-3-pro',
      backends: [],
      supportsImage: true,
      supportsVideo: false,
      supportsAudio: false,
      supportsThinking: false,
      defaultBackend: null
    }
  ]
}

const RESULT_SVG = '<svg viewBox="0 0 10 10"><rect width="10" height="10"/></svg>'

function resetStores(): void {
  useConfigStore.setState({ config: null })
  resetSvgStore()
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
  useSnackbarStore.setState({ entries: [] })
  useShellStore.setState({
    selectedIndex: AppTabs.svgStudio,
    settingsCollapsed: true,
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
  bridge.config.api_provider = 'Google'
  bridge.config.providers['Google']!.api_key = 'goog-key'
  bridge.config.providers['Google']!.selected_models = ['gemini-3-pro']
  // The sidebar prunes `selected_models` against the provider's live list, so
  // the mock has to return the model the screen expects to find.
  bridge.models = [
    {
      id: 'gemini-3-pro',
      name: 'gemini-3-pro',
      backends: [],
      supportsImage: true,
      supportsVideo: false,
      supportsAudio: false,
      supportsThinking: false,
      defaultBackend: null
    }
  ]
  Object.defineProperty(window, 'innerWidth', { value: 1600, configurable: true })
  window.location.hash = '#/svg-studio'
})

async function renderStudio(): Promise<void> {
  bridge.config.design_style = design
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('svg-studio')).toBeInTheDocument())
  await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))
}

async function typePrompt(text: string): Promise<void> {
  const input = screen.getByTestId('svg-prompt-input')
  await act(async () => {
    fireEvent.change(input, { target: { value: text } })
  })
}

async function generate(prompt = 'a retro camera'): Promise<void> {
  await typePrompt(prompt)
  await act(async () => {
    fireEvent.click(screen.getByTestId('svg-send'))
  })
  await waitFor(() => expect(screen.getByTestId('svg-result-card')).toBeInTheDocument())
}

/**
 * Stands in for `svg-frame.html`: answers `apa-svg:render` with `ready` and the
 * two capture requests with whatever the test scripts, over the same
 * `postMessage` channel the real frame uses.
 */
function installFakeFrame(
  options: { png?: string; frames?: string[]; error?: string; silent?: boolean } = {}
): void {
  const frame = screen.getAllByTestId('svg-preview-frame')[0] as HTMLIFrameElement
  const win = frame.contentWindow
  if (win === null) throw new Error('no frame window')

  const reply = (message: Record<string, unknown>): void => {
    window.dispatchEvent(new MessageEvent('message', { data: message, source: win }))
  }

  win.addEventListener('message', (event: MessageEvent) => {
    const data = event.data as Record<string, unknown> | null
    if (data === null || typeof data !== 'object') return
    if (data['type'] === 'apa-svg:render') {
      reply({ type: 'apa-svg:ready' })
      return
    }
    if (options.silent === true) return
    if (options.error !== undefined) {
      reply({ type: 'apa-svg:error', id: data['id'], message: options.error })
      return
    }
    if (data['type'] === 'apa-svg:capture-png') {
      reply({ type: 'apa-svg:png', id: data['id'], data: options.png ?? 'UE5H' })
      return
    }
    if (data['type'] === 'apa-svg:capture-frames') {
      reply({ type: 'apa-svg:frames', id: data['id'], frames: options.frames ?? ['AA', 'BB'] })
    }
  })

  // The real frame announces itself as soon as its bootstrap runs.
  act(() => {
    reply({ type: 'apa-svg:boot' })
  })
}

async function openExportMenu(): Promise<void> {
  await act(async () => {
    fireEvent.click(screen.getByTestId('svg-export-menu'))
  })
  await waitFor(() => expect(screen.getByTestId('svg-export-png')).toBeInTheDocument())
}

// ══════════════════════════════════════════════════════════
// Screen states
// ══════════════════════════════════════════════════════════

describe.each(DESIGN_STYLES)('SVG Studio (%s)', (current) => {
  beforeEach(() => {
    design = current
  })

  describe('empty state', () => {
    it('opens on the documented copy, hint included', async () => {
      await renderStudio()
      expect(screen.getByText('Create vector art with AI')).toBeInTheDocument()
      expect(
        screen.getByText("Describe an object, icon, or scene and we'll render it as SVG")
      ).toBeInTheDocument()
      expect(
        screen.getByText('For best results, use a powerful model such as Gemini 3 Pro.')
      ).toBeInTheDocument()
    })

    it('uses a straight apostrophe and three ASCII periods, not typographic ones', async () => {
      await renderStudio()
      expect(screen.queryByText(/we’ll/)).not.toBeInTheDocument()
      expect(screen.getByTestId('svg-prompt-input')).toHaveAttribute(
        'placeholder',
        'Describe an object, icon, or scene...'
      )
    })

    it('shows no loading card during the very first generation (WIDGET-SPEC D1)', async () => {
      bridge.svgGenerateHangs = true
      await renderStudio()
      await typePrompt('a rocket')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(useSvgStore.getState().isGenerating).toBe(true))
      // The empty branch is chosen by `_results.isEmpty` alone, so the loading
      // card at `itemCount` is never built on the first run.
      expect(screen.queryByTestId('svg-loading-card')).not.toBeInTheDocument()
      expect(screen.getByText('Create vector art with AI')).toBeInTheDocument()
      expect(screen.getByTestId('svg-send')).toHaveAttribute('aria-label', 'Stop generation')
    })

    it('does show the loading card once a result exists', async () => {
      await renderStudio()
      await generate()
      bridge.svgGenerateHangs = true
      await typePrompt('another')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(screen.getByTestId('svg-loading-card')).toBeInTheDocument())
      expect(screen.getByText('Generating vector art...')).toBeInTheDocument()
      expect(screen.getByText('This may take a moment')).toBeInTheDocument()
    })
  })

  describe('composer', () => {
    it('lists the eight suggestions in order and sets the prompt on click', async () => {
      await renderStudio()
      const expected = [
        'Retro Camera',
        'Space Rocket',
        'Origami Bird',
        'Isometric House',
        'Cyberpunk Helmet',
        'Japanese Pagoda',
        'A glowing magical potion bottle',
        'A spinning futuristic space station'
      ]
      for (const label of expected) {
        expect(screen.getByTestId(`svg-suggestion-${label}`)).toBeInTheDocument()
      }
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-suggestion-Origami Bird'))
      })
      expect(screen.getByTestId('svg-prompt-input')).toHaveValue('Origami Bird')
    })

    it("arranges the composer as Signal's dock: mode on top, the model beside Generate SVG", async () => {
      await renderStudio()
      const before = (el: Element, other: Element): boolean =>
        (el.compareDocumentPosition(other) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0
      const editor = screen.getByTestId('svg-prompt-input')
      const model = screen.getByTestId('svg-provider-model')
      const send = screen.getByTestId('svg-send')
      expect(before(screen.getByTestId('svg-mode-static'), editor)).toBe(true)
      expect(before(editor, model)).toBe(true)
      expect(before(model, send)).toBe(true)
      // Every design: Signal's send text.
      expect(send).toHaveTextContent('Generate SVG')
      expect(send).toHaveAccessibleName('Generate SVG')
    })

    it('shows the provider and model, falling back to None', async () => {
      await renderStudio()
      expect(screen.getByTestId('svg-provider-model')).toHaveTextContent('Google: gemini-3-pro')

      cleanup()
      resetStores()
      bridge = installMockBridge()
      seedModels()
      bridge.config.api_provider = 'Google'
      bridge.config.providers['Google']!.api_key = 'goog-key'
      bridge.config.providers['Google']!.selected_models = []
      window.location.hash = '#/svg-studio'
      await renderStudio()
      expect(screen.getByTestId('svg-provider-model')).toHaveTextContent('Google: None')
    })

    it('names a provider by its label, never its stored id', async () => {
      bridge.config.api_provider = 'local_enhancer'
      bridge.config.providers['local_enhancer']!.selected_models = []
      await renderStudio()
      expect(screen.getByTestId('svg-provider-model')).toHaveTextContent('Built-in AI · Text: None')
    })

    it('starts on Static and switches to Animated', async () => {
      await renderStudio()
      expect(screen.getByTestId('svg-mode-static')).toHaveAttribute('aria-checked', 'true')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      expect(screen.getByTestId('svg-mode-animated')).toHaveAttribute('aria-checked', 'true')
      expect(useSvgStore.getState().isAnimated).toBe(true)
    })

    it('disables the chips, the attach button and the field while generating, but not the mode toggle', async () => {
      bridge.svgGenerateHangs = true
      await renderStudio()
      await typePrompt('x')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(useSvgStore.getState().isGenerating).toBe(true))

      expect(screen.getByTestId('svg-suggestion-Retro Camera')).toBeDisabled()
      expect(screen.getByTestId('svg-attach')).toBeDisabled()
      expect(screen.getByTestId('svg-prompt-input')).toBeDisabled()
      // Deliberately still enabled — that is what makes D4 reachable.
      expect(screen.getByTestId('svg-mode-animated')).toBeEnabled()
    })

    it('sends on Enter and inserts nothing on Shift+Enter', async () => {
      await renderStudio()
      await typePrompt('a pagoda')
      const input = screen.getByTestId('svg-prompt-input')
      await act(async () => {
        fireEvent.keyDown(input, { key: 'Enter', shiftKey: true })
      })
      expect(bridge.svgGenerateRequests).toHaveLength(0)

      await act(async () => {
        fireEvent.keyDown(input, { key: 'Enter' })
      })
      await waitFor(() => expect(bridge.svgGenerateRequests).toHaveLength(1))
    })
  })

  // ══════════════════════════════════════════════════════════
  // Guards
  // ══════════════════════════════════════════════════════════

  describe('generation guards', () => {
    it('does nothing at all with an empty prompt and no reference', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      expect(bridge.svgGenerateRequests).toHaveLength(0)
      expect(screen.queryByTestId('snackbar')).not.toBeInTheDocument()
    })

    it('refuses Google with no key anywhere', async () => {
      resetStores()
      bridge = installMockBridge()
      seedModels()
      bridge.config.api_provider = 'Google'
      bridge.config.providers['Google']!.api_key = null
      bridge.config.google_api_key = null
      bridge.config.providers['Google']!.selected_models = ['gemini-3-pro']
      window.location.hash = '#/svg-studio'
      await renderStudio()
      await typePrompt('x')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      expect(screen.getByTestId('snackbar')).toHaveTextContent(
        'Please set your Google API Key in Settings first.'
      )
      expect(bridge.svgGenerateRequests).toHaveLength(0)
    })

    it('accepts the legacy root Google key as the fallback', async () => {
      resetStores()
      bridge = installMockBridge()
      seedModels()
      bridge.config.api_provider = 'Google'
      bridge.config.providers['Google']!.api_key = null
      bridge.config.google_api_key = 'legacy'
      bridge.config.providers['Google']!.selected_models = ['gemini-3-pro']
      window.location.hash = '#/svg-studio'
      await renderStudio()
      await typePrompt('x')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(bridge.svgGenerateRequests).toHaveLength(1))
    })

    it('refuses when no model is selected', async () => {
      resetStores()
      bridge = installMockBridge()
      seedModels()
      bridge.config.api_provider = 'Google'
      bridge.config.providers['Google']!.api_key = 'k'
      bridge.config.providers['Google']!.selected_models = []
      window.location.hash = '#/svg-studio'
      await renderStudio()
      await typePrompt('x')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      expect(screen.getByTestId('snackbar')).toHaveTextContent(
        'Please select a model in the sidebar first.'
      )
    })
  })

  // ══════════════════════════════════════════════════════════
  // Lifecycle
  // ══════════════════════════════════════════════════════════

  describe('generation lifecycle', () => {
    it('sends the documented request and renders the result card', async () => {
      await renderStudio()
      await generate('a retro camera')

      expect(bridge.svgGenerateRequests[0]).toMatchObject({
        provider: 'Google',
        model: 'gemini-3-pro',
        prompt: 'a retro camera',
        isAnimated: false,
        referenceImagePath: null
      })
      expect(screen.getByTestId('svg-result-prompt')).toHaveTextContent('a retro camera')
      expect(screen.getByTestId('svg-result-card')).toHaveAttribute('data-animated', 'false')
      // Cleared on success (`:186`).
      expect(screen.getByTestId('svg-prompt-input')).toHaveValue('')
    })

    it('renders an animated result with its badge, play button and rounded frame', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate('a spinning station')

      const card = screen.getByTestId('svg-result-card')
      expect(card).toHaveAttribute('data-animated', 'true')
      expect(within(card).getByText('Animated')).toBeInTheDocument()
      expect(screen.getByTestId('svg-play-in-browser')).toBeInTheDocument()
      expect(bridge.svgGenerateRequests[0]).toMatchObject({ isAnimated: true })
    })

    it('has no play button on a static result', async () => {
      await renderStudio()
      await generate()
      expect(screen.queryByTestId('svg-play-in-browser')).not.toBeInTheDocument()
    })

    it('sends the model the image fallback prompt but stores "Image reference"', async () => {
      bridge.pickedImages = [{ path: 'C:/refs/cat.png', name: 'cat.png' }]
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-attach'))
      })
      await waitFor(() => expect(screen.getByTestId('svg-reference-tile')).toBeInTheDocument())

      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(screen.getByTestId('svg-result-card')).toBeInTheDocument())

      expect(bridge.svgGenerateRequests[0]).toMatchObject({
        prompt: 'Recreate this image as an SVG',
        referenceImagePath: 'C:/refs/cat.png'
      })
      expect(screen.getByTestId('svg-result-prompt')).toHaveTextContent('Image reference')
      // The reference is cleared on success (`:187-189`).
      expect(screen.queryByTestId('svg-reference-tile')).not.toBeInTheDocument()
    })

    it('reports a failure, adds no card, and keeps the prompt and reference', async () => {
      bridge.svgGenerateError = new Error('API Error: API key not valid')
      bridge.pickedImages = [{ path: 'C:/refs/cat.png', name: 'cat.png' }]
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-attach'))
      })
      await typePrompt('a rocket')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })

      await waitFor(() =>
        expect(screen.getByTestId('snackbar')).toHaveTextContent(
          'Failed to generate SVG: API Error: API key not valid'
        )
      )
      expect(screen.queryByTestId('svg-result-card')).not.toBeInTheDocument()
      expect(screen.getByTestId('svg-prompt-input')).toHaveValue('a rocket')
      expect(screen.getByTestId('svg-reference-tile')).toBeInTheDocument()
    })

    it('Stop cancels the real request and drops the run silently', async () => {
      bridge.svgGenerateHangs = true
      await renderStudio()
      await typePrompt('x')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(useSvgStore.getState().isGenerating).toBe(true))

      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(bridge.svgCancelledRuns).toHaveLength(1))
      expect(useSvgStore.getState().isGenerating).toBe(false)
      expect(screen.queryByTestId('svg-result-card')).not.toBeInTheDocument()
      // A cancelled run reports nothing (`:202-204`).
      expect(screen.queryByTestId('snackbar')).not.toBeInTheDocument()
    })

    it('discards a result that lands after Stop', async () => {
      let release: (() => void) | null = null
      bridge.svgGenerateRequests = []
      ;(window.api.svgGeneration.generate as unknown as { mockImplementation: (fn: unknown) => void })
        .mockImplementation(
          async () =>
            new Promise((resolve) => {
              release = () => resolve({ svgContent: RESULT_SVG })
            })
        )
      await renderStudio()
      await typePrompt('x')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(useSvgStore.getState().isGenerating).toBe(true))
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await act(async () => {
        release?.()
        await Promise.resolve()
      })
      expect(screen.queryByTestId('svg-result-card')).not.toBeInTheDocument()
    })

    it('reproduces D4: flipping the mode mid-flight retags the finished result', async () => {
      let release: ((value: { svgContent: string }) => void) | null = null
      ;(window.api.svgGeneration.generate as unknown as { mockImplementation: (fn: unknown) => void })
        .mockImplementation(
          async () =>
            new Promise((resolve) => {
              release = resolve as (value: { svgContent: string }) => void
            })
        )
      await renderStudio()
      await typePrompt('a camera')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(useSvgStore.getState().isGenerating).toBe(true))

      // Dispatched as Static…
      expect(useSvgStore.getState().isAnimated).toBe(false)
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await act(async () => {
        release?.({ svgContent: RESULT_SVG })
        await Promise.resolve()
      })

      // …but tagged Animated, because `_isAnimated` is read at completion.
      await waitFor(() =>
        expect(screen.getByTestId('svg-result-card')).toHaveAttribute('data-animated', 'true')
      )
    })

    it('appends results in insertion order and never de-duplicates', async () => {
      await renderStudio()
      await generate('first')
      await typePrompt('second')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(screen.getAllByTestId('svg-result-card')).toHaveLength(2))
      const prompts = screen.getAllByTestId('svg-result-prompt').map((el) => el.textContent)
      expect(prompts).toEqual(['first', 'second'])
    })

    it('jumps straight to the bottom after a result under reduced motion, with no scripted scroll', async () => {
      await renderStudio()
      await typePrompt('a retro camera')

      const queued: FrameRequestCallback[] = []
      const writes: { element: Element; value: number }[] = []
      const scrollTop = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollTop')
      Object.defineProperty(Element.prototype, 'scrollTop', {
        configurable: true,
        get: () => 0,
        set(this: Element, value: number) {
          writes.push({ element: this, value })
        }
      })
      Object.defineProperty(window, 'matchMedia', {
        configurable: true,
        writable: true,
        value: (query: string): MediaQueryList =>
          ({
            media: query,
            matches: query === '(prefers-reduced-motion: reduce)',
            addEventListener: (): void => {},
            removeEventListener: (): void => {}
          }) as unknown as MediaQueryList
      })
      const raf = vi.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
        queued.push(callback)
        return queued.length
      })
      try {
        await act(async () => {
          fireEvent.click(screen.getByTestId('svg-send'))
        })
        await waitFor(() => expect(screen.getByTestId('svg-result-card')).toBeInTheDocument())
        const list = screen.getByTestId('svg-result-card').closest('.studio-scroll')
        expect(list).not.toBeNull()

        // Run the frames one at a time, as the browser would, with real time stamps.
        for (let i = 0; i < 10 && queued.length > 0; i++) {
          const frame = queued.splice(0)
          act(() => {
            for (const callback of frame) callback(performance.now())
          })
        }

        // jsdom lays nothing out, so the target is the `+ 400` over-scroll alone.
        expect(writes.filter((w) => w.element === list).map((w) => w.value)).toEqual([400])
      } finally {
        raf.mockRestore()
        Reflect.deleteProperty(window, 'matchMedia')
        if (scrollTop !== undefined) Object.defineProperty(Element.prototype, 'scrollTop', scrollTop)
      }
    })
  })

  // ══════════════════════════════════════════════════════════
  // Reference image
  // ══════════════════════════════════════════════════════════

  describe('reference image', () => {
    it('attaches the first picked file and removes it again', async () => {
      bridge.pickedImages = [
        { path: 'C:/refs/a.png', name: 'a.png' },
        { path: 'C:/refs/b.png', name: 'b.png' }
      ]
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-attach'))
      })
      await waitFor(() => expect(screen.getByTestId('svg-reference-tile')).toBeInTheDocument())
      expect(useSvgStore.getState().referenceImagePath).toBe('C:/refs/a.png')
      expect(within(screen.getByTestId('svg-reference-tile')).getByText('Reference')).toBeInTheDocument()

      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-reference-remove'))
      })
      expect(screen.queryByTestId('svg-reference-tile')).not.toBeInTheDocument()
    })

    // WIDGET-SPEC D11 (a bare remove control with no pointer, hover or name) is no longer
    // reproduced: the reference is the studios' shared thumbnail, whose remove control is a
    // named button that stays usable during a run, as the original's always was.
    it('removes the reference with the shared thumbnail control, even while generating', async () => {
      bridge.pickedImages = [{ path: 'C:/refs/a.png', name: 'a.png' }]
      bridge.svgGenerateHangs = true
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-attach'))
      })
      await waitFor(() => expect(screen.getByTestId('svg-reference-remove')).toBeInTheDocument())
      const remove = screen.getByTestId('svg-reference-remove')
      expect(remove).toHaveAccessibleName('Remove reference image')
      expect(remove).toHaveClass('composer-thumb-remove')

      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(useSvgStore.getState().isGenerating).toBe(true))
      expect(screen.getByTestId('svg-reference-remove')).toBeEnabled()
    })

    it('does nothing when the picker is cancelled', async () => {
      bridge.pickedImages = []
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-attach'))
      })
      expect(screen.queryByTestId('svg-reference-tile')).not.toBeInTheDocument()
    })
  })

  // ══════════════════════════════════════════════════════════
  // Result card actions
  // ══════════════════════════════════════════════════════════

  describe('result card actions', () => {
    it('copies the SVG source with a 2-second snackbar', async () => {
      const writeText = vi.fn(async () => undefined)
      Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
      await renderStudio()
      await generate()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-copy'))
      })
      expect(writeText).toHaveBeenCalledWith(RESULT_SVG)
      expect(screen.getByTestId('snackbar')).toHaveTextContent('SVG code copied to clipboard')
      expect(useSnackbarStore.getState().entries[0]?.durationMs).toBe(2000)
    })

    it('saves the .svg under the documented filename shape', async () => {
      await renderStudio()
      await generate('A glowing magical potion bottle')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-download'))
      })
      await waitFor(() => expect(bridge.savedSvgExports).toHaveLength(1))
      const saved = bridge.savedSvgExports[0]!
      expect(saved.kind).toBe('svg')
      expect(saved.payload).toBe(RESULT_SVG)
      expect(saved.suggestedName).toMatch(/^svg_a_glowing_magical_potion_bottle_\d+\.svg$/)
      expect(screen.getByTestId('snackbar')).toHaveTextContent('SVG saved successfully.')
    })

    it('says nothing when the save dialog is cancelled', async () => {
      bridge.svgSavePath = null
      await renderStudio()
      await generate()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-download'))
      })
      await waitFor(() => expect(bridge.savedSvgExports).toHaveLength(1))
      expect(screen.queryByTestId('snackbar')).not.toBeInTheDocument()
    })

    it('opens an animated result in the system browser and reports a refusal', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate('spinner')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-play-in-browser'))
      })
      await waitFor(() => expect(bridge.svgOpenedInBrowser).toEqual([RESULT_SVG]))

      bridge.svgOpenInBrowserResult = false
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-play-in-browser'))
      })
      await waitFor(() =>
        expect(screen.getAllByTestId('snackbar').at(-1)).toHaveTextContent(
          'Could not open browser for animation preview.'
        )
      )
    })
  })

  // ══════════════════════════════════════════════════════════
  // Exports
  // ══════════════════════════════════════════════════════════

  describe('export menu', () => {
    it('offers PNG only for a static result', async () => {
      await renderStudio()
      await generate()
      await openExportMenu()
      expect(screen.getByTestId('svg-export-png')).toBeInTheDocument()
      expect(screen.queryByTestId('svg-export-gif')).not.toBeInTheDocument()
      expect(screen.queryByTestId('svg-export-apng')).not.toBeInTheDocument()
      expect(screen.queryByTestId('svg-export-mp4')).not.toBeInTheDocument()
      expect(screen.queryByTestId('svg-export-mov')).not.toBeInTheDocument()
    })

    it('offers all five for an animated result, with the documented copy', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate()
      await openExportMenu()
      expect(screen.getByText('Export as PNG')).toBeInTheDocument()
      expect(screen.getByText('Export as GIF')).toBeInTheDocument()
      expect(screen.getByText('Export as Animated PNG')).toBeInTheDocument()
      expect(screen.getByText('Export as MP4')).toBeInTheDocument()
      expect(screen.getByText('Near-lossless, universal')).toBeInTheDocument()
      expect(screen.getByText('Export as MOV')).toBeInTheDocument()
      expect(screen.getByText('Lossless, VLC / QuickTime')).toBeInTheDocument()
    })

    it('captures a PNG through the frame and saves it', async () => {
      await renderStudio()
      await generate('Retro Camera')
      installFakeFrame({ png: 'UE5HQllURVM=' })
      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-png'))
      })
      await waitFor(() => expect(bridge.savedSvgExports).toHaveLength(1))
      const saved = bridge.savedSvgExports[0]!
      expect(saved.kind).toBe('png')
      expect(saved.payload).toBe('UE5HQllURVM=')
      expect(saved.suggestedName).toMatch(/^svg_retro_camera_\d+\.png$/)
      expect(screen.getByTestId('snackbar')).toHaveTextContent('PNG saved successfully.')
    })

    it('captures 24 frames for GIF and APNG', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate('Space Rocket')
      installFakeFrame({ frames: ['AA', 'BB', 'CC'] })

      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-gif'))
      })
      await waitFor(() => expect(bridge.savedSvgExports).toHaveLength(1))
      expect(bridge.savedSvgExports[0]).toMatchObject({ kind: 'gif', payload: ['AA', 'BB', 'CC'] })
      expect(bridge.savedSvgExports[0]!.suggestedName).toMatch(/^svg_space_rocket_\d+\.gif$/)
      expect(screen.getByTestId('snackbar')).toHaveTextContent('GIF saved successfully.')

      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-apng'))
      })
      await waitFor(() => expect(bridge.savedSvgExports).toHaveLength(2))
      expect(bridge.savedSvgExports[1]).toMatchObject({ kind: 'apng' })
      // APNG saves with a `.png` extension, as the Dart's `_exportApng` does.
      expect(bridge.savedSvgExports[1]!.suggestedName).toMatch(/\.png$/)
      expect(screen.getAllByTestId('snackbar').at(-1)).toHaveTextContent('Animated PNG saved successfully.')
    })

    it('sends 30 fps to the MP4 and MOV exports with their own labels', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate('station')
      installFakeFrame({ frames: ['AA'] })

      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-mp4'))
      })
      await waitFor(() => expect(bridge.savedSvgExports).toHaveLength(1))
      expect(bridge.savedSvgExports[0]).toMatchObject({
        kind: 'mp4',
        payload: { frames: ['AA'], frameRate: 30 }
      })
      expect(screen.getByTestId('snackbar')).toHaveTextContent('MP4 saved successfully.')

      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-mov'))
      })
      await waitFor(() => expect(bridge.savedSvgExports).toHaveLength(2))
      expect(screen.getAllByTestId('snackbar').at(-1)).toHaveTextContent('MOV (Lossless) saved successfully.')
    })

    it('reports a capture error from the frame under the export label', async () => {
      await renderStudio()
      await generate()
      installFakeFrame({ error: 'No SVG found' })
      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-png'))
      })
      await waitFor(() =>
        expect(screen.getByTestId('snackbar')).toHaveTextContent('PNG export failed: No SVG found')
      )
      expect(bridge.savedSvgExports).toHaveLength(0)
    })

    it('reports "WebView not ready" when the frame never signalled ready', async () => {
      await renderStudio()
      await generate()
      // No `installFakeFrame`, so `_isReady` was never set.
      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-png'))
      })
      await waitFor(() =>
        expect(screen.getByTestId('snackbar')).toHaveTextContent(
          'PNG export failed: WebView not ready'
        )
      )
    })

    it('reports an empty frame list as "No frames returned from capture script"', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate()
      installFakeFrame({ frames: [] })
      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-gif'))
      })
      await waitFor(() =>
        expect(screen.getByTestId('snackbar')).toHaveTextContent(
          'GIF export failed: No frames returned from capture script'
        )
      )
    })

    // `_exportApng` sets `_exportType = 'APNG'` for the spinner (`:939`) but
    // reports `Animated PNG export failed:` (`:963`). One label was serving both.
    it('reports an APNG failure as "Animated PNG", not "APNG"', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate()
      installFakeFrame({ frames: [] })
      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-apng'))
      })
      await waitFor(() =>
        expect(screen.getByTestId('snackbar')).toHaveTextContent(
          'Animated PNG export failed: No frames returned from capture script'
        )
      )
    })

    // A palette change used to tear down the message listener and drop every
    // pending capture, so the frame's reply matched nothing, the promise never
    // settled, `runExport`'s `finally` never ran, and the export menu stayed
    // disabled for the life of the card.
    it('settles a capture that spans a theme change', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate()

      // A frame that stays silent until told otherwise, so the capture is still
      // in flight when the palette flips.
      const frame = screen.getAllByTestId('svg-preview-frame')[0] as HTMLIFrameElement
      const win = frame.contentWindow
      if (win === null) throw new Error('no frame window')
      const reply = (message: Record<string, unknown>): void => {
        window.dispatchEvent(new MessageEvent('message', { data: message, source: win }))
      }
      let pendingId: string | null = null
      win.addEventListener('message', (event: MessageEvent) => {
        const data = event.data as Record<string, unknown> | null
        if (data === null || typeof data !== 'object') return
        if (data['type'] === 'apa-svg:render') {
          reply({ type: 'apa-svg:ready' })
          return
        }
        if (data['type'] === 'apa-svg:capture-frames') pendingId = String(data['id'])
      })
      act(() => {
        reply({ type: 'apa-svg:boot' })
      })

      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-gif'))
      })
      await waitFor(() => expect(pendingId).not.toBeNull())

      // The theme flips mid-capture. jsdom has no `matchMedia`, so the resolved
      // mode is already dark — `light` is what actually changes the palette, and
      // with it the frame's resolved background.
      await act(async () => {
        await useConfigStore.getState().patch({ theme_mode: 'light' })
      })

      // The frame answers the original request; it must still settle.
      await act(async () => {
        reply({ type: 'apa-svg:frames', id: pendingId, frames: ['AA', 'BB'] })
      })

      await waitFor(() =>
        expect(screen.getByTestId('snackbar')).toHaveTextContent('GIF saved successfully.')
      )
      // The menu is usable again — `finally` ran.
      expect(screen.getByTestId('svg-export-menu')).not.toBeDisabled()
    })

    it('times out a capture the frame never answers', async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true })
      try {
        await renderStudio()
        await generate()
        installFakeFrame({ silent: true })
        await openExportMenu()
        await act(async () => {
          fireEvent.click(screen.getByTestId('svg-export-png'))
        })
        await act(async () => {
          await vi.advanceTimersByTimeAsync(6_500)
        })
        await waitFor(() =>
          expect(screen.getByTestId('snackbar')).toHaveTextContent(
            'PNG export failed: Capture timed out'
          )
        )
      } finally {
        vi.useRealTimers()
      }
    })

    it('swaps the export icon for a spinner and disables the menu while running', async () => {
      let release: ((value: string | null) => void) | null = null
      ;(window.api.svgGeneration.savePng as unknown as { mockImplementation: (fn: unknown) => void })
        .mockImplementation(
          async () =>
            new Promise((resolve) => {
              release = resolve as (value: string | null) => void
            })
        )
      await renderStudio()
      await generate()
      installFakeFrame({})
      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-png'))
      })
      await waitFor(() => expect(screen.getByTestId('svg-export-busy')).toBeInTheDocument())
      expect(screen.getByTestId('svg-export-menu')).toBeDisabled()
      expect(screen.getByTestId('svg-export-menu')).toHaveAttribute('title', 'Exporting PNG...')

      await act(async () => {
        release?.('/saved/x.png')
        await Promise.resolve()
      })
      await waitFor(() => expect(screen.queryByTestId('svg-export-busy')).not.toBeInTheDocument())
    })
  })

  // ══════════════════════════════════════════════════════════
  // Preview frame
  // ══════════════════════════════════════════════════════════

  describe('preview frame', () => {
    it('renders inside a cross-origin sandbox with no same-origin escape', async () => {
      await renderStudio()
      await generate()
      const frame = screen.getByTestId('svg-preview-frame')
      expect(frame.tagName).toBe('IFRAME')
      expect(frame).toHaveAttribute('sandbox', 'allow-scripts')
      expect(frame.getAttribute('sandbox')).not.toContain('allow-same-origin')
      expect(frame).toHaveAttribute('src', './svg-frame.html')
      expect(frame).toHaveAttribute('referrerpolicy', 'no-referrer')
    })

    it('holds an animated preview behind a spinner until the frame reports ready', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate()
      expect(screen.getByTestId('svg-preview-loading')).toBeInTheDocument()
      installFakeFrame({})
      await waitFor(() =>
        expect(screen.queryByTestId('svg-preview-loading')).not.toBeInTheDocument()
      )
    })

    // The static branch has a gate too: `SvgPicture.string`'s `placeholderBuilder`
    // (`:1098-1105`), a 48px ring at stroke 2. An earlier port dropped it on the
    // strength of calling it rare — rare is not absent.
    it('paints the design\'s checkerboard stage and reposts it when the design changes', async () => {
      await renderStudio()
      await generate()
      const frame = screen.getByTestId('svg-preview-frame') as HTMLIFrameElement
      const win = frame.contentWindow
      if (win === null) throw new Error('no frame window')
      const posted: string[] = []
      win.addEventListener('message', (event: MessageEvent) => {
        const data = event.data as Record<string, unknown> | null
        if (data !== null && typeof data === 'object' && data['type'] === 'apa-svg:render') {
          posted.push(String(data['background']))
          window.dispatchEvent(new MessageEvent('message', { data: { type: 'apa-svg:ready' }, source: win }))
        }
      })
      act(() => {
        window.dispatchEvent(new MessageEvent('message', { data: { type: 'apa-svg:boot' }, source: win }))
      })
      await waitFor(() => expect(posted.length).toBeGreaterThan(0))

      const other: DesignStyle = design === 'signal' ? 'workbench' : 'signal'
      const config = useConfigStore.getState().config
      if (config === null) throw new Error('no config')
      const expected = (style: DesignStyle): string =>
        svgStageBackground(resolveActiveTheme(style, 'dark', config.theme_name))
      // jsdom has no `matchMedia`, so the resolved mode is dark.
      expect(posted.at(-1)).toBe(expected(design))
      // One stage in every design: Signal's 18px checker, in each design's colours.
      expect(posted.at(-1)).toContain('repeating-conic-gradient(')
      expect(posted.at(-1)).toContain('18px 18px')

      await act(async () => {
        await useConfigStore.getState().patch({ design_style: other })
      })
      await waitFor(() => expect(document.documentElement.dataset.design).toBe(other))
      await waitFor(() => expect(posted.at(-1)).toBe(expected(other)))
      expect(expected(other)).not.toBe(expected(design))
    })

    it('settles a capture that spans a design change, then reposts the new stage', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-mode-animated'))
      })
      await generate()

      const frame = screen.getAllByTestId('svg-preview-frame')[0] as HTMLIFrameElement
      const win = frame.contentWindow
      if (win === null) throw new Error('no frame window')
      const reply = (message: Record<string, unknown>): void => {
        window.dispatchEvent(new MessageEvent('message', { data: message, source: win }))
      }
      let pendingId: string | null = null
      const posted: string[] = []
      win.addEventListener('message', (event: MessageEvent) => {
        const data = event.data as Record<string, unknown> | null
        if (data === null || typeof data !== 'object') return
        if (data['type'] === 'apa-svg:render') {
          posted.push(String(data['background']))
          reply({ type: 'apa-svg:ready' })
          return
        }
        if (data['type'] === 'apa-svg:capture-frames') pendingId = String(data['id'])
      })
      act(() => {
        reply({ type: 'apa-svg:boot' })
      })

      await openExportMenu()
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-export-gif'))
      })
      await waitFor(() => expect(pendingId).not.toBeNull())
      const beforeSwitch = posted.length

      const other: DesignStyle = design === 'signal' ? 'workbench' : 'signal'
      await act(async () => {
        await useConfigStore.getState().patch({ design_style: other })
      })
      await waitFor(() => expect(document.documentElement.dataset.design).toBe(other))
      // The new stage is owed but held back while the capture walks the frame.
      expect(posted.length).toBe(beforeSwitch)

      await act(async () => {
        reply({ type: 'apa-svg:frames', id: pendingId, frames: ['AA', 'BB'] })
      })
      await waitFor(() =>
        expect(screen.getByTestId('snackbar')).toHaveTextContent('GIF saved successfully.')
      )
      expect(screen.getByTestId('svg-export-menu')).not.toBeDisabled()
      // Released once the capture settled: the frame now paints the other design's stage.
      await waitFor(() => expect(posted.length).toBe(beforeSwitch + 1))
      const config = useConfigStore.getState().config
      if (config === null) throw new Error('no config')
      expect(posted.at(-1)).toBe(svgStageBackground(resolveActiveTheme(other, 'dark', config.theme_name)))
    })

    // The held-back render used to be released only by a matched reply, so a
    // capture that timed out left the frame painting the old design's stage.
    it('reposts the new stage when a capture that spans a design change times out', async () => {
      vi.useFakeTimers({ shouldAdvanceTime: true })
      try {
        await renderStudio()
        await generate()

        const frame = screen.getAllByTestId('svg-preview-frame')[0] as HTMLIFrameElement
        const win = frame.contentWindow
        if (win === null) throw new Error('no frame window')
        const reply = (message: Record<string, unknown>): void => {
          window.dispatchEvent(new MessageEvent('message', { data: message, source: win }))
        }
        let pendingId: string | null = null
        const posted: string[] = []
        // Answers renders, never answers a capture.
        win.addEventListener('message', (event: MessageEvent) => {
          const data = event.data as Record<string, unknown> | null
          if (data === null || typeof data !== 'object') return
          if (data['type'] === 'apa-svg:render') {
            posted.push(String(data['background']))
            reply({ type: 'apa-svg:ready' })
            return
          }
          if (data['type'] === 'apa-svg:capture-png') pendingId = String(data['id'])
        })
        act(() => {
          reply({ type: 'apa-svg:boot' })
        })

        await openExportMenu()
        await act(async () => {
          fireEvent.click(screen.getByTestId('svg-export-png'))
        })
        await waitFor(() => expect(pendingId).not.toBeNull())
        const beforeSwitch = posted.length

        const other: DesignStyle = design === 'signal' ? 'workbench' : 'signal'
        await act(async () => {
          await useConfigStore.getState().patch({ design_style: other })
        })
        await waitFor(() => expect(document.documentElement.dataset.design).toBe(other))
        expect(posted.length).toBe(beforeSwitch)

        await act(async () => {
          await vi.advanceTimersByTimeAsync(6_500)
        })
        await waitFor(() =>
          expect(screen.getByTestId('snackbar')).toHaveTextContent(
            'PNG export failed: Capture timed out'
          )
        )
        const config = useConfigStore.getState().config
        if (config === null) throw new Error('no config')
        await waitFor(() =>
          expect(posted.at(-1)).toBe(
            svgStageBackground(resolveActiveTheme(other, 'dark', config.theme_name))
          )
        )

        // A reply that arrives after its capture timed out changes nothing.
        const afterTimeout = posted.length
        await act(async () => {
          reply({ type: 'apa-svg:png', id: pendingId, data: 'UE5H' })
        })
        expect(posted.length).toBe(afterTimeout)
      } finally {
        vi.useRealTimers()
      }
    })

    it('holds a static preview behind the placeholder ring until the frame is ready', async () => {
      await renderStudio()
      await generate()
      const ring = screen.getByTestId('svg-preview-loading')
      expect(ring).toBeInTheDocument()
      expect(ring.firstElementChild).toHaveStyle({ width: '48px', height: '48px' })
      installFakeFrame({})
      await waitFor(() =>
        expect(screen.queryByTestId('svg-preview-loading')).not.toBeInTheDocument()
      )
    })
  })

  // ══════════════════════════════════════════════════════════
  // Shell integration
  // ══════════════════════════════════════════════════════════

  describe('shell integration', () => {
    function drop(files: { name: string }[]): void {
      const body = screen.getByTestId('page-body')
      const dataTransfer = {
        types: ['Files'],
        files: files.map((f) => new File(['x'], f.name)),
        items: []
      }
      fireEvent.drop(body, { dataTransfer })
    }

    it('routes a dropped image to the reference slot', async () => {
      await renderStudio()
      await act(async () => {
        drop([{ name: 'reference.png' }])
      })
      await waitFor(() =>
        expect(useSvgStore.getState().referenceImagePath).toBe('/dropped/reference.png')
      )
      expect(screen.getByTestId('svg-reference-tile')).toBeInTheDocument()
    })

    it('takes only the first image of a multi-file drop', async () => {
      await renderStudio()
      await act(async () => {
        drop([{ name: 'doc.txt' }, { name: 'first.png' }, { name: 'second.jpg' }])
      })
      await waitFor(() =>
        expect(useSvgStore.getState().referenceImagePath).toBe('/dropped/first.png')
      )
    })

    it('refuses a drop with no image and leaves the reference alone', async () => {
      await renderStudio()
      await act(async () => {
        drop([{ name: 'notes.txt' }])
      })
      expect(screen.getByTestId('snackbar')).toHaveTextContent(
        'Drop an image file to use it as the SVG reference.'
      )
      expect(useSvgStore.getState().referenceImagePath).toBeNull()
    })

    // The composer draws its own drop target, as Image and Video Studio's do, and the
    // shell's overlay steps aside for it (page-drop.ts).
    it('shows the SVG drop copy on the composer', async () => {
      await renderStudio()
      const body = screen.getByTestId('page-body')
      await act(async () => {
        fireEvent.dragEnter(body, { dataTransfer: { types: ['Files'] } })
      })
      expect(screen.getByTestId('svg-drop-layer')).toHaveTextContent(
        'Drop a reference image for SVG generation'
      )
      expect(screen.getByTestId('svg-composer')).toHaveAttribute('data-drop-active', 'true')
      expect(screen.queryByTestId('shell-drop-overlay')).not.toBeInTheDocument()
    })

    it('cancels on Esc while generating, and only then', async () => {
      await renderStudio()
      await act(async () => {
        fireEvent.keyDown(window, { key: 'Escape' })
      })
      expect(bridge.svgCancelledRuns).toHaveLength(0)

      bridge.svgGenerateHangs = true
      await typePrompt('x')
      await act(async () => {
        fireEvent.click(screen.getByTestId('svg-send'))
      })
      await waitFor(() => expect(useSvgStore.getState().isGenerating).toBe(true))
      await act(async () => {
        fireEvent.keyDown(window, { key: 'Escape' })
      })
      await waitFor(() => expect(bridge.svgCancelledRuns).toHaveLength(1))
    })

    it('comes back after Chat and a release-only tab', async () => {
      await renderStudio()
      const user = userEvent.setup()
      await user.click(screen.getByTestId('nav-tab-1'))
      await waitFor(() => expect(screen.getByTestId('chat-screen')).toBeInTheDocument())
      await user.click(screen.getByTestId('nav-tab-2'))
      await waitFor(() => expect(screen.getByTestId('release-only')).toBeInTheDocument())
      await user.click(screen.getByTestId(`nav-tab-${AppTabs.svgStudio}`))
      await waitFor(() => expect(screen.getByTestId('svg-studio')).toBeInTheDocument())
    })

    it('keeps the results across a tab switch, as wantKeepAlive does', async () => {
      await renderStudio()
      await generate('kept')
      const user = userEvent.setup()
      await user.click(screen.getByTestId('nav-tab-1'))
      await waitFor(() => expect(screen.getByTestId('chat-screen')).toBeInTheDocument())
      await user.click(screen.getByTestId(`nav-tab-${AppTabs.svgStudio}`))
      await waitFor(() => expect(screen.getByTestId('svg-result-card')).toBeInTheDocument())
      expect(screen.getByTestId('svg-result-prompt')).toHaveTextContent('kept')
    })
  })
})

describe('svgExportFileName', () => {
  it('replaces each non-alphanumeric character with its own underscore', () => {
    expect(svgExportFileName('Provider / Model', 'svg', 42)).toBe('svg_provider___model_42.svg')
  })

  it('lower-cases after the replace and applies no length cap', () => {
    const long = 'A'.repeat(300)
    expect(svgExportFileName(long, 'png', 1)).toBe(`svg_${'a'.repeat(300)}_1.png`)
  })
})
