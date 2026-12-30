import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import type { UniversalPromptData } from '@shared/models'
import { App } from '@/App'
import { useSnackbarStore } from '@/components/ui/Snackbar'
import { useChatStore } from '@/stores/chat'
import { useConfigStore } from '@/stores/config'
import { useHistoryStore } from '@/stores/history'
import { usePromptStore } from '@/stores/prompts'
import { useShellStore, LAYOUT } from '@/stores/shell'
import { DESIGN_STYLES, type DesignStyle } from '@/theme/design'
import { columnsAt, HOME_LAYOUT, launchColumnsAt } from '@/theme/layout'

/** New Chat and the seven tabs after Chat, in the navigation's order. */
const LAUNCH_TILE_COUNT = 8
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * Component tests for the Home dashboard: every section, both data states,
 * every navigation action, the two prompt handoffs, the clipboard action, the
 * shuffle, and the responsive column counts.
 *
 * Home is reached through the real `App`, so these also prove the route swap
 * replaced the placeholder.
 *
 * Every test runs in both designs and expects the same page in both: Home is the original
 * page from branch `main` in every design. The paddings, the content cap and
 * the column counts it measures with are `HOME_LAYOUT`.
 */

let bridge: MockBridgeState
/** The design the current run renders in (set by the `describe.each` below). */
let design: DesignStyle = 'signal'

/** The content column's width at a scroll-container `width`: less the padding, capped. */
function contentWidthAt(width: number): number {
  const home = HOME_LAYOUT
  const inline = width < home.compactBelow ? home.padding.inlineCompact : home.padding.inline
  return Math.min(width - 2 * inline, home.maxWidth)
}

/** A collection of one prompt. */
function collectionOf(title: string, prompt: string): UniversalPromptData {
  return {
    title: 'Fixture',
    description: '',
    totalPrompts: 1,
    groups: {
      Creative: [{ title, description: null, prompt, images: [], originalCategory: null, author: null, sourceUrl: null }]
    }
  }
}

function resetStores(): void {
  useConfigStore.setState({ config: null })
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
  usePromptStore.setState({ initialized: false, allPrompts: {} })
  // Snackbars live 2 s; without this a message from the previous test is still
  // on screen when the next one queries for one.
  useSnackbarStore.setState({ entries: [] })
  useShellStore.setState({
    selectedIndex: AppTabs.home,
    settingsCollapsed: false,
    settingsWidth: LAYOUT.sidebarWidth,
    historyVisible: true,
    historyWidth: LAYOUT.historyPanelWidth,
    layoutSeeded: false,
    narrowHistoryOpen: false,
    narrowSettingsOpen: false
  })
}

function setViewport(width: number): void {
  Object.defineProperty(window, 'innerWidth', { value: width, configurable: true })
  window.dispatchEvent(new Event('resize'))
}

/**
 * jsdom lays nothing out, so the `LayoutBuilder` breakpoints have no natural
 * width to read. This pins what `offsetWidth` reports for the two measured
 * elements, which is exactly the input the real ResizeObserver would supply.
 */
function stubMeasuredWidth(width: number): void {
  Object.defineProperty(HTMLElement.prototype, 'offsetWidth', {
    configurable: true,
    get(this: HTMLElement) {
      const testId = this.getAttribute('data-testid')
      if (testId === 'home-scroll') return width
      // The content column: the outer width less its padding, capped (HOME_LAYOUT).
      if (this.className.includes('mx-auto')) return contentWidthAt(width)
      return 0
    }
  })
}

beforeEach(() => {
  resetStores()
  bridge = installMockBridge()
  setViewport(1600)
  stubMeasuredWidth(1200)
  window.location.hash = '#/'
})

async function renderHome(): Promise<void> {
  bridge.config.design_style = design
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('home-dashboard')).toBeInTheDocument())
  await waitFor(() => expect(document.documentElement.dataset.design).toBe(design))
}

/** A quick-launch tile's title. Under it a tile may say what its tool rests on now. */
function launchTitle(tile: HTMLElement): string | null | undefined {
  return tile.querySelector('.home-tile-title')?.textContent
}

/** Home's data load is async; wait until it has replaced the pending value. */
async function seededExamples(): Promise<void> {
  await waitFor(() =>
    expect(screen.getAllByTestId('home-example-card').length).toBeGreaterThan(0)
  )
}

describe.each(DESIGN_STYLES)('Home (%s)', (current) => {
  beforeEach(() => {
    design = current
  })

  describe('sections', () => {
    it('renders every dashboard section with its exact headings', async () => {
      await renderHome()
      expect(screen.getByRole('heading', { name: 'AI Prompt Writer' })).toBeInTheDocument()
      expect(
        screen.getByText('Write, analyze and improve prompts for image and video models')
      ).toBeInTheDocument()
      expect(screen.getByTestId('home-new-conversation')).toHaveTextContent('New Conversation')
      expect(screen.getByTestId('home-quick-launch')).toBeInTheDocument()
      expect(screen.getByTestId('home-featured')).toBeInTheDocument()
      expect(screen.getByRole('heading', { name: 'Recent Sessions' })).toBeInTheDocument()
      expect(screen.getByRole('heading', { name: 'Capabilities' })).toBeInTheDocument()
      expect(screen.getByRole('heading', { name: 'Creative Examples' })).toBeInTheDocument()
      expect(screen.getByTestId('home-background')).toBeInTheDocument()
    })

    it('lists the eight quick-launch tiles in order', async () => {
      await renderHome()
      const tiles = within(screen.getByTestId('home-quick-launch')).getAllByTestId(
        'home-launch-tile'
      )
      expect(tiles.map(launchTitle)).toEqual([
        'New Chat',
        'Studio',
        'Song Storyboard',
        'Video Storyboard',
        'SVG Studio',
        'PromptFill',
        'Prompts',
        'Bulk Analysis'
      ])
    })

    it('lists the capability cards with their exact copy', async () => {
      await renderHome()
      const cards = within(screen.getByTestId('home-capabilities')).getAllByTestId(
        'home-capability-card'
      )
      expect(cards).toHaveLength(5)
      expect(cards[0]).toHaveTextContent('Chat')
      expect(cards[0]).toHaveTextContent(
        'Write prompts with several models side by side, from words, images and videos.'
      )
      expect(cards[2]).toHaveTextContent('Prompts')
      expect(cards[4]).toHaveTextContent('Built-in AI · Text')
      expect(cards[4]).toHaveTextContent(
        'The app’s own offline model: prompt enhancement with auto mode detection for image and video.'
      )
    })
  })

  describe('data states', () => {
    it('shows the empty Recent Sessions message when there is no history', async () => {
      await renderHome()
      expect(await screen.findByTestId('home-recent-empty')).toHaveTextContent(
        'Your recent conversations will appear here.'
      )
    })

    it('lists the chats in Recent Sessions, the newest first', async () => {
      const now = Date.now()
      bridge.conversations = [
        { id: 'c1', folderId: null, title: 'A chat', createdAt: 0, modifiedAt: now - 5 * 60_000, pinned: false },
        { id: 'c2', folderId: null, title: 'An older chat', createdAt: 0, modifiedAt: now - 3 * 86_400_000, pinned: false }
      ]

      await renderHome()
      const tiles = await screen.findAllByTestId('home-recent-tile')
      expect(tiles).toHaveLength(2)
      expect(tiles[0]).toHaveTextContent('A chat')
      expect(tiles[0]).toHaveTextContent('Chat · 5 min ago')
      expect(tiles[1]).toHaveTextContent('An older chat')
      expect(tiles[1]).toHaveTextContent('Chat · 3 days ago')
      expect(screen.queryByTestId('home-recent-empty')).toBeNull()
    })

    it('renders the fallback examples while the load is still in flight', async () => {
      let release: (() => void) | undefined
      bridge.conversationsListGate = new Promise<void>((resolve) => {
        release = resolve
      })

      await renderHome()
      const cards = screen.getAllByTestId('home-example-card')
      expect(cards).toHaveLength(3)
      expect(screen.getAllByText('Liquid Motion Abstract').length).toBeGreaterThan(0)
      release?.()
    })

    it('keeps the fallback examples and an empty Recent list when the load fails', async () => {
      bridge.universalPromptsError = new Error('asset missing')
      bridge.conversations = [
        { id: 'c1', folderId: null, title: 'Never shown', createdAt: 0, modifiedAt: 1, pinned: false }
      ]

      await renderHome()
      expect(screen.getAllByTestId('home-example-card')).toHaveLength(3)
      expect(screen.getAllByText('Cinematic Drift').length).toBeGreaterThan(0)
      expect(screen.getByTestId('home-recent-empty')).toBeInTheDocument()
      expect(screen.queryByText('Never shown')).toBeNull()
    })

    it('draws examples from the universal catalog', async () => {
      bridge.universalData = collectionOf('Universal Example', 'Create a cinematic product mockup.')
      await renderHome()
      await waitFor(() =>
        expect(screen.getAllByText('Universal Example').length).toBeGreaterThan(0)
      )
      // The pill upper-cases the category for display only.
      expect(screen.getAllByText('Creative').length).toBeGreaterThan(0)
    })
  })

  describe('navigation', () => {
    it('starts a new conversation and switches to Chat', async () => {
      const user = userEvent.setup()
      useChatStore.setState({
        messages: [{ id: 'm1', role: 'user', content: 'hello', displayContent: 'hello' }]
      })
      await renderHome()

      await user.click(screen.getByTestId('home-new-conversation'))
      expect(await screen.findByTestId('chat-screen')).toBeInTheDocument()
      expect(useChatStore.getState().messages).toEqual([])
    })

    it('quick launch Bulk Analysis reaches the real screen', async () => {
      const user = userEvent.setup()
      await renderHome()

      const tile = within(screen.getByTestId('home-quick-launch'))
        .getAllByTestId('home-launch-tile')
        .find((t) => launchTitle(t) === 'Bulk Analysis')
      await user.click(tile as HTMLElement)

      expect(await screen.findByTestId('bulk-analysis-screen')).toBeInTheDocument()
      expect(screen.queryByTestId('tab-placeholder')).toBeNull()
    })

    it('quick launch Prompts reaches the real prompt libraries screen', async () => {
      const user = userEvent.setup()
      await renderHome()
      const tile = within(screen.getByTestId('home-quick-launch'))
        .getAllByTestId('home-launch-tile')
        .find((item) => launchTitle(item) === 'Prompts')
      await user.click(tile as HTMLElement)
      expect(await screen.findByTestId('libraries-screen')).toBeInTheDocument()
      expect(screen.queryByTestId('tab-placeholder')).toBeNull()
    })

    it('quick launch of a release-only tab reaches its message', async () => {
      const user = userEvent.setup()
      await renderHome()
      const tile = within(screen.getByTestId('home-quick-launch'))
        .getAllByTestId('home-launch-tile')
        .find((t) => launchTitle(t) === 'Song Storyboard')
      await user.click(tile as HTMLElement)
      expect(await screen.findByTestId('release-only')).toBeInTheDocument()
    })

    it('quick launch New Chat goes to the real Chat screen', async () => {
      const user = userEvent.setup()
      await renderHome()
      const tile = within(screen.getByTestId('home-quick-launch'))
        .getAllByTestId('home-launch-tile')
        .find((t) => launchTitle(t) === 'New Chat')
      await user.click(tile as HTMLElement)
      expect(await screen.findByTestId('chat-screen')).toBeInTheDocument()
    })

    it('capability cards navigate, and Local Enhancer goes to Chat', async () => {
      const user = userEvent.setup()
      await renderHome()
      const cards = within(screen.getByTestId('home-capabilities')).getAllByTestId(
        'home-capability-card'
      )

      await user.click(cards[1] as HTMLElement)
      expect(await screen.findByTestId('svg-studio')).toBeInTheDocument()

      await user.click(screen.getByTestId(`nav-tab-${AppTabs.home}`))
      await screen.findByTestId('home-dashboard')
      const again = within(screen.getByTestId('home-capabilities')).getAllByTestId(
        'home-capability-card'
      )
      await user.click(again[4] as HTMLElement)
      expect(await screen.findByTestId('chat-screen')).toBeInTheDocument()
    })

    it('View All opens Chat', async () => {
      const user = userEvent.setup()
      await renderHome()
      await user.click(screen.getByTestId('home-view-all'))
      expect(await screen.findByTestId('chat-screen')).toBeInTheDocument()
    })

    it('opens a recent chat into the Chat screen', async () => {
      const user = userEvent.setup()
      bridge.conversations = [
        { id: 'c1', folderId: null, title: 'Loaded chat', createdAt: 0, modifiedAt: 10, pinned: false }
      ]
      bridge.messagesById['c1'] = [
        { id: 'm1', role: 'user', content: 'from history', displayContent: 'from history' }
      ]

      await renderHome()
      await user.click(await screen.findByTestId('home-recent-tile'))

      expect(await screen.findByTestId('chat-screen')).toBeInTheDocument()
      await waitFor(() => expect(useChatStore.getState().currentChatId).toBe('c1'))
      expect(useChatStore.getState().messages[0]?.content).toBe('from history')
    })

  })

  describe('prompt actions', () => {

    it('quotes the featured prompt with whitespace collapsed', async () => {
      bridge.universalData = collectionOf('Spaced', '  spaced   out\n prompt ')
      await renderHome()
      await waitFor(() => expect(screen.getAllByTestId('home-example-card')).toHaveLength(1))
      expect(screen.getByTestId('home-featured')).toHaveTextContent('"spaced out prompt"')
    })

    it('copies an example prompt to the clipboard and reports it', async () => {
      // `userEvent.setup()` installs its own clipboard stub, so the spy has to go
      // in after it or it gets replaced.
      const user = userEvent.setup()
      const writeText = vi.fn(async () => undefined)
      Object.defineProperty(navigator, 'clipboard', {
        value: { writeText },
        configurable: true
      })
      bridge.universalData = collectionOf('Dashboard', 'Create a luminous dashboard concept image.')

      await renderHome()
      await waitFor(() => expect(screen.getAllByTestId('home-example-card')).toHaveLength(1))
      await user.click(screen.getAllByTestId('home-example-copy')[0] as HTMLElement)

      expect(writeText).toHaveBeenCalledWith('Create a luminous dashboard concept image.')
      expect(screen.getByTestId('snackbar')).toHaveTextContent('Prompt copied to clipboard.')
    })

    it('shuffling reorders the carousel without changing its contents', async () => {
      const user = userEvent.setup()
      bridge.universalData = {
        title: 't',
        description: '',
        totalPrompts: 0,
        // Eight examples, so the carousel's take(10) shows all of them and the
        // multiset assertion below is about ordering alone.
        groups: Object.fromEntries(
          ['A', 'B'].map((group) => [
            group,
            Array.from({ length: 4 }, (_, i) => ({
              title: `${group}${i}`,
              description: null,
              prompt: `prompt ${group}${i}`,
              images: [],
              originalCategory: null,
              author: null,
              sourceUrl: null
            }))
          ])
        )
      }

      await renderHome()
      await waitFor(() => expect(screen.getAllByTestId('home-example-card')).toHaveLength(8))
      const titlesOf = (): string[] =>
        screen
          .getAllByTestId('home-example-card')
          .map((card) => card.textContent?.slice(0, 40) ?? '')

      const before = titlesOf()
      let after = before
      // The seed advances by one per press; press until the order changes so the
      // assertion does not depend on a particular seed.
      for (let attempt = 0; attempt < 12 && after.join('|') === before.join('|'); attempt++) {
        await user.click(screen.getByTestId('home-shuffle'))
        after = titlesOf()
      }
      expect(after.join('|')).not.toBe(before.join('|'))
      expect([...after].sort()).toEqual([...before].sort())
    })

    it('caps the carousel at ten cards', async () => {
      bridge.universalData = {
        title: 't',
        description: '',
        totalPrompts: 0,
        groups: Object.fromEntries(
          ['A', 'B', 'C', 'D', 'E'].map((group) => [
            group,
            Array.from({ length: 4 }, (_, i) => ({
              title: `${group}${i}`,
              description: null,
              prompt: `prompt ${group}${i}`,
              images: [],
              originalCategory: null,
              author: null,
              sourceUrl: null
            }))
          ])
        )
      }
      await renderHome()
      await waitFor(() => expect(screen.getAllByTestId('home-example-card')).toHaveLength(10))
    })
  })

  describe('responsive layout', () => {
    it.each([1600, 1240, 1000, 800, 700, 600])(
      'at %ipx takes its quick-launch and capability columns from the layout table',
      async (width) => {
        stubMeasuredWidth(width)
        setViewport(width)
        await renderHome()
        const content = contentWidthAt(width)
        expect(screen.getByTestId('home-quick-launch')).toHaveAttribute(
          'data-columns',
          String(launchColumnsAt(HOME_LAYOUT, content, LAUNCH_TILE_COUNT))
        )
        expect(screen.getByTestId('home-capabilities')).toHaveAttribute(
          'data-columns',
          String(columnsAt(HOME_LAYOUT.capabilityColumns, content))
        )
      }
    )

    // The original's grids (main): the tiles on one full row from 1220px of content (one
    // column per tile: home_dashboard_screen.dart:455-460; eight since Song Storyboard
    // tile), then 4 / 3 / 2 at 920 / 620px; capabilities 4 / 2 / 1 at 1100 / 720px — the same
    // in every design.
    it.each([
      [1600, '8', '4'],
      [1240, '4', '4'],
      [1000, '4', '2'],
      [800, '3', '2'],
      [600, '2', '1']
    ])('lays out the original grids at %ipx in every design', async (width, launch, capabilities) => {
      stubMeasuredWidth(width)
      setViewport(width)
      await renderHome()
      expect(screen.getByTestId('home-quick-launch')).toHaveAttribute('data-columns', launch)
      expect(screen.getByTestId('home-capabilities')).toHaveAttribute('data-columns', capabilities)
    })

    it('fills the wide quick-launch row exactly: one column per tile, no empty slot', async () => {
      stubMeasuredWidth(1600)
      setViewport(1600)
      await renderHome()
      const grid = screen.getByTestId('home-quick-launch')
      const tiles = within(grid).getAllByTestId('home-launch-tile')
      expect(tiles).toHaveLength(LAUNCH_TILE_COUNT)
      expect(grid).toHaveAttribute('data-columns', String(tiles.length))
      expect(grid).toHaveStyle({ gridTemplateColumns: `repeat(${tiles.length}, minmax(0, 1fr))` })
      // The rule follows the tiles, whatever their number.
      expect(launchColumnsAt(HOME_LAYOUT, 1220, 9)).toBe(9)
      expect(launchColumnsAt(HOME_LAYOUT, 1219, 9)).toBe(4)
    })

    it("sizes the grids' rows as the original does", async () => {
      await renderHome()
      expect(screen.getByTestId('home-quick-launch')).toHaveStyle({ gridAutoRows: '142px' })
      expect(screen.getByTestId('home-capabilities')).toHaveStyle({ gridAutoRows: '176px' })
    })

    it('caps the content column at the original 1360px', async () => {
      await renderHome()
      const column = screen.getByTestId('home-scroll').firstElementChild
      expect(HOME_LAYOUT.maxWidth).toBe(1360)
      expect(column).toHaveStyle({ maxWidth: '1360px' })
    })

    it('pads at the compact inline padding below the compact width', async () => {
      const home = HOME_LAYOUT
      stubMeasuredWidth(home.compactBelow - 120)
      setViewport(home.compactBelow - 120)
      await renderHome()
      expect(screen.getByTestId('home-scroll')).toHaveStyle({
        padding: `${home.padding.blockStart}px ${home.padding.inlineCompact}px ${home.padding.blockEnd}px`
      })
    })

    it('pads at the full inline padding at the compact width and above', async () => {
      const home = HOME_LAYOUT
      stubMeasuredWidth(home.compactBelow + 80)
      setViewport(home.compactBelow + 80)
      await renderHome()
      expect(screen.getByTestId('home-scroll')).toHaveStyle({
        padding: `${home.padding.blockStart}px ${home.padding.inline}px ${home.padding.blockEnd}px`
      })
    })
  })

  describe('arrangement', () => {
    /** True when `a` comes before `b` in document order. */
    const precedes = (a: Element, b: Element): boolean =>
      (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0

    it.each([1400, 800])(
      "keeps the original's order in every design: hero, tiles, Featured, Recent, Capabilities, Examples (%ipx)",
      async (width) => {
        stubMeasuredWidth(width)
        setViewport(width)
        await renderHome()
        const order = [
          screen.getByTestId('home-hero-badge'),
          screen.getByTestId('home-quick-launch'),
          screen.getByTestId('home-featured'),
          screen.getByTestId('home-recent'),
          screen.getByTestId('home-capabilities'),
          screen.getByTestId('home-examples-scroller')
        ]
        for (let i = 1; i < order.length; i++) {
          const before = order[i - 1]
          const after = order[i]
          if (before === undefined || after === undefined) throw new Error('missing section')
          expect(precedes(before, after)).toBe(true)
        }
      }
    )

    it.each([
      [1400, 'beside'],
      [HOME_LAYOUT.compactBelow - 120, 'stacked']
    ] as const)('sets Featured and Recent at %ipx: %s', async (width, arrangement) => {
      stubMeasuredWidth(width)
      setViewport(width)
      await renderHome()
      const featured = screen.getByTestId('home-featured').closest('.min-w-0')
      const recent = screen.getByTestId('home-recent').closest('.min-w-0')
      if (!(featured instanceof HTMLElement) || !(recent instanceof HTMLElement)) {
        throw new Error('missing panel wrapper')
      }
      const row = featured.parentElement
      expect(recent.parentElement).toBe(row)
      if (arrangement === 'beside') {
        expect(row).toHaveClass('items-start')
        expect(row).not.toHaveClass('flex-col')
        expect(featured.style.flex).not.toBe('')
        expect(recent.style.flex).not.toBe('')
      } else {
        expect(row).toHaveClass('flex-col')
        expect(row).not.toHaveClass('items-start')
        expect(featured.style.flex).toBe('')
        expect(recent.style.flex).toBe('')
      }
    })

    it('draws the hero badge with its glyph above the gradient title', async () => {
      await renderHome()
      const badge = screen.getByTestId('home-hero-badge')
      expect(badge).toHaveClass('home-hero-badge')
      expect(badge).toHaveAttribute('aria-hidden', 'true')
      expect(badge.querySelector('svg')).toHaveAttribute('width', '42')
      const title = screen.getByRole('heading', { level: 1, name: 'AI Prompt Writer' })
      expect(title).toHaveClass('home-title')
      expect(precedes(badge, title)).toBe(true)
    })

    it('heads its sections, with the tab shortcut hint in every design', async () => {
      await renderHome()
      // The prototypes' time-of-day greeting is a feature the app does not have (FOLLOWUPS).
      expect(screen.queryByText(/^Good (morning|afternoon|evening)$/)).toBeNull()
      expect(screen.getByRole('heading', { name: 'Featured Prompt' })).toBeInTheDocument()
      expect(screen.getByRole('heading', { name: 'Quick Launch' })).toBeInTheDocument()
      // Workbench alone showed this hint before; every design carries it now.
      expect(screen.getByText('Ctrl+1…9 switches tabs from anywhere')).toBeInTheDocument()
      const region = screen.getByRole('region', { name: 'Quick Launch' })
      expect(within(region).getAllByTestId('home-launch-tile')).toHaveLength(LAUNCH_TILE_COUNT)
    })

    it('hands each tile and capability its feature hue as data', async () => {
      await renderHome()
      const tiles = screen.getAllByTestId('home-launch-tile')
      expect(tiles).toHaveLength(LAUNCH_TILE_COUNT)
      const hues = tiles.map((tile) => tile.style.getPropertyValue('--home-hue'))
      expect(hues.every((hue) => hue !== '')).toBe(true)
      expect(new Set(hues).size).toBe(LAUNCH_TILE_COUNT)
      const cards = screen.getAllByTestId('home-capability-card')
      expect(cards).toHaveLength(5)
      for (const card of cards) {
        expect(card.style.getPropertyValue('--home-hue')).not.toBe('')
      }
      // Capabilities repeat the tiles' hues and add the Local Enhancer's own.
      expect(new Set(cards.map((card) => card.style.getPropertyValue('--home-hue'))).size).toBe(5)
    })

    it('draws the glyphs in their hue at the original sizes, on glass cards', async () => {
      await renderHome()
      for (const tile of screen.getAllByTestId('home-launch-tile')) {
        expect(tile).toHaveClass('home-card')
        const glyph = tile.querySelector('.home-glyph')
        expect(glyph?.querySelector('svg')).toHaveAttribute('width', '38')
      }
      for (const card of screen.getAllByTestId('home-capability-card')) {
        expect(card).toHaveClass('home-card')
        expect(card.querySelector('.home-glyph svg')).toHaveAttribute('width', '30')
      }
      await seededExamples()
      for (const card of screen.getAllByTestId('home-example-card')) {
        expect(card).toHaveClass('home-card')
        expect(card.style.getPropertyValue('--home-hue')).not.toBe('')
      }
    })

    it('leads each recent session with a bar and a glyph in its kind hue', async () => {
      bridge.conversations = [
        { id: 'c1', folderId: null, title: 'A chat', createdAt: 0, modifiedAt: Date.now() - 60_000, pinned: false }
      ]
      await renderHome()
      const rows = await screen.findAllByTestId('home-recent-tile')
      expect(rows).toHaveLength(1)
      const hues = rows.map((row) => row.style.getPropertyValue('--home-hue'))
      expect(hues.every((hue) => hue !== '')).toBe(true)
      for (const row of rows) {
        expect(row).toHaveClass('home-card')
        expect(row.firstElementChild).toHaveClass('home-recent-bar')
        expect(row.querySelector('.home-glyph svg')).toHaveAttribute('width', '24')
      }
    })

    it('opens a launch tile from the keyboard with Space', async () => {
      const user = userEvent.setup()
      await renderHome()
      const tile = screen
        .getAllByTestId('home-launch-tile')
        .find((t) => launchTitle(t) === 'Bulk Analysis')
      if (tile === undefined) throw new Error('no Bulk Analysis tile')
      tile.focus()
      await user.keyboard(' ')
      expect(await screen.findByTestId('bulk-analysis-screen')).toBeInTheDocument()
    })
  })

  describe('carousel direction', () => {
    const OVERFLOW = 2000

    /** Gives the scroller a scroll extent and records where it is asked to go. */
    function instrumentScroller(start: number): { scroller: HTMLElement; targets: number[] } {
      const scroller = screen.getByTestId('home-examples-scroller')
      const targets: number[] = []
      let left = start
      Object.defineProperty(scroller, 'scrollWidth', { configurable: true, value: OVERFLOW + 1000 })
      Object.defineProperty(scroller, 'clientWidth', { configurable: true, value: 1000 })
      Object.defineProperty(scroller, 'scrollLeft', {
        configurable: true,
        get: () => left,
        set: (value: number) => {
          left = value
        }
      })
      Object.defineProperty(scroller, 'scrollTo', {
        configurable: true,
        value: (options: ScrollToOptions) => {
          const next = options.left ?? left
          targets.push(next)
          left = next
        }
      })
      // The wheel scrolls relatively, so a snapping strip snaps toward the wheel's direction.
      Object.defineProperty(scroller, 'scrollBy', {
        configurable: true,
        value: (options: ScrollToOptions) => {
          const next = left + (options.left ?? 0)
          targets.push(next)
          left = next
        }
      })
      return { scroller, targets }
    }

    afterEach(() => {
      document.documentElement.removeAttribute('dir')
    })

    it.each(['ltr', 'rtl'] as const)('moves the strip the way each arrow points (%s)', async (dir) => {
      const user = userEvent.setup()
      document.documentElement.setAttribute('dir', dir)
      await renderHome()
      await seededExamples()
      const step = HOME_LAYOUT.carouselStep
      const { targets } = instrumentScroller(0)
      const left = screen.getByRole('button', { name: 'Scroll examples left' })
      const right = screen.getByRole('button', { name: 'Scroll examples right' })

      if (dir === 'ltr') {
        // At the start (0) only "right" can move: the extent runs from 0 up to the overflow.
        await user.click(left)
        expect(targets).toEqual([])
        await user.click(right)
        await user.click(right)
        expect(targets).toEqual([step, 2 * step])
        await user.click(left)
        expect(targets.at(-1)).toBe(step)
      } else {
        // Chromium's right-to-left extent runs from 0 down to minus the overflow: the start
        // is at the right, so only "left" can move from there, and it moves to negatives.
        await user.click(right)
        expect(targets).toEqual([])
        await user.click(left)
        await user.click(left)
        expect(targets).toEqual([-step, -2 * step])
        await user.click(right)
        expect(targets.at(-1)).toBe(-step)
      }
    })

    it.each(['ltr', 'rtl'] as const)('stops at the far end of the extent (%s)', async (dir) => {
      const user = userEvent.setup()
      document.documentElement.setAttribute('dir', dir)
      await renderHome()
      await seededExamples()
      const step = HOME_LAYOUT.carouselStep
      const { targets } = instrumentScroller(dir === 'ltr' ? OVERFLOW : -OVERFLOW)
      const onward = dir === 'ltr' ? 'right' : 'left'
      const back = dir === 'ltr' ? 'left' : 'right'
      await user.click(screen.getByRole('button', { name: `Scroll examples ${onward}` }))
      expect(targets).toEqual([])
      // One step back from the end lands inside the extent.
      await user.click(screen.getByRole('button', { name: `Scroll examples ${back}` }))
      expect(targets).toEqual([dir === 'ltr' ? OVERFLOW - step : -OVERFLOW + step])
    })

    it.each(['ltr', 'rtl'] as const)('turns a vertical wheel into motion along the list (%s)', async (dir) => {
      document.documentElement.setAttribute('dir', dir)
      await renderHome()
      await seededExamples()
      const { scroller, targets } = instrumentScroller(0)
      scroller.dispatchEvent(new WheelEvent('wheel', { deltaY: 120, cancelable: true }))
      expect(targets).toEqual([dir === 'ltr' ? 120 : -120])
    })

    it('leaves Ctrl + wheel alone, so it sizes the interface over the strip too', async () => {
      await renderHome()
      await seededExamples()
      const { scroller, targets } = instrumentScroller(0)
      const event = new WheelEvent('wheel', { deltaY: 120, ctrlKey: true, cancelable: true })
      scroller.dispatchEvent(event)
      expect(targets).toEqual([])
      // Unclaimed: Chromium reports it to MAIN as a zoom request.
      expect(event.defaultPrevented).toBe(false)
    })
  })

})
