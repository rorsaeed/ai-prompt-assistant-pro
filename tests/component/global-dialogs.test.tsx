import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { AppTabs } from '@shared/app-tabs'
import { App } from '@/App'
import fullAppIcon from '@/assets/app-icon.svg'
import { useChatStore } from '@/stores/chat'
import { SOURCE_PAGE_URL } from '@/links'
import { useConfigStore } from '@/stores/config'
import { useGlobalDialogStore } from '@/stores/global-dialogs'
import { useHistoryStore } from '@/stores/history'
import { useShellStore, LAYOUT } from '@/stores/shell'
import { useSnackbarStore } from '@/components/ui/Snackbar'
import { type DesignStyle } from '@shared/config'
import { installMockBridge, type MockBridgeState } from './mock-bridge'

/**
 * The global surfaces no tab owns: the complete nav-pane footer, the
 * three launch-time flows, and the command palette now that all four session
 * kinds exist.
 */

let bridge: MockBridgeState

function resetStores(): void {
  useConfigStore.setState({ config: null })
  // A toast from the previous test (the same flow, run in the other design) must not linger.
  useSnackbarStore.setState({ entries: [] })
  useGlobalDialogStore.setState({ aboutOpen: false, recommendedModelsOpen: false })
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
  useChatStore.setState({ messages: [], currentChatId: null, currentChatTitle: null })
  useShellStore.setState({
    selectedIndex: AppTabs.home,
    settingsCollapsed: false,
    settingsWidth: LAYOUT.sidebarWidth,
    historyVisible: true,
    historyWidth: LAYOUT.historyPanelWidth,
    navCollapsed: false,
    layoutSeeded: false,
    narrowHistoryOpen: false,
    narrowSettingsOpen: false,
    modalDepth: 0
  })
}

beforeEach(() => {
  resetStores()
  bridge = installMockBridge()
  Object.defineProperty(window, 'innerWidth', { value: 1600, configurable: true })
  window.location.hash = '#/'
})

afterEach(() => {
  vi.useRealTimers()
})

async function renderApp(): Promise<void> {
  render(<App />)
  await waitFor(() => expect(screen.getByTestId('nav-pane')).toBeInTheDocument())
}

/** The footer actions, in order. */
const FOOTER_ACTIONS = [
  // the Settings page leads the footer in every arrangement.
  ['nav-settings', 'Settings'],
  ['nav-recommended-models', 'Recommended Models'],
  ['nav-shortcuts', 'Keyboard Shortcuts'],
  ['nav-about', 'About'],
  ['nav-theme', 'Theme: System']
] as const

/** The menu each design tucks a footer action into, or null when it is on the footer itself. */
function footerMenuFor(design: DesignStyle, rail: boolean, id: string): string | null {
  // Settings sits on the footer itself in every arrangement, above "More" in Signal's rail.
  if (id === 'nav-settings') return null
  if (design === 'signal') return rail ? 'nav-more' : null
  return ['nav-shortcuts', 'nav-about'].includes(id) ? 'nav-help' : null
}

describe('the nav-pane footer', () => {
  it('carries its items in order, Settings first (Signal)', async () => {
    await renderApp()
    const footer = screen.getByTestId('nav-footer')
    const actions = within(footer).getAllByRole('button')
    expect(actions.map((a) => a.getAttribute('aria-label'))).toEqual(FOOTER_ACTIONS.map(([, name]) => name))
  })

  it('shows Settings, Recommended Models, Help and the theme item, the rest in the menu (Workbench)', async () => {
    bridge.config.design_style = 'workbench'
    const user = userEvent.setup()
    await renderApp()
    const footer = screen.getByTestId('nav-footer')
    expect(within(footer).getAllByRole('button').map((a) => a.getAttribute('aria-label'))).toEqual([
      'Settings',
      'Recommended Models',
      'Help',
      'Theme: System'
    ])
    await user.click(screen.getByTestId('nav-help'))
    const items = await screen.findAllByRole('menuitem')
    expect(items.map((item) => item.getAttribute('data-testid'))).toEqual([
      'nav-shortcuts',
      'nav-about'
    ])
    expect(items.map((item) => item.textContent)).toEqual([
      'Keyboard ShortcutsCtrl+/',
      'About'
    ])
  })

  describe.each(
    (['signal', 'workbench'] as const).flatMap((design) =>
      [false, true].map((rail) => ({ design, rail, form: rail ? 'rail' : 'full pane' }))
    )
  )('in $design, $form', ({ design, rail }) => {
    it.each(FOOTER_ACTIONS)('reaches %s (%s) and it acts', async (id, name) => {
      bridge.config.design_style = design
      bridge.config.nav_pane_collapsed = rail
      const user = userEvent.setup()
      await renderApp()
      const menu = footerMenuFor(design, rail, id)
      if (menu !== null) await user.click(await screen.findByTestId(menu))
      const action = await screen.findByTestId(id)
      expect(action).toHaveAccessibleName(name)
      await user.click(action)

      if (id === 'nav-settings') {
        expect(await screen.findByTestId('settings-page')).toBeInTheDocument()
      } else if (id === 'nav-recommended-models') {
        expect(await screen.findByTestId('recommended-models-dialog')).toBeInTheDocument()
      } else if (id === 'nav-shortcuts') {
        expect(await screen.findByTestId('shortcuts-dialog')).toBeInTheDocument()
      } else if (id === 'nav-about') {
        expect(await screen.findByTestId('about-dialog')).toBeInTheDocument()
      } else {
        await waitFor(() => expect(bridge.config.theme_mode).toBe('light'))
      }
    })
  })

  it('opens Recommended Models with its six local models and the Gemini card', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('nav-recommended-models'))

    const dialog = await screen.findByTestId('recommended-models-dialog')
    expect(within(dialog).getByText('Recommended Vision Models')).toBeInTheDocument()
    for (const command of [
      'ollama pull llama-joycaption-alpha-one-hf-llava',
      'ollama pull gemma3:27b',
      'ollama pull gemma3:12b',
      'ollama pull gemma3:4b',
      'ollama pull qwen2.5-vl:7b',
      'ollama pull llava:latest'
    ]) {
      expect(within(dialog).getByText(command)).toBeInTheDocument()
    }
    expect(within(dialog).getByTestId('recommended-models-gemini')).toBeInTheDocument()

    await user.click(within(dialog).getByTestId('recommended-models-get-key'))
    expect(bridge.openedUrls).toContain('https://aistudio.google.com/app/api-keys')
  })

  it('opens About, shows the running version, and sends its link out through MAIN', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.click(screen.getByTestId('nav-about'))

    const dialog = await screen.findByTestId('about-dialog')
    await waitFor(() =>
      expect(within(dialog).getByTestId('about-version')).toHaveTextContent('v1.5.0')
    )
    // the mark is the app icon, as the original's About draws its own (the full drawing).
    const mark = within(dialog).getByTestId('about-app-mark').querySelector('img')
    expect(mark?.getAttribute('src')).toBe(fullAppIcon)
    expect(mark).toHaveAttribute('width', '88')

    await user.click(within(dialog).getByTestId('about-link-source'))
    expect(bridge.openedUrls).toEqual([SOURCE_PAGE_URL])
  })

  it('opens the shortcuts cheatsheet from the pane', async () => {
    const user = userEvent.setup()
    await renderApp()

    await user.click(screen.getByTestId('nav-shortcuts'))
    expect(await screen.findByTestId('shortcuts-dialog')).toBeInTheDocument()
  })
})

describe('the footer theme item', () => {
  /**
   * The one footer entry whose title, icon and tooltip are all dynamic.
   */
  const STATES: ReadonlyArray<readonly [string, string, string]> = [
    ['system', 'Theme: System', 'light'],
    ['light', 'Theme: Light', 'dark'],
    ['dark', 'Theme: Dark', 'system']
  ]

  it.each(STATES)(
    'in %s mode is labelled "%s" and cycles to %s',
    async (mode, label, next) => {
      bridge.config.theme_mode = mode
      const user = userEvent.setup()
      await renderApp()

      const item = await screen.findByTestId('nav-theme')
      await waitFor(() => expect(item).toHaveAttribute('aria-label', label))
      // The kit's tooltip carries the label now, not a native title.
      await user.hover(item)
      expect(await screen.findByRole('tooltip')).toHaveTextContent(label)
      // The icon changes with the mode too — one glyph, and it is the mode's.
      expect(item.querySelectorAll('svg')).toHaveLength(1)

      await user.click(item)
      await waitFor(() => expect(bridge.config.theme_mode).toBe(next))
    }
  )

  it('draws a different glyph in each of the three modes', async () => {
    const glyphs = new Set<string>()
    for (const mode of ['system', 'light', 'dark']) {
      resetStores()
      bridge = installMockBridge()
      bridge.config.theme_mode = mode
      const view = render(<App />)
      const item = await screen.findByTestId('nav-theme')
      await waitFor(() =>
        expect(item.getAttribute('aria-label')).toContain(
          mode === 'system' ? 'System' : mode === 'light' ? 'Light' : 'Dark'
        )
      )
      glyphs.add(item.querySelector('svg path')?.getAttribute('d') ?? '')
      view.unmount()
    }
    expect(glyphs.size).toBe(3)
  })
})

// The markup is the same in both designs, the chrome is not: each flow runs
// in each, so neither design's dialog can lose a control or a dismissal rule.
describe.each(['signal', 'workbench'] as const)('the command palette (%s)', (design) => {
  beforeEach(() => {
    bridge.config.design_style = design
  })

  it('returns a conversation by its title', async () => {
    const now = Date.now()
    bridge.conversations.push({
      id: 'c1',
      folderId: null,
      title: 'Sunset conversation',
      createdAt: 0,
      modifiedAt: now,
      pinned: false
    })

    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{Control>}k{/Control}')

    const palette = await screen.findByTestId('command-palette')
    expect(await within(palette).findByText('Sunset conversation')).toBeInTheDocument()
  })

  it('offers every implemented tab and the global actions once something is typed', async () => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{Control>}k{/Control}')

    const palette = await screen.findByTestId('command-palette')
    // The empty view stays the original's recent-sessions list.
    expect(within(palette).queryByTestId('palette-row-tab:4')).toBeNull()

    await user.type(within(palette).getByTestId('command-palette-input'), 'studio')
    await waitFor(() =>
      expect(within(palette).getByTestId(`palette-row-tab:${AppTabs.svgStudio}`)).toBeInTheDocument()
    )

    await user.clear(within(palette).getByTestId('command-palette-input'))
    await user.type(within(palette).getByTestId('command-palette-input'), 'about')
    const row = await within(palette).findByTestId('palette-row-action:about')
    // The rows sit under the design's group captions.
    expect(within(palette).getByRole('group', { name: 'Actions' })).toContainElement(row)
    await user.click(row)

    expect(await screen.findByTestId('about-dialog')).toBeInTheDocument()
  })

  it.each([
    ['about', 'palette-row-action:about'],
    ['recommended', 'palette-row-action:recommended-models'],
    ['models', 'palette-row-action:recommended-models']
  ])('keeps Enter on the action "%s" names', async (query, first) => {
    const user = userEvent.setup()
    await renderApp()
    await user.keyboard('{Control>}k{/Control}')
    const palette = await screen.findByTestId('command-palette')
    await user.type(within(palette).getByTestId('command-palette-input'), query)
    await waitFor(() =>
      expect(within(palette).getAllByTestId(/^palette-row-/)[0]).toHaveAttribute('data-testid', first)
    )
  })

})
