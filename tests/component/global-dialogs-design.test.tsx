import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { APP_TAB_LABELS } from '@shared/app-tabs'
import { defaultConfig, redactConfig, DESIGN_STYLES, type DesignStyle } from '@shared/config'
import { UI_ZOOM_SHORTCUTS } from '@shared/ui-zoom'
import { useConfigStore } from '@/stores/config'
import { useShellStore } from '@/stores/shell'
import * as data from '@/prompt-director-data'
import { PromptDirectorDialog } from '@/components/dialogs/PromptDirectorDialog'
import {
  CommandPalette,
  groupEntries,
  rowTop,
  scrollToShow,
  type CommandEntry
} from '@/components/dialogs/CommandPalette'
import { KeyboardShortcutsDialog } from '@/components/dialogs/KeyboardShortcutsDialog'
import { RecommendedModelsDialog, vramTier } from '@/components/dialogs/RecommendedModelsDialog'
import { PALETTE_LAYOUT } from '@/theme/layout'
import { installMockBridge } from './mock-bridge'
import { selectOption } from './select-helpers'

/**
 * the command palette and the global dialogs, in both designs: Prompt
 * Director end to end, the palette keeping its selected row in view as the arrows walk past
 * the visible rows (on the layout table's row height), the shortcuts sheet's chords, and the
 * VRAM tiers on status tokens.
 */

function setDesign(design: DesignStyle): void {
  document.documentElement.dataset['design'] = design
  useConfigStore.setState({ config: { ...redactConfig(defaultConfig()), design_style: design } })
}

beforeEach(() => {
  installMockBridge()
  useShellStore.setState({ modalDepth: 0 })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe.each(DESIGN_STYLES)('Prompt Director (%s)', (design) => {
  beforeEach(() => setDesign(design))

  it('builds a prompt from the subject and the sections, randomizes, and hands it to the caller', async () => {
    const user = userEvent.setup()
    const onGenerate = vi.fn()
    const onClose = vi.fn()
    render(<PromptDirectorDialog open onClose={onClose} onGenerate={onGenerate} />)

    const dialog = await screen.findByTestId('prompt-director')
    const preview = within(dialog).getByTestId('director-preview')
    expect(preview).toHaveTextContent('Your prompt will appear here…')

    await user.type(within(dialog).getByTestId('director-subject'), 'A samurai in neon rain')
    expect(preview).toHaveTextContent('A samurai in neon rain')

    // No section is drawn until a model is chosen; a video model draws them all, plus the
    // video block.
    expect(within(dialog).queryByRole('region', { name: 'Style & Look' })).toBeNull()
    await selectOption(within(dialog).getByTestId('director-model'), 'wan22', user)
    expect(within(dialog).getByRole('region', { name: 'Style & Look' })).toBeInTheDocument()
    expect(within(dialog).getByTestId('director-video')).toBeInTheDocument()

    // Change one section by hand: the preview follows, in the original's order.
    await selectOption(within(dialog).getByRole('combobox', { name: 'Art Style' }), data.styles[2]!, user)
    expect(preview).toHaveTextContent(`A samurai in neon rain, ${data.styles[2]!}`)

    // Randomize fills every visible field; with the dice fixed, each takes its first option.
    vi.spyOn(Math, 'random').mockReturnValue(0)
    await user.click(within(dialog).getByTestId('director-randomize'))
    const model = data.models['wan22']!
    const expected = ['A samurai in neon rain']
    if (model.groups.includes('group-style')) {
      expected.push(data.styles[0]!, data.looks[0]!, data.colorPalettes[0]!, data.textures[0]!)
    }
    if (model.groups.includes('group-env')) expected.push(data.environments[0]!, data.moods[0]!)
    if (model.groups.includes('group-camera')) {
      expected.push(data.cameras[0]!, data.focalLengths[0]!, data.filmFormats[0]!, data.lenses[0]!, data.apertures[0]!)
    }
    if (model.groups.includes('group-angles')) expected.push(data.shots[0]!, data.angles[0]!)
    if (model.groups.includes('group-lighting')) expected.push(data.lights[0]!, data.moods[0]!)
    expected.push(data.motionRelationships[0]!)
    if (model.moves !== null && model.moves.length > 0) expected.push(model.moves[0]!)
    if (model.pace !== null && model.pace.length > 0) expected.push(model.pace[0]!)
    const prompt = expected.join(', ')
    expect(preview.textContent).toBe(prompt)

    // Generate is the prompt-rewriting control in both designs (Workbench's gradient, Signal's
    // accent emphasis), and the assembled prompt reaches the caller.
    const generate = within(dialog).getByTestId('director-generate')
    expect(generate).toHaveAttribute('data-variant', 'magic')
    await user.click(generate)
    expect(onGenerate).toHaveBeenCalledWith(prompt)
    expect(onClose).toHaveBeenCalled()
  })

  it('closes from Cancel, the close button and Escape without generating', async () => {
    const user = userEvent.setup()
    const onGenerate = vi.fn()
    const onClose = vi.fn()
    render(<PromptDirectorDialog open onClose={onClose} onGenerate={onGenerate} />)
    const dialog = await screen.findByTestId('prompt-director')

    await user.click(within(dialog).getByTestId('director-cancel'))
    await user.click(within(dialog).getByTestId('director-close'))
    await user.keyboard('{Escape}')
    expect(onClose).toHaveBeenCalledTimes(3)
    expect(onGenerate).not.toHaveBeenCalled()
  })
})

function sessions(count: number): CommandEntry[] {
  return Array.from({ length: count }, (_, i) => ({
    id: `chat:${i}`,
    label: `Conversation ${i}`,
    tabIndex: 1,
    subtitle: '2 messages · today',
    sortKey: count - i,
    kind: 'chat' as const,
    invoke: async () => undefined
  }))
}

describe.each(DESIGN_STYLES)('the command palette (%s)', (design) => {
  beforeEach(() => setDesign(design))

  it('draws its rows and group captions at the same (Signal) heights in every design', async () => {
    // one palette, Signal's 640px sheet with 48px rows and 28px captions.
    expect(PALETTE_LAYOUT).toEqual({
      width: 640,
      maxHeight: 'min(520px, 76dvh)',
      rowHeight: 48,
      groupHeaderHeight: 28,
      listPaddingBlock: 6
    })
    render(<CommandPalette open onClose={() => undefined} onNavigate={() => undefined} entriesOverride={sessions(3)} />)
    const palette = await screen.findByTestId('command-palette')
    const layout = PALETTE_LAYOUT
    expect(palette).toHaveClass('kit-palette')
    expect(within(palette).getByRole('group', { name: 'Recent' })).toBeInTheDocument()
    const row = within(palette).getByTestId('palette-row-chat:0')
    expect(row.style.height).toBe(`${layout.rowHeight}px`)
    expect(within(palette).getByRole('group', { name: 'Recent' }).querySelector('.pal-group')).toHaveStyle({
      height: `${layout.groupHeaderHeight}px`
    })
    expect(row).toHaveAttribute('aria-selected', 'true')
    // The field drives the list: the selected row is its active descendant.
    expect(within(palette).getByTestId('command-palette-input')).toHaveAttribute('aria-activedescendant', row.id)
    // The modal registration is the kit dialog's.
    expect(useShellStore.getState().modalDepth).toBe(1)
  })

  it('keeps the selected row in view when the arrows walk past the visible rows', async () => {
    const user = userEvent.setup()
    render(<CommandPalette open onClose={() => undefined} onNavigate={() => undefined} entriesOverride={sessions(15)} />)
    const palette = await screen.findByTestId('command-palette')
    const list = within(palette).getByTestId('command-palette-list')
    const layout = PALETTE_LAYOUT

    // jsdom lays nothing out: give the list a box four and a half rows tall, and a scroll offset.
    const visibleHeight = Math.round(layout.rowHeight * 4.5)
    let scrollTop = 0
    Object.defineProperty(list, 'clientHeight', { configurable: true, get: () => visibleHeight })
    Object.defineProperty(list, 'scrollTop', {
      configurable: true,
      get: () => scrollTop,
      set: (value: number) => {
        scrollTop = value
      }
    })

    const input = within(palette).getByTestId('command-palette-input')
    input.focus()
    const groups = groupEntries(sessions(15), false)
    for (let index = 1; index < 15; index++) {
      await user.keyboard('{ArrowDown}')
      const row = within(palette).getByTestId(`palette-row-chat:${index}`)
      expect(row).toHaveAttribute('aria-selected', 'true')
      const top = rowTop(index, groups, layout)
      expect(top).toBeGreaterThanOrEqual(scrollTop)
      expect(top + layout.rowHeight).toBeLessThanOrEqual(scrollTop + visibleHeight + layout.listPaddingBlock)
    }
    // Past the fourth row the list had to scroll, by whole rows of the layout table.
    expect(scrollTop).toBeGreaterThan(0)
    expect(scrollTop).toBe(rowTop(14, groups, layout) + layout.rowHeight + layout.listPaddingBlock - visibleHeight)

    // Down from the last row wraps to the first, and the list scrolls back to its top.
    await user.keyboard('{ArrowDown}')
    expect(within(palette).getByTestId('palette-row-chat:0')).toHaveAttribute('aria-selected', 'true')
    expect(scrollTop).toBe(0)

    // Up from the first wraps to the last, and the last row is brought into view again.
    await user.keyboard('{ArrowUp}')
    expect(within(palette).getByTestId('palette-row-chat:14')).toHaveAttribute('aria-selected', 'true')
    expect(rowTop(14, groups, layout) + layout.rowHeight).toBeLessThanOrEqual(scrollTop + visibleHeight)
  })

  it('opens the hovered row on click, navigating first', async () => {
    const invoke = vi.fn(async () => undefined)
    const onNavigate = vi.fn()
    const onClose = vi.fn()
    const entries = sessions(3).map((e) => ({ ...e, invoke }))
    render(<CommandPalette open onClose={onClose} onNavigate={onNavigate} entriesOverride={entries} />)
    const row = await screen.findByTestId('palette-row-chat:2')
    fireEvent.mouseEnter(row)
    expect(row).toHaveAttribute('aria-selected', 'true')
    fireEvent.click(row)
    expect(onNavigate).toHaveBeenCalledWith(1)
    expect(onClose).toHaveBeenCalled()
    expect(invoke).toHaveBeenCalledTimes(1)
  })
})

describe('the palette scroll arithmetic', () => {
  it('brings a group caption along with the group first row', () => {
    const layout = PALETTE_LAYOUT
    const entries: CommandEntry[] = [
      ...sessions(2),
      { id: 'tab:0', label: 'Home', tabIndex: 0, subtitle: 'Go to tab', sortKey: 0, kind: 'tab', invoke: async () => undefined }
    ]
    const groups = groupEntries(entries, true)
    expect(groups.map((g) => g.title)).toEqual(['Sessions', 'Go to'])
    const tabTop = rowTop(2, groups, layout)
    expect(tabTop).toBe(layout.listPaddingBlock + 2 * layout.groupHeaderHeight + 2 * layout.rowHeight)
    // Scrolled past it: going back to it reveals its caption too.
    expect(scrollToShow(2, groups, layout, tabTop + 10, 100, 3)).toBe(tabTop - layout.groupHeaderHeight)
  })
})

describe.each(DESIGN_STYLES)('the shortcuts sheet (%s)', (design) => {
  beforeEach(() => setDesign(design))

  it('shows each chord as one keycap, both chords where a row has two, and no tenth tab', async () => {
    render(<KeyboardShortcutsDialog open onClose={() => undefined} />)
    const dialog = await screen.findByTestId('shortcuts-dialog')
    for (let i = 1; i <= 9; i++) {
      const cap = within(dialog).getByText(`Ctrl+${i}`)
      expect(cap.tagName).toBe('KBD')
      expect(cap).toHaveClass('kit-kbd')
    }
    expect(within(dialog).queryByText('Ctrl+10')).toBeNull()
    // Ctrl+0 is on the sheet, but as the interface size's reset, never as a tab.
    const tabNames: readonly string[] = APP_TAB_LABELS
    const reset = within(dialog).getByText('Ctrl+0').closest('.gd-key-row')
    expect(reset).toHaveTextContent('Back to 100%')
    expect(tabNames.some((name) => reset?.textContent.includes(name) === true)).toBe(false)
    expect(within(dialog).getByText('F1').tagName).toBe('KBD')
    expect(within(dialog).getByRole('switch', { name: 'Send message with Enter' })).toBeInTheDocument()
  })

  it('documents the four ways to size the interface, each as a keycap', async () => {
    render(<KeyboardShortcutsDialog open onClose={() => undefined} />)
    const dialog = await screen.findByTestId('shortcuts-dialog')
    const section = within(dialog).getByRole('heading', { name: 'Interface size' }).closest('section')
    expect(section).not.toBeNull()
    const rows = Array.from(section!.querySelectorAll('.gd-key-row')).map((row) => [
      row.querySelector('kbd')?.textContent,
      row.querySelector('span')?.textContent
    ])
    expect(rows).toEqual([
      [UI_ZOOM_SHORTCUTS.in, 'Larger'],
      [UI_ZOOM_SHORTCUTS.out, 'Smaller'],
      [UI_ZOOM_SHORTCUTS.reset, 'Back to 100%'],
      [UI_ZOOM_SHORTCUTS.wheel, 'Any size']
    ])
    expect(rows.map(([chord]) => chord)).toEqual(['Ctrl+=', 'Ctrl+-', 'Ctrl+0', 'Ctrl+Wheel'])
  })
})

describe.each(DESIGN_STYLES)('Recommended Models (%s)', (design) => {
  beforeEach(() => setDesign(design))

  it('marks each VRAM tier with a status tone and keeps every copy command', async () => {
    const user = userEvent.setup()
    const writeText = vi.fn(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } })
    const onClose = vi.fn()
    render(<RecommendedModelsDialog open onClose={onClose} />)
    const dialog = await screen.findByTestId('recommended-models-dialog')

    expect(vramTier('24GB+')).toBe('heavy')
    expect(vramTier('12GB+')).toBe('mid')
    expect(vramTier('8GB+')).toBe('light')
    expect(within(dialog).getByTestId('recommended-model-ollama pull gemma3:27b')).toHaveAttribute('data-tier', 'heavy')
    expect(within(dialog).getByTestId('recommended-model-vram-ollama pull gemma3:27b')).toHaveAttribute('data-tone', 'warning')
    expect(within(dialog).getByTestId('recommended-model-vram-ollama pull llava:latest')).toHaveAttribute('data-tone', 'success')

    await user.click(within(dialog).getByTestId('recommended-model-copy-ollama pull gemma3:4b'))
    await waitFor(() => expect(writeText).toHaveBeenCalledWith('ollama pull gemma3:4b'))

    await act(async () => {
      await user.click(within(dialog).getByTestId('recommended-models-close'))
    })
    expect(onClose).toHaveBeenCalled()
  })
})
