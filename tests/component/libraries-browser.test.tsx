import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { defaultConfig, redactConfig } from '@shared/config'
import type { UniversalPrompt, UniversalPromptData } from '@shared/models'
import {
  computeMasonryPlacements,
  gridColumns,
  LibrariesScreen,
  masonryInlineTranslate,
  type PromptItem
} from '@/components/prompts/LibrariesScreen'
import { PROMPTS_LAYOUT, browserFiltersCollapsedHeight, layoutFor } from '@/theme/layout'
import { useConfigStore } from '@/stores/config'
import { usePromptLibraryStore } from '@/stores/prompt-library'

function prompt(title: string, overrides: Partial<UniversalPrompt> = {}): UniversalPrompt {
  return {
    title,
    description: `${title} description`,
    prompt: `${title} text`,
    images: [],
    originalCategory: null,
    author: 'Ada Artist',
    sourceUrl: 'https://example.invalid/source',
    ...overrides
  }
}

function collection(groups: Record<string, UniversalPrompt[]>): UniversalPromptData {
  return { title: 'Universal Prompts Collection', description: '', totalPrompts: 0, groups }
}

/** `count` prompts of one category, titled by their place in it. */
function numbered(count: number): UniversalPromptData {
  return collection({ General: Array.from({ length: count }, (_, index) => prompt(`Prompt ${index}`)) })
}

const PROMPTS = collection({
  Portrait: [
    prompt('Window light', { images: ['https://example.invalid/portrait.jpg'] }),
    prompt('Amber cat')
  ],
  Landscape: [prompt('Blue valley', { originalCategory: 'Portrait' })]
})

const loadFavorites = vi.fn(async (): Promise<string[]> => [])
const saveFavorites = vi.fn(async (_ids: string[]): Promise<void> => undefined)

const titles = (): (string | null)[] =>
  screen.getAllByTestId('library-card').map((card) => card.querySelector('h3')?.textContent ?? null)

const chip = (name: string): HTMLElement => screen.getByRole('button', { name })

/** A 1100px wide window: jsdom measures nothing by itself. */
function measured(): void {
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
    x: 0,
    y: 0,
    width: 1100,
    height: 700,
    top: 0,
    right: 1100,
    bottom: 700,
    left: 0,
    toJSON: () => ({})
  })
}

describe('LibrariesScreen', () => {
  beforeEach(() => {
    sessionStorage.clear()
    loadFavorites.mockReset().mockResolvedValue([])
    saveFavorites.mockReset().mockResolvedValue(undefined)
    usePromptLibraryStore.setState(usePromptLibraryStore.getInitialState(), true)
    useConfigStore.getState().replace(redactConfig(defaultConfig()))
    ;(window as unknown as { api: unknown }).api = { promptLibrary: { loadFavorites, saveFavorites } }
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('shows the whole collection in its own order, filters it by category and hands a card on', async () => {
    const onSelectItem = vi.fn<(item: PromptItem) => void>()
    const onUseItem = vi.fn<(item: PromptItem) => void>()
    render(
      <LibrariesScreen universalDataLoader={async () => PROMPTS} onSelectItem={onSelectItem} onUseItem={onUseItem} />
    )
    expect(await screen.findByText('3 of 3')).toBeInTheDocument()
    expect(titles()).toEqual(['Window light', 'Amber cat', 'Blue valley'])

    // A category is the group a prompt is in, whatever its source called it.
    await userEvent.click(chip('Portrait, 2 prompts'))
    expect(titles()).toEqual(['Window light', 'Amber cat'])
    expect(chip('Portrait, 2 prompts')).toHaveAttribute('aria-pressed', 'true')

    const card = screen.getByRole('button', { name: 'Open Window light' })
    await userEvent.click(card)
    expect(onSelectItem.mock.calls[0]?.[0]).toMatchObject({
      title: 'Window light',
      category: 'Portrait',
      author: 'Ada Artist',
      sourceUrl: 'https://example.invalid/source'
    })
    await userEvent.click(within(card).getByRole('button', { name: 'Use' }))
    expect(onUseItem.mock.calls[0]?.[0].prompt).toBe('Window light text')
    expect(onSelectItem).toHaveBeenCalledOnce()
  })

  it('sorts by title when asked', async () => {
    sessionStorage.setItem('apw:prompts-screen-state', JSON.stringify({ sortOrder: 'titleAsc' }))
    render(<LibrariesScreen universalDataLoader={async () => PROMPTS} />)
    await screen.findByText('3 of 3')
    expect(titles()).toEqual(['Amber cat', 'Blue valley', 'Window light'])
  })

  it('commits a search after 500ms, and Reset brings every prompt back', async () => {
    render(<LibrariesScreen universalDataLoader={async () => PROMPTS} />)
    await screen.findByText('Amber cat')
    const search = screen.getByRole('textbox', { name: 'Search prompts' })
    fireEvent.change(search, { target: { value: 'valley' } })
    expect(titles()).toHaveLength(3)
    await waitFor(() => expect(titles()).toEqual(['Blue valley']), { timeout: 900 })

    fireEvent.change(search, { target: { value: 'nothing has this' } })
    expect(await screen.findByText('No prompts found', {}, { timeout: 900 })).toBeInTheDocument()
    await userEvent.click(chip('Reset'))
    expect(titles()).toHaveLength(3)
    expect(search).toHaveValue('')
  })

  it('keeps favourites through the bridge and shows them alone', async () => {
    loadFavorites.mockResolvedValue(['Landscape:Blue valley:Blue valley text'])
    render(<LibrariesScreen universalDataLoader={async () => PROMPTS} />)
    await screen.findByRole('button', { name: 'Favorites, 1 prompts' })

    const cat = screen.getByRole('button', { name: 'Open Amber cat' })
    await userEvent.click(within(cat).getByRole('button', { name: 'Add to favorites' }))
    expect(saveFavorites).toHaveBeenLastCalledWith([
      'Landscape:Blue valley:Blue valley text',
      'Portrait:Amber cat:Amber cat text'
    ])
    await userEvent.click(chip('Favorites, 2 prompts'))
    expect(titles()).toEqual(['Amber cat', 'Blue valley'])
  })

  it('says how to keep a prompt when there is no favourite yet', async () => {
    render(<LibrariesScreen universalDataLoader={async () => PROMPTS} />)
    await userEvent.click(await screen.findByRole('button', { name: 'Favorites, 0 prompts' }))
    expect(screen.getByText('Star a prompt to keep it here.')).toBeInTheDocument()
  })

  it('shows 24 cards first and the rest on demand, in the columns of the thumbnail size', async () => {
    measured()
    render(<LibrariesScreen universalDataLoader={async () => numbered(30)} />)
    await screen.findByText('30 of 30')
    await waitFor(() => expect(screen.getByTestId('libraries-grid')).toHaveAttribute('data-columns', '3'))
    await userEvent.click(screen.getByRole('radio', { name: 'Small thumbnails' }))
    expect(screen.getByTestId('libraries-grid')).toHaveAttribute('data-columns', '5')
    expect(screen.getAllByTestId('library-card')).toHaveLength(24)
    await userEvent.click(chip('Load more prompts'))
    expect(screen.getAllByTestId('library-card')).toHaveLength(30)
  })

  it('says why the collection could not be read, and tries again', async () => {
    const loader = vi
      .fn<() => Promise<UniversalPromptData>>()
      .mockRejectedValueOnce(new Error('asset missing'))
      .mockResolvedValue(PROMPTS)
    render(<LibrariesScreen universalDataLoader={loader} />)
    expect(await screen.findByRole('alert')).toHaveTextContent('asset missing')
    await userEvent.click(chip('Try again'))
    expect(await screen.findByText('3 of 3')).toBeInTheDocument()
  })

  it('shows a picture once it is there, and a drawn card when it is not', async () => {
    render(<LibrariesScreen universalDataLoader={async () => PROMPTS} />)
    const card = await screen.findByRole('button', { name: 'Open Window light' })
    expect(within(card).getByLabelText('Loading preview')).toBeInTheDocument()
    const image = card.querySelector('img') as HTMLImageElement
    fireEvent.load(image)
    expect(within(card).queryByLabelText('Loading preview')).not.toBeInTheDocument()
    fireEvent.error(image)
    expect(card.querySelector('.prompts-card-fallback')).not.toBeNull()
  })

  it('restores category, search, thumbnail size and scroll position after a remount', async () => {
    const loader = async (): Promise<UniversalPromptData> => PROMPTS
    const first = render(<LibrariesScreen universalDataLoader={loader} />)
    await screen.findByText('3 of 3')
    await userEvent.click(chip('Portrait, 2 prompts'))
    await userEvent.click(screen.getByRole('radio', { name: 'Small thumbnails' }))
    fireEvent.change(screen.getByRole('textbox', { name: 'Search prompts' }), { target: { value: 'window' } })
    await waitFor(() => expect(titles()).toEqual(['Window light']), { timeout: 900 })
    const firstScroller = first.container.querySelector('.prompts-scroll') as HTMLDivElement
    firstScroller.scrollTop = 137
    fireEvent.scroll(firstScroller)
    first.unmount()

    const second = render(<LibrariesScreen universalDataLoader={loader} />)
    await screen.findByText('Window light')
    expect(titles()).toEqual(['Window light'])
    expect(screen.getByRole('textbox', { name: 'Search prompts' })).toHaveValue('window')
    expect(screen.getByRole('radio', { name: 'Small thumbnails' })).toHaveAttribute('aria-checked', 'true')
    expect(chip('Portrait, 2 prompts')).toHaveAttribute('aria-pressed', 'true')
    const secondScroller = second.container.querySelector('.prompts-scroll') as HTMLDivElement
    await waitFor(() => expect(secondScroller.scrollTop).toBe(137))
  })

  it('packs each measured card into the first shortest column', () => {
    expect(computeMasonryPlacements([100, 200, 50, 90], 2, 14)).toEqual({
      placements: [
        { column: 0, top: 0 },
        { column: 1, top: 0 },
        { column: 0, top: 114 },
        { column: 0, top: 178 }
      ],
      height: 268
    })
  })

  it("takes its columns and gap from the layout table, Signal's in every design", () => {
    for (const design of ['signal', 'workbench'] as const) {
      // One set of Prompts sizes in every design since Signal's, written once.
      expect(layoutFor(design)).not.toHaveProperty('prompts')
      const prompts = PROMPTS_LAYOUT
      expect(prompts.masonryGap).toBe(12)
      expect(prompts.browserListWidth).toBe(360)
      expect(prompts.browserFilters).toEqual({ expandedMax: 168, collapsedPaddingBlock: 10 })
      expect(prompts.detailDialog).toEqual({ maxWidth: 860, maxHeightVh: 88 })
      // The collapsed filter band holds one kit chip, which is --control-h-sm tall: a
      // density value that still follows the design (26px Signal, 28px Workbench).
      const chip = layoutFor(design).controlHeightSm
      expect(browserFiltersCollapsedHeight(prompts, chip)).toBe(chip + 20)
      expect(gridColumns(1100, 0, prompts)).toBe(3)
      expect(gridColumns(1100, 2, prompts)).toBe(5)
      expect(gridColumns(1500, 2, prompts)).toBe(prompts.masonryMaxColumns)
      expect(gridColumns(300, 0, prompts)).toBe(1)
    }
  })

  it('mirrors the inline offset of every column under right-to-left', () => {
    expect(masonryInlineTranslate(0, 300, 12, false)).toBe(0)
    expect(masonryInlineTranslate(2, 300, 12, false)).toBe(624)
    expect(masonryInlineTranslate(0, 300, 12, true)).toBe(0)
    expect(masonryInlineTranslate(2, 300, 12, true)).toBe(-624)
  })

  for (const design of ['signal', 'workbench'] as const) {
    it(`${design}: places masonry cards from the inline start, mirrored right to left`, async () => {
      measured()
      useConfigStore.getState().replace(redactConfig({ ...defaultConfig(), design_style: design }))
      // Signal's 12px gap in every design.
      const gap = PROMPTS_LAYOUT.masonryGap
      expect(gap).toBe(12)
      // 1100px wide at the Large step: three columns.
      const itemWidth = (1100 - gap * 2) / 3
      const step = itemWidth + gap

      const placed = async (dir: 'ltr' | 'rtl'): Promise<Map<string, string>> => {
        const view = render(
          <div dir={dir}>
            <LibrariesScreen universalDataLoader={async () => numbered(4)} />
          </div>
        )
        const grid = await screen.findByTestId('libraries-grid')
        await waitFor(() => {
          expect(grid).toHaveAttribute('data-columns', '3')
          expect(grid).toHaveAttribute('data-masonry-dir', dir)
          expect(grid.querySelector<HTMLElement>('[data-masonry-item]')?.style.width).toBe(`${itemWidth}px`)
        })
        const transforms = new Map<string, string>()
        for (const node of grid.querySelectorAll<HTMLElement>('[data-masonry-item]')) {
          const title = node.querySelector('h3')?.textContent ?? ''
          expect(node.style.width).toBe(`${itemWidth}px`)
          transforms.set(title, node.style.transform)
        }
        view.unmount()
        return transforms
      }

      const ltr = await placed('ltr')
      const rtl = await placed('rtl')
      expect(ltr.size).toBe(4)
      // The collection's own order: Prompt 0, 1 and 2 fill the three columns, Prompt 3 wraps under the first.
      expect(ltr.get('Prompt 0')).toBe('translate3d(0px, 0px, 0)')
      expect(ltr.get('Prompt 1')).toBe(`translate3d(${step}px, 0px, 0)`)
      expect(ltr.get('Prompt 2')).toBe(`translate3d(${2 * step}px, 0px, 0)`)
      expect(rtl.get('Prompt 0')).toBe('translate3d(0px, 0px, 0)')
      expect(rtl.get('Prompt 1')).toBe(`translate3d(${-step}px, 0px, 0)`)
      expect(rtl.get('Prompt 2')).toBe(`translate3d(${-2 * step}px, 0px, 0)`)
      // The same rows in both directions: only the inline axis turns round.
      expect(rtl.get('Prompt 3')).toBe(ltr.get('Prompt 3'))
    })
  }
})
