import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode
} from 'react'
import type { UniversalPromptData } from '@shared/models'

import { usePromptLibraryStore } from '../../stores/prompt-library'
import { PROMPTS_LAYOUT, columnsAt, type PromptsLayout } from '../../theme/layout'
import {
  AutoAwesomeIcon,
  ChatBubbleOutlineIcon,
  ClearIcon,
  CopyIcon,
  ErrorIcon,
  SearchIcon,
  SearchOffIcon,
  StarBorderIcon,
  StarFilledIcon
} from '../icons'
import { RippleButton } from '../Ripple'
import { StudioHeader } from '../studio/StudioParts'
import { Badge, Button, EmptyState, FilledButton, IconButton, SegmentedControl, Spinner } from '../ui/controls'
import { Select } from '../ui/Select'
import { showSnackbar } from '../ui/Snackbar'

/** How many cards are shown first, and how many more each time the end is reached. */
export const INITIAL_VISIBLE_COUNT = 24
const LOAD_MORE_STEP = 24

const ALL_CATEGORY = 'All'

const SORT_LABELS = { collection: 'Collection order', titleAsc: 'Title A–Z' } as const
type SortOrder = keyof typeof SORT_LABELS

function isSortOrder(value: unknown): value is SortOrder {
  return typeof value === 'string' && Object.hasOwn(SORT_LABELS, value)
}

export interface PromptItem {
  id: string
  favoriteId: string
  title: string
  description: string | null
  prompt: string
  category: string
  images: string[]
  author: string | null
  sourceUrl: string | null
}

/** The bundled collection as one list, in its own order. */
export function promptItems(data: UniversalPromptData): PromptItem[] {
  return Object.entries(data.groups).flatMap(([category, prompts]) =>
    prompts.map((prompt, index) => ({
      id: `${category}:${index}`,
      favoriteId: `${category}:${prompt.title}:${prompt.prompt}`,
      title: prompt.title,
      description: prompt.description,
      prompt: prompt.prompt,
      category,
      images: prompt.images,
      author: prompt.author,
      sourceUrl: prompt.sourceUrl
    }))
  )
}

export interface LibrariesScreenProps {
  universalDataLoader?: () => Promise<UniversalPromptData>
  onSelectItem?: (item: PromptItem) => void
  onUseItem?: (item: PromptItem) => void
}

/** What the screen shows, kept for the session: the tab unmounts when another one opens. */
interface ScreenMemory {
  category: string
  favoritesOnly: boolean
  sortOrder: SortOrder
  search: string
  sizeStep: number
  visibleCount: number
  scrollTop: number
}

const SCREEN_MEMORY_KEY = 'apw:prompts-screen-state'

function readScreenMemory(): ScreenMemory {
  const defaults: ScreenMemory = {
    category: ALL_CATEGORY,
    favoritesOnly: false,
    sortOrder: 'collection',
    search: '',
    sizeStep: 0,
    visibleCount: INITIAL_VISIBLE_COUNT,
    scrollTop: 0
  }
  try {
    const parsed = JSON.parse(sessionStorage.getItem(SCREEN_MEMORY_KEY) ?? '') as Partial<ScreenMemory>
    return {
      ...defaults,
      ...parsed,
      sortOrder: isSortOrder(parsed.sortOrder) ? parsed.sortOrder : 'collection',
      sizeStep: parsed.sizeStep === 1 || parsed.sizeStep === 2 ? parsed.sizeStep : 0,
      visibleCount: Math.max(INITIAL_VISIBLE_COUNT, parsed.visibleCount ?? 0),
      scrollTop: Math.max(0, parsed.scrollTop ?? 0)
    }
  } catch {
    return defaults
  }
}

function writeScreenMemory(value: ScreenMemory): void {
  try {
    sessionStorage.setItem(SCREEN_MEMORY_KEY, JSON.stringify(value))
  } catch {
    // Session storage can be unavailable in hardened renderer contexts.
  }
}

export interface MasonryPlacement {
  column: number
  top: number
}

/** The same shortest-current-column placement used by MasonryGridView.count. */
export function computeMasonryPlacements(
  heights: readonly number[],
  columns: number,
  gap: number
): { placements: MasonryPlacement[]; height: number } {
  const safeColumns = Math.max(1, Math.floor(columns))
  const columnHeights = Array.from({ length: safeColumns }, () => 0)
  const placements = heights.map((height) => {
    let column = 0
    for (let index = 1; index < safeColumns; index += 1) {
      if ((columnHeights[index] ?? 0) < (columnHeights[column] ?? 0)) column = index
    }
    const top = columnHeights[column] ?? 0
    columnHeights[column] = top + Math.max(0, height) + gap
    return { column, top }
  })
  return {
    placements,
    height: placements.length === 0 ? 0 : Math.max(...columnHeights) - gap
  }
}

function searchText(item: PromptItem): string {
  return [item.title, item.description, item.prompt, item.category, item.author]
    .filter((part): part is string => part !== null)
    .join('\n')
    .toLowerCase()
}

/** The column count at the Large step for `width`, plus the thumbnail size step, capped. */
export function gridColumns(width: number, sizeStep: number, layout: PromptsLayout): number {
  const base = columnsAt(layout.masonryColumns, width)
  return Math.max(1, Math.min(layout.masonryMaxColumns, base + sizeStep))
}

/**
 * Where a masonry card sits along the inline axis, as a translation from the container's
 * inline-start edge, which the cards are anchored to. Left to right that is `+offset`; right
 * to left the inline start is the right-hand edge, so the same column moves the other way.
 */
export function masonryInlineTranslate(column: number, itemWidth: number, gap: number, rtl: boolean): number {
  const offset = column * (itemWidth + gap)
  return rtl && offset !== 0 ? -offset : offset
}

/** Whether `el` lays out right to left: its nearest explicit `dir`, else its computed direction. */
function isRtl(el: Element): boolean {
  const host = el.closest('[dir="rtl"], [dir="ltr"]')
  if (host !== null) return host.getAttribute('dir') === 'rtl'
  return getComputedStyle(el).direction === 'rtl'
}

/** A filter: a kit chip with a count. */
function Chip({
  selected,
  onClick,
  children,
  label
}: {
  selected: boolean
  onClick: () => void
  children: ReactNode
  label: string
}): React.JSX.Element {
  return (
    <RippleButton
      aria-pressed={selected}
      aria-label={label}
      onClick={onClick}
      data-on={selected ? 'true' : undefined}
      className="kit-chip kit-focus motion-press-chip motion-lift-chip prompts-chip"
    >
      <span className="kit-chip-text">{children}</span>
    </RippleButton>
  )
}

function Preview({ item }: { item: PromptItem }): React.JSX.Element {
  const [failed, setFailed] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const image = item.images.find((url) => url.length > 0) ?? null

  return (
    <div className="prompts-card-media" data-testid="card-preview">
      {image !== null && !failed ? (
        <div className={loaded ? '' : 'aspect-video'}>
          {!loaded && (
            <span className="prompts-card-media-center">
              <Spinner size={22} label="Loading preview" />
            </span>
          )}
          <img
            src={image}
            alt=""
            loading="lazy"
            onLoad={() => setLoaded(true)}
            onError={() => setFailed(true)}
            className={loaded ? 'block h-auto w-full' : 'absolute h-0 w-0 opacity-0'}
          />
        </div>
      ) : (
        <div className="prompts-card-fallback aspect-video" aria-hidden="true">
          <AutoAwesomeIcon size={32} />
        </div>
      )}
    </div>
  )
}

function PromptCard({
  item,
  isFavorite,
  onSelect,
  onUse,
  onToggleFavorite
}: {
  item: PromptItem
  isFavorite: boolean
  onSelect: () => void
  onUse: () => void
  onToggleFavorite: () => void
}): React.JSX.Element {
  const activate = (event: ReactKeyboardEvent<HTMLElement>): void => {
    if (event.target !== event.currentTarget) return
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      onSelect()
    }
  }

  const copy = async (): Promise<void> => {
    try {
      await navigator.clipboard?.writeText(item.prompt)
      showSnackbar('Prompt copied to clipboard.', 2000)
    } catch {
      showSnackbar('Could not copy the prompt.')
    }
  }

  return (
    <article
      role="button"
      tabIndex={0}
      aria-label={`Open ${item.title}`}
      onClick={onSelect}
      onKeyDown={activate}
      className="prompts-card kit-focus motion-lift-card"
      data-favorite={isFavorite ? 'true' : undefined}
      data-testid="library-card"
    >
      <Preview item={item} />
      <div className="prompts-card-body">
        <div className="prompts-card-title-row">
          <h3 className="prompts-card-title" dir="auto">
            {item.title}
          </h3>
          <Badge className="prompts-card-tag">
            <span dir="auto">{item.category}</span>
          </Badge>
        </div>
        {item.description !== null && item.description.length > 0 && (
          <p className="prompts-card-description" dir="auto">
            {item.description}
          </p>
        )}
      </div>
      <div className="prompts-card-foot">
        <Button
          size="sm"
          variant="tonal"
          className="prompts-card-use"
          onClick={(event) => {
            event.stopPropagation()
            onUse()
          }}
        >
          <ChatBubbleOutlineIcon size={14} />
          <span className="truncate">Use</span>
        </Button>
        <IconButton
          size="sm"
          className="prompts-card-favorite"
          label={isFavorite ? 'Remove from favorites' : 'Add to favorites'}
          onClick={(event) => {
            event.stopPropagation()
            onToggleFavorite()
          }}
        >
          {isFavorite ? <StarFilledIcon size={16} /> : <StarBorderIcon size={16} />}
        </IconButton>
        <IconButton
          size="sm"
          label="Copy prompt"
          onClick={(event) => {
            event.stopPropagation()
            void copy()
          }}
        >
          <CopyIcon size={16} />
        </IconButton>
      </div>
    </article>
  )
}

/**
 * The library's masonry: every card is measured and placed in the shortest column from
 * JavaScript, as MasonryGridView does. The cards are anchored to the container's inline-start
 * edge and translated along the inline axis, so a right-to-left window fills its columns from
 * the right. A change of the document's direction lays the cards out again.
 */
function MeasuredMasonry({
  columns,
  gap,
  layoutKey,
  onWidth,
  children
}: {
  columns: number
  gap: number
  layoutKey: string
  onWidth: (width: number) => void
  children: ReactNode
}): React.JSX.Element {
  const containerRef = useRef<HTMLDivElement | null>(null)

  useLayoutEffect(() => {
    const container = containerRef.current
    if (container === null) return
    let frame: number | null = null

    const layout = (): void => {
      frame = null
      const width = container.getBoundingClientRect().width
      onWidth(width)
      const rtl = isRtl(container)
      const itemWidth = Math.max(0, (width - gap * (columns - 1)) / columns)
      const nodes = [...container.querySelectorAll<HTMLElement>('[data-masonry-item]')]
      for (const node of nodes) node.style.width = `${itemWidth}px`
      const measured = nodes.map((node) => node.getBoundingClientRect().height)
      const result = computeMasonryPlacements(measured, columns, gap)
      nodes.forEach((node, index) => {
        const placement = result.placements[index]
        if (placement === undefined) return
        const inline = masonryInlineTranslate(placement.column, itemWidth, gap, rtl)
        node.style.transform = `translate3d(${inline}px, ${placement.top}px, 0)`
        node.dataset['masonryColumn'] = String(placement.column)
        node.dataset['masonryTop'] = String(placement.top)
      })
      container.dataset['masonryDir'] = rtl ? 'rtl' : 'ltr'
      container.style.height = `${result.height}px`
    }
    const schedule = (): void => {
      if (frame !== null) cancelAnimationFrame(frame)
      frame = requestAnimationFrame(layout)
    }

    const nodes = [...container.querySelectorAll<HTMLElement>('[data-masonry-item]')]
    let observer: ResizeObserver | null = null
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(schedule)
      observer.observe(container)
      nodes.forEach((node) => observer?.observe(node))
    } else {
      window.addEventListener('resize', schedule)
    }
    const direction = typeof MutationObserver === 'undefined' ? null : new MutationObserver(schedule)
    direction?.observe(document.documentElement, { attributes: true, attributeFilter: ['dir'] })
    schedule()
    return () => {
      if (frame !== null) cancelAnimationFrame(frame)
      observer?.disconnect()
      direction?.disconnect()
      window.removeEventListener('resize', schedule)
    }
  }, [columns, gap, layoutKey, onWidth])

  return (
    <div ref={containerRef} className="prompts-masonry" data-testid="libraries-grid" data-columns={columns}>
      {children}
    </div>
  )
}

export function LibrariesScreen({
  universalDataLoader = () => window.api.universalPrompts.load(),
  onSelectItem,
  onUseItem
}: LibrariesScreenProps = {}): React.JSX.Element {
  const library = usePromptLibraryStore()
  const favorites = library.favoritePromptIds
  const layout = PROMPTS_LAYOUT
  const [initialMemory] = useState(readScreenMemory)
  const [data, setData] = useState<UniversalPromptData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [category, setCategory] = useState(initialMemory.category)
  const [favoritesOnly, setFavoritesOnly] = useState(initialMemory.favoritesOnly)
  const [sortOrder, setSortOrder] = useState<SortOrder>(initialMemory.sortOrder)
  const [rawSearch, setRawSearch] = useState(initialMemory.search)
  const [search, setSearch] = useState(initialMemory.search)
  const [sizeStep, setSizeStep] = useState(initialMemory.sizeStep)
  const [visibleCount, setVisibleCount] = useState(initialMemory.visibleCount)
  const [gridWidth, setGridWidth] = useState(0)
  const searchTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const started = useRef(false)
  const scrollRef = useRef<HTMLDivElement | null>(null)

  const load = useCallback(async (): Promise<void> => {
    setLoading(true)
    setError(null)
    void usePromptLibraryStore.getState().initialize()
    try {
      setData(await universalDataLoader())
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      setLoading(false)
    }
  }, [universalDataLoader])

  useEffect(() => {
    if (started.current) return
    started.current = true
    void load()
  }, [load])

  useEffect(
    () => () => {
      if (searchTimer.current !== null) clearTimeout(searchTimer.current)
    },
    []
  )

  const remember = useCallback(
    (scrollTop: number): void => {
      writeScreenMemory({ category, favoritesOnly, sortOrder, search, sizeStep, visibleCount, scrollTop })
    },
    [category, favoritesOnly, search, sizeStep, sortOrder, visibleCount]
  )

  useEffect(() => {
    remember(scrollRef.current?.scrollTop ?? initialMemory.scrollTop)
  }, [initialMemory.scrollTop, remember])

  useEffect(() => {
    if (loading) return
    const frame = requestAnimationFrame(() => {
      if (scrollRef.current !== null) scrollRef.current.scrollTop = initialMemory.scrollTop
    })
    return () => cancelAnimationFrame(frame)
  }, [initialMemory.scrollTop, loading])

  const items = useMemo(() => (data === null ? [] : promptItems(data)), [data])
  const favoriteCount = useMemo(
    () => items.filter((item) => favorites.has(item.favoriteId)).length,
    [favorites, items]
  )

  const filtered = useMemo(() => {
    const query = search.trim().toLowerCase()
    const result = items.filter(
      (item) =>
        (category === ALL_CATEGORY || item.category === category) &&
        (!favoritesOnly || favorites.has(item.favoriteId)) &&
        (query.length === 0 || searchText(item).includes(query))
    )
    if (sortOrder === 'titleAsc') {
      result.sort((left, right) => left.title.toLowerCase().localeCompare(right.title.toLowerCase()))
    }
    return result
  }, [category, favorites, favoritesOnly, items, search, sortOrder])

  /** Another set of cards starts from its first one. */
  const startOver = (): void => {
    setVisibleCount(INITIAL_VISIBLE_COUNT)
    if (scrollRef.current !== null) scrollRef.current.scrollTop = 0
  }

  const changeSearch = (value: string): void => {
    setRawSearch(value)
    if (searchTimer.current !== null) clearTimeout(searchTimer.current)
    searchTimer.current = null
    const commit = (): void => {
      setSearch(value)
      startOver()
    }
    if (value.length === 0) commit()
    else searchTimer.current = setTimeout(commit, 500)
  }

  const resetFilters = (): void => {
    changeSearch('')
    setCategory(ALL_CATEGORY)
    setFavoritesOnly(false)
  }

  const chooseCategory = (next: string): void => {
    setCategory(next)
    startOver()
  }

  if (loading) {
    return (
      <div className="prompts-state" role="status" aria-label="Loading prompts">
        <Spinner size={28} />
      </div>
    )
  }

  const failure = error ?? library.initializationError
  if (failure !== null) {
    return (
      <div className="prompts-state" role="alert">
        <span className="prompts-state-glyph" aria-hidden="true">
          <ErrorIcon size={36} />
        </span>
        <p className="prompts-state-text">{failure}</p>
        <FilledButton onClick={() => void load()}>Try again</FilledButton>
      </div>
    )
  }

  const visibleItems = filtered.slice(0, visibleCount)
  const canLoadMore = visibleItems.length < filtered.length
  const loadMore = (): void => {
    if (canLoadMore) setVisibleCount((count) => count + LOAD_MORE_STEP)
  }

  return (
    <section className="prompts-screen" aria-label="Prompts" data-testid="libraries-screen">
      <StudioHeader title="Prompts" subtitle="Universal prompts collection" testId="prompts-header" />

      <div className="prompts-filters">
        <div className="prompts-toolbar">
          <span className="kit-field-wrap prompts-search">
            <span className="kit-field-leading" aria-hidden="true">
              <SearchIcon size={16} />
            </span>
            <input
              value={rawSearch}
              dir="auto"
              onChange={(event) => changeSearch(event.target.value)}
              placeholder="Search prompts..."
              aria-label="Search prompts"
              className="kit-field kit-focus-field prompts-search-input"
              data-leading="true"
            />
            <span className="prompts-search-trailing">
              {rawSearch.length > 0 ? (
                <IconButton size="sm" label="Clear" onClick={() => changeSearch('')}>
                  <ClearIcon size={16} />
                </IconButton>
              ) : null}
            </span>
          </span>
          <Badge className="prompts-count">
            {filtered.length} of {items.length}
          </Badge>
          <SegmentedControl
            label="Thumbnail size"
            size="sm"
            value={String(sizeStep)}
            onChange={(next) => setSizeStep(Number(next))}
            options={[
              { value: '0', label: 'L', ariaLabel: 'Large thumbnails' },
              { value: '1', label: 'M', ariaLabel: 'Medium thumbnails' },
              { value: '2', label: 'S', ariaLabel: 'Small thumbnails' }
            ]}
          />
          <Select
            aria-label="Sort prompts"
            className="prompts-sort"
            value={sortOrder}
            onValueChange={(value) => {
              if (!isSortOrder(value)) return
              setSortOrder(value)
              startOver()
            }}
            options={Object.entries(SORT_LABELS).map(([value, label]) => ({ value, label }))}
          />
        </div>

        <nav className="prompts-chips" aria-label="Prompt categories">
          <Chip
            selected={favoritesOnly}
            onClick={() => {
              setFavoritesOnly((only) => !only)
              startOver()
            }}
            label={`Favorites, ${favoriteCount} prompts`}
          >
            <span className="prompts-chip-inline">
              {favoritesOnly ? <StarFilledIcon size={14} /> : <StarBorderIcon size={14} />}
              Favorites ({favoriteCount})
            </span>
          </Chip>
          <Chip
            selected={category === ALL_CATEGORY}
            onClick={() => chooseCategory(ALL_CATEGORY)}
            label={`All categories, ${items.length} prompts`}
          >
            All ({items.length})
          </Chip>
          {Object.entries(data?.groups ?? {}).map(([group, prompts]) => (
            <Chip
              key={group}
              selected={category === group}
              onClick={() => chooseCategory(group)}
              label={`${group}, ${prompts.length} prompts`}
            >
              <span dir="auto">{group}</span> ({prompts.length})
            </Chip>
          ))}
        </nav>
      </div>

      <div
        ref={scrollRef}
        className="prompts-scroll"
        onScroll={(event) => {
          const node = event.currentTarget
          remember(node.scrollTop)
          if (node.scrollTop + node.clientHeight >= node.scrollHeight - 500) loadMore()
        }}
      >
        {visibleItems.length === 0 ? (
          <div className="prompts-empty">
            <EmptyState
              icon={<SearchOffIcon size={40} />}
              title="No prompts found"
              subtitle={
                favoritesOnly && favoriteCount === 0
                  ? 'Star a prompt to keep it here.'
                  : 'Try another search or category.'
              }
            />
            <FilledButton onClick={resetFilters}>Reset</FilledButton>
          </div>
        ) : (
          <div className="prompts-grid-wrap">
            <MeasuredMasonry
              columns={gridColumns(gridWidth, sizeStep, layout)}
              gap={layout.masonryGap}
              layoutKey={visibleItems.map((item) => item.id).join('|')}
              onWidth={setGridWidth}
            >
              {visibleItems.map((item) => (
                <div key={item.id} data-masonry-item className="prompts-masonry-item">
                  <PromptCard
                    item={item}
                    isFavorite={favorites.has(item.favoriteId)}
                    onSelect={() => onSelectItem?.(item)}
                    onUse={() => onUseItem?.(item)}
                    onToggleFavorite={() => {
                      void library.togglePromptFavorite(item.favoriteId).catch((cause: unknown) => {
                        showSnackbar(cause instanceof Error ? cause.message : String(cause))
                      })
                    }}
                  />
                </div>
              ))}
            </MeasuredMasonry>
            {canLoadMore && (
              <Button variant="text" className="prompts-load-more" onClick={loadMore}>
                Load more prompts
              </Button>
            )}
          </div>
        )}
      </div>
    </section>
  )
}
