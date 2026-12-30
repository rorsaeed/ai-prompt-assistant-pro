import { useEffect, useMemo, useRef, useState } from 'react'
import { useConfigStore } from '../../stores/config'
import {
  categoryForPrompt,
  examplesForPrompt,
  promptCategories,
  promptsByCategory,
  typesForPrompt,
  usePromptStore
} from '../../stores/prompts'
import { PROMPTS_LAYOUT, browserFiltersCollapsedHeight, useDesignLayout } from '../../theme/layout'
import { ConfirmDialog } from '../ui/ConfirmDialog'
import { Dialog, DialogActions } from '../ui/Dialog'
import { Menu, MenuPopup, MenuRadioGroup, MenuRadioItem, MenuTrigger } from '../ui/Menu'
import { Badge, Button, Divider, FilterChip, IconButton, TextField } from '../ui/controls'
import { showSnackbar } from '../ui/Snackbar'
import { EmptyState, MiniBadge, TypeChip } from '../ui/feedback'
import { RippleSurface } from '../Ripple'
import {
  AddIcon,
  CheckCircleIcon,
  CloseIcon,
  CopyIcon,
  DeleteIcon,
  ExpandMoreIcon,
  FilterOffIcon,
  InfoIcon,
  MosaicIcon,
  SearchIcon,
  SearchOffIcon,
  SortIcon,
  StarBorderIcon,
  StarFilledIcon,
  TouchAppIcon,
  TuneIcon
} from '../icons'
import { TYPE_ORDER, typeChipColor } from './type-colors'

/**
 * Complements — rather than replaces — the compact selector in the sidebar: it
 * adds full-text search, multi-dimensional filtering, favourites, and a detail pane.
 *
 * Drawn from the kit, one paint in every design; every look
 * is a `spb-*` class in browser.css, and the sizes JavaScript reads (the filter band, the list
 * column) come from the layout table.
 */

type SortOrder = 'category' | 'nameAsc' | 'recent' | 'relevance'

const SORT_LABELS: Record<SortOrder, string> = {
  category: 'By category',
  nameAsc: 'Name (A–Z)',
  recent: 'Recently used',
  relevance: 'Best match'
}

const SORT_ORDERS = Object.keys(SORT_LABELS) as SortOrder[]

function isSortOrder(value: unknown): value is SortOrder {
  return typeof value === 'string' && Object.hasOwn(SORT_LABELS, value)
}

type SourceFilter = 'all' | 'builtIn' | 'custom'

interface PromptEntry {
  name: string
  category: string
  types: string[]
  isCustom: boolean
}

export function SystemPromptBrowser({
  open,
  onClose,
  initialCategory
}: {
  open: boolean
  onClose: () => void
  initialCategory?: string
}): React.JSX.Element {
  const promptState = usePromptStore()
  const config = useConfigStore((s) => s.config)
  const patch = useConfigStore((s) => s.patch)
  const layout = PROMPTS_LAYOUT
  // The kit chip is `--control-h-sm` tall, a density value that still follows the design.
  const chipHeight = useDesignLayout().controlHeightSm

  const [rawSearch, setRawSearch] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const debounce = useRef<ReturnType<typeof setTimeout> | null>(null)

  const [selectedCategories, setSelectedCategories] = useState<Set<string>>(
    () => new Set(initialCategory === undefined ? [] : [initialCategory])
  )
  const [selectedTypes, setSelectedTypes] = useState<Set<string>>(new Set())
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>('all')
  const [favoritesOnly, setFavoritesOnly] = useState(false)
  const [recentOnly, setRecentOnly] = useState(false)
  const [sortOrder, setSortOrder] = useState<SortOrder>('category')
  const [filtersExpanded, setFiltersExpanded] = useState(false)
  const [selectedPromptName, setSelectedPromptName] = useState<string | null>(null)
  const [deleteTarget, setDeleteTarget] = useState<string | null>(null)

  // The search debounce never outlives the component.
  useEffect(
    () => () => {
      if (debounce.current !== null) clearTimeout(debounce.current)
    },
    []
  )

  /**
   * `SystemPromptBrowserScreen.show` calls `showDialog`,
   * which builds a fresh
   * `_SystemPromptBrowserScreenState` every time — so every field initialiser at:
   * 113-126 is back to its default on each open.
   *
   * This component is mounted for the app's lifetime (only the portal's subtree
   * unmounts), so the whole filter set has to be reset explicitly. Without it a
   * user who filtered to "Custom + favourites" and closed would reopen to a
   * silently truncated catalog with no visible reason.
   */
  useEffect(() => {
    if (!open) return
    if (debounce.current !== null) clearTimeout(debounce.current)
    setSelectedPromptName(promptState.currentPromptName)
    setRawSearch('')
    setSearchQuery('')
    setSelectedCategories(new Set(initialCategory === undefined ? [] : [initialCategory]))
    setSelectedTypes(new Set())
    setSourceFilter('all')
    setFavoritesOnly(false)
    setRecentOnly(false)
    setSortOrder('category')
    setFiltersExpanded(false)
    setDeleteTarget(null)
    // Only when the dialog opens.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open])

  const allEntries = useMemo<PromptEntry[]>(() => {
    const byCategory = promptsByCategory(promptState)
    const entries: PromptEntry[] = []
    for (const category of promptCategories(promptState)) {
      for (const name of Object.keys(byCategory[category] ?? {})) {
        entries.push({
          name,
          category,
          types: typesForPrompt(promptState, name),
          isCustom: promptState.customPromptNames.has(name)
        })
      }
    }
    return entries
  }, [promptState])

  const advancedFilterCount = selectedCategories.size + selectedTypes.size
  const hasActiveFilters =
    searchQuery.length > 0 ||
    advancedFilterCount > 0 ||
    sourceFilter !== 'all' ||
    favoritesOnly ||
    recentOnly

  // A query implicitly switches category grouping to relevance ranking.
  const effectiveSort: SortOrder =
    searchQuery.length > 0 && sortOrder === 'category' ? 'relevance' : sortOrder

  const relevance = (entry: PromptEntry): number => {
    if (searchQuery.length === 0) return 0
    const name = entry.name.toLowerCase()
    if (name.startsWith(searchQuery)) return 100
    if (name.includes(searchQuery)) return 60
    return 10
  }

  const filtered = useMemo(() => {
    const tokens =
      searchQuery.length === 0 ? [] : searchQuery.split(/\s+/).filter((t) => t.length > 0)

    const result = allEntries.filter((entry) => {
      if (selectedCategories.size > 0 && !selectedCategories.has(entry.category)) return false
      if (selectedTypes.size > 0 && !entry.types.some((t) => selectedTypes.has(t))) return false
      if (sourceFilter === 'custom' && !entry.isCustom) return false
      if (sourceFilter === 'builtIn' && entry.isCustom) return false
      if (favoritesOnly && !promptState.favoritePromptNames.has(entry.name)) return false
      if (recentOnly && !promptState.recentPromptNames.includes(entry.name)) return false
      if (tokens.length > 0) {
        const haystack = promptState.searchHaystacks[entry.name] ?? ''
        if (!tokens.every((t) => haystack.includes(t))) return false
      }
      return true
    })

    switch (effectiveSort) {
      case 'category':
        // Already in provider category order.
        break
      case 'nameAsc':
        result.sort((a, b) => a.name.toLowerCase().localeCompare(b.name.toLowerCase()))
        break
      case 'recent': {
        const recents = promptState.recentPromptNames
        const rank = (name: string): number => {
          const index = recents.indexOf(name)
          return index < 0 ? recents.length + 1 : index
        }
        result.sort((a, b) => {
          const byRank = rank(a.name) - rank(b.name)
          return byRank !== 0 ? byRank : a.name.localeCompare(b.name)
        })
        break
      }
      case 'relevance':
        result.sort((a, b) => {
          const byScore = relevance(b) - relevance(a)
          return byScore !== 0 ? byScore : a.name.localeCompare(b.name)
        })
        break
    }
    return result
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    allEntries,
    effectiveSort,
    favoritesOnly,
    promptState,
    recentOnly,
    searchQuery,
    selectedCategories,
    selectedTypes,
    sourceFilter
  ])

  const clearFilters = (): void => {
    if (debounce.current !== null) clearTimeout(debounce.current)
    setRawSearch('')
    setSearchQuery('')
    setSelectedCategories(new Set())
    setSelectedTypes(new Set())
    setSourceFilter('all')
    setFavoritesOnly(false)
    setRecentOnly(false)
  }

  const applyPrompt = (name: string): void => {
    void promptState.selectPrompt(name)
    void patch({ last_system_prompt_name: name })
    onClose()
  }

  const categories = promptCategories(promptState)
  const categoryCounts = new Map<string, number>()
  const typeCounts = new Map<string, number>()
  for (const entry of allEntries) {
    categoryCounts.set(entry.category, (categoryCounts.get(entry.category) ?? 0) + 1)
    for (const type of entry.types) typeCounts.set(type, (typeCounts.get(type) ?? 0) + 1)
  }
  const customCount = allEntries.filter((e) => e.isCustom).length
  const sortedTypes = [...typeCounts.keys()].sort((a, b) => {
    const ai = TYPE_ORDER.indexOf(a)
    const bi = TYPE_ORDER.indexOf(b)
    return (ai < 0 ? TYPE_ORDER.length : ai) - (bi < 0 ? TYPE_ORDER.length : bi)
  })

  const grouped = effectiveSort === 'category' && searchQuery.length === 0

  return (
    <Dialog
      open={open}
      onClose={onClose}
      label="System Prompt Browser"
      maxWidth={1500}
      maxHeight={1000}
      testId="system-prompt-browser"
    >
      <div className="spb-root">
        {/* Header */}
        <div className="spb-head">
          <span className="spb-head-icon" aria-hidden="true">
            <MosaicIcon size={18} />
          </span>
          <div className="spb-head-text">
            <h2 className="spb-title">System Prompt Browser</h2>
            <p className="spb-subtitle">
              {allEntries.length} prompts · {categories.length} categories
            </p>
          </div>
          <Badge tone="accent" testId="browser-count">
            {filtered.length} of {allEntries.length}
          </Badge>
          <IconButton label="Close" onClick={onClose}>
            <CloseIcon size={18} />
          </IconButton>
        </div>

        {/* Toolbar */}
        <div className="spb-toolbar">
          <TextField
            className="spb-search"
            leading={<SearchIcon size={16} />}
            data-testid="browser-search"
            aria-label="Search prompts"
            dir="auto"
            placeholder="Search names, content, types…"
            value={rawSearch}
            onChange={(event) => {
              const value = event.target.value
              setRawSearch(value)
              if (debounce.current !== null) clearTimeout(debounce.current)
              if (value.length === 0) {
                setSearchQuery('')
                return
              }
              debounce.current = setTimeout(() => {
                setSearchQuery(value.trim().toLowerCase())
              }, 220)
            }}
          />

          <Menu>
            <MenuTrigger
              render={
                <Button
                  variant="outlined"
                  aria-label="Sort"
                  tooltip="Sort"
                  data-testid="browser-sort"
                />
              }
            >
              <SortIcon size={16} />
              {SORT_LABELS[sortOrder]}
            </MenuTrigger>
            <MenuPopup label="Sort" align="end" className="spb-sort-menu">
              <MenuRadioGroup
                value={sortOrder}
                onValueChange={(value: unknown) => {
                  if (isSortOrder(value)) setSortOrder(value)
                }}
              >
                {SORT_ORDERS.map((order) => (
                  <MenuRadioItem key={order} value={order} closeOnClick>
                    {SORT_LABELS[order]}
                  </MenuRadioItem>
                ))}
              </MenuRadioGroup>
            </MenuPopup>
          </Menu>

          <Button
            variant="text"
            data-testid="browser-filters-toggle"
            aria-expanded={filtersExpanded}
            onClick={() => setFiltersExpanded((v) => !v)}
          >
            {filtersExpanded ? <ExpandMoreIcon size={16} /> : <TuneIcon size={16} />}
            {advancedFilterCount > 0 ? `Filters (${advancedFilterCount})` : 'Filters'}
          </Button>

          {hasActiveFilters ? (
            <Button variant="text" onClick={clearFilters} data-testid="browser-clear-filters">
              <FilterOffIcon size={16} />
              Clear filters
            </Button>
          ) : null}
        </div>

        {/* Filter chip rows — hard-bounded so they can never squeeze the list out
            of the window; overflow scrolls instead. */}
        <div
          className="spb-filters"
          style={{
            maxBlockSize: filtersExpanded
              ? layout.browserFilters.expandedMax
              : browserFiltersCollapsedHeight(layout, chipHeight),
            paddingBlock: layout.browserFilters.collapsedPaddingBlock
          }}
        >
          <div className="spb-filter-rows">
            <ChipRow>
              <FilterChip
                label={`Favorites (${promptState.favoritePromptNames.size})`}
                selected={favoritesOnly}
                onToggle={setFavoritesOnly}
                testId="filter-favorites"
              />
              <FilterChip
                label={`Recently used (${promptState.recentPromptNames.length})`}
                selected={recentOnly}
                onToggle={setRecentOnly}
                testId="filter-recent"
              />
              <span className="spb-chip-sep" aria-hidden="true" />
              <FilterChip
                label="Built-in"
                selected={sourceFilter === 'builtIn'}
                onToggle={(v) => setSourceFilter(v ? 'builtIn' : 'all')}
                testId="filter-builtin"
              />
              <FilterChip
                label={`Custom (${customCount})`}
                selected={sourceFilter === 'custom'}
                onToggle={(v) => setSourceFilter(v ? 'custom' : 'all')}
                testId="filter-custom"
              />
            </ChipRow>

            {filtersExpanded ? (
              <>
                <ChipRow label="Category">
                  {categories.map((category) => (
                    <FilterChip
                      key={category}
                      label={`${category} (${categoryCounts.get(category) ?? 0})`}
                      selected={selectedCategories.has(category)}
                      onToggle={(v) =>
                        setSelectedCategories((current) => toggled(current, category, v))
                      }
                    />
                  ))}
                </ChipRow>
                <ChipRow label="Type">
                  {sortedTypes.map((type) => (
                    <FilterChip
                      key={type}
                      label={`${type} (${typeCounts.get(type) ?? 0})`}
                      selected={selectedTypes.has(type)}
                      accent={typeChipColor(type)}
                      onToggle={(v) => setSelectedTypes((current) => toggled(current, type, v))}
                    />
                  ))}
                </ChipRow>
              </>
            ) : null}
          </div>
        </div>

        <Divider />

        <div className="spb-body">
          {/* Master list */}
          <div
            className="spb-list"
            data-testid="browser-list"
            style={{ inlineSize: layout.browserListWidth }}
          >
            {filtered.length === 0 ? (
              <EmptyState
                icon={<SearchOffIcon size={40} />}
                title="No prompts match"
                subtitle="Try a different search or clear some filters."
              />
            ) : (
              filtered.map((entry, index) => {
                const showHeader =
                  grouped && (index === 0 || filtered[index - 1]!.category !== entry.category)
                const isSelected = selectedPromptName === entry.name
                const isCurrent = promptState.currentPromptName === entry.name
                const isFavorite = promptState.favoritePromptNames.has(entry.name)
                return (
                  <div key={entry.name}>
                    {showHeader ? (
                      <div className="spb-eyebrow spb-group-label">{entry.category}</div>
                    ) : null}
                    <RippleSurface
                      role="option"
                      tabIndex={0}
                      aria-selected={isSelected}
                      data-current={isCurrent ? 'true' : undefined}
                      data-testid={`browser-prompt-${entry.name}`}
                      className="spb-row kit-focus"
                      onClick={() => setSelectedPromptName(entry.name)}
                      onKeyDown={(event) => {
                        if (event.key === 'Enter' || event.key === ' ') {
                          event.preventDefault()
                          setSelectedPromptName(entry.name)
                        }
                      }}
                    >
                      <div className="spb-row-main">
                        <div className="spb-row-title">
                          {isCurrent ? (
                            <CheckCircleIcon size={14} className="spb-current-mark" />
                          ) : null}
                          <span className="spb-row-name" dir="auto">
                            {entry.name}
                          </span>
                          {entry.isCustom ? <MiniBadge label="Custom" tone="info" /> : null}
                        </div>
                        {entry.types.length > 0 ? (
                          <div className="spb-row-types">
                            {entry.types.map((type) => (
                              <TypeChip key={type} type={type} />
                            ))}
                          </div>
                        ) : null}
                      </div>
                      <IconButton
                        label={isFavorite ? 'Remove favorite' : 'Add favorite'}
                        size="sm"
                        onClick={(event) => {
                          event.stopPropagation()
                          void promptState.toggleFavoritePrompt(entry.name)
                        }}
                      >
                        {isFavorite ? (
                          <StarFilledIcon size={14} className="spb-star-on" />
                        ) : (
                          <StarBorderIcon size={14} />
                        )}
                      </IconButton>
                    </RippleSurface>
                  </div>
                )
              })
            )}
          </div>

          <Divider orientation="vertical" />

          {/* Detail pane */}
          <div className="spb-detail">
            {selectedPromptName === null ||
            !Object.hasOwn(promptState.allPrompts, selectedPromptName) ? (
              <EmptyState
                icon={<TouchAppIcon size={40} />}
                title="Select a prompt"
                subtitle="Pick a prompt on the left to see what it does."
              />
            ) : (
              <DetailPane
                name={selectedPromptName}
                onDelete={() => setDeleteTarget(selectedPromptName)}
                onApply={() => applyPrompt(selectedPromptName)}
                autoSystemPrompt={config?.auto_system_prompt ?? true}
              />
            )}
          </div>
        </div>
      </div>

      <ConfirmDialog
        open={deleteTarget !== null}
        title="Delete prompt?"
        label="Delete prompt?"
        message={`"${deleteTarget ?? ''}" will be permanently removed.`}
        confirmLabel="Delete"
        destructive
        confirmTestId="browser-delete-confirm"
        maxWidth={400}
        onCancel={() => setDeleteTarget(null)}
        onConfirm={() => {
          const target = deleteTarget
          setDeleteTarget(null)
          if (target === null) return
          void promptState.deletePrompt(target)
          if (selectedPromptName === target) setSelectedPromptName(null)
        }}
      />
    </Dialog>
  )
}

function toggled(current: Set<string>, value: string, add: boolean): Set<string> {
  const next = new Set(current)
  if (add) next.add(value)
  else next.delete(value)
  return next
}

function ChipRow({
  children,
  label
}: {
  children: React.ReactNode
  /** The row's eyebrow; the first row (favourites and source) has none. */
  label?: string
}): React.JSX.Element {
  return (
    <div
      className="spb-chip-row"
      role={label !== undefined ? 'group' : undefined}
      aria-label={label}
    >
      {label !== undefined ? (
        <span className="spb-eyebrow spb-chip-row-label" aria-hidden="true">
          {label}
        </span>
      ) : null}
      {children}
    </div>
  )
}

function DetailPane({
  name,
  onDelete,
  onApply,
  autoSystemPrompt
}: {
  name: string
  onDelete: () => void
  onApply: () => void
  autoSystemPrompt: boolean
}): React.JSX.Element {
  const promptState = usePromptStore()
  const examples = examplesForPrompt(promptState, name)
  const types = typesForPrompt(promptState, name)
  const isCustom = promptState.customPromptNames.has(name)
  const isFavorite = promptState.favoritePromptNames.has(name)
  const content = promptState.allPrompts[name] ?? ''

  return (
    <>
      <div className="spb-detail-scroll">
        <div className="spb-detail-head">
          <h3 className="spb-detail-name" dir="auto">
            {name}
          </h3>
          <IconButton
            label={isFavorite ? 'Remove favorite' : 'Add to favorites'}
            onClick={() => void promptState.toggleFavoritePrompt(name)}
          >
            {isFavorite ? <StarFilledIcon size={18} className="spb-star-on" /> : <StarBorderIcon size={18} />}
          </IconButton>
          {isCustom ? (
            <IconButton
              label="Delete this custom prompt"
              data-testid="browser-delete-prompt"
              onClick={onDelete}
            >
              <DeleteIcon size={18} className="spb-danger-glyph" />
            </IconButton>
          ) : null}
        </div>

        <div className="spb-detail-meta">
          <MiniBadge label={categoryForPrompt(promptState, name)} tone="accent" />
          {isCustom ? <MiniBadge label="Custom" tone="info" /> : null}
          {types.map((type) => (
            <TypeChip key={type} type={type} />
          ))}
        </div>

        <section className="spb-section">
          <SectionLabel>Prompt content</SectionLabel>
          <div className="spb-content">
            <p
              className="spb-content-text selectable"
              data-testid="browser-prompt-content"
              dir="auto"
            >
              {content.length === 0 ? '(empty)' : content}
            </p>
            <span className="spb-content-copy">
              <IconButton
                label="Copy prompt"
                size="sm"
                onClick={() => {
                  void navigator.clipboard.writeText(content)
                  showSnackbar('Prompt copied')
                }}
              >
                <CopyIcon size={14} />
              </IconButton>
            </span>
          </div>
        </section>

        {examples.length > 0 ? (
          <section className="spb-section">
            <SectionLabel>Example inputs</SectionLabel>
            <ul className="spb-examples">
              {examples.map((example) => (
                <li key={example} className="spb-example">
                  <span className="spb-example-mark" aria-hidden="true">
                    •
                  </span>
                  <span dir="auto">{example}</span>
                </li>
              ))}
            </ul>
          </section>
        ) : null}
      </div>

      <DialogActions>
        {autoSystemPrompt ? (
          <div className="spb-foot-note">
            <InfoIcon size={14} />
            <span>Auto System Prompt is on — it will override this choice at generation time.</span>
          </div>
        ) : null}
        <Button variant="primary" onClick={onApply} data-testid="browser-use-prompt">
          Use this prompt
        </Button>
      </DialogActions>
    </>
  )
}

function SectionLabel({ children }: { children: React.ReactNode }): React.JSX.Element {
  return <span className="spb-eyebrow">{children}</span>
}

/**
 * `TypeChip`, `MiniBadge` and `EmptyState` moved to the shared kit; they are
 * re-exported here so the old import path keeps working.
 */
export { EmptyState, MiniBadge, TypeChip }

export { AddIcon }
