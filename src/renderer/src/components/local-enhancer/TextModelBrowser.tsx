import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type RefObject } from 'react'
import type { LocalEnhancerModelList } from '@shared/ipc'
import { formatStorageBytes } from '@shared/storage-bytes'
import { MODEL_WINDOW_LAYOUT } from '../../theme/layout'
import { AddIcon, CloseIcon, FilterOffIcon, SearchIcon, SearchOffIcon, TuneIcon } from '../icons'

import { Button, Checkbox, IconButton } from '../ui/controls'
import { Badge } from '../ui/feedback'
import { Select } from '../ui/Select'
import { LOCAL_ENHANCER_HUB_CHECKED_HINT } from './local-enhancer-hub-list'
import { localEnhancerCatalogReadLine, type LocalModelStateKind } from './local-enhancer-model-list'
import { LocalModelStateGlyph } from './LocalModelStateGlyph'
import {
  findTextModels,
  NO_TEXT_MODEL_FILTERS,
  TEXT_MODEL_SORTS,
  textModelFacets,
  textModelFiltersInUse,
  textModelFitWords,
  textModelLine,
  textModelMark,
  textModelMarks,
  textModelsCountLine,
  toggleTextModelFilter,
  type TextModel,
  type TextModelFacetView,
  type TextModelFacet,
  type TextModelFilters,
  type TextModelGroup,
  type TextModelSort
} from './text-model-library'
import { TextModelCard } from './TextModelCard'
import type { ModelListChoice } from './use-this-model'

import { keyMovesList, moveIndex, type ListKey } from '../model-window/model-window'
import { Marked } from '../model-window/parts'
import '../model-window/model-window.css'
import './local-enhancer-models.css'

/**
 * *Models* in Built-in AI · Text's model window: every text model in one list, searched, filtered and ordered,
 * and beside it the page of the one marked, which is that model's card. Laid out and driven as the Studio's Library is:
 * the focus stays in the search box, a combobox over the list; ↑ ↓ PageUp PageDown move, Enter uses a model
 * that is ready. Enter never starts a download: it puts the focus on that button, which the next Enter presses.
 */
export interface TextModelBrowse {
  readonly query: string
  readonly search: (query: string) => void
  readonly filters: TextModelFilters
  readonly setFilters: (filters: TextModelFilters) => void
  readonly sort: TextModelSort
  readonly setSort: (sort: TextModelSort) => void
  readonly groups: readonly TextModelGroup[]
  readonly found: readonly TextModel[]
  /** The model whose page is open. */
  readonly current: TextModel | null
  readonly mark: (id: string) => void
  /** The model alone: its page, whatever was searched for or filtered before. */
  readonly show: (id: string) => void
}

/** What the window keeps of the list while another of its tabs is shown. */
export function useTextModelBrowse(models: readonly TextModel[], view: LocalEnhancerModelList | null, chosen: ReadonlySet<string>): TextModelBrowse {
  const [query, setQuery] = useState('')
  const [filters, setFilters] = useState(NO_TEXT_MODEL_FILTERS)
  const [sort, setSort] = useState<TextModelSort>('suggested')
  const [marked, setMarked] = useState<string | null>(null)
  // The model shown while the user marked none: it stays when a download ends and the list is in another order.
  const [held, setHeld] = useState<string | null>(null)
  const keep = models.some((model) => model.id === marked) ? marked : held
  const groups = useMemo(
    () => (view === null ? [] : findTextModels(models, view, { query, filters, sort, keep })),
    [models, view, query, filters, sort, keep]
  )
  const found = useMemo(() => groups.flatMap((group) => group.models), [groups])
  // It opens on the model chosen, once it is listed (a file of the user's may take a moment); a search, on what it found first.
  const untouched = query.trim().length === 0 && textModelFiltersInUse(filters) === 0
  const inUse = untouched ? [...chosen].flatMap((id) => found.filter((model) => model.id === id))[0] : undefined
  const at = (id: string | null): TextModel | undefined => found.find((model) => model.id === id)
  const current = at(marked) ?? inUse ?? at(held) ?? found[0] ?? null
  // Held once the user's folders were read, or something was searched for: before that, the chosen file may still come.
  const settled = !untouched || (view !== null && view.own.walkedAt !== null)
  if (settled && current !== null && inUse === undefined && at(marked) === undefined && held !== current.id) setHeld(current.id)
  const none = (): void => {
    setMarked(null)
    setHeld(null)
  }
  return {
    query,
    search: (next) => {
      setQuery(next)
      none()
    },
    filters,
    setFilters: (next) => {
      setFilters(next)
      none()
    },
    sort,
    setSort,
    groups,
    found,
    current,
    mark: setMarked,
    show: (id) => {
      setQuery('')
      setFilters(NO_TEXT_MODEL_FILTERS)
      setHeld(null)
      setMarked(id)
    }
  }
}

/** The list's search box, in the window's head. */
export function TextModelSearch({
  browse,
  searchRef,
  listId,
  rootRef
}: {
  browse: TextModelBrowse
  searchRef: RefObject<HTMLInputElement | null>
  listId: string
  /** The window, where the open page's own buttons are. */
  rootRef: RefObject<HTMLElement | null>
}): React.JSX.Element {
  const { query, search, found, current } = browse
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>): void => {
    const input = event.currentTarget
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return
    if (event.key === 'Escape') {
      // Escape empties the box first, as the search of Hugging Face does; only an empty one lets it close the window.
      if (query.length === 0) return
      event.preventDefault()
      event.stopPropagation()
      search('')
      return
    }
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') return
    if (!keyMovesList(event.key, { value: input.value, selectionStart: input.selectionStart, selectionEnd: input.selectionEnd })) return
    event.preventDefault()
    if (event.key === 'Enter') {
      // Held down, Enter does nothing: the press that opened the window may be the one still held.
      if (!event.repeat) takeMainStep(rootRef.current)
      return
    }
    const height = rootRef.current?.querySelector('.slib-list')?.clientHeight ?? 0
    const page = height > 0 ? Math.max(1, Math.floor(height / MODEL_WINDOW_LAYOUT.modelRowHeight) - 1) : 10
    const next = found[moveIndex(current === null ? -1 : found.indexOf(current), found.length, event.key as ListKey, page)]
    if (next !== undefined) browse.mark(next.id)
  }
  return (
    <div className="slib-search">
      <SearchIcon size={16} className="slib-search-glyph" />
      <input
        ref={searchRef}
        data-testid="local-enhancer-models-search"
        role="combobox"
        aria-label="Search the text models"
        aria-expanded
        aria-controls={listId}
        aria-autocomplete="list"
        aria-activedescendant={current === null ? undefined : optionId(listId, current.id)}
        placeholder="Search by name, or what it can do…"
        dir="auto"
        className="slib-search-input"
        value={query}
        onChange={(event) => search(event.target.value)}
        onKeyDown={onKeyDown}
      />
      {query.length > 0 ? (
        <IconButton
          label="Clear the search"
          size="sm"
          data-testid="local-enhancer-models-search-clear"
          onClick={() => {
            search('')
            searchRef.current?.focus()
          }}
        >
          <CloseIcon size={14} />
        </IconButton>
      ) : null}
    </div>
  )
}

const optionId = (listId: string, id: string): string => `${listId}-${id}`

/** Enter, and a double click: *Use this model* where the open page has it; a download is only brought under the focus. */
function takeMainStep(root: HTMLElement | null): void {
  const main = root?.querySelector<HTMLButtonElement>('[data-model-page] [data-main]:not([disabled])')
  if (main === null || main === undefined) return
  if (main.dataset['main'] === 'use') main.click()
  else main.focus()
}

export function TextModelBrowser({
  browse,
  models,
  view,
  chosen,
  onUse,
  onChoose,
  listId,
  wide,
  filtersOpen,
  onFiltersOpen,
  searchRef,
  onOwnFiles,
  onSearchHub,
  notice
}: {
  browse: TextModelBrowse
  models: readonly TextModel[]
  view: LocalEnhancerModelList
  chosen: ReadonlySet<string>
  listId: string
  /** The filters stand beside the list; narrower, they open over it. */
  wide: boolean
  filtersOpen: boolean
  onFiltersOpen: (open: boolean) => void
  searchRef: RefObject<HTMLInputElement | null>
  /** To the folders the user's own files are read from. */
  onOwnFiles: () => void
  /** To the search of Hugging Face, with these words written there and not sent. */
  onSearchHub: (words: string) => void
  /** What stands over the list: the engine is missing, downloads wait. */
  notice: React.ReactNode
} & ModelListChoice): React.JSX.Element {
  const { query, filters, sort, groups, found, current } = browse
  const facets = useMemo(() => textModelFacets(models, query, filters), [models, query, filters])
  const inUse = textModelFiltersInUse(filters)
  const drawer = useRef<HTMLDivElement>(null)
  const drawerId = useId()
  const filtersButtonId = useId()

  // Opened, the focus goes into the drawer; closed, back to its button when it was inside.
  const wasOpen = useRef(false)
  useLayoutEffect(() => {
    if (filtersOpen && !wasOpen.current) drawer.current?.querySelector<HTMLElement>('input:not([disabled]), button:not([disabled])')?.focus()
    if (!filtersOpen && wasOpen.current && (document.activeElement === null || document.activeElement === document.body)) {
      document.getElementById(filtersButtonId)?.focus()
    }
    wasOpen.current = filtersOpen
  }, [filtersOpen, filtersButtonId])

  // The marked row is kept in view, also when a download moved it to another group.
  const place = current === null ? -1 : found.indexOf(current)
  const currentId = current?.id ?? null
  useEffect(() => {
    if (currentId !== null) document.getElementById(optionId(listId, currentId))?.scrollIntoView?.({ block: 'nearest' })
  }, [listId, currentId, place])

  const clear = (): void => {
    browse.search('')
    browse.setFilters(NO_TEXT_MODEL_FILTERS)
    searchRef.current?.focus()
  }

  const panel = (
    <TextModelFilterPanel
      facets={facets}
      inUse={inUse}
      cardBytes={view.card?.bytes ?? null}
      onToggle={(facet, value, on) => browse.setFilters(toggleTextModelFilter(filters, facet, value, on))}
      onClear={() => browse.setFilters(NO_TEXT_MODEL_FILTERS)}
      {...(wide ? {} : { onClose: () => onFiltersOpen(false) })}
    />
  )

  return (
    <div
      className="slib-body"
      // Enter in the search brings Download under the focus: held down, its repeats must not press it.
      onKeyDownCapture={(event) => {
        if (event.key === 'Enter' && event.repeat && event.target instanceof Element && event.target.closest('[data-main="download"]') !== null) {
          event.preventDefault()
        }
      }}
      data-filters={wide ? 'column' : 'drawer'}
      style={{ '--slib-filters-width': `${MODEL_WINDOW_LAYOUT.filtersWidth}px` } as CSSProperties}
    >
      {wide ? (
        <aside className="slib-filters-column" aria-label="Filters">
          {panel}
        </aside>
      ) : null}
      {!wide && filtersOpen ? (
        <div
          ref={drawer}
          id={drawerId}
          className="slib-drawer motion-drawer-start"
          role="dialog"
          aria-modal="false"
          aria-label="Filters"
          data-testid="local-enhancer-models-filters-drawer"
        >
          {panel}
        </div>
      ) : null}

      <section className="slib-list-column" aria-label="Models found">
        <div className="slib-list-head">
          <p className="slib-count" role="status" data-testid="local-enhancer-models-count">
            {textModelsCountLine(found.length, models.length)}
          </p>
          <div className="lem-list-tools">
            <Select
              aria-label="Order of the models"
              data-testid="local-enhancer-models-sort"
              className="lem-sort"
              value={sort}
              onValueChange={(next) => browse.setSort(next as TextModelSort)}
              options={TEXT_MODEL_SORTS}
            />
            {!wide ? (
              <Button
                id={filtersButtonId}
                variant={inUse > 0 ? 'tonal' : 'outlined'}
                size="sm"
                data-testid="local-enhancer-models-filters-button"
                aria-expanded={filtersOpen}
                aria-controls={filtersOpen ? drawerId : undefined}
                aria-label={inUse === 0 ? 'Filters' : `Filters, ${inUse} in use`}
                onClick={() => onFiltersOpen(!filtersOpen)}
              >
                <TuneIcon size={14} />
                Filters
                {inUse > 0 ? (
                  <span className="slib-filters-badge" aria-hidden="true">
                    {inUse}
                  </span>
                ) : null}
              </Button>
            ) : null}
          </div>
        </div>
        {notice}
        <div className="slib-list">
          <div id={listId} role="listbox" aria-label="Text models" className="slib-listbox" data-testid="local-enhancer-models-list">
            {models.length > 0 && found.length === 0 ? (
              <NothingFound query={query} filtered={inUse > 0} onClear={clear} onSearchHub={onSearchHub} />
            ) : null}
            {groups.map((group) => (
              <div key={group.id} role="group" aria-label={group.label} className="slib-group" data-testid={`local-enhancer-models-group-${group.id}`}>
                <div className="slib-group-title" aria-hidden="true" style={{ blockSize: MODEL_WINDOW_LAYOUT.groupHeaderHeight }}>
                  <span>{group.label}</span>
                  <span className="slib-group-count">{group.models.length}</span>
                </div>
                {group.models.map((model) => (
                  <TextModelRow
                    key={model.id}
                    id={optionId(listId, model.id)}
                    model={model}
                    query={query}
                    active={model.id === currentId}
                    chosen={chosen.has(model.id)}
                    onMark={() => browse.mark(model.id)}
                  />
                ))}
              </div>
            ))}
          </div>
          {view.entries.length === 0 ? (
            <p className="slib-line slib-line-quiet" data-testid="local-enhancer-models-empty">
              The list of models is empty. Check for new models, or try again later.
            </p>
          ) : null}
          {view.own.walkedAt === null ? (
            <p className="slib-line slib-line-quiet" role="status" data-testid="local-enhancer-models-own-reading">
              Looking for GGUF files in your folders…
            </p>
          ) : null}
        </div>
        <ListFoot view={view} onOwnFiles={onOwnFiles} />
      </section>

      {/* A press or the focus on the page keeps it: what is done there may move the model to another place in the list. */}
      <section
        className="slib-page"
        aria-label={current === null ? 'The model' : `About ${current.name}`}
        data-model-page=""
        data-testid="local-enhancer-models-page"
        onPointerDownCapture={() => currentId !== null && browse.mark(currentId)}
        onFocusCapture={() => currentId !== null && browse.mark(currentId)}
      >
        {current === null ? (
          <div className="slib-page-empty">
            <p>Choose a model from the list to see what it is.</p>
          </div>
        ) : (
          <div key={current.id} className="slib-page-scroll">
            <ul className="lem-list lem-page-card">
              <TextModelCard model={current} view={view} chosen={chosen} onUse={onUse} onChoose={onChoose} />
            </ul>
            <PageNotes model={current} view={view} />
          </div>
        )}
      </section>
    </div>
  )
}

/** What the list knows of a model that its card does not say: a guess at the graphics card, and what was checked of it. */
function PageNotes({ model, view }: { model: TextModel; view: LocalEnhancerModelList }): React.JSX.Element | null {
  const fit = textModelFitWords(model, view.card)
  // What was checked is said of a file that is here.
  const arrived = model.source === 'hub' && model.place === 'here'
  if (fit === null && !arrived) return null
  return (
    <div className="lem-page-notes">
      {fit === null ? null : (
        <div className="lem-fit" data-testid="local-enhancer-models-fit">
          <Badge tone={fit.tone}>{fit.label}</Badge>
          <p className="lem-note">{fit.line}</p>
        </div>
      )}
      {arrived ? <p className="lem-hint">{LOCAL_ENHANCER_HUB_CHECKED_HINT}</p> : null}
    </div>
  )
}

/** The Library's own colours of a state, by the pickers' kinds. */
const GLYPH_STATES: Readonly<Record<LocalModelStateKind, string>> = {
  loaded: 'ready',
  here: 'ready',
  blocked: 'partial',
  downloading: 'downloading',
  waiting: 'queued',
  partial: 'partial',
  failed: 'failed',
  away: 'not_downloaded',
  unavailable: 'engine_off'
}

function TextModelRow({
  id,
  model,
  query,
  active,
  chosen,
  onMark
}: {
  id: string
  model: TextModel
  query: string
  active: boolean
  chosen: boolean
  onMark: () => void
}): React.JSX.Element {
  const { state } = model
  return (
    <div
      id={id}
      role="option"
      aria-selected={active}
      className="slib-row"
      data-testid={`local-enhancer-models-option-${model.id}`}
      data-state={state.kind}
      style={{ minBlockSize: MODEL_WINDOW_LAYOUT.modelRowHeight }}
      // The focus stays in the search box: a click marks the row without taking it.
      onMouseDown={(event) => event.preventDefault()}
      onClick={onMark}
      onDoubleClick={(event) => takeMainStep(event.currentTarget.closest<HTMLElement>('.slib-body'))}
    >
      <span className="slib-state-glyph" data-state={GLYPH_STATES[state.kind]} aria-hidden="true">
        <LocalModelStateGlyph kind={state.kind} />
      </span>
      <span className="slib-row-main">
        <span className="slib-row-name" dir="auto">
          <span className="slib-row-name-text">
            <Marked text={model.name} query={textModelMarks(model.name, query)} />
          </span>
        </span>
        <span className="slib-row-sub">{textModelLine(model)}</span>
      </span>
      <span className="slib-row-end">
        {chosen ? (
          <span className="slib-badge" data-tone="accent">
            Chosen
          </span>
        ) : null}
        <span className="slib-row-state">
          {textModelMark(model)}
          {state.kind === 'away' || state.more === null ? null : <span className="sr-only"> {state.more}</span>}
        </span>
      </span>
    </div>
  )
}

function NothingFound({
  query,
  filtered,
  onClear,
  onSearchHub
}: {
  query: string
  filtered: boolean
  onClear: () => void
  onSearchHub: (words: string) => void
}): React.JSX.Element {
  const words = query.trim()
  return (
    <div className="slib-empty" data-testid="local-enhancer-models-nothing" role="status">
      <SearchOffIcon size={22} />
      <p className="slib-empty-title" dir="auto">
        {words.length === 0 ? 'No model passes these filters' : `No model matches “${words}”`}
      </p>
      <p className="slib-empty-body">
        {words.length === 0
          ? 'Untick one of them, or clear them all.'
          : filtered
            ? 'The filters are on too. This list holds the app’s models, those from Hugging Face and your own files.'
            : 'This list holds the app’s models, those from Hugging Face and your own files. Hugging Face has many more.'}
      </p>
      <div className="slib-empty-actions">
        <Button variant="tonal" size="sm" data-testid="local-enhancer-models-nothing-clear" onClick={onClear}>
          Show every model
        </Button>
        {words.length > 0 ? (
          <Button variant="text" size="sm" data-testid="local-enhancer-models-nothing-hub" onClick={() => onSearchHub(words)}>
            Look for it on Hugging Face…
          </Button>
        ) : null}
      </div>
    </div>
  )
}

/** Under the list: when the app's list was read, a newer one, and the way to add the user's own files. */
function ListFoot({ view, onOwnFiles }: { view: LocalEnhancerModelList; onOwnFiles: () => void }): React.JSX.Element {
  return (
    <div className="lem-list-foot">
      <p className="lem-hint" data-testid="local-enhancer-models-catalog">
        {localEnhancerCatalogReadLine(view)}
      </p>
      <div className="lem-actions">
        <Button variant="text" size="sm" data-testid="local-enhancer-models-own-folders" onClick={onOwnFiles}>
          <AddIcon size={14} />
          Add your own files…
        </Button>
      </div>
    </div>
  )
}

function TextModelFilterPanel({
  facets,
  inUse,
  cardBytes,
  onToggle,
  onClear,
  onClose
}: {
  facets: readonly TextModelFacetView[]
  inUse: number
  cardBytes: number | null
  onToggle: (facet: TextModelFacet, value: string, on: boolean) => void
  onClear: () => void
  /** In the drawer: closes it. */
  onClose?: () => void
}): React.JSX.Element {
  return (
    <div className="slib-filters" data-testid="local-enhancer-models-filters">
      <div className="slib-filters-head">
        <h3 className="slib-filters-title">Filters</h3>
        <Button
          variant="text"
          size="sm"
          data-testid="local-enhancer-models-filters-clear"
          disabled={inUse === 0}
          aria-label={inUse === 0 ? 'Clear the filters: none is set' : `Clear the ${inUse} ${inUse === 1 ? 'filter' : 'filters'}`}
          onClick={onClear}
        >
          <FilterOffIcon size={14} />
          Clear all
        </Button>
        {onClose !== undefined ? (
          <IconButton label="Close the filters" size="sm" data-testid="local-enhancer-models-filters-close" onClick={onClose}>
            <CloseIcon size={14} />
          </IconButton>
        ) : null}
      </div>
      {facets.map((facet) => (
        <fieldset key={facet.id} className="slib-facet" data-testid={`local-enhancer-models-facet-${facet.id}`}>
          <legend className="slib-facet-title">{facet.title}</legend>
          <ul className="slib-facet-options">
            {facet.options.map(({ value, label, count, ticked }) => (
              <li key={value} className="slib-facet-option" data-empty={count === 0 ? 'true' : undefined}>
                <Checkbox
                  checked={ticked}
                  onChange={(next) => onToggle(facet.id, value, next)}
                  testId={`local-enhancer-models-filter-${facet.id}-${value}`}
                  label={
                    <>
                      <span className="slib-facet-label">{label}</span>
                      <span className="slib-facet-count" data-testid={`local-enhancer-models-filter-count-${facet.id}-${value}`}>
                        <span aria-hidden="true">{count}</span>
                        <span className="sr-only">{`, ${count} ${count === 1 ? 'model' : 'models'}`}</span>
                      </span>
                    </>
                  }
                />
              </li>
            ))}
          </ul>
          {facet.id === 'fit' && cardBytes !== null ? (
            <p className="lem-hint">Estimates, for your card’s {formatStorageBytes(cardBytes)}.</p>
          ) : null}
        </fieldset>
      ))}
    </div>
  )
}
