import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type RefObject } from 'react'
import { LOCAL_ENHANCER_LABEL, LOCAL_ENHANCER_PROVIDER_ID } from '@shared/config'
import { localEnhancerSettings } from '@shared/local-enhancer'
import { providerConfigOf, useConfigStore } from '../../stores/config'
import { localEnhancerCatalogIds, useLocalEnhancerStore } from '../../stores/local-enhancer'
import { useLocalEnhancerHubStore } from '../../stores/local-enhancer-hub'
import { useLocalEnhancerModelsStore } from '../../stores/local-enhancer-models'
import { CloseIcon, DeveloperBoardIcon, LibraryIcon, RefreshIcon, SearchIcon } from '../icons'

import { Button, IconButton } from '../ui/controls'
import { Kbd, Spinner } from '../ui/feedback'
import { LocalEnhancerHubSearch } from './LocalEnhancerHubSearch'
import { textDownloadNews, textModels, type TextModel } from './text-model-library'
import { TextModelBrowser, TextModelSearch, useTextModelBrowse } from './TextModelBrowser'
import { TextModelsOnComputer, TextModelSpace } from './TextModelsOnComputer'
import type { ModelListChoice } from './use-this-model'

import { useWideLibrary, WindowTabs } from '../model-window/parts'
import '../model-window/model-window.css'
import './local-enhancer-models.css'

/** The window's title: Built-in AI · Text's name, never an old one. */
export const LOCAL_ENHANCER_MODELS_TITLE = `${LOCAL_ENHANCER_LABEL} models`

/**
 * What Built-in AI · Text's model window holds (It gave it the Studio Library's size and look), in
 * three tabs: *Models*, every text model in one list with its page (`TextModelBrowser`); *On this computer*, the room,
 * the downloads, the models and the user's folders (`TextModelsOnComputer`); and *Search Hugging Face*. Drawn
 * in its own dialog (`LocalEnhancerModelsDialog`).
 *
 * MAIN owns the queue (one download at a time, the others waiting), checks every file and refuses a Delete while the
 * model is in use; the window sends a model id and shows MAIN's answer. Opening it reads the published list of models
 * (at most once a day); *Check for new models* reads it now. The box in the head searches the list alone: nothing typed
 * there leaves this computer, and only *Search* on the third tab asks Hugging Face.
 */
const TABS = [
  { id: 'models', label: 'Models', icon: LibraryIcon, testId: 'local-enhancer-models-view-models' },
  { id: 'computer', label: 'On this computer', icon: DeveloperBoardIcon, testId: 'local-enhancer-models-view-computer' },
  { id: 'search', label: 'Search Hugging Face', icon: SearchIcon, testId: 'local-enhancer-models-view-search' }
] as const
export type TextModelsTab = (typeof TABS)[number]['id']

export interface LocalEnhancerModelListProps extends ModelListChoice {
  /** The model chosen where the list was opened from; by default the stored choice. */
  readonly chosenId?: string
  /** Every model chosen there, where several can be (the prompt writer's ticked ones); it goes before `chosenId`. */
  readonly chosenIds?: readonly string[]
  /** The tab it opens on: *On this computer* where the user's own folders are what it was opened for. */
  readonly startOn?: TextModelsTab
}

interface WindowProps extends LocalEnhancerModelListProps {
  readonly onClose?: () => void
  /** The search box, which takes the focus when the window opens. */
  readonly searchRef?: RefObject<HTMLInputElement | null>
  /** Set to what Escape and the scrim do before they close the window; it answers whether it did something. */
  readonly dismissRef?: RefObject<(() => boolean) | null>
}

export function LocalEnhancerModelList({
  chosenId,
  chosenIds,
  onUse,
  onChoose,
  startOn = 'models',
  onClose,
  searchRef,
  dismissRef
}: WindowProps): React.JSX.Element {
  const view = useLocalEnhancerModelsStore((s) => s.view)
  const loadError = useLocalEnhancerModelsStore((s) => s.loadError)
  const catalog = useLocalEnhancerStore((s) => s.catalog)
  const downloadedIds = useLocalEnhancerStore((s) => s.installState?.downloadedModelIds ?? null)
  const installed = useLocalEnhancerStore((s) => s.installState?.llamaCppInstalled ?? null)
  const loadedModelId = useLocalEnhancerStore((s) => s.status.loadedModelId)
  const state = useLocalEnhancerStore((s) => s.status.state)
  const config = useConfigStore((s) => s.config)
  const storedId = useMemo(
    () => localEnhancerSettings(providerConfigOf(config, LOCAL_ENHANCER_PROVIDER_ID), localEnhancerCatalogIds(catalog)).modelId,
    [config, catalog]
  )
  const chosen = useMemo<ReadonlySet<string>>(() => new Set(chosenIds ?? [chosenId ?? storedId]), [chosenIds, chosenId, storedId])
  const [tab, setTab] = useState<TextModelsTab>(startOn)
  const [filtersOpen, setFiltersOpen] = useState(false)

  // Before the first paint, so a message an earlier opening left is never seen.
  useLayoutEffect(() => useLocalEnhancerModelsStore.getState().listOpened(), [])

  useEffect(() => {
    const store = useLocalEnhancerModelsStore.getState()
    const unsubscribe = store.subscribe()
    // The view first, then the user's folders.
    void store.load().then(() => {
      const after = useLocalEnhancerModelsStore.getState()
      if (after.loadError === null) {
        // The user's folders looked at again (only a file that changed is read again).
        void after.refreshOwn(true)
      }
    })
    void useLocalEnhancerStore.getState().ensureCatalog()
    void useLocalEnhancerStore.getState().refreshInstallState().catch(() => undefined)
    return unsubscribe
  }, [])

  // A model loaded or unloaded meanwhile changes what is in use (and what a Delete may touch): read the view again.
  const firstRead = useRef(true)
  useEffect(() => {
    if (firstRead.current) {
      firstRead.current = false
      return
    }
    void useLocalEnhancerModelsStore.getState().load()
  }, [loadedModelId, state])

  const models = useMemo(
    () => textModels(catalog, { view, downloadedIds, engineInstalled: installed, status: { state, loadedModelId } }),
    [catalog, view, downloadedIds, installed, state, loadedModelId]
  )
  const browse = useTextModelBrowse(models, view, chosen)

  const root = useRef<HTMLDivElement>(null)
  const ownSearch = useRef<HTMLInputElement>(null)
  const search = searchRef ?? ownSearch
  const wide = useWideLibrary(root)
  const ids = useId()
  const listId = `${ids}list`

  // Widened, or on another tab, the filters have no drawer to be open in.
  if (filtersOpen && (wide || tab !== 'models')) setFiltersOpen(false)
  useLayoutEffect(() => {
    if (dismissRef === undefined) return
    dismissRef.current = () => {
      if (!filtersOpen) return false
      setFiltersOpen(false)
      return true
    }
    return () => {
      dismissRef.current = null
    }
  }, [dismissRef, filtersOpen])

  useFocusKept(root, search)

  const queued =
    view === null ? 0 : [...view.entries, ...view.hub].filter((entry) => entry.state === 'downloading' || entry.state === 'waiting').length
  const notice = (
    <>
      {installed === false ? (
        <p className="lem-note lem-callout lem-notice" data-testid="local-enhancer-models-not-installed">
          llama.cpp, the engine that runs these models, is not installed yet. It installs before the first model loads.
        </p>
      ) : null}
      {queued > 1 ? (
        <p className="lem-hint lem-notice" data-testid="local-enhancer-models-queue">
          One model downloads at a time; the others wait their turn.
        </p>
      ) : null}
    </>
  )

  let body: React.ReactNode
  if (tab === 'search') {
    body = (
      <div className="slib-computer">
        <LocalEnhancerHubSearch
          onShowModel={(id) => {
            browse.show(id)
            setTab('models')
          }}
        />
      </div>
    )
  } else if (view === null) {
    body = <Unread error={loadError} />
  } else if (tab === 'computer') {
    body = (
      <TextModelsOnComputer
        models={models}
        view={view}
        chosen={chosen}
        onUse={onUse}
        onChoose={onChoose}
        onBrowse={() => setTab('models')}
        notice={notice}
      />
    )
  } else {
    body = (
      <TextModelBrowser
        browse={browse}
        models={models}
        view={view}
        chosen={chosen}
        onUse={onUse}
        onChoose={onChoose}
        listId={listId}
        wide={wide}
        filtersOpen={filtersOpen}
        onFiltersOpen={setFiltersOpen}
        searchRef={search}
        onOwnFiles={() => setTab('computer')}
        onSearchHub={(words) => {
          useLocalEnhancerHubStore.getState().setWords(words)
          setTab('search')
        }}
        notice={notice}
      />
    )
  }

  return (
    <div ref={root} className="slib-window" data-testid="local-enhancer-model-list">
      <header className="slib-head" data-narrow={wide ? undefined : 'true'}>
        <span className="slib-head-icon" aria-hidden="true">
          <LibraryIcon size={18} />
        </span>
        <h2 className="slib-title">{LOCAL_ENHANCER_MODELS_TITLE}</h2>
        <WindowTabs
          label={LOCAL_ENHANCER_MODELS_TITLE}
          tabs={TABS.map((each) => (each.id === 'computer' ? { ...each, downloads: queued, downloadsTestId: 'local-enhancer-models-downloads' } : each))}
          shown={tab}
          onShow={setTab}
          tabId={(id) => `${ids}tab-${id}`}
          panelId={(id) => `${ids}panel-${id}`}
        />
        {tab === 'models' ? (
          <TextModelSearch browse={browse} searchRef={search} listId={listId} rootRef={root} />
        ) : (
          <span className="lem-head-space" />
        )}
        {onClose === undefined ? null : (
          <IconButton label="Close" data-testid="local-enhancer-models-close" onClick={onClose}>
            <CloseIcon size={18} />
          </IconButton>
        )}
      </header>
      <div className="slib-panel" role="tabpanel" id={`${ids}panel-${tab}`} aria-labelledby={`${ids}tab-${tab}`}>
        {body}
      </div>
      <DownloadNews models={models} />
      <footer className="slib-foot">
        <span className="slib-keys" aria-hidden="true">
          {tab === 'models' ? (
            <>
              <Kbd>↑</Kbd>
              <Kbd>↓</Kbd>
              move
              {onChoose === null ? null : (
                <>
                  <Kbd>Enter</Kbd>
                  use
                </>
              )}
            </>
          ) : null}
          <Kbd>Esc</Kbd>
          close
        </span>
        {tab === 'models' ? <TextModelSpace view={view} /> : null}
      </footer>
    </div>
  )
}

/** The window before MAIN's view was read. */
function Unread({ error }: { error: string | null }): React.JSX.Element {
  if (error === null) {
    return (
      <p className="lem-loading" role="status" data-testid="local-enhancer-models-loading">
        <Spinner size={16} />
        Reading the models on this computer…
      </p>
    )
  }
  return (
    <div className="lem-problem lem-unread" role="alert" data-testid="local-enhancer-models-error">
      <p>The models on this computer could not be read: {error}</p>
      <Button variant="outlined" size="sm" onClick={() => void useLocalEnhancerModelsStore.getState().load()}>
        <RefreshIcon size={14} />
        Try again
      </Button>
    </div>
  )
}

/** Downloads that ended, for a screen reader: here, because the card that would say it may not be drawn, or be drawn anew. */
function DownloadNews({ models }: { models: readonly TextModel[] }): React.JSX.Element {
  const [heard, setHeard] = useState({ models, line: '' })
  if (heard.models !== models) setHeard({ models, line: textDownloadNews(heard.models, models) ?? heard.line })
  return (
    <p className="sr-only" role="status" aria-live="polite" data-testid="local-enhancer-models-news">
      {heard.line}
    </p>
  )
}

/**
 * A button that did its work often goes with it (*Download* once it downloads, a deleted model's card). The focus it had
 * goes to the search box, or on another tab to that tab, instead of being lost to the page. A button that is still
 * there keeps its place: nothing is moved for it.
 */
function useFocusKept(root: RefObject<HTMLElement | null>, search: RefObject<HTMLInputElement | null>): void {
  const last = useRef<Element | null>(null)
  useEffect(() => {
    const element = root.current
    if (element === null) return
    const came = (event: FocusEvent): void => {
      last.current = event.target instanceof Element ? event.target : null
    }
    const left = (event: FocusEvent): void => {
      if (event.relatedTarget !== null) last.current = null
    }
    element.addEventListener('focusin', came)
    element.addEventListener('focusout', left)
    return () => {
      element.removeEventListener('focusin', came)
      element.removeEventListener('focusout', left)
    }
  }, [root])
  // After every drawing: what took the focused button away was one of them.
  useEffect(() => {
    if (last.current === null || last.current.isConnected) return
    if (document.activeElement !== null && document.activeElement !== document.body) return
    const to = search.current ?? root.current?.querySelector<HTMLElement>('[role="tab"][aria-selected="true"]')
    to?.focus()
  })
}
