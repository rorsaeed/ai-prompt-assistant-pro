import { useEffect, useId, useRef } from 'react'
import { HUB_QUERY_MAX_CHARS, type HubSort } from '@shared/hugging-face-models'
import { localEnhancerHasRoom } from '@shared/local-enhancer-models'
import type { LocalEnhancerHubChoice, LocalEnhancerHubListing, LocalEnhancerHubRepository } from '@shared/ipc'
import { useLocalEnhancerHubStore } from '../../stores/local-enhancer-hub'
import { useLocalEnhancerModelsStore } from '../../stores/local-enhancer-models'
import { ChevronLeftIcon, ClearIcon, DownloadIcon, OpenInNewIcon, RefreshIcon, SearchIcon, SearchOffIcon } from '../icons'
import { Button, IconButton, TextField } from '../ui/controls'
import { Badge, EmptyState, Spinner } from '../ui/feedback'
import { Select } from '../ui/Select'
import { showSnackbar } from '../ui/Snackbar'
import {
  HUB_SORT_OPTIONS,
  hubChoiceFacts,
  hubDownloadStatus,
  hubFitLine,
  hubFitWords,
  hubLeftOutLine,
  hubListingFacts,
  hubResultsLine
} from './local-enhancer-hub-list'

/**
 * The model list's *Search Hugging Face*: the words and an order, sent only when the user presses Search; the
 * repositories found; and one of them open, with every quantisation it holds, its size, a guess at the graphics card,
 * the drive's room and Download. MAIN reads Hugging Face, checks a choice's own header, pins it and queues it.
 *
 * Leaving the view stops what is being read or checked. A download goes on, and is followed under *Models*. Every name
 * is third-party text: plain, and kept apart from the direction of the app's words (`<bdi>`).
 */
export function LocalEnhancerHubSearch({ onShowModel }: { onShowModel: (id: string) => void }): React.JSX.Element {
  const words = useLocalEnhancerHubStore((s) => s.words)
  const sort = useLocalEnhancerHubStore((s) => s.sort)
  const searching = useLocalEnhancerHubStore((s) => s.searching)
  const opened = useLocalEnhancerHubStore((s) => s.opened)
  const store = useLocalEnhancerHubStore.getState
  const noteId = useId()
  const results = useRef<HTMLDivElement>(null)
  const cameFrom = useRef<string | null>(null)

  useEffect(() => () => useLocalEnhancerHubStore.getState().stop(), [])

  // Back from a repository: the keyboard returns to the result it was opened from.
  useEffect(() => {
    if (opened !== null) {
      cameFrom.current = opened.repository
      return
    }
    if (cameFrom.current === null) return
    const from = cameFrom.current
    cameFrom.current = null
    const buttons = results.current?.querySelectorAll<HTMLElement>('[data-opens]') ?? []
    for (const button of buttons) if (button.dataset['opens'] === from) button.focus()
  }, [opened])

  return (
    <div className="lem" ref={results}>
      <form
        className="lem-hub-form"
        role="search"
        aria-label="Search Hugging Face"
        onSubmit={(event) => {
          event.preventDefault()
          cameFrom.current = null
          void store().search()
        }}
      >
        <div className="lem-hub-field">
          <TextField
            type="search"
            dir="auto"
            aria-label="Words to search for"
            aria-describedby={noteId}
            data-testid="local-enhancer-hub-words"
            placeholder="A model’s name, a publisher, or a link…"
            maxLength={HUB_QUERY_MAX_CHARS}
            leading={<SearchIcon />}
            value={words}
            onChange={(event) => store().setWords(event.target.value)}
            onKeyDown={(event) => {
              // Escape empties the field first; only an empty one lets it close the window.
              if (event.key === 'Escape' && words.length > 0) {
                event.preventDefault()
                event.stopPropagation()
                store().setWords('')
              }
            }}
          />
          {words.length > 0 ? (
            <IconButton label="Clear the words" size="sm" className="lem-hub-clear" onClick={() => store().setWords('')}>
              <ClearIcon />
            </IconButton>
          ) : null}
        </div>
        <Select
          aria-label="Order of the results"
          data-testid="local-enhancer-hub-sort"
          className="lem-hub-sort"
          value={sort}
          onValueChange={(next) => store().setSort(next as HubSort)}
          options={HUB_SORT_OPTIONS}
        />
        <Button type="submit" variant="primary" disabled={searching || words.trim().length === 0} data-testid="local-enhancer-hub-search">
          {searching ? <Spinner size={14} /> : <SearchIcon size={14} />}
          Search
        </Button>
      </form>
      <p className="lem-hint" id={noteId}>
        What you type is sent to Hugging Face when you press Search. Anyone can publish a model there: the app checks that a file arrives as it
        was published, not what is in it, so choose publishers you trust.
      </p>
      {opened === null ? <Results /> : <Repository key={opened.repository} onShowModel={onShowModel} />}
    </div>
  )
}

function Results(): React.JSX.Element {
  const results = useLocalEnhancerHubStore((s) => s.results)
  const searching = useLocalEnhancerHubStore((s) => s.searching)
  const loadingMore = useLocalEnhancerHubStore((s) => s.loadingMore)
  const error = useLocalEnhancerHubStore((s) => s.searchError)
  const store = useLocalEnhancerHubStore.getState

  if (searching) {
    return (
      <p className="lem-loading" role="status" data-testid="local-enhancer-hub-searching">
        <Spinner size={16} />
        Searching Hugging Face…
      </p>
    )
  }
  if (results === null) {
    if (error !== null) return <Problem text={error} onRetry={() => void store().search()} testId="local-enhancer-hub-error" />
    return (
      <EmptyState
        icon={<SearchIcon size={22} />}
        title="Find another model"
        subtitle="Search the GGUF models published on Hugging Face, see how large each version is, and download one."
      />
    )
  }
  const line = hubResultsLine(results.results.length, results.leftOut, results.more)
  return (
    <section className="lem-group" aria-label={`Results for ${results.words}`} data-testid="local-enhancer-hub-results">
      <p className="lem-note" role="status" data-testid="local-enhancer-hub-count">
        {line}
      </p>
      {results.results.length === 0 ? (
        <EmptyState
          icon={<SearchOffIcon size={22} />}
          title={`Nothing found for “${results.words}”`}
          subtitle="Try fewer words, or only the model’s family, such as “gemma” or “qwen 8b”."
        />
      ) : (
        <ul className="lem-list">
          {results.results.map((listing) => (
            <Listing key={listing.repository} listing={listing} />
          ))}
        </ul>
      )}
      {error !== null ? <Problem text={error} onRetry={() => void store().more()} testId="local-enhancer-hub-more-error" /> : null}
      {results.more && error === null ? (
        <div className="lem-actions">
          <Button variant="outlined" size="sm" disabled={loadingMore} data-testid="local-enhancer-hub-more" onClick={() => void store().more()}>
            {loadingMore ? <Spinner size={14} /> : null}
            Show more
          </Button>
        </div>
      ) : null}
    </section>
  )
}

function Problem({ text, onRetry, testId }: { text: string; onRetry: () => void; testId: string }): React.JSX.Element {
  return (
    <div className="lem-problem" role="alert" data-testid={testId}>
      <p>{text}</p>
      <Button variant="outlined" size="sm" onClick={onRetry}>
        <RefreshIcon size={14} />
        Try again
      </Button>
    </div>
  )
}

/** A repository's name in its two parts: the model's, then who published it. */
function nameParts(repository: string): { readonly name: string; readonly publisher: string } {
  const slash = repository.indexOf('/')
  return { publisher: repository.slice(0, slash), name: repository.slice(slash + 1) }
}

async function openPage(repository: string): Promise<void> {
  const opened = await window.api.localEnhancer
    .hubOpenPage(repository)
    .then((answer) => answer.opened)
    .catch(() => false)
  if (!opened) showSnackbar('The page could not be opened in the browser.')
}

function Listing({ listing }: { listing: LocalEnhancerHubListing }): React.JSX.Element {
  const nameId = useId()
  const { name, publisher } = nameParts(listing.repository)
  return (
    <li className="lem-row" aria-labelledby={nameId} data-testid="local-enhancer-hub-result" data-repository={listing.repository}>
      <div className="lem-row-head">
        <bdi className="lem-name" id={nameId}>
          {name}
        </bdi>
      </div>
      <p className="lem-description lem-own-file-name">
        Published by <bdi>{publisher}</bdi>
      </p>
      <Facts label={`About ${name}`} facts={hubListingFacts(listing)} />
      <div className="lem-actions">
        <Button
          variant="tonal"
          size="sm"
          data-opens={listing.repository}
          aria-label={`See the versions of ${name} by ${publisher}`}
          onClick={() => void useLocalEnhancerHubStore.getState().open(listing.repository)}
        >
          See its versions
        </Button>
        <Button variant="text" size="sm" aria-label={`Open the page of ${name} by ${publisher} in the browser`} onClick={() => void openPage(listing.repository)}>
          <OpenInNewIcon size={14} />
          Page
        </Button>
      </div>
    </li>
  )
}

function Facts({ label, facts }: { label: string; facts: readonly string[] }): React.JSX.Element {
  return (
    <ul className="lem-facts" aria-label={label}>
      {facts.map((fact) => (
        <li key={fact}>
          <bdi>{fact}</bdi>
        </li>
      ))}
    </ul>
  )
}

function Repository({ onShowModel }: { onShowModel: (id: string) => void }): React.JSX.Element | null {
  const opened = useLocalEnhancerHubStore((s) => s.opened)
  const choiceError = useLocalEnhancerHubStore((s) => s.choiceError)
  const store = useLocalEnhancerHubStore.getState
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    // Left open and come back to by the tabs' arrows, it leaves the focus on the tab.
    if (document.activeElement?.getAttribute('role') !== 'tab') heading.current?.focus()
  }, [])
  if (opened === null) return null
  const { repository, view, error } = opened
  const { name, publisher } = nameParts(repository)

  let body: React.ReactNode
  if (error !== null) {
    body = <Problem text={error} onRetry={() => void store().open(repository)} testId="local-enhancer-hub-repository-error" />
  } else if (view === null) {
    body = (
      <p className="lem-loading" role="status" data-testid="local-enhancer-hub-reading">
        <Spinner size={16} />
        Reading its files…
      </p>
    )
  } else body = <Choices view={view} onShowModel={onShowModel} />

  return (
    <section className="lem-group" aria-labelledby="lem-hub-repository" data-testid="local-enhancer-hub-repository">
      <div className="lem-toolbar">
        <div className="lem-toolbar-text">
          <h3 id="lem-hub-repository" className="lem-hub-title" ref={heading} tabIndex={-1}>
            <bdi>{name}</bdi>
          </h3>
          <p className="lem-note">
            Published by <bdi>{publisher}</bdi>
          </p>
        </div>
        <div className="lem-actions">
          <Button variant="outlined" size="sm" data-testid="local-enhancer-hub-back" onClick={() => store().close()}>
            <ChevronLeftIcon size={14} />
            Back to the results
          </Button>
          <Button variant="text" size="sm" aria-label={`Open the page of ${name} in the browser`} onClick={() => void openPage(repository)}>
            <OpenInNewIcon size={14} />
            Page
          </Button>
        </div>
      </div>
      {choiceError !== null ? (
        <p className="lem-error" role="alert" data-testid="local-enhancer-hub-choice-error">
          {choiceError}
        </p>
      ) : null}
      {body}
    </section>
  )
}

function Choices({ view, onShowModel }: { view: LocalEnhancerHubRepository; onShowModel: (id: string) => void }): React.JSX.Element {
  const leftOut = hubLeftOutLine(view)
  return (
    <>
      <Facts label="About this repository" facts={hubListingFacts(view.listing)} />
      {view.choices.length === 0 ? (
        <EmptyState
          icon={<SearchOffIcon size={22} />}
          title="No model the app can download"
          subtitle={leftOut ?? 'This repository holds no GGUF model file.'}
        />
      ) : (
        <>
          <p className="lem-note">
            {view.choices.length === 1 ? 'One version' : `${view.choices.length} versions, the smallest first`}. A larger version of the same model
            usually answers better, and needs more memory. {hubFitLine(view)}
          </p>
          <ul className="lem-list">
            {view.choices.map((choice) => (
              <Choice key={choice.choiceId} choice={choice} projectorBytes={view.projectorBytes} onShowModel={onShowModel} />
            ))}
          </ul>
          {leftOut !== null ? (
            <p className="lem-hint" data-testid="local-enhancer-hub-left-out">
              {leftOut}
            </p>
          ) : null}
        </>
      )}
    </>
  )
}

function Choice({
  choice,
  projectorBytes,
  onShowModel
}: {
  choice: LocalEnhancerHubChoice
  projectorBytes: number | null
  onShowModel: (id: string) => void
}): React.JSX.Element {
  const checking = useLocalEnhancerHubStore((s) => s.checking)
  const models = useLocalEnhancerModelsStore((s) => s.view)
  const nameId = useId()
  const fileId = useId()
  const lineId = useId()
  const fit = hubFitWords(choice.cardFit)
  const mine = checking === choice.choiceId
  // Followed live by MAIN's pushes: this very file, chosen here or on another day.
  const download = models?.hub.find((one) => one.id === choice.downloadId) ?? null
  const status = download === null || models === null ? null : hubDownloadStatus(download, models)
  const title = choice.quantisation ?? choice.name
  // The room as it is now: a model deleted under Models meanwhile made some.
  const roomFits = models === null ? choice.roomFits : localEnhancerHasRoom(choice.bytes + (projectorBytes ?? 0), models.freeBytes)

  let line: string | null = status?.line ?? null
  if (mine) line = 'Checking that it is a model the app can chat with…'
  else if (status === null) {
    line = [
      roomFits ? fit.line : 'The models’ drive has no room for it.',
      choice.inList === null ? null : `The app’s own list has this very file: ${choice.inList}.`
    ]
      .filter((one) => one !== null)
      .join(' ')
  }

  const start = async (): Promise<void> => {
    if (await useLocalEnhancerHubStore.getState().choose(choice.choiceId)) showSnackbar(`${choice.name} is downloading. Follow it under Models.`)
  }

  return (
    <li className="lem-row" aria-labelledby={`${nameId} ${fileId}`} aria-describedby={lineId} data-testid="local-enhancer-hub-choice" data-choice={title}>
      <div className="lem-row-head">
        <bdi className="lem-name" id={nameId}>
          {title}
        </bdi>
        <Badge tone={fit.tone}>{fit.label}</Badge>
        {status !== null ? (
          <Badge tone={status.tone} testId={`local-enhancer-hub-choice-state-${choice.choiceId}`}>
            {status.label}
          </Badge>
        ) : null}
      </div>
      <p className="lem-description lem-own-file-name">
        <bdi id={fileId}>{choice.name}</bdi>
      </p>
      <Facts label={`About ${title}`} facts={hubChoiceFacts(choice, projectorBytes)} />
      <p className="lem-note" id={lineId}>
        {line ?? ''}
      </p>
      <div className="lem-actions">
        {download !== null ? (
          <Button variant="outlined" size="sm" aria-label={`Show ${choice.name} under Models`} onClick={() => onShowModel(download.id)}>
            Show under Models
          </Button>
        ) : mine ? (
          <Button variant="outlined" size="sm" aria-label={`Stop checking ${choice.name}`} onClick={() => useLocalEnhancerHubStore.getState().stop()}>
            <Spinner size={14} />
            Stop
          </Button>
        ) : (
          <Button
            variant="tonal"
            size="sm"
            disabled={checking !== null || !roomFits}
            aria-label={`Download ${choice.name}`}
            onClick={() => void start()}
          >
            <DownloadIcon size={14} />
            Download
          </Button>
        )}
      </div>
    </li>
  )
}
