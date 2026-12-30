import { hubCardFit, type HubCardFit } from '@shared/hugging-face-models'
import type {
  LocalEnhancerHubDownload,
  LocalEnhancerModelEntryState,
  LocalEnhancerModelList,
  LocalEnhancerOwnFileState
} from '@shared/ipc'
import { localEnhancerOwnFileModel, type LocalEnhancerCatalogModel } from '@shared/local-enhancer-models'
import { formatStorageBytes } from '@shared/storage-bytes'
import { foldedTermMatches, foldedTerms, foldText } from '../../text-fold'
import { hubFitWords, type HubFitWords } from './local-enhancer-hub-list'
import {
  LOCAL_ENHANCER_AWAY_LABEL,
  LOCAL_ENHANCER_HERE_LABEL,
  LOCAL_ENHANCER_MODEL_GROUP_LABELS,
  LOCAL_MODEL_HERE_KINDS,
  LOCAL_MODEL_UNDER_WAY_KINDS,
  localEnhancerModelGroupOf,
  localHubModelState,
  localModelAwayLabel,
  localModelState,
  type LocalModelKnowledge,
  type LocalModelState
} from './local-enhancer-model-list'
import { LOCAL_ENHANCER_HUB_GROUP_LABEL, LOCAL_ENHANCER_OWN_GROUP_LABEL, localEnhancerOwnCapabilityLabels } from './local-enhancer-own-file-list'

/**
 * Built-in AI · Text's model window, as pure rules: every text model the app knows of in one list (the
 * catalogue's, those chosen on Hugging Face and the user's own files), its search, its filters and its order. What a
 * model is, and what can be done with it, stays with its card (`LocalEnhancerModelCard`, `HubDownloadCard`,
 * `OwnFileCard`). Names are plain text; an own file's and a repository's are other people's.
 */

export type TextModelSource = 'app' | 'hub' | 'own'
export type TextModelAbility = 'images' | 'video' | 'thinking'
/** Where its files stand, for a filter: all here, a download that is not finished, not here. */
export type TextModelPlace = 'here' | 'unfinished' | 'away'

interface TextModelFacts {
  readonly id: string
  readonly name: string
  readonly older: boolean
  /** Its mark, the pickers' own (`localModelState`). */
  readonly state: LocalModelState
  readonly place: TextModelPlace
  readonly bytes: number
  /** Null until its header was read. */
  readonly contextLength: number | null
  readonly abilities: readonly TextModelAbility[]
  /** The same in the row's words; null while its header, which says it, was not read. */
  readonly can: string | null
  readonly fit: HubCardFit
  /** The memory it was measured to take, in GB of 1024³ bytes; null when it was not. */
  readonly memoryGb: number | null
  /** What it is called, its files, repository and quantisation too: searched whatever stands between their words. */
  readonly names: readonly string[]
  /** What is said of it: searched as typed. */
  readonly words: readonly string[]
}

export type TextModel = TextModelFacts &
  (
    | { readonly source: 'app'; readonly model: LocalEnhancerCatalogModel; readonly entry: LocalEnhancerModelEntryState }
    | { readonly source: 'hub'; readonly download: LocalEnhancerHubDownload; readonly file: LocalEnhancerOwnFileState | null }
    | { readonly source: 'own'; readonly file: LocalEnhancerOwnFileState }
  )

export const TEXT_MODEL_SOURCE_LABELS: Readonly<Record<TextModelSource, string>> = {
  app: 'The app’s list',
  hub: LOCAL_ENHANCER_HUB_GROUP_LABEL,
  own: LOCAL_ENHANCER_OWN_GROUP_LABEL
}

const ABILITIES: readonly TextModelAbility[] = ['images', 'video', 'thinking']
const ABILITY_LABELS: Readonly<Record<TextModelAbility, string>> = { images: 'Images', video: 'Video frames', thinking: 'Thinking' }
/** The words a user would type for each, in English and Arabic. */
const ABILITY_WORDS: Readonly<Record<TextModelAbility, string>> = {
  images: 'images pictures photos vision صور صورة رؤية',
  video: 'video frames فيديو',
  thinking: 'thinking reasoning تفكير'
}

const GIB = 1024 ** 3
/** llama.cpp keeps this much of the card free when it places a model (`--fit-target`'s default). */
const CARD_SPARE_BYTES = GIB

/** The graphics card as MAIN gives it with the list; undefined while it is being read. */
export type TextModelCard = NonNullable<LocalEnhancerModelList['card']>

/**
 * A guess at whether a model sits on the graphics card: from the memory it was measured to take, else from the size of
 * its files (`hubCardFit`). Always an estimate, and never "cannot run".
 */
export function textModelFit(bytes: number, memoryGb: number | null, card: TextModelCard | undefined): HubCardFit {
  if (card === undefined) return 'unknown'
  if (memoryGb === null || card.processor || card.bytes === null || card.bytes <= 0) return hubCardFit(bytes, card)
  const took = memoryGb * GIB
  if (took + CARD_SPARE_BYTES <= card.bytes) return 'fits'
  return took <= card.bytes ? 'tight' : 'larger'
}

/** What a model's page says of the card, or null while there is nothing to say. */
export function textModelFitWords(model: TextModel, card: TextModelCard | undefined): HubFitWords | null {
  if (card === undefined || model.fit === 'unknown') return null
  const words = hubFitWords(model.fit)
  if (model.fit === 'processor') return { ...words, line: 'llama.cpp runs on the processor here: slow, and best kept for small models.' }
  const from =
    model.memoryGb === null
      ? 'from the size of its files'
      : `from the ${model.memoryGb.toLocaleString('en-US', { maximumFractionDigits: 1 })} GB it took when it was measured`
  const estimate = `An estimate, ${from} and your card’s ${formatStorageBytes(card.bytes ?? 0)}. Other programs that use the card leave less.`
  return { ...words, line: words.line === null ? estimate : `${words.line} ${estimate}` }
}

function placeOf(state: LocalModelState): TextModelPlace {
  if (LOCAL_MODEL_HERE_KINDS.has(state.kind)) return 'here'
  return LOCAL_MODEL_UNDER_WAY_KINDS.has(state.kind) ? 'unfinished' : 'away'
}

function abilitiesOf(model: Pick<LocalEnhancerCatalogModel, 'supportsImage' | 'supportsVideo' | 'supportsThinking' | 'supportsThinkingToggle'>): TextModelAbility[] {
  const can = { images: model.supportsImage, video: model.supportsVideo, thinking: model.supportsThinking || model.supportsThinkingToggle }
  return ABILITIES.filter((ability) => can[ability])
}

/** What an own file can do, as its card lists it: pictures by its projector, until the server said otherwise. */
function fileAbilities(file: LocalEnhancerOwnFileState): TextModelAbility[] {
  const images = localEnhancerOwnCapabilityLabels(file).includes('Images')
  return abilitiesOf({ ...localEnhancerOwnFileModel(file), supportsImage: images })
}

const TEXT_ONLY = 'Text only'

/** What it can do, in a row's words. */
function abilityLine(abilities: readonly TextModelAbility[], hears = false): string {
  const can = [...abilities.map((ability) => ABILITY_LABELS[ability]), ...(hears ? ['Hears audio'] : [])]
  return can.length === 0 ? TEXT_ONLY : can.join(', ')
}

/** A file's, from its header; for one from Hugging Face that is not here yet, only the pictures its projector gives it. */
function fileAbilityLine(file: LocalEnhancerOwnFileState | null, abilities: readonly TextModelAbility[]): string | null {
  if (file === null && abilities.length === 0) return null
  return abilityLine(abilities, file?.confirmed?.audio === true)
}

/** What is said of a model beside its names: where it is from, what it can do, and more. */
function searchWords(
  source: TextModelSource,
  abilities: readonly TextModelAbility[],
  can: string | null,
  more: readonly (string | null)[] = []
): string[] {
  return [TEXT_MODEL_SOURCE_LABELS[source], ...(can === null ? [] : [can]), ...abilities.map((ability) => ABILITY_WORDS[ability]), ...given(more)]
}

const given = (texts: readonly (string | null)[]): string[] => texts.filter((text): text is string => text !== null)

/** Every text model of the list, in the app's own order: the catalogue's, Hugging Face's, the user's files. */
export function textModels(catalog: readonly LocalEnhancerCatalogModel[], known: LocalModelKnowledge): TextModel[] {
  const { view } = known
  if (view === null) return []
  const { card } = view
  const app = catalog.flatMap((model): TextModel[] => {
    const entry = view.entries.find((candidate) => candidate.id === model.id)
    const state = localModelState(model.id, catalog, known)
    if (entry === undefined || state === null) return []
    const abilities = abilitiesOf(model)
    const can = abilityLine(abilities)
    const older = localEnhancerModelGroupOf(model) === 'older'
    return [
      {
        source: 'app',
        id: model.id,
        name: model.label,
        older,
        state,
        place: placeOf(state),
        bytes: model.totalBytes,
        contextLength: model.contextLength,
        abilities,
        can,
        memoryGb: model.memoryGb,
        fit: textModelFit(model.totalBytes, model.memoryGb, card),
        names: [model.label, model.id],
        words: searchWords('app', abilities, can, [model.description, older ? LOCAL_ENHANCER_MODEL_GROUP_LABELS.older : null]),
        model,
        entry
      }
    ]
  })
  const hub = view.hub.map((download): TextModel => {
    const file = view.own.files.find((candidate) => candidate.id === download.id) ?? null
    const state = localHubModelState(download, known)
    const abilities = file === null ? (download.projector ? (['images'] as const) : []) : fileAbilities(file)
    const can = fileAbilityLine(file, abilities)
    return {
      source: 'hub',
      id: download.id,
      name: download.name,
      older: false,
      state,
      place: placeOf(state),
      bytes: download.totalBytes,
      contextLength: file === null ? null : (file.confirmed?.contextLength ?? file.contextLength),
      abilities,
      can,
      memoryGb: null,
      fit: textModelFit(download.totalBytes, null, card),
      names: given([download.name, download.repository, download.quantisation]),
      words: searchWords('hub', abilities, can, [download.licence]),
      download,
      file
    }
  })
  const own = view.own.files.flatMap((file): TextModel[] => {
    // A model from Hugging Face runs as an own file does; its own row is above.
    if (file.folderKind === 'downloaded') return []
    const state = localModelState(file.id, catalog, known)
    if (state === null) return []
    const abilities = fileAbilities(file)
    const can = fileAbilityLine(file, abilities)
    return [
      {
        source: 'own',
        id: file.id,
        name: file.name,
        older: false,
        state,
        place: placeOf(state),
        bytes: file.bytes,
        contextLength: file.confirmed?.contextLength ?? file.contextLength,
        abilities,
        can,
        memoryGb: null,
        fit: textModelFit(file.bytes, null, card),
        names: given([file.name, file.fileName, file.quantisation, file.architecture]),
        words: searchWords('own', abilities, can),
        file
      }
    ]
  })
  return [...app, ...hub, ...own]
}

/** A row's facts under its name: whose it is when it is not the app's own, its size, its context, what it can do. */
export function textModelLine(model: TextModel): string {
  const parts = model.source === 'app' ? [] : [model.source === 'hub' ? LOCAL_ENHANCER_HUB_GROUP_LABEL : 'Your file']
  parts.push(formatStorageBytes(model.bytes))
  if (model.contextLength !== null) parts.push(`${model.contextLength.toLocaleString('en-US')} tokens`)
  if (model.can !== null) parts.push(model.can)
  return parts.join(' · ')
}

/** The words at a row's end. The pickers write a model's size there while it is not here; here the line above has it. */
export function textModelMark(model: TextModel): string {
  return model.state.kind === 'away' ? 'Not downloaded' : model.state.text
}

// ── The filters ──────────────────────────────────────────────

export const TEXT_MODEL_FACETS = ['place', 'can', 'fit', 'source'] as const
export type TextModelFacet = (typeof TEXT_MODEL_FACETS)[number]
export type TextModelFilters = Readonly<Record<TextModelFacet, readonly string[]>>
export const NO_TEXT_MODEL_FILTERS: TextModelFilters = { place: [], can: [], fit: [], source: [] }

const FACET_TITLES: Readonly<Record<TextModelFacet, string>> = {
  place: 'On this computer',
  can: 'What it can do',
  fit: 'Your graphics card',
  source: 'Where it is from'
}

const FACET_OPTIONS: Readonly<Record<TextModelFacet, readonly { readonly value: string; readonly label: string }[]>> = {
  place: [
    { value: 'here', label: 'Here' },
    { value: 'unfinished', label: 'Download not finished' },
    { value: 'away', label: 'Not downloaded' }
  ],
  can: ABILITIES.map((ability) => ({ value: ability, label: ABILITY_LABELS[ability] })),
  fit: (['fits', 'tight', 'larger'] as const).map((fit) => ({ value: fit, label: hubFitWords(fit).label })),
  source: (['app', 'hub', 'own'] as const).map((source) => ({ value: source, label: TEXT_MODEL_SOURCE_LABELS[source] }))
}

function facetValues(model: TextModel, facet: TextModelFacet): readonly string[] {
  switch (facet) {
    case 'place':
      return [model.place]
    case 'can':
      return model.abilities
    case 'fit':
      return [model.fit]
    case 'source':
      return [model.source]
  }
}

/** One facet: any of the options ticked, but for what a model can do, where it must do every one. */
function passes(model: TextModel, facet: TextModelFacet, ticked: readonly string[]): boolean {
  if (ticked.length === 0) return true
  const values = facetValues(model, facet)
  return facet === 'can' ? ticked.every((value) => values.includes(value)) : ticked.some((value) => values.includes(value))
}

/**
 * Where a typed word is written in a name, whatever stands between the name's words: "gemma-4-12b" and "gemma412b" are
 * Gemma 4 12B, "gptoss" is gpt-oss. The whole word in one stretch, never in pieces ("Q4_K_M" is not Q4_K_S), and a dot
 * typed between two digits must be there ("1.2b" is not 12B). Null when it is not in the name.
 */
function writtenIn(name: string, term: string): string | null {
  const folded = foldText(name)
  if (foldedTermMatches(folded, term)) return term
  const letters = Array.from(term.replace(/(?<!\d)\.|\.(?!\d)|[\s_-]+/gu, ''))
  if (letters.length === 0) return null
  const pattern = letters.map((letter) => letter.replace(/[\\^$.*+?()[\]{}|/]/gu, '\\$&')).join('[\\s._-]*')
  return new RegExp(pattern, 'u').exec(folded)?.[0] ?? null
}

/** A typed word is in what is said of the model as typed, or in one of its names however that is written. */
function wordFound(term: string, model: Pick<TextModel, 'names' | 'words'>): boolean {
  // A mark alone looks for nothing.
  if (/^[\s._-]+$/u.test(term)) return true
  return foldedTermMatches(foldText(model.words.join('\n')), term) || model.names.some((name) => writtenIn(name, term) !== null)
}

/** What of the search is marked in a name: each word found there, as the name writes it. */
export function textModelMarks(name: string, query: string): string {
  return foldedTerms(query)
    .flatMap((term) => writtenIn(name, term) ?? [])
    .join(' ')
}

export function textModelMatches(model: TextModel, query: string, filters: TextModelFilters): boolean {
  return foldedTerms(query).every((term) => wordFound(term, model)) && TEXT_MODEL_FACETS.every((facet) => passes(model, facet, filters[facet]))
}

export interface TextModelFacetView {
  readonly id: TextModelFacet
  readonly title: string
  readonly options: readonly { readonly value: string; readonly label: string; readonly count: number; readonly ticked: boolean }[]
}

/**
 * The filters as they are drawn: each option some model has (or that is ticked), with how many models ticking it would
 * leave under the search and the other filters. A filter with one option to choose tells nothing apart and is left out;
 * the card's is too while its memory is not known.
 */
export function textModelFacets(models: readonly TextModel[], query: string, filters: TextModelFilters): TextModelFacetView[] {
  return TEXT_MODEL_FACETS.flatMap((facet): TextModelFacetView[] => {
    const options = FACET_OPTIONS[facet].flatMap(({ value, label }) => {
      const ticked = filters[facet].includes(value)
      if (!ticked && !models.some((model) => facetValues(model, facet).includes(value))) return []
      const would = { ...filters, [facet]: facet === 'can' ? [...new Set([...filters.can, value])] : [value] }
      return [{ value, label, ticked, count: models.filter((model) => textModelMatches(model, query, would)).length }]
    })
    const tellsApart = options.length > 1 || (options.length === 1 && facet === 'can') || options.some((option) => option.ticked)
    return tellsApart ? [{ id: facet, title: FACET_TITLES[facet], options }] : []
  })
}

export function toggleTextModelFilter(filters: TextModelFilters, facet: TextModelFacet, value: string, on: boolean): TextModelFilters {
  const others = filters[facet].filter((ticked) => ticked !== value)
  return { ...filters, [facet]: on ? [...others, value] : others }
}

export function textModelFiltersInUse(filters: TextModelFilters): number {
  return TEXT_MODEL_FACETS.reduce((sum, facet) => sum + filters[facet].length, 0)
}

// ── The list ─────────────────────────────────────────────────

export const TEXT_MODEL_SORTS = [
  { value: 'suggested', label: 'Suggested' },
  { value: 'smallest', label: 'Smallest first' },
  { value: 'context', label: 'Largest context' }
] as const
export type TextModelSort = (typeof TEXT_MODEL_SORTS)[number]['value']

/** The groups of the suggested order; `all` is the one list of any other order. */
export type TextModelGroupId = 'here' | 'unfinished' | 'away' | 'older' | 'all'

export interface TextModelGroup {
  readonly id: TextModelGroupId
  readonly label: string
  readonly models: readonly TextModel[]
}

const GROUPS: readonly { readonly id: TextModelGroupId; readonly label: string }[] = [
  { id: 'here', label: LOCAL_ENHANCER_HERE_LABEL },
  { id: 'unfinished', label: 'Downloads not finished' },
  { id: 'away', label: LOCAL_ENHANCER_AWAY_LABEL },
  { id: 'older', label: LOCAL_ENHANCER_MODEL_GROUP_LABELS.older }
]

/** What downloads now, then what waits in MAIN's queue's order, then what stopped. */
export function unfinishedInOrder(models: readonly TextModel[], view: LocalEnhancerModelList): TextModel[] {
  const place = (model: TextModel): number => {
    if (model.state.kind === 'downloading') return -1
    const waits = view.waiting.indexOf(model.id)
    return waits < 0 ? view.waiting.length : waits
  }
  return [...models].sort((a, b) => place(a) - place(b))
}

/**
 * The models found, in groups. The suggested order is the pickers' own: what is here first, then what is under way, then
 * what could be downloaded, the older ones last, each in the order given. `keep` is the model whose page is open: it
 * stays in the list when a download started from its page takes it out of a filter.
 */
export function findTextModels(
  models: readonly TextModel[],
  view: LocalEnhancerModelList,
  wanted: { readonly query: string; readonly filters: TextModelFilters; readonly sort: TextModelSort; readonly keep: string | null }
): TextModelGroup[] {
  const found = models.filter((model) => model.id === wanted.keep || textModelMatches(model, wanted.query, wanted.filters))
  if (wanted.sort !== 'suggested') {
    const sorted = [...found].sort((a, b) =>
      wanted.sort === 'smallest' ? a.bytes - b.bytes : (b.contextLength ?? 0) - (a.contextLength ?? 0)
    )
    return sorted.length === 0 ? [] : [{ id: 'all', label: 'Models', models: sorted }]
  }
  const groupOf = (model: TextModel): TextModelGroupId => (model.place === 'away' && model.older ? 'older' : model.place)
  return GROUPS.map(({ id, label: given }) => {
    const inGroup = found.filter((model) => groupOf(model) === id)
    // "To download" is said only of models that can be, as the pickers have it.
    const label = id === 'away' ? localModelAwayLabel(inGroup.map((model) => ({ row: model, state: model.state }))) : given
    return { id, label, models: id === 'unfinished' ? unfinishedInOrder(inGroup, view) : inGroup }
  }).filter((group) => group.models.length > 0)
}

/** How many there are, for the line over the list and for a screen reader. */
export function textModelsCountLine(found: number, all: number): string {
  const models = `${all} ${all === 1 ? 'model' : 'models'}`
  return found === all ? models : `${found} of ${models}`
}

/**
 * What a screen reader hears of the downloads between two readings of the list, whichever model's page is open: each
 * one that ended, well or not. Empty once one starts again, so the same words are heard a second time; null when there
 * is nothing new. A cancelled one says nothing: its user pressed the button.
 */
export function textDownloadNews(before: readonly TextModel[], now: readonly TextModel[]): string | null {
  const moving = (model: TextModel | undefined): boolean => model?.state.kind === 'downloading' || model?.state.kind === 'waiting'
  const was = new Map(before.map((model) => [model.id, model]))
  const ended = now.flatMap((model) => {
    if (!moving(was.get(model.id)) || moving(model)) return []
    if (model.place === 'here') return [`${model.name} is downloaded.`]
    return model.state.kind === 'failed' ? [`The download of ${model.name} failed.`] : []
  })
  if (ended.length > 0) return ended.join(' ')
  return now.some((model) => moving(model) && was.has(model.id) && !moving(was.get(model.id))) ? '' : null
}
